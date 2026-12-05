
"""
king.py — Prematch only.
Logic SOCCERSTATKING LOGIC — Tight 70s = BTTS. 50s number = Under 3.5. Neither = No Bet.
Over 1.5 (separate): P(total 0-1) from Home/Away Team Goals below 30% + clear favourite top = Over 1.5. Else No Bet.
No BEST. No LEAN. No NO BET counting. One question: Can both sides score?
Rule: Anything you cannot explain with prematch data alone is not a logic for prediction.
No final score. No goal times. No held/broke. No settled.
"""
import sqlite3, re, os, json, urllib.request, urllib.error
import streamlit as st
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "king.db"

# ---------------- Supabase (unchanged shell) ----------------
def _supabase_cfg():
    url = os.environ.get("SUPABASE_URL") or ""
    key = os.environ.get("SUPABASE_KEY") or os.environ.get("SUPABASE_ANON_KEY") or ""
    try:
        if hasattr(st, "secrets"):
            url = url or st.secrets.get("SUPABASE_URL", "")
            key = key or st.secrets.get("SUPABASE_KEY", "") or st.secrets.get("SUPABASE_ANON_KEY", "")
    except Exception:
        pass
    return (url or "").rstrip("/"), key

def _sb_headers(key):
    return {"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json", "Content-Type": "application/json", "Prefer": "return=representation"}

def _sb_request(method, path, key, url, body=None):
    req = urllib.request.Request(f"{url}{path}", data=(json.dumps(body).encode("utf-8") if body is not None else None),
                                 headers=_sb_headers(key), method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", "ignore")
            try: return (True, resp.status, json.loads(raw) if raw else [])
            except Exception: return (True, resp.status, raw)
    except urllib.error.HTTPError as e:
        return (False, e.code, e.read().decode("utf-8", "ignore")[:800])
    except Exception as e:
        return (False, 0, str(e))

def _sb_available():
    url, key = _supabase_cfg()
    return bool(url and key), url, key

def _supabase_test(url, key):
    if not url or not key:
        return (False, "NOT CONFIGURED", "Set SUPABASE_URL and SUPABASE_KEY in env / Streamlit secrets.")
    req_url = f"{url}/rest/v1/king_matches?select=id&order=id.desc&limit=1"
    req = urllib.request.Request(req_url, headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", "ignore")
            try: rows = json.loads(body)
            except Exception: rows = []
            return (True, f"CONNECTED — HTTP {resp.status}", f"king_matches reachable. Latest row: {rows[0] if rows else 'table exists, 0 rows'}.")
    except urllib.error.HTTPError as e:
        return (False, f"HTTP {e.code}", e.read().decode("utf-8", "ignore")[:600])
    except Exception as e:
        return (False, "CONNECTION FAILED", str(e))

# ---------------- SQLite fallback (same shell, one table) ----------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS king_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    home_team TEXT, away_team TEXT, league TEXT, kickoff_date TEXT, kickoff_time TEXT,
    a_state TEXT, b_state TEXT, joint_state TEXT, lie_2 INTEGER,
    predicted_shape TEXT, raw_paste TEXT, decision TEXT, decision_reason TEXT,
    main_pick_key TEXT, main_pick_label TEXT, main_pick_decision TEXT, main_pick_pct REAL,
    picks TEXT, sections TEXT, is_deleted INTEGER DEFAULT 0);
"""

def _get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(SCHEMA)
    return conn

def _norm_team(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())

# ---------------- RULE 0: normalize ----------------
def _norm(odds):
    vals = []
    for o in (odds or []):
        try:
            f = float(o); vals.append(1.0/f if f>0 else 0.0)
        except Exception: vals.append(0.0)
    s = sum(vals) or 1.0
    return [v/s for v in vals]

def _pct(x):
    return round(float(x)*100, 1) if x is not None else None

def _lang(p):
    if p is None: return ""
    if p >= 0.57: return "strong"
    if p >= 0.51: return "a coin flip that leans yes"
    return "leans no"

# ---------------- PDF (unchanged shell) ----------------
LAST_PDF_ERROR = ""
_PDF_CACHE = {}
_NEEDED_MARKERS = ("Home Team Goals", "Away Team Goals", "Clean Sheet",
                   "GG/NG", "Over/Under", "Teams to Score", "1X2")
_REQUIRED_MARKERS = ("Home Team Goals", "Away Team Goals", "Clean Sheet",
                     "Over/Under", "GG/NG", "Teams to Score")

def extract_pdf_text(data: bytes) -> str:
    """Fast PDF extract. 1) Cache by file hash: same file / rerun = no re-read.
    2) Needed-pages only: keep pages containing a needed market; if those
    pages hold every required market, use them and skip Corners/Bookings/
    Players/Halves pages. 3) Full-PDF fallback if any required market is
    missing from the kept pages, so nothing can break. Pick logic unchanged."""
    global LAST_PDF_ERROR
    if not data:
        return ""
    try:
        import hashlib
        key = hashlib.sha256(data).hexdigest()
    except Exception:
        key = None
    if key is not None and key in _PDF_CACHE:
        return _PDF_CACHE[key]
    try:
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        pages = [pg.get_text() for pg in doc]
        kept = [pg for pg in pages if any(m in pg for m in _NEEDED_MARKERS)]
        kept_text = "\n".join(kept)
        if kept and all(m in kept_text for m in _REQUIRED_MARKERS):
            out = kept_text
        else:
            out = "\n".join(pages)  # fallback: full PDF
    except Exception as e:
        LAST_PDF_ERROR = str(e)
        return ""
    if key is not None:
        if len(_PDF_CACHE) >= 3:
            _PDF_CACHE.pop(next(iter(_PDF_CACHE)))
        _PDF_CACHE[key] = out
    return out

# ---------------- Parse (generic, anchored, fail-closed) ----------------
# Real SportyBet PDF text layout (from fitz):
#   Header line, e.g. "1X2"
#   icon lines (\\ue6a3 / \\ue651)
#   then alternating pairs: ODD line, LABEL line, ODD line, LABEL line...
#   e.g. "2.55" / "Home", "3.40" / "Draw", "2.65" / "Away"
# Labels NEVER share a line with their odd. So the parser pairs
# consecutive (odd, label) lines inside ONE market block only.
# No team names, no odds, no match hardcoded.
# Fail-closed: exact block missing / ambiguous / wrong pair count = None.
import re as _re

def _is_odd_line(s):
    return bool(_re.fullmatch(r"\d+\.\d+", (s or "").strip()))

def _pairs_from_lines(lines):
    """Scan lines, return [(odd_float, label), ...] in order."""
    pairs = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if _is_odd_line(s):
            # Next non-empty, non-icon line is the label.
            j = i + 1
            label = None
            while j < len(lines):
                cand = lines[j].strip()
                if cand and not cand.startswith(chr(0xe6a3)) and chr(0xe6a3) not in cand:
                    label = cand
                    break
                j += 1
            if label is None:
                break
            try:
                pairs.append((float(s), label))
            except Exception:
                pass
            i = j + 1
        else:
            i += 1
    return pairs

def _header_indices(lines, header_pattern):
    return [i for i, ln in enumerate(lines) if _re.search(header_pattern, ln.strip(), _re.I)]

def _block_lines(lines, start_idx, stop_pattern=None):
    """Lines from header+1 until next header-like line (a title with no odds)."""
    out = []
    for j in range(start_idx + 1, len(lines)):
        nxt = lines[j].strip()
        if stop_pattern and _re.search(stop_pattern, nxt, _re.I):
            break
        out.append(lines[j])
    return out

def _pairs_for_exact_header(text, header_pattern):
    """All blocks whose header matches exactly. Returns list of pair-lists, one per block."""
    lines = (text or "").splitlines()
    idxs = _header_indices(lines, header_pattern)
    blocks = []
    for si, idx in enumerate(idxs):
        end = idxs[si + 1] if si + 1 < len(idxs) else len(lines)
        # Stop at the next *different* market header is handled by the
        # caller: for repeated headers (Over/Under) we want each block
        # separately, so cut at the next occurrence of ANY header-like
        # line that is not an odd/label/icon line. Simplest robust cut:
        # cut at next line that is an exact repeat of this header OR a
        # different known market header. Here we cut at the next header
        # occurrence of the same pattern, or at a page-footer marker.
        # For this PDF the next block starts with the same header text,
        # so end = next same-header index is correct.
        blocks.append(_pairs_from_lines(lines[idx + 1:end]))
    return blocks

def _first_pairs(text, header_pattern):
    blocks = _pairs_for_exact_header(text, header_pattern)
    # Exact header must appear at least once; if it appears multiple times
    # with DIFFERENT totals (Over/Under) the caller disambiguates by label.
    return blocks[0] if blocks else None

def _pairs_to_dict(pairs):
    d = {}
    for odd, label in (pairs or []):
        d[label] = odd
    return d

def _parse_1x2(text):
    pairs = (_first_pairs(text, r"^1X2\s*$") or [])[:3]
    d = _pairs_to_dict(pairs)
    if not all(k in d for k in ("Home", "Draw", "Away")):
        return None
    return [d["Home"], d["Draw"], d["Away"]]

def _parse_over_under(text, total):
    # Over/Under repeats once per total. Find the block containing "Over {total}".
    blocks = _pairs_for_exact_header(text, r"^Over/Under\s*$")
    for pairs in blocks:
        d = _pairs_to_dict((pairs or [])[:2])
        if f"Over {total}" in d and f"Under {total}" in d:
            return [d[f"Over {total}"], d[f"Under {total}"]]
    return None

def _parse_gg_ng(text):
    pairs = (_first_pairs(text, r"^GG/NG\s*$") or [])[:2]
    d = _pairs_to_dict(pairs)
    if not all(k in d for k in ("Yes", "No")):
        return None
    return [d["Yes"], d["No"]]

def _parse_teams_to_score(text):
    pairs = (_first_pairs(text, r"^Teams to Score\s*$") or [])[:4]
    d = _pairs_to_dict(pairs)
    # Label in PDF is "Both teams", not "Both".
    both = d.get("Both teams", d.get("Both"))
    if not all(k in d for k in ("None", "Only Home", "Only Away")) or both is None:
        return None
    return [d["None"], d["Only Home"], d["Only Away"], both]

def _parse_exact_goals(text, side):
    # Anchor to the "Home Team Goals" / "Away Team Goals" block itself.
    # The "Exact Goals" header is MISSING in some PDFs (Levski, Al Jazira,
    # Gornik-type layouts): the Home/Away blocks appear standalone after
    # Winning Margin. Old code required the header -> returned None -> "Missing market".
    # 1st/2nd Half blocks are titled "1st Half - Exact Goals" and never have a
    # bare "Home Team Goals" line, so an exact-line match already excludes them.
    # If the block appears more than once, prefer the one under an "Exact Goals"
    # header; otherwise refuse (fail-closed).
    lines = (text or "").splitlines()
    sub_pat = rf"^{side} Team Goals\s*$"
    cand = [i for i, ln in enumerate(lines) if _re.search(sub_pat, ln.strip(), _re.I)]
    if not cand:
        return None
    if len(cand) == 1:
        sub_start = cand[0]
    else:
        chosen = None
        for ei in _header_indices(lines, r"^Exact Goals\s*$"):
            for c in cand:
                if c > ei:
                    chosen = c; break
            if chosen is not None: break
        if chosen is None:
            return None
        sub_start = chosen
    other_pat = r"^(Home Team Goals|Away Team Goals)\s*$"
    sub_end = len(lines)
    for j in range(sub_start + 1, len(lines)):
        if _re.search(other_pat, lines[j].strip(), _re.I):
            sub_end = j; break
    pairs = _pairs_from_lines(lines[sub_start + 1:sub_end])[:4]
    d = _pairs_to_dict(pairs)
    if not all(k in d for k in ("0", "1", "2", "3+")):
        return None
    return [d["0"], d["1"], d["2"], d["3+"]]

def _parse_clean_sheet(text, side):
    # Separate blocks: "Home Team Clean Sheet" / "Away Team Clean Sheet".
    pairs_list = _pairs_for_exact_header(text, rf"^{side} Team Clean Sheet\s*$")
    if len(pairs_list) != 1:
        return None
    d = _pairs_to_dict(pairs_list[0][:2])
    if not all(k in d for k in ("Yes", "No")):
        return None
    return [d["Yes"], d["No"]]

def _parse_lead_by_2(text):
    pairs = (_first_pairs(text, r"^Any Team to lead by 2 Goals at any time\s*$") or [])[:2]
    d = _pairs_to_dict(pairs)
    if not all(k in d for k in ("Yes", "No")):
        return None
    return [d["Yes"], d["No"]]

def _find_odds(text, patterns):
    return None

def parse_filter_data(text):
    t = text or ""
    facts = {"raw": t}
    # Fixture: ONLY from the "Football / League / Home vs Away" header line.
    # Never from the first bare "X vs Y": the PDF prints a betslip
    # ("Multiple (x1)" + other matches, "Bet Stake 500.00") at the top,
    # and the real fixture can contain "(UAE)" which the old bare-vs regex
    # could not match, so it grabbed the betslip team instead.
    home_team = ""; away_team = ""; league = ""
    for _ln in t.splitlines():
        _s = _ln.strip()
        if _s.startswith("Football /") and " vs " in _s:
            _parts = [x.strip() for x in _s.split("/")]
            if len(_parts) >= 3:
                league = re.sub(r"[\ue000-\uf8ff\'\"]+", "", _parts[1]).strip()
                _fix = re.sub(r"[\ue000-\uf8ff\'\"]+", "", _parts[-1]).strip()
                _fm = re.match(r"^(.+?)\s+vs\s+(.+?)$", _fix)
                if _fm:
                    home_team = _fm.group(1).strip(); away_team = _fm.group(2).strip()
            break
    if not home_team:
        # Fallback: search only AFTER the market page starts ("Today Games"),
        # so the betslip at the top can never win.
        _after = t.split("Today Games", 1)[1] if "Today Games" in t else t
        m = re.search(r"([A-Z][A-Za-z .'\-\(\)]+?)\s+vs\s+([A-Z][A-Za-z .'\-\(\)]+)", _after)
        if m:
            home_team = m.group(1).strip(); away_team = m.group(2).strip()
    facts["home_team"] = home_team; facts["away_team"] = away_team
    facts["odds_1x2"] = _parse_1x2(t)
    facts["odds_over25"] = _parse_over_under(t, "2.5")
    facts["odds_over35"] = _parse_over_under(t, "3.5")
    facts["odds_gg"] = _parse_gg_ng(t)
    facts["odds_teams_to_score"] = _parse_teams_to_score(t)
    facts["odds_exact_a"] = _parse_exact_goals(t, "Home")
    facts["odds_exact_b"] = _parse_exact_goals(t, "Away")
    facts["odds_clean_a"] = _parse_clean_sheet(t, "Home")
    facts["odds_clean_b"] = _parse_clean_sheet(t, "Away")
    facts["odds_lead2"] = _parse_lead_by_2(t)
    facts["odds_lead2_home"] = None
    facts["odds_lead2_away"] = None
    facts["odds_2inarow_home"] = None
    facts["odds_2inarow_away"] = None
    facts["odds_half1"] = None
    facts["odds_half2"] = None
    facts["odds_winning_margin"] = None
    facts["odds_correct_score"] = None
    facts["odds_over05_a"] = None
    facts["odds_over05_b"] = None
    facts["league"] = league
    km = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{2}/\d{2})\s+(\d{2}:\d{2})", t)
    facts["kickoff_date"] = km.group(2) if km else ""
    facts["kickoff_time"] = km.group(3) if km else ""
    return facts

# ---------------- LOGIC ONLY — SOCCERSTATKING LOGIC — BREAKDOWN (LOCKED) ----------------
# Prematch only. No result, no score, no goal time goes back into logic. Log is separate.
# Step 1 — 4 numbers, normalized, as ONE set. Never pairs. Never handpick.
#   A to score = A Over 0.5 | B to score = B Over 0.5
#   A concedes = 100% - A Clean Sheet Yes | B concedes = 100% - B Clean Sheet Yes
#   Normalize first: Implied = 1 / odd, Normalized = Implied / Sum.
# Step 2 — Shape from the range of all 4: TIGHT = all 4 clustered, SPLIT = 2 high + 2 low, MIXED = neither.
# Step 3 — Rules, checked in order:
#   Rule 1 — TIGHT 70s = BTTS: all 4 in 70% to 80% (no number below 70%, no number above 81%).
#     Proved: Jazira 75.7/76.6/73.9/73.2 -> 2-1, Varbergs 74.7/73.8/71.4/72.2 -> 1-1,
#     Wahda 73.1/80.5/77.3/70.6 -> 1-2, Ahli 78.6/73.5/70.7/75.7 -> 1-1. 4/4 BTTS.
#   Rule 2 — 50s NUMBER = UNDER 3.5: any number in the 50s, especially below 60%.
#     Proved: Hilal, Juventus, East Bengal (58.1% alone is the tell).
#   Rule 3 — 2 NUMBERS BELOW 65% = UNDER 3.5 ONLY if at least one low is in the 50s (<60%).
#   RED FLAG (Rubio 62.2/84.9/81.4/60.5 -> 2-3, Total 5, Over): both lows in the 60s (60-65%)
#   AND both highs 80%+ = NOT Under. No Bet. B to score 84.9% + A concedes 81.4% is B scoring.
#   Red Flag stays No Bet — Rubio proves Under was wrong, it does not prove Red Flag = Over.
#   Rule 4 — SPLIT 90s + 50s = UNDER 3.5: already caught by Rule 2/Rule 3. The 90s do not make it Over.
# Step 4 — NOT rules: Count >=75% = Over 2.5 is NOT a rule. All 4 >=75% = Over 2.5 has 0 matches to prove it.
# Step 5 — Verdict: Rule 1 -> BTTS | Rule 2/3 -> UNDER 3.5 | Neither -> NO BET.
# LABEL (not a pick, not a combination, does not mean + anything): when the pick is BTTS, attach "Both, by 1".
# Old v4 OPEN / COIN FLIP / CLOSED connection logic is REPLACED and is no longer the logic.

# ---------------- Match Winner — BRANCH 2 of the COMPLETE logic ----------------
# Complete logic = Branch 1 (BTTS / Under 3.5) + Branch 2 (Match Winner).
# Branch 2 does NOT change Branch 1's pick. A match is NO BET overall ONLY if BOTH branches say No Bet.
# If either branch fires, the complete logic has a pick.
# Rule: one side to score >= 80% AND to-score gap >= 20 AND concedes gap >= 20 -> that side wins.
# CLOSE TO 20: candidate >= 80% AND both gaps >= 15 but NOT both >= 20 -> flagged, still NO pick.
def _match_winner(a_to_score, b_to_score, a_concedes, b_concedes):
    try:
        a = float(a_to_score); b = float(b_to_score); ac = float(a_concedes); bc = float(b_concedes)
    except Exception:
        return {"status": "NO PICK", "side": None, "to_score_gap": None, "concedes_gap": None, "line": "Match Winner: No pick — 4 numbers missing."}
    to_gap = abs(a - b) * 100.0
    co_gap = abs(bc - ac) * 100.0
    cand = "A" if a >= b else "B"
    cand_val = a if cand == "A" else b
    if cand_val >= 0.80 and to_gap >= 20 and co_gap >= 20:
        return {"status": "PICK", "side": cand, "to_score_gap": to_gap, "concedes_gap": co_gap,
                "line": f"Match Winner: {cand} wins — to score {_pct(cand_val)}%, to-score gap {to_gap:.1f}, concedes gap {co_gap:.1f}."}
    if cand_val >= 0.80 and to_gap >= 15 and co_gap >= 15:
        return {"status": "CLOSE TO 20", "side": cand, "to_score_gap": to_gap, "concedes_gap": co_gap,
                "line": f"Match Winner: CLOSE TO 20 — {cand} ({to_gap:.1f} / {co_gap:.1f}) — No pick, both gaps just below 20."}
    return {"status": "NO PICK", "side": cand if cand_val >= 0.80 else None, "to_score_gap": to_gap, "concedes_gap": co_gap,
            "line": f"Match Winner: No pick — to-score gap {to_gap:.1f}, concedes gap {co_gap:.1f}."}



def _with_team_names(text, home, away):
    # "ALWAYS PUT TEAM NAMES": stored picks / shape_total from old rows still say "A to score".
    # Rewrite them to team names at display time. Order matters: do the long phrases first.
    if not text: return text or ""
    s = str(text)
    s = s.replace("A to score", f"{home or 'A'} to score")
    s = s.replace("B to score", f"{away or 'B'} to score")
    s = s.replace("A concedes", f"{home or 'A'} concedes")
    s = s.replace("B concedes", f"{away or 'B'} concedes")
    return s

def _team_for_side(side, home, away):
    if side == "A": return home or "A"
    if side == "B": return away or "B"
    return side or "-"

def _winner_line_team(win, home, away):
    # _match_winner line uses side letters ("A wins", "CLOSE TO 20 — A"). Show team names instead.
    line = (win or {}).get("line") or ""
    side = (win or {}).get("side")
    if side in ("A", "B"):
        team = _team_for_side(side, home, away)
        line = line.replace(f"CLOSE TO 20 — {side}", f"CLOSE TO 20 — {team}")
        line = line.replace(f"{side} wins", f"{team} wins")
    return line

def _winner_from_sections(sec):
    sec = sec or {}
    return _match_winner(sec.get("a_over05"), sec.get("b_over05"), sec.get("a_concedes"), sec.get("b_concedes"))

def _complete_logic(filt, home=None, away=None):
    # Complete logic: PICK if EITHER branch fires. NO BET only if BOTH say No Bet.
    # Branch 1 = BTTS / Under 3.5 (filt joint_state). Branch 2 = Match Winner.
    sec = (filt or {}).get("sections") or {}
    win = _winner_from_sections(sec)
    b1 = filt.get("joint_state") or filt.get("main_pick_decision") or "No bet"
    b1_pick = b1 not in ("No bet", "NO BET", "No Bet")
    b2_pick = win.get("status") == "PICK"
    team = _team_for_side(win.get("side"), home, away) if b2_pick else None
    if b1_pick and b2_pick:
        return f"COMPLETE LOGIC: PICK — {b1} (BTTS / Under) + {team} wins (Match Winner)"
    if b2_pick:
        return f"COMPLETE LOGIC: PICK — {team} wins (Match Winner) | BTTS / Under: No bet"
    if b1_pick:
        return f"COMPLETE LOGIC: PICK — {b1} (BTTS / Under) | Match Winner: No pick"
    return "COMPLETE LOGIC: NO BET — neither branch fired"

def compute_agreement(facts):
    # Normalize every market first. Never raw. Never average A and B.
    n1x2 = _norm(facts.get("odds_1x2")) if facts.get("odds_1x2") else None
    n_over25 = _norm(facts.get("odds_over25")) if facts.get("odds_over25") else None
    n_over35 = _norm(facts.get("odds_over35")) if facts.get("odds_over35") else None
    n_gg = _norm(facts.get("odds_gg")) if facts.get("odds_gg") else None
    n_tts = _norm(facts.get("odds_teams_to_score")) if facts.get("odds_teams_to_score") else None
    n_exact_a = _norm(facts.get("odds_exact_a")) if facts.get("odds_exact_a") else None
    n_exact_b = _norm(facts.get("odds_exact_b")) if facts.get("odds_exact_b") else None
    n_lead2 = _norm(facts.get("odds_lead2")) if facts.get("odds_lead2") else None
    n_clean_a = _norm(facts.get("odds_clean_a")) if facts.get("odds_clean_a") else None
    n_clean_b = _norm(facts.get("odds_clean_b")) if facts.get("odds_clean_b") else None
    n_o05_a = _norm(facts.get("odds_over05_a")) if facts.get("odds_over05_a") else None
    n_o05_b = _norm(facts.get("odds_over05_b")) if facts.get("odds_over05_b") else None
    # ---- THE 4 NUMBERS (one set) ----
    a_over05 = (n_o05_a[0] if n_o05_a else None) or ((1 - n_exact_a[0]) if n_exact_a else None)
    b_over05 = (n_o05_b[0] if n_o05_b else None) or ((1 - n_exact_b[0]) if n_exact_b else None)
    a_clean_yes = n_clean_a[0] if n_clean_a else None
    b_clean_yes = n_clean_b[0] if n_clean_b else None
    a_concedes = (1 - a_clean_yes) if a_clean_yes is not None else None
    b_concedes = (1 - b_clean_yes) if b_clean_yes is not None else None
    clean_source = "Home Team Clean Sheet / Away Team Clean Sheet" if (a_clean_yes is not None and b_clean_yes is not None) else "Home Team Clean Sheet / Away Team Clean Sheet missing — parser refused to guess"
    a_to_score, b_to_score = a_over05, b_over05
    a_2plus = (n_exact_a[2] + n_exact_a[3]) if n_exact_a and len(n_exact_a) >= 4 else None
    b_2plus = (n_exact_b[2] + n_exact_b[3]) if n_exact_b and len(n_exact_b) >= 4 else None
    both_tts = n_tts[3] if n_tts and len(n_tts) >= 4 else None
    gg_yes = n_gg[0] if n_gg else None
    over25 = n_over25[0] if n_over25 else None
    over35 = n_over35[0] if n_over35 else None
    under35 = (1 - over35) if over35 is not None else None
    lead2_yes = n_lead2[0] if n_lead2 else None
    a_3plus = n_exact_a[3] if n_exact_a and len(n_exact_a) >= 4 else None
    b_3plus = n_exact_b[3] if n_exact_b and len(n_exact_b) >= 4 else None
    added_3plus = (a_3plus + b_3plus) if (a_3plus is not None and b_3plus is not None) else None
    nums = [a_over05, b_over05, a_concedes, b_concedes]
    _hn = facts.get("home_team") or "A"; _an = facts.get("away_team") or "B"
    nums_txt = f"{_hn} to score {_pct(a_over05)}%, {_an} to score {_pct(b_over05)}%, {_hn} concedes {_pct(a_concedes)}%, {_an} concedes {_pct(b_concedes)}%"
    # ---- OVER 1.5 (separate branch, does not change Branch 1 pick) ----
    # Step 1 — Team Goals: P(total 0-1) = P(Home 0)*P(Away 0) + P(Home 0)*P(Away 1) + P(Home 1)*P(Away 0).
    #   P(Home 0) = normalised Home Team Goals 0. P(Home 1) = normalised Home Team Goals 1. Same for Away.
    #   If P(total 0-1) < 30%, Over 1.5 candidate. If >= 30%, No Bet.
    # Step 2 — Top: 1X2 must have a clear favourite. Favourite = lowest 1X2 odd.
    #   Clear = favourite odd <= 2.10 AND gap to second-lowest 1X2 odd >= 1.00.
    #   Contested / weak top (no clear favourite) = No Bet, even if Step 1 says Over 1.5.
    #   Example: Tottenham 1.83 / 3.82 / 4.72, P(total 0-1) 24.4% -> Over 1.5, actual 1-1.
    over15_p01 = None; over15_p2plus = None; over15_top_clear = None; over15_top_reason = ""
    over15_pick = "No bet"; over15_rule = "Over 1.5 — not enough data"
    if n_exact_a is not None and n_exact_b is not None and len(n_exact_a) >= 2 and len(n_exact_b) >= 2:
        _pa0 = n_exact_a[0]; _pa1 = n_exact_a[1]; _pb0 = n_exact_b[0]; _pb1 = n_exact_b[1]
        _p0 = _pa0 * _pb0
        _p1 = _pa0 * _pb1 + _pa1 * _pb0
        over15_p01 = _p0 + _p1
        over15_p2plus = 1.0 - over15_p01
    if n1x2 is not None and len(n1x2) == 3:
        _s = sorted(n1x2)
        _fav = _s[0]; _second = _s[1]
        _fav_odd = None
        # Favourite odd = the raw 1X2 odd that normalised to the lowest share. Recover from facts odds.
        try:
            _raw1x2 = [float(x) for x in (facts.get("odds_1x2") or [])]
            _fav_odd = min(_raw1x2) if _raw1x2 else None
            _second_odd = sorted(_raw1x2)[1] if len(_raw1x2) >= 2 else None
            _gap = (_second_odd - _fav_odd) if (_fav_odd is not None and _second_odd is not None) else None
            over15_top_clear = bool(_fav_odd is not None and _gap is not None and _fav_odd <= 2.10 and _gap >= 1.00)
            over15_top_reason = f"1X2 favourite {_fav_odd:.2f}, gap {_gap:.2f} to next" if _gap is not None else "1X2 missing"
        except Exception:
            over15_top_clear = None; over15_top_reason = "1X2 missing"
    if over15_p01 is not None and over15_top_clear is not None:
        if over15_p01 < 0.30 and over15_top_clear:
            over15_pick = "Over 1.5"
            over15_rule = f"Over 1.5 — P(total 0-1) {_pct(over15_p01)}% below 30% + clear favourite top ({over15_top_reason})"
        elif over15_p01 >= 0.30:
            over15_pick = "No bet"
            over15_rule = f"Over 1.5 — No Bet — P(total 0-1) {_pct(over15_p01)}% at/above 30% ({over15_top_reason})"
        else:
            over15_pick = "No bet"
            over15_rule = f"Over 1.5 — No Bet — P(total 0-1) {_pct(over15_p01)}% below 30% but top not clear ({over15_top_reason})"
    elif over15_p01 is None:
        over15_rule = "Over 1.5 — No Bet — Home/Away Team Goals missing, cannot work out P(total 0-1)"
    else:
        over15_rule = "Over 1.5 — No Bet — 1X2 missing, cannot check top"
    # ---- FAIL-CLOSED: any of the 4 numbers missing = No bet, not a guess ----
    if None in nums:
        missing = [n for n, v in [(f"{_hn} to score ({_hn} Over 0.5 / Home Team Goals 0)", a_over05), (f"{_an} to score ({_an} Over 0.5 / Away Team Goals 0)", b_over05), (f"{_hn} concedes (Home Team Clean Sheet Yes)", a_concedes), (f"{_an} concedes (Away Team Clean Sheet Yes)", b_concedes)] if v is None]
        picks_missing = [f"THE PICK: No bet — market missing — Missing: {', '.join(missing)}. Parser refused to guess."]
        return {"decision": "NO BET", "verdict": "No bet", "branch": "No bet", "a_state": "MIXED", "b_state": "MIXED", "joint_state": "No bet", "conn1": "MIXED", "conn2": "MIXED", "a_to_score": a_to_score, "b_to_score": b_to_score, "a_2plus": a_2plus, "b_2plus": b_2plus, "both": both_tts, "only_home": (n_tts[1] if n_tts and len(n_tts) >= 4 else None), "only_away": (n_tts[2] if n_tts and len(n_tts) >= 4 else None), "none_p": (n_tts[0] if n_tts and len(n_tts) >= 4 else None), "over25": over25, "lead2_yes": lead2_yes, "lead2_home": None, "lead2_away": None, "lie_2": 0, "lie2": None, "lie2_floor": None, "joint_survives_split": False, "joint_split_reasons": [], "predicted_shape": "Missing market", "shape": "Missing market", "shape_total": "Missing: " + ", ".join(missing), "label": None, "margin_pred": "-", "has_winning_margin": False, "strongest": None, "stronger_side": "No bet", "main_pick_label": picks_missing[0], "main_pick_decision": "No bet", "main_pick_pct": None, "main_pick_key": "no_bet_missing", "match_winner": _match_winner(a_over05, b_over05, a_concedes, b_concedes), "match_winner_status": "NO PICK", "match_winner_side": None, "picks": picks_missing, "decision_reason": "Missing: " + ", ".join(missing), "sections": {"a_state": "MIXED", "b_state": "MIXED", "joint_state": "No bet", "conn1": "MIXED", "conn2": "MIXED", "shape": "Missing market", "shape_total": "Missing: " + ", ".join(missing), "margin_pred": "-", "lie2": None, "lie2_floor": None, "a_to_score": a_to_score, "b_to_score": b_to_score, "a_exact": list(n_exact_a) if n_exact_a else None, "b_exact": list(n_exact_b) if n_exact_b else None, "a_2plus": a_2plus, "b_2plus": b_2plus, "both": both_tts, "a_over05": a_over05, "b_over05": b_over05, "a_concedes": a_concedes, "b_concedes": b_concedes, "a_3plus": a_3plus, "b_3plus": b_3plus, "added_3plus": added_3plus, "expected_over25": None, "added_flag": "missing", "both_agree": "unknown", "lie_note": "unknown", "clean_source": clean_source, "do_not": "Everything", "label": None, "rule": "Missing market", "four_numbers": nums}}
    # ---- SHAPE from the range of all 4 ----
    lo, hi = min(nums), max(nums)
    spread = hi - lo
    if all(0.70 <= v <= 0.81 for v in nums):
        shape = "TIGHT 70s"
    elif sum(1 for v in nums if v >= 0.90) >= 2 and sum(1 for v in nums if 0.50 <= v < 0.60) >= 2:
        shape = "SPLIT 90s + 50s"
    elif spread >= 0.25:
        shape = "SPLIT"
    elif spread <= 0.10:
        shape = "TIGHT"
    else:
        shape = "MIXED"
    # ---- THE PICK — rules in order ----
    n_below_65 = sum(1 for v in nums if v < 0.65)
    n_in_50s = sum(1 for v in nums if 0.50 <= v < 0.60)
    lows = sorted([v for v in nums if v < 0.65])
    highs = sorted([v for v in nums if v >= 0.65])
    # RED FLAG (Rubio + Ajax): exactly 2 lows, both effectively 60s (58% to 65%), and both highs 80%+ -> NOT Under. No Bet.
    # Ajax missed the old 60% line by 1.1% (Ajax concedes 58.9%, FC Den Bosch to score 59.8%) while both highs were 90%+.
    # 58% keeps Juventus (56.4%), Hilal (51.3%) and Al Ahli (57.0%) as Under — their lows are truly lower.
    red_flag = (len(lows) == 2 and len(highs) == 2
                and all(0.58 <= v < 0.65 for v in lows) and all(v >= 0.80 for v in highs))
    if all(0.70 <= v <= 0.81 for v in nums):
        # Rule 1 — TIGHT 70s = BTTS. No number below 70%, none above 81%.
        pick, rule = "BTTS", "Rule 1 — TIGHT 70s"
        shape, shape_total = "TIGHT 70s", f"All 4 in 70% to 81%, tight. {nums_txt}"
        main_key, main_pct = "both_score", both_tts if both_tts is not None else gg_yes
        do_not = "Winner, Over 2.5, Under 3.5, Margin, Only Home, Only Away"
    elif red_flag:
        # Red Flag beats Rule 3: 60s lows + 80s highs both sides means both teams can score.
        pick, rule = "No bet", "RED FLAG — 60s lows + 80s highs, not Under"
        shape, shape_total = "RED FLAG", f"RED FLAG — both lows in 60s, both highs 80%+. {nums_txt} — both sides can score, Under is wrong. No Bet."
        main_key, main_pct = "no_bet_red_flag", None
        do_not = "Everything"
    elif n_in_50s >= 1 or n_below_65 >= 2:
        # Rule 2 / Rule 3 — 50s number, or 2 numbers below 65% with at least one in the 50s = UNDER 3.5.
        # Never Under 2.5 from this logic.
        pick, rule = "Under 3.5", "Rule 2 — 50s number" if n_in_50s >= 1 else "Rule 3 — 2 numbers below 65%"
        if n_in_50s >= 1 and n_below_65 >= 2:
            rule = "Rule 2 + Rule 3 — 50s number, 2 numbers below 65%"
        shape_total = f"{rule}. {nums_txt} — total stays low."
        main_key, main_pct = "under35", under35
        do_not = "Winner, BTTS, Over 2.5, Margin, Only Home, Only Away"
    else:
        pick, rule = "No bet", "Neither — not TIGHT 70s, no 50s number, fewer than 2 numbers below 65%"
        shape_total = f"Neither tight nor 50s / split. {nums_txt}"
        main_key, main_pct = "no_bet", None
        do_not = "Everything"
    # LABEL only: "Both, by 1" when BTTS triggers. Not a pick, not a combination, does not mean + anything.
    shape_label = "Both, by 1" if pick == "BTTS" else None
    verdict = pick
    picks = [f"THE PICK: {pick}"]
    picks.append(f"4 numbers: {nums_txt}")
    picks.append(f"{rule} — Shape: {shape} (range {_pct(lo)}% to {_pct(hi)}%, spread {_pct(spread)}%)")
    picks.append(f"Over 1.5: {over15_pick} — {over15_rule}")
    if shape_label:
        picks.append(f"Label: {shape_label} — label only, not a pick, not a combination.")
    return {
        "decision": "BET" if pick != "No bet" else "NO BET",
        "verdict": verdict, "branch": verdict,
        "a_state": shape, "b_state": shape, "joint_state": pick,
        "conn1": shape, "conn2": shape,
        "a_to_score": a_to_score, "b_to_score": b_to_score, "a_2plus": a_2plus, "b_2plus": b_2plus,
        "both": both_tts, "only_home": (n_tts[1] if n_tts and len(n_tts) >= 4 else None),
        "only_away": (n_tts[2] if n_tts and len(n_tts) >= 4 else None),
        "none_p": (n_tts[0] if n_tts and len(n_tts) >= 4 else None),
        "over25": over25, "lead2_yes": lead2_yes, "lead2_home": None, "lead2_away": None,
        "lie_2": 0, "lie2": None, "lie2_floor": None,
        "joint_survives_split": True, "joint_split_reasons": [],
        "predicted_shape": shape, "shape": shape, "shape_total": shape_total,
        "label": shape_label,
        "margin_pred": "-", "has_winning_margin": bool(facts.get("odds_winning_margin")),
        "strongest": main_pct, "stronger_side": pick,
        "main_pick_label": picks[0] if picks else "", "main_pick_decision": verdict, "main_pick_pct": main_pct,
        "main_pick_key": main_key, "over15_pick": over15_pick, "over15_rule": over15_rule, "over15_p01": over15_p01, "over15_p2plus": over15_p2plus, "over15_top_clear": over15_top_clear, "over15_top_reason": over15_top_reason, "match_winner": _match_winner(a_over05, b_over05, a_concedes, b_concedes), "match_winner_status": _match_winner(a_over05, b_over05, a_concedes, b_concedes)["status"], "match_winner_side": _match_winner(a_over05, b_over05, a_concedes, b_concedes)["side"],
        "picks": picks, "decision_reason": f"{pick} — {rule}. {nums_txt}",
        "sections": {"a_state": shape, "b_state": shape, "joint_state": pick, "conn1": shape, "conn2": shape, "shape": shape, "shape_total": shape_total, "margin_pred": "-", "lie2": None, "lie2_floor": None,
          "a_to_score": a_to_score, "b_to_score": b_to_score, "a_exact": list(n_exact_a) if n_exact_a else None, "b_exact": list(n_exact_b) if n_exact_b else None, "a_2plus": a_2plus, "b_2plus": b_2plus, "both": both_tts,
          "a_over05": a_over05, "b_over05": b_over05, "a_concedes": a_concedes, "b_concedes": b_concedes,
          "a_3plus": a_3plus, "b_3plus": b_3plus, "added_3plus": added_3plus, "expected_over25": None, "added_flag": "not used — new logic uses 4 numbers only",
          "both_agree": "not used — new logic uses 4 numbers only", "lie_note": "not used — new logic uses 4 numbers only", "clean_source": clean_source, "do_not": do_not, "label": shape_label, "rule": rule, "four_numbers": nums, "over15_pick": over15_pick, "over15_rule": over15_rule, "over15_p01": over15_p01, "over15_p2plus": over15_p2plus, "over15_top_clear": over15_top_clear, "over15_top_reason": over15_top_reason, "match_winner": _match_winner(a_over05, b_over05, a_concedes, b_concedes)},
    }


# ---------------- Storage (same shell names) ----------------
def _as_list(v):
    # Supabase jsonb comes back as list/dict, SQLite comes back as str. Handle both, never crash.
    if v is None: return []
    if isinstance(v, list): return v
    if isinstance(v, str):
        try: return json.loads(v) if v.strip() else []
        except Exception: return []
    return []

def _as_dict(v):
    if v is None: return {}
    if isinstance(v, dict): return v
    if isinstance(v, str):
        try: return json.loads(v) if v.strip() else {}
        except Exception: return {}
    return {}

def _filt_from_db_row(m):
    picks = _as_list(m.get("picks"))
    _sec = _as_dict(m.get("sections"))
    _win = _winner_from_sections(_sec)
    return {"decision": m.get("decision") or "NO BET", "verdict": m.get("decision") or "NO BET",
            "match_winner": _win, "match_winner_status": _win["status"], "match_winner_side": _win["side"],
            "a_state": m.get("a_state"), "b_state": m.get("b_state"), "joint_state": m.get("joint_state"),
            "predicted_shape": m.get("predicted_shape"), "main_pick_label": m.get("main_pick_label") or (_as_list(m.get("picks"))[0].get("label") if _as_list(m.get("picks")) and isinstance(_as_list(m.get("picks"))[0], dict) else m.get("main_pick_label")),
            "main_pick_decision": m.get("main_pick_decision"), "main_pick_pct": m.get("main_pick_pct"),
            "picks": picks, "sections": _as_dict(m.get("sections"))}

def _find_existing_match(home, away, raw, kickoff_date=None):
    url, key = _supabase_cfg()
    if url and key:
        ok, _, rows = _sb_request("GET", f"/rest/v1/king_matches?select=id&home_team=eq.{home}&away_team=eq.{away}&order=id.desc&limit=1", key, url)
        if ok and isinstance(rows, list) and rows: return rows[0].get("id")
    return None

def save_match(facts, filt, raw):
    url, key = _supabase_cfg()
    row = {"home_team": facts.get("home_team"), "away_team": facts.get("away_team"),
           "league": facts.get("league") or "", "kickoff_date": facts.get("kickoff_date") or "",
           "kickoff_time": facts.get("kickoff_time") or "", "branch": filt.get("verdict"), "a_state": filt.get("a_state"),
           "b_state": filt.get("b_state"), "joint_state": filt.get("joint_state"),
           "lie_2": int(filt.get("lie_2") or 0), "predicted_shape": filt.get("predicted_shape"),
           "raw_paste": (raw or "")[:8000], "decision": filt.get("decision"),
           "decision_reason": filt.get("decision_reason") or "", "main_pick_key": filt.get("main_pick_key"),
           "main_pick_label": filt.get("main_pick_label"), "main_pick_decision": filt.get("main_pick_decision"),
           "main_pick_pct": filt.get("main_pick_pct"), "picks": json.dumps(filt.get("picks") or []),
           "sections": json.dumps(filt.get("sections") or {}), "is_deleted": 0}
    if url and key:
        ok, status, data = _sb_request("POST", "/rest/v1/king_matches", key, url, body=row)
        if ok and isinstance(data, list) and data: return data[0].get("id")
        st.error(f"Save failed — Supabase HTTP {status}: {str(data)[:500]}")
        return None
    conn = _get_db(); cur = conn.cursor()
    cols = ",".join(row.keys()); ph = ",".join(["?"]*len(row))
    cur.execute(f"INSERT INTO king_matches ({cols}) VALUES ({ph})", list(row.values()))
    conn.commit(); mid = cur.lastrowid; conn.close(); return mid

def load_matches(pending_only=False, settled_only=False):
    # Prematch only: pending_only = all saved rows (there is no settled concept anymore).
    # settled_only kept for shell compatibility, returns [].
    if settled_only: return []
    url, key = _supabase_cfg()
    if url and key:
        ok, _, rows = _sb_request("GET", "/rest/v1/king_matches?select=*&order=id.desc&limit=100", key, url)
        return rows if ok and isinstance(rows, list) else []
    conn = _get_db(); conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM king_matches WHERE is_deleted=0 ORDER BY id DESC LIMIT 100")]
    conn.close(); return rows

def _delete_match(mid):
    url, key = _supabase_cfg()
    if url and key:
        _sb_request("DELETE", f"/rest/v1/king_matches?id=eq.{mid}", key, url); return
    conn = _get_db(); conn.execute("UPDATE king_matches SET is_deleted=1 WHERE id=?", (mid,)); conn.commit(); conn.close()

# ---------------- Card (colour display restored) ----------------
def _verdict_color(v):
    v = (v or "").upper()
    if v in ("BEST", "PICK") or v.endswith(" WINS"): return "#0a7a3b", "#e6f7ec"
    if v == "LEAN": return "#9a6a00", "#fff7d6"
    return "#7a1f1f", "#fdecec"

def _state_color(s):
    s = (s or "").upper()
    if s == "STRONG": return "#0a7a3b"
    if s == "WEAK": return "#b42318"
    if s == "CAPPED": return "#b54708"
    if "OPEN" in s: return "#0a7a3b"
    if s == "CLOSED": return "#b42318"
    if s == "MIXED": return "#b54708"
    if "RED FLAG" in s: return "#b42318"
    if "TIGHT" in s: return "#0a7a3b"
    if "SPLIT" in s: return "#b42318"
    return "#475467"


def _side_data_line(side, filt, home=None, away=None):
    sec = filt.get("sections") or {}
    team = home if side == "A" else away
    if side == "A":
        ts, ex, two, st = sec.get("a_to_score"), sec.get("a_exact"), sec.get("a_2plus"), filt.get("a_state")
    else:
        ts, ex, two, st = sec.get("b_to_score"), sec.get("b_exact"), sec.get("b_2plus"), filt.get("b_state")
    if ts is None and not ex: return f"{team or side}: {st} — no numbers saved (old row, re-run PDF to see data)"
    def _p(x): return f"{round(float(x)*100,1)}%" if x is not None else "—"
    e0 = _p(ex[0]) if ex and len(ex) > 0 else "—"; e1 = _p(ex[1]) if ex and len(ex) > 1 else "—"
    gap = f"{abs(round(float(ex[0])*100,1)-round(float(ex[1])*100,1)):.1f}%" if ex and len(ex) > 1 else "—"
    if st == "CAPPED": why = "capped at 1 — 0 goals and 1 goal almost equal, 2+ is tiny, so this side is not expected to reach 2"
    elif st == "STRONG": why = "to score is high and 1 goal beats 0 goals, so 2+ is live"
    elif st == "WEAK": why = "to score is below a coin flip, so this side is not expected to score"
    else: why = ""
    heading = "Home Team Goals" if side == "A" else "Away Team Goals"
    suffix = f" — {why}" if why else ""
    return f"{team or side} — {heading}: 0 = {e0}, 1 = {e1} (gap {gap}), 2+ = {_p(two)} — {team or side} to score {_p(ts)} — {st}{suffix}"


def _save_actual(mid, hg, ag):
    url, key = _supabase_cfg()
    body = {"actual_home_goals": int(hg), "actual_away_goals": int(ag)}
    if url and key:
        ok, status, data = _sb_request("PATCH", f"/rest/v1/king_matches?id=eq.{mid}", key, url, body=body)
        if not ok: st.error(f"Save actual failed — HTTP {status}: {str(data)[:300]}")
        return ok
    conn = _get_db()
    try: conn.execute("ALTER TABLE king_matches ADD COLUMN actual_home_goals INTEGER")
    except Exception: pass
    try: conn.execute("ALTER TABLE king_matches ADD COLUMN actual_away_goals INTEGER")
    except Exception: pass
    conn.execute("UPDATE king_matches SET actual_home_goals=?, actual_away_goals=? WHERE id=?", (int(hg), int(ag), mid)); conn.commit(); conn.close(); return True

def _card_html(m, filt, settled=False):
    home = m.get("home_team") or "?"; away = m.get("away_team") or "?"
    # COMPLETE logic drives the header, not Branch 1 alone:
    # Branch 1 No Bet + Branch 2 PICK = header is the winner, never NO BET.
    _win0 = _winner_from_sections((filt.get("sections") or {}))
    _b1 = filt.get("joint_state") or filt.get("main_pick_decision") or "No bet"
    if _win0.get("status") == "PICK" and _b1 in ("No bet", "NO BET", "No Bet"):
        verdict = f"{_team_for_side(_win0.get('side'), home, away)} WINS"
    else:
        verdict = filt.get("verdict") or filt.get("decision") or "NO BET"
    vc, vbg = _verdict_color(verdict)
    shape = filt.get("predicted_shape") or "-"
    sec = filt.get("sections") or {}
    label = filt.get("label") or sec.get("label")
    label_chip = f"""<span style="background:#fffaeb;color:#b54708;padding:5px 10px;border-radius:999px;font-weight:700;">Label: {label}</span>""" if label else ""
    a_c = _state_color(filt.get("a_state")); b_c = _state_color(filt.get("b_state")); j_c = _state_color(filt.get("joint_state"))
    # Picks: old format is dicts with many junk fields. Show ONLY relevant info:
    # label + pct + decision + confidence. Hide a_pct, b_pct, avg_pct, league_pct, is_main,
    # is_implied, implied_note, category_key, field, outcome — they mean nothing on the card.
    def _pick_line(pp):
        if isinstance(pp, dict):
            label = pp.get('label') or pp.get('main_pick_label') or ''
            pct_v = pp.get('pct')
            dec = pp.get('decision') or ''
            conf = pp.get('confidence') or ''
            parts = [label]
            if pct_v is not None: parts.append(f"{pct_v}%")
            if dec: parts.append(dec)
            txt = " — ".join([x for x in parts if x])
            if conf and conf not in txt: txt = f"{txt} · {conf}" if txt else conf
            return _with_team_names(txt or str(pp), home, away)
        return _with_team_names(str(pp), home, away)
    _raw_picks = list(filt.get("picks") or [])
    if _win0.get("status") == "PICK" and _b1 in ("No bet", "NO BET", "No Bet"):
        # Drop Branch 1's "THE PICK: No bet" line — complete logic has a pick, so NO BET must not show as THE PICK.
        _raw_picks = [pp for pp in _raw_picks if "THE PICK: No bet" not in str(_pick_line(pp))]
        _raw_picks = [f"THE PICK: {_team_for_side(_win0.get('side'), home, away)} wins (Match Winner)"] + _raw_picks
    picks_html = "".join([f"<div style='background:#f2f4f7;border-left:4px solid #6941c6;padding:8px 10px;border-radius:8px;margin:6px 0;color:#101828;'>{_pick_line(p)}</div>" for p in _raw_picks])
    # No leading newline / indent: Markdown reads an indented block as code and shows the tail as raw HTML.
    # No <br> between the A and B lines: two stacked divs instead. No &nbsp;.
    return f"""<div style="border:1px solid #d0d5dd;border-radius:16px;overflow:hidden;margin:14px 0;background:#fff;box-shadow:0 4px 16px rgba(16,24,40,0.08);">
<div style="background:linear-gradient(90deg,#101828,#6941c6,#12b76a);padding:14px 18px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
<div style="font-size:20px;font-weight:800;">{home} <span style="opacity:.7;font-weight:400;">vs</span> {away}</div>
<div style="background:{vbg};color:{vc};padding:6px 12px;border-radius:999px;font-weight:800;font-size:13px;">{verdict}</div>
</div>
<div style="padding:16px 18px;">
<div style="display:flex;gap:8px;flex-wrap:wrap;">
<span style="background:#eef4ff;color:#3538cd;padding:5px 10px;border-radius:999px;font-weight:700;">{home}: <span style="color:{a_c};">{filt.get('a_state')}</span></span>
<span style="background:#fef0c7;color:#b54708;padding:5px 10px;border-radius:999px;font-weight:700;">{away}: <span style="color:{b_c};">{filt.get('b_state')}</span></span>
<span style="background:#d1fadf;color:#027a48;padding:5px 10px;border-radius:999px;font-weight:700;">Joint: <span style="color:{j_c};">{filt.get('joint_state')}</span></span>
<span style="background:#f4ebff;color:#6941c6;padding:5px 10px;border-radius:999px;font-weight:700;">Shape: {shape}</span>
{label_chip}
</div>
<div style="margin-top:10px;color:#344054;font-size:14px;">{_side_data_line("A", filt, home, away)}</div>
<div style="color:#344054;font-size:14px;">{_side_data_line("B", filt, home, away)}</div>
<div style="margin-top:12px;color:#475467;">{home} Conn: <b style="color:{_state_color(sec.get('conn1'))};">{sec.get('conn1')}</b> | {away} Conn: <b style="color:{_state_color(sec.get('conn2'))};">{sec.get('conn2')}</b></div>
<div style="margin-top:6px;background:#f9fafb;border-radius:10px;padding:10px 12px;color:#344054;">{_with_team_names(sec.get('shape_total',''), home, away)}</div>
<div style="margin-top:6px;color:#475467;">Margin: {sec.get('margin_pred','')}</div>
<div style="margin-top:10px;">{picks_html}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#101828;"><b>Match Winner — Branch 2 of the complete logic:</b> {_winner_line_team(_winner_from_sections(sec), home, away)}</div><div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#101828;"><b>{_complete_logic(filt, home, away)}</b></div>
</div>
</div>"""


# ---------------- Performance card ----------------
# Completed match only. Shows a snippet of the prematch card + the input (actual) score
# + post-analysis data. Actual is log only — never feeds the logic.

def _perf_winner_note(win, ah_i, aa_i, home=None, away=None):
    # Grade ONLY the Match Winner pick (Branch 2) against the actual. Post-analysis only. Never feeds logic.
    if not win or win.get("status") != "PICK":
        return ""
    side = win.get("side")
    team = _team_for_side(side, home, away)
    actual = "A" if ah_i > aa_i else ("B" if aa_i > ah_i else "Draw")
    if actual == "Draw":
        return " Result: Draw — winner pick did not win (side did not lose)."
    if actual == side:
        return f" Result: WIN — {team} won."
    return f" Result: LOSS — {_team_for_side(actual, home, away)} won, not {team}."

def _perf_card_html(m, filt):
    home = m.get("home_team") or "?"; away = m.get("away_team") or "?"
    sec = filt.get("sections") or {}
    pick = filt.get("joint_state") or m.get("branch") or filt.get("main_pick_decision") or "-"
    shape = filt.get("predicted_shape") or "-"
    rule = sec.get("rule") or "-"
    ah = m.get("actual_home_goals"); aa = m.get("actual_away_goals")
    try: ah_i, aa_i = int(ah), int(aa)
    except Exception: ah_i, aa_i = 0, 0
    total = ah_i + aa_i
    btts_actual = (ah_i > 0 and aa_i > 0)
    under35_actual = (total <= 3)
    # Grade the pick against the actual — post-analysis only.
    if pick == "BTTS":
        grade, gbg, gfg = ("WIN", "#d1fadf", "#027a48") if btts_actual else ("LOSS", "#fdecec", "#b42318")
        grade_note = "BTTS — both scored." if btts_actual else "BTTS — one side scored 0."
    elif pick == "Under 3.5":
        grade, gbg, gfg = ("WIN", "#d1fadf", "#027a48") if under35_actual else ("LOSS", "#fdecec", "#b42318")
        grade_note = f"Under 3.5 — total {total}." if under35_actual else f"Under 3.5 — total {total}, over."
    elif "RED FLAG" in (shape or "").upper() or "RED FLAG" in (rule or "").upper():
        if not under35_actual:
            grade, gbg, gfg = "RED FLAG SAVED", "#d1fadf", "#027a48"
            grade_note = f"Red Flag — No Bet saved an Under loss. Total {total}."
        else:
            grade, gbg, gfg = "RED FLAG — NO BET", "#f2f4f7", "#344054"
            grade_note = f"Red Flag — No Bet by the guard. Under would have won (total {total})."
    else:
        grade, gbg, gfg = "NO BET", "#f2f4f7", "#344054"
        grade_note = "No pick to grade — log only."
    # 4 numbers from stored sections (old rows may not have them).
    _n = [sec.get("a_over05"), sec.get("b_over05"), sec.get("a_concedes"), sec.get("b_concedes")]
    if all(v is not None for v in _n):
        nums_line = f"{home} to score {_pct(_n[0])}%, {away} to score {_pct(_n[1])}%, {home} concedes {_pct(_n[2])}%, {away} concedes {_pct(_n[3])}%"
    else:
        nums_line = _with_team_names(sec.get("shape_total") or "", home, away)
    return f"""<div style="border:1px solid #d0d5dd;border-radius:16px;overflow:hidden;margin:14px 0;background:#fff;box-shadow:0 4px 16px rgba(16,24,40,0.08);">
<div style="background:linear-gradient(90deg,#101828,#6941c6,#12b76a);padding:14px 18px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
<div style="font-size:20px;font-weight:800;">{home} <span style="opacity:.7;font-weight:400;">vs</span> {away}</div>
<div style="display:flex;gap:8px;align-items:center;">
<span style="background:#fff;color:#101828;padding:6px 12px;border-radius:999px;font-weight:800;font-size:15px;">Actual {ah_i} — {aa_i}</span>
<span style="background:{gbg};color:{gfg};padding:6px 12px;border-radius:999px;font-weight:800;font-size:13px;">{grade}</span>
</div>
</div>
<div style="padding:16px 18px;">
<div style="display:flex;gap:8px;flex-wrap:wrap;">
<span style="background:#eef4ff;color:#3538cd;padding:5px 10px;border-radius:999px;font-weight:700;">Pick: {pick}</span>
<span style="background:#f4ebff;color:#6941c6;padding:5px 10px;border-radius:999px;font-weight:700;">Shape: {shape}</span>
<span style="background:#fffaeb;color:#b54708;padding:5px 10px;border-radius:999px;font-weight:700;">Rule: {rule}</span>
</div>
<div style="margin-top:10px;color:#344054;font-size:14px;">{_side_data_line("A", filt, home, away)}</div>
<div style="color:#344054;font-size:14px;">{_side_data_line("B", filt, home, away)}</div>
<div style="margin-top:10px;background:#f9fafb;border-radius:10px;padding:10px 12px;color:#344054;">{nums_line}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#101828;"><b>Match Winner — Branch 2 of the complete logic:</b> {_winner_line_team(_winner_from_sections(sec), home, away)}{_perf_winner_note(_winner_from_sections(sec), ah_i, aa_i, home, away)}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#101828;"><b>Post-analysis (actual is log only):</b> Total {total} | BTTS {'Yes' if btts_actual else 'No'} | Under 3.5 {'Yes' if under35_actual else 'No'}</div>
<div style="background:#f2f4f7;border-radius:10px;padding:0 12px 10px 12px;color:#101828;">{grade_note}</div>
</div>
</div>"""


# ---------------- UI (same tabs / layout as before) ----------------
st.set_page_config(page_title="KING", layout="wide")
st.markdown("<style>.stApp{background:linear-gradient(180deg,#f9fafb 0%,#eef4ff 100%);} h1{color:#101828;} .stTabs [data-baseweb=\"tab\"]{font-weight:700;} div[data-testid=\"stButton\"] button{background:#6941c6;color:#fff;border:none;} div[data-testid=\"stButton\"] button:hover{background:#53389e;color:#fff;}</style>", unsafe_allow_html=True)
st.title("KING")
st.caption("SOCCERSTATKING LOGIC — Tight 70s = BTTS. 50s number = Under 3.5. Neither = No Bet. Prematch only.")
tab_new, tab_pending, tab_perf, tab_lab, tab_supabase = st.tabs(["New", "Pending", "Performance", "Lab", "Supabase"])
with tab_new:
    pdf = st.file_uploader("SportyBet PDF", type=["pdf"], label_visibility="collapsed", key="pdf_new")
    pdf_text = extract_pdf_text(pdf.getvalue()) if pdf is not None else ""
    if pdf is not None and not pdf_text.strip() and LAST_PDF_ERROR:
        st.warning("Could not read this PDF. Reason: " + LAST_PDF_ERROR)
    # Paste box stays EMPTY unless you paste: putting the whole PDF text in
    # it re-sends ~14 pages on every rerun and re-triggers extraction.
    raw_in = st.text_area("Input (fallback — paste SportyBet page text)", height=120, label_visibility="collapsed", placeholder="Paste SportyBet page text here only if you have no PDF", key="paste_new")
    run_text = (pdf_text.strip() if pdf_text.strip() else raw_in.strip())
    if st.button("Run BEST", type="primary") and run_text:
        facts = parse_filter_data(run_text.strip()); filt = compute_agreement(facts)
        st.session_state["last_eval"] = {"facts": facts, "filt": filt, "raw": run_text.strip(), "auto_saved_id": None, "auto_save_msg": ""}
        if filt.get("decision") == "BET":
            existing = _find_existing_match(facts.get("home_team"), facts.get("away_team"), run_text.strip(), kickoff_date=facts.get("kickoff_date"))
            if existing:
                st.session_state["last_eval"]["auto_saved_id"] = existing
                st.session_state["last_eval"]["auto_save_msg"] = f"Stored — already saved (id {existing}). Run it again anytime, no duplicate created."
            else:
                mid = save_match(facts, filt, run_text.strip())
                st.session_state["last_eval"]["auto_saved_id"] = mid
                st.session_state["last_eval"]["auto_save_msg"] = f"Auto-saved to Pending (id {mid}) in Supabase king_matches."
    if st.session_state.get("last_eval"):
        ev = st.session_state["last_eval"]; facts = ev["facts"]; filt = ev["filt"]
        if not facts.get("home_team"): st.warning("Could not read team names from (A)/(B) lines.")
        tmp = {"home_team": facts.get("home_team"), "away_team": facts.get("away_team")}
        st.markdown(_card_html(tmp, filt, settled=False), unsafe_allow_html=True)
        if filt.get("decision") == "BET":
            if ev.get("auto_save_msg"): st.success(ev["auto_save_msg"] + " Open Pending to see it.")
        else:
            st.info("No Main — not auto-saved. Save it anyway for monitoring?")
            if ev.get("stored_msg"): st.success(ev["stored_msg"])
            if st.button("Save anyway to Pending", key="save_new"):
                existing = _find_existing_match(facts.get("home_team"), facts.get("away_team"), ev["raw"], kickoff_date=facts.get("kickoff_date"))
                if existing: st.session_state["last_eval"]["stored_msg"] = f"Stored — already saved (id {existing}). Run it again anytime, no duplicate created."
                else:
                    mid = save_match(facts, filt, ev["raw"])
                    st.session_state["last_eval"]["stored_msg"] = f"Stored — saved to Pending (id {mid}) in Supabase king_matches."
                st.rerun()
with tab_pending:
    st.markdown("### Pending matches (from Supabase king_matches — prematch only)")
    st.caption("Only matches with NO actual score yet. Once you save an actual score, the match leaves Pending and moves to Performance.")
    _pending_loaded = bool(st.session_state.get("show_pending"))
    if not _pending_loaded:
        if st.button("Load Pending matches", key="load_pending"):
            st.session_state["show_pending"] = True; st.rerun()
        st.info("Pending is not loaded until you press Load — New does not wait on it.")
        pending = []
    else:
        pending = [m for m in load_matches(pending_only=True) if m.get("actual_home_goals") is None or m.get("actual_away_goals") is None]
    if pending:
        if st.button("Remove duplicate rows — keep newest per fixture", key="dedup_pending"):
            _seen = {}; _dups = []
            for _m in pending:
                _k = (_norm_team(_m.get("home_team")), _norm_team(_m.get("away_team")), _m.get("kickoff_date"))
                if _k in _seen: _dups.append(_m["id"])
                else: _seen[_k] = _m["id"]
            for _did in _dups: _delete_match(_did)
            st.success(f"Removed {len(_dups)} duplicate row(s), kept the newest per fixture.") if _dups else st.info("No duplicates found.")
            st.rerun()
    if not pending and _pending_loaded: st.info("No pending matches.")
    for m in pending:
        filt = _filt_from_db_row(m)
        st.markdown(_card_html(m, filt, settled=False), unsafe_allow_html=True)
        _ah = m.get("actual_home_goals"); _aa = m.get("actual_away_goals")
        if _ah is not None and _aa is not None:
            st.write(f"Actual (logged): {m.get('home_team')} {_ah} — {_aa} {m.get('away_team')}  ·  Predicted shape: {filt.get('predicted_shape')}")
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1: _hg = st.number_input("Actual home goals", min_value=0, max_value=20, value=int(_ah) if _ah is not None else 0, key=f"ah_{m['id']}")
        with c2: _ag = st.number_input("Actual away goals", min_value=0, max_value=20, value=int(_aa) if _aa is not None else 0, key=f"aa_{m['id']}")
        with c3:
            st.write("")
            if st.button("Save actual score", key=f"save_actual_{m['id']}"):
                _save_actual(m['id'], _hg, _ag); st.rerun()
        if st.button("Delete", key=f"del_{m['id']}"):
            _delete_match(m["id"]); st.rerun()

with tab_perf:
    st.markdown("### Performance — prematch only")
    st.caption("Matches that left Pending because an actual score was entered. Pending = no actual yet, Performance = actual entered.")
    _perf_loaded = bool(st.session_state.get("show_perf"))
    if not _perf_loaded:
        if st.button("Load Performance", key="load_perf"):
            st.session_state["show_perf"] = True; st.rerun()
        st.info("Performance is not loaded until you press Load — New does not wait on it.")
        _all = []
    else:
        _all = load_matches(pending_only=False)
    # YOUR RULE: Performance = only matches with an actual score. Pending (no actual) never appears here.
    _all = [m for m in _all if m.get("actual_home_goals") is not None and m.get("actual_away_goals") is not None]
    if not _all and _perf_loaded:
        st.info("No matches in Performance yet. Enter an actual score in Pending and it will appear here.")
    elif _perf_loaded:
        from collections import Counter
        _v = Counter([ (m.get("decision") or m.get("verdict") or "NO BET") for m in _all ])
        _s = Counter([ (m.get("predicted_shape") or "-") for m in _all ])
        _a = Counter([ (m.get("a_state") or "-") for m in _all ])
        _b = Counter([ (m.get("b_state") or "-") for m in _all ])
        _j = Counter([ (m.get("joint_state") or "-") for m in _all ])
        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown("**By Verdict**")
            for k,v in _v.most_common(): st.write(f"{k}: {v}")
            st.markdown(f"**Total saved:** {len(_all)}")
        with c2:
            st.markdown("**By Shape**")
            for k,v in _s.most_common(): st.write(f"{k}: {v}")
        with c3:
            st.markdown("**By A / B / Joint**")
            st.write("A: " + ", ".join([f"{k} {v}" for k,v in _a.most_common()]))
            st.write("B: " + ", ".join([f"{k} {v}" for k,v in _b.most_common()]))
            st.write("Joint: " + ", ".join([f"{k} {v}" for k,v in _j.most_common()]))
        _logged = [m for m in _all if m.get("actual_home_goals") is not None and m.get("actual_away_goals") is not None]
        # Completed matches as display cards: prematch snippet + input (actual) score + post-analysis.
        # Actual is log only — never feeds the logic.
        if _logged:
            st.markdown(f"**Completed:** {len(_logged)} / {len(_all)} matches have an actual score entered in Pending.")
            for m in _logged:
                _pf = _filt_from_db_row(m)
                st.markdown(_perf_card_html(m, _pf), unsafe_allow_html=True)

with tab_lab:
    st.markdown("### Lab — test without saving")
    lab_pdf = st.file_uploader("SportyBet PDF (Lab)", type=["pdf"], label_visibility="collapsed", key="pdf_lab")
    lab_pdf_text = extract_pdf_text(lab_pdf.getvalue()) if lab_pdf is not None else ""
    if lab_pdf is not None and not lab_pdf_text.strip() and LAST_PDF_ERROR:
        st.warning("Could not read this PDF. Reason: " + LAST_PDF_ERROR)
    text_in = st.text_area("Text dump (fallback — paste if no PDF)", height=120, label_visibility="collapsed", key="lab_input")
    if lab_pdf_text.strip(): text_in = lab_pdf_text
    if text_in.strip():
        facts = parse_filter_data(text_in.strip()); filt = compute_agreement(facts)
        tmp = {"home_team": facts.get("home_team"), "away_team": facts.get("away_team")}
        st.markdown(_card_html(tmp, filt, settled=False), unsafe_allow_html=True)
with tab_supabase:
    st.markdown("### Supabase connection test")
    st.caption("Saving / Saved all use Supabase king_matches when configured (SQLite king.db is only a fallback if Supabase is not configured).")
    url, key = _supabase_cfg()
    st.write(f"**URL configured:** {'Yes' if url else 'No'} — `{url or 'not set'}`")
    st.write(f"**Key configured:** {'Yes — hidden' if key else 'No — not set'}")
    st.write(f"**Table tested:** `king_matches`")
    if st.button("Test Supabase connection", type="primary"):
        ok, status, detail = _supabase_test(url, key)
        if ok: st.success(status)
        else: st.error(status)
        st.code(detail)
        if not url or not key:
            st.info("Set SUPABASE_URL and SUPABASE_KEY in your environment or Streamlit secrets, then press Test again.")
