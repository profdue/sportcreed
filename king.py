
"""
king.py — Prematch only.
Logic — Favourite Concedes. One question: Will the favourite concede at least one goal?
If Yes -> Bet: Favourite Clean Sheet No. If No -> No Bet.
Raw odds only. No averaging. No normalising. No other markets. These 4, in this order:
1) Favourite Win to Nil No < 1.70 | 2) None > 10.00 | 3) Both Teams < 1.80 | 4) Over 1.5 < 1.30.
All 4 must pass. One fail = No Bet. Thresholds strict: 1.70 Pass / 1.71 Fail, 10.00 Fail / 10.01 Pass, 1.80 Fail / 1.79 Pass, 1.30 Fail / 1.29 Pass.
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

def _parse_win_to_nil(text, side):
    # Full-time only. "Home/Away Team to Win to Nil" also appears as 1st Half / 2nd Half
    # blocks. The half blocks have a "1st Half" / "2nd Half" line right before the header.
    # The full-time block does not. Fail-closed: no full-time block = None.
    # Paginated PDFs split the header and its odds across pages: after the header there
    # can be navigation / page-footer lines before the "Yes / No" pair appears.
    # So scan ahead (up to the next Win to Nil header) for the first Yes/No pair, instead of
    # only the next 10 lines.
    lines = (text or "").splitlines()
    pat = rf"^{side} Team to Win to Nil\s*$"
    for idx, ln in enumerate(lines):
        if not _re.search(pat, ln.strip(), _re.I):
            continue
        prev = " ".join(lines[max(0, idx-2):idx])
        if "1st Half" in prev or "2nd Half" in prev or "Half-time" in prev:
            continue
        # Collect lines until the next Win to Nil header (either side) or 80 lines.
        buf = []
        for j in range(idx+1, min(len(lines), idx+81)):
            lj = lines[j].strip()
            if _re.search(r"Team to Win to Nil\s*$", lj, _re.I):
                break
            buf.append(lines[j])
        # Try odd-line/label-line layout: "2.40" / "Yes" / "1.58" / "No"
        pairs = _pairs_from_lines(buf)[:2]
        d = _pairs_to_dict(pairs)
        if all(k in d for k in ("Yes", "No")):
            return [d["Yes"], d["No"]]
        # Try same-line layout: "Yes 2.40 No 1.58" / "2.40 Yes 1.58 No"
        joined = " ".join(buf)
        m = _re.search(r"Yes\s+(\d+\.\d+)\s+No\s+(\d+\.\d+)", joined)
        if m:
            return [float(m.group(1)), float(m.group(2))]
        m = _re.search(r"(\d+\.\d+)\s+Yes\s+(\d+\.\d+)\s+No", joined)
        if m:
            return [float(m.group(1)), float(m.group(2))]
    return None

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
    facts["odds_over15"] = _parse_over_under(t, "1.5")
    facts["odds_win_nil_home"] = _parse_win_to_nil(t, "Home")
    facts["odds_win_nil_away"] = _parse_win_to_nil(t, "Away")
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

# ---------------- LOGIC ONLY — Favourite Concedes ----------------
# Prematch only. No result, no score, no goal time goes back into logic. Log is separate.
# One question: Will the favourite concede at least one goal?
# If Yes -> Bet: Favourite Clean Sheet No. If No -> No Bet.
# Step 1 — Favourite = lowest price in 1X2. If Home and Away within 0.05, no clear favourite: test both, both must pass.
# Step 2 — 4 numbers, RAW odds, same team throughout, never mix Home and Away. No averaging. No normalising.
#   1) Favourite Win to Nil No < 1.70 | 2) None (Teams to Score) > 10.00 | 3) Both Teams (Teams to Score) < 1.80 | 4) Over 1.5 < 1.30
# Step 3 — All 4 must pass. One fail = No Bet. Thresholds strict, no rounding, no close enough.
# Step 4 — Chain: favourite won't win to nil + 0-0 won't happen + both will score + at least 2 goals -> favourite concedes.
# Step 5 — Bet: Favourite Clean Sheet No (Home Team Clean Sheet No if favourite is Home, Away Team Clean Sheet No if Away).
#   If any fail: No Bet. Do not bet the other side. Do not bet Clean Sheet Yes. Do not bet Under.
# NOT value betting. NOT winner picking. NOT Over 2.5. NOT BTTS. NOT a combination. One bet, one market.

# Rule: one side to score >= 80% AND to-score gap >= 20 AND concedes gap >= 20 -> that side wins.
# CLOSE TO 20: candidate >= 80% AND both gaps >= 15 but NOT both >= 20 -> flagged, still NO pick.
def _match_winner(a_to_score=None, b_to_score=None, a_concedes=None, b_concedes=None):
    # Branch 2 removed. Favourite Concedes is the only logic. Kept for shell compatibility.
    return {"status": "NO PICK", "side": None, "to_score_gap": None, "concedes_gap": None, "line": "Match Winner: Not used — Favourite Concedes is the only logic."}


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
    # Favourite Concedes is the only logic. No Branch 2.
    sec = (filt or {}).get("sections") or {}
    rule = sec.get("rule") or ""
    pick = (filt or {}).get("joint_state") or "No Bet"
    if pick and pick not in ("No Bet", "NO BET", "No bet"):
        return f"FAVOURITE CONCEDES: BET — {pick} — {rule}"
    return f"FAVOURITE CONCEDES: NO BET — {rule}"

def compute_agreement(facts):
    # Favourite Concedes — RAW odds only. No normalising. No averaging. No other markets.
    home = facts.get("home_team") or "Home"
    away = facts.get("away_team") or "Away"
    odds_1x2 = facts.get("odds_1x2")
    odds_over15 = facts.get("odds_over15")
    odds_tts = facts.get("odds_teams_to_score")
    win_nil_home = facts.get("odds_win_nil_home")
    win_nil_away = facts.get("odds_win_nil_away")
    clean_home = facts.get("odds_clean_a")
    clean_away = facts.get("odds_clean_b")

    def _missing_result(missing):
        picks_missing = [f"THE PICK: No Bet — market missing — Missing: {', '.join(missing)}. Parser refused to guess."]
        return {"decision": "NO BET", "verdict": "No Bet", "branch": "No Bet",
                "a_state": "Missing market", "b_state": "Missing market", "joint_state": "No Bet",
                "conn1": "Missing market", "conn2": "Missing market",
                "a_to_score": None, "b_to_score": None, "a_2plus": None, "b_2plus": None,
                "both": None, "only_home": None, "only_away": None, "none_p": None,
                "over25": None, "lead2_yes": None, "lead2_home": None, "lead2_away": None,
                "lie_2": 0, "lie2": None, "lie2_floor": None,
                "joint_survives_split": False, "joint_split_reasons": [],
                "predicted_shape": "Missing market", "shape": "Missing market",
                "shape_total": "Missing: " + ", ".join(missing), "label": None,
                "margin_pred": "-", "has_winning_margin": False, "strongest": None,
                "stronger_side": "No Bet", "main_pick_label": picks_missing[0],
                "main_pick_decision": "No Bet", "main_pick_pct": None, "main_pick_key": "no_bet_missing",
                "over15_pick": "No Bet", "over15_rule": "Missing market",
                "picks": picks_missing, "decision_reason": "Missing: " + ", ".join(missing),
                "sections": {"a_state": "Missing market", "b_state": "Missing market", "joint_state": "No Bet",
                             "conn1": "Missing market", "conn2": "Missing market", "shape": "Missing market",
                             "shape_total": "Missing: " + ", ".join(missing), "margin_pred": "-",
                             "lie2": None, "lie2_floor": None, "a_to_score": None, "b_to_score": None,
                             "a_exact": None, "b_exact": None, "a_2plus": None, "b_2plus": None, "both": None,
                             "a_over05": None, "b_over05": None, "a_concedes": None, "b_concedes": None,
                             "a_3plus": None, "b_3plus": None, "added_3plus": None, "expected_over25": None,
                             "added_flag": "not used", "both_agree": "not used", "lie_note": "not used",
                             "clean_source": "Missing market", "do_not": "Everything", "label": None,
                             "rule": "Missing market", "four_numbers": [],
                             "fav_side": None, "fav_team": None, "fav_odd": None,
                             "fav_win_nil_no": None, "fav_none": None, "fav_both": None, "fav_over15": None,
                             "fav_clean_sheet_no": None, "fav_checks": []}}

    # ---- Fail-closed: any core market missing = No Bet ----
    if not odds_1x2 or len(odds_1x2) < 3:
        return _missing_result(["1X2"])
    if not odds_over15 or len(odds_over15) < 2:
        return _missing_result(["Over 1.5 (Over/Under)"])
    if not odds_tts or len(odds_tts) < 4:
        return _missing_result(["Teams to Score"])
    h_odd, d_odd, a_odd = float(odds_1x2[0]), float(odds_1x2[1]), float(odds_1x2[2])
    over15_odd = float(odds_over15[0])  # Over 1.5 price
    none_odd = float(odds_tts[0])       # Teams to Score — None
    both_odd = float(odds_tts[3])       # Teams to Score — Both teams (NOT BTTS Yes/No)
    # Safe: a side not tested may be missing — per-side check above already returned if a tested side is missing.
    win_nil_home_no = float(win_nil_home[1]) if win_nil_home and len(win_nil_home) >= 2 else None
    win_nil_away_no = float(win_nil_away[1]) if win_nil_away and len(win_nil_away) >= 2 else None
    clean_home_no = float(clean_home[1]) if clean_home and len(clean_home) >= 2 else None  # Home Team Clean Sheet No — bet price if favourite is Home
    clean_away_no = float(clean_away[1]) if clean_away and len(clean_away) >= 2 else None  # Away Team Clean Sheet No — bet price if favourite is Away

    # ---- Step 1 — Favourite = lowest 1X2 price ----
    # Near-equal Home/Away (within 0.05) = no clear favourite: test both, both must pass.
    if abs(h_odd - a_odd) <= 0.05:
        fav_mode = "NO_FAVOURITE"
        sides = ["Home", "Away"]
        fav_team = f"{home} + {away}"
        fav_odd = None
    elif h_odd < a_odd:
        fav_mode = "Home"
        sides = ["Home"]
        fav_team = home
        fav_odd = h_odd
    else:
        fav_mode = "Away"
        sides = ["Away"]
        fav_team = away
        fav_odd = a_odd

    # Fail-closed, but only for the sides actually tested: if the favourite is Home,
    # a missing Away Win to Nil / Away Clean Sheet must NOT block the bet (and vice versa).
    # No-favourite = both sides tested, so both must be present.
    _missing = []
    if "Home" in sides:
        if not win_nil_home or len(win_nil_home) < 2:
            _missing.append("Home Team to Win to Nil")
        if not clean_home or len(clean_home) < 2:
            _missing.append("Home Team Clean Sheet")
    if "Away" in sides:
        if not win_nil_away or len(win_nil_away) < 2:
            _missing.append("Away Team to Win to Nil")
        if not clean_away or len(clean_away) < 2:
            _missing.append("Away Team Clean Sheet")
    if _missing:
        return _missing_result(_missing)

    # ---- Step 2 + 3 — The 4 numbers per side, strict thresholds ----
    # 1) Win to Nil No < 1.70 | 2) None > 10.00 | 3) Both < 1.80 | 4) Over 1.5 < 1.30
    # Strict: 1.70 Pass / 1.71 Fail, 10.00 Fail / 10.01 Pass, 1.80 Fail / 1.79 Pass, 1.30 Fail / 1.29 Pass.
    checks = []  # one dict per tested side
    for side in sides:
        wtn_no = win_nil_home_no if side == "Home" else win_nil_away_no
        c1 = wtn_no < 1.70
        c2 = none_odd > 10.00
        c3 = both_odd < 1.80
        c4 = over15_odd < 1.30
        checks.append({"side": side, "team": home if side == "Home" else away,
                       "win_nil_no": wtn_no, "none": none_odd, "both": both_odd, "over15": over15_odd,
                       "c1": c1, "c2": c2, "c3": c3, "c4": c4, "passes": (c1 and c2 and c3 and c4)})

    all_pass = all(c["passes"] for c in checks)
    failed = [c for c in checks if not c["passes"]]

    # ---- Step 4 — Chain text (one story, not 4 separate checks) ----
    if fav_mode == "NO_FAVOURITE":
        fav_line = f"No clear favourite — 1X2 Home {h_odd:.2f} vs Away {a_odd:.2f} within 0.05. Tested both teams. Both must pass."
    else:
        fav_line = f"Favourite: {fav_team} @ {fav_odd:.2f} (1X2 Home {h_odd:.2f} / Draw {d_odd:.2f} / Away {a_odd:.2f})."

    def _check_line(c):
        parts = [
            f"Win to Nil No {c['win_nil_no']:.2f} {'PASS' if c['c1'] else 'FAIL'} (< 1.70)",
            f"None {c['none']:.2f} {'PASS' if c['c2'] else 'FAIL'} (> 10.00)",
            f"Both Teams {c['both']:.2f} {'PASS' if c['c3'] else 'FAIL'} (< 1.80)",
            f"Over 1.5 {c['over15']:.2f} {'PASS' if c['c4'] else 'FAIL'} (< 1.30)",
        ]
        return f"{c['team']}: " + " | ".join(parts)

    checks_text = " ; ".join(_check_line(c) for c in checks)
    chain = ("Favourite won't win to nil + 0-0 won't happen + both will score + at least 2 goals -> favourite concedes." if all_pass
             else "Story breaks — at least one of the 4 disagrees, so No Bet.")

    # ---- Step 5 — The Bet ----
    if all_pass:
        if fav_mode == "NO_FAVOURITE":
            pick = f"Both Clean Sheet No — {home} Clean Sheet No + {away} Clean Sheet No"
            bet_price = None
            rule = f"Favourite Concedes — No favourite, both pass. {fav_line} {checks_text}. {chain}"
            main_key, main_pct = "both_clean_sheet_no", None
        else:
            bet_price = clean_home_no if fav_mode == "Home" else clean_away_no
            pick = f"{fav_team} Clean Sheet No"
            rule = f"Favourite Concedes — {fav_line} {checks_text}. {chain} Bet: {pick} @ {bet_price:.2f}."
            main_key, main_pct = "fav_clean_sheet_no", bet_price
        verdict = pick
        decision = "BET"
        shape = "FAVOURITE CONCEDES — BET"
        shape_total = f"{rule}"
        do_not = "Clean Sheet Yes, Under, Winner, Over 2.5, BTTS — one bet, one market."
        picks = [f"THE PICK: {pick}" + (f" @ {bet_price:.2f}" if (fav_mode != 'NO_FAVOURITE' and bet_price is not None) else ""),
                 f"Favourite: {fav_line}",
                 f"4 numbers: {checks_text}",
                 f"Chain: {chain}"]
    else:
        fail_text = " ; ".join(f"{c['team']} fails: " + ", ".join([n for n, ok in [("Win to Nil No", c['c1']), ("None", c['c2']), ("Both Teams", c['c3']), ("Over 1.5", c['c4'])] if not ok]) for c in failed)
        pick = "No Bet"
        verdict = "No Bet"
        decision = "NO BET"
        shape = "FAVOURITE CONCEDES — NO BET"
        rule = f"Favourite Concedes — No Bet. {fav_line} {checks_text}. {fail_text}. {chain} Walk away — do not bet the other side, Clean Sheet Yes, or Under."
        shape_total = rule
        do_not = "Everything"
        main_key, main_pct = "no_bet", None
        picks = [f"THE PICK: No Bet",
                 f"Favourite: {fav_line}",
                 f"4 numbers: {checks_text}",
                 f"No Bet: {fail_text}."]

    # Sections carry the Favourite Concedes data for cards + Performance grading.
    # a/b _to_score / concedes kept as None — this logic does not use them.
    fav_win_nil_no = checks[0]["win_nil_no"] if len(checks) == 1 else None
    sections = {"a_state": shape, "b_state": shape, "joint_state": pick, "conn1": shape, "conn2": shape,
                "shape": shape, "shape_total": shape_total, "margin_pred": "-", "lie2": None, "lie2_floor": None,
                "a_to_score": None, "b_to_score": None, "a_exact": None, "b_exact": None,
                "a_2plus": None, "b_2plus": None, "both": both_odd,
                "a_over05": None, "b_over05": None, "a_concedes": None, "b_concedes": None,
                "a_3plus": None, "b_3plus": None, "added_3plus": None, "expected_over25": None,
                "added_flag": "not used", "both_agree": "not used", "lie_note": "not used",
                "clean_source": "Home Team Clean Sheet / Away Team Clean Sheet", "do_not": do_not,
                "label": None, "rule": rule, "four_numbers": [c["win_nil_no"] for c in checks],
                "fav_mode": fav_mode, "fav_side": fav_mode, "fav_team": fav_team, "fav_odd": fav_odd,
                "fav_win_nil_no": fav_win_nil_no, "fav_none": none_odd, "fav_both": both_odd, "fav_over15": over15_odd,
                "fav_clean_sheet_no": (clean_home_no if fav_mode == "Home" else clean_away_no if fav_mode == "Away" else None),
                "fav_clean_home_no": clean_home_no, "fav_clean_away_no": clean_away_no,
                "fav_checks": checks, "fav_1x2": [h_odd, d_odd, a_odd],
                "over15_pick": "No Bet", "over15_rule": "Not used — Over 1.5 is a confirmation inside Favourite Concedes, not a separate pick.",
                "over15_p01": None, "over15_p2plus": None, "over15_top_clear": None, "over15_top_reason": fav_line}
    return {"decision": decision, "verdict": verdict, "branch": verdict,
            "a_state": shape, "b_state": shape, "joint_state": pick,
            "conn1": shape, "conn2": shape,
            "a_to_score": None, "b_to_score": None, "a_2plus": None, "b_2plus": None,
            "both": both_odd, "only_home": None, "only_away": None, "none_p": none_odd,
            "over25": None, "lead2_yes": None, "lead2_home": None, "lead2_away": None,
            "lie_2": 0, "lie2": None, "lie2_floor": None,
            "joint_survives_split": all_pass, "joint_split_reasons": [],
            "predicted_shape": shape, "shape": shape, "shape_total": shape_total, "label": None,
            "margin_pred": "-", "has_winning_margin": False, "strongest": main_pct,
            "stronger_side": pick, "main_pick_label": picks[0] if picks else "",
            "main_pick_decision": verdict, "main_pick_pct": main_pct, "main_pick_key": main_key,
            "over15_pick": "No Bet", "over15_rule": sections["over15_rule"],
            "over15_p01": None, "over15_p2plus": None, "over15_top_clear": None, "over15_top_reason": fav_line,
            "match_winner": _match_winner(), "match_winner_status": "NO PICK", "match_winner_side": None,
            "picks": picks, "decision_reason": f"{pick} — {rule}",
            "sections": sections}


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
    if v in ("BEST", "PICK") or v.endswith(" WINS"): return "#000000", "#e6f7ec"
    if v == "LEAN": return "#000000", "#fff7d6"
    return "#000000", "#fdecec"

def _state_color(s):
    # White / light background -> black text. No faded colours.
    return "#000000"

def _side_data_line(side, filt, home=None, away=None):
    sec = filt.get("sections") or {}
    # Favourite Concedes: show the 4 numbers + favourite, not the old Home/Away Team Goals lines.
    checks = sec.get("fav_checks") or []
    if checks:
        team = home if side == "A" else away
        c = checks[0] if len(checks) == 1 else (checks[0] if side == "A" else checks[1] if len(checks) > 1 else checks[0])
        if c:
            return (f"{team} — Favourite Concedes: Win to Nil No {c['win_nil_no']:.2f} (< 1.70) | "
                    f"None {c['none']:.2f} (> 10.00) | Both Teams {c['both']:.2f} (< 1.80) | "
                    f"Over 1.5 {c['over15']:.2f} (< 1.30) — {'all 4 PASS' if c['passes'] else 'FAIL'}")
    # Fallback for old rows without fav_checks.
    team = home if side == "A" else away
    return f"{team or side}: {filt.get('a_state') if side == 'A' else filt.get('b_state')} — no Favourite Concedes numbers saved (old row, re-run PDF to see data)"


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
    label_chip = f"""<span style="background:#fffaeb;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Label: {label}</span>""" if label else ""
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
    picks_html = "".join([f"<div style='background:#f2f4f7;border-left:4px solid #6941c6;padding:8px 10px;border-radius:8px;margin:6px 0;color:#000000;'>{_pick_line(p)}</div>" for p in _raw_picks])
    # No leading newline / indent: Markdown reads an indented block as code and shows the tail as raw HTML.
    # No <br> between the A and B lines: two stacked divs instead. No &nbsp;.
    return f"""<div style="border:1px solid #d0d5dd;border-radius:16px;overflow:hidden;margin:14px 0;background:#fff;box-shadow:0 4px 16px rgba(16,24,40,0.08);">
<div style="background:linear-gradient(90deg,#101828,#6941c6,#12b76a);padding:14px 18px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
<div style="font-size:20px;font-weight:800;">{home} <span style="opacity:1;font-weight:400;color:#fff;">vs</span> {away}</div>
<div style="background:{vbg};color:{vc};padding:6px 12px;border-radius:999px;font-weight:800;font-size:13px;">{verdict}</div>
</div>
<div style="padding:16px 18px;">
<div style="display:flex;gap:8px;flex-wrap:wrap;">
<span style="background:#eef4ff;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">{home}: <span style="color:{a_c};">{filt.get('a_state')}</span></span>
<span style="background:#fef0c7;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">{away}: <span style="color:{b_c};">{filt.get('b_state')}</span></span>
<span style="background:#d1fadf;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Joint: <span style="color:{j_c};">{filt.get('joint_state')}</span></span>
<span style="background:#f4ebff;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Shape: {shape}</span>
{label_chip}
</div>
<div style="margin-top:10px;color:#000000;font-size:14px;font-weight:600;">{_side_data_line("A", filt, home, away)}</div>
<div style="color:#000000;font-size:14px;font-weight:600;">{_side_data_line("B", filt, home, away)}</div>
<div style="margin-top:12px;color:#000000;">{home} Conn: <b style="color:{_state_color(sec.get('conn1'))};">{sec.get('conn1')}</b> | {away} Conn: <b style="color:{_state_color(sec.get('conn2'))};">{sec.get('conn2')}</b></div>
<div style="margin-top:6px;background:#f9fafb;border-radius:10px;padding:10px 12px;color:#000000;">{_with_team_names(sec.get('shape_total',''), home, away)}</div>
<div style="margin-top:6px;color:#000000;">Margin: {sec.get('margin_pred','')}</div>
<div style="margin-top:10px;">{picks_html}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#000000;"><b>{_complete_logic(filt, home, away)}</b></div>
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

def _grade_fav_concedes_row(m, filt):
    """Grade one stored row for Favourite Concedes. Returns 'WIN' / 'LOSS' / None (No Bet / ungradable). Actual is log only."""
    sec = (filt or {}).get("sections") or {}
    pick = (filt or {}).get("joint_state") or (m or {}).get("branch") or ""
    if "Clean Sheet No" not in str(pick):
        return None
    mode = sec.get("fav_mode") or sec.get("fav_side")
    try:
        ah_i = int(m.get("actual_home_goals")); aa_i = int(m.get("actual_away_goals"))
    except Exception:
        return None
    if mode == "NO_FAVOURITE":
        return "WIN" if (aa_i > 0 and ah_i > 0) else "LOSS"
    if mode == "Home":
        return "WIN" if aa_i > 0 else "LOSS"
    if mode == "Away":
        return "WIN" if ah_i > 0 else "LOSS"
    return None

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
    # Favourite Concedes: WIN if the favourite conceded at least 1. Actual is log only.
    if "Clean Sheet No" in str(pick):
        _sec = sec or {}
        _mode = _sec.get("fav_mode") or _sec.get("fav_side")
        if _mode == "NO_FAVOURITE":
            _fav_conceded = (aa_i > 0 and ah_i > 0)
            _note = f"Both Clean Sheet No — both conceded." if _fav_conceded else f"Both Clean Sheet No — one side kept a clean sheet ({ah_i}-{aa_i})."
        elif _mode == "Home":
            _fav_conceded = aa_i > 0
            _note = f"{home} Clean Sheet No — {home} conceded {aa_i}." if _fav_conceded else f"{home} Clean Sheet No — {home} kept a clean sheet ({ah_i}-{aa_i})."
        elif _mode == "Away":
            _fav_conceded = ah_i > 0
            _note = f"{away} Clean Sheet No — {away} conceded {ah_i}." if _fav_conceded else f"{away} Clean Sheet No — {away} kept a clean sheet ({ah_i}-{aa_i})."
        else:
            # Old row without fav_mode: cannot grade favourite — fall back to log only.
            _fav_conceded = None
            _note = "Clean Sheet No — favourite not stored (old row), cannot grade."
        if _fav_conceded is True:
            grade, gbg, gfg = ("WIN", "#d1fadf", "#000000")
            grade_note = _note
        elif _fav_conceded is False:
            grade, gbg, gfg = ("LOSS", "#fdecec", "#000000")
            grade_note = _note
        else:
            grade, gbg, gfg = ("NO BET", "#f2f4f7", "#000000")
            grade_note = _note
    elif pick == "BTTS":
        grade, gbg, gfg = ("WIN", "#d1fadf", "#000000") if btts_actual else ("LOSS", "#fdecec", "#000000")
        grade_note = "BTTS — both scored." if btts_actual else "BTTS — one side scored 0."
    elif pick == "Under 3.5":
        grade, gbg, gfg = ("WIN", "#d1fadf", "#000000") if under35_actual else ("LOSS", "#fdecec", "#000000")
        grade_note = f"Under 3.5 — total {total}." if under35_actual else f"Under 3.5 — total {total}, over."
    elif "RED FLAG" in (shape or "").upper() or "RED FLAG" in (rule or "").upper():
        if not under35_actual:
            grade, gbg, gfg = "RED FLAG SAVED", "#d1fadf", "#000000"
            grade_note = f"Red Flag — No Bet saved an Under loss. Total {total}."
        else:
            grade, gbg, gfg = "RED FLAG — NO BET", "#f2f4f7", "#000000"
            grade_note = f"Red Flag — No Bet by the guard. Under would have won (total {total})."
    else:
        grade, gbg, gfg = "NO BET", "#f2f4f7", "#101828"
        grade_note = "No pick to grade — log only."
    # 4 numbers from stored sections (old rows may not have them).
    _checks = sec.get("fav_checks") or []
    if _checks:
        nums_line = " ; ".join([f"{c['team']}: Win to Nil No {c['win_nil_no']:.2f} | None {c['none']:.2f} | Both {c['both']:.2f} | Over 1.5 {c['over15']:.2f}" for c in _checks])
    else:
        nums_line = _with_team_names(sec.get("shape_total") or "", home, away)
    return f"""<div style="border:1px solid #d0d5dd;border-radius:16px;overflow:hidden;margin:14px 0;background:#fff;box-shadow:0 4px 16px rgba(16,24,40,0.08);">
<div style="background:linear-gradient(90deg,#101828,#6941c6,#12b76a);padding:14px 18px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
<div style="font-size:20px;font-weight:800;">{home} <span style="opacity:1;font-weight:400;color:#fff;">vs</span> {away}</div>
<div style="display:flex;gap:8px;align-items:center;">
<span style="background:#fff;color:#000000;padding:6px 12px;border-radius:999px;font-weight:800;font-size:15px;">Actual {ah_i} — {aa_i}</span>
<span style="background:{gbg};color:{gfg};padding:6px 12px;border-radius:999px;font-weight:800;font-size:13px;">{grade}</span>
</div>
</div>
<div style="padding:16px 18px;">
<div style="display:flex;gap:8px;flex-wrap:wrap;">
<span style="background:#eef4ff;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Pick: {pick}</span>
<span style="background:#f4ebff;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Shape: {shape}</span>
<span style="background:#fffaeb;color:#000000;padding:5px 10px;border-radius:999px;font-weight:700;">Rule: {rule}</span>
</div>
<div style="margin-top:10px;color:#000000;font-size:14px;font-weight:600;">{_side_data_line("A", filt, home, away)}</div>
<div style="color:#000000;font-size:14px;font-weight:600;">{_side_data_line("B", filt, home, away)}</div>
<div style="margin-top:10px;background:#f9fafb;border-radius:10px;padding:10px 12px;color:#000000;">{nums_line}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#000000;"><b>Match Winner — Branch 2 of the complete logic:</b> {_winner_line_team(_winner_from_sections(sec), home, away)}{_perf_winner_note(_winner_from_sections(sec), ah_i, aa_i, home, away)}</div>
<div style="margin-top:10px;background:#f2f4f7;border-radius:10px;padding:10px 12px;color:#000000;"><b>Post-analysis (actual is log only):</b> Total {total} | BTTS {'Yes' if btts_actual else 'No'} | Under 3.5 {'Yes' if under35_actual else 'No'}</div>
<div style="background:#f2f4f7;border-radius:10px;padding:0 12px 10px 12px;color:#000000;">{grade_note}</div>
</div>
</div>"""


# ---------------- UI (same tabs / layout as before) ----------------
st.set_page_config(page_title="KING", layout="wide")
st.markdown("""<style>
/* ROOT CAUSE FIX: the old CSS forced a LIGHT page background while Streamlit on
   mobile rendered its native text in LIGHT colours (dark-mode theme) -> light text
   on a light background looked faded / invisible. Force a full LIGHT theme instead:
   white page, black text everywhere, except buttons which stay white-on-purple. */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stToolbar"] {
    background-color: #ffffff !important;
    background-image: none !important;
    color: #000000 !important;
}
h1, h2, h3, h4, h5, h6, p, span, div, label, li, td, th,
[data-testid="stMarkdown"], [data-testid="stCaption"],
[data-testid="stWidgetLabel"], [data-testid="stText"],
.stTabs [data-baseweb="tab"], [data-testid="stTab"] {
    color: #000000 !important;
    opacity: 1 !important;
}
h1 { color: #000000 !important; font-weight: 800 !important; }
/* Tabs: inactive tabs were near-invisible. Black for all, bold for active. */
.stTabs [data-baseweb="tab"] { color: #000000 !important; font-weight: 700 !important; }
.stTabs [data-baseweb="tab"][aria-selected="true"] { color: #000000 !important; }
/* Inputs / uploader / text area were rendering dark boxes with faint text. White box, black text. */
input, textarea, [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input,
[data-testid="stFileUploader"], [data-testid="stFileUploader"] div, [data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #000000 !important;
    opacity: 1 !important;
}
[data-testid="stFileUploader"] * { color: #000000 !important; }
/* Info / success / warning boxes: light background, black text (were dark boxes). */
[data-testid="stAlert"], [data-testid="stNotification"] {
    background-color: #f2f4f7 !important;
    color: #000000 !important;
}
[data-testid="stAlert"] *, [data-testid="stNotification"] * { color: #000000 !important; }
/* Buttons stay white text on purple — that is a DARK background, so white is correct there. */
div[data-testid="stButton"] button { background:#6941c6 !important; color:#ffffff !important; border:none !important; opacity:1 !important; }
div[data-testid="stButton"] button:hover { background:#53389e !important; color:#ffffff !important; }
div[data-testid="stButton"] button * { color:#ffffff !important; }
</style>""", unsafe_allow_html=True)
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
        # Win rate — Favourite Clean Sheet No bets only. No Bet rows are not counted as wins or losses.
        _wins = _losses = _no_bets = 0
        for _m in _all:
            _f = _filt_from_db_row(_m)
            _g = _grade_fav_concedes_row(_m, _f)
            if _g == "WIN":
                _wins += 1
            elif _g == "LOSS":
                _losses += 1
            else:
                _no_bets += 1
        _decided = _wins + _losses
        _wr = (100.0 * _wins / _decided) if _decided else None
        st.markdown("**Win Rate — Favourite Clean Sheet No**")
        if _wr is not None:
            st.write(f"WIN {_wins} — LOSS {_losses} — {_decided} bets decided — Win rate {_wr:.1f}%  ·  No Bet / ungraded: {_no_bets}")
        else:
            st.write(f"No decided Favourite Clean Sheet No bets yet — WIN 0 — LOSS 0 — No Bet / ungraded: {_no_bets}")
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
