
"""
king.py — Prematch only.
Logic v4 LOCKED — THE PICK: 4 numbers -> 2 connections -> 1 pick.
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

# ---------------- LOGIC ONLY — v4 LOCKED: THE PICK ----------------
# One question. One pick. Every match. Can both sides score?
# 4 numbers only decide: A Over 0.5, B concedes (=100%-B Clean Sheet Yes),
# B Over 0.5, A concedes (=100%-A Clean Sheet Yes).
# Connection 1 = A scores vs B concedes. Connection 2 = B scores vs A concedes.
# OPEN = both numbers 60%+. COIN FLIP = one/both 50-59%. CLOSED = one/both <50%.
# Both OPEN -> ONE pick, never two glued together. The code COMPARES:
#   Both Score alone  vs  Over/Under - Under 3.5 alone.
# Under wins ONLY when all three hold (Levski shape): Teams to Score - Both teams
#   < 50% (market does not favour Both), Over/Under - Under 3.5 >= 70% (total is
#   strongly low), Home Team Goals 3+ + Away Team Goals 3+ <= 30% (neither side
#   built to run up the total). Otherwise Both Score alone (Al-Khaleej shape:
#   Both favoured, Under only 60.8%, Added 3+ 42.2%). Thresholds are the
#   contrast between those two matches, not proven — they are stated here so
#   they can be challenged.
# Only Conn2 OPEN -> Away win, Away Over 1.5.
# Only Conn1 OPEN -> Home win, Home Over 1.5. Neither OPEN -> No bet.
# LABEL (not a pick, not a combination, does not mean + anything):
# when the pick is Both Score, attach the label "Both, by 1".
# Confirm checks (do NOT change pick): Both-markets agreement, Added 3+ table, Floor/No-Lie.
def _conn_state(x, y):
    if x is None or y is None: return "UNKNOWN"
    if x >= 0.60 and y >= 0.60: return "OPEN"
    if x < 0.50 or y < 0.50: return "CLOSED"
    return "COIN FLIP"

def compute_agreement(facts):
    # Normalize every market first. Never raw. Never highest implied. Never average A and B.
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
    # ---- THE 4 NUMBERS ----
    # A Over 0.5: parsed Team Over 0.5 if present, else 1 - Exact 0 (same event).
    a_over05 = (n_o05_a[0] if n_o05_a else None) or ((1 - n_exact_a[0]) if n_exact_a else None)
    b_over05 = (n_o05_b[0] if n_o05_b else None) or ((1 - n_exact_b[0]) if n_exact_b else None)
    # Concedes: 100% - Clean Sheet Yes. Fail-closed: if Clean Sheet
    # market is missing, concedes = None, pick = No bet (market missing).
    # Never guess concedes from another market.
    a_clean_yes = n_clean_a[0] if n_clean_a else None
    b_clean_yes = n_clean_b[0] if n_clean_b else None
    a_concedes = (1 - a_clean_yes) if a_clean_yes is not None else None
    b_concedes = (1 - b_clean_yes) if b_clean_yes is not None else None
    clean_source = "Home Team Clean Sheet / Away Team Clean Sheet" if (a_clean_yes is not None and b_clean_yes is not None) else "Home Team Clean Sheet / Away Team Clean Sheet missing — parser refused to guess"
    # ---- THE 2 CONNECTIONS ----
    conn1 = _conn_state(a_over05, b_concedes)
    conn2 = _conn_state(b_over05, a_concedes)
    c1_open = conn1 == "OPEN"; c2_open = conn2 == "OPEN"
    # ---- FAIL-CLOSED: any of the 4 numbers missing = No bet, not a guess ----
    if None in (a_over05, b_over05, a_concedes, b_concedes):
        missing = [n for n, v in [("Home Team Goals to score (Home Team Goals 0)", a_over05), ("Away Team Goals to score (Away Team Goals 0)", b_over05), ("Home Team Clean Sheet concedes (Home Team Clean Sheet Yes)", a_concedes), ("Away Team Clean Sheet concedes (Away Team Clean Sheet Yes)", b_concedes)] if v is None]
        _picks_missing = [f"THE PICK: No bet — market missing — Missing: {', '.join(missing)}. Parser refused to guess."]
        return {"decision": "NO BET", "verdict": "No bet", "branch": "No bet", "a_state": "UNKNOWN", "b_state": "UNKNOWN", "joint_state": "No bet", "conn1": "UNKNOWN", "conn2": "UNKNOWN", "a_to_score": a_over05, "b_to_score": b_over05, "a_2plus": None, "b_2plus": None, "both": (n_tts[3] if n_tts and len(n_tts) >= 4 else None), "only_home": None, "only_away": None, "none_p": None, "over25": (n_over25[0] if n_over25 else None), "lead2_yes": (n_lead2[0] if n_lead2 else None), "lead2_home": None, "lead2_away": None, "lie_2": 0, "lie2": None, "lie2_floor": None, "joint_survives_split": False, "joint_split_reasons": [], "predicted_shape": "Missing market", "shape": "Missing market", "shape_total": "Missing: " + ", ".join(missing), "margin_pred": "-", "has_winning_margin": False, "strongest": None, "stronger_side": "No bet", "main_pick_label": _picks_missing[0], "main_pick_decision": "No bet", "main_pick_pct": None, "main_pick_key": "no_bet_missing", "picks": _picks_missing, "decision_reason": "Missing: " + ", ".join(missing), "sections": {"a_state": "UNKNOWN", "b_state": "UNKNOWN", "joint_state": "No bet", "conn1": "UNKNOWN", "conn2": "UNKNOWN", "shape": "Missing market", "shape_total": "Missing: " + ", ".join(missing), "margin_pred": "-", "lie2": None, "lie2_floor": None, "a_to_score": a_over05, "b_to_score": b_over05, "a_exact": list(n_exact_a) if n_exact_a else None, "b_exact": list(n_exact_b) if n_exact_b else None, "a_2plus": None, "b_2plus": None, "both": (n_tts[3] if n_tts and len(n_tts) >= 4 else None), "a_over05": a_over05, "b_over05": b_over05, "a_concedes": a_concedes, "b_concedes": b_concedes, "a_3plus": None, "b_3plus": None, "added_3plus": None, "expected_over25": None, "added_flag": "missing", "both_agree": "unknown", "lie_note": "unknown", "clean_source": clean_source, "do_not": "Everything"}}
    # ---- THE PICK (one row) ----
    if c1_open and c2_open:
        # Compare, never glue. _under35 / Added 3+ computed in the confirm block
        # below — recompute here from the same normalized markets so the pick
        # decision uses the same numbers as the confirms.
        _u35_pre = (1 - n_over35[0]) if n_over35 else None
        _a3_pre = (n_exact_a[3] + n_exact_b[3]) if (n_exact_a and n_exact_b and len(n_exact_a) >= 4 and len(n_exact_b) >= 4) else None
        _both_pre = n_tts[3] if n_tts and len(n_tts) >= 4 else None
        _under_wins = (_both_pre is not None and _u35_pre is not None and _a3_pre is not None
                       and _both_pre < 0.50 and _u35_pre >= 0.70 and _a3_pre <= 0.30)
        if _under_wins:
            pick, do_not = "Under 3.5", "Winner, Both Score, Over 2.5, Margin, Only Home, Only Away"
            shape, shape_total = "Under match", "Total 3 or less — Both market does not favour Both, total is strongly low"
            main_key, main_pct = "under35", _u35_pre
        else:
            pick, do_not = "Both Score", "Winner, Over 2.5, Margin, Only Home, Only Away"
            shape, shape_total = "Both match", "Both sides score"
            main_key, main_pct = "both_score", _both_pre if _both_pre is not None else (n_gg[0] if n_gg else None)
    elif c2_open and not c1_open:
        pick, do_not = "Away win, Away Over 1.5", "Both Score, Home win, Over 2.5, Margin"
        shape, shape_total = "One side only — Away", "Only Connection 2 OPEN — Away scores, Home does not"
        main_key, main_pct = "away_win_away_over15", (n1x2[2] if n1x2 and len(n1x2) >= 3 else None)
    elif c1_open and not c2_open:
        pick, do_not = "Home win, Home Over 1.5", "Both Score, Away win, Over 2.5, Margin"
        shape, shape_total = "One side only — Home", "Only Connection 1 OPEN — Home scores, Away does not"
        main_key, main_pct = "home_win_home_over15", (n1x2[0] if n1x2 else None)
    else:
        pick, do_not = "No bet", "Everything"
        shape, shape_total = "Neither OPEN", "No connection OPEN"
        main_key, main_pct = "no_bet", None
    # ---- CONFIRM ONLY (never changes pick) ----
    both_tts = n_tts[3] if n_tts and len(n_tts) >= 4 else None
    gg_yes = n_gg[0] if n_gg else None
    # Correct Score heading exists in the PDF but its block is empty — no scorelines,
    # no odds. It is NOT parsed, NOT used, and NOT shown on the card. No proxy.
    # Both agree is judged on the two parsed markets only: Teams to Score + GG/NG.
    cs_both = None
    both_vals = [v for v in [both_tts, gg_yes] if v is not None]
    if len(both_vals) >= 2:
        spread = max(both_vals) - min(both_vals)
        both_agree = "clean" if spread <= 0.05 else ("disputed — one market 20%+ away" if spread >= 0.20 else "split — check")
    else:
        both_agree, spread = "unknown — Both markets missing", None
    # Added 3+ check: Added = Home Team Goals 3+ + Away Team Goals 3+. Table from v4 record.
    a_3plus = n_exact_a[3] if n_exact_a and len(n_exact_a) >= 4 else None
    b_3plus = n_exact_b[3] if n_exact_b and len(n_exact_b) >= 4 else None
    added_3plus = (a_3plus + b_3plus) if (a_3plus is not None and b_3plus is not None) else None
    over25 = n_over25[0] if n_over25 else None
    # Expected Over 2.5 from Added table (linear interp between anchor points).
    added_table = [(0.235, 0.42), (0.309, 0.49), (0.335, 0.52), (0.355, 0.54), (0.556, 0.67)]
    expected_over25 = None
    if added_3plus is not None:
        if added_3plus <= added_table[0][0]: expected_over25 = added_table[0][1]
        elif added_3plus >= added_table[-1][0]: expected_over25 = added_table[-1][1]
        else:
            for (x0, y0), (x1, y1) in zip(added_table, added_table[1:]):
                if x0 <= added_3plus <= x1:
                    expected_over25 = y0 + (y1 - y0) * (added_3plus - x0) / (x1 - x0 or 1); break
    added_flag = "pass"
    if expected_over25 is not None and over25 is not None and abs(over25 - expected_over25) > 0.08:
        added_flag = "flag — Sporty Over 2.5 far from Added 3+ table (pick unchanged)"
    # Floor check — No Lie: Floor = P(Any Team to lead by 2 Goals at any time - Yes) + P(Teams to Score - Both teams) - 100%.
    lead2_yes = n_lead2[0] if n_lead2 else None
    both_for_floor = both_tts if both_tts is not None else gg_yes
    lie2_floor = (lead2_yes + both_for_floor - 1.0) if (lead2_yes is not None and both_for_floor is not None) else None
    lie2 = bool(lie2_floor is not None and over25 is not None and over25 < lie2_floor)
    lie_note = ("LIE — Over/Under — Over 2.5 below floor (pick unchanged)" if lie2 else "No lie — Over/Under — Over 2.5 above floor") if lie2_floor is not None else "Floor unknown — Any Team to lead by 2 Goals at any time or Teams to Score — Both teams missing"
    # Keep old keys the card / storage already use. verdict = THE PICK (not BEST/LEAN).
    verdict = pick
    picks = [f"THE PICK: {pick}"]
    # Label only: "Both, by 1" when BTTS triggers. Not a pick, not a combination, does not mean + anything.
    shape_label = "Both, by 1" if pick == "Both Score" else None
    if shape_label:
        picks.append(f"Label: {shape_label} — label only, not a pick, not a combination.")
    picks.append(f"Conn1: Home Team Goals to score {_pct(a_over05)}% vs Away Team Clean Sheet concedes (100% - Yes) {_pct(b_concedes)}% = {conn1}")
    picks.append(f"Conn2: Away Team Goals to score {_pct(b_over05)}% vs Home Team Clean Sheet concedes (100% - Yes) {_pct(a_concedes)}% = {conn2}")
    picks.append(f"Confirm — Both agree: {both_agree} (Teams to Score — Both teams {_pct(both_tts)}%, GG/NG — Yes {_pct(gg_yes)}%)")
    picks.append(f"Confirm — Home Team Goals 3+ + Away Team Goals 3+ = {_pct(added_3plus)}% → table Over/Under — Over 2.5 ~{_pct(expected_over25)}% vs Sporty Over/Under — Over 2.5 {_pct(over25)}% — {added_flag}")
    _over35 = (n_over35[0] if n_over35 else None)
    _under35 = (1 - _over35) if _over35 is not None else None
    if pick == "Under 3.5":
        picks.append(f"Confirm — Over/Under — Under 3.5: Sporty {_pct(_under35)}% (Over/Under — Over 3.5 {_pct(_over35)}%) · This IS the pick — Teams to Score — Both teams {_pct(both_tts)}% below 50%, Added 3+ {_pct(added_3plus)}% low")
    elif _under35 is not None:
        picks.append(f"Confirm — Over/Under — Under 3.5: Sporty {_pct(_under35)}% — not part of this pick")
    picks.append(f"Confirm — Floor (Any Team to lead by 2 Goals at any time — Yes + Teams to Score — Both teams − 100%) {_pct(lie2_floor)}% — {lie_note} · Concedes source: {clean_source}")
    a_to_score, b_to_score = a_over05, b_over05
    a_2plus = (n_exact_a[2] + n_exact_a[3]) if n_exact_a and len(n_exact_a) >= 4 else None
    b_2plus = (n_exact_b[2] + n_exact_b[3]) if n_exact_b and len(n_exact_b) >= 4 else None
    return {
        "decision": "BET" if pick != "No bet" else "NO BET",
        "verdict": verdict, "branch": verdict,
        "a_state": conn1, "b_state": conn2, "joint_state": pick,
        "conn1": conn1, "conn2": conn2,
        "a_to_score": a_to_score, "b_to_score": b_to_score, "a_2plus": a_2plus, "b_2plus": b_2plus,
        "both": both_tts, "only_home": (n_tts[1] if n_tts and len(n_tts) >= 4 else None),
        "only_away": (n_tts[2] if n_tts and len(n_tts) >= 4 else None),
        "none_p": (n_tts[0] if n_tts and len(n_tts) >= 4 else None),
        "over25": over25, "lead2_yes": lead2_yes, "lead2_home": None, "lead2_away": None,
        "lie_2": int(bool(lie2)), "lie2": lie2, "lie2_floor": lie2_floor,
        "joint_survives_split": True, "joint_split_reasons": [],
        "predicted_shape": shape, "shape": shape, "shape_total": shape_total,
        "label": shape_label,
        "margin_pred": "-", "has_winning_margin": bool(facts.get("odds_winning_margin")),
        "strongest": main_pct, "stronger_side": pick,
        "main_pick_label": picks[0] if picks else "", "main_pick_decision": verdict, "main_pick_pct": main_pct,
        "main_pick_key": main_key,
        "picks": picks, "decision_reason": f"{pick} — Conn1 {conn1}, Conn2 {conn2}.",
        "sections": {"a_state": conn1, "b_state": conn2, "joint_state": pick, "conn1": conn1, "conn2": conn2, "shape": shape, "shape_total": shape_total, "margin_pred": "-", "lie2": lie2, "lie2_floor": lie2_floor,
          "a_to_score": a_to_score, "b_to_score": b_to_score, "a_exact": list(n_exact_a) if n_exact_a else None, "b_exact": list(n_exact_b) if n_exact_b else None, "a_2plus": a_2plus, "b_2plus": b_2plus, "both": both_tts,
          "a_over05": a_over05, "b_over05": b_over05, "a_concedes": a_concedes, "b_concedes": b_concedes,
          "a_3plus": a_3plus, "b_3plus": b_3plus, "added_3plus": added_3plus, "expected_over25": expected_over25, "added_flag": added_flag,
          "both_agree": both_agree, "lie_note": lie_note, "clean_source": clean_source, "do_not": do_not, "label": shape_label},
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
    return {"decision": m.get("decision") or "NO BET", "verdict": m.get("decision") or "NO BET",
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
    if v == "BEST": return "#0a7a3b", "#e6f7ec"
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
    return "#475467"


def _side_data_line(side, filt):
    sec = filt.get("sections") or {}
    if side == "A":
        ts, ex, two, st = sec.get("a_to_score"), sec.get("a_exact"), sec.get("a_2plus"), filt.get("a_state")
    else:
        ts, ex, two, st = sec.get("b_to_score"), sec.get("b_exact"), sec.get("b_2plus"), filt.get("b_state")
    if ts is None and not ex: return f"{side}: {st} — no numbers saved (old row, re-run PDF to see data)"
    def _p(x): return f"{round(float(x)*100,1)}%" if x is not None else "—"
    e0 = _p(ex[0]) if ex and len(ex) > 0 else "—"; e1 = _p(ex[1]) if ex and len(ex) > 1 else "—"
    gap = f"{abs(round(float(ex[0])*100,1)-round(float(ex[1])*100,1)):.1f}%" if ex and len(ex) > 1 else "—"
    if st == "CAPPED": why = "capped at 1 — 0 goals and 1 goal almost equal, 2+ is tiny, so this side is not expected to reach 2"
    elif st == "STRONG": why = "to score is high and 1 goal beats 0 goals, so 2+ is live"
    elif st == "WEAK": why = "to score is below a coin flip, so this side is not expected to score"
    else: why = ""
    heading = "Home Team Goals" if side == "A" else "Away Team Goals"
    return f"{side} — {heading}: 0 = {e0}, 1 = {e1} (gap {gap}), 2+ = {_p(two)} — to score {_p(ts)} — {st} — {why}"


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
            return txt or str(pp)
        return str(pp)
    picks_html = "".join([f"<div style='background:#f2f4f7;border-left:4px solid #6941c6;padding:8px 10px;border-radius:8px;margin:6px 0;color:#101828;'>{_pick_line(p)}</div>" for p in (filt.get("picks") or [])])
    return f"""
    <div style="border:1px solid #d0d5dd;border-radius:16px;overflow:hidden;margin:14px 0;background:#fff;box-shadow:0 4px 16px rgba(16,24,40,0.08);">
      <div style="background:linear-gradient(90deg,#101828,#6941c6,#12b76a);padding:14px 18px;color:#fff;display:flex;justify-content:space-between;align-items:center;">
        <div style="font-size:20px;font-weight:800;">{home} <span style="opacity:.7;font-weight:400;">vs</span> {away}</div>
        <div style="background:{vbg};color:{vc};padding:6px 12px;border-radius:999px;font-weight:800;font-size:13px;">{verdict}</div>
      </div>
      <div style="padding:16px 18px;">
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <span style="background:#eef4ff;color:#3538cd;padding:5px 10px;border-radius:999px;font-weight:700;">A: <span style="color:{a_c};">{filt.get('a_state')}</span></span>
          <span style="background:#fef0c7;color:#b54708;padding:5px 10px;border-radius:999px;font-weight:700;">B: <span style="color:{b_c};">{filt.get('b_state')}</span></span>
          <span style="background:#d1fadf;color:#027a48;padding:5px 10px;border-radius:999px;font-weight:700;">Joint: <span style="color:{j_c};">{filt.get('joint_state')}</span></span>
          <span style="background:#f4ebff;color:#6941c6;padding:5px 10px;border-radius:999px;font-weight:700;">Shape: {shape}</span>
          {label_chip}
        </div>
        <div style="margin-top:10px;color:#344054;font-size:14px;">{_side_data_line("A", filt)}<br>{_side_data_line("B", filt)}</div>
        <div style="margin-top:12px;color:#475467;">Conn1: <b style="color:{_state_color(sec.get('conn1'))};">{sec.get('conn1')}</b> &nbsp;|&nbsp; Conn2: <b style="color:{_state_color(sec.get('conn2'))};">{sec.get('conn2')}</b></div>
        <div style="margin-top:6px;background:#f9fafb;border-radius:10px;padding:10px 12px;color:#344054;">{sec.get('shape_total','')}</div>
        <div style="margin-top:6px;color:#475467;">Margin: {sec.get('margin_pred','')}</div>
        <div style="margin-top:10px;">{picks_html}</div>
      </div>
    </div>"""

# ---------------- UI (same tabs / layout as before) ----------------
st.set_page_config(page_title="KING", layout="wide")
st.markdown("<style>.stApp{background:linear-gradient(180deg,#f9fafb 0%,#eef4ff 100%);} h1{color:#101828;} .stTabs [data-baseweb=\"tab\"]{font-weight:700;} div[data-testid=\"stButton\"] button{background:#6941c6;color:#fff;border:none;} div[data-testid=\"stButton\"] button:hover{background:#53389e;color:#fff;}</style>", unsafe_allow_html=True)
st.title("KING")
st.caption("v4 LOCKED — THE PICK. 4 numbers → 2 connections → 1 pick. Prematch only.")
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
        # Only show the actuals block AFTER you log at least one actual in Pending.
        # When 0 are logged, Performance is prediction counts only — no actuals line at all.
        if _logged:
            st.markdown(f"**Logged actuals:** {len(_logged)} / {len(_all)} matches have an actual score entered in Pending.")
            st.markdown("**Predicted vs Actual (log only — never feeds the logic)**")
            for m in _logged:
                st.write(f"{m.get('home_team')} {m.get('actual_home_goals')} — {m.get('actual_away_goals')} {m.get('away_team')}  ·  Predicted: {m.get('predicted_shape')}  ·  Verdict: {m.get('decision') or m.get('verdict')}")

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
