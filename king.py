
"""
king.py — A-SUPPORT / B-SUPPORT / JOINT-SUPPORT (SPLIT) / LIE 2 / PICK. v2.

Rule 0: Never average A and B. Check A separately, B separately, then what joins them.
Normalize every market first: Implied = 1 / odd, Normalized = Implied / Sum(all outcomes).
Raw implied is never used. Highest implied is never a pick. 1.03s are just
"extreme thing will not happen."

STEP 1/2 A-SUPPORT / B-SUPPORT: Over 0.5, Over 1.5, Over 2.5, Exact 0/1/2/3+,
  Opponent Clean Sheet No, Half Over 0.5 (esp. 2nd half).
  STRONG: Over 0.5 high, Exact 1 > 0, Clean Sheet No high, half support.
  CAPPED: Over 0.5 okay, Exact 0 = Exact 1, Over 1.5 low. Scores 0 or 1. Not weak, not strong.
  WEAK: Over 0.5 low, Exact 0 shortest, Clean Sheet Yes favourite.
  Winner side = whoever is stronger on 2+ / 3+. Never from 1X2 alone.

STEP 3 JOINT, THEN SPLIT (mandatory): Teams To Score, GG/NG, 2-in-a-row, Lead by 2,
  Total Over 0.5/1.5/2.5, halves. Then split 2-in-a-row and Lead by 2 by side, and check
  Only Home / Only Away. Joint STRONG only if Both/GG high AND split survives AND
  alone-to-nil outcomes are low. Looks strong but fails split = MIXED.
  Goal Range supports the TOTAL only. Never shape evidence.

STEP 4 LIE 2: fires ONLY if A STRONG + B STRONG + JOINT STRONG and broad total
  (Under 3.5) disagrees with them. If not all three say score, do NOT call it a lie.

STEP 5 PICK with strength label:
  BRANCH 1 LOCK: A STRONG + B STRONG + JOINT STRONG. Picks: stronger 2+, BTTS/GG,
    stronger to win, Over 2.5 if Joint supports.
  BRANCH 2 LEAN: one side STRONG + other CAPPED/WEAK + JOINT MIXED. Picks: strong side
    Over 1.5, strong side to win, total as LEAN. Log it, watch it, do NOT bet like a lock.
  NO BET: strongest pick under 51%, or A and B both weak/capped, or Joint fails and A fails.
  Never: Under 3.5 alone, highest implied, 1X2 alone, GG/Both in Branch 2.
  Language: 51.2% is "a coin flip that leans yes." 57%+ is "strong."

STEP 6 LOG: shape, not just win/loss. Branch, predicted shape, actual, what held / failed.
Input: SportyBet PDF upload (paste is fallback). Design / card / tabs unchanged.
"""
import sqlite3
import re
import os, json, urllib.request, urllib.error
import streamlit as st
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "king.db"

# ---------------- Supabase ----------------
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
    req_url = f"{url}/rest/v1/king_matches?select=id,home_team,away_team,decision,created_at&order=id.desc&limit=1"
    req = urllib.request.Request(req_url, headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", "ignore")
            try: rows = json.loads(body)
            except Exception: rows = []
            return (True, f"CONNECTED — HTTP {resp.status}", f"king_matches reachable. Latest row: {rows[0] if rows else 'table exists, 0 rows'}. Full body: {body[:600]}")
    except urllib.error.HTTPError as e:
        return (False, f"HTTP {e.code}", e.read().decode("utf-8", "ignore")[:600])
    except Exception as e:
        return (False, "CONNECTION FAILED", str(e))

# ---------------- SQLite fallback ----------------
# One table only, everywhere: king_matches. Supabase has king_matches; the local
# SQLite fallback mirrors it as a single table of the same shape (picks/sections
# stored as JSON text, since SQLite has no jsonb). There are no matches / picks /
# raw_sections tables anywhere.
SCHEMA = """
CREATE TABLE IF NOT EXISTS king_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
    home_team TEXT, away_team TEXT, league TEXT, kickoff_date TEXT, kickoff_time TEXT,
    branch TEXT, a_state TEXT, b_state TEXT, joint_state TEXT, lie_2 INTEGER,
    predicted_shape TEXT, shape_verdict TEXT,
    raw_paste TEXT, decision TEXT, decision_reason TEXT,
    main_pick_key TEXT, main_pick_label TEXT, main_pick_decision TEXT, main_pick_pct REAL,
    picks TEXT, sections TEXT,
    home_score INTEGER, away_score INTEGER, settled_at TEXT, is_deleted INTEGER DEFAULT 0);
"""

def _migrate_sqlite_one_table(conn):
    """Old local DBs had three tables: matches / picks / raw_sections.
    Fold them into the single king_matches table, then drop the old three.
    Runs on every get_db(), so an old file is fixed once, automatically."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "matches" not in tables:
        # Already one-table: add any column a newer version added.
        try: _have = {r[1] for r in conn.execute("PRAGMA table_info(king_matches)")}
        except Exception: return
        _want = {"league": "TEXT", "kickoff_date": "TEXT", "kickoff_time": "TEXT", "branch": "TEXT",
                 "a_state": "TEXT", "b_state": "TEXT", "joint_state": "TEXT", "lie_2": "INTEGER",
                 "predicted_shape": "TEXT", "shape_verdict": "TEXT", "main_pick_pct": "REAL",
                 "picks": "TEXT", "sections": "TEXT"}
        for _c, _t in _want.items():
            if _c not in _have:
                try: conn.execute(f"ALTER TABLE king_matches ADD COLUMN {_c} {_t}")
                except Exception: pass
        return
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM king_matches").fetchone()[0] == 0:
        for m in conn.execute("SELECT * FROM matches").fetchall():
            md = dict(m)
            try: _picks = [dict(p) for p in conn.execute("SELECT * FROM picks WHERE match_id=? ORDER BY id", (md["id"],)).fetchall()]
            except Exception: _picks = []
            _secs = {}
            if "raw_sections" in tables:
                for s in conn.execute("SELECT * FROM raw_sections WHERE match_id=?", (md["id"],)).fetchall():
                    sd = dict(s)
                    _secs[sd["section_key"]] = {"a": sd.get("a_val"), "b": sd.get("b_val"), "avg": sd.get("avg_val"), "league": sd.get("league_val")}
            conn.execute("INSERT INTO king_matches (id,created_at,home_team,away_team,league,kickoff_date,kickoff_time,branch,a_state,b_state,joint_state,lie_2,predicted_shape,shape_verdict,raw_paste,decision,decision_reason,main_pick_key,main_pick_label,main_pick_decision,main_pick_pct,picks,sections,home_score,away_score,settled_at,is_deleted) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (md["id"], md.get("created_at"), md.get("home_team"), md.get("away_team"), md.get("league"),
                 md.get("kickoff_date"), md.get("kickoff_time"), md.get("branch"), md.get("a_state"), md.get("b_state"),
                 md.get("joint_state"), md.get("lie_2"), md.get("predicted_shape"), md.get("shape_verdict"),
                 md.get("raw_paste"), md.get("decision"), md.get("decision_reason"), md.get("main_pick_key"),
                 md.get("main_pick_label"), md.get("main_pick_decision"), md.get("main_pick_pct"),
                 json.dumps(_picks), json.dumps(_secs), md.get("home_score"), md.get("away_score"),
                 md.get("settled_at"), md.get("is_deleted", 0)))
    for _t in ("matches", "picks", "raw_sections"):
        conn.execute(f"DROP TABLE IF EXISTS {_t}")
    conn.execute("DROP INDEX IF EXISTS idx_picks_match")

def get_db():
    conn = sqlite3.connect(str(DB_PATH)); conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA); _migrate_sqlite_one_table(conn); conn.commit(); return conn

def _sqlite_save_match(facts, filt, raw_paste):
    conn = get_db(); cur = conn.cursor()
    cur.execute("INSERT INTO king_matches (home_team,away_team,created_at,league,kickoff_date,kickoff_time,branch,a_state,b_state,joint_state,lie_2,predicted_shape,raw_paste,decision,decision_reason,main_pick_key,main_pick_label,main_pick_decision,main_pick_pct,picks,sections) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (facts.get("home_team"), facts.get("away_team"), datetime.now(timezone.utc).isoformat(),
         facts.get("league"), facts.get("kickoff_date"), facts.get("kickoff_time"),
         filt.get("branch"), filt.get("a_state"), filt.get("b_state"), filt.get("joint_state"),
         (1 if filt.get("lie_2") else 0), filt.get("predicted_shape"),
         raw_paste, filt["decision"], filt.get("decision_reason",""),
         (filt["main_pick"]["key"] if filt.get("main_pick") else None),
         (filt["main_pick"]["label"] if filt.get("main_pick") else None),
         (filt["main_pick"]["decision"] if filt.get("main_pick") else None),
         filt.get("main_pick_pct"), json.dumps(_picks_to_json(filt)), json.dumps(facts.get("sections") or {})))
    mid = cur.lastrowid
    conn.commit(); conn.close(); return mid

def _sqlite_settle(match_id, home_score, away_score):
    conn = get_db(); cur = conn.cursor()
    row = cur.execute("SELECT picks FROM king_matches WHERE id=?", (match_id,)).fetchone()
    picks = []
    if row and row["picks"]:
        try: picks = json.loads(row["picks"])
        except Exception: picks = []
    for r in picks:
        if r.get("is_implied"): continue
        if r.get("decision") == "SKIP": r["outcome"] = None
        else:
            f = r.get("field")
            if f == "home_scores": actual = home_score > 0
            elif f == "away_scores": actual = away_score > 0
            elif f == "over_1_5": actual = (home_score+away_score) > 1.5
            elif f == "over_2_5": actual = (home_score+away_score) > 2.5
            elif f == "over_3_5": actual = (home_score+away_score) > 3.5
            elif f == "under_3_5": actual = (home_score+away_score) <= 3.5
            elif f == "under_4_5": actual = (home_score+away_score) <= 4.5
            elif f == "home_under_2_5": actual = home_score <= 2
            elif f == "away_under_2_5": actual = away_score <= 2
            elif f == "home_over_1_5": actual = home_score >= 2
            elif f == "away_over_1_5": actual = away_score >= 2
            elif f == "btts": actual = (home_score>0 and away_score>0)
            elif f == "1x": actual = (home_score >= away_score)
            elif f == "x2": actual = (away_score >= home_score)
            else: actual = None
            # LEAN counts as a YES call for outcome, NO/LEAN NO/SKIP do not get a win/loss
            _call = (r.get("decision") in ("YES", "LEAN YES", "LEAN"))
            r["outcome"] = (1 if (actual == _call) else 0) if actual is not None and r.get("decision") in ("YES", "NO", "LEAN YES", "LEAN NO", "LEAN") else None
    cur.execute("UPDATE king_matches SET home_score=?, away_score=?, settled_at=?, picks=? WHERE id=?",
                (home_score, away_score, datetime.now(timezone.utc).isoformat(), json.dumps(picks), match_id))
    conn.commit(); conn.close()

def _sqlite_load(pending_only=False, settled_only=False):
    conn = get_db(); cur = conn.cursor()
    q = "SELECT * FROM king_matches WHERE is_deleted=0"
    if pending_only: q += " AND home_score IS NULL"
    if settled_only: q += " AND home_score IS NOT NULL"
    q += " ORDER BY id DESC"
    rows = [dict(r) for r in cur.execute(q).fetchall()]
    for m in rows:
        try: m["picks"] = json.loads(m.get("picks") or "[]")
        except Exception: m["picks"] = []
        try: m["sections"] = json.loads(m.get("sections") or "{}")
        except Exception: m["sections"] = {}
    conn.close(); return rows

def load_matches(pending_only=False, settled_only=False):
    ok, url, key = _sb_available()
    if not ok: return _sqlite_load(pending_only, settled_only)
    q = "/rest/v1/king_matches?select=*&is_deleted=eq.0&order=id.desc"
    if pending_only: q += "&home_score=is.null"
    if settled_only: q += "&home_score=not.is.null"
    good, _, rows = _sb_request("GET", q, key, url)
    if not good: return _sqlite_load(pending_only, settled_only)
    out = []
    for row in rows:
        m = dict(row); m["picks"] = row.get("picks") or []
        # normalise pick keys
        norm = []
        for r in m["picks"]:
            norm.append({"category_key": r.get("category_key"), "label": r.get("label"), "field": r.get("field"),
                         "a_pct": r.get("a_pct"), "b_pct": r.get("b_pct"), "league_pct": r.get("league_pct"), "avg_pct": r.get("avg_pct"),
                         "decision": r.get("decision"), "pct": r.get("pct"), "confidence": r.get("confidence", ""),
                         "is_main": r.get("is_main",0), "is_implied": r.get("is_implied",0),
                         "implied_note": r.get("implied_note"), "outcome": r.get("outcome")})
        m["picks"] = norm; out.append(m)
    return out


def _norm_team(t):
    """Normalize a team name for dedup comparison: case, spacing and punctuation
    must never create a second row for the same fixture."""
    if not t: return ""
    t = str(t).strip().lower()
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def _find_existing(home, away, raw_paste=None, kickoff_date=None):
    """Dedup on the FIXTURE + KICKOFF, never on the input text.

    Same home + away (normalized) + same kickoff_date = same match, whether it came
    from PDF or paste, pending or settled. No kickoff given (paste without a date)
    = fixture only. raw_paste is accepted for backwards compatibility and ignored.
    Returns the existing id, or None.
    """
    th, ta = _norm_team(home), _norm_team(away)
    if not th or not ta: return None
    def _match(r_home, r_away, r_kick):
        if _norm_team(r_home) != th or _norm_team(r_away) != ta: return False
        if kickoff_date: return (r_kick or None) == kickoff_date
        return True
    ok, url, key = _sb_available()
    if ok:
        good, _, rows = _sb_request("GET", "/rest/v1/king_matches?select=id,home_team,away_team,kickoff_date&is_deleted=eq.0&order=id.desc&limit=1000", key, url)
        if good and rows:
            for r in rows:
                if _match(r.get("home_team"), r.get("away_team"), r.get("kickoff_date")):
                    return r["id"]
        return None
    conn = get_db(); cur = conn.cursor()
    rows = cur.execute("SELECT id, home_team, away_team, kickoff_date FROM king_matches WHERE is_deleted=0 ORDER BY id DESC").fetchall()
    conn.close()
    for r in rows:
        if _match(r[1], r[2], r[3]):
            return r[0]
    return None

def _delete_match(mid):
    """Soft-delete one row (Supabase or SQLite). Used by the duplicate cleanup."""
    ok, url, key = _sb_available()
    if ok:
        good, _, _ = _sb_request("PATCH", f"/rest/v1/king_matches?id=eq.{mid}", key, url, {"is_deleted": 1})
        if good: return True
    conn = get_db(); cur = conn.cursor()
    cur.execute("UPDATE king_matches SET is_deleted=1 WHERE id=?", (mid,)); conn.commit(); conn.close(); return True

# Alias kept for UI calls
_find_existing_match = _find_existing

def _picks_to_json(filt):
    out = []
    for pr in filt["picks"]:
        out.append({"category_key": pr["key"], "label": pr["label"], "field": pr["field"],
                    "a_pct": pr.get("a"), "b_pct": pr.get("b"), "league_pct": pr.get("league"), "avg_pct": pr.get("avg"),
                    "decision": pr["decision"], "confidence": pr.get("confidence", ""), "pct": pr.get("pct"),
                    "is_main": 1 if (filt.get("main_pick") and pr["key"]==filt["main_pick"]["key"]) else 0,
                    "is_implied": 0, "implied_note": None, "outcome": None})
    return out

def save_match(facts, filt, raw_paste):
    # Dedup FIRST, before either storage path: same fixture + kickoff = same match, never a second row.
    ex = _find_existing(facts.get("home_team"), facts.get("away_team"), kickoff_date=facts.get("kickoff_date"))
    if ex: return ex
    ok, url, key = _sb_available()
    if not ok: return _sqlite_save_match(facts, filt, raw_paste)
    home, away = facts.get("home_team"), facts.get("away_team")
    body = {"home_team": home, "away_team": away, "raw_paste": raw_paste,
            "league": facts.get("league"), "kickoff_date": facts.get("kickoff_date"), "kickoff_time": facts.get("kickoff_time"),
            "branch": filt.get("branch"), "a_state": filt.get("a_state"), "b_state": filt.get("b_state"),
            "joint_state": filt.get("joint_state"), "lie_2": filt.get("lie_2"), "predicted_shape": filt.get("predicted_shape"),
            "main_pick_pct": filt.get("main_pick_pct"),
            "decision": filt["decision"], "decision_reason": filt.get("decision_reason",""),
            "main_pick_key": (filt["main_pick"]["key"] if filt.get("main_pick") else None),
            "main_pick_label": (filt["main_pick"]["label"] if filt.get("main_pick") else None),
            "main_pick_decision": (filt["main_pick"]["decision"] if filt.get("main_pick") else None),
            "home_score": None, "away_score": None, "settled_at": None, "is_deleted": 0,
            "picks": _picks_to_json(filt), "sections": facts.get("sections") or {}}
    good2, _, rows2 = _sb_request("POST", "/rest/v1/king_matches", key, url, body)
    if good2 and rows2: return rows2[0].get("id")
    return _sqlite_save_match(facts, filt, raw_paste)

def settle_match_db(mid, hs, aws):
    ok, url, key = _sb_available()
    if not ok: return _sqlite_settle(mid, hs, aws)
    # load row, settle picks locally, PATCH back
    good, _, rows = _sb_request("GET", f"/rest/v1/king_matches?select=*&id=eq.{mid}", key, url)
    if not good or not rows: return _sqlite_settle(mid, hs, aws)
    row = rows[0]; picks = row.get("picks") or []
    for r in picks:
        if r.get("decision") == "SKIP": r["outcome"] = None
        else:
            f = r.get("field")
            if f == "home_scores": actual = hs > 0
            elif f == "away_scores": actual = aws > 0
            elif f == "over_1_5": actual = (hs+aws) > 1.5
            elif f == "over_2_5": actual = (hs+aws) > 2.5
            elif f == "over_3_5": actual = (hs+aws) > 3.5
            elif f == "under_3_5": actual = (hs+aws) <= 3.5
            elif f == "under_4_5": actual = (hs+aws) <= 4.5
            elif f == "home_under_2_5": actual = hs <= 2
            elif f == "away_under_2_5": actual = aws <= 2
            elif f == "home_over_1_5": actual = hs >= 2
            elif f == "away_over_1_5": actual = aws >= 2
            elif f == "btts": actual = (hs>0 and aws>0)
            elif f == "1x": actual = (hs >= aws)
            elif f == "x2": actual = (aws >= hs)
            else: actual = None
            _call = (r.get("decision") in ("YES", "LEAN YES", "LEAN"))
            r["outcome"] = (1 if (actual == _call) else 0) if actual is not None and r.get("decision") in ("YES", "NO", "LEAN YES", "LEAN NO", "LEAN") else None
    _sb_request("PATCH", f"/rest/v1/king_matches?id=eq.{mid}", key, url, {"home_score": hs, "away_score": aws, "settled_at": datetime.now(timezone.utc).isoformat(), "picks": picks})

# ---------------- Parse ----------------
LAST_PDF_ERROR = ""

def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract text from an uploaded SportyBet PDF.

    Tries PyMuPDF, then pypdf / PyPDF2, then pdfplumber, then the pdftotext CLI.
    On total failure returns "" and sets LAST_PDF_ERROR to the real reason, so the
    UI can say "PyMuPDF not installed" instead of blaming the PDF. A library that
    opens the PDF but finds no text falls through to the next reader instead of
    returning empty.
    """
    global LAST_PDF_ERROR
    errs = []
    import io as _io
    # 1. PyMuPDF
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        _t = "\n".join(p.get_text() for p in doc)
        if _t.strip(): return _t
        errs.append("PyMuPDF opened the PDF but found no text")
    except ImportError:
        errs.append("PyMuPDF not installed")
    except Exception as e:
        errs.append(f"PyMuPDF failed: {e}")
    # 2. pypdf / PyPDF2
    _reader = None
    for _mod in ("pypdf", "PyPDF2"):
        try:
            _m = __import__(_mod)
            _reader = _m.PdfReader(_io.BytesIO(file_bytes))
            break
        except ImportError:
            errs.append(f"{_mod} not installed")
        except Exception as e:
            errs.append(f"{_mod} failed: {e}")
    if _reader is not None:
        try:
            _t = "\n".join((p.extract_text() or "") for p in _reader.pages)
            if _t.strip(): return _t
            errs.append("pypdf/PyPDF2 opened the PDF but found no text")
        except Exception as e:
            errs.append(f"pypdf/PyPDF2 failed: {e}")
    # 3. pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(_io.BytesIO(file_bytes)) as _pdf:
            _t = "\n".join((p.extract_text() or "") for p in _pdf.pages)
        if _t.strip(): return _t
        errs.append("pdfplumber opened the PDF but found no text")
    except ImportError:
        errs.append("pdfplumber not installed")
    except Exception as e:
        errs.append(f"pdfplumber failed: {e}")
    # 4. pdftotext CLI (poppler), if the host has it
    try:
        import subprocess, tempfile, os as _os
        with tempfile.TemporaryDirectory() as _td:
            _in = _os.path.join(_td, "in.pdf"); _out = _os.path.join(_td, "out.txt")
            open(_in, "wb").write(file_bytes)
            _r = subprocess.run(["pdftotext", "-layout", _in, _out], capture_output=True, timeout=60)
            if _r.returncode == 0 and _os.path.exists(_out):
                _t = open(_out, encoding="utf-8", errors="ignore").read()
                if _t.strip(): return _t
                errs.append("pdftotext ran but found no text")
            else:
                errs.append("pdftotext not available")
    except Exception as e:
        errs.append(f"pdftotext failed: {e}")
    LAST_PDF_ERROR = "; ".join(errs)
    return ""

def _strip_pdf_noise(text: str) -> str:
    """Remove SportyBet PDF print footers/URLs/page markers that split a heading
    from its prices across a page break (e.g. Both Halves Over 1.5 heading at the
    bottom of p.4, its Yes/No prices at the top of p.5)."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(AM|PM)", " ", text, flags=re.I)
    text = re.sub(r"---PAGE\s*\d+---", " ", text, flags=re.I)
    text = re.sub(r"\|\s*Sports\s*\|\s*SportyBet\s*\|", " ", text, flags=re.I)
    text = re.sub(r"\|\s*\d+/\d+\s*\|", " ", text)
    return text

def parse_filter_data(raw: str) -> dict:
    """Parse SportyBet PDF text for the A / B / Joint breakdown ONLY.

    Returns {"sections": {...}, "home_team": ..., "away_team": ..., "warnings": [...]}.
    sections hold ODDS (not percentages): each market is {outcome: odd}.
    Normalization happens in compute_agreement, never here, never with raw implied.
    Heading lookalikes are rejected: half markets, combo markets (1X2 &, Double Chance &,
    Over/Under & GG/NG), "GG/NG 2+", "1st/2nd Half GG/NG" are not the standalone headings.
    """
    # League + kickoff live in the PDF header, e.g.
    # "Football / England Premier League / Tottenham vs Fulham" + "Thursday 03/12 21:00".
    # Extracted from the RAW text before noise stripping. Kickoff is DD/MM, no year:
    # year = current year, unless that date is already past, then next year.
    league = None; kickoff_date = None; kickoff_time = None
    _m = re.search(r"Football\s*/\s*([^/\n]+?)\s*/\s*[^\n]+?\s+vs\s+[^\n]+", raw[:2000])
    if _m: league = _m.group(1).strip() or None
    _k = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{1,2})/(\d{1,2})\s+(\d{1,2}):(\d{2})", raw)
    if _k:
        try:
            from datetime import date as _date, timedelta as _td
            _today = _date.today()
            _dd, _mm = int(_k.group(2)), int(_k.group(3))
            _cand = _date(_today.year, _mm, _dd)
            if _cand < _today - _td(days=1): _cand = _date(_today.year + 1, _mm, _dd)
            kickoff_date = _cand.isoformat()
            kickoff_time = f"{int(_k.group(4)):02d}:{_k.group(5)}"
        except Exception:
            pass
    text = re.sub(r"\s+", " ", _strip_pdf_noise(raw or ""))
    warnings = []

    def _pair_block(block, labels):
        label_alt = "|".join(re.escape(l) for l in labels)
        pat = r"(" + label_alt + r")|(Over\s*[0-9]+\.[0-9]+|Under\s*[0-9]+\.[0-9]+|[0-9]+-[0-9]+\+?|7\+)|([0-9]+\.[0-9]+)"
        toks = []
        for m in re.finditer(pat, block):
            if m.group(1) is not None: toks.append(("label", m.group(1)))
            elif m.group(2) is not None: continue
            else: toks.append(("price", float(m.group(3))))
        out = {}
        i = 0
        while i < len(toks):
            if toks[i][0] == "price" and i + 1 < len(toks) and toks[i+1][0] == "label":
                if toks[i+1][1] not in out: out[toks[i+1][1]] = toks[i][1]
                i += 2
            elif toks[i][0] == "label" and i + 1 < len(toks) and toks[i+1][0] == "price":
                if toks[i][1] not in out: out[toks[i][1]] = toks[i+1][1]
                i += 2
            else: i += 1
        return out

    def _yes_no(heading_exact, skip_if_half_before=True):
        """First occurrence of an exact Yes/No heading. Returns (yes_odd, no_odd)."""
        for m in re.finditer(re.escape(heading_exact), text, flags=re.I):
            pre = text[max(0, m.start()-40): m.start()]
            if skip_if_half_before and re.search(r"Half", pre, flags=re.I): continue
            if "&" in pre[-8:]: continue
            block = text[m.end(): m.end()+500]
            pairs = _pair_block(block, ["Yes", "No"])
            if "Yes" in pairs and "No" in pairs: return pairs.get("Yes"), pairs.get("No")
        return None, None

    def _standalone_over_under(line):
        """Standalone Over/Under only, for line like '0.5'/'1.5'/'2.5'/'3.5'. Returns (over, under)."""
        for m in re.finditer(r"Over/Under", text):
            pre30 = text[max(0, m.start()-30): m.start()]
            if re.search(r"&\s*$", pre30): continue
            if re.search(r"(Home Team|Away Team|1st Half|2nd Half|Early Goals|Double Chance|1X2|Bookings|Corners|Shots|Fouls|Saves|Offsides|Tackles|Goal Kicks)\s*[-\u2013]?\s*$", pre30, flags=re.I): continue
            # Team-named headings: "<Team> Over/Under" — the team name sits right before
            if re.search(r"[A-Za-z][A-Za-z .'-]{2,40}\s*$", pre30) and "vs" not in pre30.lower(): continue
            nxt = text.find("Over/Under", m.end())
            block_end = nxt if nxt != -1 else m.end() + 250
            block = text[m.end(): block_end]
            if f"Over {line}" not in block or f"Under {line}" not in block: continue
            if re.search(r"Home\s+Draw\s+Away|Home/Draw|Draw/Away", block): continue
            pairs = _pair_block(block[:220], [f"Over {line}", f"Under {line}"])
            if f"Over {line}" in pairs and f"Under {line}" in pairs:
                return pairs[f"Over {line}"], pairs[f"Under {line}"]
        return None, None

    # ---- Teams: header FIRST, betslip NEVER ----
    # The header line already carries the true fixture:
    # "Football / United Arab Emirates Arabian Gulf League / Al Jazira (UAE) vs Al Ain FC".
    # The old code took the FIRST "X vs Y" in the flattened text, whose character class
    # rejects "(" — so "(UAE)" killed the real header — and whose greedy first group
    # then swallowed the betslip panel: "Levante vs Alaves Villarreal".
    home_team = away_team = None
    _hm = re.search(r"Football\s*/\s*[^/\n]+?\s*/\s*(.+?)\s+vs\s+([^\n]+)", raw[:2000])
    if _hm:
        home_team, away_team = _hm.group(1).strip(), _hm.group(2).strip()
    if not home_team or not away_team:
        # Fallback (pasted text with no header): first "X vs Y" that is not part of
        # the betslip chain "Multiple (x1) A vs B C vs D ... and N other matches".
        # A chain member is betrayed by what sits right before it: "Multiple (xN)"
        # for the first one, or a trailing "vs <Team>" for the rest. Team names are
        # tempered-greedy so they can hold "(UAE)" but never swallow a "vs".
        _name = r"[A-Za-z](?:(?!vs\b)[A-Za-z() .'-])*"  # must start with a letter, never ")"/"("
        for _mm in re.finditer(r"(" + _name + r")\s+vs\s+(" + _name + r")", text):
            _pre = text[max(0, _mm.start()-40): _mm.start()]
            if re.search(r"Multiple\s*\(x\d+\)\s*$", _pre): continue
            if re.search(r"vs\s+[A-Za-z() .'-]+\s*$", _pre): continue
            _h, _a = _mm.group(1).strip(), _mm.group(2).strip()
            if re.search(r"Multiple|Bet Stake|Pot\. Win|\(x\d+\)", _h + " " + _a): continue
            home_team, away_team = _h, _a
            break
    if not home_team or not away_team:
        mm = re.search(r"([A-Za-z][A-Za-z]+)_vs_([A-Za-z][A-Za-z]+)", text)
        if mm: home_team, away_team = mm.group(1).strip(), mm.group(2).strip()

    # ---- 1X2 main: first "1X2" NOT followed by " -" (not 1UP / 2UP / Never Down) ----
    one_x_two = {}
    for m in re.finditer(r"1X2", text):
        after = text[m.end(): m.end()+6]
        if after.strip().startswith("-"): continue
        block = text[m.end(): m.end()+200]
        pairs = _pair_block(block, ["Home", "Draw", "Away"])
        if len(pairs) == 3: one_x_two = pairs; break

    # ---- Team Over/Under (full-time only): "<Team> Over/Under" repeated per line ----
    def _team_ou(team):
        out = {}
        if not team: return out
        for m in re.finditer(re.escape(team + " Over/Under"), text):
            pre = text[max(0, m.start()-40): m.start()]
            if re.search(r"Half", pre, flags=re.I): continue  # half version, not full-time
            # Bound at the NEXT "Over/Under" of ANY team. Bounding at the next SAME-team
            # heading lets the block run into the other team's market (Rijeka's 2.5 block
            # ran into Dinamo's 0.5 line and stole it). No 200-char cut: PDF noise
            # (league list) can push the real prices past 200 chars.
            nxt = text.find("Over/Under", m.end())
            block = text[m.end(): (nxt if nxt != -1 else m.end()+600)]
            pairs = _pair_block(block, ["Over 0.5", "Under 0.5", "Over 1.5", "Under 1.5",
                                        "Over 2.5", "Under 2.5", "Over 3.5", "Under 3.5"])
            for line in ["0.5", "1.5", "2.5", "3.5"]:
                if f"Over {line}" in pairs and f"Under {line}" in pairs and line not in out:
                    out[line] = {"Over": pairs[f"Over {line}"], "Under": pairs[f"Under {line}"]}
        return out

    # ---- Exact Goals (full-time): "Home Team Goals ... Away Team Goals ..." ----
    # No "Exact Goals" parent heading in some PDFs — the team-goals markets stand
    # alone (Al Jazira), so find them directly. Half guard is anchored: only skip
    # when the heading itself is a half market ("1st Half - Home Team Goals").
    exact = {"home": {}, "away": {}}
    def _exact_pairs(part):
        # format: "4.90 0 2.90 1 3.33 2 3.60 3+" = price then label
        pairs = {}
        for pm in re.finditer(r"([0-9]+\.[0-9]+)\s+(0|1|2|3\+)", part):
            if pm.group(2) not in pairs: pairs[pm.group(2)] = float(pm.group(1))
        return pairs
    for hm in re.finditer(r"Home Team Goals", text):
        pre = text[max(0, hm.start()-40): hm.start()]
        if re.search(r"(1st|2nd)\s*Half\s*-\s*$", pre, flags=re.I): continue
        am = re.search(r"Away Team Goals", text[hm.end(): hm.end()+400])
        if not am: continue
        home_part = text[hm.end(): hm.end()+am.start()]
        away_part = text[hm.end()+am.end(): hm.end()+am.end()+200]
        exact["home"] = _exact_pairs(home_part)
        exact["away"] = _exact_pairs(away_part)
        if exact["home"] and exact["away"]: break

    # ---- Clean Sheet (full-time): "Home/Away Team Clean Sheet | Yes | No" ----
    home_cs_yes, home_cs_no = _yes_no("Home Team Clean Sheet")
    away_cs_yes, away_cs_no = _yes_no("Away Team Clean Sheet")

    # ---- Half team Over/Under 0.5: "1st half - <Team> Over/Under" / "2nd Half - <Team> Over/Under" ----
    def _half_team_ou(team, half_pat):
        if not team: return {}
        for m in re.finditer(half_pat + re.escape(team + " Over/Under"), text, flags=re.I):
            nxt = text.find("Over/Under", m.end())
            block = text[m.end(): (nxt if nxt != -1 else m.end()+200)]
            pairs = _pair_block(block, ["Over 0.5", "Under 0.5"])
            if "Over 0.5" in pairs and "Under 0.5" in pairs:
                return {"Over": pairs["Over 0.5"], "Under": pairs["Under 0.5"]}
        return {}
    half_team = {
        "home_1st": _half_team_ou(home_team, r"1st\s+half\s*-\s*"),
        "home_2nd": _half_team_ou(home_team, r"2nd\s+Half\s*-\s*"),
        "away_1st": _half_team_ou(away_team, r"1st\s+half\s*-\s*"),
        "away_2nd": _half_team_ou(away_team, r"2nd\s+Half\s*-\s*"),
    }

    # ---- Half total Over/Under 0.5: "1st Half - Over/Under" / "2nd Half - Over/Under" with Over 0.5 ----
    def _half_total_ou(half_pat):
        for m in re.finditer(half_pat + r"Over/Under", text, flags=re.I):
            nxt = text.find("Over/Under", m.end())
            block = text[m.end(): (nxt if nxt != -1 else m.end()+200)]
            pairs = _pair_block(block[:200], ["Over 0.5", "Under 0.5"])
            if "Over 0.5" in pairs and "Under 0.5" in pairs:
                return {"Over": pairs["Over 0.5"], "Under": pairs["Under 0.5"]}
        return {}
    half_total = {
        "1st": _half_total_ou(r"1st\s+Half\s*-\s*"),
        "2nd": _half_total_ou(r"2nd\s+Half\s*-\s*"),
    }

    # ---- Teams to Score: "Teams to Score | <None> None <Only Home> Only Home <Only Away> Only Away <Both> Both teams" ----
    teams_to_score = {}
    m = re.search(r"Teams to Score", text, flags=re.I)
    if m:
        block = text[m.end(): m.end()+250]
        teams_to_score = _pair_block(block, ["None", "Only Home", "Only Away", "Both teams"])

    # ---- GG/NG standalone: "GG/NG | Yes | No" — not "GG/NG 2+", not half, not combo ----
    gg_yes = gg_no = None
    for m in re.finditer(r"GG/NG", text):
        after = text[m.end(): m.end()+8]
        if "2+" in after: continue
        pre = text[max(0, m.start()-40): m.start()]
        if re.search(r"Half", pre, flags=re.I): continue
        if "&" in pre[-8:]: continue
        block = text[m.end(): m.end()+200]
        pairs = _pair_block(block, ["Yes", "No"])
        if "Yes" in pairs and "No" in pairs:
            gg_yes, gg_no = pairs["Yes"], pairs["No"]; break

    # ---- Any Team To Score 2 or More Goals in a Row (+ side split) ----
    row2_yes, row2_no = _yes_no("Any Team To Score 2 or More Goals in a Row")
    home_row2_yes, home_row2_no = _yes_no("Home Team To Score 2 or More Goals in a Row")
    away_row2_yes, away_row2_no = _yes_no("Away Team To Score 2 or More Goals in a Row")
    # ---- Any Team to lead by 2 Goals at any time (+ side split) ----
    lead2_yes, lead2_no = _yes_no("Any Team to lead by 2 Goals at any time")
    home_lead2_yes, home_lead2_no = _yes_no("Home Team to lead by 2 Goals at any time")
    away_lead2_yes, away_lead2_no = _yes_no("Away Team to lead by 2 Goals at any time")

    # ---- Goal Range: TOTAL only, never shape evidence ----
    goal_range = {}
    m = re.search(r"Goal Range", text, flags=re.I)
    if m:
        goal_range = _pair_block(text[m.end(): m.end()+200], ["0-1", "2-3", "4-6", "7+"])

    # ---- Total Over/Under standalone ----
    total_ou = {}
    for line in ["0.5", "1.5", "2.5", "3.5"]:
        o, u = _standalone_over_under(line)
        if o is not None and u is not None: total_ou[line] = {"Over": o, "Under": u}

    sections = {
        "one_x_two": one_x_two,
        "home_ou": _team_ou(home_team),
        "away_ou": _team_ou(away_team),
        "exact": exact,
        "home_cs": {"Yes": home_cs_yes, "No": home_cs_no},
        "away_cs": {"Yes": away_cs_yes, "No": away_cs_no},
        "half_team": half_team,
        "half_total": half_total,
        "teams_to_score": teams_to_score,
        "gg": {"Yes": gg_yes, "No": gg_no},
        "row2": {"Yes": row2_yes, "No": row2_no},
        "home_row2": {"Yes": home_row2_yes, "No": home_row2_no},
        "away_row2": {"Yes": away_row2_yes, "No": away_row2_no},
        "lead2": {"Yes": lead2_yes, "No": lead2_no},
        "home_lead2": {"Yes": home_lead2_yes, "No": home_lead2_no},
        "away_lead2": {"Yes": away_lead2_yes, "No": away_lead2_no},
        "goal_range": goal_range,
        "total_ou": total_ou,
    }
    # Warnings for anything missing
    if not one_x_two: warnings.append("1x2")
    if not (sections["home_ou"] or {}).get("0.5"): warnings.append("home_ou")
    if not (sections["away_ou"] or {}).get("0.5"): warnings.append("away_ou")
    if not exact["home"]: warnings.append("exact_home")
    if not exact["away"]: warnings.append("exact_away")
    if home_cs_no is None: warnings.append("home_cs")
    if away_cs_no is None: warnings.append("away_cs")
    if not teams_to_score: warnings.append("teams_to_score")
    if gg_yes is None: warnings.append("gg")
    if row2_yes is None: warnings.append("row2")
    if home_row2_yes is None: warnings.append("home_row2")
    if away_row2_yes is None: warnings.append("away_row2")
    if home_lead2_yes is None: warnings.append("home_lead2")
    if away_lead2_yes is None: warnings.append("away_lead2")
    if not total_ou.get("1.5"): warnings.append("total_over15")
    return {"sections": sections, "home_team": home_team, "away_team": away_team, "warnings": warnings,
            "league": league, "kickoff_date": kickoff_date, "kickoff_time": kickoff_time}

# ---------------- Final Logic ----------------
def _fmt(v, is_pct=True):
    if v is None: return "-"
    return f"{v:g}%" if is_pct else f"{v:g}"

def _num(sec, k):
    try: return sec.get(k)
    except Exception: return None


def _norm(odds: dict) -> dict:
    """Normalize one market: Implied = 1/odd, Normalized = Implied / Sum(Implied) * 100.
    Raw implied is never returned. Missing/zero odds are dropped, never averaged in."""
    imp = {}
    for k, v in (odds or {}).items():
        try:
            if v is not None and float(v) > 0: imp[k] = 1.0 / float(v)
        except Exception: pass
    s = sum(imp.values())
    if s <= 0: return {}
    return {k: round(v / s * 100.0, 1) for k, v in imp.items()}

def _norm2(over_odd, under_odd):
    """Normalize a 2-outcome Over/Under or Yes/No market. Returns (over_norm, under_norm) or (None, None)."""
    if over_odd is None or under_odd is None: return None, None
    try:
        io, iu = 1.0 / float(over_odd), 1.0 / float(under_odd)
    except Exception: return None, None
    s = io + iu
    if s <= 0: return None, None
    return round(io / s * 100.0, 1), round(iu / s * 100.0, 1)

def _side_state(o05, exact, cs_no, h1, h2):
    """STRONG / CAPPED / WEAK for one side. o05/h1/h2 are (over_norm, under_norm).
    exact is normalized Exact dict. cs_no is opponent Clean Sheet No norm.
    Order matters: STRONG first, then CAPPED (Exact 0 = Exact 1 + Over 1.5 low),
    else WEAK. A side that fails STRONG only on half support is WEAK, not capped."""
    o05n = o05[0] if o05 else None
    e0, e1 = exact.get("0"), exact.get("1")
    half = bool((h1 and h1[0] is not None and h1[0] > 50) or (h2 and h2[0] is not None and h2[0] > 50))
    if (o05n is not None and o05n > 50 and e0 is not None and e1 is not None and e1 > e0
            and cs_no is not None and cs_no > 50 and half):
        return "STRONG"
    # CAPPED: scores, but only 0 or 1. Exact 0 = Exact 1 (tie to 0.1) + Over 1.5 low.
    if (o05n is not None and o05n >= 50 and e0 is not None and e1 is not None and abs(e1 - e0) < 0.15):
        return "CAPPED"
    return "WEAK"

def compute_agreement(facts: dict) -> dict:
    """v2: A / B (STRONG / CAPPED / WEAK) / JOINT + SPLIT / LIE 2 / BRANCH PICK / LOG."""
    secs = facts.get("sections", {}) or {}
    home_team = facts.get("home_team") or "Home"
    away_team = facts.get("away_team") or "Away"

    def _fmt(v): return f"{v}%" if v is not None else "-"
    def _lang(v):
        if v is None: return "-"
        if v >= 57: return f"{v}% — strong"
        if v >= 51: return f"{v}% — a coin flip that leans yes"
        return f"{v}% — leans no"

    # ---- STEP 1: A-SUPPORT ----
    home_ou = secs.get("home_ou") or {}
    a_o05 = _norm2((home_ou.get("0.5") or {}).get("Over"), (home_ou.get("0.5") or {}).get("Under"))
    a_o15 = _norm2((home_ou.get("1.5") or {}).get("Over"), (home_ou.get("1.5") or {}).get("Under"))
    a_o25 = _norm2((home_ou.get("2.5") or {}).get("Over"), (home_ou.get("2.5") or {}).get("Under"))
    a_exact = _norm((secs.get("exact") or {}).get("home") or {})
    away_cs = secs.get("away_cs") or {}
    a_cs_no = _norm2(away_cs.get("Yes"), away_cs.get("No"))[1]
    half_team = secs.get("half_team") or {}
    a_h1 = _norm2((half_team.get("home_1st") or {}).get("Over"), (half_team.get("home_1st") or {}).get("Under"))
    a_h2 = _norm2((half_team.get("home_2nd") or {}).get("Over"), (half_team.get("home_2nd") or {}).get("Under"))
    a_state = _side_state(a_o05, a_exact, a_cs_no, a_h1, a_h2)

    # ---- STEP 2: B-SUPPORT — same 6, never mixed with A ----
    away_ou = secs.get("away_ou") or {}
    b_o05 = _norm2((away_ou.get("0.5") or {}).get("Over"), (away_ou.get("0.5") or {}).get("Under"))
    b_o15 = _norm2((away_ou.get("1.5") or {}).get("Over"), (away_ou.get("1.5") or {}).get("Under"))
    b_o25 = _norm2((away_ou.get("2.5") or {}).get("Over"), (away_ou.get("2.5") or {}).get("Under"))
    b_exact = _norm((secs.get("exact") or {}).get("away") or {})
    home_cs = secs.get("home_cs") or {}
    b_cs_no = _norm2(home_cs.get("Yes"), home_cs.get("No"))[1]
    b_h1 = _norm2((half_team.get("away_1st") or {}).get("Over"), (half_team.get("away_1st") or {}).get("Under"))
    b_h2 = _norm2((half_team.get("away_2nd") or {}).get("Over"), (half_team.get("away_2nd") or {}).get("Under"))
    b_state = _side_state(b_o05, b_exact, b_cs_no, b_h1, b_h2)

    # ---- STEP 3: JOINT, THEN SPLIT (mandatory) ----
    tts = _norm(secs.get("teams_to_score") or {})
    both = tts.get("Both teams")
    both_shortest = bool(tts and both is not None and both == max(tts.values()))
    only_home = tts.get("Only Home"); only_away = tts.get("Only Away")
    gg = secs.get("gg") or {}
    gg_yes = _norm2(gg.get("Yes"), gg.get("No"))[0]
    row2 = secs.get("row2") or {}
    row2_yes = _norm2(row2.get("Yes"), row2.get("No"))[0]
    lead2 = secs.get("lead2") or {}
    lead2_yes = _norm2(lead2.get("Yes"), lead2.get("No"))[0]
    # Split by side: who is actually driving Joint?
    h_row2 = _norm2((secs.get("home_row2") or {}).get("Yes"), (secs.get("home_row2") or {}).get("No"))[0]
    a_row2 = _norm2((secs.get("away_row2") or {}).get("Yes"), (secs.get("away_row2") or {}).get("No"))[0]
    h_lead2 = _norm2((secs.get("home_lead2") or {}).get("Yes"), (secs.get("home_lead2") or {}).get("No"))[0]
    a_lead2 = _norm2((secs.get("away_lead2") or {}).get("Yes"), (secs.get("away_lead2") or {}).get("No"))[0]
    def _split_survives(x, y):
        # Both sides contribute: weaker side at least half the stronger side.
        if x is None or y is None: return False
        return min(x, y) >= 0.5 * max(x, y)
    split_row2 = _split_survives(h_row2, a_row2)
    split_lead2 = _split_survives(h_lead2, a_lead2)
    split_ok = split_row2 and split_lead2
    alone_low = bool(only_home is not None and only_home <= 20 and only_away is not None and only_away <= 20)
    total_ou = secs.get("total_ou") or {}
    tot_o05 = _norm2((total_ou.get("0.5") or {}).get("Over"), (total_ou.get("0.5") or {}).get("Under"))
    tot_o15 = _norm2((total_ou.get("1.5") or {}).get("Over"), (total_ou.get("1.5") or {}).get("Under"))
    tot_o25 = _norm2((total_ou.get("2.5") or {}).get("Over"), (total_ou.get("2.5") or {}).get("Under"))
    tot_u35 = _norm2((total_ou.get("3.5") or {}).get("Over"), (total_ou.get("3.5") or {}).get("Under"))
    half_total = secs.get("half_total") or {}
    ht1 = _norm2((half_total.get("1st") or {}).get("Over"), (half_total.get("1st") or {}).get("Under"))
    ht2 = _norm2((half_total.get("2nd") or {}).get("Over"), (half_total.get("2nd") or {}).get("Under"))
    halves_ok = bool(ht1[0] is not None and ht1[0] > 50 and ht2[0] is not None and ht2[0] > 50)
    # Pre-split look: Both shortest + GG > 50 + 2-in-a-row > 50 + Over 1.5 > 50 + halves.
    pre_split = bool(both_shortest and gg_yes is not None and gg_yes > 50
                      and row2_yes is not None and row2_yes > 50
                      and tot_o15[0] is not None and tot_o15[0] > 50 and halves_ok)
    joint_strong = bool(pre_split and both is not None and both >= 55 and gg_yes >= 55
                        and split_ok and alone_low)
    if joint_strong: joint_state = "STRONG"
    elif pre_split: joint_state = "MIXED"  # looked strong, failed the split
    else: joint_state = "WEAK"
    # Goal Range: total only. Shortest line reported, never used as shape.
    gr = _norm(secs.get("goal_range") or {})
    # Shortest = HIGHEST normalized % (lowest odds). min() would pick the longest odds.
    gr_shortest = max(gr, key=lambda k: gr[k]) if gr else None
    gr_line = f"Goal Range: shortest {gr_shortest} ({_fmt(gr.get(gr_shortest))}) — total only, NOT shape." if gr_shortest else "Goal Range: not found."

    # ---- STEP 4: LIE 2 — ONLY if A STRONG + B STRONG + JOINT STRONG ----
    u35_norm = tot_u35[1]
    lie = bool(a_state == "STRONG" and b_state == "STRONG" and joint_state == "STRONG"
               and u35_norm is not None and u35_norm > 50)
    if a_state == "STRONG" and b_state == "STRONG" and joint_state == "STRONG":
        lie_note = (f"Lie 2 FIRED: Under 3.5 norm {_fmt(u35_norm)} disagrees with A + B + Joint — lazy pick, never take it."
                    if lie else f"Under 3.5 norm {_fmt(u35_norm)} does not disagree enough to call a lie.")
    else:
        lie_note = "Lie 2 does NOT fire: A + B + Joint do not all say score. No lie."

    # ---- STEP 5: PICK with strength label ----
    a2, b2 = (a_o15[0] or 0), (b_o15[0] or 0)
    a3, b3 = (a_o25[0] or 0), (b_o25[0] or 0)
    stronger = "home" if (a2, a3) >= (b2, b3) else "away"
    stronger_name = home_team if stronger == "home" else away_team
    stronger_2p = a2 if stronger == "home" else b2
    weaker_name = away_team if stronger == "home" else home_team

    a_line = (f"A {home_team} [{a_state}]: Over 0.5 {_lang(a_o05[0])}, 2+ {_lang(a_o15[0])}, 3+ {_lang(a_o25[0])}, "
              f"Exact 0 {_fmt(a_exact.get('0'))} / 1 {_fmt(a_exact.get('1'))} / 2 {_fmt(a_exact.get('2'))}, "
              f"Opp Clean Sheet No {_lang(a_cs_no)}, Half Over 0.5 1st {_fmt(a_h1[0])} / 2nd {_fmt(a_h2[0])}")
    b_line = (f"B {away_team} [{b_state}]: Over 0.5 {_lang(b_o05[0])}, 2+ {_lang(b_o15[0])}, 3+ {_lang(b_o25[0])}, "
              f"Exact 0 {_fmt(b_exact.get('0'))} / 1 {_fmt(b_exact.get('1'))} / 2 {_fmt(b_exact.get('2'))}, "
              f"Opp Clean Sheet No {_lang(b_cs_no)}, Half Over 0.5 1st {_fmt(b_h1[0])} / 2nd {_fmt(b_h2[0])}")
    j_line = (f"Joint [{joint_state}]: Both {_fmt(both)} (shortest: {'yes' if both_shortest else 'no'}), Only Home {_fmt(only_home)} / Only Away {_fmt(only_away)}, "
              f"GG Yes {_lang(gg_yes)}, 2-in-a-row Yes {_lang(row2_yes)} (split: Home {_fmt(h_row2)} vs Away {_fmt(a_row2)}), "
              f"Lead-by-2 Yes {_lang(lead2_yes)} (split: Home {_fmt(h_lead2)} vs Away {_fmt(a_lead2)}), "
              f"Total Over 0.5 {_fmt(tot_o05[0])} / Over 1.5 {_lang(tot_o15[0])} / Over 2.5 {_lang(tot_o25[0])}, "
              f"Halves Over 0.5 1st {_fmt(ht1[0])} / 2nd {_fmt(ht2[0])}. {gr_line}")

    picks = []
    branch = "NO BET"
    shape = ""
    if a_state == "STRONG" and b_state == "STRONG" and joint_state == "STRONG":
        branch = "BRANCH 1 — LOCK"
        shape = f"Both score, total 2-3. Shape: {stronger_name} 2+ and {weaker_name} scores."
        if stronger == "home":
            picks.append({"key": "home_over_1_5", "label": f"{home_team} to score 2+", "field": "home_over_1_5",
                          "confidence": f"Stronger 2+ {_fmt(stronger_2p)} — strong", "pct": stronger_2p, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Stronger side on 2+: {home_team} Over 1.5 norm {stronger_2p}% vs {away_team} {b2}%.", "outcome": None, "tier": "PICK 1"})
            picks.append({"key": "btts", "label": "Both Teams To Score / GG Yes", "field": "btts",
                          "confidence": f"GG Yes {_fmt(gg_yes)} — strong", "pct": gg_yes, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Joint STRONG: Both {_fmt(both)}, GG Yes {_fmt(gg_yes)}, split survives.", "outcome": None, "tier": "PICK 2"})
            picks.append({"key": "1x", "label": f"{home_team} to win", "field": "1x",
                          "confidence": "Stronger side", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Stronger side on 2+/3+ is {home_team}, so {home_team} to win.", "outcome": None, "tier": "PICK 3"})
        else:
            picks.append({"key": "away_over_1_5", "label": f"{away_team} to score 2+", "field": "away_over_1_5",
                          "confidence": f"Stronger 2+ {_fmt(stronger_2p)} — strong", "pct": stronger_2p, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Stronger side on 2+: {away_team} Over 1.5 norm {stronger_2p}% vs {home_team} {a2}%.", "outcome": None, "tier": "PICK 1"})
            picks.append({"key": "btts", "label": "Both Teams To Score / GG Yes", "field": "btts",
                          "confidence": f"GG Yes {_fmt(gg_yes)} — strong", "pct": gg_yes, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Joint STRONG: Both {_fmt(both)}, GG Yes {_fmt(gg_yes)}, split survives.", "outcome": None, "tier": "PICK 2"})
            picks.append({"key": "x2", "label": f"{away_team} to win", "field": "x2",
                          "confidence": "Stronger side", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Stronger side on 2+/3+ is {away_team}, so {away_team} to win.", "outcome": None, "tier": "PICK 3"})
        if tot_o25[0] is not None and tot_o25[0] > 50:
            picks.append({"key": "over_2_5", "label": "Total Over 2.5", "field": "over_2_5",
                          "confidence": f"Over 2.5 norm {_fmt(tot_o25[0])}", "pct": tot_o25[0], "a": None, "b": None, "league": None, "avg": None,
                          "decision": "YES", "reason": f"Joint supports it: Total Over 2.5 norm {_fmt(tot_o25[0])}.", "outcome": None, "tier": "PICK 4"})
        main = picks[0]
    elif ((a_state == "STRONG" and b_state in ("CAPPED", "WEAK")) or (b_state == "STRONG" and a_state in ("CAPPED", "WEAK"))) and joint_state == "MIXED":
        # BRANCH 2 — LEAN. Strong side = the STRONG one. Strongest pick must be >= 51%.
        strong_side = "home" if a_state == "STRONG" else "away"
        if stronger_2p >= 51:
            branch = "BRANCH 2 — LEAN"
            shape = f"{stronger_name} 2-0 / 2-1. Second shape: {stronger_name} 1-0."
            if strong_side == "home":
                picks.append({"key": "home_over_1_5", "label": f"{home_team} Over 1.5 (to score 2+) — LEAN", "field": "home_over_1_5",
                              "confidence": _lang(stronger_2p), "pct": stronger_2p, "a": None, "b": None, "league": None, "avg": None,
                              "decision": "YES", "reason": f"LEAN, not a lock: {home_team} Over 1.5 norm {stronger_2p}%. B capped/weak, Joint mixed.", "outcome": None, "tier": "PICK 1 — LEAN"})
                picks.append({"key": "1x", "label": f"{home_team} to win — LEAN", "field": "1x",
                              "confidence": "Stronger side", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                              "decision": "YES", "reason": f"Stronger side on 2+/3+ is {home_team}, so {home_team} to win. LEAN.", "outcome": None, "tier": "PICK 2 — LEAN"})
            else:
                picks.append({"key": "away_over_1_5", "label": f"{away_team} Over 1.5 (to score 2+) — LEAN", "field": "away_over_1_5",
                              "confidence": _lang(stronger_2p), "pct": stronger_2p, "a": None, "b": None, "league": None, "avg": None,
                              "decision": "YES", "reason": f"LEAN, not a lock: {away_team} Over 1.5 norm {stronger_2p}%. A capped/weak, Joint mixed.", "outcome": None, "tier": "PICK 1 — LEAN"})
                picks.append({"key": "x2", "label": f"{away_team} to win — LEAN", "field": "x2",
                              "confidence": "Stronger side", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                              "decision": "YES", "reason": f"Stronger side on 2+/3+ is {away_team}, so {away_team} to win. LEAN.", "outcome": None, "tier": "PICK 2 — LEAN"})
            if tot_o25[0] is not None and tot_o25[0] >= 51:
                picks.append({"key": "over_2_5", "label": "Total Over 2.5 — LEAN only", "field": "over_2_5",
                              "confidence": f"Over 2.5 norm {_lang(tot_o25[0])}", "pct": tot_o25[0], "a": None, "b": None, "league": None, "avg": None,
                              "decision": "LEAN", "reason": f"Total as a lean, not a lock: Over 2.5 norm {_fmt(tot_o25[0])}.", "outcome": None, "tier": "PICK 3 — LEAN"})
            main = picks[0]
        else:
            branch = "NO BET"
            picks.append({"key": "no_pick", "label": "No pick — strongest pick under 51%", "field": "no_pick",
                          "confidence": "", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                          "decision": "SKIP", "reason": f"Branch 2 shape, but strongest pick is {stronger_name} to score 2+ at {_fmt(stronger_2p)} — under 51%. No pick.", "outcome": None, "tier": ""})
            main = None
    else:
        branch = "NO BET"
        _others = []
        if gg_yes is not None:
            _others.append(f"GG Yes {_fmt(gg_yes)} — not a pick: GG/Both needs Branch 1 (A + B + Joint all STRONG)")
        if tot_o25[0] is not None:
            _others.append(f"Total Over 2.5 {_fmt(tot_o25[0])} — {'under 51%' if tot_o25[0] < 51 else 'needs a branch to fire'}")
        _others_txt = (" Closest others: " + "; ".join(_others) + ".") if _others else ""
        reason = (f"A {a_state} + B {b_state} + Joint {joint_state} — no branch fires. "
                  f"Strongest pick: {stronger_name} to score 2+ at {_fmt(stronger_2p)} — "
                  f"{'under 51%, so no pick' if stronger_2p < 51 else 'but no branch fires, so no pick'}.{_others_txt}")
        picks.append({"key": "no_pick", "label": "No pick — no branch fires", "field": "no_pick",
                      "confidence": "", "pct": None, "a": None, "b": None, "league": None, "avg": None,
                      "decision": "SKIP", "reason": reason, "outcome": None, "tier": ""})
        main = None
    # ---- STEP 6: LOG — shape, not just win/loss ----
    pick_txt = (" + ".join(p["label"] for p in picks) if main
                else f"NO PICK — strongest: {stronger_name} to score 2+ at {_fmt(stronger_2p)}")
    log = {"A": a_state, "B": b_state, "Joint": joint_state, "Lie 2?": "Yes" if lie else "No",
           "Branch": branch, "Predicted shape": shape or "—", "Pick": pick_txt, "Result": ""}
    log_line = (f"LOG | A: {a_state} | B: {b_state} | Joint: {joint_state} | Lie 2? {'Yes' if lie else 'No'} | "
                f"Branch: {branch} | Predicted shape: {shape or '—'} | Pick: {pick_txt} | Result: (settle later)")
    if main:
        story = f"{home_team} vs {away_team}. {branch}. {a_line} | {b_line} | {j_line} | {lie_note} | PICK: {pick_txt} | {log_line}"
    else:
        story = f"{home_team} vs {away_team}. {branch}. {a_line} | {b_line} | {j_line} | {lie_note} | {log_line}"
    decision = "BET" if main else "NO BET"
    return {"picks": picks, "agreement": {"A": a_state, "B": b_state, "Joint": joint_state, "Lie 2?": ("Yes" if lie else "No"), "Branch": branch}, "decision": decision, "decision_reason": story, "main_pick": main,
            "a_state": a_state, "b_state": b_state, "joint_state": joint_state, "lie_2": lie,
            "predicted_shape": shape, "main_pick_pct": (main.get("pct") if main else None),
            "survivors": [pp for pp in picks if pp["decision"] == "YES"],
            "derived": {pp["field"]: (True if pp["decision"] == "YES" else None) for pp in picks},
            "is_proven_lock": bool(main is not None and branch.startswith("BRANCH 1")),
            "lock_label": (branch if main else None), "branch": branch, "log": log}

def _card_html(m, filt, settled=False):
    home = m.get("home_team") or "?"; away = m.get("away_team") or "?"
    fixture = f"{home} vs {away}"
    if settled:
        hs = m.get("home_score"); aws = m.get("away_score")
        fixture += f" — {hs}-{aws}" if hs is not None and aws is not None else ""
    dec = filt.get("decision") or "NO BET"
    is_bet = dec == "BET"
    color = "#22c55e" if is_bet else "#ef4444"
    bg = "#22c55e22" if is_bet else "#ef444422"
    main = filt.get("main_pick")
    _ml = main['label'] if main else ""
    main_txt = (_ml if "LEAN" in _ml else f"{_ml} {main.get('decision') or 'YES'}") if main else "No Main — NO BET"
    lines = []
    for p in filt.get("picks") or []:
        is_main = bool(main and p["key"] == main["key"] and p["decision"] == main.get("decision"))
        _d = p["decision"]
        # Branch 2 pick labels already say LEAN — badge must say LEAN too, not "LEAN YES".
        badge = "MAIN" if is_main else (("LEAN" if "LEAN" in p["label"] else "YES") if _d == "YES" else ("LEAN" if _d in ("LEAN", "LEAN YES") else ("LEAN NO" if _d == "LEAN NO" else ("NO" if _d == "NO" else "—"))))
        bcol = "#22c55e" if _d == "YES" else ("#f59e0b" if _d in ("LEAN", "LEAN YES", "LEAN NO") else ("#ef4444" if _d == "NO" else "#64748b"))
        _conf = p.get("confidence") or ""
        if _conf: badge = f"{badge} · {_conf}"
        outcome = ""
        if settled and p.get("outcome") is not None:
            outcome = " ✅ WIN" if p.get("outcome") == 1 else " ❌ LOSS"
        lines.append(f"<div style='display:flex;justify-content:space-between;gap:12px;padding:6px 0;border-bottom:1px solid #1e293b'><span style='color:#e2e8f0'>{p['label']}</span><span style='color:{bcol};font-weight:700'>{badge}{outcome}</span></div><div style='font-size:0.82rem;color:#94a3b8;margin-bottom:4px'>{p.get('reason','')}</div>")
    agree = filt.get("agreement") or {}
    _log = filt.get("log") or {}
    if _log:
        agree_txt = f"A: {_log.get('A','-')} · B: {_log.get('B','-')} · Joint: {_log.get('Joint','-')} · Lie 2? {_log.get('Lie 2?','-')} · Branch: {_log.get('Branch','-')}"
    elif agree:
        agree_txt = " · ".join(f"{k}: {v}" for k, v in agree.items())
    else:
        agree_txt = ""
    _is_lock = bool(filt.get("is_proven_lock"))
    _status = ("MAIN" if is_bet else "NO BET")
    _branch = filt.get("branch") or filt.get("lock_label") or ""
    _branch_txt = f" • {_branch}" if _branch else ""
    head = f"<div style='background:{bg};border:1px solid {color};border-radius:12px;padding:14px 16px'><div style='font-size:0.75rem;letter-spacing:0.08em;font-weight:700;color:{color}'>{dec}{_branch_txt} • {_status}</div><div style='font-size:1.25rem;font-weight:800;color:#f1f5f9;margin-top:4px'>{fixture}</div><div style='font-size:1.05rem;font-weight:700;color:#e2e8f0;margin-top:4px'>Main: {main_txt}</div><div style='font-size:0.88rem;color:#94a3b8;margin-top:2px'>{filt.get('decision_reason','')}</div></div>"
    _agree_line = f"<div style='font-size:0.78rem;color:#64748b;margin-top:8px'>Agreement: {agree_txt}</div>" if agree_txt else ""
    return f"<div class='match-card'>{head}<div style='margin-top:10px'>{''.join(lines)}</div>{_agree_line}</div>"

def _filt_from_db_row(m):
    picks = []
    for r in m.get("picks") or []:
        if r.get("is_implied"): continue
        picks.append({"key": r.get("category_key"), "label": r.get("label"), "field": r.get("field"), "confidence": r.get("confidence", ""),
                      "a": r.get("a_pct"), "b": r.get("b_pct"), "league": r.get("league_pct"), "avg": r.get("avg_pct"),
                      "decision": r.get("decision"), "pct": r.get("pct"), "reason": "", "outcome": r.get("outcome")})
    main = None
    for p in picks:
        if p["key"] == m.get("main_pick_key"): main = p
    # rebuild reason from decision — old DB rows can hold a bool in these fields; coerce, never crash
    _dec = m.get("decision")
    _reason = m.get("decision_reason")
    _log = {"A": m.get("a_state") or "-", "B": m.get("b_state") or "-", "Joint": m.get("joint_state") or "-",
            "Lie 2?": ("Yes" if m.get("lie_2") else "No"), "Branch": m.get("branch") or "-",
            "Predicted shape": m.get("predicted_shape") or "—", "Pick": m.get("main_pick_label") or "-"}
    return {"picks": picks, "agreement": {"A": _log["A"], "B": _log["B"], "Joint": _log["Joint"], "Lie 2?": _log["Lie 2?"], "Branch": _log["Branch"]},
            "branch": m.get("branch"), "log": _log, "decision": _dec if isinstance(_dec, str) and _dec else "BET",
            "decision_reason": _reason if isinstance(_reason, str) else "", "main_pick": main,
            "survivors": [p for p in picks if p["decision"] == "YES"],
            "derived": {pp["field"]: (True if pp["decision"]=="YES" else None) for pp in picks},
            "is_proven_lock": False,
            "lock_label": ("All Red 9 / 9 in our logic" if isinstance(_reason, str) and "All Red" in _reason else ("Under 3-Gate 5 / 5 in our logic" if isinstance(_reason, str) and "3-Gate" in _reason else ("Proven 18 / 18 in our logic" if isinstance(_reason, str) and _reason.startswith("LOCK") else None)))}


# ---------------- Performance summary (aggregate, same card design) ----------------
def _perf_summary_html(settled):
    """Aggregate performance across ALL settled matches. Same card design, no new tabs."""
    from collections import Counter, defaultdict
    total = len(settled)
    # Per-match aggregates
    main_w = main_l = main_n = 0
    bet_n = nobet_n = 0
    by_main = defaultdict(lambda: [0, 0])  # label -> [wins, total]
    by_dir = defaultdict(lambda: [0, 0])   # direction bucket -> [wins, total] for Main bets
    by_pick = defaultdict(lambda: [0, 0])  # pick key -> [wins, total graded]
    by_pick_label = {}
    all_w = all_n = 0
    main_results = []  # (label, won) newest first (settled is id DESC)
    over_lean = [0, 0]
    for m in settled:
        filt = _filt_from_db_row(m)
        dec = (filt.get("decision") or "").upper()
        if dec == "BET": bet_n += 1
        else: nobet_n += 1
        picks = filt.get("picks") or []
        # Direction from the 6 signals (exclude under_3_5, 1x, x2)
        sig_keys = ["over_1_5", "over_2_5", "over_3_5", "btts", "home_scores", "away_scores"]
        no_c = sum(1 for pp in picks if pp.get("key") in sig_keys and pp.get("decision") == "NO")
        yes_c = sum(1 for pp in picks if pp.get("key") in sig_keys and pp.get("decision") == "YES")
        if no_c >= 5: d_bucket = "Under Direction (5-6 NOs)"
        elif yes_c == 6: d_bucket = "Over Direction (6 YESs)"
        else: d_bucket = "Split (3-4 NOs)"
        # Main outcome
        main = filt.get("main_pick")
        if main:
            mo = main.get("outcome")
            if mo is not None:
                label = main.get("label") or main.get("key") or "Main"
                by_main[label][1] += 1; by_dir[d_bucket][1] += 1
                if mo == 1:
                    main_w += 1; by_main[label][0] += 1; by_dir[d_bucket][0] += 1; main_results.append((label, 1))
                else:
                    main_l += 1; main_results.append((label, 0))
            else:
                main_n += 1
        # Every graded pick
        for pp in picks:
            o = pp.get("outcome")
            if o is None: continue
            k = pp.get("key") or pp.get("field") or "?"
            by_pick[k][1] += 1; by_pick_label[k] = pp.get("label") or k
            all_w += (1 if o == 1 else 0); all_n += 1
            if o == 1: by_pick[k][0] += 1
            if k == "over_2_5" and pp.get("decision") == "LEAN":
                over_lean[1] += 1; over_lean[0] += (1 if o == 1 else 0)
    def _pct(w, n): return f"{(100.0*w/n):.0f}%" if n else "—"
    main_total = main_w + main_l
    main_pct = _pct(main_w, main_total)
    # Last 10 Main results, newest first -> show oldest-to-newest so form reads left-to-right
    last10 = main_results[:10][::-1]
    form = "".join(["<span style='color:#22c55e;font-weight:800'>W </span>" if w else "<span style='color:#ef4444;font-weight:800'>L </span>" for _, w in last10]) or "—"
    # Rows
    def _row(label, w, n, bold=False):
        b = "font-weight:800;" if bold else ""
        return (f"<div style='display:flex;justify-content:space-between;gap:12px;padding:6px 0;border-bottom:1px solid #1e293b'>"
                f"<span style='color:#e2e8f0;{b}'>{label}</span>"
                f"<span style='color:#e2e8f0;{b}'>{w} / {n} &nbsp;·&nbsp; {_pct(w, n)}</span></div>")
    main_rows = "".join(_row(f"Main — {k}", v[0], v[1]) for k, v in sorted(by_main.items(), key=lambda kv: -kv[1][1])) or _row("Main — none graded yet", 0, 0)
    dir_rows = "".join(_row(f"Main in {k}", v[0], v[1]) for k, v in sorted(by_dir.items(), key=lambda kv: -kv[1][1])) or _row("Main by Direction — none yet", 0, 0)
    pick_order = ["under_3_5", "home_scores", "away_scores", "over_2_5", "over_1_5", "over_3_5", "btts", "1x", "x2"]
    pick_rows = "".join(_row(f"{by_pick_label.get(k, k)}", by_pick[k][0], by_pick[k][1]) for k in pick_order if k in by_pick)
    pick_rows += "".join(_row(f"{by_pick_label.get(k, k)}", v[0], v[1]) for k, v in sorted(by_pick.items()) if k not in pick_order)
    if not pick_rows: pick_rows = _row("Picks — none graded yet", 0, 0)
    over_lean_row = _row("Over 2.5 LEAN only (not Main)", over_lean[0], over_lean[1]) if over_lean[1] else ""
    head = (f"<div style='background:#22c55e22;border:1px solid #22c55e;border-radius:12px;padding:14px 16px'>"
            f"<div style='font-size:0.75rem;letter-spacing:0.08em;font-weight:700;color:#22c55e'>PERFORMANCE • ALL SETTLED MATCHES</div>"
            f"<div style='font-size:1.25rem;font-weight:800;color:#f1f5f9;margin-top:4px'>Settled: {total} &nbsp;·&nbsp; Main: {main_w} / {main_total} — {main_pct}</div>"
            f"<div style='font-size:0.88rem;color:#94a3b8;margin-top:2px'>Main losses: {main_l} &nbsp;·&nbsp; BET decisions: {bet_n} &nbsp;·&nbsp; NO BET decisions: {nobet_n} &nbsp;·&nbsp; All graded picks: {all_w} / {all_n} — {_pct(all_w, all_n)}</div>"
            f"<div style='font-size:0.88rem;color:#94a3b8;margin-top:2px'>Last 10 Main (oldest → newest): {form}</div></div>")
    body = (f"<div style='margin-top:10px'><div style='font-size:0.9rem;font-weight:800;color:#f1f5f9;margin:8px 0 2px'>By Main pick</div>{main_rows}"
            f"<div style='font-size:0.9rem;font-weight:800;color:#f1f5f9;margin:10px 0 2px'>By Direction (Main bets only)</div>{dir_rows}"
            f"<div style='font-size:0.9rem;font-weight:800;color:#f1f5f9;margin:10px 0 2px'>By pick (every graded pick, YES / NO / LEAN)</div>{pick_rows}{over_lean_row}</div>"
            f"<div style='font-size:0.78rem;color:#64748b;margin-top:8px'>Graded: Main Under 3.5 = total ≤ 3.</div>")
    return f"<div class='match-card'>{head}{body}</div>"

# ---------------- UI ----------------
st.set_page_config(page_title="King — Agreement", layout="wide")
st.markdown("<style>.match-card{background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px 18px;margin:10px 0}</style>", unsafe_allow_html=True)
st.title("⚽ King — A + B + Joint")
st.caption("A-support + B-support + Joint-support. All three STRONG = PICK. Broad total (Under 3.5) is never picked alone. Store: Supabase king_matches (SQLite fallback).")

tab_new, tab_pending, tab_perf, tab_lab, tab_supabase = st.tabs(["➕ New Match", "⏳ Pending", "📊 Performance", "🧪 Lab", "🔌 Supabase"])
with tab_new:
    st.markdown("### Upload SportyBet PDF")
    st.caption("Upload the SportyBet PDF — the app parses it. Paste is only a fallback if you have no PDF.")
    pdf_file = st.file_uploader("SportyBet PDF", type=["pdf"], label_visibility="collapsed", key="pdf_new")
    pdf_text = ""
    if pdf_file is not None:
        pdf_text = extract_pdf_text(pdf_file.getvalue())
        if pdf_text.strip():
            st.caption(f"PDF read: {len(pdf_text):,} characters, {pdf_file.name}. Paste below is ignored.")
        else:
            st.warning("Could not read text from this PDF. " + (f"Reason: {LAST_PDF_ERROR}. " if LAST_PDF_ERROR else "") + "This is an app setup issue, not the PDF — add PyMuPDF to requirements.txt (pip install PyMuPDF) and redeploy, or paste the page text below instead.")
    raw_in = st.text_area("Input (fallback — paste SportyBet page text)", height=280, label_visibility="collapsed", placeholder="Paste SportyBet page text here only if you have no PDF")
    run_text = (pdf_text.strip() if pdf_text.strip() else raw_in.strip())
    if st.button("Run BEST", type="primary") and run_text:
        raw_in = run_text
        facts = parse_filter_data(raw_in.strip()); filt = compute_agreement(facts)
        st.session_state["last_eval"] = {"facts": facts, "filt": filt, "raw": raw_in.strip(), "auto_saved_id": None, "auto_save_msg": ""}
        if filt.get("decision") == "BET":
            existing = _find_existing_match(facts.get("home_team"), facts.get("away_team"), raw_in.strip(), kickoff_date=facts.get("kickoff_date"))
            if existing:
                st.session_state["last_eval"]["auto_saved_id"] = existing
                st.session_state["last_eval"]["auto_save_msg"] = f"Stored — already saved (id {existing}). Run it again anytime, no duplicate created."
            else:
                mid = save_match(facts, filt, raw_in.strip())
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
    st.markdown("### Pending matches (from Supabase king_matches — home_score empty)")
    pending = load_matches(pending_only=True)
    if pending:
        if st.button("Remove duplicate rows — keep newest per fixture", key="dedup_pending"):
            _seen = {}; _dups = []
            for _m in pending:  # load_matches is id desc, so first seen per fixture is newest
                _k = (_norm_team(_m.get("home_team")), _norm_team(_m.get("away_team")), _m.get("kickoff_date"))
                if _k in _seen: _dups.append(_m["id"])
                else: _seen[_k] = _m["id"]
            for _did in _dups: _delete_match(_did)
            st.success(f"Removed {len(_dups)} duplicate row(s), kept the newest per fixture.") if _dups else st.info("No duplicates found.")
            st.rerun()
    if not pending: st.info("No pending matches.")
    for m in pending:
        filt = _filt_from_db_row(m)
        st.markdown(_card_html(m, filt, settled=False), unsafe_allow_html=True)
        with st.expander(f"Enter result — {m.get('home_team') or '?'} vs {m.get('away_team') or '?'}"):
            st.write(f"Result for: **{m.get('home_team') or '?'} vs {m.get('away_team') or '?'}** — {m.get('decision') or ''} | Main: {m.get('main_pick_label') or '-'} {m.get('main_pick_decision') or ''}")
            c1, c2, c3 = st.columns([1,1,2])
            with c1: hs = st.number_input("Home", min_value=0, step=1, key=f"h_{m['id']}")
            with c2: aws = st.number_input("Away", min_value=0, step=1, key=f"a_{m['id']}")
            with c3:
                st.write(""); st.write("")
                if st.button("Settle", key=f"s_{m['id']}", type="primary"):
                    settle_match_db(m['id'], int(hs), int(aws)); st.success("Settled."); st.rerun()
with tab_perf:
    st.markdown("### Performance")
    settled = load_matches(settled_only=True)
    if not settled: st.info("No settled matches yet.")
    else:
        st.markdown(_perf_summary_html(settled), unsafe_allow_html=True)
        st.markdown("### Per-match cards")
        for m in settled:
            filt = _filt_from_db_row(m)
            st.markdown(_card_html(m, filt, settled=True), unsafe_allow_html=True)
with tab_lab:
    st.markdown("### Lab — test without saving")
    lab_pdf = st.file_uploader("SportyBet PDF (Lab)", type=["pdf"], label_visibility="collapsed", key="pdf_lab")
    lab_pdf_text = extract_pdf_text(lab_pdf.getvalue()) if lab_pdf is not None else ""
    if lab_pdf is not None and not lab_pdf_text.strip() and LAST_PDF_ERROR:
        st.warning("Could not read this PDF. Reason: " + LAST_PDF_ERROR + ". Add PyMuPDF to requirements.txt (pip install PyMuPDF) and redeploy, or paste the text below.")
    text_in = st.text_area("Text dump (fallback — paste if no PDF)", height=340, label_visibility="collapsed", key="lab_input")
    if lab_pdf_text.strip():
        text_in = lab_pdf_text
    if text_in.strip():
        facts = parse_filter_data(text_in.strip()); filt = compute_agreement(facts)
        tmp = {"home_team": facts.get("home_team"), "away_team": facts.get("away_team")}
        st.markdown(_card_html(tmp, filt, settled=False), unsafe_allow_html=True)
with tab_supabase:
    st.markdown("### Supabase connection test")
    st.caption("This tab tests the connection. Saving / Pending / Performance all use Supabase king_matches when configured (SQLite king.db is only a fallback if Supabase is not configured).")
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
