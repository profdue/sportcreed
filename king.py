
"""
king.py — Prematch only.
Logic: Normalize -> A alone -> B alone -> Connection 1 -> Connection 2
-> Joint, split -> Arithmetic check (floor only) -> Shape (Margin and Total split) -> Verdict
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
def extract_pdf_text(data: bytes) -> str:
    global LAST_PDF_ERROR
    try:
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        return "\n".join([p.get_text() for p in doc])
    except Exception as e:
        LAST_PDF_ERROR = str(e)
        return ""

# ---------------- Parse (same shell names, prematch odds only) ----------------
def _find_odds(text, patterns):
    for pat in patterns:
        m = re.search(pat, text, re.I|re.S)
        if m:
            nums = re.findall(r"\d+\.\d+", m.group(0))
            if nums:
                try: return [float(x) for x in nums]
                except Exception: pass
    return None

def parse_filter_data(text):
    t = text or ""
    facts = {"raw": t}
    m = re.search(r"([A-Z][A-Za-z .'-]+)\s+vs\s+([A-Z][A-Za-z .'-]+)", t)
    if m:
        facts["home_team"] = m.group(1).strip(); facts["away_team"] = m.group(2).strip()
    else:
        lines = [l.strip() for l in t.splitlines() if len(l.strip())>2]
        facts["home_team"] = lines[0] if lines else ""; facts["away_team"] = lines[1] if len(lines)>1 else ""
    facts["odds_1x2"] = _find_odds(t, [r"1X2.{0,200}?(\d+\.\d+.{0,80}?\d+\.\d+.{0,80}?\d+\.\d+)"])
    facts["odds_over25"] = _find_odds(t, [r"Over\s*2\.5.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_gg"] = _find_odds(t, [r"GG.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_teams_to_score"] = _find_odds(t, [r"Teams To Score.{0,400}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_exact_a"] = _find_odds(t, [r"Exact.*Home.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_exact_b"] = _find_odds(t, [r"Exact.*Away.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_lead2"] = _find_odds(t, [r"Lead By 2.{0,200}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_lead2_home"] = _find_odds(t, [r"Home.*Lead By 2.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_lead2_away"] = _find_odds(t, [r"Away.*Lead By 2.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_2inarow_home"] = _find_odds(t, [r"Home.*2 In A Row.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_2inarow_away"] = _find_odds(t, [r"Away.*2 In A Row.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_half1"] = _find_odds(t, [r"1st Half.{0,80}?Over 0\.5.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_half2"] = _find_odds(t, [r"2nd Half.{0,80}?Over 0\.5.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
    facts["odds_winning_margin"] = _find_odds(t, [r"Winning Margin.{0,500}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
    # League: 'Football / France Ligue 3 / SM Caen vs AS Cannes' -> 'France Ligue 3'
    lm = re.search(r"Football\s*/\s*(.+?)\s*/\s*[A-Z][A-Za-z .'-]+\s+vs\s+[A-Z][A-Za-z .'-]+", t)
    facts["league"] = lm.group(1).strip() if lm else ""
    # Kickoff: 'Thursday 03/12 20:45' -> date 03/12, time 20:45
    km = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+(\d{2}/\d{2})\s+(\d{2}:\d{2})", t)
    facts["kickoff_date"] = km.group(2) if km else ""
    facts["kickoff_time"] = km.group(3) if km else ""
    return facts

# ---------------- LOGIC ONLY — this is the only part replaced ----------------
def _side_state(to_score, exact, over15):
    if to_score is None: return "UNKNOWN"
    if exact and len(exact)>=2 and abs(exact[0]-exact[1]) < 0.03 and (over15 or 0) < 0.35:
        return "CAPPED"
    if to_score >= 0.57 and exact and exact[1] > exact[0]: return "STRONG"
    if to_score < 0.51: return "WEAK"
    if exact and exact[0] >= exact[1]: return "WEAK"
    return "CAPPED" if (over15 or 0) < 0.45 else "STRONG"

def compute_agreement(facts):
    # Normalize every market first. Never raw. Never highest implied. Never average A and B.
    n1x2 = _norm(facts.get("odds_1x2")) if facts.get("odds_1x2") else None
    n_over25 = _norm(facts.get("odds_over25")) if facts.get("odds_over25") else None
    n_gg = _norm(facts.get("odds_gg")) if facts.get("odds_gg") else None
    n_tts = _norm(facts.get("odds_teams_to_score")) if facts.get("odds_teams_to_score") else None
    n_exact_a = _norm(facts.get("odds_exact_a")) if facts.get("odds_exact_a") else None
    n_exact_b = _norm(facts.get("odds_exact_b")) if facts.get("odds_exact_b") else None
    n_lead2 = _norm(facts.get("odds_lead2")) if facts.get("odds_lead2") else None
    # STEP 1 / 2: A alone, B alone
    a_to_score = (1 - n_exact_a[0]) if n_exact_a else None
    b_to_score = (1 - n_exact_b[0]) if n_exact_b else None
    a_2plus = (n_exact_a[2]+n_exact_a[3]) if n_exact_a and len(n_exact_a)>=4 else None
    b_2plus = (n_exact_b[2]+n_exact_b[3]) if n_exact_b and len(n_exact_b)>=4 else None
    a_state = _side_state(a_to_score, n_exact_a, a_2plus)
    b_state = _side_state(b_to_score, n_exact_b, b_2plus)
    # STEP 3 / 4: Connection 1 (A scores vs B concedes), Connection 2 (B scores vs A concedes)
    both = n_tts[3] if n_tts and len(n_tts)>=4 else (n_gg[0] if n_gg else None)
    only_home = n_tts[1] if n_tts and len(n_tts)>=4 else None
    only_away = n_tts[2] if n_tts and len(n_tts)>=4 else None
    none_p = n_tts[0] if n_tts and len(n_tts)>=4 else None
    def _conn(to_score):
        if to_score is None: return "UNKNOWN"
        if to_score >= 0.75: return "WIDE OPEN"
        if to_score >= 0.51: return "OPEN"
        return "CLOSED"
    conn1 = _conn(a_to_score); conn2 = _conn(b_to_score)
    # STEP 5: Joint, then split
    lead2_yes = n_lead2[0] if n_lead2 else None
    lead2_home = _norm(facts.get("odds_lead2_home"))[0] if facts.get("odds_lead2_home") else None
    lead2_away = _norm(facts.get("odds_lead2_away"))[0] if facts.get("odds_lead2_away") else None
    joint_survives = True; reasons = []
    if lead2_home is not None and lead2_away is not None and max(lead2_home, lead2_away) > 2.2*(min(lead2_home, lead2_away) or 0.01):
        joint_survives = False; reasons.append("Lead-by-2 split: one side dominates, Joint is one side only.")
    if only_home is not None and both is not None and only_home >= 0.30 and both <= 0.55:
        joint_survives = False; reasons.append("Only Home live (alone to nil), Joint fails split.")
    if only_away is not None and both is not None and only_away >= 0.30 and both <= 0.55:
        joint_survives = False; reasons.append("Only Away live (alone to nil), Joint fails split.")
    joint = "STRONG" if (both and both>=0.57 and joint_survives) else ("MIXED" if both and both>=0.50 else "WEAK")
    # STEP 5b: Arithmetic check, floor only. Lead AND Both guarantees Over 2.5.
    over25 = n_over25[0] if n_over25 else None
    lie2_floor = (lead2_yes + both - 1.0) if (lead2_yes is not None and both is not None and over25 is not None) else None
    lie2 = bool(lie2_floor > over25) if lie2_floor is not None else None
    # STEP 6: Shape, Margin and Total are separate. Margin ONLY from Winning Margin market.
    has_wm = bool(facts.get("odds_winning_margin"))
    margin_pred = "NOT PREDICTED — Winning Margin not in PDF" if not has_wm else "FROM WINNING MARGIN MARKET ONLY"
    if conn1 in ("OPEN","WIDE OPEN") and conn2 in ("OPEN","WIDE OPEN"):
        if lead2_yes is not None and lead2_yes >= 0.57:
            shape = "Both, pull away"; shape_total = "Over 2.5 AND Over 3.5 — Under 3.5 does NOT follow"
        elif a_2plus is not None and b_2plus is not None and (a_2plus + b_2plus) < 0.70:
            shape = "Both, by 0 — 1-1"; shape_total = "Under 2.5 AND Under 3.5 — total 2"
        else:
            shape = "Both, by 1"; shape_total = "Over 2.5 AND Under 3.5 — total 3"
    elif conn1 in ("OPEN","WIDE OPEN") and conn2 == "CLOSED":
        shape = "One side only — A scores"; shape_total = "Depends on A 2+"
    elif conn2 in ("OPEN","WIDE OPEN") and conn1 == "CLOSED":
        shape = "One side only — B scores"; shape_total = "Depends on B 2+"
    else:
        shape = "None — 0-0 shape"; shape_total = "Under 2.5 AND Under 3.5 — total 0"
    # STEP 7: Verdict
    strongest = max([x for x in [a_to_score, b_to_score, both, over25] if x is not None], default=0)
    if a_state=="STRONG" and b_state=="STRONG" and joint=="STRONG" and strongest>=0.57:
        verdict = "BEST"
    elif strongest >= 0.51 and shape != "None — 0-0 shape":
        verdict = "LEAN"
    else:
        verdict = "NO BET"
    stronger_side = "A (Home)" if (a_2plus or 0) >= (b_2plus or 0) else "B (Away)"
    picks = []
    if verdict in ("BEST","LEAN"):
        picks.append(f"Stronger side to score 2+: {stronger_side} — A 2+ {_pct(a_2plus)}% vs B 2+ {_pct(b_2plus)}%")
        if both and both>=0.50 and joint_survives:
            picks.append(f"Both Teams To Score / GG Yes — Both {_pct(both)}% ({_lang(both)})")
        picks.append(f"Stronger side to win / X2: {stronger_side}")
        picks.append(f"Shape-implied total: {shape_total} — Shape: {shape} — {verdict}, not a lock")
    else:
        picks.append("No pick — NO BET.")
    # Keep old keys the card / storage already use, so UI does not change.
    return {
        "decision": "BET" if verdict in ("BEST","LEAN") else "NO BET",
        "verdict": verdict, "branch": verdict,
        "a_state": a_state, "b_state": b_state, "joint_state": joint,
        "conn1": conn1, "conn2": conn2,
        "a_to_score": a_to_score, "b_to_score": b_to_score, "a_2plus": a_2plus, "b_2plus": b_2plus,
        "both": both, "only_home": only_home, "only_away": only_away, "none_p": none_p,
        "over25": over25, "lead2_yes": lead2_yes, "lead2_home": lead2_home, "lead2_away": lead2_away,
        "lie_2": int(bool(lie2)) if lie2 is not None else 0, "lie2": lie2, "lie2_floor": lie2_floor,
        "joint_survives_split": joint_survives, "joint_split_reasons": reasons,
        "predicted_shape": shape, "shape": shape, "shape_total": shape_total,
        "margin_pred": margin_pred, "has_winning_margin": has_wm,
        "strongest": strongest, "stronger_side": stronger_side,
        "main_pick_label": picks[0] if picks else "", "main_pick_decision": verdict, "main_pick_pct": strongest,
        "main_pick_key": "stronger_2plus",
        "picks": picks, "decision_reason": "; ".join(reasons) if reasons else shape_total,
        "sections": {"a_state": a_state, "b_state": b_state, "joint_state": joint, "conn1": conn1, "conn2": conn2, "shape": shape, "shape_total": shape_total, "margin_pred": margin_pred, "lie2": lie2, "lie2_floor": lie2_floor,
          "a_to_score": a_to_score, "b_to_score": b_to_score, "a_exact": list(n_exact_a) if n_exact_a else None, "b_exact": list(n_exact_b) if n_exact_b else None, "a_2plus": a_2plus, "b_2plus": b_2plus, "both": both},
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
    return f"{side}: {st} — to score {_p(ts)}, exact 0 goals {e0}, exact 1 goal {e1} (gap {gap}), 2+ {_p(two)} — {why}"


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
st.caption("Prematch only. Normalize → A → B → Connection 1 → Connection 2 → Joint, split → Arithmetic check → Shape → Verdict.")
tab_new, tab_pending, tab_perf, tab_lab, tab_supabase = st.tabs(["New", "Pending", "Performance", "Lab", "Supabase"])
with tab_new:
    pdf = st.file_uploader("SportyBet PDF", type=["pdf"], label_visibility="collapsed", key="pdf_new")
    pdf_text = extract_pdf_text(pdf.getvalue()) if pdf is not None else ""
    if pdf is not None and not pdf_text.strip() and LAST_PDF_ERROR:
        st.warning("Could not read this PDF. Reason: " + LAST_PDF_ERROR)
    raw_in = st.text_area("Input (fallback — paste SportyBet page text)", height=280, label_visibility="collapsed", placeholder="Paste SportyBet page text here only if you have no PDF", value=pdf_text)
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
    if not pending: st.info("No pending matches.")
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
    _all = load_matches(pending_only=False)
    # YOUR RULE: Performance = only matches with an actual score. Pending (no actual) never appears here.
    _all = [m for m in _all if m.get("actual_home_goals") is not None and m.get("actual_away_goals") is not None]
    if not _all:
        st.info("No matches in Performance yet. Enter an actual score in Pending and it will appear here.")
    else:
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
    text_in = st.text_area("Text dump (fallback — paste if no PDF)", height=340, label_visibility="collapsed", key="lab_input")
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
