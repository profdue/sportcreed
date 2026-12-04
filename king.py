
"""
king.py

Logic: Normalize -> A alone -> B alone -> Connection 1 -> Connection 2
-> Joint, split -> Over 2.5 arithmetic check (floor only) -> Shape (Margin and Total split)
-> Verdict (BEST / LEAN / NO BET)

Rule: Anything you cannot explain with prematch data alone is not a logic for prediction.
No final score. No goal times. No held/broke. No settled. No performance from results.
king_matches stores prematch predictions only. There is no settle step.
"""
import re, os, json, urllib.request, urllib.error
import streamlit as st
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "king.db"

# ---------- Supabase ----------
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
 req = urllib.request.Request(f"{url}{path}", data=(json.dumps(body).encode() if body is not None else None), headers=_sb_headers(key), method=method)
 try:
 with urllib.request.urlopen(req, timeout=15) as resp:
 raw = resp.read().decode("utf-8","ignore")
 try: return (True, resp.status, json.loads(raw) if raw else [])
 except Exception: return (True, resp.status, raw)
 except urllib.error.HTTPError as e:
 return (False, e.code, e.read().decode("utf-8","ignore")[:800])
 except Exception as e:
 return (False, 0, str(e))

# ---------- RULE 0: normalize ----------
def norm(odds):
 """odds: list of raw odds for one market -> list of normalized probs (0-1)."""
 vals = []
 for o in odds:
 try:
 f = float(o)
 vals.append(1.0/f if f>0 else 0.0)
 except Exception:
 vals.append(0.0)
 s = sum(vals) or 1.0
 return [v/s for v in vals]

def pct(x):
 return round(float(x)*100, 1) if x is not None else None

def lang(p):
 """51.2% is a coin flip that leans yes. 57%+ is strong."""
 if p is None: return ""
 if p >= 0.57: return "strong"
 if p >= 0.51: return "a coin flip that leans yes"
 return "leans no"

# ---------- PDF text ----------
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

# ---------- Parse SportyBet text -> prematch odds ----------
# Parser looks for labelled odds lines. Missing market = None, never invented.
# Expected labels (case-insensitive, flexible): see _find_odds()
def _find_odds(text, patterns):
 for pat in patterns:
 m = re.search(pat, text, re.I|re.S)
 if m:
 nums = re.findall(r"\d+\.\d+", m.group(0))
 if nums:
 try: return [float(x) for x in nums]
 except Exception: pass
 return None

def parse_prematch(text):
 t = text or ""
 def team(pats):
 for p in pats:
 m = re.search(p, t, re.I)
 if m: return m.group(1).strip()
 return ""
 home = team([r"Home\s*[:\-]\s*(.+)", r"\b([A-Z][A-Za-z .'-]+)\s+vs\s+", r"^([A-Z][A-Za-z .'-]+)\s*$"])
 away = team([r"Away\s*[:\-]\s*(.+)", r"vs\s+([A-Z][A-Za-z .'-]+)"])
 # Fallback: first two ALL-CAPS-ish lines are often teams in SportyBet dumps
 if not home or not away:
 lines = [l.strip() for l in t.splitlines() if len(l.strip())>2][:6]
 if len(lines)>=2 and not home: home = lines[0]
 if len(lines)>=2 and not away: away = lines[1]
 d = {"home_team": home, "away_team": away, "raw": t}
 # 1X2
 d["odds_1x2"] = _find_odds(t, [r"1X2.{0,200}?(\d+\.\d+.{0,80}?\d+\.\d+.{0,80}?\d+\.\d+)", r"Match Result.{0,200}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 # Total Over 2.5: Over / Under
 d["odds_over25"] = _find_odds(t, [r"Over\s*2\.5.{0,120}?(\d+\.\d+.+?\d+\.\d+)", r"Total.{0,80}?2\.5.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 # GG
 d["odds_gg"] = _find_odds(t, [r"GG.{0,80}?(\d+\.\d+.+?\d+\.\d+)", r"Both.*Score.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
 # Teams To Score: None / Only Home / Only Away / Both
 d["odds_teams_to_score"] = _find_odds(t, [r"Teams To Score.{0,400}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 # Exact Goals A / B - look for lines with 0/1/2/3+
 d["odds_exact_a"] = _find_odds(t, [r"Exact.*Home.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)", r"Home.*Exact.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 d["odds_exact_b"] = _find_odds(t, [r"Exact.*Away.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)", r"Away.*Exact.{0,300}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 # Clean Sheet No: opponent does NOT keep clean sheet = team scores. Use Clean Sheet markets if present.
 d["odds_clean_a"] = _find_odds(t, [r"Clean Sheet.{0,40}?Home.{0,120}?(\d+\.\d+.+?\d+\.\d+)", r"Home.*Clean Sheet.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_clean_b"] = _find_odds(t, [r"Clean Sheet.{0,40}?Away.{0,120}?(\d+\.\d+.+?\d+\.\d+)", r"Away.*Clean Sheet.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 # Lead-by-2: Any Team To Lead By 2 Yes/No, plus split Home/Away if present
 d["odds_lead2"] = _find_odds(t, [r"Lead By 2.{0,200}?(\d+\.\d+.+?\d+\.\d+)", r"Lead by 2.{0,200}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_lead2_home"] = _find_odds(t, [r"Home.*Lead By 2.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_lead2_away"] = _find_odds(t, [r"Away.*Lead By 2.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 # 2-in-a-row split
 d["odds_2inarow_home"] = _find_odds(t, [r"Home.*2 In A Row.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_2inarow_away"] = _find_odds(t, [r"Away.*2 In A Row.{0,120}?(\d+\.\d+.+?\d+\.\d+)"])
 # Halves
 d["odds_half1"] = _find_odds(t, [r"1st Half.{0,80}?Over 0\.5.{0,80}?(\d+\.\d+.+?\d+\.\d+)", r"First Half.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_half2"] = _find_odds(t, [r"2nd Half.{0,80}?Over 0\.5.{0,80}?(\d+\.\d+.+?\d+\.\d+)", r"Second Half.{0,80}?(\d+\.\d+.+?\d+\.\d+)"])
 # Winning Margin - ONLY market that predicts final margin. If absent, no final margin prediction.
 d["odds_winning_margin"] = _find_odds(t, [r"Winning Margin.{0,500}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 # A/B Over 0.5/1.5/2.5 team totals
 d["odds_a_over"] = _find_odds(t, [r"Home.*Total.{0,200}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)", r"A.*Over 0\.5.{0,200}?(\d+\.\d+.+?\d+\.\d+)"])
 d["odds_b_over"] = _find_odds(t, [r"Away.*Total.{0,200}?(\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+.+?\d+\.\d+)"])
 return d

# ----------
def side_state(to_score, exact, over15):
 """to_score: P(score >=1). exact: [P0,P1,P2,P3+]. over15: P(score 2+)."""
 if to_score is None: return "UNKNOWN"
 if exact and len(exact)>=2:
 p0, p1 = exact[0], exact[1]
 if p0 is not None and p1 is not None and abs(p0-p1) < 0.03 and (over15 or 0) < 0.35:
 return "CAPPED"
 if to_score >= 0.57 and exact and exact[1] > exact[0]:
 return "STRONG"
 if to_score < 0.51:
 return "WEAK"
 if exact and exact[0] >= exact[1]:
 return "WEAK"
 return "CAPPED" if (over15 or 0) < 0.45 else "STRONG"

def compute_logic(f):
 out = {"facts": f}
 # Normalize each market
 n1x2 = norm(f["odds_1x2"]) if f.get("odds_1x2") else None
 n_over25 = norm(f["odds_over25"]) if f.get("odds_over25") else None
 n_gg = norm(f["odds_gg"]) if f.get("odds_gg") else None
 n_tts = norm(f["odds_teams_to_score"]) if f.get("odds_teams_to_score") else None
 n_exact_a = norm(f["odds_exact_a"]) if f.get("odds_exact_a") else None
 n_exact_b = norm(f["odds_exact_b"]) if f.get("odds_exact_b") else None
 n_lead2 = norm(f["odds_lead2"]) if f.get("odds_lead2") else None
 n_h1 = norm(f["odds_half1"]) if f.get("odds_half1") else None
 n_h2 = norm(f["odds_half2"]) if f.get("odds_half2") else None
 out.update({"n_1x2": n1x2, "n_over25": n_over25, "n_gg": n_gg, "n_teams_to_score": n_tts,
 "n_exact_a": n_exact_a, "n_exact_b": n_exact_b, "n_lead2": n_lead2, "n_half1": n_h1, "n_half2": n_h2})
 # A / B to score from Exact 0: P(score) = 1 - P(Exact 0). Fallback to team Over 0.5 if Exact missing.
 a_to_score = (1 - n_exact_a[0]) if n_exact_a else None
 b_to_score = (1 - n_exact_b[0]) if n_exact_b else None
 a_2plus = (n_exact_a[2]+n_exact_a[3]) if n_exact_a and len(n_exact_a)>=4 else None
 b_2plus = (n_exact_b[2]+n_exact_b[3]) if n_exact_b and len(n_exact_b)>=4 else None
 out.update({"a_to_score": a_to_score, "b_to_score": b_to_score, "a_2plus": a_2plus, "b_2plus": b_2plus})
 a_state = side_state(a_to_score, n_exact_a, a_2plus)
 b_state = side_state(b_to_score, n_exact_b, b_2plus)
 out.update({"a_state": a_state, "b_state": b_state})
 # Clean Sheet -> concede: B concedes = 1 - P(B Clean Sheet Yes). Clean Sheet market order assumed Yes/No.
 # If Clean Sheet market missing, concede is unknown, not invented from Exact.
 # For Connection we use the mirror: A to score vs B to concede are the same event from opposite sides
 # when both are available; otherwise Connection uses A to score + Teams To Score.
 # Here: B concede = B Clean Sheet No = normalized Clean Sheet market [Yes, No][1] if present.
 def clean_no(odds):
 if not odds: return None
 n = norm(odds)
 return n[1] if len(n)>=2 else None
 b_concede = clean_no(f.get("odds_clean_b"))
 a_concede = clean_no(f.get("odds_clean_a"))
 # If Clean Sheet missing, use 1 - Exact 0 of the opponent's scoring? No - that IS the same event.
 # We keep it explicit: concede = 1 - P(opponent Exact 0) is the same as opponent to score, so
 # Connection 1 openness is judged by A to score + Teams To Score Only Home, not by inventing a second number.
 out.update({"a_concede": a_concede, "b_concede": b_concede})
 # Connection 1 / 2: OPEN if to_score high AND Teams To Score shows that side can score alone or both.
 # Primary test: to_score >= 0.51 and Both >= 0.50 or Only-side >= 0.15
 both = n_tts[3] if n_tts and len(n_tts)>=4 else (n_gg[0] if n_gg else None)
 only_home = n_tts[1] if n_tts and len(n_tts)>=4 else None
 only_away = n_tts[2] if n_tts and len(n_tts)>=4 else None
 none_p = n_tts[0] if n_tts and len(n_tts)>=4 else None
 out.update({"both": both, "only_home": only_home, "only_away": only_away, "none_p": none_p})
 def conn_state(to_score):
 if to_score is None: return "UNKNOWN"
 if to_score >= 0.75: return "WIDE OPEN"
 if to_score >= 0.51: return "OPEN"
 return "CLOSED"
 conn1 = conn_state(a_to_score); conn2 = conn_state(b_to_score)
 out.update({"conn1": conn1, "conn2": conn2})
 # Joint + split
 lead2_yes = n_lead2[0] if n_lead2 else None
 lead2_home = norm(f["odds_lead2_home"])[0] if f.get("odds_lead2_home") else None
 lead2_away = norm(f["odds_lead2_away"])[0] if f.get("odds_lead2_away") else None
 out.update({"lead2_yes": lead2_yes, "lead2_home": lead2_home, "lead2_away": lead2_away})
 joint_survives = True
 reasons = []
 if lead2_home is not None and lead2_away is not None:
 if max(lead2_home, lead2_away) > 2.2 * (min(lead2_home, lead2_away) or 0.01):
 joint_survives = False; reasons.append("Lead-by-2 split: one side dominates, Joint is one side only.")
 if only_home is not None and both is not None and only_home >= 0.30 and both <= 0.55:
 joint_survives = False; reasons.append("Only Home live (alone to nil), Joint fails split.")
 if only_away is not None and both is not None and only_away >= 0.30 and both <= 0.55:
 joint_survives = False; reasons.append("Only Away live (alone to nil), Joint fails split.")
 joint = "STRONG" if (both and both>=0.57 and joint_survives) else ("MIXED" if both and both>=0.50 else "WEAK")
 out.update({"joint": joint, "joint_survives_split": joint_survives, "joint_split_reasons": reasons})
 # Step 5b: Lie 2 floor only
 over25 = n_over25[0] if n_over25 else None
 lie2 = None; lie2_floor = None
 if lead2_yes is not None and both is not None and over25 is not None:
 lie2_floor = lead2_yes + both - 1.0
 lie2 = bool(lie2_floor > over25)
 out.update({"over25": over25, "lie2_floor": lie2_floor, "lie2": lie2})
 # Step 6: Shape - Margin and Total are separate
 # Margin: ONLY from Winning Margin market. If absent, no final margin prediction.
 has_wm = bool(f.get("odds_winning_margin"))
 margin_pred = "NOT PREDICTED — Winning Margin not in PDF" if not has_wm else "FROM WINNING MARGIN MARKET ONLY — see raw odds"
 # Total / Shape from Exact + Joint
 if conn1 in ("OPEN","WIDE OPEN") and conn2 in ("OPEN","WIDE OPEN"):
 if lead2_yes is not None and lead2_yes >= 0.57:
 shape = "Both, pull away"
 shape_total = "Over 2.5 AND Over 3.5 — Under 3.5 does NOT follow"
 elif a_2plus is not None and b_2plus is not None and a_2plus < 0.50 and b_2plus < 0.50:
 # Both capped at 1-2: most likely total 2-3. Distinguish 1-1 vs by-1 by 2+ strength.
 if (a_2plus + b_2plus) < 0.70:
 shape = "Both, by 0 — 1-1"
 shape_total = "Under 2.5 AND Under 3.5 — total 2"
 else:
 shape = "Both, by 1"
 shape_total = "Over 2.5 AND Under 3.5 — total 3"
 else:
 shape = "Both, by 1"
 shape_total = "Over 2.5 AND Under 3.5 — total 3"
 elif conn1 in ("OPEN","WIDE OPEN") and conn2 == "CLOSED":
 shape = "One side only — A scores"; shape_total = "Depends on A 2+"
 elif conn2 in ("OPEN","WIDE OPEN") and conn1 == "CLOSED":
 shape = "One side only — B scores"; shape_total = "Depends on B 2+"
 else:
 shape = "None — 0-0 shape"; shape_total = "Under 2.5 AND Under 3.5 — total 0"
 out.update({"shape": shape, "shape_total": shape_total, "margin_pred": margin_pred, "has_winning_margin": has_wm})
 # Step 7: Verdict
 strongest = max([x for x in [a_to_score, b_to_score, both, over25] if x is not None], default=0)
 if a_state=="STRONG" and b_state=="STRONG" and joint=="STRONG" and strongest>=0.57:
 verdict = "BEST"
 elif strongest >= 0.51 and shape not in ("None — 0-0 shape",):
 verdict = "LEAN"
 else:
 verdict = "NO BET"
 # Picks, most specific first. Under 3.5 only as consequence, never separate.
 stronger_side = "A (Home)" if (a_2plus or 0) >= (b_2plus or 0) else "B (Away)"
 picks = []
 if verdict in ("BEST","LEAN"):
 picks.append(f"Stronger side to score 2+: {stronger_side} — A 2+ {pct(a_2plus)}% vs B 2+ {pct(b_2plus)}%")
 if both and both>=0.50 and joint_survives:
 picks.append(f"Both Teams To Score / GG Yes — Both {pct(both)}% ({lang(both)})")
 picks.append(f"Stronger side to win / X2: {stronger_side}")
 picks.append(f"Shape-implied total: {shape_total} — Shape: {shape} — {verdict}, not a lock")
 else:
 picks.append("No pick — NO BET. Strongest signal under 51%, or A and B both weak/capped, or Joint fails.")
 out.update({"verdict": verdict, "strongest": strongest, "stronger_side": stronger_side, "picks": picks})
 return out

# ---------- Storage: Supabase king_matches ----------
def _row_from_result(res):
 f = res["facts"]
 return {
 "home_team": f.get("home_team"), "away_team": f.get("away_team"),
 "a_state": res.get("a_state"), "b_state": res.get("b_state"),
 "a_to_score": res.get("a_to_score"), "b_to_score": res.get("b_to_score"),
 "a_2plus": res.get("a_2plus"), "b_2plus": res.get("b_2plus"),
 "a_exact": json.dumps(res.get("n_exact_a")) if res.get("n_exact_a") else None,
 "b_exact": json.dumps(res.get("n_exact_b")) if res.get("n_exact_b") else None,
 "conn1": res.get("conn1"), "conn2": res.get("conn2"),
 "both_pct": res.get("both"), "only_home_pct": res.get("only_home"), "only_away_pct": res.get("only_away"), "none_pct": res.get("none_p"),
 "gg_pct": (res.get("n_gg")[0] if res.get("n_gg") else None),
 "over25_pct": res.get("over25"), "lead2_pct": res.get("lead2_yes"),
 "lead2_home_pct": res.get("lead2_home"), "lead2_away_pct": res.get("lead2_away"),
 "joint": res.get("joint"), "joint_survives_split": bool(res.get("joint_survives_split")),
 "lie2": bool(res.get("lie2")) if res.get("lie2") is not None else None,
 "lie2_floor": res.get("lie2_floor"),
 "shape": res.get("shape"), "shape_total": res.get("shape_total"),
 "margin_pred": res.get("margin_pred"), "has_winning_margin": bool(res.get("has_winning_margin")),
 "verdict": res.get("verdict"), "strongest_pct": res.get("strongest"),
 "stronger_side": res.get("stronger_side"), "picks": json.dumps(res.get("picks")),
 "raw_prematch_text": (f.get("raw") or "")[:8000],
 }

def _find_existing(home, away):
 url, key = _supabase_cfg()
 if not url or not key: return None
 ok, _, rows = _sb_request("GET", f"/rest/v1/king_matches?select=id&home_team=eq.{home}&away_team=eq.{away}&order=id.desc&limit=1", key, url)
 if ok and isinstance(rows, list) and rows: return rows[0].get("id")
 return None

def save_match(res):
 url, key = _supabase_cfg()
 if not url or not key: return None
 row = _row_from_result(res)
 ok, _, data = _sb_request("POST", "/rest/v1/king_matches", key, url, body=row)
 if ok and isinstance(data, list) and data: return data[0].get("id")
 return None

def load_matches():
 url, key = _supabase_cfg()
 if not url or not key: return []
 ok, _, rows = _sb_request("GET", "/rest/v1/king_matches?select=*&order=id.desc&limit=100", key, url)
 return rows if ok and isinstance(rows, list) else []

def _delete_match(mid):
 url, key = _supabase_cfg()
 if not url or not key: return
 _sb_request("DELETE", f"/rest/v1/king_matches?id=eq.{mid}", key, url)

# ---------- UI ----------
st.set_page_config(page_title="KING
st.title("KING
st.caption("Normalize → A → B → Connection 1 → Connection 2 → Joint, split → Arithmetic check → Shape → Verdict. No final score. No goal times. No settled. Anything you cannot explain with prematch data alone is not in here.")

tab_new, tab_saved, tab_lab, tab_supabase = st.tabs(["New", "Saved", "Lab", "Supabase"])
with tab_new:
 pdf = st.file_uploader("SportyBet PDF", type=["pdf"])
 pdf_text = extract_pdf_text(pdf.getvalue()) if pdf is not None else ""
 if pdf is not None and not pdf_text.strip() and LAST_PDF_ERROR:
 st.warning("Could not read PDF: " + LAST_PDF_ERROR)
 raw_in = st.text_area("Or paste SportyBet page text (fallback)", height=220, value=pdf_text)
 if st.button("Run
 facts = parse_prematch(raw_in.strip())
 res = compute_logic(facts)
 st.session_state["last"] = res
 if st.session_state.get("last"):
 res = st.session_state["last"]; f = res["facts"]
 st.subheader(f"{f.get('home_team') or '?'} vs {f.get('away_team') or '?'}")
 c1,c2,c3 = st.columns(3)
 with c1:
 st.markdown(f"**A (Home): {res['a_state']}** \nTo score: {pct(res['a_to_score'])}% ({lang(res['a_to_score'])}) \nExact: {res['n_exact_a']} \n2+: {pct(res['a_2plus'])}%")
 with c2:
 st.markdown(f"**B (Away): {res['b_state']}** \nTo score: {pct(res['b_to_score'])}% ({lang(res['b_to_score'])}) \nExact: {res['n_exact_b']} \n2+: {pct(res['b_2plus'])}%")
 with c3:
 st.markdown(f"**Joint: {res['joint']}** — survives split: {res['joint_survives_split']} \nBoth: {pct(res['both'])}% · Only Home: {pct(res['only_home'])}% · Only Away: {pct(res['only_away'])}% · None: {pct(res['none_p'])}% \nLead-by-2 Yes: {pct(res['lead2_yes'])}% · Home split: {pct(res['lead2_home'])}% · Away split: {pct(res['lead2_away'])}%")
 st.markdown(f"**Connection 1 (A scores vs B concedes): {res['conn1']}** · **Connection 2 (B scores vs A concedes): {res['conn2']}**")
 st.markdown(f"**Over 2.5:** {pct(res['over25'])}% · **Lie 2 floor:** {pct(res['lie2_floor'])}% · **Lie 2:** {res['lie2']}")
 if res['joint_split_reasons']:
 for r in res['joint_split_reasons']: st.warning(r)
 st.markdown(f"**Shape:** {res['shape']} \n**Shape-implied total:** {res['shape_total']} \n**Margin:** {res['margin_pred']}")
 st.markdown(f"### Verdict: {res['verdict']} — Stronger side: {res['stronger_side']} — Strongest: {pct(res['strongest'])}% ({lang(res['strongest'])})")
 for p in res['picks']: st.write("• " + p)
 st.caption("Under 3.5 is never listed as a separate pick. It appears only inside Shape-implied total, as a consequence of shape.")
 if st.button("Save to king_matches"):
 ex = _find_existing(f.get("home_team"), f.get("away_team"))
 if ex: st.success(f"Already saved (id {ex}). No duplicate created.")
 else:
 mid = save_match(res)
 st.success(f"Saved to king_matches (id {mid})." if mid else "Save failed — check Supabase config.")
with tab_saved:
 st.markdown("### Saved predictions — king_matches")
 st.caption("Prematch only. No result columns. No settle step. To correct a prematch prediction, delete the row and re-run the PDF.")
 rows = load_matches()
 if not rows: st.info("No saved matches.")
 for m in rows:
 with st.expander(f"{m.get('home_team')} vs {m.get('away_team')} — {m.get('verdict')} — Shape: {m.get('shape')}"):
 st.write(f"A: {m.get('a_state')} · To score {pct(m.get('a_to_score'))}% · 2+ {pct(m.get('a_2plus'))}%")
 st.write(f"B: {m.get('b_state')} · To score {pct(m.get('b_to_score'))}% · 2+ {pct(m.get('b_2plus'))}%")
 st.write(f"Conn1: {m.get('conn1')} · Conn2: {m.get('conn2')} · Joint: {m.get('joint')} · Survives split: {m.get('joint_survives_split')}")
 st.write(f"Both: {pct(m.get('both_pct'))}% · Over 2.5: {pct(m.get('over25_pct'))}% · Lead-by-2: {pct(m.get('lead2_pct'))}% · Lie 2: {m.get('lie2')} (floor {pct(m.get('lie2_floor'))}%)")
 st.write(f"Shape: {m.get('shape')} · Total: {m.get('shape_total')} · Margin: {m.get('margin_pred')}")
 st.write(f"Verdict: {m.get('verdict')} · Stronger: {m.get('stronger_side')}")
 try:
 for p in json.loads(m.get('picks') or "[]"): st.write("• " + p)
 except Exception: pass
 if st.button("Delete this row", key=f"del_{m.get('id')}"):
 _delete_match(m.get('id')); st.rerun()

with tab_lab:
 st.markdown("### Lab — test without saving")
 lab_pdf = st.file_uploader("SportyBet PDF (Lab)", type=["pdf"], label_visibility="collapsed", key="pdf_lab")
 lab_text = extract_pdf_text(lab_pdf.getvalue()) if lab_pdf is not None else ""
 if lab_pdf is not None and not lab_text.strip() and LAST_PDF_ERROR:
 st.warning("Could not read this PDF. Reason: " + LAST_PDF_ERROR)
 lab_in = st.text_area("Text dump (fallback — paste if no PDF)", height=280, label_visibility="collapsed", key="lab_input", value=lab_text)
 if lab_in.strip():
 lf = parse_prematch(lab_in.strip()); lr = compute_logic(lf)
 st.subheader(f"{lf.get('home_team') or '?'} vs {lf.get('away_team') or '?'}")
 st.markdown(f"**A:** {lr['a_state']} · To score {pct(lr['a_to_score'])}% · 2+ {pct(lr['a_2plus'])}%")
 st.markdown(f"**B:** {lr['b_state']} · To score {pct(lr['b_to_score'])}% · 2+ {pct(lr['b_2plus'])}%")
 st.markdown(f"**Conn1:** {lr['conn1']} · **Conn2:** {lr['conn2']} · **Joint:** {lr['joint']} · Survives split: {lr['joint_survives_split']}")
 st.markdown(f"**Shape:** {lr['shape']} · **Total:** {lr['shape_total']} · **Margin:** {lr['margin_pred']}")
 st.markdown(f"### Verdict: {lr['verdict']}")
 for pp in lr['picks']: st.write("• " + pp)
with tab_supabase:
 st.markdown("### Supabase connection test")
 url, key = _supabase_cfg()
 st.write(f"**URL configured:** {'Yes' if url else 'No'}")
 st.write(f"**Key configured:** {'Yes — hidden' if key else 'No — not set'}")
 st.write("**Table tested:** `king_matches`")
 if st.button("Test Supabase connection", type="primary"):
 from urllib.request import Request, urlopen
 try:
 req = Request(f"{url}/rest/v1/king_matches?select=id&limit=1", headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"})
 with urlopen(req, timeout=10) as resp:
 st.success(f"CONNECTED — HTTP {resp.status}")
 st.code(resp.read().decode("utf-8","ignore")[:600])
 except Exception as e:
 st.error(str(e))

