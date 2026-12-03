
"""
SPORTY SAFE UNDER 3.5 — REPLACEMENT LOGIC (old FotMob A/B logic deleted).

Input: SportyBet match page — PDF text, or pasted page text.
Output: 5/5 PASS = Safe Under 3.5 conclusion. 4/5 or less = NO MATCH.

THE ONLY 5 HEADINGS USED. Nothing else. No 1X2, no GG, no 1UP, no None to Score,
no Highest Scoring Half, no FotMob A/B, no averages, no league comparison.

1. Goal Range — lowest-priced range must be 2-3
2. Over/Under 3.5 (standalone) — Under 3.5 must be <= 1.45
3. Over/Under 4.5 (standalone) — Over 4.5 must be >= 4.00
4. Any Team to lead by 3 Goals at any time — No must be <= 1.20
5. Both Halves Over 1.5 — Yes must be >= 4.00

PARSING — HOW TO PICK THE RIGHT HEADING (Tottenham vs Fulham lesson):
- Goal Range is ONE heading on p.11: "Goal Range | 3.50 | 0-1 | 1.95 | 2-3 | 3.25 | 4-6 | 39.00 | 7+"
  NOT "Goal Bounds" (different heading, appears 4x). NOT "Goal Bounds - Home/Away".
- Over/Under 3.5 / 4.5 are the STANDALONE "Over/Under" blocks on pp.1-2:
  "Over 3.5 3.10 | Under 3.5 1.39" and "Over 4.5 6.00 | Under 4.5 1.15"
  NOT "1X2 & Over/Under 3.5", NOT "Double Chance & Over/Under 3.5",
  NOT "Tottenham Over/Under" / "Fulham Over/Under" (team totals),
  NOT "Over/Under - Early Goals", NOT "1st Half - Over/Under".
  Rule: the heading must be exactly "Over/Under" and the next line must start
  with "Over 3.5" / "Over 4.5". If the heading has "&" or a team name or
  "1st Half" / "2nd Half" in it, SKIP it.
- Any Team to lead by 3 is "Any Team to lead by 3 Goals at any time"
  "Yes 4.45 | No 1.18". NOT "Home Team to lead by 3" (1.14) and NOT
  "Away Team to lead by 3" (1.01). Those are sides in disguise.
- Both Halves Over 1.5 is "Both Halves Over 1.5 | Yes 5.60 | No 1.15".
  NOT "Both Halves Under 1.5" (opposite), NOT "Goal in Both Halves".
"""
import re

def _clean(t):
    return re.sub(r"\s+", " ", t or "")

def _price_after(text, heading_pat, label_pat):
    """Find heading, then the first 'price | label' / 'label price' pair after it."""
    m = re.search(heading_pat, text, flags=re.I)
    if not m: return None, None
    tail = text[m.end(): m.end()+600]
    # PDF text often flips order: "1.39 | Under 3.5" or "Under 3.5 1.39"
    # Try both orders.
    for pat in [label_pat + r"\s*([0-9]+\.[0-9]+)", r"([0-9]+\.[0-9]+)\s*\|?\s*" + label_pat]:
        mm = re.search(pat, tail, flags=re.I)
        if mm:
            try: return float(mm.group(1)), tail[:200]
            except: pass
    return None, tail[:200]

def parse_goal_range(text):
    """Return dict {range: price} for the ONE 'Goal Range' heading (not Goal Bounds)."""
    # "Goal Range" must NOT be followed by "Bounds" and must NOT be "Goal Bounds"
    for m in re.finditer(r"Goal Range\b(?!\s*Bounds)", text, flags=re.I):
        tail = text[m.end(): m.end()+400]
        # 3.50 | 0-1 | 1.95 | 2-3 | 3.25 | 4-6 | 39.00 | 7+
        pairs = re.findall(r"([0-9]+\.[0-9]+)\s*\|?\s*(0-1|2-3|4-6|7\+)", tail)
        if len(pairs) >= 3:
            out = {rng: float(p) for p, rng in pairs}
            return out
        pairs2 = re.findall(r"(0-1|2-3|4-6|7\+)\s*([0-9]+\.[0-9]+)", tail)
        if len(pairs2) >= 3:
            return {rng: float(p) for rng, p in pairs2}
    return {}

def parse_standalone_over_under(text, line):
    """
    Standalone Over/Under only: heading is exactly 'Over/Under' with NO '&',
    NO team name, NO '1st Half' / '2nd Half' / 'Early Goals' in the heading line.
    line = '3.5' or '4.5'. Returns (over_price, under_price) or (None, None).
    """
    # Split into heading blocks: heading line followed by its prices.
    # In extracted text, blocks look like: "Over/Under | 3.10 | Over 3.5 | 1.39 | Under 3.5"
    # We scan for occurrences of 'Over {line}' and check the ~120 chars before it
    # do NOT contain '&' / team / half markers.
    for m in re.finditer(r"Over\s*" + re.escape(line) + r"\b", text):
        before = text[max(0, m.start()-250): m.start()]
        # The heading for this block is the last 'Over/Under' before this line
        hm = list(re.finditer(r"Over/Under", before))
        if not hm: continue
        heading_ctx = before[hm[-1].start():]
        if "&" in heading_ctx: continue
        if re.search(r"Tottenham|Fulham|Home|Away|1st Half|2nd Half|Early Goals|Double Chance|1X2", heading_ctx, flags=re.I):
            continue
        # PDF extraction is "6.00 | Over 4.5 | 1.15 | Under 4.5" — price is BEFORE its label.
        # Over price is the price at the END of `before`. Under price is the price BEFORE "Under 4.5".
        # Searching AFTER the label picks the NEXT box's price (wrong).
        om = re.search(r"([0-9]+\.[0-9]+)\s*\|?\s*$", before)
        um = re.search(r"([0-9]+\.[0-9]+)\s*\|?\s*Under\s*" + re.escape(line), text[m.start(): m.start()+400])
        if om and um:
            try: return float(om.group(1)), float(um.group(1))
            except: continue
    return None, None

def parse_yes_no(text, heading_exact):
    """Exact heading, then Yes price and No price. Returns (yes, no)."""
    m = re.search(re.escape(heading_exact), text, flags=re.I)
    if not m: return None, None
    tail = text[m.end(): m.end()+500]
    # PDF flips to "5.60 | Yes | 1.15 | No" — price BEFORE Yes/No is the true price. Try that FIRST.
    # "Yes then price" would pick the NEXT box's price (No's price) as Yes's price.
    ym = re.search(r"([0-9]+\.[0-9]+)\s*\|?\s*Yes", tail) or re.search(r"Yes\s*([0-9]+\.[0-9]+)", tail)
    nm = re.search(r"([0-9]+\.[0-9]+)\s*\|?\s*No", tail) or re.search(r"No\s*([0-9]+\.[0-9]+)", tail)
    try: y = float(ym.group(1)) if ym else None
    except: y = None
    try: n = float(nm.group(1)) if nm else None
    except: n = None
    return y, n

def safe_under_35(text):
    text = _clean(text)
    out = {"checks": [], "score": 0, "verdict": "NO MATCH"}

    # 1 Goal Range
    gr = parse_goal_range(text)
    if gr:
        lowest = min(gr, key=lambda k: gr[k])
        passed = (lowest == "2-3")
        out["checks"].append({"heading": "Goal Range", "read": f"Lowest = {lowest} @ {gr[lowest]:.2f} | Full: " + ", ".join(f"{k} @{v:.2f}" for k, v in gr.items()), "pass_rule": "Lowest must be 2-3", "pass": passed})
    else:
        out["checks"].append({"heading": "Goal Range", "read": "NOT FOUND", "pass_rule": "Lowest must be 2-3", "pass": False})

    # 2 Under 3.5 standalone
    _, u35 = parse_standalone_over_under(text, "3.5")
    out["checks"].append({"heading": "Over/Under 3.5 (standalone)", "read": f"Under 3.5 @ {u35:.2f}" if u35 is not None else "NOT FOUND", "pass_rule": "Under 3.5 <= 1.45", "pass": bool(u35 is not None and u35 <= 1.45)})

    # 3 Over 4.5 standalone
    o45, _ = parse_standalone_over_under(text, "4.5")
    out["checks"].append({"heading": "Over/Under 4.5 (standalone)", "read": f"Over 4.5 @ {o45:.2f}" if o45 is not None else "NOT FOUND", "pass_rule": "Over 4.5 >= 4.00", "pass": bool(o45 is not None and o45 >= 4.00)})

    # 4 Any Team to lead by 3 — No
    _, no3 = parse_yes_no(text, "Any Team to lead by 3 Goals at any time")
    out["checks"].append({"heading": "Any Team to lead by 3 Goals at any time", "read": f"No @ {no3:.2f}" if no3 is not None else "NOT FOUND", "pass_rule": "No <= 1.20", "pass": bool(no3 is not None and no3 <= 1.20)})

    # 5 Both Halves Over 1.5 — Yes
    yes_bh, _ = parse_yes_no(text, "Both Halves Over 1.5")
    out["checks"].append({"heading": "Both Halves Over 1.5", "read": f"Yes @ {yes_bh:.2f}" if yes_bh is not None else "NOT FOUND", "pass_rule": "Yes >= 4.00", "pass": bool(yes_bh is not None and yes_bh >= 4.00)})

    out["score"] = sum(1 for c in out["checks"] if c["pass"])
    out["verdict"] = "PASS — Safe Under 3.5 conclusion" if out["score"] == 5 else "NO MATCH"
    return out

if __name__ == "__main__":
    import sys
    txt = open(sys.argv[1], errors="ignore").read() if len(sys.argv) > 1 else ""
    r = safe_under_35(txt)
    for c in r["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'} | {c['heading']} | {c['read']} | Rule: {c['pass_rule']}")
    print(f"Score: {r['score']}/5 — {r['verdict']}")
