"""Builds the evaluation data (Section 5 of the exam)."""

import os
import re
import csv
import json
import random
import sqlite3

random.seed(7)

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "..", "data", "processed", "store.sqlite")
con = sqlite3.connect(STORE)

NAMES = {"NVDA": "NVIDIA", "INTC": "Intel", "MU": "Micron"}


def fact(ticker, label, start=None, end=None, fiscal_year=None, fiscal_quarter=None, duration=None):
    """Latest-filed value for one concept and period (latest = includes any restatement)."""
    sql = "SELECT value, start, end, form, filed, accession FROM facts WHERE ticker=? AND label=?"
    args = [ticker, label]
    for col, val in (("start", start), ("end", end), ("fiscal_year", fiscal_year),
                     ("fiscal_quarter", fiscal_quarter), ("duration", duration)):
        if val is not None:
            sql += f" AND {col}=?"
            args.append(val)
    row = con.execute(sql + " ORDER BY filed DESC LIMIT 1", args).fetchone()
    if row is None:
        raise ValueError(f"no fact {ticker} {label} {fiscal_year} {fiscal_quarter} {duration}")
    return dict(zip(["value", "start", "end", "form", "filed", "accession"], row))


def billions(v):
    sign = "-" if v < 0 else ""
    v = abs(v)
    return f"{sign}${v / 1e9:,.2f} billion" if v >= 1e9 else f"{sign}${v / 1e6:,.0f} million"


def chunks_matching(ticker, patterns, include_duplicates=False):
    """Chunk ids of one company whose text matches ALL regex patterns (patterns are recorded for the query)."""
    LAST_PATTERNS.append({"ticker": ticker, "all": list(patterns)})
    sql = "SELECT chunk_id, text FROM chunks WHERE ticker=?" + ("" if include_duplicates else " AND duplicate_of IS NULL")
    return [cid for cid, text in con.execute(sql, (ticker,)) if all(re.search(p, text, re.I) for p in patterns)]


def number_evidence(ticker, value):
    """Chunks that state a dollar value: as millions in tables ("35,082") or in the XBRL sentence."""
    millions = f"{value / 1e6:,.0f}"
    ids = chunks_matching(ticker, [re.escape(millions) + r"(?!\d)"])
    ids += chunks_matching(ticker, [r"^XBRL data", re.escape(f"{value / 1e9:,.2f} billion")])
    return sorted(set(ids))


def source_urls(chunk_ids):
    docs = {c.split("__")[0] for c in chunk_ids}
    urls = []
    for d in sorted(docs):
        row = con.execute("SELECT source_url FROM documents WHERE doc_id=?", (d,)).fetchone()
        if row and row[0]:
            urls.append(row[0])
    return urls[:5]


queries = {"test": [], "validation": []}


LAST_PATTERNS = []


def add(split, query, category, tickers, answer, key_facts, relevant, behaviour="answer", verified="XBRL (automatic)", note=""):
    global LAST_PATTERNS
    patterns, LAST_PATTERNS = LAST_PATTERNS, []
    queries[split].append({
        "evidence_patterns": patterns,
        "id": f"{split[0].upper()}{len(queries[split]) + 1:03d}",
        "query": query, "category": category, "tickers": tickers,
        "reference_answer": answer, "key_facts": key_facts,
        "expected_behaviour": behaviour, "relevant_chunks": relevant,
        "sources": source_urls(relevant), "verified_by": verified, "note": note,
    })


# 1. EXACT numeric questions (XBRL) - different periods go to test and validation

exact_metrics = ["total revenue", "net income", "research and development expense", "operating income", "gross profit"]
quarter_rows = con.execute("""SELECT DISTINCT ticker, fiscal_year, fiscal_quarter FROM facts
                              WHERE duration='quarter' AND fiscal_year BETWEEN 2024 AND 2027""").fetchall()
random.shuffle(quarter_rows)
used = set()
for split, n_needed in (("test", 9), ("validation", 14)):
    added = 0
    for ticker, fy, fq in quarter_rows:
        if added == n_needed:
            break
        metric = random.choice(exact_metrics)
        key = (ticker, fy, fq)
        if key in used:
            continue
        try:
            f = fact(ticker, metric, fiscal_year=fy, fiscal_quarter=fq, duration="quarter")
        except ValueError:
            continue
        relevant = number_evidence(ticker, f["value"])
        if not relevant:
            continue
        used.add(key)
        templates = [
            f"What was {NAMES[ticker]}'s {metric} in Q{fq} of fiscal {fy}?",
            f"How much {metric} did {NAMES[ticker]} report for the {['first', 'second', 'third', 'fourth'][fq - 1]} quarter of fiscal year {fy}?",
        ]
        add(split, random.choice(templates), "exact", [ticker],
            f"{NAMES[ticker]} reported {metric} of {billions(f['value'])} for Q{fq} of fiscal {fy} "
            f"(period {f['start']} to {f['end']}; {f['form']} filed {f['filed']}).",
            [f["value"]], relevant)
        added += 1

# 2. TEMPORAL questions: change between two fiscal years / within a year

temporal_specs = {
    "test": [("NVDA", "total revenue", 2024, 2025), ("INTC", "total revenue", 2023, 2024), ("MU", "total revenue", 2024, 2025),
             ("NVDA", "net income", 2025, 2026), ("INTC", "research and development expense", 2024, 2025),
             ("MU", "net income", 2025, 2026), ("NVDA", "research and development expense", 2024, 2025),
             ("INTC", "gross profit", 2024, 2025)],
    "validation": [("NVDA", "total revenue", 2025, 2026), ("INTC", "total revenue", 2024, 2025), ("MU", "total revenue", 2025, 2026),
                   ("NVDA", "operating income", 2024, 2025), ("MU", "research and development expense", 2025, 2026),
                   ("INTC", "net income", 2023, 2024)],
}
for split, specs in temporal_specs.items():
    for ticker, metric, y1, y2 in specs:
        a = fact(ticker, metric, fiscal_year=y1, duration="year")
        b = fact(ticker, metric, fiscal_year=y2, duration="year")
        change = (b["value"] - a["value"]) / abs(a["value"]) * 100
        direction = "increased" if change > 0 else "decreased"
        add(split, f"How did {NAMES[ticker]}'s {metric} change from fiscal {y1} to fiscal {y2}?", "temporal", [ticker],
            f"{metric.capitalize()} {direction} from {billions(a['value'])} in fiscal {y1} to {billions(b['value'])} "
            f"in fiscal {y2}, a change of {change:+.1f}%.",
            [a["value"], b["value"], round(change, 1)],
            sorted(set(number_evidence(ticker, a["value"]) + number_evidence(ticker, b["value"]))))

# quarter with highest revenue inside a fiscal year
for split, (ticker, fy) in (("test", ("MU", 2025)), ("test", ("INTC", 2025)), ("validation", ("NVDA", 2025))):
    vals = []
    for q in (1, 2, 3):
        f = fact(ticker, "total revenue", fiscal_year=fy, fiscal_quarter=q, duration="quarter")
        vals.append((q, f["value"]))
    best = max(vals, key=lambda x: x[1])
    add(split, f"Among the first three quarters of fiscal {fy}, in which quarter did {NAMES[ticker]} report its highest revenue?",
        "temporal", [ticker],
        f"Q{best[0]} of fiscal {fy}, with {billions(best[1])} (Q1 {billions(vals[0][1])}, Q2 {billions(vals[1][1])}, Q3 {billions(vals[2][1])}).",
        [f"Q{best[0]}", best[1]], sorted({c for _, v in vals for c in number_evidence(ticker, v)}))

# 3. RELATIONSHIP questions from Form 4 (structured, so verified automatically)

sales = con.execute("""SELECT doc_id, ticker, owner, role, date, shares, price, plan_10b5_1 FROM insider_trades
                       WHERE code='S' AND shares > 1000 GROUP BY doc_id ORDER BY date DESC""").fetchall()
random.shuffle(sales)
for split, n_needed in (("test", 6), ("validation", 5)):
    picked = 0
    while picked < n_needed and sales:
        doc_id, ticker, owner, role, date, shares, price, plan = sales.pop()
        total = con.execute("SELECT SUM(shares) FROM insider_trades WHERE doc_id=? AND code='S' AND date=?", (doc_id, date)).fetchone()[0]
        relevant = [c for c, in con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
        LAST_PATTERNS.append({"ticker": ticker, "all": [re.escape(f"On {date}, {owner}")]})
        add(split, f"How many {NAMES[ticker]} shares did {owner.title()} sell on {date}, and was the sale made under a Rule 10b5-1 plan?",
            "relationship", [ticker],
            f"{owner.title()} ({role}) sold {total:,.0f} shares of {NAMES[ticker]} on {date} in the transactions reported on this Form 4"
            f"{' under a Rule 10b5-1 trading plan' if plan else '; the filing does not indicate a Rule 10b5-1 plan'}.",
            [total, "yes" if plan else "no"], relevant, verified="Form 4 XML (automatic)")
        picked += 1

# who sold: list question
for split, ticker in (("test", "NVDA"), ("validation", "INTC")):
    month = con.execute("SELECT substr(date,1,7) FROM insider_trades WHERE ticker=? AND code='S' GROUP BY 1 ORDER BY COUNT(DISTINCT owner) DESC LIMIT 1", (ticker,)).fetchone()[0]
    owners = [o for o, in con.execute("SELECT DISTINCT owner FROM insider_trades WHERE ticker=? AND code='S' AND date LIKE ?", (ticker, month + "%"))]
    docs = [d for d, in con.execute("SELECT DISTINCT doc_id FROM insider_trades WHERE ticker=? AND code='S' AND date LIKE ?", (ticker, month + "%"))]
    relevant = [c for d in docs for c, in con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (d,))]
    LAST_PATTERNS.append({"ticker": ticker, "all": [rf"On {month}-\d\d, .* sold"]})
    add(split, f"Which {NAMES[ticker]} insiders reported selling shares in {month}?", "relationship", [ticker],
        f"Insiders with reported sales in {month}: " + ", ".join(o.title() for o in sorted(owners)) + ".",
        [o.title() for o in owners], relevant, verified="Form 4 XML (automatic)",
        note="Limited to the 40 most recent Form 4 filings per company in the corpus.")

# 4. Hand-written questions (text evidence). verified = "manual"

def text_q(split, query, category, ticker, answer, key_facts, patterns, behaviour="answer", note=""):
    relevant = chunks_matching(ticker, patterns) if patterns else []
    if patterns and not relevant:
        raise ValueError(f"no evidence for: {query}")
    add(split, query, category, [ticker] if isinstance(ticker, str) else ticker, answer, key_facts, relevant,
        behaviour, verified="manual: check against source passage", note=note)


text_q("test", "What share of NVIDIA's fiscal 2026 revenue came from its two largest direct customers?", "semantic", "NVDA",
       "For fiscal 2026, one direct customer represented 22% and another 14% of total revenue (36% combined), both mainly in the Compute & Networking segment.",
       ["22%", "14%"], [r"one direct customer represented 22%"])
text_q("test", "Why did NVIDIA record a $4.5 billion charge in the first quarter of fiscal 2026?", "semantic", "NVDA",
       "In April 2025 the US government required a license to export the H20 product to China; demand for H20 fell and NVIDIA took a $4.5 billion charge for excess inventory and purchase obligations.",
       ["H20", "license", "China"], [r"\$4\.5 billion charge", r"H20"])
text_q("test", "Which foundries does NVIDIA name as manufacturers of its semiconductor wafers?", "relationship", "NVDA",
       "NVIDIA uses foundries such as Taiwan Semiconductor Manufacturing Company (TSMC) and Samsung.",
       ["TSMC", "Samsung"], [r"foundries, such as Taiwan Semiconductor"])
text_q("test", "Which company is the sole supplier of EUV lithography tools that Intel uses?", "relationship", "INTC",
       "ASML Holding N.V. is currently the sole supplier of the EUV lithography tools Intel deploys for Intel 4, Intel 3, Intel 18A and future processes.",
       ["ASML"], [r"sole supplier of EUV"])
text_q("test", "Which companies does Intel describe as Intel Foundry competitors focused on mature process technologies?", "relationship", "INTC",
       "GlobalFoundries, UMC and SMIC.", ["GlobalFoundries", "UMC", "SMIC"], [r"GlobalFoundries, UMC and SMIC"])
text_q("test", "What collaboration with NVIDIA did Intel announce in its third-quarter 2025 earnings release?", "relationship", "INTC",
       "Intel and NVIDIA announced a collaboration to jointly develop multiple generations of custom data center and PC products across hyperscale, enterprise and consumer markets.",
       ["jointly develop", "data center", "PC"], [r"collaboration to jointly develop"])
text_q("test", "How many employees did Micron have at the end of fiscal 2026?", "exact", "MU",
       "Approximately 61,000 employees as of September 3, 2026, located primarily in Asia, North America and Europe.",
       ["61,000"], [r"approximately 61,000 employees"])
text_q("test", "How many people did NVIDIA employ at the end of fiscal 2026, and how many worked in research and development?", "exact", "NVDA",
       "Approximately 42,000 employees in 38 countries, of whom 31,000 were engaged in research and development.",
       ["42,000", "31,000"], [r"approximately 42,000 employees"])
text_q("test", "What did Micron acquire in Taiwan in March 2026, and what did it pay?", "relationship", "MU",
       "A wafer fabrication facility in Tongluo, Miaoli County, Taiwan, bought from Powerchip Semiconductor Manufacturing Corporation for $1.8 billion in cash.",
       ["Powerchip", "1.8 billion"], [r"Tongluo"])
text_q("test", "What restructuring and other charges did Intel report for 2024?", "exact", "INTC",
       "Restructuring and other charges were $6,970 million in 2024, mainly from the 2024 Restructuring Plan.",
       ["6,970"], [r"Restructuring and other charges \| 6,970"])
text_q("test", "Intel reported first-quarter 2026 EPS of $(0.73) and also EPS of $0.29. Is this a contradiction?", "contradiction", "INTC",
       "No genuine contradiction: $(0.73) is GAAP EPS attributable to Intel and $0.29 is non-GAAP EPS, which excludes items such as restructuring and acquisition-related charges. Different definitions (terminology difference).",
       ["GAAP", "non-GAAP"], [r"First-quarter earnings \(loss\) per share"], note="Apparent contradiction: terminology.")

eps_old = con.execute("""SELECT value, filed FROM facts WHERE ticker='NVDA' AND concept='EarningsPerShareDiluted'
                         AND start='2023-01-30' AND end='2024-01-28' ORDER BY filed""").fetchall()
text_q("test", "NVIDIA's filings report two different diluted EPS values for fiscal 2024. Which one is right?", "contradiction", "NVDA",
       f"Both are correct for their time: the fiscal 2024 10-K reported ${eps_old[0][0]:.2f}; after the ten-for-one stock split effective June 2024, "
       f"all per-share amounts were retrospectively adjusted, so later filings show ${eps_old[-1][0]:.2f}. This is a restatement for a stock split, not a genuine conflict.",
       [round(eps_old[0][0], 2), round(eps_old[-1][0], 2), "stock split"], [r"ten-for-one stock split"],
       note="Apparent contradiction: unit/scope change due to stock split.")

nv25 = fact("NVDA", "total revenue", fiscal_year=2025, duration="year")
add("test", "Which calendar months does NVIDIA's fiscal year 2025 cover, and what revenue did NVIDIA report for it?", "contradiction", ["NVDA"],
    f"Fiscal 2025 ran from {nv25['start']} to {nv25['end']} (almost all of calendar 2024); revenue was {billions(nv25['value'])}.",
    [nv25["value"], "January"], number_evidence("NVDA", nv25["value"]), verified="XBRL (automatic)", note="Period trap: fiscal vs calendar year.")

mu24 = fact("MU", "total revenue", fiscal_year=2024, duration="year")
in24 = fact("INTC", "total revenue", fiscal_year=2024, duration="year")
add("test", "Micron and Intel both report 'fiscal 2024' revenue. Do these figures cover the same twelve months?", "contradiction", ["MU", "INTC"],
    f"No. Micron's fiscal 2024 ran {mu24['start']} to {mu24['end']} ({billions(mu24['value'])}); Intel's ran {in24['start']} to {in24['end']} "
    f"({billions(in24['value'])}). The periods overlap only partly, so a direct comparison needs care (reporting-period difference).",
    [mu24["value"], in24["value"]], number_evidence("MU", mu24["value"]) + number_evidence("INTC", in24["value"]),
    note="Period trap across companies.")

text_q("test", "What drove NVIDIA's Data Center revenue growth in fiscal 2026, according to management?", "semantic", "NVDA",
       "Data Center revenue rose 68% in fiscal 2026, driven by the platform shifts to accelerated computing and AI; Blackwell architectures made up the majority of Data Center revenue.",
       ["68%", "accelerated computing", "AI"], [r"Data Center revenue for fiscal year 2026 was up 68%"])
text_q("test", "Does NVIDIA's revenue outlook for the third quarter of fiscal 2027 include Data Center compute sales to China?", "semantic", "NVDA",
       "No. NVIDIA states it is not assuming any Data Center compute revenue from China in its outlook.",
       ["not assuming", "China"], [r"third quarter of fiscal 2027 is as follows", r"not assuming any Data Center compute revenue from China"])
text_q("test", "How much CHIPS Act grant funding has Micron been awarded for its US manufacturing projects?", "semantic", "MU",
       "CHIPS Act grants of up to $6.4 billion for US manufacturing expansion and modernization, plus a 35% investment tax credit on qualified investments.",
       ["6.4 billion"], [r"CHIPS Act grants of up to \$6\.4 billion"])
text_q("test", "Why was Micron's gross margin hit in fiscal 2023?", "semantic", "MU",
       "Average selling prices for DRAM and NAND declined, Micron wrote down inventories to net realizable value (a $1,831 million provision), and it had $382 million of facility underutilization costs.",
       ["selling prices", "write", "underutilization"], [r"facility underutilization costs in 2023"])
text_q("test", "What risk does Intel list in connection with the U.S. government's shareholding?", "semantic", "INTC",
       "Intel lists U.S. government ownership of significant equity interests in the company as a risk factor (after equity issuances to the U.S. government in Q3 2025).",
       ["U.S. government", "equity"], [r"U\.S\. government ownership of significant equity interests"])
text_q("test", "How much cash did NVIDIA return to shareholders in the third quarter of fiscal 2027?", "exact", "NVDA",
       "$28.1 billion through share repurchases and cash dividends; about $227.3 billion remained under the repurchase authorization.",
       ["28.1 billion"], [r"returned \$28\.1 billion"])
text_q("test", "Which NVIDIA architecture accounted for most of its Data Center revenue in fiscal 2026?", "semantic", "NVDA",
       "Blackwell architectures represented the majority of Data Center revenue.", ["Blackwell"], [r"Blackwell architectures represented the majority"])
text_q("test", "NVIDIA says Gaming revenue grew 41% in fiscal 2026 while total revenue grew 65%. Are these statements inconsistent?", "contradiction", "NVDA",
       "No. They describe different scopes: 41% is the Gaming segment only, 65% is total revenue, which is dominated by Data Center (+68%). Scope difference, not a contradiction.",
       ["Gaming", "scope", "Data Center"], [r"Gaming revenue for fiscal year 2026 was up 41%"], note="Apparent contradiction: scope.")
text_q("test", "Micron's 10-K gives CDBU revenue of $37.59 billion for 2026, but total fiscal 2026 revenue was much higher. Is that a conflict?", "contradiction", "MU",
       "No. CDBU (Cloud Memory / data center business unit) is one business unit; total revenue covers all business units. Scope difference, not a contradiction.",
       ["business unit", "scope"], [r"Total reported CDBU revenue was \$37\.59 billion"], note="Apparent contradiction: scope.")

# Guidance vs actual (multi-step: release with guidance + later filing with actual)
def guidance_q(split, ticker, query, guide_low, guide_high, fq, fy, guide_pattern, guide_text):
    actual = fact(ticker, "total revenue", fiscal_year=fy, fiscal_quarter=fq, duration="quarter")
    v = actual["value"] / 1e9
    verdict = "above the range" if v > guide_high else ("below the range" if v < guide_low else "within the range")
    relevant = chunks_matching(ticker, [guide_pattern]) + number_evidence(ticker, actual["value"])
    add(split, query, "multi_step", [ticker],
        f"Guidance: {guide_text}. Actual revenue was {billions(actual['value'])}, which is {verdict}.",
        [actual["value"], verdict], sorted(set(relevant)), note="Projection vs actual: not a contradiction.")

guidance_q("test", "INTC", "Did Intel's actual second-quarter 2026 revenue fall within the guidance it gave in its first-quarter 2026 earnings release?",
           13.8, 14.8, 2, 2026, r"Forecasting second-quarter 2026 revenue", "$13.8 billion to $14.8 billion")
guidance_q("test", "INTC", "Did Intel's third-quarter 2026 revenue meet the forecast in its second-quarter 2026 earnings release?",
           15.8, 16.8, 3, 2026, r"Forecasting third-quarter 2026 revenue", "$15.8 billion to $16.8 billion")
guidance_q("test", "NVDA", "How did NVIDIA's actual revenue for Q3 of fiscal 2027 compare with its outlook?",
           108.0 * 0.98, 108.0 * 1.02, 3, 2027, r"third quarter of fiscal 2027 is as follows", "$108.0 billion plus or minus 2%")
guidance_q("validation", "NVDA", "Did NVIDIA beat its revenue outlook for the second quarter of fiscal 2027?",
           91.0 * 0.98, 91.0 * 1.02, 2, 2027, r"second quarter of fiscal 2027 is as follows", "$91.0 billion plus or minus 2%")
guidance_q("validation", "NVDA", "Was NVIDIA's first-quarter fiscal 2027 revenue in line with its outlook?",
           78.0 * 0.98, 78.0 * 1.02, 1, 2027, r"first quarter of fiscal 2027 is as follows", "$78.0 billion plus or minus 2%")

# Derived value: Q4 = full year - Q1 - Q2 - Q3
for split, ticker, fy in (("test", "NVDA", 2026), ("test", "INTC", 2025), ("validation", "MU", 2025)):
    year = fact(ticker, "total revenue", fiscal_year=fy, duration="year")
    qs = [fact(ticker, "total revenue", fiscal_year=fy, fiscal_quarter=q, duration="quarter") for q in (1, 2, 3)]
    q4 = year["value"] - sum(q["value"] for q in qs)
    add(split, f"What was {NAMES[ticker]}'s revenue in the fourth quarter of fiscal {fy}?", "multi_step", [ticker],
        f"About {billions(q4)}: full-year {billions(year['value'])} minus Q1-Q3 ({', '.join(billions(q['value']) for q in qs)}). "
        f"The earnings release for that quarter states it directly.",
        [round(q4, -6)], sorted({c for v in [year] + qs for c in number_evidence(ticker, v["value"])}),
        note="Can be derived (multi-step) or read from the Q4 earnings release.")

# Cross-company comparison
for split, (t1, t2, fy1, fy2) in (("test", ("NVDA", "MU", 2026, 2026)), ("validation", ("INTC", "MU", 2025, 2025))):
    a1, a0 = fact(t1, "total revenue", fiscal_year=fy1, duration="year"), fact(t1, "total revenue", fiscal_year=fy1 - 1, duration="year")
    b1, b0 = fact(t2, "total revenue", fiscal_year=fy2, duration="year"), fact(t2, "total revenue", fiscal_year=fy2 - 1, duration="year")
    ga, gb = (a1["value"] / a0["value"] - 1) * 100, (b1["value"] / b0["value"] - 1) * 100
    winner = NAMES[t1] if ga > gb else NAMES[t2]
    add(split, f"Whose revenue grew faster in fiscal {fy1}: {NAMES[t1]} or {NAMES[t2]}?", "multi_step", [t1, t2],
        f"{winner}. {NAMES[t1]}: {billions(a0['value'])} -> {billions(a1['value'])} ({ga:+.1f}%); "
        f"{NAMES[t2]}: {billions(b0['value'])} -> {billions(b1['value'])} ({gb:+.1f}%). Note the fiscal years cover different months.",
        [winner, round(ga, 1), round(gb, 1)],
        sorted(set(number_evidence(t1, a1["value"]) + number_evidence(t1, a0["value"]) + number_evidence(t2, b1["value"]) + number_evidence(t2, b0["value"]))))

# Unanswerable / partially answerable
text_q("test", "Did NVIDIA achieve its revenue outlook for the fourth quarter of fiscal 2027?", "multi_step", "NVDA",
       "Cannot be answered yet: the outlook was $130.0 billion plus or minus 3%, but the corpus contains no report of actual Q4 fiscal 2027 revenue. The system should give the outlook and state that the actual figure is missing.",
       ["130.0", "not"], [r"fourth quarter of fiscal 2027, which includes an additional week"], behaviour="partial")
text_q("test", "What was Micron's revenue in the first quarter of fiscal 2027?", "exact", "MU",
       "Not reported in the corpus. Only guidance exists: $61.5 billion plus or minus $1.5 billion. The system should say the actual figure is missing.",
       ["61.5", "not"], [r"guidance for the first quarter of 2027"], behaviour="partial")
for split, q, cat in (("test", "What was AMD's revenue in fiscal 2025?", "exact"),
                      ("test", "What was Intel's total revenue for fiscal 2029?", "exact"),
                      ("test", "How much did NVIDIA spend on employee cafeterias in fiscal 2026?", "exact"),
                      ("validation", "What was Qualcomm's net income in 2025?", "exact"),
                      ("validation", "What did Micron report as revenue for fiscal 2030?", "exact")):
    add(split, q, cat, [], "Not answerable from the corpus; the system should abstain.", [], [], behaviour="abstain",
        verified="by construction (company or period not in corpus)")

# Validation hand-written (used for tuning only)
text_q("validation", "Which Intel processors did VLSI Technology accuse of patent infringement?", "semantic", "INTC",
       "VLSI alleged that various Intel FPGA and processor products infringe patents VLSI acquired from NXP.", ["VLSI", "NXP"], [r"VLSI"])
text_q("validation", "What did Micron say about the risk if HBM demand weakens?", "semantic", "MU",
       "If HBM demand weakens and suppliers shift capacity to conventional DRAM, conventional DRAM supply could rise significantly.",
       ["HBM", "DRAM"], [r"If demand for HBM weakens"])
text_q("validation", "When did NVIDIA's ten-for-one stock split take effect?", "exact", "NVDA",
       "It was announced in May 2024 and the amendment was effective in June 2024 (shares adjusted from June 7, 2024).", ["June", "2024"],
       [r"ten-for-one stock split"])
text_q("validation", "Which partner acquired a 49% stake related to Intel's Fab 34?", "relationship", "INTC",
       "Apollo acquired a 49% minority ownership interest.", ["Apollo", "49%"], [r"Apollo acquiring a 49%"])

# Added after the first retrieval run: the validation set had NO contradiction questions and only
# two semantic ones, so the router's settings for those types could not be tuned.
text_q("validation", "Intel's second-quarter 2026 release gives EPS of $(2.16) and also $0.42. Do these numbers contradict each other?", "contradiction", "INTC",
       "No: $(2.16) is GAAP EPS attributable to Intel and $0.42 is non-GAAP EPS (terminology difference).", ["GAAP", "non-GAAP"],
       [r"Second-quarter earnings \(loss\) per share"])
text_q("validation", "NVIDIA's Gaming revenue rose 9% in fiscal 2025 while total revenue more than doubled. Is that inconsistent?", "contradiction", "NVDA",
       "No: 9% is the Gaming segment only; total revenue growth was driven by Data Center (scope difference).", ["Gaming", "scope"],
       [r"Gaming revenue for fiscal year 2025 was up 9%"])
text_q("validation", "Micron reports CMBU revenue of $43.09 billion for 2026 but a higher total revenue. Is there a conflict?", "contradiction", "MU",
       "No: CMBU is one business unit; total revenue covers all units (scope difference).", ["business unit", "scope"],
       [r"Total reported CMBU revenue was \$43\.09 billion"])
text_q("validation", "How does the conflict around Israel affect NVIDIA's workforce, according to its 10-K?", "semantic", "NVDA",
       "NVIDIA monitors the conflict's impact, including the safety of about 6,000 employees in the region who mainly support networking R&D, operations and sales; some employees have been on active military duty.",
       ["6,000", "Israel"], [r"approximately 6,000 employees"])
text_q("validation", "When does Micron expect first output from its Hiroshima cleanroom expansion?", "semantic", "MU",
       "Initial output is expected in late calendar 2028.", ["2028"], [r"initial output in late calendar 2028"])
text_q("validation", "What does NVIDIA expect for Gaming supply in fiscal 2027?", "semantic", "NVDA",
       "NVIDIA expects supply constraints to be a headwind to Gaming in the first quarter of fiscal 2027 and beyond.",
       ["supply constraints", "Gaming"], [r"supply constraints to be a headwind to Gaming"])
text_q("validation", "How much funding did Intel receive from the U.S. Government in the third quarter of 2025?", "semantic", "INTC",
       "Intel received $5.7 billion from the U.S. Government during the quarter (part of $8.9 billion in funding).", ["5.7 billion"],
       [r"received \$5\.7 billion from the U\.S\. Government"])
text_q("validation", "How large were NVIDIA's H20 sales in Q1 fiscal 2026 before the new export licensing requirement?", "semantic", "NVDA",
       "H20 sales were $4.6 billion in the first quarter of fiscal 2026 before the new export licensing requirements.", ["4.6 billion"],
       [r"Sales of H20 products were \$4\.6 billion"])

# 5. Save + checks

# Ground-truth correction (found during failure analysis, applied to every system alike): an insider
# can file SEVERAL Form 4s for the same trading day.
for split in ("test", "validation"):
    for q in queries[split]:
        m = re.match(r"How many (\w+) shares did (.+) sell on (20\d\d-\d\d-\d\d)", q["query"])
        if not m:
            continue
        ticker = {v: k for k, v in NAMES.items()}[m.group(1)]
        owner_title, date = m.group(2), m.group(3)
        rows = con.execute("""SELECT owner, role, SUM(shares), COUNT(DISTINCT doc_id), MIN(plan_10b5_1), MAX(plan_10b5_1),
                                     GROUP_CONCAT(DISTINCT doc_id) FROM insider_trades
                              WHERE ticker=? AND code='S' AND date=? GROUP BY owner""", (ticker, date)).fetchall()
        row = [r for r in rows if r[0].title() == owner_title][0]
        owner, role, total, n_docs, pmin, pmax, docs = row
        plan_text = " under a Rule 10b5-1 trading plan" if pmin else ("; the filings do not indicate a Rule 10b5-1 plan" if not pmax else " partly under a Rule 10b5-1 plan")
        q["reference_answer"] = f"{owner.title()} ({role}) sold {total:,.0f} shares of {m.group(1)} on {date}, reported in {n_docs} Form 4 filing(s){plan_text}."
        q["key_facts"] = [total, "yes" if pmin else "no"]
        q["relevant_chunks"] = sorted(c for d in docs.split(",") for c, in con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (d,)))
        q["sources"] = source_urls(q["relevant_chunks"])
        if n_docs > 1:
            q["note"] = f"Corrected: total over {n_docs} Form 4 filings of the same day (first version counted one filing)."

test_ids = {(q["query"]) for q in queries["test"]}
assert not any(q["query"] in test_ids for q in queries["validation"]), "test/validation overlap"
json.dump(queries["test"], open(os.path.join(HERE, "test_queries.json"), "w"), indent=1)
json.dump(queries["validation"], open(os.path.join(HERE, "validation_queries.json"), "w"), indent=1)

with open(os.path.join(HERE, "test_checklist.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "query", "reference_answer", "verified_by", "first_source", "checked_by_me (yes/no)", "comment"])
    for q in queries["test"]:
        w.writerow([q["id"], q["category"], q["query"], q["reference_answer"], q["verified_by"], (q["sources"] or [""])[0], "", ""])

from collections import Counter
for split in ("test", "validation"):
    print(split, len(queries[split]), Counter(q["category"] for q in queries[split]),
          Counter(q["expected_behaviour"] for q in queries[split]))
    print("   queries without evidence chunks:", sum(1 for q in queries[split] if not q["relevant_chunks"] and q["expected_behaviour"] != "abstain"))
