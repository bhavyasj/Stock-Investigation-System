"""Reasoning layer: multi-step retrieval (D), contradiction analysis (E), self-evaluating
generation (F)."""

import re
import sqlite3
from datetime import datetime

import numpy as np

from processing import COMPANIES
from retrieval import analyse_query

NAMES = {t: c["name"] for t, c in COMPANIES.items()}

# Numbers in financial text

MONEY = re.compile(r"\$\s?\(?(-?[\d,]+(?:\.\d+)?)\)?\s*(billion|million|thousand)?", re.I)
PLAIN_NUMBER = re.compile(r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w])")


def money_values(text):
    """All dollar amounts in a text, converted to plain dollars ($35.1 billion -> 35100000000)."""
    out = []
    for m in MONEY.finditer(text):
        v = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        v *= {"billion": 1e9, "million": 1e6, "thousand": 1e3}.get(unit, 1)
        out.append(v)
    return out


def numbers_in(text):
    """Every number in a text (used by the number check of the verifier)."""
    vals = [v for v in money_values(text)]
    for m in PLAIN_NUMBER.finditer(text):
        try:
            vals.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return vals


CLAIM_NOISE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:10-K|10-Q|8-K|10-K/A|10-Q/A)\b|\bQ[1-4]\b|\baccession [\d-]+|\bForm 4\b|\[\d+\]", re.I)


def claim_numbers(text):
    """Numbers in a CLAIM that must be grounded: dates, form names, quarter labels, years and citation marks removed."""
    cleaned = CLAIM_NOISE.sub(" ", text)
    return [n for n in numbers_in(cleaned) if not (1990 <= n <= 2035)]


def number_supported(value, evidence_numbers, tolerance=0.01):
    """Is `value` in the evidence, allowing for unit changes? Tables state millions ("35,082"),
    text states billions ("$35.1 billion")."""
    if value == 0:
        return any(abs(e) < 1e-9 for e in evidence_numbers)
    for e in evidence_numbers:
        for scale in (1, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
            if abs(e * scale - value) <= tolerance * abs(value) + 1e-9:
                return True
    return False


# NLI model

class NLI:
    """cross-encoder/nli-deberta-v3-small: premise + hypothesis are read TOGETHER and classified
    as entailment / neutral / contradiction (softmax over 3 logits)."""

    def __init__(self, name="cross-encoder/nli-deberta-v3-small"):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(3)]

    def predict(self, pairs, batch_size=16):
        """pairs = [(premise, hypothesis)] -> list of {label: prob}."""
        out = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation=True, max_length=384,
                           padding=True, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, -1).numpy()
            out += [dict(zip(self.labels, map(float, p))) for p in probs]
        return out


ABBREVIATIONS = re.compile(r"\b(N\.V|Inc|Corp|Co|Ltd|U\.S|S\.A|No|vs|e\.g|i\.e)\.", re.I)


def split_sentences(text):
    """Sentence split that does not break after abbreviations such as 'N.V.', 'Inc.', 'U.S.'."""
    protected = ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "<DOT>"), text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z$•▪(\"])|\n+|\s*[•▪]\s*", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if len(p.strip().split()) >= 4]


# D. Multi-step decomposition

GUIDANCE_WORDS = re.compile(r"guidance|guided|outlook|forecast", re.I)
COMPARE_WORDS = re.compile(r"actual|beat|meet|met\b|in line with|within|compare|achiev|hit\b|miss", re.I)


def decompose(query, intent):
    """Turn a complex question into sub-questions + a combination rule. Returns a list of steps:
    {"sub_question", "kind", "ticker", "fy", "fq"} and the plan type."""
    info = analyse_query(query)
    q = query.lower()
    tickers, years, quarters = info["tickers"], info["years"], info["quarters"]
    steps = []
    if GUIDANCE_WORDS.search(q) and COMPARE_WORDS.search(q) and tickers and (quarters or "quarter" in q):
        t = tickers[0]
        fq = quarters[0] if quarters else None      # the first quarter named is the one whose result is asked
        fy = max(years) if years else None
        steps.append({"sub_question": f"What revenue outlook or forecast did {NAMES[t]} give for that quarter?",
                      "kind": "guidance", "ticker": t, "fy": fy, "fq": fq})
        steps.append({"sub_question": f"What was {NAMES[t]}'s actual total revenue in Q{fq} of fiscal {fy}?",
                      "kind": "actual", "ticker": t, "fy": fy, "fq": fq})
        return "guidance_vs_actual", steps
    if ("fourth quarter" in q or re.search(r"\bq4\b", q)) and tickers and years and "outlook" not in q:
        t, fy = tickers[0], years[0]
        steps.append({"sub_question": f"What was {NAMES[t]}'s total revenue for fiscal {fy}?", "kind": "fact", "ticker": t, "fy": fy, "fq": None})
        for k in (1, 2, 3):
            steps.append({"sub_question": f"What was {NAMES[t]}'s total revenue in Q{k} of fiscal {fy}?", "kind": "fact", "ticker": t, "fy": fy, "fq": k})
        return "q4_derived", steps
    if len(tickers) >= 2 and re.search(r"faster|grew|growth|higher|compare|larger|more", q):
        fy = years[0] if years else None
        for t in tickers:
            for y in ((fy - 1, fy) if fy else (None,)):
                steps.append({"sub_question": f"What was {NAMES[t]}'s total revenue for fiscal {y}?", "kind": "fact", "ticker": t, "fy": y, "fq": None})
        return "growth_comparison", steps
    if info["mentions_insider"] and tickers and re.search(r"20\d\d-\d\d", query):
        # structured insider lookup (Form 4 table): totals per insider and date across all their filings
        steps.append({"sub_question": query, "kind": "insider", "ticker": tickers[0], "fy": None, "fq": None})
        return "insider_lookup", steps
    if intent in ("exact", "temporal") and tickers and info["metrics"] and years:
        # direct structured lookup: one official XBRL value per company x metric x period
        for t in tickers:
            for metric in info["metrics"][:2]:
                for y in years[:3]:
                    for fq in (quarters or [None]):
                        steps.append({"sub_question": f"{NAMES[t]} {metric}, fiscal {y}" + (f" Q{fq}" if fq else ""),
                                      "kind": "fact", "ticker": t, "fy": y, "fq": fq, "metric": metric})
        return "fact_lookup", steps
    if len(tickers) >= 2:
        for t in tickers:
            sub = re.sub(r"\b(nvidia|intel|micron)\b( and | or |, )?", "", query, flags=re.I).strip()
            steps.append({"sub_question": f"{NAMES[t]}: {sub}", "kind": "text", "ticker": t, "fy": years[0] if years else None, "fq": None})
        return "multi_company", steps
    return "single", [{"sub_question": query, "kind": "text", "ticker": tickers[0] if tickers else None,
                       "fy": years[0] if years else None, "fq": quarters[0] if quarters else None}]


def get_fact(con, ticker, label, fy, fq):
    """Latest-filed XBRL value for one company/metric/period, with its fact chunk id."""
    duration = "quarter" if fq else "year"
    row = con.execute(
        """SELECT value, start, end, filed, accession FROM facts WHERE ticker=? AND label=? AND fiscal_year=?
           AND duration=? AND (fiscal_quarter IS ? OR fiscal_quarter=?) ORDER BY filed DESC LIMIT 1""",
        (ticker, label, fy, duration, fq, fq)).fetchone()
    if not row:
        return None
    chunk = con.execute("SELECT chunk_id FROM chunks WHERE form='XBRL' AND ticker=? AND section=? AND period_end=? ORDER BY filing_date DESC LIMIT 1",
                        (ticker, label, row[2])).fetchone()
    return {"value": row[0], "start": row[1], "end": row[2], "filed": row[3], "accession": row[4], "chunk_id": chunk[0] if chunk else None}


ORDINAL_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def guidance_patterns(word, fy, fq):
    """Company-specific wording of the revenue outlook; quarter and year are inside the pattern,
    so an outlook for another quarter can never match."""
    return [
        (re.compile(rf"{word}-quarter {fy} revenue of \$([\d.]+) billion to \$([\d.]+) billion", re.I), "range"),
        (re.compile(rf"{word} quarter of fiscal {fy}[^$]{{0,120}}?Revenue is expected to be \$([\d.]+) billion, plus or minus ([\d.]+)%", re.I), "pct"),
        (re.compile(rf"{word} quarter of {fy}[^$]{{0,120}}?Revenue \| \$([\d.]+) billion ± \$([\d.]+) billion", re.I), "abs"),
    ]


def find_guidance(retriever, ticker, fy, fq):
    """Find the revenue outlook for (fy, fq) in earnings releases (it is published in the
    PREVIOUS quarter's release)."""
    word = ORDINAL_WORDS.get(fq, "")
    patterns = guidance_patterns(word, fy, fq)
    candidates = retriever.search_bm25(f"{NAMES[ticker]} outlook {word} quarter fiscal {fy} revenue expected forecasting guidance", 60)
    for cid, _ in candidates:
        if retriever.meta[cid]["ticker"] != ticker or retriever.meta[cid]["form"] != "8-K":
            continue
        text = retriever.text[cid]
        for pattern, kind in patterns:
            m = pattern.search(text)
            if not m:
                continue
            a, b = float(m.group(1)), float(m.group(2))
            if kind == "range":
                low, high = a * 1e9, b * 1e9
            elif kind == "pct":
                low, high = a * 1e9 * (1 - b / 100), a * 1e9 * (1 + b / 100)
            else:
                low, high = (a - b) * 1e9, (a + b) * 1e9
            return low, high, cid, re.sub(r"\s+", " ", m.group(0))
    return None


def billions(v):
    return f"${v / 1e9:,.2f} billion" if abs(v) >= 1e9 else f"${v / 1e6:,.0f} million"


def run_plan(plan, steps, retriever, con):
    """Execute a decomposition plan: every step is its own retrieval/lookup; the combination is
    computed in code."""
    facts, inferences, missing, evidence = [], [], [], []
    if plan == "guidance_vs_actual":
        t, fy, fq = steps[0]["ticker"], steps[0]["fy"], steps[0]["fq"]
        g = find_guidance(retriever, t, fy, fq) if fy and fq else None
        actual = get_fact(con, t, "total revenue", fy, fq) if fy and fq else None
        if g:
            facts.append({"text": f"{NAMES[t]}'s outlook for Q{fq} fiscal {fy}: {g[3]} (range {billions(g[0])} to {billions(g[1])}).", "sources": [g[2]]})
            evidence.append(g[2])
        else:
            missing.append(f"No revenue outlook for Q{fq} fiscal {fy} was found in {NAMES[t]}'s earnings releases.")
        if actual:
            facts.append({"text": f"{NAMES[t]}'s actual revenue for Q{fq} fiscal {fy} ({actual['start']} to {actual['end']}) was {billions(actual['value'])}.",
                          "sources": [actual["chunk_id"]]})
            evidence.append(actual["chunk_id"])
        else:
            missing.append(f"Actual revenue for Q{fq} fiscal {fy} is not reported in the corpus yet.")
        if g and actual:
            v = actual["value"]
            verdict = "above the outlook range" if v > g[1] else ("below the outlook range" if v < g[0] else "within the outlook range")
            gap = v - g[1] if v > g[1] else (v - g[0] if v < g[0] else 0)
            inferences.append({"text": f"Actual revenue was {verdict}" + (f" by {billions(abs(gap))}." if gap else ".")
                               + " A missed or beaten forecast is a projection difference, not a contradiction.",
                               "sources": [g[2], actual["chunk_id"]]})
    elif plan == "q4_derived":
        t, fy = steps[0]["ticker"], steps[0]["fy"]
        year = get_fact(con, t, "total revenue", fy, None)
        qs = [get_fact(con, t, "total revenue", fy, k) for k in (1, 2, 3)]
        if year and all(qs):
            for f, lbl in [(year, f"fiscal {fy}")] + [(qq, f"Q{k} fiscal {fy}") for k, qq in zip((1, 2, 3), qs)]:
                facts.append({"text": f"{NAMES[t]} revenue {lbl}: {billions(f['value'])} ({f['start']} to {f['end']}).", "sources": [f["chunk_id"]]})
                evidence.append(f["chunk_id"])
            q4 = year["value"] - sum(qq["value"] for qq in qs)
            inferences.append({"text": f"Derived Q4 fiscal {fy} revenue = full year - Q1 - Q2 - Q3 = {billions(q4)}.",
                               "sources": [year["chunk_id"]] + [qq["chunk_id"] for qq in qs]})
        else:
            missing.append(f"Not all four values needed to derive Q4 fiscal {fy} are available.")
    elif plan == "insider_lookup":
        q = steps[0]["sub_question"]
        t = steps[0]["ticker"]
        owners = [o for o, in con.execute("SELECT DISTINCT owner FROM insider_trades WHERE ticker=?", (t,))]
        named = [o for o in owners if all(part.lower() in q.lower() for part in o.split()[:2])]
        day = re.search(r"20\d\d-\d\d-\d\d", q)
        month = re.search(r"\b(20\d\d-\d\d)\b", q)
        where, args = "ticker=? AND code='S'", [t]
        if named:
            where += f" AND owner IN ({','.join('?' * len(named))})"; args += named
        if day:
            where += " AND date=?"; args.append(day.group(0))
        elif month:
            where += " AND date LIKE ?"; args.append(month.group(1) + "%")
        rows = con.execute(f"""SELECT owner, role, date, SUM(shares), COUNT(DISTINCT doc_id), MAX(plan_10b5_1), MIN(plan_10b5_1),
                                      GROUP_CONCAT(DISTINCT doc_id) FROM insider_trades WHERE {where} GROUP BY owner, date ORDER BY date, owner""",
                           args).fetchall()
        if not rows:
            missing.append("No matching insider sale is reported in the Form 4 filings of the corpus (newest 40 per company).")
        for owner, role, date, shares, n_docs, plan_max, plan_min, docs in rows:
            chunk_ids = [c for d in docs.split(",") for c, in con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (d,))]
            plan_text = ("under a Rule 10b5-1 trading plan" if plan_min else
                         "not marked as made under a Rule 10b5-1 plan" if not plan_max else "partly under a Rule 10b5-1 plan")
            facts.append({"text": f"Form 4: {owner.title()} ({role}) sold {shares:,.0f} {NAMES[t]} shares on {date} "
                                  f"in {n_docs} filing(s), {plan_text}.", "sources": chunk_ids[:3]})
            evidence += chunk_ids[:3]
        if len(rows) > 1 and not named:
            inferences.append({"text": f"{len({r[0] for r in rows})} insiders reported sales: " +
                               ", ".join(sorted({r[0].title() for r in rows})) + ".", "sources": evidence[:5]})
    elif plan == "fact_lookup":
        found = {}
        for s in steps:
            f = get_fact(con, s["ticker"], s["metric"], s["fy"], s["fq"])
            label = f"fiscal {s['fy']}" + (f" Q{s['fq']}" if s["fq"] else " (full year)")
            if f:
                found.setdefault((s["ticker"], s["metric"]), []).append((s["fy"], s["fq"], f))
                facts.append({"text": f"Official XBRL value: {NAMES[s['ticker']]} {s['metric']} for {label} ({f['start']} to {f['end']}) "
                                      f"was {billions(f['value'])}.", "sources": [f["chunk_id"]]})
                evidence.append(f["chunk_id"])
            else:
                missing.append(f"No reported {s['metric']} for {NAMES[s['ticker']]} {label} in the corpus.")
        for (t, metric), vals in found.items():
            if len(vals) == 2 and vals[0][0] != vals[1][0]:
                (y1, _, a), (y2, _, b) = sorted(vals, key=lambda v: v[0])
                change = (b["value"] - a["value"]) / abs(a["value"]) * 100
                inferences.append({"text": f"{NAMES[t]} {metric} changed from {billions(a['value'])} (fiscal {y1}) to {billions(b['value'])} "
                                           f"(fiscal {y2}): {change:+.1f}%.", "sources": [a["chunk_id"], b["chunk_id"]]})
    elif plan == "growth_comparison":
        growth = {}
        by_t = {}
        for s in steps:
            f = get_fact(con, s["ticker"], "total revenue", s["fy"], None) if s["fy"] else None
            if f:
                by_t.setdefault(s["ticker"], {})[s["fy"]] = f
                facts.append({"text": f"{NAMES[s['ticker']]} revenue fiscal {s['fy']} ({f['start']} to {f['end']}): {billions(f['value'])}.", "sources": [f["chunk_id"]]})
                evidence.append(f["chunk_id"])
            else:
                missing.append(f"{NAMES[s['ticker']]} revenue for fiscal {s['fy']} not found.")
        for t, vals in by_t.items():
            ys = sorted(vals)
            if len(ys) == 2:
                growth[t] = (vals[ys[1]]["value"] / vals[ys[0]]["value"] - 1) * 100
        if len(growth) >= 2:
            winner = max(growth, key=growth.get)
            inferences.append({"text": "Revenue growth: " + "; ".join(f"{NAMES[t]} {g:+.1f}%" for t, g in growth.items())
                               + f". {NAMES[winner]} grew faster. Note: the companies' fiscal years cover different months.",
                               "sources": [f["chunk_id"] for v in by_t.values() for f in v.values()]})
    return facts, inferences, missing, [e for e in evidence if e]


# E. Contradiction and evidence intelligence

SEGMENT_WORDS = re.compile(r"\b(segment|data center|gaming|client computing|ccg|dcai|cdbu|cmbu|mcbu|aebu|business unit|networking|automotive|professional visualization)\b", re.I)
TERM_WORDS = re.compile(r"\b(non-gaap|adjusted|gaap|basic|diluted)\b", re.I)


def explain_fact_conflicts(con, ticker, label=None, fiscal_years=None):
    """Same concept + same period reported with different values in different filings."""
    sql = """SELECT label, unit, start, end, GROUP_CONCAT(DISTINCT value), GROUP_CONCAT(DISTINCT filed)
             FROM facts WHERE ticker=? AND duration IN ('quarter','year')""" + (" AND label=?" if label else "") + \
          (f" AND fiscal_year IN ({','.join(str(int(y)) for y in fiscal_years)})" if fiscal_years else "") + \
          " GROUP BY concept, start, end, unit HAVING COUNT(DISTINCT value) > 1"
    out = []
    for lbl, unit, start, end, values, filed in con.execute(sql, (ticker, label) if label else (ticker,)):
        vals = sorted({float(v) for v in values.split(",")})
        ratio = vals[-1] / vals[0] if vals[0] else 0
        split = con.execute("SELECT chunk_id FROM chunks WHERE ticker=? AND text LIKE '%stock split%' LIMIT 1", (ticker,)).fetchone()
        # relative tolerance: per-share values are rounded to cents ($0.17 x 10 = $1.70, reported $1.74)
        if unit == "USD/shares" and split and round(ratio) >= 2 and abs(ratio - round(ratio)) / round(ratio) < 0.06:
            kind = "unit change (stock split)"
            why = f"per-share values differ by a factor of about {round(ratio)}, consistent with a {round(ratio)}-for-1 stock split; later filings restate per-share figures"
        else:
            kind = "genuine restatement"
            why = "the same period was reported with different values in different filings"
        out.append({"label": lbl, "period": f"{start} to {end}", "values": vals, "filed": filed.split(","), "kind": kind, "why": why,
                    "sources": [split[0]] if split and kind.startswith("unit") else []})
    return out


def compare_claims(nli, chunk_a, chunk_b, meta_a, meta_b, text_a, text_b):
    """Decide whether two evidence passages genuinely conflict."""
    if meta_a["ticker"] != meta_b["ticker"]:
        return "entity difference", None
    if meta_a.get("fy") and meta_b.get("fy") and (meta_a["fy"], meta_a.get("fq")) != (meta_b["fy"], meta_b.get("fq")):
        return "reporting-period difference", None
    seg_a, seg_b = set(m.lower() for m in SEGMENT_WORDS.findall(text_a)), set(m.lower() for m in SEGMENT_WORDS.findall(text_b))
    if seg_a != seg_b and (seg_a or seg_b):
        return "scope difference", None
    term_a, term_b = set(m.lower() for m in TERM_WORDS.findall(text_a)), set(m.lower() for m in TERM_WORDS.findall(text_b))
    if term_a != term_b and (term_a or term_b):
        return "terminology difference", None
    probs = nli.predict([(text_a[:1500], text_b[:600])])[0]
    if probs["contradiction"] > 0.5:
        return "genuine contradiction", probs
    return "consistent", probs


# F. Claim verification

ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def periods_in(text):
    """Quarters and years named in a text: ({quarters}, {years})."""
    t = text.lower()
    qs = {int(x) for x in re.findall(r"\bq([1-4])\b", t)} | {ORD[w] for w in re.findall(r"\b(first|second|third|fourth)[- ]quarter", t)}
    ys = {int(y) for y in re.findall(r"\b(20\d\d)\b", t)}
    return qs, ys


def verify_claims(nli, claims, evidence_texts, entail_threshold=0.5, use_numbers=True, use_nli=True, question_quarters=None,
                  encoder=None, sim_threshold=None, veto_threshold=0.5):
    """Check each answer sentence against the evidence (NLI entailment + unit-aware number check).
    Status: supported, unsupported or contradicted; the verifier never sees the question."""
    ev_sentences = [s for t in evidence_texts for s in split_sentences(t)] or [""]
    ev_numbers = [n for t in evidence_texts for n in numbers_in(t)]
    ev_numbers_by_text = [(t.lower(), numbers_in(t)) for t in evidence_texts]
    ev_vectors = None
    if encoder is not None and sim_threshold is not None:
        ev_vectors = encoder.encode(ev_sentences, is_query=False)
    results = []
    for claim in claims:
        nums = claim_numbers(claim)
        num_ok = all(number_supported(n, ev_numbers) for n in nums) if (use_numbers and nums) else True
        # number grounding: every number must appear in an evidence text naming the same companies
        # (catches swapped numbers and swapped companies)
        companies = [n.lower() for n in NAMES.values() if n.lower() in claim.lower()]
        claim_q, claim_y = periods_in(claim)

        def same_period(t):
            # the evidence text must name the claim's quarter(s) and fiscal year(s), if the claim names any
            ev_q, ev_y = periods_in(t)
            q_ok = not claim_q or bool(claim_q & ev_q) or "three months" in t
            y_ok = not claim_y or bool(claim_y & ev_y)
            return q_ok and y_ok

        grounded = bool(nums) and use_numbers and all(
            any(number_supported(n, nn) and all(c in t for c in companies) and same_period(t) for t, nn in ev_numbers_by_text) for n in nums)
        # question asked for a quarter, numeric claim talks about a full year and no quarter -> wrong period
        period_mismatch = bool(question_quarters) and bool(nums) and not claim_q and bool(re.search(r"fiscal year|full[- ]year|for the year", claim, re.I))
        best_e, best_c, best_s = 0.0, 0.0, ""
        if use_nli:
            # pre-select the 8 evidence sentences sharing most words with the claim (speed)
            cw = set(re.findall(r"[a-z0-9]+", claim.lower()))
            ranked = sorted(ev_sentences, key=lambda s: -len(cw & set(re.findall(r"[a-z0-9]+", s.lower()))))[:8]
            for s, p in zip(ranked, nli.predict([(s, claim) for s in ranked])):
                if p["entailment"] > best_e:
                    best_e, best_s = p["entailment"], s
                best_c = max(best_c, p["contradiction"])
        else:
            best_e = 1.0
        # text claims (no numbers): close paraphrase of an evidence sentence (embedding similarity) counts as
        # support, with NLI as a VETO - if NLI sees a contradiction, similarity does not save the claim
        best_sim = 0.0
        if ev_vectors is not None and not nums:
            cv = encoder.encode([claim], is_query=False)
            best_sim = float((ev_vectors @ cv[0]).max())
        if use_numbers and nums and not num_ok:
            status = "unsupported"
        elif period_mismatch:
            status = "unsupported"
        elif grounded and best_e >= 0.05:
            status = "supported"
        elif best_c > 0.8 and best_e < entail_threshold:
            status = "contradicted"
        elif best_e >= entail_threshold or (nums and num_ok and use_numbers and best_e >= entail_threshold / 2):
            status = "supported"
        elif ev_vectors is not None and not nums and best_sim >= sim_threshold and best_c < veto_threshold:
            status = "supported"
        else:
            status = "unsupported"
        results.append({"claim": claim, "status": status, "entailment": round(best_e, 3), "contradiction": round(best_c, 3),
                        "numbers_ok": num_ok, "grounded": grounded, "has_numbers": bool(nums), "period_mismatch": period_mismatch,
                        "similarity": round(best_sim, 3),
                        "best_evidence": best_s[:300]})
    return results
