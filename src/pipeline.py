"""Ingestion pipeline: raw file -> parsed text -> chunks -> entities/relations -> SQLite."""

import os
import json
import pickle
import sqlite3
from datetime import datetime, timedelta

import numpy as np

from processing import (
    COMPANIES, fiscal_period, html_to_lines, split_sections, find_period_in_text,
    parse_form4, parse_xbrl_facts, fact_sentence, chunk_words, shingles,
    minhash_signature, lsh_candidate_pairs, jaccard, extract_relations,
    normalise_org, KEEP_LABELS, open_store, content_hash,
)

DUPLICATE_THRESHOLD = 0.8
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
_topic_clf = None


def topic_of(section):
    """Map a 10-K/10-Q 'Item' heading to one of 5 topics (None if unknown)."""
    s = (section or "").lower()
    if "risk factor" in s or "market risk" in s:
        return "risk"
    if "discussion and analysis" in s:
        return "mdna"
    if "financial statement" in s or "exhibit" in s:
        return "financials"
    if "business" in s:
        return "business"
    if "legal" in s or "controls" in s or "directors" in s or "equity" in s:
        return "governance_legal"
    return None


def chunk_topic(section, text, form):
    """Topic from the heading if there is one, otherwise predicted by the trained classifier."""
    global _topic_clf
    if form == "4":
        return "insider"
    if form == "XBRL":
        return "financials"
    topic = topic_of(section)
    if topic:
        return topic
    path = os.path.join(MODELS_DIR, "topic_classifier.joblib")
    if _topic_clf is None and os.path.exists(path):
        import joblib
        _topic_clf = joblib.load(path)
    return _topic_clf.predict([text])[0] if _topic_clf is not None else None


def quarter_end_before(con, ticker, filing_date):
    """For earnings releases that do not state 'quarter ended <date>' (e.g. Intel), take the
    latest quarter end in the XBRL facts that lies at least 5 days before the filing date."""
    limit = (datetime.strptime(filing_date, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")
    row = con.execute(
        "SELECT MAX(end) FROM facts WHERE ticker=? AND duration='quarter' AND end<=?",
        (ticker, limit)).fetchone()
    return row[0]


def parse_file(path, meta, con):
    """Return (sections, extra) for one raw file. sections = list of (section_title, text); extra
    = dict with period info / structured data."""
    form = meta["form"]
    extra = {"period_end": meta.get("report_date") or meta["filing_date"]}

    if form in ("10-K", "10-Q") and path.lower().endswith((".htm", ".html")):
        lines = html_to_lines(open(path, encoding="utf-8", errors="ignore").read())
        return split_sections(lines), extra

    if form == "8-K" and path.lower().endswith((".htm", ".html")):
        lines = html_to_lines(open(path, encoding="utf-8", errors="ignore").read())
        text = "\n".join(lines)
        period = find_period_in_text(text) or quarter_end_before(con, meta["ticker"], meta["filing_date"])
        extra["period_end"] = period or meta["filing_date"]
        return [("Earnings press release", text)], extra

    if form == "4" and path.lower().endswith(".xml"):
        record, sentences = parse_form4(open(path, encoding="utf-8", errors="ignore").read())
        extra["form4"] = record
        dates = [t["date"] for t in record["transactions"] if t["date"]]
        extra["period_end"] = max(dates) if dates else meta["filing_date"]
        return [("Insider transactions", "\n".join(sentences))], extra

    # uploads from the app: PDF, HTML or plain text
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    elif path.lower().endswith((".htm", ".html")):
        text = "\n".join(html_to_lines(open(path, encoding="utf-8", errors="ignore").read()))
    else:
        text = open(path, encoding="utf-8", errors="ignore").read()
    if meta.get("period_end"):
        extra["period_end"] = meta["period_end"]
    else:
        found = find_period_in_text(text)
        extra["period_end"] = found or meta["filing_date"]
    return [("Uploaded document", text)], extra


def add_document(con, path, meta, nlp=None, chunk_size=200, overlap=40, run_ner=True):
    """Process one document and insert it into the store. Returns the number of new chunks, or 0
    if the exact same file content is already stored (exact-duplicate document)."""
    raw = open(path, "rb").read()
    digest = content_hash(raw)
    if con.execute("SELECT 1 FROM documents WHERE content_hash=?", (digest,)).fetchone():
        return 0

    sections, extra = parse_file(path, meta, con)
    ticker = meta["ticker"]
    period_end = extra["period_end"]
    fy, fq = fiscal_period(ticker, period_end) if ticker in COMPANIES else (None, None)
    if meta["form"] == "10-K":
        fq = None                                   # an annual report covers the whole year
    doc_id = f"{ticker}_{meta['form'].replace('-', '')}_{meta['filing_date']}_{meta.get('accession', digest[:10])}"
    n_words = sum(len(t.split()) for _, t in sections)

    con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        doc_id, ticker, COMPANIES.get(ticker, {}).get("name", ticker), meta["form"], meta.get("doc_type_pred"),
        meta["filing_date"], period_end, fy, fq, meta.get("source_url"), meta.get("local_path"),
        digest, n_words, datetime.now().isoformat(timespec="seconds")))

    if "form4" in extra:
        r = extra["form4"]
        for t in r["transactions"]:
            con.execute("INSERT INTO insider_trades VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                doc_id, ticker, r["owner"], r["role"], t["date"], t["code"], t["action"],
                float(t["shares"] or 0), float(t["price"] or 0), float(t["owned_after"] or 0),
                int(r["plan_10b5_1"])))
            con.execute("INSERT INTO relations VALUES (?,?,?,?,?,?,?)", (
                r["owner"], f"insider ({r['role']}) {t['action']}", COMPANIES[ticker]["name"],
                doc_id, None, t["date"], f"{t['shares']} shares at {t['price']}"))

    new_chunks = []
    for section, text in sections:
        # Form 4: one sentence = one transaction, keep each as its own chunk
        pieces = text.split("\n") if meta["form"] == "4" else chunk_words(text, chunk_size, overlap)
        for k, piece in enumerate(pieces):
            chunk_id = f"{doc_id}__{len(new_chunks):04d}"
            sig = minhash_signature(shingles(piece))
            con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                chunk_id, doc_id, ticker, meta["form"], section, meta["filing_date"], period_end,
                fy, fq, piece, len(piece.split()), None, sig.tobytes(), chunk_topic(section, piece, meta["form"])))
            new_chunks.append((chunk_id, piece))

    if run_ner and nlp is not None and meta["form"] in ("10-K", "10-Q", "8-K", "upload"):
        run_entities(con, nlp, new_chunks, ticker, doc_id, period_end)

    con.commit()
    return len(new_chunks)


def run_entities(con, nlp, chunks, ticker, doc_id, date):
    """Named entities for every chunk + pattern-based relations (see processing.extract_relations)."""
    texts = [t for _, t in chunks]
    for (chunk_id, _), doc in zip(chunks, nlp.pipe(texts, batch_size=32)):
        for e in doc.ents:
            if e.label_ in KEEP_LABELS:
                norm = normalise_org(e.text) if e.label_ == "ORG" else e.text.lower()
                con.execute("INSERT INTO entities VALUES (?,?,?,?)", (chunk_id, e.text, e.label_, norm))
        if ticker in COMPANIES:
            for head, rel, tail, evidence in extract_relations(doc, ticker):
                con.execute("INSERT INTO relations VALUES (?,?,?,?,?,?,?)",
                            (head, rel, tail, doc_id, chunk_id, date, evidence))


def add_xbrl_facts(con, companyfacts_path, ticker):
    """Insert XBRL facts as structured rows AND as one text chunk per distinct (concept, period)."""
    facts = parse_xbrl_facts(json.load(open(companyfacts_path)), ticker)
    for f in facts:
        con.execute("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            f["ticker"], f["concept"], f["label"], f["unit"], f["value"], f["start"], f["end"],
            f["duration"], f["fiscal_year"], f["fiscal_quarter"], f["form"], f["filed"], f["accession"]))

    # Text version: keep the FIRST filing that reported each value (original report).
    seen = {}
    doc_id = f"{ticker}_XBRL"
    con.execute("INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        doc_id, ticker, COMPANIES[ticker]["name"], "XBRL", "XBRL", None, None, None, None,
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{COMPANIES[ticker]['cik']}.json",
        companyfacts_path, None, None, datetime.now().isoformat(timespec="seconds")))
    n = 0
    for f in sorted(facts, key=lambda f: f["filed"]):
        if f["duration"] not in ("quarter", "year", "point"):
            continue
        key = (f["label"], f["start"], f["end"], f["unit"])
        if key in seen and seen[key] == f["value"]:
            continue
        seen[key] = f["value"]
        text = fact_sentence(f)
        fq = f["fiscal_quarter"] if f["duration"] == "quarter" else None
        con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            f"{doc_id}__{n:05d}", doc_id, ticker, "XBRL", f["label"], f["filed"], f["end"],
            f["fiscal_year"], fq, text, len(text.split()), None, None, "financials"))
        n += 1
    con.commit()
    return len(facts), n


def mark_near_duplicates(con, only_new=None, threshold=DUPLICATE_THRESHOLD):
    """Near-duplicate detection over all text chunks with MinHash + LSH. The OLDER chunk is kept
    as the original; the newer copy gets duplicate_of = older id."""
    rows = con.execute(
        "SELECT chunk_id, filing_date, text, minhash FROM chunks WHERE minhash IS NOT NULL ORDER BY filing_date, chunk_id"
    ).fetchall()
    ids = [r[0] for r in rows]
    sigs = [np.frombuffer(r[3], dtype=np.uint64) for r in rows]
    pairs = lsh_candidate_pairs(sigs)
    found = []
    shingle_cache = {}
    for i, j in pairs:          # i < j and rows are sorted by date, so i is the older chunk
        if ids[i].split("_")[0] != ids[j].split("_")[0]:
            continue            # only within one company: identical SEC boilerplate across companies is not a duplicate of content
        if only_new is not None and ids[j] not in only_new and ids[i] not in only_new:
            continue
        est = float(np.mean(sigs[i] == sigs[j]))      # MinHash estimate first (cheap)
        if est < threshold - 0.15:
            continue
        a = shingle_cache.setdefault(i, shingles(rows[i][2]))
        b = shingle_cache.setdefault(j, shingles(rows[j][2]))
        true_j = jaccard(a, b)                        # exact check on the candidates only
        if true_j >= threshold:
            found.append((ids[j], ids[i], true_j))
    for new_id, old_id, _ in found:
        con.execute("UPDATE chunks SET duplicate_of=? WHERE chunk_id=? AND duplicate_of IS NULL", (old_id, new_id))
    con.commit()
    return found
