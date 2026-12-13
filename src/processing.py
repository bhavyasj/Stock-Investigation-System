"""Document processing (exam requirement A)."""

import re
import json
import hashlib
import sqlite3
import warnings
from datetime import date, datetime, timedelta

import numpy as np
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Company reference data

# Fiscal year end (month, day) from the EDGAR "fiscalYearEnd" field.
# These differ per company, which is why "2024" means different months per company.
COMPANIES = {
    "NVDA": {"name": "NVIDIA", "cik": "0001045810", "fye": (1, 31)},
    "INTC": {"name": "Intel", "cik": "0000050863", "fye": (12, 26)},
    "MU":   {"name": "Micron", "cik": "0000723125", "fye": (9, 2)},
}

FORM_NAMES = {
    "10-K": "annual report (10-K)",
    "10-Q": "quarterly report (10-Q)",
    "8-K": "earnings press release (8-K Exhibit 99.1)",
    "4": "insider trade report (Form 4)",
    "XBRL": "XBRL financial data",
}


# Fiscal periods

def fiscal_period(ticker, period_end):
    """Return (fiscal_year, fiscal_quarter) for a period-end date."""
    if isinstance(period_end, str):
        period_end = datetime.strptime(period_end[:10], "%Y-%m-%d").date()
    month, day = COMPANIES[ticker]["fye"]
    fye_this_year = date(period_end.year, month, min(day, 28))
    # +10 days slack: companies end their year on the last Sunday/Saturday near the official date
    if period_end <= fye_this_year + timedelta(days=10):
        fiscal_year = period_end.year
    else:
        fiscal_year = period_end.year + 1
    previous_fye = date(fiscal_year - 1, month, min(day, 28))
    months = (period_end - previous_fye).days / 30.44
    quarter = int(min(4, max(1, round(months / 3))))
    return fiscal_year, quarter


# Parsing: HTML

def html_to_lines(html):
    """Convert an SEC HTML filing into a list of clean text lines."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:header$")):
        tag.decompose()

    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c and c not in ("$", "%", ")")]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")

    # Put a line break after block elements only (paragraphs, divs, list items ...).
    for tag in soup.find_all(["p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]):
        tag.append("\n")
    text = soup.get_text("")
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    return [line for line in lines if line]


ITEM_PATTERN = re.compile(r"^item\s+(\d+[a-c]?)\b[.:]?\s*(.*)$", re.IGNORECASE)


def split_sections(lines, min_words=150):
    """Split a 10-K / 10-Q into its "Item" sections (Item 1A Risk Factors, Item 7 MD&A, ...)."""
    starts = []
    for i, line in enumerate(lines):
        m = ITEM_PATTERN.match(line)
        # skip table-of-contents rows (they were turned into "Item 7. | MD&A | 45" lines)
        if m and len(line) < 200 and "|" not in line:
            starts.append((i, f"Item {m.group(1).upper()}. {m.group(2)}".strip()))
    if not starts:
        return [("Full document", "\n".join(lines))]

    sections = []
    preamble = "\n".join(lines[: starts[0][0]])
    if len(preamble.split()) >= min_words:
        sections.append(("Cover and summary", preamble))
    for k, (start, title) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        body = "\n".join(lines[start:end])
        if len(body.split()) >= min_words:
            sections.append((title[:120], body))
    return sections


QUARTER_ENDED = re.compile(
    r"(?:quarter|three months|fiscal year|year|fourth quarter|first quarter|second quarter|third quarter)"
    r"[^.]{0,40}?ended\s+([A-Z][a-z]+\.? \d{1,2},? \d{4})"
)


def find_period_in_text(text):
    """Find the first 'quarter ended <Month DD, YYYY>' date in an earnings release."""
    m = QUARTER_ENDED.search(text)
    if not m:
        return None
    raw = m.group(1).replace(".", "").replace(",", "")
    for fmt in ("%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            pass
    return None


# Parsing: Form 4 XML

TRANSACTION_CODES = {
    "S": "sold", "P": "bought", "M": "exercised options for", "A": "received a grant of",
    "F": "had shares withheld for tax on", "G": "gifted", "C": "converted", "D": "disposed of",
}


def parse_form4(xml_text):
    """Read a Form 4 XML file and return (record, sentences)."""
    soup = BeautifulSoup(xml_text, "xml")

    def value(node, tag):
        found = node.find(tag) if node is not None else None
        if found is None:
            return ""
        inner = found.find("value")
        return (inner.get_text(strip=True) if inner else found.get_text(strip=True))

    issuer = value(soup, "issuerName")
    ticker = value(soup, "issuerTradingSymbol")
    owner = value(soup, "rptOwnerName")
    rel = soup.find("reportingOwnerRelationship")
    roles = []
    if value(rel, "isDirector") in ("1", "true"):
        roles.append("Director")
    if value(rel, "isOfficer") in ("1", "true"):
        roles.append(value(rel, "officerTitle") or "Officer")
    if value(rel, "isTenPercentOwner") in ("1", "true"):
        roles.append("10% owner")
    role = ", ".join(roles) or "Insider"
    plan_10b51 = value(soup, "aff10b5One") in ("1", "true")
    footnotes = " ".join(f.get_text(" ", strip=True) for f in soup.find_all("footnote"))
    if "10b5-1" in footnotes:
        plan_10b51 = True

    transactions = []
    for t in soup.find_all("nonDerivativeTransaction"):
        code = value(t.find("transactionCoding"), "transactionCode")
        transactions.append({
            "date": value(t, "transactionDate"),
            "code": code,
            "action": TRANSACTION_CODES.get(code, f"made a transaction (code {code}) in"),
            "shares": value(t, "transactionShares"),
            "price": value(t, "transactionPricePerShare"),
            "owned_after": value(t, "sharesOwnedFollowingTransaction"),
        })

    record = {"issuer": issuer, "ticker": ticker, "owner": owner, "role": role,
              "plan_10b5_1": plan_10b51, "transactions": transactions}

    sentences = []
    for tr in transactions:
        price = f" at ${float(tr['price']):,.2f} per share" if tr["price"] not in ("", "0") else ""
        shares = f"{float(tr['shares']):,.0f}" if tr["shares"] else "an unknown number of"
        after = f" Shares owned after the transaction: {float(tr['owned_after']):,.0f}." if tr["owned_after"] else ""
        plan = " The trade was made under a pre-arranged Rule 10b5-1 trading plan." if plan_10b51 else ""
        sentences.append(
            f"On {tr['date']}, {owner} ({role}) of {issuer} ({ticker}) {tr['action']} {shares} shares{price}.{after}{plan}"
        )
    return record, sentences


# Parsing: XBRL company facts JSON

# The concepts we use for numeric questions, with readable names.
KEY_CONCEPTS = {
    "Revenues": "total revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "total revenue",
    "GrossProfit": "gross profit",
    "OperatingIncomeLoss": "operating income",
    "NetIncomeLoss": "net income",
    "EarningsPerShareDiluted": "diluted earnings per share",
    "EarningsPerShareBasic": "basic earnings per share",
    "ResearchAndDevelopmentExpense": "research and development expense",
    "CashAndCashEquivalentsAtCarryingValue": "cash and cash equivalents",
    "InventoryNet": "inventory",
    "Assets": "total assets",
}


def parse_xbrl_facts(companyfacts, ticker, start_year=2021):
    """Flatten the XBRL JSON into a list of fact dictionaries."""
    facts = []
    us_gaap = companyfacts["facts"].get("us-gaap", {})
    for concept, label in KEY_CONCEPTS.items():
        if concept not in us_gaap:
            continue
        for unit, entries in us_gaap[concept]["units"].items():
            for e in entries:
                if e.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                    continue
                end = e["end"]
                if int(end[:4]) < start_year:
                    continue
                start = e.get("start")
                if start:
                    days = (datetime.strptime(end, "%Y-%m-%d") - datetime.strptime(start, "%Y-%m-%d")).days
                    if 80 <= days <= 100:
                        duration = "quarter"
                    elif 350 <= days <= 380:
                        duration = "year"
                    else:
                        duration = "other"   # e.g. six or nine months year-to-date
                else:
                    duration = "point"       # balance-sheet values are measured at one date
                fy, fq = fiscal_period(ticker, end)
                facts.append({
                    "ticker": ticker, "concept": concept, "label": label, "unit": unit,
                    "value": e["val"], "start": start, "end": end, "duration": duration,
                    "fiscal_year": fy, "fiscal_quarter": fq if duration != "year" else None,
                    "form": e["form"], "filed": e["filed"], "accession": e["accn"],
                })
    return facts


def fact_sentence(f):
    """Write one XBRL fact as a sentence so it can be retrieved as text evidence."""
    name = COMPANIES[f["ticker"]]["name"]
    if f["unit"] == "USD":
        v = f["value"]
        value = f"${v / 1e9:,.2f} billion" if abs(v) >= 1e8 else f"${v / 1e6:,.1f} million"
    elif f["unit"] == "USD/shares":
        value = f"${f['value']:.2f} per share"
    else:
        value = f"{f['value']} {f['unit']}"
    if f["duration"] == "year":
        period = f"fiscal year {f['fiscal_year']} ({f['start']} to {f['end']})"
    elif f["duration"] == "quarter":
        period = f"Q{f['fiscal_quarter']} of fiscal {f['fiscal_year']} ({f['start']} to {f['end']})"
    else:
        period = f"the date {f['end']}"
    return (f"XBRL data: {name} ({f['ticker']}) reported {f['label']} of {value} for {period}, "
            f"in its {f['form']} filed on {f['filed']} (accession {f['accession']}).")


# Chunking

def chunk_words(text, chunk_size=200, overlap=40):
    """Split text into overlapping windows of `chunk_size` words."""
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + chunk_size]
        if len(piece) < 30 and chunks:          # tiny tail -> attach to previous chunk
            chunks[-1] += " " + " ".join(piece)
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


# Near-duplicate detection: MinHash + LSH, implemented from scratch

NUM_HASHES = 64          # signature length
BANDS, ROWS = 16, 4      # 16 bands x 4 rows = 64; candidate pairs share >= 1 identical band
_PRIME = (1 << 61) - 1
_rng = np.random.default_rng(42)
_A = _rng.integers(1, _PRIME, NUM_HASHES, dtype=np.uint64)
_B = _rng.integers(0, _PRIME, NUM_HASHES, dtype=np.uint64)


def shingles(text, k=5):
    """Set of k-word shingles (overlapping word groups), lowercased."""
    words = re.findall(r"[a-z0-9$%.]+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def minhash_signature(shingle_set):
    """MinHash: for each of 64 random hash functions h_i, keep min over shingles of h_i(shingle).
    Key property: P(sig_A[i] == sig_B[i]) = Jaccard(A, B)."""
    if not shingle_set:
        return np.zeros(NUM_HASHES, dtype=np.uint64)
    base = np.array([int(hashlib.md5(s.encode()).hexdigest()[:15], 16) for s in shingle_set], dtype=np.uint64)
    # (a*x + b) mod p for every hash function and every shingle; keep the minimum per function
    hashed = (np.outer(_A, base) + _B[:, None]) % np.uint64(_PRIME)
    return hashed.min(axis=1)


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def lsh_candidate_pairs(signatures):
    """Locality Sensitive Hashing: cut each signature into 16 bands of 4 values. Two chunks
    become a candidate pair if ANY band is identical."""
    buckets = {}
    for idx, sig in enumerate(signatures):
        for b in range(BANDS):
            key = (b, sig[b * ROWS:(b + 1) * ROWS].tobytes())
            buckets.setdefault(key, []).append(idx)
    pairs = set()
    for members in buckets.values():
        if 1 < len(members) <= 200:          # very large buckets = empty/boilerplate text
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    return pairs


# Entities and relations

KEEP_LABELS = {"ORG", "PERSON", "MONEY", "PERCENT", "DATE", "GPE", "PRODUCT"}

RELATION_PATTERNS = {
    "supplier": r"\b(supplier|suppliers|foundry|foundries|manufactured by|manufacture our|sourced from|we purchase)\b",
    "customer": r"\b(customer|customers|sold to|sales to)\b",
    "partner": r"\b(partner\w*|collaborat\w*|alliance|joint venture)\b",
    "competitor": r"\b(compet\w*|rival\w*)\b",
    "acquisition": r"\b(acqui\w*|merger|purchased)\b",
}

ORG_SUFFIXES = re.compile(r"\b(corporation|corp|inc|incorporated|ltd|limited|co|company|plc|llc|n\.v|s\.a)\b\.?", re.I)


def normalise_org(name):
    """'NVIDIA Corporation' -> 'nvidia': strips legal suffixes so name variants merge."""
    name = ORG_SUFFIXES.sub("", name.lower())
    name = re.sub(r"[^a-z0-9& ]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


RELATION_WINDOW = 8   # max tokens between relation keyword and organisation name

ORG_STOPLIST = {"sec", "securities and exchange commission", "form", "board", "gaap", "the board",
                "fasb", "nasdaq", "company", "the company", "registrant", "audit committee"}


def is_plausible_org(text, company):
    """Filter out spaCy ORG mistakes: bullets, table fragments, legal phrases, the company itself."""
    norm = normalise_org(text)
    if not norm or norm in ORG_STOPLIST or len(text) > 60 or len(norm) < 3:
        return False
    if any(ch in text for ch in "•▪|"):
        return False
    if text[0].islower() or text.lower().startswith("the "):
        return False
    if normalise_org(company) in norm:          # "NVIDIA DRIVE", "Intel Foundry" = own units
        return False
    if re.search(r"\b(agreement|program|plan|letter|act|committee|statement|networking|computing|group)\b", norm):
        return False
    return True


def extract_relations(doc_spacy, ticker):
    """Pattern-based relation extraction at sentence level: if a (short, prose) sentence mentions
    another organisation AND a relation keyword, we store (company, relation, organisation)."""
    company = COMPANIES[ticker]["name"]
    triples = []
    for sent in doc_spacy.sents:
        if "|" in sent.text or len(sent) > 60:       # table rows and run-on fragments
            continue
        orgs = [e for e in sent.ents if e.label_ == "ORG" and is_plausible_org(e.text.strip(), company)]
        if not orgs:
            continue
        for relation, pattern in RELATION_PATTERNS.items():
            for m in re.finditer(pattern, sent.text, re.I):
                kw_token = sent.char_span(m.start(), m.end(), alignment_mode="expand")
                if kw_token is None:
                    continue
                for ent in orgs:
                    # keyword and organisation must be close: at most WINDOW tokens apart
                    distance = min(abs(ent.start - kw_token.end), abs(kw_token.start - ent.end))
                    if distance <= RELATION_WINDOW:
                        triples.append((company, relation, ent.text.strip(), sent.text[:300]))
    return list({(h, r, t): (h, r, t, ev) for h, r, t, ev in triples}.values())


# SQLite metadata store

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, ticker TEXT, company TEXT, form TEXT, doc_type_pred TEXT,
    filing_date TEXT, period_end TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER,
    source_url TEXT, local_path TEXT, content_hash TEXT, n_words INTEGER, added_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, ticker TEXT, form TEXT, section TEXT,
    filing_date TEXT, period_end TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER,
    text TEXT, n_words INTEGER, duplicate_of TEXT, minhash BLOB, topic TEXT
);
CREATE TABLE IF NOT EXISTS entities (
    chunk_id TEXT, text TEXT, label TEXT, norm TEXT
);
CREATE TABLE IF NOT EXISTS relations (
    head TEXT, relation TEXT, tail TEXT, doc_id TEXT, chunk_id TEXT, date TEXT, evidence TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    ticker TEXT, concept TEXT, label TEXT, unit TEXT, value REAL, start TEXT, end TEXT,
    duration TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER, form TEXT, filed TEXT, accession TEXT
);
CREATE TABLE IF NOT EXISTS insider_trades (
    doc_id TEXT, ticker TEXT, owner TEXT, role TEXT, date TEXT, code TEXT, action TEXT,
    shares REAL, price REAL, owned_after REAL, plan_10b5_1 INTEGER
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_facts ON facts(ticker, concept, end);
"""


def open_store(path):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def content_hash(data):
    if isinstance(data, str):
        data = data.encode("utf-8", errors="ignore")
    return hashlib.sha1(data).hexdigest()
