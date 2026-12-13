"""Adaptive retrieval engine (exam requirement B)."""

import re
import math
import sqlite3
from collections import Counter, defaultdict

import numpy as np

# Tokenisation for BM25

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "at", "from", "as", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "we", "our", "us", "which", "what",
    "who", "how", "did", "does", "do", "has", "have", "had", "will", "would", "can", "could", "should", "may",
    "into", "than", "such", "their", "they", "them", "there", "about", "any", "all", "also", "other", "if", "so",
}
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")


def tokenize(text, stem=None):
    """Lowercase, keep numbers like 35,082 / 4.5 / 22% as one token, drop stopwords;
    optional stemming."""
    tokens = [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]
    if stem is not None:
        tokens = [stem(t) if t.isalpha() else t for t in tokens]
    return tokens


# 1. BM25 from scratch

class BM25:
    """Okapi BM25: score = sum over q of IDF(q) * f(q,D) * (k1 + 1) / (f(q,D) + k1 * (1 - b + b * |D| / avgdl)),
    with IDF(q) = ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)."""

    def __init__(self, k1=1.5, b=0.75, stem=None):
        self.k1, self.b, self.stem = k1, b, stem
        self.index = defaultdict(dict)      # term -> {doc_idx: tf}
        self.doc_len = []                   # |D| for every document
        self.doc_ids = []                   # external ids (chunk ids)
        self.total_len = 0

    def add_documents(self, ids, texts):
        """Incremental: new documents only update the counts; nothing is recomputed."""
        for doc_id, text in zip(ids, texts):
            idx = len(self.doc_ids)
            tokens = tokenize(text, self.stem)
            for term, tf in Counter(tokens).items():
                self.index[term][idx] = tf
            self.doc_ids.append(doc_id)
            self.doc_len.append(len(tokens))
            self.total_len += len(tokens)

    def idf(self, term):
        n_q = len(self.index.get(term, {}))
        N = len(self.doc_ids)
        return math.log((N - n_q + 0.5) / (n_q + 0.5) + 1)

    def scores(self, query, allowed=None):
        """Return a numpy array with one BM25 score per document (0 for non-matching)."""
        scores = np.zeros(len(self.doc_ids))
        avgdl = self.total_len / max(1, len(self.doc_ids))
        doc_len = np.asarray(self.doc_len)
        for term in set(tokenize(query, self.stem)):
            postings = self.index.get(term)
            if not postings:
                continue
            idx = np.fromiter(postings.keys(), dtype=np.int64)
            tf = np.fromiter(postings.values(), dtype=np.float64)
            denom = tf + self.k1 * (1 - self.b + self.b * doc_len[idx] / avgdl)
            scores[idx] += self.idf(term) * tf * (self.k1 + 1) / denom
        if allowed is not None:
            scores[~allowed] = 0.0
        return scores


# 2. Dense retrieval (embeddings + FAISS)

class DenseIndex:
    """Normalised sentence embeddings (inner product = cosine); exact=True uses IndexFlatIP,
    exact=False uses IndexHNSWFlat."""

    def __init__(self, encoder, exact=True, hnsw_m=32, ef_search=64):
        import faiss
        self.faiss = faiss
        self.encoder = encoder
        self.exact, self.hnsw_m, self.ef_search = exact, hnsw_m, ef_search
        self.index = None
        self.doc_ids = []

    def _new_index(self, dim):
        if self.exact:
            return self.faiss.IndexFlatIP(dim)
        index = self.faiss.IndexHNSWFlat(dim, self.hnsw_m, self.faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = self.ef_search
        return index

    def add_vectors(self, ids, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.index is None:
            self.index = self._new_index(vectors.shape[1])
        self.index.add(vectors)
        self.doc_ids += list(ids)

    def add_documents(self, ids, texts, batch_size=64):
        vectors = self.encoder.encode(list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False, is_query=False)
        self.add_vectors(ids, vectors)

    def scores(self, query, top_n=300):
        """Cosine similarity for the top_n nearest chunks; all others get 0."""
        q = self.encoder.encode([query], normalize_embeddings=True)
        sims, idx = self.index.search(np.asarray(q, dtype=np.float32), min(top_n, len(self.doc_ids)))
        scores = np.zeros(len(self.doc_ids))
        valid = idx[0] >= 0
        scores[idx[0][valid]] = sims[0][valid]
        return scores


# Query analysis: companies, periods, metrics, people

COMPANY_WORDS = {"nvidia": "NVDA", "nvda": "NVDA", "intel": "INTC", "intc": "INTC", "micron": "MU", " mu ": "MU"}
METRIC_WORDS = {
    "total revenue": ["revenue", "sales"], "net income": ["net income", "profit", "earnings"],
    "operating income": ["operating income"], "gross profit": ["gross profit"],
    "research and development expense": ["research and development", "r&d"],
    "diluted earnings per share": ["diluted eps", "diluted earnings per share", "eps"],
    "cash and cash equivalents": ["cash and cash equivalents"], "inventory": ["inventory", "inventories"],
}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def analyse_query(query):
    """Rule-based parsing of the question. Used for metadata filters and structured lookups."""
    q = " " + query.lower() + " "
    tickers = sorted({t for w, t in COMPANY_WORDS.items() if w in q})
    years = [int(y) for y in re.findall(r"(?:fiscal(?: year)?|fy)\s*(20\d\d)", q)]
    years += [int(y) for y in re.findall(r"\b(20\d\d)\b", q) if int(y) not in years]
    quarters = [int(x) for x in re.findall(r"\bq([1-4])\b", q)]
    quarters += [ORDINALS[w] for w in re.findall(r"\b(first|second|third|fourth)[- ]quarter", q)]
    metrics = [m for m, words in METRIC_WORDS.items() if any(w in q for w in words)]
    if "net income" in metrics and "total revenue" in metrics and "revenue" not in q:
        metrics.remove("total revenue")
    # "gross profit" / "operating profit" contain the word "profit", which is also a net-income keyword
    if "net income" in metrics and "net income" not in q and re.search(r"gross profit|operating (profit|income)", q):
        metrics.remove("net income")
    return {"tickers": tickers, "years": years, "quarters": quarters, "metrics": metrics,
            "mentions_insider": bool(re.search(r"insider|sold|sell|shares did|10b5-1|director|officer", q))}


# The retriever: loads chunks, builds indexes, runs every approach

class Retriever:

    def __init__(self, store_path, encoder=None, k1=1.5, b=0.75, stem=None, exact_index=True, vectors=None):
        self.con = sqlite3.connect(store_path, check_same_thread=False)
        rows = self.con.execute(
            """SELECT chunk_id, ticker, form, topic, fiscal_year, fiscal_quarter, period_end, text
               FROM chunks WHERE duplicate_of IS NULL ORDER BY chunk_id""").fetchall()
        self.ids = [r[0] for r in rows]
        self.meta = {r[0]: {"ticker": r[1], "form": r[2], "topic": r[3], "fy": r[4], "fq": r[5], "period_end": r[6]} for r in rows}
        self.text = {r[0]: r[7] for r in rows}
        self.position = {cid: i for i, cid in enumerate(self.ids)}
        self.ticker_arr = np.array([r[1] for r in rows])
        self.bm25 = BM25(k1, b, stem)
        self.bm25.add_documents(self.ids, [r[7] for r in rows])
        self.dense = None
        if encoder is not None:
            self.dense = DenseIndex(encoder, exact=exact_index)
            if vectors is not None:            # precomputed (cached) chunk embeddings, same order as self.ids
                self.dense.add_vectors(self.ids, vectors)
            else:
                self.dense.add_documents(self.ids, [r[7] for r in rows])

    def add_chunks(self, chunk_rows):
        """Incremental update after pipeline.add_document(): (chunk_id, ticker, form, topic, fy, fq, period_end, text)."""
        for r in chunk_rows:
            self.position[r[0]] = len(self.ids)
            self.ids.append(r[0])
            self.meta[r[0]] = {"ticker": r[1], "form": r[2], "topic": r[3], "fy": r[4], "fq": r[5], "period_end": r[6]}
            self.text[r[0]] = r[7]
        self.ticker_arr = np.array([self.meta[c]["ticker"] for c in self.ids])
        self.bm25.add_documents([r[0] for r in chunk_rows], [r[7] for r in chunk_rows])
        if self.dense is not None:
            self.dense.add_documents([r[0] for r in chunk_rows], [r[7] for r in chunk_rows])

    # ----- filters -----
    def ticker_mask(self, tickers):
        if not tickers:
            return None
        return np.isin(self.ticker_arr, tickers)

    @staticmethod
    def top(scores, k, ids):
        order = np.argsort(-scores)[:k]
        return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]

    # ----- approach 1: BM25 -----
    def search_bm25(self, query, k=10, use_filters=True):
        info = analyse_query(query)
        mask = self.ticker_mask(info["tickers"]) if use_filters else None
        return self.top(self.bm25.scores(query, mask), k, self.ids)

    # ----- approach 2: dense -----
    def search_dense(self, query, k=10, use_filters=True):
        info = analyse_query(query)
        scores = self.dense.scores(query)
        mask = self.ticker_mask(info["tickers"]) if use_filters else None
        if mask is not None:
            scores[~mask] = 0.0
        return self.top(scores, k, self.ids)

    # ----- approach 5: hybrid -----
    def search_hybrid(self, query, k=10, alpha=0.5, use_filters=True):
        """alpha * dense + (1 - alpha) * BM25, both min-max normalised to [0, 1] (same as the class notebook)."""
        info = analyse_query(query)
        mask = self.ticker_mask(info["tickers"]) if use_filters else None
        bm = self.bm25.scores(query, mask)
        de = self.dense.scores(query) if self.dense is not None and alpha > 0 else np.zeros_like(bm)
        if mask is not None:
            de[~mask] = 0.0

        def minmax(x):
            return (x - x.min()) / (x.max() - x.min() + 1e-9) if x.max() > 0 else x

        return self.top(alpha * minmax(de) + (1 - alpha) * minmax(bm), k, self.ids)

    # ----- approach 3: structured / temporal -----
    def search_facts(self, query, k=10):
        """Temporal and numeric questions: find XBRL fact chunks for the company, metric and
        fiscal period(s) named in the question. Returns fact chunks (official numbers)."""
        info = analyse_query(query)
        if not info["tickers"]:
            return []
        metrics = info["metrics"] or ["total revenue"]
        results = []
        for ticker in info["tickers"]:
            for metric in metrics:
                sql = "SELECT chunk_id, text FROM chunks WHERE form='XBRL' AND ticker=? AND section=?"
                args = [ticker, metric]
                if info["years"]:
                    sql += f" AND fiscal_year IN ({','.join('?' * len(info['years']))})"
                    args += info["years"]
                if info["quarters"]:
                    sql += f" AND fiscal_quarter IN ({','.join('?' * len(info['quarters']))})"
                    args += info["quarters"]
                elif info["years"]:
                    sql += " AND (fiscal_quarter IS NULL OR fiscal_quarter > 0)"
                for cid, text in self.con.execute(sql + " ORDER BY filing_date DESC", args):
                    if cid in self.position:
                        results.append(cid)
        # annual facts first when no quarter was asked, otherwise quarterly first
        def rank(cid):
            is_year = self.meta[cid]["fq"] is None
            return (0 if is_year != bool(info["quarters"]) else 1)
        results = sorted(dict.fromkeys(results), key=rank)
        return [(cid, 1.0 / (i + 1)) for i, cid in enumerate(results[:k])]

    # ----- approach 4: graph / relationship -----
    def search_graph(self, query, k=10):
        """Relationship questions: insider trades (structured from Form 4) and extracted
        relations."""
        info = analyse_query(query)
        q = query.lower()
        hits = []
        if info["mentions_insider"]:
            owners = {o for o, in self.con.execute("SELECT DISTINCT owner FROM insider_trades")}
            named = [o for o in owners if all(part.lower() in q for part in o.split()[:2])]
            dates = re.findall(r"20\d\d-\d\d-\d\d", query)
            months = re.findall(r"\b(20\d\d-\d\d)\b", query)
            sql = "SELECT DISTINCT doc_id FROM insider_trades WHERE 1=1"
            args = []
            if info["tickers"]:
                sql += f" AND ticker IN ({','.join('?' * len(info['tickers']))})"
                args += info["tickers"]
            if named:
                sql += f" AND owner IN ({','.join('?' * len(named))})"
                args += named
            if dates:
                sql += " AND date=?"
                args.append(dates[0])
            elif months:
                sql += " AND date LIKE ?"
                args.append(months[0] + "%")
            if named or dates or months:
                for doc_id, in self.con.execute(sql, args):
                    hits += [c for c, in self.con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,)) if c in self.position]
        # organisation relations: chunks whose relation tail is mentioned in the question,
        # or (if the question names a relation type) the chunks behind that relation type
        rel_types = [r for r in ("supplier", "customer", "partner", "competitor", "acquisition") if r in q or (r == "supplier" and "foundr" in q)]
        sql = "SELECT chunk_id, tail, relation FROM relations WHERE chunk_id IS NOT NULL"
        args = []
        if info["tickers"]:
            names = [{"NVDA": "NVIDIA", "INTC": "Intel", "MU": "Micron"}[t] for t in info["tickers"]]
            sql += f" AND head IN ({','.join('?' * len(names))})"
            args += names
        for cid, tail, rel in self.con.execute(sql, args):
            if cid in self.position and (tail.lower() in q or (rel_types and rel in rel_types)):
                hits.append(cid)
        hits = list(dict.fromkeys(hits))
        return [(cid, 1.0 / (i + 1)) for i, cid in enumerate(hits[:k])]


# Evaluation metrics

def recall_at_k(retrieved, relevant, k):
    """Fraction of relevant chunks found in the top k. With many relevant chunks we use
    'hit' recall: did we find AT LEAST ONE relevant chunk (what the answer needs)."""
    if not relevant:
        return None
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def reciprocal_rank(retrieved, relevant):
    for rank, cid in enumerate(retrieved, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k=10):
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(retrieved[:k]) if cid in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal > 0 else None
