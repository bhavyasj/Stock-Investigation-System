"""Query router: chooses and combines retrieval approaches according to the question type."""

import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "..", "models")

DEFAULT_STRATEGY = {
    "exact":         {"alpha": 0.3, "facts": True,  "graph": False},
    "temporal":      {"alpha": 0.3, "facts": True,  "graph": False},
    "relationship":  {"alpha": 0.3, "facts": False, "graph": True},
    "semantic":      {"alpha": 0.7, "facts": False, "graph": False},
    "multi_step":    {"alpha": 0.5, "facts": True,  "graph": True},
    "contradiction": {"alpha": 0.5, "facts": True,  "graph": False},
}


class IntentClassifier:
    """Loads whichever intent model notebook 04 selected (fine-tuned transformer or TF-IDF)."""

    def __init__(self, models_dir=MODELS_DIR, force_baseline=False):
        info = json.load(open(os.path.join(models_dir, "intent_classifier.json")))
        self.labels = info["labels"]
        self.kind = info["type"]
        hf_dir = os.path.join(models_dir, "intent_classifier")
        if not force_baseline and os.path.isdir(hf_dir):
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(hf_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(hf_dir).eval()
            self.sk = None
        else:
            import joblib
            path = os.path.join(models_dir, "intent_classifier.joblib")
            if force_baseline or not os.path.exists(path):
                path = os.path.join(models_dir, "intent_tfidf_baseline.joblib")
            self.sk = joblib.load(path)
            self.kind = "TF-IDF + LR"

    def predict(self, query):
        """Returns (intent, probability per intent)."""
        if self.sk is not None:
            probs = self.sk.predict_proba([query])[0]
        else:
            enc = self.tok([query], truncation=True, max_length=48, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, -1)[0].numpy()
        return self.labels[int(np.argmax(probs))], dict(zip(self.labels, map(float, probs)))


def load_strategy():
    path = os.path.join(MODELS_DIR, "router_config.json")
    if os.path.exists(path):
        cfg = json.load(open(path))
        strategy = {k: dict(v) for k, v in DEFAULT_STRATEGY.items()}
        for intent, alpha in cfg.get("alpha", {}).items():
            strategy[intent]["alpha"] = alpha
        for intent, merge in cfg.get("merge", {}).items():
            strategy[intent]["merge"] = merge
        return strategy, cfg.get("rerank", True)
    return DEFAULT_STRATEGY, True


class Reranker:
    """Cross-encoder re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2): reads question and chunk
    TOGETHER and outputs a relevance score."""

    def __init__(self, name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name)

    def rerank(self, query, chunk_ids, texts):
        if not chunk_ids:
            return []
        scores = self.model.predict([(query, t) for t in texts], show_progress_bar=False)
        order = np.argsort(-scores)
        return [(chunk_ids[i], float(scores[i])) for i in order]


def routed_search(retriever, query, intent, strategy, reranker=None, k=10, n_candidates=30, alpha_override=None, merge_override=None):
    """Run the approaches the strategy asks for and merge them."""
    s = strategy[intent]
    alpha = s["alpha"] if alpha_override is None else alpha_override
    merge = merge_override or s.get("merge", "structured_first")
    trace = {"intent": intent, "alpha": alpha, "merge": merge, "used": []}
    ranked = []
    if s["facts"]:
        hits = retriever.search_facts(query, k=4)
        ranked += [(c, sc, "facts") for c, sc in hits]
        trace["used"].append(f"structured facts ({len(hits)})")
    if s["graph"]:
        hits = retriever.search_graph(query, k=6)
        ranked += [(c, sc, "graph") for c, sc in hits]
        trace["used"].append(f"graph ({len(hits)})")
    hybrid = retriever.search_hybrid(query, k=n_candidates, alpha=alpha)
    trace["used"].append(f"hybrid alpha={alpha} ({len(hybrid)})")
    if merge == "rerank_all" and reranker is not None:
        pool = list(dict.fromkeys([c for c, _, _ in ranked] + [c for c, _ in hybrid]))
        source = {c: src for c, _, src in ranked}
        reranked = reranker.rerank(query, pool, [retriever.text[c] for c in pool])
        trace["used"].append(f"cross-encoder rerank of all {len(pool)} candidates")
        return [(c, sc, source.get(c, "hybrid")) for c, sc in reranked][:k], trace
    if reranker is not None and hybrid:
        hybrid = reranker.rerank(query, [c for c, _ in hybrid], [retriever.text[c] for c, _ in hybrid])
        trace["used"].append("cross-encoder rerank")
    ranked += [(c, sc, "hybrid") for c, sc in hybrid]
    seen, out = set(), []
    for c, sc, src in ranked:
        if c not in seen:
            seen.add(c)
            out.append((c, sc, src))
    return out[:k], trace
