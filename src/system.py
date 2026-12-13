"""The complete investigation system: one call `answer(question)` runs every stage."""

import os
import re
import json
import time
import sqlite3

import numpy as np

from retrieval import Retriever, analyse_query
from router import IntentClassifier, Reranker, load_strategy, routed_search
from reasoning import (NLI, decompose, run_plan, verify_claims, split_sentences, explain_fact_conflicts,
                       compare_claims, NAMES, numbers_in)
from embeddings import Encoder, cached_embeddings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

KNOWN_OTHER_COMPANIES = re.compile(r"\b(AMD|Qualcomm|Broadcom|Apple|TSMC|Samsung|Texas Instruments|Marvell|Arm|SK hynix)\b")


class Generator:
    """Local instruction-tuned LLM via transformers, greedy decoding (deterministic, reproducible)."""

    def __init__(self, name="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=160):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch, self.name, self.max_new_tokens = torch, name, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(name)
        # >= 1B parameters: bfloat16 halves memory (1.5B: ~3 GB instead of ~6 GB); small models stay float32
        dtype = torch.bfloat16 if ("1.5B" in name or "3B" in name or os.environ.get("LLM_BF16")) else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()

    def generate(self, question, evidence_blocks, notes=""):
        context = "\n".join(f"[{i + 1}] {b}" for i, b in enumerate(evidence_blocks))
        messages = [
            {"role": "system", "content": "You answer questions about company filings. Use ONLY the numbered evidence. "
                                          "Cite evidence numbers like [1]. Keep numbers exactly as written in the evidence. "
                                          "If the evidence does not contain the answer, say: 'The evidence does not contain this information.' "
                                          "Answer in at most 4 sentences."},
            {"role": "user", "content": f"Evidence:\n{context}\n{notes}\nQuestion: {question}\nAnswer:"},
        ]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt")
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return text, time.time() - t0, enc["input_ids"].shape[1]


class InvestigationSystem:

    def __init__(self, store=os.path.join(ROOT, "data", "processed", "store.sqlite"), llm="Qwen/Qwen2.5-1.5B-Instruct",
                 embedding=None, use_rerank=None, load_llm=True):
        cfg_path = os.path.join(ROOT, "models", "router_config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        embedding = embedding or cfg.get("embedding", "minilm")
        self.store = store
        self.con = sqlite3.connect(store, check_same_thread=False)
        self.encoder = Encoder(embedding)
        ids = [r[0] for r in self.con.execute("SELECT chunk_id FROM chunks WHERE duplicate_of IS NULL ORDER BY chunk_id")]
        texts = [r[0] for r in self.con.execute("SELECT text FROM chunks WHERE duplicate_of IS NULL ORDER BY chunk_id")]
        vectors, _ = cached_embeddings(self.encoder, ids, texts, os.path.join(ROOT, "data", "processed"))
        self.retriever = Retriever(store, encoder=self.encoder, k1=cfg.get("k1", 1.5), b=cfg.get("b", 0.75), vectors=vectors)
        self.intent = IntentClassifier()
        self.strategy, rerank_default = load_strategy()
        self.reranker = Reranker() if (rerank_default if use_rerank is None else use_rerank) else None
        self.nli = NLI()
        self.generator = Generator(llm) if load_llm else None
        # entailment threshold chosen on validation claims (notebook 05, part 2)
        self.verifier_threshold = cfg.get("verifier_threshold", 0.5)
        self.verifier_sim = cfg.get("verifier_sim_threshold")          # None = similarity rule off
        self.verifier_veto = cfg.get("verifier_veto_threshold", 0.5)

    # ------------------------------------------------------------------
    def source_of(self, chunk_id):
        doc_id = chunk_id.split("__")[0]
        row = self.con.execute("SELECT form, filing_date, source_url FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        meta = self.retriever.meta.get(chunk_id, {})
        return {"chunk_id": chunk_id, "form": row[0] if row else None, "filed": row[1] if row else None,
                "url": row[2] if row else None, "ticker": meta.get("ticker"), "fiscal_year": meta.get("fy"), "fiscal_quarter": meta.get("fq")}

    def answerability(self, query, info):
        """Out-of-scope checks before spending time on generation (missing information)."""
        missing = []
        other = KNOWN_OTHER_COMPANIES.findall(query)
        if other and not info["tickers"]:
            missing.append(f"The corpus only covers NVIDIA, Intel and Micron; no filings for {', '.join(sorted(set(other)))}.")
        for t in info["tickers"]:
            max_fy = self.con.execute("SELECT MAX(fiscal_year) FROM facts WHERE ticker=?", (t,)).fetchone()[0]
            for y in info["years"]:
                if y > max_fy + 1:
                    missing.append(f"Fiscal {y} is beyond the latest {NAMES[t]} data in the corpus (fiscal {max_fy}).")
        return missing

    # ------------------------------------------------------------------
    def answer(self, query, k=5, use_router=True, use_decomposition=True, use_verifier=True, use_contradictions=True,
               intent_override=None, alpha_override=None, verbose=False):
        timings, t_start = {}, time.time()
        info = analyse_query(query)

        # 1. intent
        t0 = time.time()
        intent, intent_probs = self.intent.predict(query) if intent_override is None else (intent_override, {})
        timings["intent_s"] = time.time() - t0

        # 4 (early). answerability
        missing = self.answerability(query, info)
        if missing and not info["tickers"]:
            return self._package(query, intent, "abstain", "The question cannot be answered from the corpus.", [], [], [], missing,
                                 [], {"intent_probs": intent_probs, "plan": "none"}, timings, t_start)

        # 2. decomposition
        facts, inferences, plan_evidence, plan, steps = [], [], [], "single", []
        if use_decomposition:
            t0 = time.time()
            plan, steps = decompose(query, intent)
            if plan != "single":
                facts, inferences, miss, plan_evidence = run_plan(plan, steps, self.retriever, self.con)
                missing += miss
            timings["decomposition_s"] = time.time() - t0

        # 3. retrieval
        t0 = time.time()
        if use_router:
            hits, trace = routed_search(self.retriever, query, intent, self.strategy, self.reranker, k=k, alpha_override=alpha_override)
        else:
            hits = [(c, s, "hybrid") for c, s in self.retriever.search_hybrid(query, k=k, alpha=0.5)]
            trace = {"intent": intent, "used": ["hybrid alpha=0.5 (router off)"]}
        timings["retrieval_s"] = time.time() - t0
        evidence_ids = list(dict.fromkeys(plan_evidence + [c for c, *_ in hits]))[: k + len(plan_evidence)]

        # 7 (before generation). contradiction analysis: its explanations are given to the LLM as evidence
        conflicts = []
        if use_contradictions and (intent == "contradiction" or plan != "single" or info["metrics"]):
            t0 = time.time()
            conflicts = self.find_conflicts(query, info, evidence_ids)
            timings["contradictions_s"] = time.time() - t0
        conflict_blocks = [f"Conflict analysis: {c['type']} - {c['explanation']}" for c in conflicts if c["type"] != "reporting-period difference"][:3]

        # 5. generation (+ 6. verification loop)
        draft, verified, gen_s, prompt_tokens, rounds = "", [], 0.0, 0, 0
        if self.generator is not None:
            for rounds in (1, 2):
                blocks = conflict_blocks + [f["text"] for f in facts] + [i["text"] for i in inferences] + [self._block(c) for c in evidence_ids]
                draft, gs, prompt_tokens = self.generator.generate(query, blocks[: k + 6])
                gen_s += gs
                if not use_verifier:
                    break
                t0 = time.time()
                claims = [c for c in split_sentences(re.sub(r"\[\d+\]", "", draft)) if c]
                ev_texts = conflict_blocks + [f["text"] for f in facts] + [i["text"] for i in inferences] + [self.retriever.text[c] for c in evidence_ids]
                verified = verify_claims(self.nli, claims, ev_texts, entail_threshold=self.verifier_threshold,
                                         question_quarters=info["quarters"], encoder=self.encoder,
                                         sim_threshold=self.verifier_sim, veto_threshold=self.verifier_veto)
                timings["verification_s"] = timings.get("verification_s", 0) + time.time() - t0
                unsupported = [v for v in verified if v["status"] != "supported"]
                if rounds == 1 and claims and len(unsupported) / len(claims) > 0.34:
                    # additional retrieval: wider, semantic-leaning search, then regenerate once
                    extra = [c for c, _ in self.retriever.search_hybrid(query, k=2 * k, alpha=0.7)]
                    evidence_ids = list(dict.fromkeys(evidence_ids + extra))[: 2 * k + len(plan_evidence)]
                    trace["used"].append("verifier: extra retrieval round")
                    continue
                break
        timings["generation_s"] = gen_s

        # Final answer = only claims that passed the verifier (self-evaluating generation).
        final = draft
        if use_verifier and verified:
            supported = [v for v in verified if v["status"] == "supported"]
            final = " ".join(v["claim"] for v in supported)
            computed = [i["text"] for i in inferences] or [f["text"] for f in facts] or \
                       [f"{c['type'].capitalize()}: {c['explanation']}" for c in conflicts if c["type"] in ("unit change (stock split)", "genuine restatement")][:2]
            if not supported and computed:
                final = " ".join(computed)
            status = "answered" if supported else ("partial" if computed else "abstain")
            if "does not contain" in draft.lower():
                status = "partial" if computed else "abstain"
            if status == "abstain":
                final = "Not enough verified evidence to answer this question."
        else:
            status = "answered" if draft and "does not contain" not in draft.lower() else ("partial" if facts else "abstain")
        if missing and status == "answered":
            status = "partial"
        trace.update({"plan": plan, "steps": [s["sub_question"] for s in steps], "rounds": rounds,
                      "intent_probs": intent_probs, "prompt_tokens": prompt_tokens, "draft_answer": draft})
        return self._package(query, intent, status, final, facts, inferences, conflicts, missing, verified, trace, timings, t_start,
                             evidence_ids)

    def _block(self, chunk_id):
        m = self.retriever.meta[chunk_id]
        src = self.source_of(chunk_id)
        period = f"FY{m['fy']}" + (f" Q{m['fq']}" if m.get("fq") else "")
        return f"({NAMES.get(m['ticker'], m['ticker'])}, {src['form']} filed {src['filed']}, {period}) {self.retriever.text[chunk_id][:900]}"

    def find_conflicts(self, query, info, evidence_ids):
        out = []
        for t in info["tickers"]:
            for metric in info["metrics"] or [None]:
                for c in explain_fact_conflicts(self.con, t, metric, info["years"] or None):
                    out.append({"type": c["kind"], "explanation": f"{NAMES[t]} {c['label']} for {c['period']}: values {c['values']} "
                                                                 f"(filed {', '.join(c['filed'])}). {c['why']}.", "sources": c["sources"]})
        # pairwise check of retrieved passages that state numbers about the same metric
        numeric = [c for c in evidence_ids if c in self.retriever.meta and numbers_in(self.retriever.text[c])][:4]
        for i in range(len(numeric)):
            for j in range(i + 1, len(numeric)):
                a, b = numeric[i], numeric[j]
                if a.split("__")[0] == b.split("__")[0]:
                    continue
                kind, probs = compare_claims(self.nli, a, b, self.retriever.meta[a], self.retriever.meta[b],
                                             self.retriever.text[a], self.retriever.text[b])
                if kind != "consistent":
                    out.append({"type": kind, "explanation": f"Evidence {a.split('__')[0]} vs {b.split('__')[0]}: {kind}.", "sources": [a, b]})
        return out[:8]

    def _package(self, query, intent, status, draft, facts, inferences, conflicts, missing, verified, trace, timings, t_start, evidence_ids=()):
        supported = [v for v in verified if v["status"] == "supported"]
        unsupported = [v for v in verified if v["status"] != "supported"]
        if verified:
            confidence = len(supported) / len(verified) * float(np.mean([v["entailment"] for v in supported] or [0]))
        else:
            confidence = 1.0 if (facts or inferences) else 0.0
        if status == "abstain":
            confidence = 0.0
        uncertainty = {"confidence": round(confidence, 2),
                       "reason": ("all claims supported by evidence" if verified and not unsupported else
                                  f"{len(unsupported)} of {len(verified)} claims not supported by evidence" if verified else
                                  "structured facts only" if facts else "no evidence")}
        timings["total_s"] = time.time() - t_start
        return {
            "question": query, "intent": intent, "status": status, "answer": draft,
            "supported_facts": facts + [{"text": v["claim"], "sources": [], "entailment": v["entailment"]} for v in supported],
            "unsupported_claims": unsupported,
            "inferences": inferences, "conflicting_evidence": conflicts, "missing_information": missing,
            "uncertainty": uncertainty, "evidence": [self.source_of(c) | {"text": self.retriever.text[c][:600]} for c in evidence_ids],
            "trace": trace, "timings": {k: round(v, 3) for k, v in timings.items()},
        }
