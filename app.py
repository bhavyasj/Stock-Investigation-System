"""Stock Investigation System - Gradio app."""

import os
import sys
import json
import shutil
from datetime import date

import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from system import InvestigationSystem
from router import routed_search
from pipeline import add_document, mark_near_duplicates, run_entities
from processing import COMPANIES

LLM = os.environ.get("LLM", "Qwen/Qwen2.5-1.5B-Instruct")
print("Loading models (first start downloads them from Hugging Face)...")
S = InvestigationSystem(llm=LLM)
UPLOAD_DIR = os.path.join(ROOT, "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def link(src):
    label = f"{src['ticker']} {src['form']} filed {src['filed']}"
    return f"[{label}]({src['url']})" if src.get("url") else label


def fmt_sources(ids):
    return ", ".join(link(S.source_of(c)) for c in ids if c) if ids else ""


def ask(question, k, use_router, use_decomposition, use_verifier):
    if not question.strip():
        return "Please type a question.", "", "", ""
    res = S.answer(question, k=int(k), use_router=use_router, use_decomposition=use_decomposition, use_verifier=use_verifier)
    status_icon = {"answered": "Answered", "partial": "Partially answered", "abstain": "Abstained (not enough evidence)"}[res["status"]]
    md = [f"### {status_icon}", f"**Question type (intent):** `{res['intent']}`  |  **Confidence:** {res['uncertainty']['confidence']}  "
          f"({res['uncertainty']['reason']})", "", "#### Answer", res["answer"] or "_no generated answer_", ""]
    md.append("#### Supported facts")
    sf = [f"- {f['text']}" + (f"  \n  _source: {fmt_sources(f['sources'])}_" if f.get("sources") else
                               f"  _(entailment {f.get('entailment', '')})_") for f in res["supported_facts"]]
    md += sf or ["_none_"]
    md.append("\n#### Conflicting evidence")
    md += [f"- **{c['type']}**: {c['explanation']}" + (f"  \n  _sources: {fmt_sources(c['sources'])}_" if c.get("sources") else "")
           for c in res["conflicting_evidence"]] or ["_none found_"]
    md.append("\n#### Inferences (computed from the facts above, not stated in one document)")
    md += [f"- {i['text']}  \n  _from: {fmt_sources(i['sources'])}_" for i in res["inferences"]] or ["_none_"]
    md.append("\n#### Missing information")
    md += [f"- {m}" for m in res["missing_information"]] or ["_none_"]
    if res["unsupported_claims"]:
        md.append("\n#### Claims removed by the verifier (not supported by evidence)")
        md += [f"- ~~{u['claim']}~~ ({u['status']}, entailment {u['entailment']})" for u in res["unsupported_claims"]]
    evidence_md = "\n\n".join(f"**[{i + 1}] {link(e)}** - FY{e['fiscal_year']}" + (f" Q{e['fiscal_quarter']}" if e.get("fiscal_quarter") else "")
                              + f"\n\n> {e['text'][:500]}..." for i, e in enumerate(res["evidence"]))
    trace = json.dumps({"trace": res["trace"], "timings": res["timings"]}, indent=1, default=str)
    return "\n".join(md), evidence_md, trace, f"{res['timings'].get('total_s', 0):.1f} s"


def compare(question, k):
    k = int(k)
    R = S.retriever
    intent, _ = S.intent.predict(question)
    strategies = {
        "BM25 (lexical, from scratch)": R.search_bm25(question, k),
        "Dense (semantic)": R.search_dense(question, k),
        "Hybrid (alpha=0.5)": R.search_hybrid(question, k, alpha=0.5),
        "Structured facts (temporal/numeric)": R.search_facts(question, k),
        "Graph (relationships)": R.search_graph(question, k),
        f"Router (intent = {intent})": [(c, s) for c, s, _ in routed_search(R, question, intent, S.strategy, S.reranker, k=k)[0]],
    }
    out = []
    for name, hits in strategies.items():
        out.append(f"### {name}")
        if not hits:
            out.append("_no results_")
        for rank, (cid, score) in enumerate(hits, 1):
            src = S.source_of(cid)
            out.append(f"{rank}. **{link(src)}** (score {score:.3f})  \n   {R.text[cid][:220]}...")
        out.append("")
    return "\n".join(out)


def upload(file, ticker, form, filing_date):
    if file is None:
        return "Please choose a file."
    name = os.path.basename(file.name if hasattr(file, "name") else file)
    dest = os.path.join(UPLOAD_DIR, name)
    shutil.copy(file.name if hasattr(file, "name") else file, dest)
    detected = form
    if form == "auto-detect":
        import joblib
        clf = joblib.load(os.path.join(ROOT, "models", "doc_type_classifier.joblib"))
        from pipeline import parse_file
        sections, _ = parse_file(dest, {"form": "upload", "ticker": ticker, "filing_date": filing_date}, S.con)
        detected = clf.predict([" ".join(" ".join(t for _, t in sections).split()[:800])])[0]
    meta = {"ticker": ticker, "form": detected if detected in ("10-K", "10-Q", "8-K", "4") else "upload",
            "filing_date": filing_date or date.today().isoformat(), "accession": "upload-" + name[:40],
            "source_url": None, "local_path": dest, "doc_type_pred": detected}
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    before = S.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    n = add_document(S.con, dest, meta, nlp)
    if n == 0:
        return "This exact file is already in the store (duplicate content), nothing added."
    doc_id = S.con.execute("SELECT doc_id FROM documents ORDER BY added_at DESC LIMIT 1").fetchone()[0]
    new_ids = {r[0] for r in S.con.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))}
    dups = mark_near_duplicates(S.con, only_new=new_ids)
    rows = S.con.execute("""SELECT chunk_id, ticker, form, topic, fiscal_year, fiscal_quarter, period_end, text
                            FROM chunks WHERE doc_id=? AND duplicate_of IS NULL""", (doc_id,)).fetchall()
    S.retriever.add_chunks(rows)
    return (f"Added **{name}** as `{detected}` for {ticker}: {n} chunks, {len(dups)} near-duplicates of existing text, "
            f"{len(rows)} new chunks indexed (BM25 + dense). Store now has "
            f"{S.con.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]} chunks (was {before}). No rebuild needed.")


def about():
    con = S.con
    lines = ["### Corpus", "| Company | Documents | Chunks |", "|---|---|---|"]
    for t in COMPANIES:
        d = con.execute("SELECT COUNT(*) FROM documents WHERE ticker=?", (t,)).fetchone()[0]
        c = con.execute("SELECT COUNT(*) FROM chunks WHERE ticker=?", (t,)).fetchone()[0]
        lines.append(f"| {COMPANIES[t]['name']} | {d} | {c} |")
    cfg = json.load(open(os.path.join(ROOT, "models", "router_config.json"))) if os.path.exists(os.path.join(ROOT, "models", "router_config.json")) else {}
    lines += ["", "### Configuration", f"- LLM: `{LLM}`", f"- Embeddings: `{cfg.get('embedding')}`; BM25 k1={cfg.get('k1')}, b={cfg.get('b')}",
              f"- Router alpha per intent: `{cfg.get('alpha')}`; cross-encoder re-ranking: {cfg.get('rerank')}",
              f"- Intent classifier: `{S.intent.kind}`", "- NLI verifier: `cross-encoder/nli-deberta-v3-small`",
              "", "Data: SEC EDGAR filings (public records). See README for provenance and limitations."]
    return "\n".join(lines)


EXAMPLES = [
    "Did Intel's actual third-quarter 2026 revenue meet the forecast in its second-quarter 2026 earnings release?",
    "NVIDIA's filings report two different diluted EPS values for fiscal 2024. Which one is right?",
    "Which company is the sole supplier of EUV lithography tools that Intel uses?",
    "How did Micron's total revenue change from fiscal 2024 to fiscal 2025?",
    "Why did NVIDIA record a $4.5 billion charge in the first quarter of fiscal 2026?",
    "What was AMD's revenue in fiscal 2025?",
]

with gr.Blocks(title="Stock Investigation System") as demo:
    gr.Markdown("# Stock Investigation System\nMulti-document investigation of SEC filings (NVIDIA, Intel, Micron). "
                "Answers separate supported facts, conflicting evidence, inferences and missing information, with sources.")
    with gr.Tab("Ask"):
        q = gr.Textbox(label="Question", lines=2)
        with gr.Row():
            k = gr.Slider(1, 10, value=5, step=1, label="Evidence chunks (top-k)")
            r = gr.Checkbox(True, label="Adaptive router")
            d = gr.Checkbox(True, label="Multi-step decomposition")
            v = gr.Checkbox(True, label="Claim verifier")
        btn = gr.Button("Investigate", variant="primary")
        gr.Examples(EXAMPLES, inputs=q)
        t = gr.Textbox(label="Time", interactive=False)
        out = gr.Markdown()
        with gr.Accordion("Evidence (with source links)", open=True):
            ev = gr.Markdown()
        with gr.Accordion("Trace: intent, plan, retrieval steps, timings", open=False):
            tr = gr.Code(language="json")
        btn.click(ask, [q, k, r, d, v], [out, ev, tr, t])
    with gr.Tab("Compare retrieval strategies"):
        q2 = gr.Textbox(label="Question", lines=2)
        k2 = gr.Slider(1, 10, value=5, step=1, label="top-k")
        b2 = gr.Button("Compare", variant="primary")
        gr.Examples(EXAMPLES, inputs=q2)
        o2 = gr.Markdown()
        b2.click(compare, [q2, k2], o2)
    with gr.Tab("Add documents"):
        f = gr.File(label="Filing (HTML, XML, PDF or TXT)", file_types=[".htm", ".html", ".xml", ".pdf", ".txt"])
        with gr.Row():
            tk = gr.Dropdown(list(COMPANIES), value="NVDA", label="Company")
            fm = gr.Dropdown(["auto-detect", "10-K", "10-Q", "8-K", "4"], value="auto-detect", label="Document type")
            fd = gr.Textbox(label="Filing date (YYYY-MM-DD)", value=date.today().isoformat())
        b3 = gr.Button("Add to the system", variant="primary")
        o3 = gr.Markdown()
        b3.click(upload, [f, tk, fm, fd], o3)
    with gr.Tab("About"):
        gr.Markdown(about())

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
