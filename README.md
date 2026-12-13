# Stock Investigation System

An NLP application that investigates SEC filings of three listed semiconductor companies
(**NVIDIA, Intel, Micron**). It connects information across documents, detects and explains
contradictions, and produces traceable answers that separate **supported facts**,
**conflicting evidence**, **inferences**, **missing information** and **uncertainty**.

NLP Examination WS2026 - Analytics 2: Text Mining and NLP, SRH University Heidelberg.
Domain: **financial intelligence** (focus: consistency of corporate disclosures of listed stocks).

---

## What the system does

![Architecture of the Stock Investigation System](assets/architecture.png)

The same flow as text:

```
question
  -> intent classifier (fine-tuned transformer): exact | semantic | temporal | relationship | multi_step | contradiction
  -> answerability check (out-of-scope company / period -> abstain early)
  -> decomposer: sub-questions + combination rule (guidance vs actual, Q4 = year - Q1..Q3, growth comparison)
  -> router: BM25 (from scratch) | dense embeddings | structured XBRL facts | graph (insiders, relations) | hybrid + re-ranker
  -> contradiction analysis: genuine vs period / entity / scope / terminology / stock-split differences
  -> local LLM (Qwen2.5, CPU) writes the answer from numbered evidence only
  -> verifier: NLI (DeBERTa-v3 cross-encoder) + unit-aware number check per claim
       too many unsupported claims -> one extra retrieval round -> still unsupported -> remove claim / abstain
  -> output: supported facts | conflicting evidence | inferences | missing information | uncertainty | sources
```

## Repository structure

| Path | Content |
|---|---|
| `app.py` | Gradio app: ask questions, inspect evidence, compare retrieval strategies, upload new documents |
| `notebooks/01_data_collection` | Download from SEC EDGAR (+ provenance manifest) |
| `notebooks/02_document_processing` | Requirement A: parsing 3+ formats, classification, near-duplicates, NER, relations, metadata, incremental add |
| `notebooks/03_retrieval` | Requirement B: BM25 from scratch, dense, hybrid, re-ranking, router |
| `notebooks/04_intent_classifier` | Requirement C: TF-IDF baseline vs scratch transformer (heads/layers sweep) vs DistilBERT / BERT / FinBERT |
| `notebooks/05_reasoning_evaluation` | Requirements D, E, F + Section 5: contradictions, independent verifier evaluation, end-to-end results, ablations |
| `notebooks/06_optimisation` | Requirement G: chunk size, exact vs HNSW, top-k / context length, LLM size, latency |
| `src/` | Reusable code used by the notebooks and the app |
| `eval/` | Test (60), validation (45) and intent-training (960) questions, builders, verification checklist |
| `results/` | Metrics (JSON) and all plots (`results/plots/`) |
| `models/` | Small trained models and the router configuration |
| `docs/` | Technical report, AI usage declaration |

Notebooks are provided as `.ipynb` files with their outputs.

## Installation (Windows, Python 3.12)

```bash
git clone <this repository>
cd stock-investigation-nlp
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate

# 1. PyTorch: CPU build (works everywhere) ...
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
#    ... or the CUDA build if you have an NVIDIA GPU (training in notebook 04 then uses it automatically)
# pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126

# 2. Everything else
pip install -r requirements.txt
```

Hardware used for the reported results: CPU only (2 cores, 8 GB RAM). Models download from
Hugging Face on first use (about 4 GB in total, mostly the two Qwen models).

## Run the app

```bash
python app.py
# open http://127.0.0.1:7860
```

The repository contains the processed store (`data/processed/store.sqlite`) and the BGE-small and MiniLM
embeddings, so the app starts without re-processing. First start: a few minutes (models download from
Hugging Face); later starts: about 1-2 minutes. The default LLM is Qwen2.5-1.5B-Instruct; for faster answers
use `set LLM=Qwen/Qwen2.5-0.5B-Instruct` (Windows) before `python app.py`.

The fine-tuned DistilBERT intent model (about 250 MB) is not in the repository. Without it the app uses the
TF-IDF intent classifier automatically. To use DistilBERT, run notebook 04 or place the model folder at
`models/intent_classifier/`.

## Reproduce everything from scratch

```bash
set SEC_USER_AGENT=Your Name your.email@example.com      # required by the SEC for automated downloads
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_collection.ipynb     # ~5 min, 214 files, 118 MB
jupyter nbconvert --to notebook --execute --inplace 02_document_processing.ipynb # ~5 min
jupyter nbconvert --to notebook --execute --inplace 04_intent_classifier.ipynb   # ~60 min on CPU, ~5 min on GPU
jupyter nbconvert --to notebook --execute --inplace 03_retrieval.ipynb           # ~25 min (embeds all chunks twice)
jupyter nbconvert --to notebook --execute --inplace 05_reasoning_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace 06_optimisation.ipynb
cd ../eval && python build_queries.py && python build_intent_data.py   # only if you want to regenerate the question sets
```

Order note: notebook 04 must run before 03 (the router uses the trained intent classifier).
Notebook 02 deletes and rebuilds `store.sqlite`. Chunk IDs are deterministic, so the question sets in `eval/` stay
valid; only if the processing code is changed should `eval/build_queries.py` be run again before notebooks 03-06.
All random seeds are fixed. Exact timings depend on the machine.

## Data: provenance, scope, limitations

- **Source:** SEC EDGAR (https://www.sec.gov/edgar), public records free to download. Access rules followed:
  declared User-Agent, fewer than 10 requests per second.
- **Scope:** NVIDIA (CIK 1045810), Intel (CIK 50863), Micron (CIK 723125); filings from 2023-01-01 to the
  download date (December 2026): 12 annual reports (10-K), 35 quarterly reports (10-Q), 47 earnings releases
  (8-K Exhibit 99.1), 120 insider-trade reports (Form 4, newest 40 per company), XBRL company facts.
  `data/raw/manifest.json` lists every file with its source URL.
- **No personal data beyond what insiders must publicly disclose** (names and roles of company insiders in Form 4).
- **Limitations:** one sector, three companies; Form 4 capped at 40 per company; XBRL covers 11 key concepts;
  the corpus ends at the download date (later results are "missing information" by design).

## Evaluation

- 60 frozen **test** questions (6 types, incl. unanswerable ones), 45 **validation** questions for every choice,
  960 synthetic questions to train the intent classifier. No overlap (checked in code).
- Reference answers: numeric ones from XBRL facts, insider ones from Form 4 XML, text ones from a linked filing
  passage; each is checked by hand against its linked source (`eval/test_checklist.csv` records the check).
- Metrics: Recall@k, MRR, nDCG@10 (retrieval); macro-F1 (classification); key-fact accuracy and abstention
  correctness (answers); balanced accuracy, precision and recall for catching unsupported claims (verifier); latency.
- Baselines: TF-IDF + logistic regression (intent), BM25-only / dense-only / fixed hybrid (retrieval),
  plain RAG (answers), similarity-only verifier (verification). Ablations: router, decomposition, verifier removed.

Headline results (60 test questions, CPU, Qwen2.5-1.5B-Instruct):

| System | Accuracy | Wrong answers given (30-question ablation subset) |
|---|---|---|
| Plain RAG baseline | 0.37 | - |
| Full system (final) | 0.68 | 4 of 30 |
| Full system without verifier | - | 8 of 30 |
| Full system without decomposition | - | 10 of 30 |

Retrieval (test MRR): BM25 0.49, dense (BGE-small) 0.38, hybrid 0.52; cross-encoder re-ranking raised validation MRR from 0.55 to 0.67.
Intent classification: fine-tuned DistilBERT test macro-F1 0.79 vs TF-IDF baseline 0.73.
The first evaluation run (0.58) and the fixes found by its failure analysis are reported openly.

Results, plots and the discussion are in `docs/TECHNICAL_REPORT.md`.

## Generative AI

AI assistance was used and is documented in `docs/AI_USAGE.md`.
