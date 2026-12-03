# HyDE retrieval with zero-shot decision-model re-ranking

**IT550 Information Retrieval · course project · Dhirubhai Ambani University (DA-IICT), Autumn 2026**

| | |
|---|---|
| **Team** | Sri Sai Madhava Teja Yanduri (202301138) · Rishik Y (202301258) |
| **Report** | [`report/IT550_Project_Report.pdf`](report/IT550_Project_Report.pdf) |
| **Dataset** | TREC-COVID (CORD-19, 191,132 documents, 50 topics, 69,318 relevance judgments) |

A two-stage retrieval pipeline. Stage one is **HyDE**: an LLM writes hypothetical answer
abstracts for each topic, and their Contriever embeddings are averaged with the query to
search the corpus. Stage two re-ranks the 100 retrieved candidates **pointwise** with
**d3**, an open decision model that returns a probability of relevance instead of text,
used here with no task-specific training. We compare it against BM25, plain dense
retrieval and a supervised cross-encoder, and we measure and correct how well d3's
probabilities are calibrated.

![Pipeline](results/figures/pipeline.png)

## Results

All numbers are on the 50 TREC-COVID topics. Re-rankers (S4–S6) re-order the same frozen
pool: the top 100 documents HyDE retrieved for each topic.

| | System | nDCG@10 | MAP | P@10 | Recall@100 | Judged@10 | Condensed nDCG@10 |
|---|---|---|---|---|---|---|---|
| S1 | BM25 | 0.572 | 0.068 | 0.638 | 0.098 | 0.89 | 0.632 |
| S2 | Contriever, query only | 0.122 | 0.004 | 0.132 | 0.009 | 0.17 | 0.313 |
| S3 | HyDE + Contriever | 0.445 | 0.041 | 0.478 | 0.071 | 0.53 | 0.728 |
| H1 | RRF(BM25, HyDE) | 0.587 | 0.064 | 0.634 | 0.094 | 0.79 | 0.703 |
| S4 | S3 → cross-encoder | 0.638 | 0.054 | 0.692 | 0.071 | 0.78 | 0.745 |
| S5 | S3 → d3, yes/no probability | 0.750 | 0.059 | 0.760 | 0.071 | 0.80 | 0.853 |
| **S6** | **S3 → d3, graded relevance** | **0.760** | 0.059 | 0.770 | 0.071 | 0.81 | **0.859** |
| E1 | RRF(S4, S5, S6) | 0.786 | 0.061 | 0.806 | 0.071 | 0.86 | 0.839 |

*Judged@10* is the share of a system's top 10 that has any relevance judgment.
*Condensed nDCG@10* removes unjudged documents before scoring; the standard figure counts
them as non-relevant.

![nDCG@10 per system](results/figures/ndcg_overview.png)

**What the numbers say**

- **HyDE helps dense retrieval a great deal.** Averaging in eight generated abstracts
  takes Contriever from 0.122 to 0.445 nDCG@10.
- **d3 re-ranking is the largest single gain.** It lifts the HyDE pool from 0.445 to
  0.760, and beats BM25 on 37 of 50 topics (worse on 11).
- **d3 ranks the pool better than the cross-encoder baseline** (0.760 vs 0.638).
- **Raw d3 probabilities under-state relevance, and a two-parameter correction fixes
  that.** Platt scaling fitted on held-out topics cuts expected calibration error from
  0.18–0.19 to about 0.01–0.02 without changing any ranking.

| Per topic, d3 against BM25 | Calibration before and after |
|---|---|
| ![Per-topic difference](results/figures/per_topic_delta.png) | ![Calibration](results/figures/calibration.png) |

| How deep the re-ranker must look | What each candidate pool contains |
|---|---|
| ![Re-rank depth](results/figures/rerank_depth.png) | ![Pool quality](results/figures/pool_quality.png) |

## Repository layout

```
.
├── config.yaml              every tunable: models, top-k, prompts, metrics, seed
├── requirements.txt
├── scripts/                 the pipeline, one numbered stage per file
│   ├── 01_download_index.py     load corpus, BM25 baseline (S1), Contriever + FAISS index
│   ├── 02_generate.py           HyDE: 8 hypothetical abstracts per topic
│   ├── 03_retrieve.py           dense (S2) and HyDE (S3) retrieval, freeze top-100 candidates
│   ├── 04_rerank_ce.py          cross-encoder re-ranking (S4)
│   ├── 04_rerank_decider.py     d3 decision-model re-ranking (S5, S6)
│   ├── 05_evaluate.py           metrics and paired significance tests
│   ├── 06_calibration.py        ECE, Brier score, threshold transfer, reliability diagram
│   ├── 07_fusion.py             reciprocal rank fusion (H1, E1)
│   ├── 08_diagnostics.py        judged@10, condensed nDCG, pool ceilings, re-rank depth
│   ├── 09_recalibrate.py        topic-held-out Platt and isotonic calibration
│   ├── 10_figures.py            every figure in this README and the report
│   └── common.py, load_data.py, evaluate.py     shared helpers
├── tests/                   acceptance checks for the produced artifacts
├── artifacts/               intermediate data, committed as evidence
│   ├── hyde_docs.jsonl          400 generated abstracts (50 topics × 8)
│   ├── candidates.jsonl         5,000 frozen (topic, document) candidates
│   └── d3_decisions.jsonl       5,000 raw d3 decisions with probabilities
├── runs/                    TREC-format run files, one per system
├── results/                 metrics, significance, calibration, diagnostics, figures/
├── report/                  the project report (PDF)
└── CHANGELOG.md             decisions and corrections made along the way
```

## Reproducing

**Environment.** Python 3.13, one GPU (developed on an RTX 5090, 32 GB), and a
[vLLM](https://github.com/vllm-project/vllm) server at `localhost:8000` that serves the
generator for stage 2 and d3 for stage 4, one model at a time.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
```

**Everything after stage 4 needs no GPU and no model.** The run files and decisions are
committed, so the evaluation can be re-run directly:

```bash
python scripts/07_fusion.py --runs S1_bm25.trec S3_hyde.trec --out H1_rrf_bm25_hyde.trec --depth 100
python scripts/07_fusion.py --runs S4_ce.trec S5_d3_noul.trec S6_d3_score.trec --out E1_rrf_s4_s5_s6.trec
python scripts/05_evaluate.py       # results/metrics.csv, results/significance.txt
python scripts/06_calibration.py    # results/calibration_metrics.json, results/calibration.png
python scripts/08_diagnostics.py    # results/diagnostics.txt
python scripts/09_recalibrate.py    # results/recalibration.json
python scripts/10_figures.py        # results/figures/*.png
```

The first run downloads CORD-19 through `ir_datasets`.

**Full pipeline from scratch.**

```bash
python scripts/01_download_index.py    # BM25 run + Contriever index        (GPU)
python scripts/02_generate.py          # HyDE abstracts                     (generator on vLLM)
python scripts/03_retrieve.py          # S2, S3, frozen candidates          (GPU)
python scripts/04_rerank_ce.py         # S4                                 (GPU or CPU)
python scripts/04_rerank_decider.py    # S5, S6                             (d3 on vLLM)
```

`03_retrieve.py` appends to `artifacts/candidates.jsonl`; move the committed file aside
before regenerating it. `04_rerank_decider.py` resumes from `artifacts/d3_decisions.jsonl`
and only requests decisions that are missing.

## Method in brief

| Stage | What happens | Model |
|---|---|---|
| Generation | For each topic, 8 hypothetical abstracts of 80–120 words at temperature 0.7 | Qwen3-family reasoning LLM, served locally with vLLM |
| Retrieval | Embed query and abstracts, average, search a flat inner-product index | `facebook/contriever` (768-d), FAISS |
| Re-ranking, baseline | Score each (topic, document) pair | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Re-ranking, ours | Ask d3 two questions about each pair: a yes/no relevance question, and a 0–2 grade | `d3:27b` ([Ollama library](https://ollama.com/library/d3), Apache 2.0) |
| Evaluation | nDCG@10, MAP, P@10, Recall@100, paired t-tests; ECE and Brier for calibration | `ranx`, scikit-learn |

d3 is a decision model: given a block of text and a question, it returns probabilities
over the options instead of generating an answer. S5 ranks by the probability of "yes";
S6 ranks by the expected grade, P(1) + 2·P(2). Each document needs one call, and a
decision depends only on the topic and the document, never on the other candidates.

## References

- Gao, Ma, Lin, Callan. *Precise Zero-Shot Dense Retrieval without Relevance Labels.* ACL 2023. [arXiv:2212.10496](https://arxiv.org/abs/2212.10496)
- Izacard et al. *Unsupervised Dense Information Retrieval with Contrastive Learning* (Contriever). TMLR 2022. [arXiv:2112.09118](https://arxiv.org/abs/2112.09118)
- Voorhees et al. *TREC-COVID: Constructing a Pandemic Information Retrieval Test Collection.* SIGIR Forum 2020. [arXiv:2005.04474](https://arxiv.org/abs/2005.04474)
- Thakur et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
- Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
- Sakai. *Alternatives to Bpref.* SIGIR 2007.
- Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- Platt. *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* 1999.
- d3 decision models, vLLM Semantic Router. <https://ollama.com/library/d3>
