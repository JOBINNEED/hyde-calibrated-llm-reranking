"""Stage 8 -- Diagnostics that the headline metrics hide. CPU only.

Three questions, each of which changes how the results table must be read:

1. How much of each system's top-10 was ever judged?   (judged@10)
   TREC-COVID qrels come from pooling the runs submitted in 2020. A document no
   pooled system retrieved has no judgment, and every metric here counts it as
   NOT relevant. A system that surfaces many unjudged documents is therefore
   under-scored by an unknown amount. judged@10 says how exposed each system is.

2. What does each system score if unjudged documents are removed? (condensed nDCG@10)
   Sakai's condensed-list evaluation: drop unjudged documents from the ranking,
   then score. An optimistic counterpart to the standard (pessimistic) number.
   The truth lies between the two; a small gap means the result is robust.

3. What is the best any re-ranker could do with each candidate pool? (oracle nDCG@10)
   Sort the pool by the true grades. This is the ceiling a pool imposes.

Also: the union of the BM25 and HyDE pools, and S6 restricted to the top-N
candidates (how deep the re-ranker has to look).

Writes results/diagnostics.txt and results/diagnostics.csv.
"""
import csv
import math
from pathlib import Path

from common import log, load_config, load_jsonl
from load_data import load_dataset
from evaluate import build_qrels, load_runs, evaluate_system, _parse_trec_scores

ROOT = Path(__file__).resolve().parent.parent

SYSTEMS = [
    ("S1 BM25", "S1_bm25.trec"),
    ("S2 Dense", "S2_dense.trec"),
    ("S3 HyDE", "S3_hyde.trec"),
    ("H1 RRF(BM25,HyDE)", "H1_rrf_bm25_hyde.trec"),
    ("S4 Cross-encoder", "S4_ce.trec"),
    ("S4b CE (title + question)", "S4_ce_title_question.trec"),
    ("S4c CE (question only)", "S4_ce_question_only.trec"),
    ("S5 d3 noul", "S5_d3_noul.trec"),
    ("S6 d3 score", "S6_d3_score.trec"),
    ("E1 RRF(S4,S5,S6)", "E1_rrf_s4_s5_s6.trec"),
]

POOLS = [
    ("BM25 top-100", "run", "S1_bm25.trec"),
    ("HyDE top-100 (frozen candidate pool)", "run", "S3_hyde.trec"),
    ("RRF(BM25,HyDE) top-100", "run", "H1_rrf_bm25_hyde.trec"),
]


def ranked(scores):
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def oracle_ndcg(pool_docs, topic_qrels, k=10):
    best = sorted((max(topic_qrels.get(d, 0), 0) for d in pool_docs), reverse=True)[:k]
    ideal = sorted((max(g, 0) for g in topic_qrels.values()), reverse=True)[:k]
    denom = dcg(ideal)
    return dcg(best) / denom if denom > 0 else 0.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    cfg = load_config()
    _, _, qrels = load_dataset(cfg)
    qrels_run = build_qrels(qrels)
    runs_dir, art_dir, res_dir = ROOT / "runs", ROOT / "artifacts", ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    lines, rows = [], []

    lines.append("SYSTEMS  (nDCG@10 standard = unjudged counted as non-relevant; condensed = unjudged removed)")
    lines.append(f"{'system':30s}{'docs/topic':>11s}{'nDCG@10':>9s}{'judged@10':>11s}{'condensed':>11s}{'gap':>8s}")
    for sid, fname in SYSTEMS:
        path = runs_dir / fname
        if not path.exists():
            continue
        scores = _parse_trec_scores(path)
        std = float(evaluate_system(qrels_run, load_runs([(sid, path)])[sid], ["ndcg@10"]))
        j10 = mean(mean(1.0 if d in qrels.get(q, {}) else 0.0 for d in ranked(s)[:10]) for q, s in scores.items())
        cond_scores = {}
        for q, s in scores.items():
            kept = {d: v for d, v in s.items() if d in qrels.get(q, {})}
            cond_scores[q] = kept if kept else {"__none__": 0.0}
        from ranx import Run
        cond = float(evaluate_system(qrels_run, Run.from_dict(cond_scores, name=sid + " cond"), ["ndcg@10"]))
        depth = mean(len(s) for s in scores.values())
        lines.append(f"{sid:30s}{depth:11.1f}{std:9.4f}{j10:11.3f}{cond:11.4f}{cond - std:8.4f}")
        rows.append(["system", sid, depth, std, j10, cond])

    lines.append("")
    lines.append("CANDIDATE POOLS  (rel = grade>=1, g2 = grade 2, per topic; oracle = best possible re-ranking)")
    lines.append(f"{'pool':38s}{'size':>7s}{'rel':>7s}{'g2':>7s}{'judged':>8s}{'oracle@10':>11s}{'topics<10 g2':>14s}")
    pools = {}
    for name, kind, fname in POOLS:
        path = (runs_dir if kind == "run" else art_dir) / fname
        if not path.exists():
            continue
        if kind == "run":
            pool = {q: set(ranked(s)[:100]) for q, s in _parse_trec_scores(path).items()}
        else:
            pool = {}
            for c in load_jsonl(path):
                pool.setdefault(str(c["qid"]), set()).add(str(c["docno"]))
        pools[name] = pool
        size = mean(len(p) for p in pool.values())
        rel = mean(sum(qrels.get(q, {}).get(d, 0) >= 1 for d in p) for q, p in pool.items())
        g2s = [sum(qrels.get(q, {}).get(d, 0) >= 2 for d in p) for q, p in pool.items()]
        jud = mean(mean(1.0 if d in qrels.get(q, {}) else 0.0 for d in p) for q, p in pool.items())
        orc = mean(oracle_ndcg(p, qrels.get(q, {})) for q, p in pool.items())
        lines.append(f"{name:38s}{size:7.1f}{rel:7.1f}{mean(g2s):7.1f}{jud:8.3f}{orc:11.4f}{sum(g < 10 for g in g2s):14d}")
        rows.append(["pool", name, size, rel, mean(g2s), jud, orc])

    a, b = pools.get("BM25 top-100"), pools.get("HyDE top-100 (frozen candidate pool)")
    if a and b:
        ov = mean(len(a[q] & b[q]) for q in a if q in b)
        union = {q: a[q] | b[q] for q in a if q in b}
        size = mean(len(p) for p in union.values())
        rel = mean(sum(qrels.get(q, {}).get(d, 0) >= 1 for d in p) for q, p in union.items())
        g2s = [sum(qrels.get(q, {}).get(d, 0) >= 2 for d in p) for q, p in union.items()]
        jud = mean(mean(1.0 if d in qrels.get(q, {}) else 0.0 for d in p) for q, p in union.items())
        orc = mean(oracle_ndcg(p, qrels.get(q, {})) for q, p in union.items())
        name = "BM25 ∪ HyDE (not re-ranked here)"
        lines.append(f"{name:38s}{size:7.1f}{rel:7.1f}{mean(g2s):7.1f}{jud:8.3f}{orc:11.4f}{sum(g < 10 for g in g2s):14d}")
        rows.append(["pool", name, size, rel, mean(g2s), jud, orc])
        lines.append("")
        lines.append(f"BM25 top-100 and HyDE top-100 share {ov:.1f} documents per topic on average.")

    # ---- how deep does the re-ranker have to look? S6 on the top-N HyDE candidates ----
    s6_path, cand_path = runs_dir / "S6_d3_score.trec", art_dir / "candidates.jsonl"
    if s6_path.exists() and cand_path.exists():
        from ranx import Run
        stage_a = {(str(c["qid"]), str(c["docno"])): int(c["stage_a_rank"]) for c in load_jsonl(cand_path)}
        s6 = _parse_trec_scores(s6_path)
        lines.append("")
        lines.append("RE-RANK DEPTH  (S6 d3 score applied to the top-N HyDE candidates only)")
        for depth in (10, 20, 30, 50, 75, 100):
            cut = {q: {d: v for d, v in s.items() if stage_a.get((q, d), 10 ** 6) <= depth} for q, s in s6.items()}
            val = float(evaluate_system(qrels_run, Run.from_dict(cut, name=f"S6@{depth}"), ["ndcg@10"]))
            lines.append(f"  N = {depth:3d}   nDCG@10 = {val:.4f}")
            rows.append(["depth", "S6 d3 score", depth, val])

    text = "\n".join(lines)
    print(text)
    (res_dir / "diagnostics.txt").write_text(text + "\n", encoding="utf-8")
    with open(res_dir / "diagnostics.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    log("wrote results/diagnostics.txt and results/diagnostics.csv")


if __name__ == "__main__":
    main()
