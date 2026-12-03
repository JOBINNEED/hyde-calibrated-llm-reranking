"""Stage 7 -- Reciprocal Rank Fusion of existing run files. CPU only, seconds.

    score(d) = sum over runs of 1 / (k + rank_of_d_in_that_run)

RRF uses ranks only, so runs with incomparable score scales (BM25 scores,
cosine similarities, probabilities) can be fused without normalisation. k is
fixed at 60, the value from Cormack et al. (2009). It is deliberately NOT tuned:
the only data to tune on would be the 50 test topics.

Two fusions are reported:

  H1  first-stage hybrid: BM25 + HyDE, top 100
      python 07_fusion.py --runs S1_bm25.trec S3_hyde.trec --out H1_rrf_bm25_hyde.trec --depth 100

  E1  re-ranker ensemble: cross-encoder + both d3 views, over the HyDE pool
      python 07_fusion.py --runs S4_ce.trec S5_d3_noul.trec S6_d3_score.trec --out E1_rrf_s4_s5_s6.trec
"""
import argparse
from pathlib import Path

from common import log, write_trec_6col
from evaluate import _parse_trec_scores

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Run file names inside runs/.")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-run weights.")
    ap.add_argument("--out", required=True, help="Output file name inside runs/.")
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--depth", type=int, default=1000, help="Max documents kept per topic.")
    a = ap.parse_args()
    weights = a.weights or [1.0] * len(a.runs)
    if len(weights) != len(a.runs):
        raise SystemExit("--weights must have one value per run")

    runs = [_parse_trec_scores(ROOT / "runs" / r) for r in a.runs]
    qids = sorted(set().union(*[set(r) for r in runs]), key=lambda x: int(x) if x.isdigit() else x)
    tag = Path(a.out).stem
    out = []
    for q in qids:
        fused = {}
        for r, w in zip(runs, weights):
            order = [d for d, _ in sorted(r.get(q, {}).items(), key=lambda kv: (-kv[1], kv[0]))]
            for i, d in enumerate(order, start=1):
                fused[d] = fused.get(d, 0.0) + w / (a.k + i)
        for i, d in enumerate(sorted(fused, key=lambda d: (-fused[d], d))[: a.depth], start=1):
            out.append((q, d, i, fused[d], tag))
    n = write_trec_6col(ROOT / "runs" / a.out, out)
    log(f"RRF(k={a.k}) of {a.runs} weights={weights} -> runs/{a.out} ({n} lines, {len(qids)} topics)")


if __name__ == "__main__":
    main()
