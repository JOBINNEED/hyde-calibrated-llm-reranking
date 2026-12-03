"""Stage 9 -- Post-hoc calibration of the decision-model scores. CPU only.

06_calibration.py MEASURES how far the raw d3 outputs are from observed
relevance frequencies (ECE, Brier). This script FIXES that with the two
standard post-hoc calibrators and reports how much of the error goes away:

  Platt scaling        one logistic regression on logit(p): 2 parameters
  Isotonic regression  a monotone step function: non-parametric

The calibrators are fitted on some topics and scored on OTHER topics (5-fold
cross-validation over topics, seed from config). No topic's labels are ever
used to calibrate that topic's own scores, so the reported numbers are what a
new topic would see. Splitting by topic rather than by row matters: rows of one
topic are correlated, and a row-level split would leak.

Both calibrators are monotone, so within a topic they do NOT change the
ranking: nDCG / MAP are untouched. What changes is whether "0.8" means 80%.

Label conventions (same two as 06_calibration.py, see CHANGELOG OI-06):
  judged-only   only candidates with a qrels entry; optimistic, pooling-biased
  all (unj=0)   every candidate, unjudged counted non-relevant; pessimistic

Writes results/recalibration.json (ECE, Brier and reliability-diagram bins).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from common import log, load_config, load_jsonl, dump_json
from load_data import load_dataset

ROOT = Path(__file__).resolve().parent.parent


def ece(p, y, n_bins=10):
    """Expected Calibration Error, equal-width bins; same binning as 06_calibration.py."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.sum():
            total += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability(p, y, n_bins=10):
    """Per-bin (mean predicted, observed frequency, count) for a reliability diagram."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.sum():
            out.append({"mean_pred": round(float(p[m].mean()), 4),
                        "mean_obs": round(float(y[m].mean()), 4), "count": int(m.sum())})
    return out


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def cross_validated(x, y, topic, folds):
    out = {"raw": x.copy(), "platt": np.zeros_like(x), "isotonic": np.zeros_like(x)}
    for held_out in folds:
        te = np.isin(topic, held_out)
        tr = ~te
        lr = LogisticRegression(C=1e6).fit(logit(x[tr]).reshape(-1, 1), y[tr])
        out["platt"][te] = lr.predict_proba(logit(x[te]).reshape(-1, 1))[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x[tr], y[tr])
        out["isotonic"][te] = iso.predict(x[te])
    return {k: {"ece": round(ece(v, y), 4), "brier": round(float(np.mean((v - y) ** 2)), 4),
                "bins": reliability(v, y)}
            for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="artifacts/d3_decisions.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    cfg = load_config()
    _, _, qrels = load_dataset(cfg)
    recs = load_jsonl(ROOT / a.raw)

    signals = {
        "S5 noul probability": lambda r: float(r["probability"]),
        "S6 expected score / 2": lambda r: min(max(float(r["score"]) / 2.0, 0.0), 1.0),
        "S6 P(grade>=1) = P(1)+P(2)": lambda r: min(max(
            float(r["score_probabilities"].get("1", 0.0)) + float(r["score_probabilities"].get("2", 0.0)), 0.0), 1.0),
    }
    topics = sorted({str(r["qid"]) for r in recs}, key=lambda t: int(t) if t.isdigit() else t)
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    folds = np.array_split(np.array(topics)[rng.permutation(len(topics))], a.folds)

    result = {"raw_file": a.raw, "n_folds": a.folds, "split": "by topic", "signals": {}}
    print(f"{'signal':30s}{'labels':14s}{'n':>6s}{'base':>7s} | {'raw ECE':>8s}{'Platt':>8s}{'isotonic':>9s} |"
          f"{'raw Brier':>10s}{'Platt':>8s}{'isotonic':>9s}")
    for name, fn in signals.items():
        result["signals"][name] = {}
        for label_name, keep in (("judged-only", lambda r: str(r["docid"]) in qrels.get(str(r["qid"]), {})),
                                 ("all (unj=0)", lambda r: True)):
            rows = [r for r in recs if keep(r)]
            x = np.array([fn(r) for r in rows], dtype=float)
            y = np.array([1.0 if qrels.get(str(r["qid"]), {}).get(str(r["docid"]), 0) >= 1 else 0.0 for r in rows])
            t = np.array([str(r["qid"]) for r in rows])
            res = cross_validated(x, y, t, folds)
            res["n"] = len(rows)
            res["base_rate"] = round(float(y.mean()), 4)
            result["signals"][name][label_name] = res
            print(f"{name:30s}{label_name:14s}{len(rows):6d}{y.mean():7.3f} | "
                  f"{res['raw']['ece']:8.4f}{res['platt']['ece']:8.4f}{res['isotonic']['ece']:9.4f} |"
                  f"{res['raw']['brier']:10.4f}{res['platt']['brier']:8.4f}{res['isotonic']['brier']:9.4f}")
    dump_json(ROOT / "results" / "recalibration.json", result)
    log("wrote results/recalibration.json")


if __name__ == "__main__":
    main()
