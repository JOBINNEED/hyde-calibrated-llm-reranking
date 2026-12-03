"""Stage 10 -- Figures for the README and the report. CPU only.

Reads results already on disk (run 05, 07, 08 and 09 first) plus the qrels, and
writes PNGs to results/figures/:

  pipeline.png              the system at a glance
  ndcg_overview.png         nDCG@10 per system, standard and condensed
  per_topic_delta.png       per-topic nDCG@10 difference, S6 d3 score minus S1 BM25
  calibration.png           reliability before / after Platt scaling (topic-held-out)
  rerank_depth.png          S6 nDCG@10 against the number of candidates re-ranked
  pool_quality.png          relevant documents per topic in each candidate pool
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from common import log, load_config
from load_data import load_dataset
from evaluate import build_qrels, load_runs

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "results" / "figures"

# One palette for every figure. Colour carries a role, never a rank.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 200,
    "savefig.bbox": "tight", "legend.frameon": False, "legend.fontsize": 9,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    log(f"wrote results/figures/{name}")


def read_diagnostics():
    systems, pools, depth = {}, {}, []
    with open(RES / "diagnostics.csv", encoding="utf-8") as f:
        for r in csv.reader(f):
            if r[0] == "system":
                systems[r[1]] = {"ndcg": float(r[3]), "judged": float(r[4]), "condensed": float(r[5])}
            elif r[0] == "pool":
                pools[r[1]] = {"size": float(r[2]), "rel": float(r[3]), "g2": float(r[4]),
                               "judged": float(r[5]), "oracle": float(r[6])}
            elif r[0] == "depth":
                depth.append((int(r[2]), float(r[3])))
    return systems, pools, depth


# ------------------------------------------------------------------ pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.set_xlim(0, 120); ax.set_ylim(-3, 41); ax.axis("off")
    line = "#8c8c8c"

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    linewidth=1.4, edgecolor=color, facecolor=SURFACE))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.31, sub, ha="center", va="center", fontsize=7.6, color=MUTED, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=line, lw=1.2, shrinkA=0, shrinkB=0))

    y, h = 22, 12
    box(1, y, 19, h, "Topic", "50 TREC-COVID topics\nkeyword title + question", MUTED)
    box(25, y, 22, h, "1 · Generate (HyDE)", "LLM writes 8 hypothetical\nabstracts per topic", BLUE)
    box(52, y, 22, h, "2 · Retrieve", "Contriever: mean of query and\n8 passage vectors, FAISS", BLUE)
    box(79, y, 17, h, "Frozen pool", "top-100 per topic\n5,000 candidates", MUTED)
    box(101, y, 18, h, "4 · Evaluate", "nDCG@10, MAP, P@10\ncalibration (ECE, Brier)", MUTED)
    for x1, x2 in ((20.4, 24.6), (47.4, 51.6), (74.4, 78.6)):
        arrow(x1, y + h / 2, x2, y + h / 2)
    box(40, 2, 30, 12, "3a · Cross-encoder  (S4)", "ms-marco-MiniLM-L-6-v2\nsupervised baseline", ORANGE)
    box(75, 2, 34, 12, "3b · d3 decision model  (S5, S6)", "yes/no probability and graded 0–2\nrelevance, zero-shot", ORANGE)
    ax.plot([87.5, 87.5], [y - 0.4, 18], color=line, lw=1.2)
    ax.plot([55, 87.5], [18, 18], color=line, lw=1.2)
    arrow(55, 18, 55, 14.5); arrow(87.5, 18, 87.5, 14.5)
    for x in (55, 92):                       # both re-rankers feed the evaluation
        ax.plot([x, x], [1.6, -1.5], color=line, lw=1.2)
    ax.plot([55, 114], [-1.5, -1.5], color=line, lw=1.2); arrow(114, -1.5, 114, y - 0.4)
    ax.text(1, 40, "HyDE retrieval, then pointwise re-ranking of a frozen candidate pool",
            fontsize=12, fontweight="bold", va="top")
    save(fig, "pipeline.png")


# ------------------------------------------------------------------ overview
def fig_overview(systems):
    order = ["S2 Dense", "S3 HyDE", "S1 BM25", "H1 RRF(BM25,HyDE)", "S4 Cross-encoder",
             "S5 d3 noul", "S6 d3 score", "E1 RRF(S4,S5,S6)"]
    labels = {"S2 Dense": "S2  Contriever (query only)", "S3 HyDE": "S3  HyDE + Contriever", "S1 BM25": "S1  BM25",
              "H1 RRF(BM25,HyDE)": "H1  RRF(BM25, HyDE)", "S4 Cross-encoder": "S4  Cross-encoder re-rank",
              "S5 d3 noul": "S5  d3 yes/no re-rank", "S6 d3 score": "S6  d3 graded re-rank",
              "E1 RRF(S4,S5,S6)": "E1  RRF(S4, S5, S6)"}
    rerank = {"S4 Cross-encoder", "S5 d3 noul", "S6 d3 score", "E1 RRF(S4,S5,S6)"}
    order = [s for s in order if s in systems][::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, s in enumerate(order):
        v, c = systems[s]["ndcg"], systems[s]["condensed"]
        col = ORANGE if s in rerank else BLUE
        ax.barh(i, v, height=0.56, color=col, zorder=3)
        ax.plot([v, c], [i, i], color="#9a9a9a", lw=1.2, zorder=2)
        ax.plot(c, i, "o", ms=7, mfc=SURFACE, mec=INK, mew=1.4, zorder=4)
        ax.text(v - 0.012, i, f"{v:.3f}", ha="right", va="center", color="white", fontsize=9, fontweight="bold", zorder=5)
        ax.text(c + 0.018, i, f"{c:.3f}", ha="left", va="center", color=MUTED, fontsize=8.5)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([labels[s] for s in order], color=INK, fontsize=9.5)
    ax.set_xlim(0, 1.0); ax.set_xlabel("nDCG@10"); ax.xaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_title("d3 re-ranking lifts the HyDE pool from 0.445 to 0.760 nDCG@10")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="First-stage retrieval"), Patch(color=ORANGE, label="Re-ranked"),
                       Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK, mew=1.4, ms=7,
                              label="Condensed nDCG@10 (unjudged documents removed)")],
              loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=3, handlelength=1.2, columnspacing=1.6)
    save(fig, "ndcg_overview.png")


# ------------------------------------------------------------------ per topic
def fig_per_topic(qrels):
    from ranx import evaluate
    q = build_qrels(qrels)
    runs = load_runs([("S1", ROOT / "runs" / "S1_bm25.trec"), ("S6", ROOT / "runs" / "S6_d3_score.trec")])
    a = evaluate(q, runs["S1"], "ndcg@10", return_mean=False)
    b = evaluate(q, runs["S6"], "ndcg@10", return_mean=False)
    qids = list(runs["S6"].keys())
    pa = dict(zip(list(runs["S1"].keys()), a)); pb = dict(zip(qids, b))
    diffs = sorted(((pb[t] - pa[t], t) for t in qids), reverse=True)
    wins = sum(d > 0 for d, _ in diffs); losses = sum(d < 0 for d, _ in diffs)
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    xs = range(len(diffs))
    ax.bar(xs, [d for d, _ in diffs], width=0.72, color=[BLUE if d >= 0 else ORANGE for d, _ in diffs], zorder=3)
    ax.axhline(0, color="#8c8c8c", lw=0.9, zorder=4)
    ax.set_xticks(list(xs)); ax.set_xticklabels([t for _, t in diffs], fontsize=7, rotation=90)
    ax.set_xlim(-0.8, len(diffs) - 0.2)
    ax.set_xlabel("TREC-COVID topic, sorted by difference"); ax.set_ylabel("Δ nDCG@10")
    ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.set_title(f"S6 (d3 graded) against S1 (BM25), per topic: better on {wins}, worse on {losses}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="d3 re-rank better"), Patch(color=ORANGE, label="BM25 better")],
              loc="upper right")
    save(fig, "per_topic_delta.png")
    return wins, losses


# ------------------------------------------------------------------ calibration
def fig_calibration():
    data = json.loads((RES / "recalibration.json").read_text(encoding="utf-8"))["signals"]
    panels = [("S5 noul probability", "S5  d3 yes/no probability"), ("S6 expected score / 2", "S6  d3 expected grade ÷ 2")]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        d = data[key]["judged-only"]
        ax.plot([0, 1], [0, 1], ls="--", color="#9a9a9a", lw=1.1, zorder=2)
        for name, col, lab in (("raw", ORANGE, "Raw"), ("platt", BLUE, "Platt-scaled")):
            bins = d[name]["bins"]
            ax.plot([b["mean_pred"] for b in bins], [b["mean_obs"] for b in bins], "-o", color=col, lw=2, ms=6.5,
                    mec=SURFACE, mew=1.2, zorder=3, label=f"{lab}  (ECE {d[name]['ece']:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.set_aspect("equal"); ax.grid(True, zorder=0)
        ax.set_xlabel("Predicted probability of relevance"); ax.set_title(title, fontsize=10.5)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Observed fraction relevant")
    axes[0].text(0.03, 0.965, "perfect calibration on the dashed line", fontsize=8, color=MUTED, va="top")
    fig.suptitle("Raw d3 scores under-state relevance; Platt scaling fitted on other topics corrects it",
                 x=0.06, ha="left", fontsize=11, fontweight="bold", y=1.0)
    save(fig, "calibration.png")


# ------------------------------------------------------------------ depth
def fig_depth(depth):
    xs, ys = zip(*depth)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(xs, ys, "-o", color=BLUE, lw=2, ms=7, mec=SURFACE, mew=1.3, zorder=3)
    for x, y in depth:
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xlim(0, 108); ax.set_ylim(min(ys) - 0.06, max(ys) + 0.07)
    ax.set_xlabel("HyDE candidates re-ranked per topic (N)"); ax.set_ylabel("nDCG@10")
    ax.yaxis.grid(True, zorder=0)
    ax.set_title("S6 keeps improving as it re-ranks deeper")
    save(fig, "rerank_depth.png")


# ------------------------------------------------------------------ pools
def fig_pools(pools):
    order = [("HyDE top-100 (frozen candidate pool)", "HyDE top-100\n(pool used)"), ("BM25 top-100", "BM25 top-100"),
             ("RRF(BM25,HyDE) top-100", "RRF(BM25, HyDE)\ntop-100"), ("BM25 ∪ HyDE (not re-ranked here)", "BM25 ∪ HyDE\n(189 docs)")]
    order = [(k, l) for k, l in order if k in pools]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (k, _) in enumerate(order):
        v = pools[k]["rel"]
        ax.bar(i, v, width=0.56, color=BLUE, zorder=3)
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=9.5, fontweight="bold")
        ax.text(i, v / 2, f"ceiling\n{pools[k]['oracle']:.3f}", ha="center", va="center", color="white", fontsize=8.5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, l in order], color=INK)
    ax.set_ylabel("Relevant documents per topic"); ax.yaxis.grid(True, zorder=0); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(pools[k]["rel"] for k, _ in order) * 1.16)
    ax.set_title("What each candidate pool gives a re-ranker to work with")
    ax.text(0, -0.30, "ceiling = nDCG@10 of a perfect re-ranking of that pool", transform=ax.transAxes, fontsize=8, color=MUTED)
    save(fig, "pool_quality.png")


def main():
    cfg = load_config()
    _, _, qrels = load_dataset(cfg)
    systems, pools, depth = read_diagnostics()
    fig_pipeline()
    fig_overview(systems)
    fig_per_topic(qrels)
    fig_calibration()
    if depth:
        fig_depth(depth)
    fig_pools(pools)


if __name__ == "__main__":
    main()
