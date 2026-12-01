"""
Standalone figure generation for the Elementary Condensation blog post.

All data lives in blog_data.json so the plotting can iterate fast without
re-running experiments.  Each figure is one function; call `make_all()` to
regenerate everything into ./figs/.

Usage:
    python blog_figures.py            # regenerate all
    python blog_figures.py chi_vs_rate tag_hist   # just those
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
D = json.loads((HERE / "blog_data.json").read_text())
C = D["colors"]
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 140,
})


# ---------------------------------------------------------------- fig: χ vs rate
def fig_chi_vs_rate(panels=("toy", "tinystories", "gpt2_ts", "gpt2_induction")):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6))
    if n == 1:
        axes = [axes]
    titles = {"toy": "ground-truth toy",
              "tinystories": "TinyStories (small LM)",
              "gpt2_ts": "GPT-2 on TinyStories",
              "gpt2": "GPT-2 on OpenWebText"}
    for ax, key in zip(axes, panels):
        d = D["chi_vs_rate"][key]
        rs = np.array(d["rates"], float)
        for m in ("sae", "pca", "rand"):
            y = np.array(d[m])
            ax.plot(rs, y, "-", color=C[m], lw=2,
                    label={"sae": "SAE", "pca": "PCA", "rand": "random"}[m])
            i = int(np.argmin(y))
            ax.plot(rs[i], y[i], "o", color=C[m], ms=7,
                    mec="white", mew=1.2, zorder=5)
        if "oracle" in d:
            ax.axhline(d["oracle"], color=C["oracle"], ls="--", lw=1.4,
                       label=f"oracle ({d['oracle']:.2f})")
        if "true_rate" in d:
            ax.axvline(d["true_rate"], color="#aaa", ls=":", lw=1)
            ax.text(d["true_rate"], ax.get_ylim()[1], " true rate",
                    fontsize=9, color="#888", va="top")
        ax.axhline(0, color="#888", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_xlabel("ON-rate r")
        ax.set_title(titles.get(key, key))
    axes[0].set_ylabel(r"aggregate $\Delta\chi$ (bits)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("score vs discretization rate — minimum dot per method",
                 y=1.03, fontsize=12)
    fig.tight_layout()
    return _save(fig, "chi_vs_rate")


# ---------------------------------------------------------- fig: tag-size hist
def fig_tag_hist():
    d = D["tag_size_hist"]
    sz = np.array(d["sizes"])
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for m in ("sae", "pca", "rand"):
        ax.plot(sz, d[m], "-o", color=C[m], lw=2, ms=5,
                label={"sae": "SAE", "pca": "PCA", "rand": "random"}[m])
    ax.set_xlabel("tag size  (= how many positions the feature is about)")
    ax.set_ylabel("# features")
    ax.set_xticks(sz)
    ax.legend(frameon=False)
    ax.set_title("where each method's features land in the lattice "
                 "(TinyStories)")
    fig.tight_layout()
    return _save(fig, "tag_hist")


# ----------------------------------------------------------- fig: toy recovery
def fig_toy_recovery():
    d = D["toy_recovery"]
    x = np.arange(len(d["scopes"]))
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    w = 0.26
    for i, (m, lbl) in enumerate([("sae_l1", "SAE-L1"), ("pca", "PCA"),
                                   ("random", "random")]):
        ax.bar(x + (i - 1) * w, d[m], w,
               color=C["sae" if m == "sae_l1" else m.replace("random", "rand")],
               label=lbl)
    ax.axhline(1.0, color="#2a2", ls="--", lw=1, label="perfect")
    ax.set_xticks(x)
    ax.set_xticklabels(d["scopes"], fontsize=9)
    ax.set_ylabel("max |corr| with true factor")
    ax.set_title("ground-truth toy: which method recovers the 7 factors?")
    ax.legend(frameon=False, ncol=4, fontsize=9)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    return _save(fig, "toy_recovery")


# ---------------------------------------------------- fig: topic-model scores
def fig_topic_scores():
    d = D["topic_model_scores"]
    x = np.arange(len(d["subsets"]))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for m, lbl, ls in [("oracle", "oracle", "-"),
                        ("misfiled", "misfiled (scope={2,3})", "--"),
                        ("trivial", "trivial", ":")]:
        gap = np.array(d[m]) - np.array(d["H_XA"])
        ax.plot(x, gap, ls, marker="o", lw=2,
                color=C.get(m, "#d68910"), label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(d["subsets"], fontsize=9)
    ax.set_ylabel("extra bits read (χ − H)")
    ax.set_title("the three-token toy: cost of each filing")
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, "topic_scores")


# -------------------------------------------------------------- fig: autointerp
def fig_autointerp():
    d = D["autointerp"]
    methods = ["sae", "pca", "ica", "rand"]
    acc = [d[m]["mean_bal_acc"] for m in methods]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bars = ax.bar(methods, acc, color=[C[m] for m in methods])
    ax.axhline(0.5, color="#888", ls="--", lw=1)
    ax.text(3.4, 0.505, "chance", fontsize=9, color="#888")
    ax.set_ylabel("mean balanced accuracy")
    ax.set_ylim(0.4, 0.75)
    ax.set_title("can an LLM explain the top-8 features?")
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    fig.tight_layout()
    return _save(fig, "autointerp")


# --------------------------------------------------------------------- helpers
def _save(fig, name):
    p = OUT / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {p}")
    return p


FIGS = {
    "chi_vs_rate": fig_chi_vs_rate,
    "tag_hist": fig_tag_hist,
    "toy_recovery": fig_toy_recovery,
    "topic_scores": fig_topic_scores,
    "autointerp": fig_autointerp,
}


def make_all(which=None):
    for name, fn in FIGS.items():
        if which and name not in which:
            continue
        print(f"[{name}]")
        fn()


if __name__ == "__main__":
    make_all(sys.argv[1:] or None)
