"""
First-pass matplotlib renderings of the two blog schematics.
These are meant to be tweaked — layout constants are at the top of each fn.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from pathlib import Path

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)

C = {"obs": "#f7f7f0", "fact": "#fdf6e3", "fact_edge": "#d4b85a",
     "scope": "#888", "query": "#eef4ff", "ok": "#2a7", "bad": "#c0392b",
     "swept": "#06c"}


# --------------------------------------------------------------- schematic A
def schematic_A(variant="oracle"):
    """facts + scopes + one query.  variant ∈ {oracle, misfiled, trivial}."""
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")

    # --- observations
    for i, x in enumerate((6, 14, 22)):
        _box(ax, x, 18, 6, 6, C["obs"], "#aaa")
        ax.text(x, 18, f"X$_{i+1}$", ha="center", va="center", fontsize=12)
    ax.text(14, 28, "observations", ha="center", fontsize=10, color="#666")

    # --- facts (variant-dependent placement)
    facts = _facts_for(variant)
    fy = 30
    for f in facts:
        fy -= 7
        _box(ax, 44, fy, 22, 5.5, C["fact"], C["fact_edge"])
        ax.text(35, fy + 1.0, f["label"], fontsize=10, ha="left")
        ax.text(35, fy - 1.4, f"scope {f['scope']}", fontsize=8,
                color=C["bad"] if f.get("dup") else C["scope"], ha="left")
        # scope arrow(s) to the X_i
        for j in f["touches"]:
            ax.annotate("", xy=(6 + 8 * (j - 1) + 3, 18),
                        xytext=(33, fy),
                        arrowprops=dict(arrowstyle="-", color="#ccc", lw=0.8))
    ax.text(44, 30, "the representation", ha="center",
            fontsize=10, color="#666")

    # --- query
    _box(ax, 78, 25, 30, 7, C["query"], "#9cb8e8")
    ax.text(78, 25, 'query: "tell me about {1,2}"',
            ha="center", va="center", fontsize=10)
    # what gets read
    y = 18
    chi = 0
    for f in facts:
        overlap = bool(set(f["touches"]) & {1, 2})
        mark = "✓" if overlap else "✗"
        col = C["ok"] if overlap and not f.get("dup") else (
              C["bad"] if overlap and f.get("dup") else "#bbb")
        ax.text(66, y, mark, color=col, fontsize=11)
        ax.text(70, y, f"{f['label']}  ({f['bits']} bit)",
                fontsize=9, color="#333" if overlap else "#bbb")
        if overlap:
            chi += f["bits"]
        y -= 4
    ax.text(78, 2, f"χ({{1,2}}) = {chi} bits   "
                   f"(H = 3, gap = {chi-3})",
            ha="center", fontsize=10,
            color=C["ok"] if chi == 3 else C["bad"])

    fig.tight_layout()
    p = OUT / f"schematic_A_{variant}.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig); print(f"  → {p}")
    return p


def _facts_for(variant):
    if variant == "oracle":
        return [
            {"label": "topic", "scope": "{1,2,3}", "touches": [1, 2, 3], "bits": 1},
            {"label": "which₁", "scope": "{1}", "touches": [1], "bits": 1},
            {"label": "which₂", "scope": "{2}", "touches": [2], "bits": 1},
            {"label": "which₃", "scope": "{3}", "touches": [3], "bits": 1},
        ]
    if variant == "misfiled":
        return [
            {"label": "topic", "scope": "{2,3}", "touches": [2, 3], "bits": 1,
             "dup": True},
            {"label": "X₁ (=topic+which₁)", "scope": "{1}", "touches": [1],
             "bits": 2, "dup": True},
            {"label": "which₂", "scope": "{2}", "touches": [2], "bits": 1},
            {"label": "which₃", "scope": "{3}", "touches": [3], "bits": 1},
        ]
    if variant == "trivial":
        return [
            {"label": f"X{i} (raw)", "scope": f"{{{i}}}", "touches": [i],
             "bits": 2} for i in (1, 2, 3)
        ]
    raise ValueError(variant)


# --------------------------------------------------------------- schematic B
def schematic_B():
    fig, ax = plt.subplots(figsize=(10.5, 2.8))
    ax.set_xlim(0, 120); ax.set_ylim(0, 24); ax.axis("off")

    steps = [
        ("text\n\"once upon\n a time…\"", False),
        ("small LM", False),
        ("residual\n@ last pos", False),
        ("decompose\n(SAE/PCA/…)\n→ K features", False),
        ("binarize @ r\nON = top-r%", True),
        ("MI-tag\nscope={i:MIᵢ>τ}", False),
        ("keep top-M\nby ΣMI", True),
        ("(fact, scope)\nlist  →  χ", False),
    ]
    x = 6
    for label, swept in steps:
        w = 13
        ec = C["swept"] if swept else "#aaa"
        lw = 2.0 if swept else 1.0
        _box(ax, x, 12, w, 14, "#fff", ec, lw=lw)
        ax.text(x, 12, label, ha="center", va="center", fontsize=8.5)
        if swept:
            ax.text(x, 3, "◄ sweep", fontsize=8, color=C["swept"],
                    ha="center")
        if x > 6:
            ax.annotate("", xy=(x - w / 2, 12), xytext=(x - w / 2 - 2, 12),
                        arrowprops=dict(arrowstyle="->", color="#888"))
        x += w + 2
    ax.text(60, 22.5, "report: min over r of aggregate Δχ",
            ha="center", fontsize=9, style="italic", color="#555")

    fig.tight_layout()
    p = OUT / "schematic_B_pipeline.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig); print(f"  → {p}")
    return p


# ------------------------------------------------------------------ helpers
def _box(ax, cx, cy, w, h, fc, ec, lw=1.2):
    ax.add_patch(mp.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=lw))


if __name__ == "__main__":
    print("[schematic A]")
    for v in ("oracle", "misfiled", "trivial"):
        schematic_A(v)
    print("[schematic B]")
    schematic_B()
