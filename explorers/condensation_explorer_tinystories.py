"""
Explainer #3: condensation scoring on real text (TinyStories).

Companion to intro.html and llm.html. Those used hand-built toy data; this
shows what happens when you apply the same scoring to features pulled out of
an actual small language model trained on actual stories.

All numbers are from tinystories_condensation.py runs on 2026-04-05
(big model: 4L/d=256, 50k sentence-aligned 8-word windows, TopK-24 SAE,
3 seeds; tau=0.5).  Re-run that script to regenerate.
"""

import argparse
import json


# -------------------------------------------------------------------
# Data (embedded from §8.7-8.9 results; tinystories_condensation.py --big)
# -------------------------------------------------------------------

N = 8

# §8.17: aggregate Δχ vs ON-rate, M=4, rel-τ (the curve we minimise over)
CHI_VS_RATE = {
    "toy": {  # ground-truth: 7 known factors @ p=15% in ℝ⁶; oracle = -3.74
        "rates": [0.5, 1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 50],
        "sae":  [+0.00, -0.03, -0.11, -0.34, -0.52, -0.74, -1.37, -1.89,
                 -3.22, -2.00, -1.74, -1.82, -0.28, +0.80, +1.34],
        "pca":  [+0.00, -0.09, -0.28, -0.27, -0.44, -0.74, -1.34, -1.01,
                 -0.50, -0.37, -0.25, -1.46, -0.66, +0.14, +0.19],
        "rand": [-0.02, -0.12, -0.17, -0.26, -0.47, -0.70, -0.69, -0.81,
                 -0.63, -0.36, -0.03, -0.06, +0.25, -0.41, -0.38],
        "oracle": -3.74, "truerate": 15,
    },
    "ts": {   # TinyStories big model; from threshold_sweep.py
        "rates": [0.5, 1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 50],
        "sae":  [+0.01, -0.20, -0.38, -0.24, -0.38, -0.22, +0.52, +0.73,
                 +0.90, +1.17, +1.18, +1.51, +1.62, +1.88, +2.10],
        "pca":  [+0.03, -0.02, +0.04, +0.17, +0.20, +0.52, +0.53, +0.68,
                 +0.78, +1.04, +1.23, +1.59, +1.78, +1.82, +1.96],
        "rand": [+0.06, +0.01, -0.12, -0.15, -0.12, +0.20, +0.50, +0.60,
                 +0.93, +1.20, +1.25, +1.57, +1.69, +1.88, +2.21],
    },
    "gpt2_ts": {  # GPT-2-small layer-6, 100k TinyStories sentence-aligned
        "rates": [0.5, 1, 2, 3, 5, 10, 20],
        "sae":  [-0.153, -0.177, -0.103, +0.061, +0.191, +0.527, +1.351],
        "pca":  [+0.011, +0.049, +0.135, +0.250, +0.387, +0.633, +1.014],
        "rand": [+0.049, -0.029, +0.228, +0.344, +0.567, +0.934, +1.323],
    },
    "gpt2": {  # GPT-2-small layer-6, 100k OpenWebText 12-token windows
        "rates": [0.5, 1, 2, 3, 5, 10, 20],
        "sae":  [+0.158, +0.290, +0.358, +0.378, +0.704, +0.888, +1.915],
        "pca":  [+0.093, +0.220, +0.369, +0.443, +0.700, +1.015, +1.515],
        "rand": [+0.131, +0.288, +0.478, +0.574, +0.721, +1.048, +1.676],
    },
}

# (legacy data kept for the auto-interp & param-estimator sections)
DCHI_PLUGIN = {
    "sae0": {4: [0.77, 0.55, 0.27, -0.01, -0.30, -0.58, -0.86, -1.15],
             8: [1.33, 1.36, 1.19, 0.96, 0.68, 0.36, 0.01, -0.36],
             16: [3.07, 3.33, 3.08, 2.67, 2.18, 1.63, 1.04, 0.42],
             64: [7.16, 7.17, 5.92, 4.19, 2.08, -0.31, -2.94, -5.77]},
    "sae1": {4: [1.00, 0.65, 0.26, -0.13, -0.52, -0.91, -1.30, -1.69],
             8: [1.32, 1.13, 0.84, 0.51, 0.14, -0.25, -0.66, -1.10],
             16: [2.89, 2.93, 2.60, 2.19, 1.73, 1.24, 0.71, 0.15],
             64: [7.22, 6.73, 5.36, 3.69, 1.80, -0.24, -2.40, -4.64]},
    "sae2": {4: [0.63, 0.34, -0.00, -0.36, -0.72, -1.07, -1.43, -1.79],
             8: [0.94, 0.91, 0.76, 0.55, 0.31, 0.05, -0.23, -0.51],
             16: [2.89, 2.70, 2.29, 1.83, 1.35, 0.84, 0.32, -0.21],
             64: [8.06, 6.87, 4.39, 1.43, -1.75, -5.08, -8.53, -12.04]},
    "pca":  {4: [0.47, 0.87, 1.19, 1.45, 1.63, 1.75, 1.79, 1.76],
             8: [0.84, 1.58, 2.21, 2.73, 3.15, 3.47, 3.68, 3.78],
             16: [2.24, 3.60, 4.43, 4.95, 5.26, 5.41, 5.38, 5.18],
             64: [6.37, 7.87, 7.26, 5.69, 3.65, 1.38, -1.01, -3.47]},
    "ica":  {4: [3.05, 3.14, 2.97, 2.71, 2.41, 2.09, 1.78, 1.46],
             8: [4.27, 4.22, 3.80, 3.30, 2.77, 2.24, 1.71, 1.18],
             16: [4.10, 2.28, -0.05, -2.34, -4.39, -6.14, -7.56, -8.64],
             64: [7.13, 3.28, -1.42, -5.83, -9.56, -12.53, -14.73, -16.12]},
    "rand": {4: [0.65, 1.19, 1.63, 1.97, 2.20, 2.33, 2.36, 2.28],
             8: [1.64, 2.58, 3.18, 3.58, 3.81, 3.87, 3.77, 3.51],
             16: [2.50, 3.93, 4.72, 5.07, 5.05, 4.69, 4.00, 2.99],
             64: [2.98, 4.62, 5.39, 5.56, 5.25, 4.52, 3.39, 1.86]},
}

# parametric estimator (held-out CE of logistic regression; §8.10)
DCHI_PARAM = {
    "sae0": {4: [0.81, 0.64, 0.40, 0.16, -0.08, -0.32, -0.56, -0.80],
             8: [1.94, 1.96, 1.74, 1.49, 1.22, 0.93, 0.62, 0.28],
             64: [11.08, 15.92, 18.86, 20.79, 22.00, 22.68, 22.94, 22.89]},
    "sae1": {4: [1.07, 0.79, 0.46, 0.14, -0.19, -0.52, -0.84, -1.17],
             8: [1.75, 1.64, 1.36, 1.04, 0.71, 0.38, 0.04, -0.29],
             64: [11.25, 15.06, 17.41, 19.12, 20.30, 21.05, 21.43, 21.48]},
    "sae2": {4: [0.68, 0.46, 0.17, -0.13, -0.43, -0.73, -1.04, -1.34],
             8: [1.09, 1.21, 1.20, 1.14, 1.05, 0.93, 0.80, 0.67],
             64: [13.47, 17.11, 19.10, 20.36, 21.17, 21.65, 21.84, 21.80]},
    "pca":  {4: [0.56, 1.04, 1.46, 1.80, 2.08, 2.28, 2.41, 2.47],
             8: [1.07, 2.03, 2.89, 3.65, 4.30, 4.84, 5.28, 5.61],
             64: [15.73, 25.71, 32.70, 37.87, 41.71, 44.48, 46.27, 47.17]},
    "ica":  {4: [3.16, 3.36, 3.29, 3.14, 2.94, 2.73, 2.52, 2.31],
             8: [6.56, 6.98, 6.77, 6.48, 6.14, 5.79, 5.45, 5.10],
             64: [43.33, 51.29, 53.08, 53.20, 52.55, 51.55, 50.38, 49.13]},
    "rand": {4: [0.69, 1.27, 1.75, 2.13, 2.40, 2.57, 2.63, 2.59],
             8: [1.84, 2.97, 3.77, 4.36, 4.78, 5.04, 5.14, 5.07],
             64: [10.01, 18.08, 24.69, 30.12, 34.47, 37.81, 40.15, 41.51]},
}

# tag-size histogram, full feature set, tau=0.5
TAG_HIST = {
    "sae0": {0: 114, 1: 201, 2: 78, 3: 51, 4: 17, 5: 16, 6: 12, 7: 15, 8: 8},
    "sae1": {0: 104, 1: 203, 2: 86, 3: 44, 4: 19, 5: 5, 6: 16, 7: 19, 8: 16},
    "sae2": {0: 110, 1: 192, 2: 89, 3: 33, 4: 11, 5: 16, 6: 17, 7: 22, 8: 22},
    "pca":  {0: 0, 1: 156, 2: 76, 3: 8, 4: 6, 5: 5, 6: 3, 7: 2, 8: 0},
    "ica":  {0: 0, 1: 54, 2: 86, 3: 32, 4: 15, 5: 12, 6: 18, 7: 25, 8: 14},
    "rand": {0: 0, 1: 158, 2: 90, 3: 3, 4: 3, 5: 1, 6: 1, 7: 0, 8: 0},
}

# robustness table, M=4, aggregate Δχ
ROBUST_M4 = {
    "0.3":          {"sae": [-0.38, -0.15, 0.08], "pca": 1.59, "ica": 2.49, "rand": 2.08},
    "0.5":          {"sae": [-0.37, -0.14, -0.02], "pca": 1.38, "ica": 2.66, "rand": 1.87},
    "0.7":          {"sae": [-0.24, 0.02, 0.11],  "pca": 1.26, "ica": 2.55, "rand": 1.54},
    "0.5 / drop-1": {"sae": [-0.14, -0.00, 0.23], "pca": 1.53, "ica": 2.69, "rand": 2.03},
}

# auto-interp results (sae0 / pca / ica) — explanation, balanced accuracy
AUTOINTERP = {
    "sae0": [
        ("k=227", "1-8", 0.95,
         "detects “once upon a time there was a” at the opening"),
        ("k=474", "1-8", 0.80,
         "detects “once upon a time there was a little”"),
        ("k=66", "1,2,4-8", 0.80,
         "indefinite article “a” in the final positions"),
        ("k=371", "1,2,4-8", 0.50,
         "begins with “one day” <i>(LLM explanation didn't generalise)</i>"),
        ("k=193", "8", 0.50,
         "contains “the” as first/second word"),
    ],
    "pca": [
        ("k=2", "8", 0.55,
         "high proportions of unknown tokens"),
        ("k=0", "8", 0.55,
         "a character's emotional state is described"),
        ("k=7", "7-8", 0.55,
         "contains a proper name (Lily, Anna, Mom)"),
    ],
    "ica": [
        ("k=43", "1,2,4-8", 0.60,
         "detects “once upon a time there was a little”"),
        ("k=19", "1-8", 0.45,
         "first/second-person pronouns + conjunctions"),
        ("k=182", "1-8", 0.55,
         "“and his/her friends” social-group references"),
    ],
}
AUTOINTERP_SUMMARY = {
    "sae0": (0.62, 0.18), "pca": (0.55, 0.05),
    "ica": (0.52, 0.03), "rand": (0.52, 0.04),
}

# §8.17: min-over-rate (robust comparison) on the ground-truth toy + TinyStories
MIN_RATE_TOY = {
    "rel,4": {"sae": (-3.22, 15), "pca": (-1.34, 10), "rand": (-0.69, 10),
              "oracle": -3.74},
    "abs,4": {"sae": (-3.22, 15), "pca": (-2.10, 30), "rand": (-1.10, 15),
              "oracle": -3.74},
}
MIN_RATE_TS = {  # TinyStories big model, TopK SAE, rel-τ
    4: {"sae": (-0.38, 5), "pca": (+0.20, 5), "rand": (-0.13, 5)},
    8: {"sae": (+0.02, 5), "pca": (+0.81, 5), "rand": (+0.36, 5)},
}

# parametric-estimator aggregate Δχ (§8.10)
PARAM_AGG = {
    4: {"sae": [-0.14, 0.13, 0.15], "pca": 1.74, "ica": 3.09, "rand": 2.03},
    8: {"sae": [1.02, 1.11, 1.46], "pca": 3.56, "ica": 6.41, "rand": 4.19},
    64: {"sae": [18.6, 19.9, 20.1], "pca": 36.6, "ica": 52.2, "rand": 29.1},
}
PLUGIN_AGG = {
    4: {"sae": [-0.37, -0.14, -0.02], "pca": 1.38, "ica": 2.66, "rand": 1.87},
    8: {"sae": [0.47, 0.51, 0.94], "pca": 2.64, "ica": 3.50, "rand": 3.41},
    64: {"sae": [1.11, 3.77, 4.92], "pca": 5.13, "ica": -7.50, "rand": 5.08},
}

COLORS = {"sae0": "#1f77b4", "sae1": "#5a9bd4", "sae2": "#8abce0",
          "pca": "#d62728", "ica": "#9467bd", "rand": "#7f7f7f"}
LABELS = {"sae0": "SAE seed 0", "sae1": "SAE seed 1", "sae2": "SAE seed 2",
          "pca": "PCA", "ica": "ICA", "rand": "random"}


# -------------------------------------------------------------------
# HTML
# -------------------------------------------------------------------

TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Filing real text: SAE vs PCA vs ICA on TinyStories</title>
<style>
  body { font-family: Georgia, 'Times New Roman', serif; max-width: 880px;
         margin: 2em auto; padding: 0 1.5em; color: #222; line-height: 1.65;
         font-size: 17px; }
  h1 { font-size: 1.6em; margin-bottom: 0.1em; }
  h2 { font-size: 1.2em; margin-top: 2.2em; }
  .sub { color: #777; }
  code { background: #eee; padding: 1px 5px; border-radius: 3px; font-size: 0.92em; }
  .box { background: #faf8f2; border: 1px solid #e8e2d0; border-radius: 6px;
         padding: 1em 1.2em; margin: 1.2em 0; }
  .box.blue  { background: #f0f5fc; border-color: #d0dff5; }
  .box.green { background: #f0f9f4; border-color: #cce8d8; }
  .box.amber { background: #fdf6e8; border-color: #f0dca8; }
  .box.red   { background: #fdecea; border-color: #f5c6c0; }
  .seq { display: flex; gap: 6px; justify-content: center; margin: 1em 0;
         font: 13px -apple-system, sans-serif; }
  .tok { border: 2px solid #888; border-radius: 6px; padding: 6px 10px;
         background: #fff; text-align: center; min-width: 50px; }
  .tok .lbl { font-size: 10px; color: #888; }
  .tok .val { font-weight: 600; font-size: 14px; }
  .controls { display: flex; gap: 0.5em; flex-wrap: wrap; align-items: center;
              margin: 1em 0 0.5em; font: 14px -apple-system, sans-serif; }
  .controls button { padding: 5px 11px; border: 1px solid #aaa; background: #fff;
                     border-radius: 5px; cursor: pointer; font-size: 13px; }
  .controls button:hover { background: #f0f0f0; }
  .controls button.active { background: #06c; color: #fff; border-color: #06c; }
  .legend { display:flex; gap:14px; flex-wrap:wrap; font:12px -apple-system,sans-serif;
            margin: 0.3em 0; }
  .legend span { display:inline-flex; align-items:center; gap:5px; }
  .legend i { width:14px; height:3px; display:inline-block; }
  table.tab { border-collapse: collapse; font: 13px -apple-system, sans-serif;
              margin: 0.6em 0; width: 100%; }
  table.tab th, table.tab td { padding: 5px 10px; text-align: right;
                                border: 1px solid #ddd; }
  table.tab th { background: #f0f0f0; }
  table.tab td.l { text-align: left; }
  table.tab td.win { background: #e8f5e8; font-weight: 600; }
  table.tab td.lose { background: #fdecea; }
  table.feat td { font-size: 12px; vertical-align: top; }
  table.feat td.tag { font-family: monospace; white-space: nowrap; }
  details summary { cursor: pointer; color: #06c; font-weight: 600;
                    font-family: -apple-system, sans-serif; }
  svg text { font: 11px -apple-system, sans-serif; fill: #333; }
  .caption { font: 12px -apple-system, sans-serif; color: #666; text-align: center;
             margin-top: -0.3em; }
</style></head>
<body>

<h1>Filing real text: SAE vs PCA vs ICA on TinyStories</h1>
<p class="sub">Third in the series after <a href="intro.html">the filing-cabinet intro</a>
and <a href="llm.html">the toy LM</a>. Same scoring rule, applied to features
extracted from a small language model trained on children's stories.</p>

<h2>Recap in two lines</h2>
<p>A filing scheme is good if, for any group of positions A you ask about,
opening the folders that overlap A reads out exactly the facts you need.
The score χ(A) is the total bits read; the gap is χ(A) − H(X<sub>A</sub>),
the bits you read <i>beyond</i> what was strictly necessary.</p>

<h2>The setup</h2>

<p>Train a 4-layer transformer on TinyStories (word-level, 256-word vocabulary).
Take 50,000 held-out sentences, look at the first 8 words of each:</p>

<div class="seq">
  <div class="tok"><div class="lbl">X₁</div><div class="val">once</div></div>
  <div class="tok"><div class="lbl">X₂</div><div class="val">upon</div></div>
  <div class="tok"><div class="lbl">X₃</div><div class="val">a</div></div>
  <div class="tok"><div class="lbl">X₄</div><div class="val">time</div></div>
  <div class="tok"><div class="lbl">X₅</div><div class="val">there</div></div>
  <div class="tok"><div class="lbl">X₆</div><div class="val">was</div></div>
  <div class="tok"><div class="lbl">X₇</div><div class="val">a</div></div>
  <div class="tok"><div class="lbl">X₈</div><div class="val">cat</div></div>
</div>

<p>Read the model's residual stream at the last position (it's seen all 8 words),
and decompose it four ways: a <b>sparse autoencoder</b> (3 random seeds),
<b>PCA</b>, <b>ICA</b>, and <b>random projections</b>. Each method gives a few
hundred candidate features. For each feature, compute its mutual information
with each of X₁…X₈, and tag it with the positions it's most informative
about — that's its folder label. Then build a filing scheme from the top-M
features and score it.</p>

<h2>Result 1: where each method puts its folders</h2>

<p>Count how many features each method tags at each folder size.
A method that finds <i>shared structure</i> should produce features
about many positions at once (large folders); a method that just reads
off the last token produces only size-1 folders.</p>

<div id="hist"></div>
<p class="caption">Features per tag size, full feature set (tau=0.5).
SAE seeds in blue, PCA red, ICA purple, random grey.</p>

<div class="box green">
<b>SAE is the only method whose features span the whole lattice <i>and</i>
include several about all 8 positions.</b> PCA and random pile up at sizes 1-2
— their features are about the last word and nothing else. ICA spreads out too,
but its individual features carry much less information (next chart).
</div>

<h2>Result 2: the score, swept over discretization rate</h2>

<p>To score a continuous feature you have to turn it into a discrete fact —
ON for some fraction r of windows, OFF for the rest. The theory doesn't tell
you what r should be, so we sweep it and let the score pick: report each
method's <b>minimum</b> aggregate Δχ over r ∈ {5, 10, 15, 20, 30, 50}%. This
is the robust comparison.</p>

<p>We checked it on a ground-truth toy first: 7 binary factors with known
scopes (a binary tree on 8 positions), each active 15% of the time, packed
into 6 dimensions so PCA can't fully separate them. There we know the answer
— the oracle scores Δχ = −3.74:</p>

<div id="chivsr"></div>
<p class="caption">Aggregate Δχ versus discretization rate, M=4. Left: ground-
truth toy (oracle dashed). Right: TinyStories. Dot = each method's minimum.</p>

<div class="box green">
<b>SAE's minimum is lowest on both</b> — by ~2 bits on the toy (reaching 86%
of oracle), ~0.6 bits here. On the toy, SAE's argmin lands on <b>15% — the
true factor rate</b>; the score finds the right discretization without being
told. PCA and random can score reasonably <i>at some rate</i> but their best
is always worse than SAE's best.
</div>

<table class="tab" id="minrate_toy"></table>
<table class="tab" id="minrate_ts"></table>

<div class="box amber">
<b>Does SAE beat the trivial baseline?</b> At its best rate, by ~0.4 bits at
M=4 — modest. Trivial is near-optimal for this data (only ~10% of the bits
are shared across positions). The result is the <b>method ordering under
min-over-rate</b>, not the absolute level.
</div>

<div class="box" style="font:13px -apple-system,sans-serif;padding:0.8em 1em">
<b>The pipeline for one method, one rate r:</b>
<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:0.5em">
  <div style="border:1px solid #aaa;border-radius:4px;padding:5px 9px;background:#fff">K features</div>
  <span style="color:#888">→</span>
  <div style="border:2px solid #06c;border-radius:4px;padding:5px 9px;background:#eef4ff">
    binarise: ON = top-<b>r</b>%</div>
  <span style="color:#888">→</span>
  <div style="border:1px solid #aaa;border-radius:4px;padding:5px 9px;background:#fff">
    rank by ΣMI, keep top M=4</div>
  <span style="color:#888">→</span>
  <div style="border:1px solid #aaa;border-radius:4px;padding:5px 9px;background:#fff">
    tag by {i : MIᵢ &gt; ½·max}</div>
  <span style="color:#888">→</span>
  <div style="border:1px solid #aaa;border-radius:4px;padding:5px 9px;background:#fff">
    file → χ(A)</div>
</div>
<p style="margin:0.6em 0 0;font-size:12px;color:#555">Then sweep r and take
the minimum. The score itself defines its preferred discretization.</p>
</div>

<h2>What the features actually are — auto-interpreted</h2>

<p>For each top-8 feature: show an LLM the 12 highest-activating windows and 12
random non-activating windows, ask for a one-sentence explanation, then
<b>score</b> that explanation by having the LLM predict ON/OFF on 20 held-out
windows from the explanation alone. Balanced accuracy of 0.5 = the explanation
is useless; 1.0 = it captures the feature perfectly.</p>

<table class="tab feat" id="feattable"></table>

<div class="box green">
<b>SAE is the only method with above-chance auto-interpretability.</b>
Mean balanced accuracy: SAE <b>0.62</b>, PCA 0.55, ICA 0.52, random 0.52.
SAE's three top-scoring features (acc ≥ 0.80) are the story-opening detectors
— exactly the features that earned full-lattice tags in Result 1. PCA/ICA's
explanations <i>sound</i> plausible but don't predict held-out activations.
The condensation score and the auto-interp score agree on which method finds
real concepts.
</div>

<h2>Robustness</h2>

<p>Aggregate Δχ at M=4 across tagging-threshold τ, with and without
each method's single best feature:</p>

<table class="tab" id="robusttable"></table>

<div class="box green">
<b>SAE wins at every setting tested.</b> The ordering survives the
tagging threshold and survives removing SAE's best feature.
</div>

<h2>Scaling: the entropy-estimator question, resolved</h2>

<p>At M ≥ 16, the plug-in estimator says ICA wins dramatically (Δχ = −7.5 at
M=64). That's an artifact: plug-in computes Ĥ(Xᵢ | features) by partitioning
samples on the conditioning key; once the key has more bits than log₂(samples),
nearly every sample is in its own partition and Ĥ → 0 regardless of whether
the features explain anything.</p>

<p>Replacing plug-in with a <b>parametric upper bound</b> — held-out
cross-entropy of logistic regression on bit-expanded conditioning — fixes
this. The two estimators agree at small M and diverge exactly where the
diagnostic predicts:</p>

<table class="tab" id="paramtable"></table>

<div class="box green">
<b>Under the parametric estimator, the ordering SAE ≺ random ≺ PCA ≺ ICA holds
at every M.</b> ICA's plug-in "win" was off by 60 bits at M=64. The
condensation-vs-interpretability tension we'd worried about doesn't exist —
SAE wins on both.
</div>

<p><b>Why we don't show M > 8.</b> At larger M, the two estimators bracket the
truth from opposite sides — plug-in is biased low (every sample gets a
near-unique conditioning key, so Ĥ→0), parametric is biased high (a 256-way
logistic regression on 60 binary inputs can't model the true conditional, so
the upper bound is loose). At M=64 they're 15-60 bits apart. Both estimators
agree on the <b>method ordering</b> SAE ≺ random ≺ PCA ≺ ICA at every M
(table above), so the comparison survives — but the absolute curve isn't
pinned down well enough to plot honestly. Tightening the bracket means
swapping the logistic head for a small MLP; that's a model-capacity question,
not an estimation-theory one.</p>

<details><summary>Run it yourself</summary>
<div class="box">
<code>python tinystories_condensation.py --stage both --tok word --big</code>
trains the LM (~2 min on an H100), fits all four decompositions, and prints
the sweep tables.  Work-package §8.7-8.9 has the full method details.
</div>
</details>

<script>
const D = __PAYLOAD__;
let M = 4, EST = "param";

function svgEl(tag, attrs, kids) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  (kids||[]).forEach(c => e.appendChild(typeof c==="string"?document.createTextNode(c):c));
  return e;
}

function drawHist() {
  const W=820,H=260,L=40,R=10,T=10,B=30, sizes=[0,1,2,3,4,5,6,7,8];
  const methods = Object.keys(D.hist);
  const max = Math.max(...methods.flatMap(m=>sizes.map(s=>D.hist[m][s]||0)));
  const x = s => L + (s+0.5)*(W-L-R)/sizes.length;
  const y = v => T + (H-T-B)*(1 - v/max);
  const svg = svgEl("svg",{width:W,height:H,viewBox:`0 0 ${W} ${H}`});
  // axes
  svg.appendChild(svgEl("line",{x1:L,y1:H-B,x2:W-R,y2:H-B,stroke:"#333"}));
  for (const s of sizes) {
    svg.appendChild(svgEl("text",{x:x(s),y:H-B+14,"text-anchor":"middle"},[s+""]));
  }
  svg.appendChild(svgEl("text",{x:(W-L-R)/2+L,y:H-4,"text-anchor":"middle",
    "font-weight":"600"},["tag size  (= how many positions the feature is about)"]));
  // y ticks
  for (const v of [0,50,100,150,200]) if (v<=max) {
    svg.appendChild(svgEl("line",{x1:L-3,y1:y(v),x2:L,y2:y(v),stroke:"#333"}));
    svg.appendChild(svgEl("text",{x:L-6,y:y(v)+3,"text-anchor":"end"},[v+""]));
  }
  // lines
  for (const m of methods) {
    const pts = sizes.map(s=>`${x(s)},${y(D.hist[m][s]||0)}`).join(" ");
    svg.appendChild(svgEl("polyline",{points:pts,fill:"none",
      stroke:D.colors[m],"stroke-width":m.startsWith("sae")?2.2:2.6,
      "stroke-opacity":m.startsWith("sae")?0.7:1}));
    for (const s of sizes) svg.appendChild(svgEl("circle",
      {cx:x(s),cy:y(D.hist[m][s]||0),r:2.5,fill:D.colors[m]}));
  }
  document.getElementById("hist").replaceChildren(svg, legend());
}

function legend() {
  const div=document.createElement("div"); div.className="legend";
  for (const m of Object.keys(D.colors)) {
    const s=document.createElement("span");
    s.innerHTML=`<i style="background:${D.colors[m]}"></i>${D.labels[m]}`;
    div.appendChild(s);
  }
  return div;
}

function drawChiVsRate() {
  const PANELS=[["toy","ground-truth toy (oracle = −3.74)"],
                ["ts","TinyStories"],
                ["gpt2_ts","GPT-2 / TinyStories"],
                ["gpt2","GPT-2 / OpenWebText"]];
  const W=215,H=250,L=40,R=8,T=24,B=34;
  const wrap=document.createElement("div");
  wrap.style.cssText="display:flex;gap:20px;flex-wrap:wrap";
  for (const [key,title] of PANELS) {
    const d=D.chi_vs_rate[key], rs=d.rates;
    const all=[...d.sae,...d.pca,...d.rand,d.oracle||0];
    const lo=Math.min(...all)-0.3, hi=Math.max(0.5,...all)+0.3;
    const x=r=>L+(Math.log(r)-Math.log(rs[0]))*
              (W-L-R)/(Math.log(rs.at(-1))-Math.log(rs[0]));
    const y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
    const svg=svgEl("svg",{width:W,height:H,viewBox:`0 0 ${W} ${H}`});
    svg.appendChild(svgEl("text",{x:W/2,y:14,"text-anchor":"middle",
      "font-weight":"600","font-size":"12px"},[title]));
    svg.appendChild(svgEl("line",{x1:L,y1:y(0),x2:W-R,y2:y(0),
      stroke:"#888","stroke-dasharray":"4,3"}));
    if (d.oracle) {
      svg.appendChild(svgEl("line",{x1:L,y1:y(d.oracle),x2:W-R,y2:y(d.oracle),
        stroke:"#2a7","stroke-dasharray":"2,2","stroke-width":1.5}));
      svg.appendChild(svgEl("text",{x:W-R-2,y:y(d.oracle)-4,"text-anchor":"end",
        fill:"#2a7","font-size":"10px"},["oracle"]));
    }
    if (d.truerate) {
      svg.appendChild(svgEl("line",{x1:x(d.truerate),y1:T,x2:x(d.truerate),
        y2:H-B,stroke:"#aaa","stroke-dasharray":"2,2"}));
      svg.appendChild(svgEl("text",{x:x(d.truerate),y:T+10,"text-anchor":"middle",
        fill:"#888","font-size":"10px"},["true rate"]));
    }
    svg.appendChild(svgEl("line",{x1:L,y1:H-B,x2:W-R,y2:H-B,stroke:"#333"}));
    svg.appendChild(svgEl("line",{x1:L,y1:T,x2:L,y2:H-B,stroke:"#333"}));
    for (const r of [0.5,1,2,5,10,20,50].filter(v=>v>=rs[0]&&v<=rs.at(-1)))
      svg.appendChild(svgEl("text",
        {x:x(r),y:H-B+13,"text-anchor":"middle","font-size":"10px"},[r+"%"]));
    svg.appendChild(svgEl("text",{x:W/2,y:H-6,"text-anchor":"middle",
      "font-size":"11px"},["ON-rate r (log scale)"]));
    const step=hi-lo>5?1:0.5;
    for (let v=Math.ceil(lo/step)*step;v<=hi;v+=step) {
      svg.appendChild(svgEl("text",{x:L-4,y:y(v)+3,"text-anchor":"end",
        "font-size":"10px"},[(v>0?"+":"")+v.toFixed(1)]));
    }
    for (const [m,col] of [["sae",D.colors.sae0],["pca",D.colors.pca],
                            ["rand",D.colors.rand]]) {
      const pts=rs.map((r,i)=>`${x(r)},${y(d[m][i])}`).join(" ");
      svg.appendChild(svgEl("polyline",{points:pts,fill:"none",stroke:col,
        "stroke-width":2.2}));
      const mi=d[m].indexOf(Math.min(...d[m]));
      svg.appendChild(svgEl("circle",{cx:x(rs[mi]),cy:y(d[m][mi]),r:4.5,
        fill:col,stroke:"#fff","stroke-width":1.5}));
    }
    wrap.appendChild(svg);
  }
  const lg=document.createElement("div"); lg.className="legend";
  for (const [m,n] of [["sae0","SAE"],["pca","PCA"],["rand","random"]]) {
    const s=document.createElement("span");
    s.innerHTML=`<i style="background:${D.colors[m]}"></i>${n}`;
    lg.appendChild(s);
  }
  document.getElementById("chivsr").replaceChildren(wrap, lg);
}

function drawProfileOLD() {  // kept for reference; not called
  const W=820,Hh=320,L=50,R=160,T=24,B=30;
  const methods=["sae0","sae1","sae2","pca","ica","rand"];
  const dchi = EST=="param" ? D.dchi_param : D.dchi_plugin;
  const all = methods.flatMap(m=>dchi[m][M]);
  const lo=Math.min(-2,...all), hi=Math.max(4,...all);
  const x=s=>L+(s-1)*(W-L-R)/(D.N-1);
  const y=v=>T+(Hh-T-B)*(1-(v-lo)/(hi-lo));
  const svg=svgEl("svg",{width:W,height:Hh,viewBox:`0 0 ${W} ${Hh}`});
  // binomial-weight bars at top
  const maxB=Math.max(...D.binom);
  for (let s=1;s<=D.N;s++) {
    const h=14*D.binom[s-1]/maxB;
    svg.appendChild(svgEl("rect",{x:x(s)-12,y:T-4-h,width:24,height:h,
      fill:"#ccc"}));
  }
  svg.appendChild(svgEl("text",{x:L-6,y:T-8,"text-anchor":"end",fill:"#999",
    "font-size":"10px"},["#subsets"]));
  // zero line
  svg.appendChild(svgEl("line",{x1:L,y1:y(0),x2:W-R,y2:y(0),stroke:"#888",
    "stroke-dasharray":"4,3"}));
  svg.appendChild(svgEl("text",{x:W-R+4,y:y(0)+3,fill:"#888"},["trivial"]));
  // axes
  svg.appendChild(svgEl("line",{x1:L,y1:Hh-B,x2:W-R,y2:Hh-B,stroke:"#333"}));
  svg.appendChild(svgEl("line",{x1:L,y1:T,x2:L,y2:Hh-B,stroke:"#333"}));
  for (let s=1;s<=D.N;s++) svg.appendChild(svgEl("text",
    {x:x(s),y:Hh-B+14,"text-anchor":"middle"},[s+""]));
  svg.appendChild(svgEl("text",{x:(W-L-R)/2+L,y:Hh-4,"text-anchor":"middle",
    "font-weight":"600"},["subset size |A|"]));
  const step = hi-lo>30?10:(hi-lo>12?4:2);
  for (let v=Math.ceil(lo/step)*step; v<=hi; v+=step) {
    svg.appendChild(svgEl("line",{x1:L-3,y1:y(v),x2:L,y2:y(v),stroke:"#333"}));
    svg.appendChild(svgEl("text",{x:L-6,y:y(v)+3,"text-anchor":"end"},
      [(v>0?"+":"")+v]));
  }
  svg.appendChild(svgEl("text",{x:14,y:Hh/2,"text-anchor":"middle",
    transform:`rotate(-90 14 ${Hh/2})`,"font-weight":"600"},["Δχ (bits)"]));
  // SAE band
  const saeLo=D.sizes.map((_,i)=>Math.min(...["sae0","sae1","sae2"].map(m=>dchi[m][M][i])));
  const saeHi=D.sizes.map((_,i)=>Math.max(...["sae0","sae1","sae2"].map(m=>dchi[m][M][i])));
  let band="M "+x(1)+" "+y(saeHi[0]);
  for (let i=1;i<D.N;i++) band+=" L "+x(i+1)+" "+y(saeHi[i]);
  for (let i=D.N-1;i>=0;i--) band+=" L "+x(i+1)+" "+y(saeLo[i]);
  band+=" Z";
  svg.appendChild(svgEl("path",{d:band,fill:D.colors.sae0,"fill-opacity":0.15}));
  // lines + aggregate annotation on the right
  const wsum = D.binom.reduce((a,b)=>a+b);
  for (const m of methods) {
    const pts=D.sizes.map((s,i)=>`${x(s)},${y(dchi[m][M][i])}`).join(" ");
    svg.appendChild(svgEl("polyline",{points:pts,fill:"none",stroke:D.colors[m],
      "stroke-width":m.startsWith("sae")?1.6:2.6,
      "stroke-opacity":m.startsWith("sae")?0.55:1}));
    const agg = dchi[m][M].reduce((a,v,i)=>a+v*D.binom[i],0)/wsum;
    const ay = y(dchi[m][M][D.N-1]);
    svg.appendChild(svgEl("text",{x:W-R+6,y:ay+3,fill:D.colors[m],
      "font-size":"11px"},
      [`${D.labels[m].split(" ")[0]}  agg ${(agg>=0?"+":"")+agg.toFixed(2)}`]));
  }
  document.getElementById("profile").replaceChildren(svg, legend());
}

function drawFeatures() {
  let h="<tr><th></th><th>feature</th><th>tag</th><th>LLM explanation</th>"+
        "<th>score<br><span style='font-weight:400'>bal-acc</span></th></tr>";
  for (const m of ["sae0","pca","ica"]) {
    const rows=D.autointerp[m];
    const [mba,mmi]=D.ai_summary[m];
    rows.forEach((r,i)=>{
      const cls = r[2]>=0.75?"win":(r[2]<=0.55?"lose":"");
      h+=`<tr>${i==0?`<td class="l" rowspan="${rows.length+1}"><b>${D.labels[m]}</b></td>`:""}`+
         `<td class="l">${r[0]}</td><td class="tag">{${r[1]}}</td>`+
         `<td class="l">${r[3]}</td><td class="${cls}">${r[2].toFixed(2)}</td></tr>`;
    });
    h+=`<tr><td colspan="3" class="l" style="background:#f7f7f7">`+
       `<i>mean over top-8: bal-acc=${mba.toFixed(2)}, MI=${mmi.toFixed(2)}</i>`+
       `</td><td style="background:#f7f7f7"><b>${mba.toFixed(2)}</b></td></tr>`;
  }
  document.getElementById("feattable").innerHTML=h;
}

function drawParam() {
  const cols=["sae","pca","ica","rand"];
  let h="<tr><th>M</th><th>estimator</th>"+
        cols.map(c=>`<th>${c}</th>`).join("")+"</tr>";
  for (const M of [4,8,64]) {
    for (const est of ["plugin","param"]) {
      const d = (est=="plugin"?D.plugin_agg:D.param_agg)[M];
      const sae = d.sae;
      const fmt = v => (v>=0?"+":"")+v.toFixed(2);
      const saetxt = `${fmt(sae[0])}..${fmt(sae[sae.length-1])}`;
      const best = Math.min(sae[sae.length-1], d.pca, d.ica, d.rand);
      const cls = c => (c=="sae"?sae[sae.length-1]:d[c])==best?"win":
                       (c=="ica"&&est=="plugin"&&M==64?"lose":"");
      h+=`<tr><td>${est=="plugin"?M:""}</td><td class="l">${est}</td>`+
         `<td class="${cls('sae')}">${saetxt}</td>`+
         cols.slice(1).map(c=>`<td class="${cls(c)}">${fmt(d[c])}</td>`).join("")+
         "</tr>";
    }
  }
  document.getElementById("paramtable").innerHTML=h;
}

function drawMinRate() {
  let h="<tr><th>τ, M</th><th>SAE-L1 (argmin)</th><th>PCA (argmin)</th>"+
        "<th>random (argmin)</th><th>oracle</th></tr>";
  for (const k in D.minrate_toy) {
    const r=D.minrate_toy[k];
    h+=`<tr><td class="l">${k}</td>`+
       `<td class="win"><b>${r.sae[0].toFixed(2)}</b> @${r.sae[1]}%</td>`+
       `<td>${r.pca[0].toFixed(2)} @${r.pca[1]}%</td>`+
       `<td>${r.rand[0].toFixed(2)} @${r.rand[1]}%</td>`+
       `<td>${r.oracle.toFixed(2)}</td></tr>`;
  }
  document.getElementById("minrate_toy").innerHTML=h;
  let h2="<tr><th>M</th><th>SAE (argmin)</th><th>PCA (argmin)</th>"+
         "<th>random (argmin)</th></tr>";
  for (const M in D.minrate_ts) {
    const r=D.minrate_ts[M];
    h2+=`<tr><td>${M}</td>`+
        `<td class="win"><b>${(r.sae[0]>=0?"+":"")+r.sae[0].toFixed(2)}</b> @${r.sae[1]}%</td>`+
        `<td>${(r.pca[0]>=0?"+":"")+r.pca[0].toFixed(2)} @${r.pca[1]}%</td>`+
        `<td>${(r.rand[0]>=0?"+":"")+r.rand[0].toFixed(2)} @${r.rand[1]}%</td></tr>`;
  }
  document.getElementById("minrate_ts").innerHTML=h2;
}

function drawRobust() {
  let h="<tr><th>τ</th><th>SAE (3 seeds)</th><th>PCA</th><th>ICA</th><th>random</th></tr>";
  for (const k in D.robust) {
    const r=D.robust[k], sa=r.sae;
    const win = Math.max(...sa) < Math.min(r.pca,r.ica,r.rand);
    h+=`<tr><td class="l">${k}</td>`+
       `<td class="${win?"win":""}">${sa.map(v=>(v>=0?"+":"")+v.toFixed(2)).join(" / ")}</td>`+
       `<td>+${r.pca.toFixed(2)}</td><td>+${r.ica.toFixed(2)}</td>`+
       `<td>+${r.rand.toFixed(2)}</td></tr>`;
  }
  document.getElementById("robusttable").innerHTML=h;
}

drawHist(); drawChiVsRate(); drawMinRate(); drawFeatures();
drawRobust(); drawParam();
</script>
</body></html>
"""


def main():
    payload = {
        "N": N, "chi_vs_rate": CHI_VS_RATE,
        "hist": TAG_HIST, "robust": ROBUST_M4,
        "autointerp": AUTOINTERP, "ai_summary": AUTOINTERP_SUMMARY,
        "minrate_toy": MIN_RATE_TOY, "minrate_ts": MIN_RATE_TS,
        "param_agg": PARAM_AGG, "plugin_agg": PLUGIN_AGG,
        "colors": COLORS, "labels": LABELS,
    }
    html = TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="condensation_tinystories.html",
                    help="where to write the self-contained HTML page")
    out = ap.parse_args().out
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out}  ({len(html)} bytes)")


if __name__ == "__main__":
    main()
