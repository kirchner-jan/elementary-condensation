"""
Deeper hierarchical tuple model (8 vars, 4-level binary tree) with a
closed-form conditioned-score computation that scales to large |I|.

The key observation: when every latent Y_B is a tuple of independent
sources, the conditioned score decomposes per-source. For an LVM that
places source s at a set of subsets places(s) ⊆ P⁺(I),

    gap(A) = Σ_s  log k_s · [ #{B ∈ top(places(s)) : B∩A ≠ ∅}  −  1_{supp(s)∩A ≠ ∅} ]

where top(P) are the ⊆-maximal elements of P. This is ≥ 0 for any valid
LVM (supp(s) ⊆ ∪places(s)) and = 0 everywhere iff each source sits at
exactly its own support (the oracle).

No atom enumeration → works for any |I|.
"""

import json
import math
from dataclasses import dataclass
import argparse


# -------------------------------------------------------------------
# Hierarchy + closed-form scoring
# -------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    name: str
    support: frozenset
    k: int


@dataclass
class Hierarchy:
    I: frozenset
    sources: list

    def H_X(self, A: frozenset) -> float:
        return sum(math.log(s.k) for s in self.sources if s.support & A)


def top_elements(P):
    """⊆-maximal elements of a collection of frozensets."""
    P = list(P)
    return [B for B in P if not any(B < C for C in P)]


def gap(hier: Hierarchy, places: dict, A: frozenset) -> float:
    """χ(A) − H(X_A) for an LVM defined by places: source_name -> set of subsets."""
    g = 0.0
    for s in hier.sources:
        tops = top_elements(places[s.name])
        n_retrieved = sum(1 for B in tops if B & A)
        relevant = 1 if (s.support & A) else 0
        g += math.log(s.k) * (n_retrieved - relevant)
    return g


def chi(hier, places, A):
    return gap(hier, places, A) + hier.H_X(A)


# -------------------------------------------------------------------
# 8-var, 4-level binary-tree hierarchy
# -------------------------------------------------------------------

def fs(*xs):
    return frozenset(xs)


I8 = fs(*range(8))
HALVES = [fs(0, 1, 2, 3), fs(4, 5, 6, 7)]
PAIRS = [fs(0, 1), fs(2, 3), fs(4, 5), fs(6, 7)]
SINGLES = [fs(i) for i in range(8)]
TREE_NODES = [I8] + HALVES + PAIRS + SINGLES


def build_hierarchy(kG=2, kH=2, kS=2, kE=2) -> Hierarchy:
    srcs = [Source("G", I8, kG)]
    srcs += [Source(f"H{j+1}", HALVES[j], kH) for j in range(2)]
    srcs += [Source(f"S{j+1}", PAIRS[j], kS) for j in range(4)]
    srcs += [Source(f"e{i}", SINGLES[i], kE) for i in range(8)]
    return Hierarchy(I8, srcs)


def parent(node):
    """Tree parent of a structural subset."""
    if node == I8:
        return None
    for cand in TREE_NODES:
        if node < cand and not any(node < m < cand for m in TREE_NODES):
            return cand
    return None


def children(node):
    return [c for c in TREE_NODES if parent(c) == node]


# -------------------------------------------------------------------
# LVM variants
# -------------------------------------------------------------------

def lvm_oracle(hier):
    """Each source at its own support."""
    return {s.name: {s.support} for s in hier.sources}


def lvm_push_G_down(hier):
    """G duplicated into both halves."""
    p = lvm_oracle(hier)
    p["G"] = set(HALVES)
    return p


def lvm_skip_H(hier):
    """H₁,H₂ merged up into Y_I; the half-level disappears."""
    p = lvm_oracle(hier)
    p["H1"] = {I8}
    p["H2"] = {I8}
    return p


def lvm_half_wrong(hier):
    """Asymmetric mistake: H₁ merged into Y_I, but H₂ left correct."""
    p = lvm_oracle(hier)
    p["H1"] = {I8}
    return p


def lvm_all_to_leaves(hier):
    """Every source pushed to all singletons in its support."""
    return {s.name: {fs(i) for i in s.support} for s in hier.sources}


def lvm_flat(hier):
    """Everything packed into Y_I."""
    return {s.name: {I8} for s in hier.sources}


VARIANTS = {
    "oracle": (lvm_oracle,
               "Each source at exactly its support. <b>Simply-perfect:</b> gap = 0 everywhere."),
    "push_G_down": (lvm_push_G_down,
                    "G duplicated into both halves. <b>Gap = log k<sub>G</sub></b> at any A spanning both halves; zero within a half."),
    "skip_H": (lvm_skip_H,
               "H₁ and H₂ merged into Y<sub>I</sub> — the half-level is collapsed. "
               "Asking about anything inside one half drags along the <i>other</i> half's H. "
               "<b>Gap = log k<sub>H</sub></b> at any A confined to one half."),
    "half_wrong": (lvm_half_wrong,
                   "Only H₁ merged into Y<sub>I</sub>; H₂ stays put. The error is asymmetric — "
                   "queries in the <b>right</b> half {4..7} now retrieve the irrelevant H₁. "
                   "<b>Gap = log k<sub>H</sub></b> exactly when A ⊆ {4..7}."),
    "all_to_leaves": (lvm_all_to_leaves,
                      "Every shared source pushed down to singletons. Maximal duplication. "
                      "Gap grows with |A| at every level."),
    "flat": (lvm_flat,
             "Everything in Y<sub>I</sub>. Pure compression. "
             "<b>Gap = H(X<sub>I</sub>) − H(X<sub>A</sub>)</b>."),
}


# Off-tree probe subsets to show how the score behaves away from the hierarchy
PROBES = [
    fs(0, 2),         # within a half, across pairs
    fs(0, 4),         # across halves
    fs(0, 1, 4, 5),   # one pair from each half
    fs(0, 1, 2, 3, 4) # a half + one extra
]


# -------------------------------------------------------------------
# HTML
# -------------------------------------------------------------------

def tree_layout(width=560, height=380):
    """Coordinates for the 15 tree nodes."""
    levels = {0: [I8], 1: HALVES, 2: PAIRS, 3: SINGLES}
    pos = {}
    margin = 36
    for lvl, nodes in levels.items():
        y = margin + lvl * (height - 2 * margin) / 3
        for k, A in enumerate(nodes):
            x = margin + (k + 0.5) * (width - 2 * margin) / len(nodes)
            pos[skey(A)] = (round(x, 1), round(y, 1))
    edges = [(skey(c), skey(parent(c))) for c in TREE_NODES if parent(c)]
    return pos, edges


def skey(A):
    return ",".join(str(i) for i in sorted(A))


def slabel(A):
    if len(A) <= 4:
        return "{" + ",".join(str(i) for i in sorted(A)) + "}"
    lo, hi = min(A), max(A)
    if A == fs(*range(lo, hi + 1)):
        return f"{{{lo}..{hi}}}"
    return "{" + ",".join(str(i) for i in sorted(A)) + "}"


def latent_labels(hier, places):
    """For each tree node, which sources live there."""
    out = {}
    for s in hier.sources:
        for B in places[s.name]:
            out.setdefault(skey(B), []).append(s.name)
    pretty = {"G": "G", "H1": "H₁", "H2": "H₂",
              "S1": "S₁", "S2": "S₂", "S3": "S₃", "S4": "S₄"}
    for i in range(8):
        pretty[f"e{i}"] = f"ε{chr(0x2080 + i)}"
    result = {}
    for k, v in out.items():
        names = [pretty[n] for n in v]
        result[k] = ",".join(names) if len(names) <= 4 else f"{names[0]},…(+{len(names)-1})"
    return result


def compute_payload(kG=2, kH=2, kS=2, kE=2):
    hier = build_hierarchy(kG, kH, kS, kE)
    pos, edges = tree_layout()
    nodes = TREE_NODES + PROBES

    data, placements, descriptions = {}, {}, {}
    for vname, (builder, desc) in VARIANTS.items():
        places = builder(hier)
        descriptions[vname] = desc
        placements[vname] = latent_labels(hier, places)
        data[vname] = {}
        for A in nodes:
            H = hier.H_X(A)
            g = gap(hier, places, A)
            data[vname][skey(A)] = {
                "H": round(H, 4), "chi": round(H + g, 4), "gap": round(g, 4)}

    max_gap = max(d["gap"] for v in data.values() for d in v.values())
    return {
        "treeNodes": [skey(A) for A in TREE_NODES],
        "probes": [skey(A) for A in PROBES],
        "labels": {skey(A): slabel(A) for A in nodes},
        "pos": pos, "edges": edges,
        "data": data, "placements": placements, "descriptions": descriptions,
        "variants": list(VARIANTS.keys()),
        "params": {"kG": kG, "kH": kH, "kS": kS, "kE": kE},
        "maxGap": round(max_gap, 4),
    }


TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Condensation: 8-var binary-tree hierarchy</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 1280px;
         margin: 2em auto; padding: 0 1.5em; color: #1a1a1a; line-height: 1.55; }
  h1 { font-size: 1.6em; margin-bottom: 0.2em; }
  h2 { font-size: 1.15em; margin-top: 2em; border-bottom: 1px solid #ccc;
       padding-bottom: 0.3em; }
  .sub { color: #666; font-size: 0.95em; }
  .box { background: #f7f7f4; border-left: 3px solid #888; padding: 0.8em 1em;
         margin: 1em 0; font-size: 0.95em; }
  .box.takeaway { border-left-color: #2a7; background: #f0f9f4; }
  .box.formula { border-left-color: #06c; background: #f0f5fc; }
  code { background: #eee; padding: 1px 5px; border-radius: 3px; font-size: 0.92em; }
  .row { display: flex; flex-wrap: wrap; gap: 1.2em; margin: 1em 0; }
  .card { flex: 1 1 380px; border: 1px solid #ddd; border-radius: 6px;
          padding: 0.8em 1em 0.5em; }
  .card h3 { margin: 0 0 0.3em; font-size: 1.05em; }
  .card .desc { font-size: 0.88em; color: #444; min-height: 4em; margin-bottom: 0.5em; }
  .legend { display: flex; align-items: center; gap: 0.5em; font-size: 0.85em;
            color: #555; margin: 0.5em 0; }
  .legend .swatch { width: 14px; height: 14px; border-radius: 2px; border: 1px solid #999; }
  svg { display: block; }
  .node { stroke: #555; stroke-width: 1.2; cursor: default; }
  .node-label { font-size: 9px; text-anchor: middle; dominant-baseline: central;
                pointer-events: none; fill: #222; font-weight: 500; }
  .latent-label { font-size: 9px; text-anchor: middle; fill: #06c;
                  font-weight: 600; pointer-events: none; }
  .edge { stroke: #ccc; stroke-width: 1; }
  .tooltip { position: fixed; background: #222; color: #fff; padding: 6px 10px;
             border-radius: 4px; font-size: 12px; pointer-events: none;
             opacity: 0; transition: opacity 0.1s; z-index: 10; white-space: pre; }
  table.gaps { border-collapse: collapse; font-size: 0.85em; margin: 0.5em 0; }
  table.gaps th, table.gaps td { padding: 4px 9px; text-align: right; border: 1px solid #ddd; }
  table.gaps th { background: #f0f0f0; }
  table.gaps td.lbl { text-align: left; font-family: monospace; }
  .probes { font-size: 0.85em; margin-top: 0.6em; }
  .probes td { padding: 2px 8px; }
  .probes td.lbl { font-family: monospace; }
  .probes td.gap { text-align: right; min-width: 3em; border-radius: 3px; }
</style></head>
<body>
<h1>Condensation on a 4-level hierarchy</h1>
<p class="sub">Eight observed variables; sources at four levels (global, half, pair,
singleton). Same conditioned-score gap as before, now with enough depth to show
how the score <i>localizes</i> a misplacement.</p>

<h2>1 · The hierarchy</h2>
<div class="box">
<pre style="margin:0;line-height:1.7">
G                                   ───▶  all of X₀..X₇         (k_G = __kG__)
H₁ ───▶ X₀..X₃        H₂ ───▶ X₄..X₇                            (k_H = __kH__)
S₁▶X₀X₁  S₂▶X₂X₃  S₃▶X₄X₅  S₄▶X₆X₇                              (k_S = __kS__)
ε_i ───▶ X_i  only                                              (k_E = __kE__)

X_i = (G, H_half(i), S_pair(i), ε_i)   digit-encoded
</pre>
</div>

<div class="box formula">
<b>Closed-form gap.</b> When every latent is a tuple of independent sources, the
gap decomposes per source. If source <i>s</i> is placed at subsets
<i>places(s)</i>, then for any query A:
<p style="text-align:center;margin:0.6em 0">
gap(A) &nbsp;=&nbsp; Σ<sub>s</sub> &nbsp; log k<sub>s</sub> · [
&nbsp;#{B ∈ top(places(s)) : B∩A ≠ ∅} &nbsp;−&nbsp; <b>1</b><sub>supp(s)∩A ≠ ∅</sub> &nbsp;]
</p>
The bracket counts <b>excess retrievals</b> of <i>s</i>: how many times you pull
<i>s</i> out of the lattice minus whether you actually needed it. ≥ 0 for any valid LVM;
= 0 everywhere only at the oracle.
</div>

<h2>2 · Six placements, same data</h2>
<p>Tree shows only the 15 structural subsets (the supports). Hover for χ, H, gap.
Below each tree, four <b>off-tree probes</b> show what happens for subsets that
cut across the hierarchy.</p>

<div class="legend">
  gap: <span class="swatch" style="background:#fff"></span> 0
  <span class="swatch" style="background:#ffe9a8"></span>
  <span class="swatch" style="background:#fdae61"></span>
  <span class="swatch" style="background:#d73027"></span> <span id="maxgap"></span> nats
</div>

<div class="row" id="lattices"></div>

<h2>3 · All gaps side by side</h2>
<div id="gaptable"></div>

<div class="box takeaway">
<b>What the deeper hierarchy adds.</b>
<ul style="margin:0.4em 0 0.2em">
<li><b>Localization.</b> <code>half_wrong</code> misplaces only H₁, and the gap
appears only for queries inside the <i>other</i> half — the score tells you
not just <i>that</i> something is misplaced but <i>where</i>.</li>
<li><b>Level collapse vs. duplication are dual.</b> <code>skip_H</code> (merge H
up) and <code>push_G_down</code> (duplicate G down) produce inverted gap patterns:
the first hurts within-half queries, the second hurts cross-half queries.</li>
<li><b>Off-tree probes matter.</b> The structural tree alone can look fine
(e.g. <code>push_G_down</code> has zero gap on every tree node within a half) —
the cross-cutting subsets like {0,4} are what reveal the duplication.</li>
</ul>
</div>

<div class="tooltip" id="tt"></div>

<script>
const D = __PAYLOAD__;
document.getElementById("maxgap").textContent = D.maxGap.toFixed(2);

function gapColor(g) {
  if (g <= 1e-6) return "#ffffff";
  const t = Math.min(1, Math.sqrt(g / D.maxGap));
  const stops = [[255,255,255],[255,233,168],[253,174,97],[215,48,39]];
  const s = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const c = stops[i].map((a,k) => Math.round(a + f*(stops[i+1][k]-a)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

const tt = document.getElementById("tt");
function showTip(ev, html) {
  tt.innerHTML = html; tt.style.opacity = 1;
  tt.style.left = (ev.clientX + 12) + "px";
  tt.style.top = (ev.clientY + 12) + "px";
}
function hideTip() { tt.style.opacity = 0; }

function drawTree(variant) {
  const W = 560, H = 380, R = 17;
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (const [a,b] of D.edges) {
    const [x1,y1] = D.pos[a], [x2,y2] = D.pos[b];
    svg += `<line class="edge" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
  }
  for (const k of D.treeNodes) {
    const [x,y] = D.pos[k];
    const d = D.data[variant][k];
    svg += `<circle class="node" cx="${x}" cy="${y}" r="${R}" fill="${gapColor(d.gap)}"
             data-variant="${variant}" data-key="${k}"/>`;
    svg += `<text class="node-label" x="${x}" y="${y}">${D.labels[k]}</text>`;
    const lat = D.placements[variant][k];
    if (lat) svg += `<text class="latent-label" x="${x}" y="${y - R - 6}">${lat}</text>`;
  }
  svg += "</svg>";
  return svg;
}

function drawProbes(variant) {
  let h = `<table class="probes"><tr><td><i>off-tree probes:</i></td>`;
  for (const k of D.probes) {
    const g = D.data[variant][k].gap;
    h += `<td class="lbl">${D.labels[k]}</td>` +
         `<td class="gap" style="background:${gapColor(g)}" ` +
         `data-variant="${variant}" data-key="${k}">${g.toFixed(2)}</td>`;
  }
  h += "</tr></table>";
  return h;
}

const row = document.getElementById("lattices");
for (const v of D.variants) {
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `<h3><code>${v}</code></h3>
    <div class="desc">${D.descriptions[v]}</div>
    ${drawTree(v)}
    ${drawProbes(v)}`;
  row.appendChild(card);
}

document.querySelectorAll("[data-variant][data-key]").forEach(el => {
  el.addEventListener("mousemove", ev => {
    const v = el.dataset.variant, k = el.dataset.key;
    const d = D.data[v][k];
    showTip(ev, `${v}  A = ${D.labels[k]}\n` +
      `χ(A)   = ${d.chi.toFixed(3)}\nH(X_A) = ${d.H.toFixed(3)}\n` +
      `gap    = ${d.gap.toFixed(3)} nats`);
  });
  el.addEventListener("mouseleave", hideTip);
});

(function(){
  const all = D.treeNodes.concat(D.probes);
  let h = `<table class="gaps"><tr><th>A</th><th>H(X<sub>A</sub>)</th>`;
  for (const v of D.variants) h += `<th>${v}</th>`;
  h += "</tr>";
  for (const k of all) {
    const H = D.data.oracle[k].H;
    const off = D.probes.includes(k) ? ' style="font-style:italic"' : '';
    h += `<tr${off}><td class="lbl">${D.labels[k]}</td><td>${H.toFixed(3)}</td>`;
    for (const v of D.variants) {
      const g = D.data[v][k].gap;
      h += `<td style="background:${gapColor(g)}">${g.toFixed(3)}</td>`;
    }
    h += "</tr>";
  }
  h += "</table>";
  document.getElementById("gaptable").innerHTML = h;
})();
</script>
</body></html>
"""


def main():
    kG, kH, kS, kE = 2, 2, 2, 2
    print(f"Computing closed-form gaps for kG={kG}, kH={kH}, kS={kS}, kE={kE} ...")
    payload = compute_payload(kG, kH, kS, kE)

    html = (TEMPLATE
            .replace("__PAYLOAD__", json.dumps(payload))
            .replace("__kG__", str(kG)).replace("__kH__", str(kH))
            .replace("__kS__", str(kS)).replace("__kE__", str(kE)))

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="condensation_explorer_v2.html",
                    help="where to write the self-contained HTML page")
    out = ap.parse_args().out
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
