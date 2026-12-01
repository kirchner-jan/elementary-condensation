"""
Educational explainer: condensation scoring of a toy language model's features.

Companion to intro.html. Assumes the reader has seen the filing-cabinet
metaphor; this page shows what happens when a *trained model* does the filing.

All numbers are exact (everything is independent fair bits) and match the
output of toy_transformer_condensation.py.
"""

import argparse
import json
from itertools import combinations


# -------------------------------------------------------------------
# Exact data (bits) for the topic model with |I|=3
# -------------------------------------------------------------------

I = [1, 2, 3]


def powerset_nonempty(xs):
    out = []
    for r in range(1, len(xs) + 1):
        out += [tuple(c) for c in combinations(xs, r)]
    return out


SUBSETS = powerset_nonempty(I)

# H(X_A) in bits: 1 (topic) + |A| (per-position choice) when |A|>=1; but topic
# is only counted once. For this model H(X_A) = 1 + |A|.
H_XA = {A: 1 + len(A) for A in SUBSETS}

# Where each scheme stores each fact (folder key -> list of fact names)
FACTS = {
    "topic":  {"support": (1, 2, 3), "bits": 1},
    "which₁": {"support": (1,),      "bits": 1},
    "which₂": {"support": (2,),      "bits": 1},
    "which₃": {"support": (3,),      "bits": 1},
}

PLACEMENTS = {
    "oracle": {
        "topic": [(1, 2, 3)], "which₁": [(1,)], "which₂": [(2,)], "which₃": [(3,)],
    },
    "model-features": {
        # topic feature tagged {2,3} by attribution; X1 stored whole at {1}
        "topic": [(2, 3)],
        # Y_{1} = X1 = (topic, which₁) tupled
        "which₁": [(1,)], "_topic_copy_in_X1": [(1,)],
        "which₂": [(2,)], "which₃": [(3,)],
    },
    "trivial": {
        # Y_i = X_i = (topic, which_i) for each i — topic copied 3×
        "topic": [(1,), (2,), (3,)],
        "which₁": [(1,)], "which₂": [(2,)], "which₃": [(3,)],
    },
}

DESCRIPTIONS = {
    "oracle": (
        "The generative truth: topic in the {t1, t2, t3} folder, each per-position "
        "choice in its own folder. <b>Perfect</b> — gap 0 everywhere."),
    "model-features": (
        "What the trained model actually computes. The topic feature is tagged "
        "{t2, t3} by attribution (it only affects predictions of tokens 2 and 3). "
        "But token 1's own folder must hold the full token, which <i>also</i> "
        "encodes topic. <b>Topic is duplicated.</b>"),
    "trivial": (
        "No shared folders at all — each position's folder just holds that "
        "token. Topic is copied into all three singleton folders."),
}


def compute():
    """For each (scheme, A): chi, gap, and per-fact retrieval breakdown."""
    out = {}
    for scheme, place in PLACEMENTS.items():
        out[scheme] = {}
        # Build folder->contents map for display
        folders = {}
        for fact, locs in place.items():
            display = "topic" if fact == "_topic_copy_in_X1" else fact
            for loc in locs:
                support = (FACTS["topic"]["support"] if "topic" in fact
                           else FACTS[display]["support"])
                # dup if this fact's full support isn't covered by this one
                # folder (i.e., it must also live elsewhere)
                folders.setdefault(loc, []).append(
                    {"fact": display, "support": support,
                     "dup": not set(support) <= set(loc)})
        out[scheme]["_folders"] = [
            {"tab": ",".join(map(str, k)), "items": v}
            for k, v in sorted(folders.items(),
                               key=lambda kv: (-len(kv[0]), kv[0]))]
        for A in SUBSETS:
            Aset = set(A)
            # which folders open?
            opened = [loc for loc in folders if set(loc) & Aset]
            # cost = sum of bits in opened folders (each fact = 1 bit here),
            # using conditioned score: a fact appearing in a folder AND in a
            # strict-superset folder that's also opened counts only via the
            # superset. For this simple model strict supersets only matter for
            # oracle/model where topic@{2,3} has no superset folder. So just
            # count opened-folder contents, BUT for conditioned score we need
            # the actual chi. Easiest: compute analytically.
            pass
        # Analytic gaps (bits):
        gaps = analytic_gaps(scheme)
        for A in SUBSETS:
            Aset = set(A)
            opened = sorted([",".join(map(str, loc)) for loc in folders
                             if set(loc) & Aset],
                            key=lambda s: (-len(s), s))
            facts_read = []
            for loc in folders:
                if set(loc) & Aset:
                    for item in folders[loc]:
                        needed = bool(set(item["support"]) & Aset)
                        facts_read.append({
                            "fact": item["fact"],
                            "folder": ",".join(map(str, loc)),
                            "needed": needed,
                            "dup": item["dup"],
                        })
            out[scheme][",".join(map(str, A))] = {
                "H": H_XA[A], "chi": H_XA[A] + gaps[A], "gap": gaps[A],
                "opened": opened, "facts": facts_read,
            }
    return out


def analytic_gaps(scheme):
    """Exact gaps in bits for each scheme."""
    g = {}
    for A in SUBSETS:
        s = set(A)
        if scheme == "oracle":
            g[A] = 0
        elif scheme == "model-features":
            # gap = 1 iff A contains 1 AND (2 or 3)
            g[A] = 1 if (1 in s and (2 in s or 3 in s)) else 0
        elif scheme == "trivial":
            # gap = (#positions in A that share topic) - 1, when |A|>=1
            g[A] = len(s) - 1
    return g


# -------------------------------------------------------------------
# HTML
# -------------------------------------------------------------------

TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>When a language model files its own folders</title>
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
  .box.blue { background: #f0f5fc; border-color: #d0dff5; }
  .box.green { background: #f0f9f4; border-color: #cce8d8; }
  .box.amber { background: #fdf6e8; border-color: #f0dca8; }
  .seq { display: flex; gap: 8px; justify-content: center; margin: 1em 0;
         font: 14px -apple-system, sans-serif; }
  .tok { border: 2px solid #888; border-radius: 6px; padding: 8px 14px;
         background: #fff; text-align: center; min-width: 70px; }
  .tok .lbl { font-size: 11px; color: #888; }
  .tok .val { font-weight: 600; font-size: 16px; }
  .tok.t0 { border-color: #2a7; } .tok.t0 .val { color: #2a7; }
  .tok.t1 { border-color: #c0392b; } .tok.t1 .val { color: #c0392b; }
  .pipeline { font: 13px -apple-system, sans-serif; }
  .pipeline .step { display: flex; align-items: center; gap: 12px;
                    margin: 6px 0; }
  .pipeline .num { background: #06c; color: #fff; border-radius: 50%;
                   width: 22px; height: 22px; display: inline-flex;
                   align-items: center; justify-content: center;
                   font-weight: 600; flex-shrink: 0; }
  .attrib { display: flex; gap: 14px; align-items: center; justify-content: center;
            margin: 1em 0; font: 13px -apple-system, sans-serif; }
  .attrib .pos { border: 1.5px solid #aaa; border-radius: 6px; padding: 8px 12px;
                 text-align: center; background: #fff; }
  .attrib .pos .kl { font-weight: 700; font-size: 15px; }
  .attrib .pos.hit { border-color: #c0392b; background: #fdecea; }
  .attrib .pos.hit .kl { color: #c0392b; }
  .attrib .pos.miss .kl { color: #999; }
  .filing { margin: 1.4em 0; }
  .filing h4 { margin: 0 0 0.4em; font: 600 15px -apple-system, sans-serif; }
  .filing .why { font-size: 0.9em; color: #555; margin: 0.5em 0 0; }
  .folders { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end;
             font: 12px -apple-system, sans-serif; }
  .folder { background: #fdf6e3; border: 1px solid #d4b85a; border-radius: 0 4px 4px 4px;
            padding: 8px 11px 7px; position: relative; min-width: 60px; margin-top: 14px; }
  .folder .tab { position: absolute; top: -14px; left: -1px; background: #fdf6e3;
                 border: 1px solid #d4b85a; border-bottom: none;
                 border-radius: 4px 4px 0 0; padding: 1px 8px;
                 font-weight: 600; color: #8a6d1a; font-size: 11px; }
  .folder .item { color: #333; line-height: 1.25; margin-bottom: 4px; }
  .folder .item:last-child { margin-bottom: 0; }
  .folder .who { display: block; font-size: 9.5px; color: #999; }
  .folder .dup .fact { color: #c0392b; font-weight: 600; }
  .folder .dup .fact::after { content: " ⎘"; font-size: 10px; }
  .folder .misfit .who { color: #d68910; font-weight: 600; }
  .controls { display: flex; gap: 0.5em; flex-wrap: wrap; align-items: center;
              margin: 1em 0; font: 14px -apple-system, sans-serif; }
  .controls button { padding: 6px 12px; border: 1px solid #aaa; background: #fff;
                     border-radius: 5px; cursor: pointer; font-size: 14px; }
  .controls button:hover { background: #f0f0f0; }
  .controls button.active { background: #06c; color: #fff; border-color: #06c; }
  table.gaps { border-collapse: collapse; font: 14px -apple-system, sans-serif;
               margin: 1em auto; }
  table.gaps th, table.gaps td { padding: 5px 14px; text-align: right;
                                  border: 1px solid #ddd; }
  table.gaps th { background: #f0f0f0; }
  table.gaps td.lbl { text-align: left; font-family: monospace; }
  table.gaps td.hl { outline: 2px solid #06c; outline-offset: -2px; }
  details summary { cursor: pointer; color: #06c; font-weight: 600;
                    font-family: -apple-system, sans-serif; }
</style></head>
<body>

<h1>When a language model files its own folders</h1>
<p class="sub">A follow-up to <a href="intro.html">the filing-cabinet intro</a>.
This time we train a tiny language model, pull out the features it learned, and
see where it would file them.</p>

<h2>Recap in two lines</h2>
<p>A filing scheme is good if, for any group A you ask about, opening the
folders that overlap A reads out exactly the facts you need — no duplicates,
nothing irrelevant. The two failure modes are
<span style="color:#c0392b;font-weight:600">duplication ⎘</span> (filed too low)
and <span style="color:#d68910;font-weight:600">scope mismatch ⚠</span> (filed
too high).</p>

<h2>The data: three words, one hidden topic</h2>

<p>We generate three-token sentences. First a fair coin picks a
<b>topic</b> — <span style="color:#2a7">animals</span> or
<span style="color:#c0392b">tools</span>. Then each of the three tokens is
drawn independently from that topic's two-word vocabulary.</p>

<div class="seq">
  <div class="tok t0"><div class="lbl">token 1</div><div class="val">cat</div></div>
  <div class="tok t0"><div class="lbl">token 2</div><div class="val">dog</div></div>
  <div class="tok t0"><div class="lbl">token 3</div><div class="val">cat</div></div>
  <div style="align-self:center;color:#999">or</div>
  <div class="tok t1"><div class="lbl">token 1</div><div class="val">saw</div></div>
  <div class="tok t1"><div class="lbl">token 2</div><div class="val">saw</div></div>
  <div class="tok t1"><div class="lbl">token 3</div><div class="val">axe</div></div>
</div>

<p>So each token carries two bits: one for the topic, one for which-of-the-two-words.
The topic bit is the <i>same</i> across all three positions; the which-word bit is
independent at each. In filing-cabinet terms: <b>topic</b> is the shared fact
(applies to {t1, t2, t3}), <b>which₁ which₂ which₃</b> are the private facts.</p>

<h2>Training a tiny model and reading its mind</h2>

<div class="box pipeline">
<div class="step"><span class="num">1</span>
  <span><b>Train</b> a one-layer transformer to predict each next token. It
  converges to the optimum: 2 bits of uncertainty for token 1 (knows nothing yet),
  1 bit for tokens 2 and 3 (knows the topic, just not which word).</span></div>
<div class="step"><span class="num">2</span>
  <span><b>Probe</b> the hidden activations for a "topic" direction. A linear
  probe reads off the topic with 100% accuracy — the model has a clean internal
  topic feature.</span></div>
<div class="step"><span class="num">3</span>
  <span><b>Attribute</b>: erase the topic feature from the activations and see
  which predictions break. This tells us which outputs the feature is
  <i>for</i> — that's its folder label.</span></div>
</div>

<p>Here's step 3's result — KL divergence (bits) between the model's normal
prediction and its prediction after the topic feature is ablated:</p>

<div class="attrib">
  <div class="pos miss"><div>predict t1</div><div class="kl">0.00</div></div>
  <div class="pos hit"><div>predict t2</div><div class="kl">1.13</div></div>
  <div class="pos hit"><div>predict t3</div><div class="kl">0.99</div></div>
  <div style="color:#555">→ topic feature's tag = <b>{t2, t3}</b></div>
</div>

<p>Makes sense: the model predicts token 1 from a blank slate (no topic feature
yet), but uses the topic feature heavily for tokens 2 and 3. So attribution
files the topic feature in folder <b>{t2, t3}</b>.</p>

<h2>Three filing schemes</h2>

<div id="filings"></div>

<div class="box amber">
<b>Why is the model stuck with the duplicate?</b> The topic is something the
model <i>figures out</i> by reading token 1 — it doesn't exist in the
activations until token 1 has been seen. So from the model's point of view,
"topic" is a {t2, t3}-fact: computed at position 1, used at positions 2 and 3.
But token 1's own folder still has to hold the full token (otherwise you
couldn't reconstruct it), and the full token encodes the topic too. The model
has no way to file the topic at {t1, t2, t3} because <b>nothing in an
autoregressive model exists before the first token</b>. Duplication is
structural, not a training failure.
</div>

<h2>The scores</h2>

<p>Extra cost (bits) for each possible question A. Click a row to highlight it.</p>

<div class="controls" id="qbuttons">
  <span>Ask about:</span>
</div>

<table class="gaps" id="gaptable"></table>

<div class="box green">
<b>What the score is telling us.</b>
<ul style="margin:0.4em 0 0.2em">
<li><code>model-features</code> strictly beats <code>trivial</code> — zero gap
at {t2, t3}, half the gap at {t1, t2, t3}. Finding the topic feature <i>is</i>
progress.</li>
<li>But it doesn't reach <code>oracle</code>. The 1-bit gap appears at exactly
the subsets that include token 1 <i>and</i> a later token — the signature
of topic being duplicated between token 1's folder and the {t2, t3} folder.</li>
<li><b>The gap measures the tag, not the feature.</b> If we'd tagged the same
topic feature at {t1, t2, t3} instead of {t2, t3}, the score would be perfect
(the "conditioned" part of the score automatically de-duplicates against
superset folders). So what condensation is really grading here is: <i>did your
tagging procedure find the right scope for each feature?</i> Attribution says
{t2, t3}; the generative truth says {t1, t2, t3}; the gap is the difference.</li>
</ul>
</div>

<details><summary>Run it yourself</summary>
<div class="box">
<code>python3 toy_transformer_condensation.py</code> in this directory trains
the model (~2s), probes, attributes, and prints the table above. Everything is
exact — 16 sequences, enumerated, no sampling noise.
</div>
</details>

<h2>What's next</h2>

<p>This page compared three <i>hand-chosen</i> filings of the same model's one
feature. The <a href="tinystories.html">next report</a> asks the harder
question: given a whole bag of features from an SAE (or PCA, or random
projections), does the score tell you which decomposition is better?</p>

<div class="box amber">
<b>One thing to know going in.</b> To score a continuous feature you have to
discretise it — turn it into a fact that's either ON or OFF. Where you put
that threshold turns out to matter a lot: SAE's natural threshold ("did it
fire?") and PCA's natural threshold ("is the projection positive?") give the
methods very different bit-budgets. The robust comparison sweeps the threshold
and lets the score itself pick the best one for each method — and under that
comparison, on a ground-truth toy, SAE comes within 86% of oracle while PCA
and random fall well short. Details in the next report.
</div>

<script>
const D = __PAYLOAD__;
let currentQ = "1,2";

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

function tlabel(key) {
  return "{" + key.split(",").map(i => "t"+i).join(",") + "}";
}
function drawFolders(scheme) {
  const folders = D.data[scheme]._folders;
  let h = '<div class="folders">';
  for (const f of folders) {
    h += `<div class="folder"><span class="tab">${tlabel(f.tab)}</span>`;
    for (const it of f.items) {
      const supp = it.support.map(i => "t"+i).join(",");
      const cls = it.dup ? "dup" : "";
      h += `<div class="item ${cls}"><span class="fact">${it.fact}</span>` +
           `<span class="who">for ${supp}</span></div>`;
    }
    h += '</div>';
  }
  h += '</div>';
  return h;
}

function renderFilings() {
  const root = document.getElementById("filings");
  for (const s of D.schemes) {
    const div = document.createElement("div");
    div.className = "filing";
    div.innerHTML = `<h4><code>${s}</code></h4>${drawFolders(s)}` +
      `<p class="why">${D.descriptions[s]}</p>`;
    root.appendChild(div);
  }
}

function renderTable() {
  let h = `<tr><th>A</th><th>H(X<sub>A</sub>)</th>`;
  for (const s of D.schemes) h += `<th>${s}</th>`;
  h += "</tr>";
  for (const A of D.subsets) {
    const cls = (A === currentQ) ? "hl" : "";
    h += `<tr data-a="${A}"><td class="lbl ${cls}">${tlabel(A)}</td>` +
         `<td>${D.data.oracle[A].H}</td>`;
    for (const s of D.schemes) {
      const g = D.data[s][A].gap;
      h += `<td class="${cls}" style="background:${gapColor(g)}">${g}</td>`;
    }
    h += "</tr>";
  }
  document.getElementById("gaptable").innerHTML = h;
  document.querySelectorAll("#gaptable tr[data-a]").forEach(tr =>
    tr.onclick = () => { currentQ = tr.dataset.a; renderTable(); syncButtons(); });
}

function renderButtons() {
  const root = document.getElementById("qbuttons");
  for (const A of D.subsets) {
    const b = document.createElement("button");
    b.dataset.q = A;
    b.textContent = tlabel(A);
    b.onclick = () => { currentQ = A; renderTable(); syncButtons(); };
    root.appendChild(b);
  }
}
function syncButtons() {
  document.querySelectorAll("#qbuttons button").forEach(b =>
    b.classList.toggle("active", b.dataset.q === currentQ));
}

renderFilings();
renderButtons();
renderTable();
syncButtons();
</script>
</body></html>
"""


def build_html():
    data = compute()
    def lbl(key):
        return "{" + ", ".join(f"t{i}" for i in key.split(",")) + "}"
    payload = {
        "subsets": [",".join(map(str, A)) for A in SUBSETS],
        "labels": {",".join(map(str, A)): lbl(",".join(map(str, A))) for A in SUBSETS},
        "schemes": list(PLACEMENTS.keys()),
        "descriptions": DESCRIPTIONS,
        "data": data,
        "maxGap": 2,
    }
    return TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))


def main():
    html = build_html()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="condensation_llm.html",
                    help="where to write the self-contained HTML page")
    out = ap.parse_args().out
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
