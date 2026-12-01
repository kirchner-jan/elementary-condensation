"""
Undergrad-level explorer for condensation.

Framing: four people's ID cards, a filing cabinet, and the question of
where to file shared information. No prior exposure to information theory
beyond "entropy = bits needed to describe something" is assumed.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))  # condensation.py lives there
from condensation import build_hierarchical_tuple_lvm, powerset_nonempty  # noqa: E402


I = [0, 1, 2, 3]
P = sorted(powerset_nonempty(set(I)), key=lambda A: (len(A), sorted(A)))


def skey(A):
    return "".join(str(i) for i in sorted(A))


def slabel(A):
    return "{" + ",".join(str(i) for i in sorted(A)) + "}"


# Map the abstract variant names to friendly ones
SCHEMES = {
    "smart": ("oracle",
              "Country in the <b>everyone</b> folder. Each city in its <b>pair</b> "
              "folder. Each name in its <b>own</b> folder. Nothing duplicated, "
              "nothing lumped."),
    "duplicate-country": ("global_low",
              "No <i>everyone</i> folder. Instead, the country is written on "
              "<b>both</b> city folders. Asking about Alice and Carol opens both "
              "and reads the country twice."),
    "lump-cities": ("block_high",
              "Both cities are lumped into the <i>everyone</i> folder along with "
              "the country. Asking about just Alice now drags out Carol's city "
              "too — irrelevant."),
    "one-big-folder": ("flat",
              "Everything in one folder labeled <i>everyone</i>. Great if you "
              "always ask about all four people. Terrible for any smaller question."),
}

# Where each scheme stores each fact (for drawing labels on the lattice)
PLACEMENT = {
    "smart": {
        "0123": "country", "01": "city₁", "23": "city₂",
        "0": "name₀", "1": "name₁", "2": "name₂", "3": "name₃",
    },
    "duplicate-country": {
        "01": "country, city₁", "23": "country, city₂",
        "0": "name₀", "1": "name₁", "2": "name₂", "3": "name₃",
    },
    "lump-cities": {
        "0123": "country, city₁, city₂",
        "0": "name₀", "1": "name₁", "2": "name₂", "3": "name₃",
    },
    "one-big-folder": {
        "0123": "everything",
    },
}


def compute_data(kG=2, kS=2, kE=2):
    """Compute χ(A), H(X_A), gap for every scheme and every subset A.

    We also compute, per (scheme, A), the per-fact retrieval breakdown so the
    page can show *why* the extra cost arises.
    """
    sources = [
        ("country", frozenset({0, 1, 2, 3}), kG),
        ("city₁",   frozenset({0, 1}),       kS),
        ("city₂",   frozenset({2, 3}),       kS),
        ("name₀",   frozenset({0}),          kE),
        ("name₁",   frozenset({1}),          kE),
        ("name₂",   frozenset({2}),          kE),
        ("name₃",   frozenset({3}),          kE),
    ]
    where = {
        "smart":             {"country": ["0123"], "city₁": ["01"], "city₂": ["23"],
                              "name₀": ["0"], "name₁": ["1"], "name₂": ["2"], "name₃": ["3"]},
        "duplicate-country": {"country": ["01", "23"], "city₁": ["01"], "city₂": ["23"],
                              "name₀": ["0"], "name₁": ["1"], "name₂": ["2"], "name₃": ["3"]},
        "lump-cities":       {"country": ["0123"], "city₁": ["0123"], "city₂": ["0123"],
                              "name₀": ["0"], "name₁": ["1"], "name₂": ["2"], "name₃": ["3"]},
        "one-big-folder":    {s[0]: ["0123"] for s in sources},
    }

    out = {}
    for scheme, internal in [(s, v[0]) for s, v in SCHEMES.items()]:
        lvm = build_hierarchical_tuple_lvm(internal, kG, kS, kE)
        out[scheme] = {}
        for A in P:
            chi = lvm.conditioned_score(A)
            H = lvm.H_observed(A)
            # per-fact breakdown
            facts = []
            for name, support, k in sources:
                folders = where[scheme][name]
                opened = [f for f in folders if set(map(int, f)) & A]
                needed = bool(support & A)
                facts.append({
                    "name": name, "k": k, "logk": round(math.log(k), 3),
                    "needed": needed, "opened": opened, "n_read": len(opened),
                    "waste": len(opened) - (1 if needed else 0),
                })
            out[scheme][skey(A)] = {
                "chi": round(chi, 4), "H": round(H, 4),
                "gap": round(chi - H, 4),
                "facts": facts,
            }
    return out


def hasse_layout(width=520, height=340):
    levels = {1: [], 2: [], 3: [], 4: []}
    for A in P:
        levels[len(A)].append(A)
    pos = {}
    margin = 38
    for lvl in (4, 3, 2, 1):
        row = levels[lvl]
        y = margin + (4 - lvl) * (height - 2 * margin) / 3
        for k, A in enumerate(row):
            x = margin + (k + 0.5) * (width - 2 * margin) / len(row)
            pos[skey(A)] = (round(x, 1), round(y, 1))
    edges = []
    for A in P:
        for B in P:
            if A < B and len(B) == len(A) + 1:
                edges.append((skey(A), skey(B)))
    return pos, edges


def build_html(kG=2, kS=2, kE=2):
    data = compute_data(kG, kS, kE)
    pos, edges = hasse_layout()
    payload = {
        "subsets": [skey(A) for A in P],
        "labels": {skey(A): slabel(A) for A in P},
        "pos": pos, "edges": edges,
        "data": data,
        "schemes": list(SCHEMES.keys()),
        "descriptions": {s: d for s, (_, d) in SCHEMES.items()},
        "placements": PLACEMENT,
        "params": {"kG": kG, "kS": kS, "kE": kE,
                   "Hcountry": round(math.log(kG), 3),
                   "Hcity": round(math.log(kS), 3),
                   "Hname": round(math.log(kE), 3)},
        "maxGap": round(max(d["gap"] for s in data.values() for d in s.values()), 4),
    }
    return TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))


TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8">
<title>Where should shared information live?</title>
<style>
  body { font-family: Georgia, 'Times New Roman', serif; max-width: 860px;
         margin: 2em auto; padding: 0 1.5em; color: #222; line-height: 1.65;
         font-size: 17px; }
  h1 { font-size: 1.6em; margin-bottom: 0.1em; }
  h2 { font-size: 1.2em; margin-top: 2.2em; }
  .sub { color: #777; }
  .box { background: #faf8f2; border: 1px solid #e8e2d0; border-radius: 6px;
         padding: 1em 1.2em; margin: 1.2em 0; }
  .box.blue { background: #f0f5fc; border-color: #d0dff5; }
  .box.green { background: #f0f9f4; border-color: #cce8d8; }
  .people { display: flex; gap: 1em; justify-content: center; margin: 1em 0; }
  .person { border: 2px solid #888; border-radius: 8px; padding: 0.6em 0.9em;
            font-family: -apple-system, sans-serif; font-size: 13px;
            background: #fff; min-width: 110px; }
  .person .num { font-weight: bold; font-size: 15px; color: #06c; }
  .person .field { color: #555; }
  .person .val { font-weight: 600; }
  .controls { display: flex; gap: 0.5em; flex-wrap: wrap; align-items: center;
              margin: 1em 0; font-family: -apple-system, sans-serif; font-size: 14px; }
  .controls button { padding: 6px 12px; border: 1px solid #aaa; background: #fff;
                     border-radius: 5px; cursor: pointer; font-size: 14px; }
  .controls button:hover { background: #f0f0f0; }
  .controls button.active { background: #06c; color: #fff; border-color: #06c; }
  .scheme-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5em;
                 margin: 1.5em 0; }
  @media (max-width: 720px) { .scheme-grid { grid-template-columns: 1fr; } }
  .scheme { border: 1px solid #ddd; border-radius: 8px; padding: 1em; }
  .scheme h3 { margin: 0 0 0.3em; font-family: -apple-system, sans-serif;
               font-size: 1.05em; }
  .scheme .desc { font-size: 0.88em; color: #555; min-height: 4em; }
  .scheme .verdict { font-family: -apple-system, sans-serif; font-size: 14px;
                     margin-top: 0.6em; padding: 0.5em 0.7em; border-radius: 5px; }
  .scheme .verdict.zero { background: #e8f5e8; }
  .scheme .verdict.bad  { background: #fdecea; }
  svg { display: block; margin: 0 auto; }
  .node { stroke: #666; stroke-width: 1.2; cursor: pointer; }
  .node.query { stroke: #06c; stroke-width: 3; }
  .node.opened { stroke: #c00; stroke-width: 2.5; stroke-dasharray: 3 2; }
  .node-label { font: 9px -apple-system, sans-serif; text-anchor: middle;
                dominant-baseline: central; pointer-events: none; fill: #222;
                font-weight: 500; }
  .latent-label { font: 9px -apple-system, sans-serif; text-anchor: middle;
                  fill: #06c; font-weight: 600; pointer-events: none; }
  .edge { stroke: #ddd; stroke-width: 1; }
  table.bd { border-collapse: collapse; font: 13px -apple-system, sans-serif;
             margin: 0.5em 0; width: 100%; }
  table.bd th, table.bd td { padding: 4px 8px; text-align: left;
                              border-bottom: 1px solid #eee; }
  table.bd th { color: #666; font-weight: 600; }
  table.bd .num { text-align: right; }
  table.bd tr.waste { background: #fff5f0; }
  table.bd tr.total { font-weight: bold; border-top: 2px solid #888; }
  .filing { margin: 1.4em 0; }
  .filing h4 { margin: 0 0 0.4em; font: 600 15px -apple-system, sans-serif; }
  .filing h4 code { font-size: 14px; }
  .filing .why { font-size: 0.9em; color: #555; margin: 0 0 0.6em; }
  .folders { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end;
             font: 12px -apple-system, sans-serif; }
  .folder { background: #fdf6e3; border: 1px solid #d4b85a; border-radius: 0 4px 4px 4px;
            padding: 8px 11px 7px; position: relative; min-width: 64px; margin-top: 14px; }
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
  .folders .ellipsis { color: #999; align-self: center; padding: 0 4px; }
  .tooltip { position: fixed; background: #222; color: #fff; padding: 6px 10px;
             border-radius: 4px; font: 12px -apple-system, sans-serif;
             pointer-events: none; opacity: 0; transition: opacity 0.1s;
             z-index: 10; white-space: pre; }
  details summary { cursor: pointer; color: #06c; font-weight: 600;
                    font-family: -apple-system, sans-serif; }
</style></head>
<body>

<h1>Where should shared information live?</h1>
<p class="sub">A filing-cabinet puzzle that turns out to be about
information theory.</p>

<h2>Four people, three facts each</h2>

<p>Alice, Bob, Carol, and Dave each carry an ID card. Every card lists three
facts: the person's <b>country</b>, their <b>city</b>, and their <b>name</b>.
All four happen to be from the same country. Alice and Bob share a city; so
do Carol and Dave.</p>

<div class="people">
  <div class="person"><span class="num">0 · Alice</span><br>
    <span class="field">country:</span> <span class="val c-country">?</span><br>
    <span class="field">city:</span> <span class="val c-city1">?</span><br>
    <span class="field">name:</span> <span class="val">Alice</span></div>
  <div class="person"><span class="num">1 · Bob</span><br>
    <span class="field">country:</span> <span class="val c-country">?</span><br>
    <span class="field">city:</span> <span class="val c-city1">?</span><br>
    <span class="field">name:</span> <span class="val">Bob</span></div>
  <div class="person"><span class="num">2 · Carol</span><br>
    <span class="field">country:</span> <span class="val c-country">?</span><br>
    <span class="field">city:</span> <span class="val c-city2">?</span><br>
    <span class="field">name:</span> <span class="val">Carol</span></div>
  <div class="person"><span class="num">3 · Dave</span><br>
    <span class="field">country:</span> <span class="val c-country">?</span><br>
    <span class="field">city:</span> <span class="val c-city2">?</span><br>
    <span class="field">name:</span> <span class="val">Dave</span></div>
</div>

<p>You don't know the actual values yet — they'll be drawn at random. Suppose
there are <span id="kG">?</span> equally likely countries,
<span id="kS">?</span> equally likely cities per pair, and
<span id="kE">?</span> equally likely names per person.</p>

<div class="box blue">
<b>The one bit of information theory you need.</b>
If a fact has <i>k</i> equally likely outcomes, it takes <b>log&nbsp;k</b> "units"
to write it down. (With log base 2 the units are bits; we'll use natural log,
so the units are <i>nats</i>, but the idea is the same.) This number is called
the <b>entropy</b> of the fact. Here:
H(country)&nbsp;=&nbsp;<span id="Hcountry">?</span>,
H(city)&nbsp;=&nbsp;<span id="Hcity">?</span>,
H(name)&nbsp;=&nbsp;<span id="Hname">?</span> nats.
</div>

<h2>The filing problem</h2>

<p>You're going to file these facts in a cabinet. The cabinet has one folder
for every possible <i>group of people</i> — a folder labeled {0,1,2,3} for
"everyone," a folder {0,1} for "Alice and Bob," a folder {2} for "just Carol,"
and so on. Fifteen folders in all. You may leave any folder empty.</p>

<p>Later, a colleague will pick some group of people A and ask: <i>"what's on
the cards of the people in A?"</i> To answer, they open <b>every folder whose
label overlaps A</b> and read out whatever's inside. (Why those folders?
Because a folder labeled B is supposed to hold facts relevant to the people in
B — if B overlaps A, it might hold something they need.)</p>

<p>The <b>cost</b> of answering is the total entropy of everything they read.
A good filing scheme makes this cost small <b>no matter which A they pick</b>.</p>

<div class="box">
<b>The minimum possible cost</b> for a question about A is just H(cards in A) —
the entropy of the answer itself. You can never do better than that. The
<b>extra cost</b> is how much more you end up reading: it's zero if your
filing is perfect for that question, and positive if you read something
irrelevant or read the same fact twice.
</div>

<h2>Four ways to file</h2>

<p>Here are four reasonable-sounding filing schemes. Each picture shows only
the <i>non-empty</i> folders. The tab is the folder's label (which people
it's nominally about). Inside, each fact is shown with a small note saying
who it <i>actually</i> applies to — that's part of what gets written down,
since otherwise you couldn't tell whose city is whose.</p>

<div class="filing">
  <h4><code>smart</code> — every fact filed under exactly the people it applies to</h4>
  <div class="folders">
    <div class="folder"><span class="tab">{0,1,2,3}</span>
      <div class="item"><span class="fact">country</span><span class="who">for 0,1,2,3</span></div></div>
    <div class="folder"><span class="tab">{0,1}</span>
      <div class="item"><span class="fact">city₁</span><span class="who">for 0,1</span></div></div>
    <div class="folder"><span class="tab">{2,3}</span>
      <div class="item"><span class="fact">city₂</span><span class="who">for 2,3</span></div></div>
    <div class="folder"><span class="tab">{0}</span>
      <div class="item"><span class="fact">name₀</span><span class="who">for 0</span></div></div>
    <div class="folder"><span class="tab">{1}</span>
      <div class="item"><span class="fact">name₁</span><span class="who">for 1</span></div></div>
    <div class="folder"><span class="tab">{2}</span>
      <div class="item"><span class="fact">name₂</span><span class="who">for 2</span></div></div>
    <div class="folder"><span class="tab">{3}</span>
      <div class="item"><span class="fact">name₃</span><span class="who">for 3</span></div></div>
  </div>
  <p class="why">Each fact's "for …" matches its folder's tab exactly. Seven
  facts, seven folders, nothing duplicated, nothing mislabeled.</p>
</div>

<div class="filing">
  <h4><code>duplicate-country</code> — skip the top folder, copy the country down</h4>
  <div class="folders">
    <div class="folder"><span class="tab">{0,1}</span>
      <div class="item dup"><span class="fact">country</span><span class="who">for 0,1,2,3</span></div>
      <div class="item"><span class="fact">city₁</span><span class="who">for 0,1</span></div></div>
    <div class="folder"><span class="tab">{2,3}</span>
      <div class="item dup"><span class="fact">country</span><span class="who">for 0,1,2,3</span></div>
      <div class="item"><span class="fact">city₂</span><span class="who">for 2,3</span></div></div>
    <div class="folder"><span class="tab">{0}</span>
      <div class="item"><span class="fact">name₀</span><span class="who">for 0</span></div></div>
    <span class="ellipsis">…</span>
    <div class="folder"><span class="tab">{3}</span>
      <div class="item"><span class="fact">name₃</span><span class="who">for 3</span></div></div>
  </div>
  <p class="why">"Why have a separate folder just for the country? I'll write
  it on each city folder." Now <span style="color:#c0392b;font-weight:600">country
  appears twice ⎘</span> — same fact, two copies. Any question that opens
  both city folders pays for it twice.</p>
</div>

<div class="filing">
  <h4><code>lump-cities</code> — keep the top folder, but stuff the cities into it too</h4>
  <div class="folders">
    <div class="folder"><span class="tab">{0,1,2,3}</span>
      <div class="item"><span class="fact">country</span><span class="who">for 0,1,2,3</span></div>
      <div class="item misfit"><span class="fact">city₁</span><span class="who">for 0,1 ⚠</span></div>
      <div class="item misfit"><span class="fact">city₂</span><span class="who">for 2,3 ⚠</span></div></div>
    <div class="folder"><span class="tab">{0}</span>
      <div class="item"><span class="fact">name₀</span><span class="who">for 0</span></div></div>
    <div class="folder"><span class="tab">{1}</span>
      <div class="item"><span class="fact">name₁</span><span class="who">for 1</span></div></div>
    <div class="folder"><span class="tab">{2}</span>
      <div class="item"><span class="fact">name₂</span><span class="who">for 2</span></div></div>
    <div class="folder"><span class="tab">{3}</span>
      <div class="item"><span class="fact">name₃</span><span class="who">for 3</span></div></div>
  </div>
  <p class="why">"I'll keep all the shared stuff together at the top." Nothing
  is duplicated — but look at the top folder: it's labeled {0,1,2,3} yet
  contains <span style="color:#d68910;font-weight:600">city₂, which is only
  for 2,3 ⚠</span>. The label over-promises. Asking about Alice opens this
  folder and reads city₂ even though it's irrelevant to her.</p>
</div>

<div class="filing">
  <h4><code>one-big-folder</code> — just put everything in one place</h4>
  <div class="folders">
    <div class="folder"><span class="tab">{0,1,2,3}</span>
      <div class="item"><span class="fact">country</span><span class="who">for 0,1,2,3</span></div>
      <div class="item misfit"><span class="fact">city₁</span><span class="who">for 0,1 ⚠</span></div>
      <div class="item misfit"><span class="fact">city₂</span><span class="who">for 2,3 ⚠</span></div>
      <div class="item misfit"><span class="fact">name₀</span><span class="who">for 0 ⚠</span></div>
      <div class="item misfit"><span class="fact">name₁</span><span class="who">for 1 ⚠</span></div>
      <div class="item misfit"><span class="fact">name₂</span><span class="who">for 2 ⚠</span></div>
      <div class="item misfit"><span class="fact">name₃</span><span class="who">for 3 ⚠</span></div></div>
  </div>
  <p class="why">The extreme case. Six of the seven facts have a "for …" that's
  narrower than the folder's tab. This is also what you get if you "compress"
  the four cards together as tightly as possible — optimal if you always ask
  about everyone, wasteful for anything smaller.</p>
</div>

<p>So there are exactly two ways to go wrong: a fact can be
<span style="color:#c0392b;font-weight:600">copied into several folders ⎘</span>
(filed too low), or it can sit in a
<span style="color:#d68910;font-weight:600">folder whose label is broader than
the fact's actual scope ⚠</span> (filed too high). The <code>smart</code>
scheme is the only one that does neither. All four schemes are <i>complete</i>
— you can always reconstruct any card from the folders that mention it — the
question is how much extra you read along the way.</p>

<h2>Try it: pick a question</h2>

<p>Click a question, then see how each of four filing schemes handles it.
Folders with a <span style="border:2.5px dashed #c00; padding:0 4px; border-radius:3px">red dashed
outline</span> are the ones that get opened. The
<span style="border:3px solid #06c; padding:0 4px; border-radius:3px">blue
outline</span> marks A itself.</p>

<div class="controls" id="qbuttons">
  <span>Ask about:</span>
  <button data-q="0">just Alice {0}</button>
  <button data-q="01">Alice &amp; Bob {0,1}</button>
  <button data-q="02">Alice &amp; Carol {0,2}</button>
  <button data-q="012">Alice, Bob, Carol {0,1,2}</button>
  <button data-q="0123">everyone {0,1,2,3}</button>
</div>

<div class="scheme-grid" id="schemes"></div>

<div class="box green">
<b>What you should notice.</b>
<ul>
<li><b><code>smart</code></b> has zero extra cost on <i>every</i> question.
Each fact lives in exactly one folder, labeled with exactly the people it
applies to.</li>
<li><b><code>duplicate-country</code></b> is fine for questions inside one
city-pair, but ask about Alice <i>and</i> Carol and you read the country
twice. <b>Filing too low → duplication.</b></li>
<li><b><code>lump-cities</code></b> is fine for questions spanning both
city-pairs, but ask about just Alice and you also read Carol's city.
<b>Filing too high → irrelevance.</b></li>
<li><b><code>one-big-folder</code></b> is the extreme case of filing too high.
It's only efficient if you always ask about everyone.</li>
</ul>
The smart scheme is the <i>only</i> one with zero extra cost everywhere — and
that's not a coincidence. It's a theorem: shared information has exactly one
right level to live at, namely the set of everyone it applies to.
</div>

<h2>The full picture</h2>

<p>Here's the extra cost for <i>every</i> possible question, color-coded
(white = zero, redder = more waste). Each diagram is the same fifteen folders;
the only thing that changes is what's filed where.</p>

<div class="scheme-grid" id="heatmaps"></div>

<details><summary>Where does this come from?</summary>
<div class="box">
This is a toy version of a construction from
<a href="https://www.sameisenstat.net/doc/condensation-25-07.pdf">Sam Eisenstat's
<i>Condensation</i></a>. In the paper's language: the cards X₀…X₃ are
<i>observed variables</i>, the folders hold <i>latent variables</i> Y<sub>A</sub>,
the cost is the <i>conditioned score</i> χ(A), the minimum is H(X<sub>A</sub>),
and the "smart" scheme is a <i>perfect condensation</i>. The point of the
paper is that any two perfect condensations of the same data must agree on
where the shared information lives — so this filing structure is, in a precise
sense, a property of the data and not of who's doing the filing.
</div>
</details>

<div class="tooltip" id="tt"></div>

<script>
const D = __PAYLOAD__;
const NAMES = {"0":"Alice","1":"Bob","2":"Carol","3":"Dave"};
let currentQ = "02";

["kG","kS","kE","Hcountry","Hcity","Hname"].forEach(k =>
  document.getElementById(k).textContent = D.params[k]);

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

function overlaps(a, b) {
  for (const ch of a) if (b.includes(ch)) return true;
  return false;
}

function drawLattice(scheme, opts) {
  const W = 380, H = 280, R = 15;
  const sx = W/520, sy = H/340;
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (const [a,b] of D.edges) {
    const [x1,y1] = D.pos[a], [x2,y2] = D.pos[b];
    svg += `<line class="edge" x1="${x1*sx}" y1="${y1*sy}" x2="${x2*sx}" y2="${y2*sy}"/>`;
  }
  for (const k of D.subsets) {
    const [px,py] = D.pos[k]; const x = px*sx, y = py*sy;
    const d = D.data[scheme][k];
    let cls = "node", fill = "#fff";
    if (opts.heatmap) fill = gapColor(d.gap);
    if (opts.query) {
      if (k === opts.query) cls += " query";
      else if (overlaps(k, opts.query)) cls += " opened";
    }
    const stored = D.placements[scheme][k];
    if (stored && !opts.heatmap) fill = "#f0f5fc";
    svg += `<circle class="${cls}" cx="${x}" cy="${y}" r="${R}" fill="${fill}"
             data-scheme="${scheme}" data-key="${k}"/>`;
    svg += `<text class="node-label" x="${x}" y="${y}">${D.labels[k]}</text>`;
    if (stored)
      svg += `<text class="latent-label" x="${x}" y="${y - R - 5}">${stored}</text>`;
  }
  svg += "</svg>";
  return svg;
}

function breakdown(scheme, q) {
  const d = D.data[scheme][q];
  let h = `<table class="bd"><tr><th>fact</th><th>needed?</th>
           <th>folders read from</th><th class="num">cost</th></tr>`;
  let total = 0;
  for (const f of d.facts) {
    if (f.n_read === 0 && !f.needed) continue;
    const cost = f.n_read * f.logk;
    total += cost;
    const cls = f.waste > 0 ? "waste" : "";
    const folders = f.opened.map(o => D.labels[o]).join(", ") || "—";
    const note = f.waste > 0
      ? (f.needed ? ` <span style="color:#c00">(read ${f.n_read}×)</span>`
                  : ` <span style="color:#c00">(not needed!)</span>`)
      : "";
    h += `<tr class="${cls}"><td>${f.name}${note}</td>
          <td>${f.needed ? "yes" : "no"}</td>
          <td>${folders}</td>
          <td class="num">${cost.toFixed(2)}</td></tr>`;
  }
  h += `<tr class="total"><td colspan="3">total cost</td>
        <td class="num">${total.toFixed(2)}</td></tr>`;
  h += `<tr><td colspan="3" style="color:#666">minimum (entropy of the answer)</td>
        <td class="num" style="color:#666">${d.H.toFixed(2)}</td></tr>`;
  h += `<tr class="total"><td colspan="3">extra cost</td>
        <td class="num">${d.gap.toFixed(2)}</td></tr>`;
  h += "</table>";
  return h;
}

function renderSchemes() {
  const grid = document.getElementById("schemes");
  grid.innerHTML = "";
  for (const s of D.schemes) {
    const d = D.data[s][currentQ];
    const card = document.createElement("div");
    card.className = "scheme";
    const verdict = d.gap < 1e-6
      ? `<div class="verdict zero">✓ <b>No waste</b> on this question.</div>`
      : `<div class="verdict bad">✗ <b>${d.gap.toFixed(2)} nats wasted</b> on this question.</div>`;
    card.innerHTML = `<h3><code>${s}</code></h3>
      <div class="desc">${D.descriptions[s]}</div>
      ${drawLattice(s, {query: currentQ})}
      ${verdict}
      <details><summary>cost breakdown</summary>${breakdown(s, currentQ)}</details>`;
    grid.appendChild(card);
  }
}

function renderHeatmaps() {
  const grid = document.getElementById("heatmaps");
  for (const s of D.schemes) {
    const card = document.createElement("div");
    card.className = "scheme";
    card.innerHTML = `<h3><code>${s}</code></h3>
      ${drawLattice(s, {heatmap: true})}`;
    grid.appendChild(card);
  }
}

document.querySelectorAll("#qbuttons button").forEach(b => {
  b.addEventListener("click", () => {
    currentQ = b.dataset.q;
    document.querySelectorAll("#qbuttons button").forEach(x =>
      x.classList.toggle("active", x === b));
    renderSchemes();
    attachTooltips();
  });
});

const tt = document.getElementById("tt");
function attachTooltips() {
  document.querySelectorAll("circle.node").forEach(el => {
    el.onmousemove = ev => {
      const s = el.dataset.scheme, k = el.dataset.key;
      const d = D.data[s][k];
      const stored = D.placements[s][k] || "(empty)";
      tt.innerHTML = `folder ${D.labels[k]}\nholds: ${stored}\n` +
        `extra cost if asked about ${D.labels[k]}: ${d.gap.toFixed(2)} nats`;
      tt.style.opacity = 1;
      tt.style.left = (ev.clientX + 12) + "px";
      tt.style.top = (ev.clientY + 12) + "px";
    };
    el.onmouseleave = () => tt.style.opacity = 0;
  });
}

// init
document.querySelector('#qbuttons button[data-q="02"]').classList.add("active");
renderSchemes();
renderHeatmaps();
attachTooltips();
</script>
</body></html>
"""


def main():
    html = build_html(kG=2, kS=2, kE=2)

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="condensation_intro.html",
                    help="where to write the self-contained HTML page")
    out = ap.parse_args().out
    with open(out, "w") as f:
        f.write(html)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
