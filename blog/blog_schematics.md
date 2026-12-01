# Schematics for the blog post

Two diagrams. Spec first, then a first matplotlib pass in `blog_schematics.py`.

---

## Schematic A — facts, scopes, and the score

**Goal:** make "a representation = facts + scopes; the score = bits read for a
query" land in one picture, *before* any model or SAE shows up.

**Layout** (left → right, three columns):

```
  observations           the representation              a query
  ┌──┐ ┌──┐ ┌──┐         ┌──────────────────┐           "tell me about {1,2}"
  │X₁│ │X₂│ │X₃│         │ fact: topic      │
  └──┘ └──┘ └──┘         │ scope: {1,2,3}  ─┼──┐               ↓
                         ├──────────────────┤  │   read every fact whose
                         │ fact: which₁     │  │   scope overlaps {1,2}:
                         │ scope: {1}      ─┼──┤
                         ├──────────────────┤  ├──→  topic   (1 bit)  ✓
                         │ fact: which₂     │  │     which₁  (1 bit)  ✓
                         │ scope: {2}      ─┼──┘     which₂  (1 bit)  ✓
                         ├──────────────────┤        which₃  ✗ (scope {3})
                         │ fact: which₃     │
                         │ scope: {3}       │        χ({1,2}) = 3 bits
                         └──────────────────┘        H(X₁,X₂) = 3 bits  ✓ perfect
```

**Variants** (could be a small-multiple or an interactive toggle):
- *oracle* (above): topic at {1,2,3} → χ = H everywhere.
- *misfiled*: topic at {2,3}, X₁ stored whole at {1}. Same query reads
  4 bits (topic baked into X₁ + topic again from {2,3}). Show the duplicate
  in red.
- *trivial*: no shared facts. Same query reads 4 bits.

**Design notes:**
- Don't draw the full lattice. Three observations, four facts, one query —
  that's the whole picture.
- The "scope" arrow connects each fact to the X_i it's about. Color-code:
  scope-{1,2,3} fact spans all three; scope-{1} only touches X₁.
- The score box on the right is a literal sum. Make the ✓/✗ explicit.

---

## Schematic B — the full pipeline

**Goal:** show every step from text to score, with the two swept parameters
(rate r, budget M) called out.

**Layout** (left → right flow, ~7 boxes):

```
 ┌────────────┐   ┌────────┐   ┌──────────┐   ┌──────────────┐
 │ text       │   │ small  │   │ residual │   │ decompose    │
 │ "once upon │ → │   LM   │ → │ stream   │ → │ (SAE/PCA/..) │
 │  a time …" │   │        │   │ @ last   │   │  → K feats   │
 └────────────┘   └────────┘   │ position │   └──────┬───────┘
                               └──────────┘          │
              ┌──────────────────────────────────────┘
              ▼
 ┌──────────────┐   ┌────────────┐   ┌────────────┐   ┌──────────┐
 │ binarize @ r │   │ MI-tag     │   │ keep top-M │   │ build    │
 │ ON = top-r%  │ → │ scope =    │ → │ by ΣMI     │ → │ (fact,   │ → χ(A)
 │  ◄── sweep r │   │ {i:MIᵢ>τ}  │   │  ◄── M=4,8 │   │  scope)  │
 └──────────────┘   └────────────┘   └────────────┘   │  list    │
                                                      └──────────┘
                                          report:  min over r of agg Δχ
```

**Design notes:**
- The two boxes with ◄── are the swept parameters. Maybe highlight them
  (different border).
- "decompose" is where SAE vs PCA differ — could show three parallel arrows
  out of that box, rejoining at "binarize".
- The output is a single number per (method, r, M); the figure that follows
  this schematic is `chi_vs_rate.png`.
- Optional callout under MI-tag: "open question: MI vs attribution" (links to
  the §4 discussion).

---

## What each schematic links to in the text

| schematic | sits before | replaces text |
|---|---|---|
| A | §3 (three filings) | the three `*[figure: …]*` placeholders |
| B | §5 (real text) | the prose paragraph "decompose three ways and tag" |

The §3 figure variants (oracle/misfiled/trivial) could be one row of three
small panels, all using schematic-A's layout with different fact placements.
