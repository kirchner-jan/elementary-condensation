# Elementary Condensation — Blog Post Work Package

*Curated from the full research log (`condensation_work_package.md` §8.1-8.17).
Only what the post needs; dead ends and superseded results cut.*

---

## The post's claim, in one paragraph

Condensation (Eisenstat 2025) gives a yardstick for **(fact, scope)** assignments:
χ(A) = bits read to answer "tell me about subset A." An SAE gives you facts but
not scopes; we assign scopes by MI, discretize at a swept ON-rate, and report
each method's **minimum χ over rate**. On a ground-truth toy with sparse binary
factors, SAE reaches 86% of oracle and the score's argmin lands on the true
factor rate; on TinyStories SAE wins at both model scales. **On GPT-2 induction,
PCA wins** — the shared fact there is a 50-way categorical, and PCA's coarse
cuts encode it better than SAE's near-one-hots. The score is not "SAE always
wins"; it's measuring whether the decomposition's bias matches the data's
factor structure, and it correctly distinguishes the regimes.

## The §8.18f synthesis table

| GPT-2 dataset | shared-fact type | who wins | gap (bits) |
|---|---|---|---:|
| superposition toy | sparse binary, p=15% | **SAE** | +1.88 |
| TinyStories (small LM) | sparse template-like | **SAE** | +0.40 |
| TinyStories (GPT-2) | sparse template-like | **SAE** | +0.19 |
| induction (50-word pool) | 50-way categorical, exact-equality | **PCA** | −0.34 |
| induction (8-word pool) | 8-way categorical | **PCA** | −0.10 |
| OpenWebText | none (random windows) | — | ~0 |
| templated | independent slots | — | ~0 |
| arithmetic | model can't do task (0.7% acc, 11% with 3-shot) | — | ~0 |

---

## Narrative arc → evidence → figure → script

| § | claim | evidence | figure | script / data |
|---|---|---|---|---|
| 2 | a representation = facts + scopes; χ = bits read per query | definitional | **schematic A** | `blog_schematics.py:schematic_A` |
| 3 | the same data, three filings: oracle perfect, misfiled pays 1 bit at exactly the spanning subsets | exact 4-bit toy | schematic A ×3 + `topic_scores` | `blog_data.json:topic_model_scores` |
| 4 | a model finds the right fact; attribution gives the wrong scope; MI gives the right one | trained 3-token LM, attribution→{2,3}, MI→{1,2,3} | (reuse schematic A misfiled) | `toy_transformer_condensation.py`, `toy_transformer_v3_tagging.py` |
| 5 | on real text + a controlled toy, SAE's min-over-rate χ is lowest | toy: SAE −3.22 vs oracle −3.74; TS: SAE −0.38 vs PCA −0.02; GPT-2: pending | **schematic B** + **`chi_vs_rate`** | `blog_data.json:chi_vs_rate`; scripts: `superposition_toy.py`, `threshold_sweep.py`, `gpt2_condensation.py` |
| 5 | SAE's top feature is a story-level concept; auto-interp confirms | k=227 "once upon a time there was a", bal-acc 0.95 | `autointerp` | `tinystories_autointerp.py`, `blog_data.json:autointerp` |
| 6 | what we don't know: does the score reward concepts or just lattice-spread? scope assignment is open | (honest close) | — | `pipeline_walkthrough.md` summary |

Supporting (probably not in main text, maybe appendix/footnote):
- `tag_hist` — SAE features span tag sizes 0-8, PCA/random don't (TinyStories)
- `toy_recovery` — SAE-L1 recovers 6/7 factors at >0.90 alignment, PCA stays at ~0.6

---

## Figures (all in `figs/`, regenerate via `python blog_figures.py`)

| file | purpose | status |
|---|---|---|
| `schematic_A_{oracle,misfiled,trivial}.png` | the §2-3 conceptual picture | first pass; layout needs polish |
| `schematic_B_pipeline.png` | the §5 pipeline, swept params highlighted | first pass |
| `chi_vs_rate.png` | **the headline result** — three panels, min-over-rate | toy+TS final; GPT-2 panel pending low-rate run |
| `topic_scores.png` | §3's three filings, gap per subset | done |
| `tag_hist.png` | lattice distribution of features | done |
| `toy_recovery.png` | bar chart: SAE de-mixes, PCA doesn't | done |
| `autointerp.png` | bal-acc bars, SAE above chance | done |

---

## Data file

`blog_data.json` — every number the figures need. **The single source of truth**;
edit it and re-run `blog_figures.py` to iterate. Sections:
`chi_vs_rate.{toy,tinystories,gpt2}`, `toy_recovery`, `toy_scope_recovery`,
`tag_size_hist`, `autointerp`, `topic_model_scores`, `colors`.

---

## Scripts (only the load-bearing ones)

| script | purpose | runtime |
|---|---|---|
| `condensation.py` | core LVM + scoring; χ, H_cond, powerset utilities | library |
| `tinystories_condensation.py` | the shared estimator + tagging utilities | library |
| `toy_transformer_condensation.py` | §4's 3-token LM | ~5s |
| `toy_transformer_v3_tagging.py` | §4's MI-vs-attribution comparison | ~2min |
| `superposition_toy.py` | §5 ground-truth toy + min-over-rate | ~5min |
| `threshold_sweep.py` | §5 TinyStories min-over-rate | ~8min |
| `gpt2_condensation.py --stage analyze` | §5 GPT-2 min-over-rate | ~80min |
| `tinystories_autointerp.py` | §5 auto-interp scoring | ~5min + LLM calls |
| `blog_figures.py` | generate all figures from JSON | <2s |
| `blog_schematics.py` | generate schematics A and B | <2s |
| `render_essay.py` | markdown → styled HTML for essay/pipeline docs | <1s |

---

## Prose drafts

| file | status |
|---|---|
| `essay_elementary_condensation.md` | §1-4 redrafted around fact+scope; §5-6 still need updating to min-over-rate. ~2250 words. |
| `pipeline_walkthrough.md` | every step + ✅/⚠️/❓ choice flags; updated for min-over-rate |
| `blog_schematics.md` | design spec + ASCII mockups for both schematics |

---

## What's cut from the full research log

- §8.7-8.10 median-binarization results (superseded by §8.17 min-over-rate)
- §8.9 ICA detour + the plug-in/param estimator drama (footnote material at most)
- §8.12-8.16 GPT-2 caveat ablations (subsumed by §8.17's GPT-2 row)
- §3.1-3.5 "translation challenges" (now answered or footnotes)
- All HTML report iterations except the current `tinystories.html`

---

## Open before publish

- [x] GPT-2 dataset sweep → in `blog_data.json` (7 settings, §8.18a-f synthesis table)
- [ ] essay §5-6 redraft: replace median result with min-over-rate; add the
      §8.18f table; reframe §6 around "the score distinguishes regimes" (not
      "SAE wins")
- [ ] schematic A layout polish (scope arrows tangled)
- [ ] closing line for the essay
- [ ] decide which GPT-2 panels make the headline figure (recommend: toy,
      TS-small, GPT-2/TS, GPT-2/induction — shows both directions)
