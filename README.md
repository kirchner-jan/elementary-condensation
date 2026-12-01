# Elementary condensation

Code for scoring learned features with Sam Eisenstat's *condensation* framework
([Condensation: a theory of concepts](https://www.sameisenstat.net/doc/condensation-25-07.pdf), 2025).

A condensation of observations X_1 … X_N is a set of latent variables Y_A, each
"filed" at the subset A of observations it is about. A good filing lets you answer
questions about any subset of observations without reading irrelevant latents.
This repository turns that idea into a number, the conditioned score χ, and uses it
to compare decompositions of a language model's residual stream: sparse autoencoders
(SAEs), PCA, ICA and random projections. Each feature is binarized, tagged with the
token positions it carries information about (by mutual information), and the
resulting filing is scored against the data.

## Headline result

The score does not say "SAEs always win". It measures whether a decomposition's
bias matches the factor structure of the data:

| setting | shared-fact type | who wins | gap |
|---|---|---|---:|
| ground-truth toy | sparse binary | **SAE** | +1.88 |
| TinyStories | sparse template | **SAE** | +0.40 / +0.19 |
| GPT-2 induction | high-cardinality categorical | **PCA** | −0.34 / −0.10 |
| OpenWebText / templated / arithmetic | none / independent / model can't | — | ~0 |

The full research log, including every intermediate result, is in
[`docs/condensation_work_package.md`](docs/condensation_work_package.md), and every
choice in the pipeline (with how principled it is) is listed in
[`docs/pipeline_walkthrough.md`](docs/pipeline_walkthrough.md).

## Layout

```
pipeline/
  condensation.py                     core framework: discrete latent variable models, χ scoring, worked examples
  tinystories_condensation.py         train a small LM on TinyStories, fit SAE/PCA/ICA/random, MI-tag, score
                                      (also the shared estimator and tagging utilities the other scripts import)
  gpt2_condensation.py                the same pipeline on GPT-2-small (OpenWebText, TinyStories, templated,
                                      arithmetic and induction datasets)
  superposition_toy.py                ground-truth toy: known factors in superposition, SAE vs PCA recovery
  threshold_sweep.py                  binarization-threshold sweep on the TinyStories big model
  toy_transformer_condensation.py     worked micro-example: 3-token topic model, one-layer transformer
  toy_transformer_condensation_v2.py  6-token model with two nested factors (genre, style)
  toy_transformer_v3_tagging.py       tagging-method ablation on the v2 toy (MI vs attribution)
  tinystories_autointerp.py           neuron-explainer-style auto-interpretability scoring of features
  gpt2_autointerp.py                  the same for GPT-2 features
explorers/
  condensation_explorer_intro.py      interactive HTML page: undergraduate-level filing-cabinet introduction
  condensation_explorer_llm.py        interactive HTML page: the toy language model result
  condensation_explorer_v2.py         interactive HTML page: 8-variable hierarchy, closed-form gap formula
  condensation_explorer_tinystories.py  interactive HTML page for the TinyStories results
blog/
  blog_data.json                      every number used in the write-up
  blog_figures.py, blog_schematics.py regenerate the figures into blog/figs/
  figs/                               the rendered figures and schematics (PNG)
  render_essay.py                     markdown → styled HTML for the essay, walkthrough and blog notes
  essay_elementary_condensation.md    essay draft
  blog_work_package.md, blog_schematics.md
docs/
  condensation_work_package.md        full research log
  pipeline_walkthrough.md             step-by-step pipeline with every choice flagged
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The language-model experiments expect a GPU (they fall back to CPU, slowly). The
toy experiments run on a laptop.

Outputs (activations, SAEs, result pickles) are written under
`$CONDENSATION_OUT_ROOT` (default: your home directory), one folder per experiment
variant, for example `~/condensation_out`, `~/condensation_out_big` and
`~/condensation_out_gpt2_induction_p50`.

## Running the experiments

Scripts import each other by file name, so run them as `python pipeline/<script>.py`.

**Toy models (minutes, CPU is fine)**

```bash
python pipeline/condensation.py                     # worked examples of the core framework
python pipeline/toy_transformer_condensation.py     # 3-token topic model
python pipeline/toy_transformer_v3_tagging.py       # 6-token two-factor model, tagging ablation
python pipeline/superposition_toy.py                # ground truth in superposition
```

**TinyStories**

```bash
python pipeline/tinystories_condensation.py --stage both          # 2-layer model, word tokens
python pipeline/tinystories_condensation.py --stage both --big    # 4-layer, d=256 model
python pipeline/threshold_sweep.py                                # needs the --big run
```

**GPT-2-small**

```bash
python pipeline/gpt2_condensation.py --stage all                          # OpenWebText windows
python pipeline/gpt2_condensation.py --stage all --aligned                # sentence-aligned windows
python pipeline/gpt2_condensation.py --stage all --dataset tinystories
python pipeline/gpt2_condensation.py --stage all --dataset templated
K_SHOTS=3 python pipeline/gpt2_condensation.py --stage all --dataset arithmetic
POOL_SIZE=50 python pipeline/gpt2_condensation.py --stage all --dataset induction
```

`--stage` can also be `train`, `sae` or `analyze` to run one step at a time, and
`--n` changes the window length.

**Auto-interpretability** (calls Claude through the Anthropic API; set
`ANTHROPIC_API_KEY`, and optionally `AUTOINTERP_MODEL`)

```bash
python pipeline/tinystories_autointerp.py --big --top-m 8
python pipeline/gpt2_autointerp.py --top-m 8
```

**Interactive explorer and figures**

```bash
python explorers/condensation_explorer_intro.py --out intro.html
python explorers/condensation_explorer_llm.py --out llm.html
python explorers/condensation_explorer_v2.py --out explorer.html
python explorers/condensation_explorer_tinystories.py --out tinystories.html
python blog/blog_figures.py && python blog/blog_schematics.py
python blog/render_essay.py --out-dir .        # essay.html, pipeline.html, blog_wp.html, schematics_spec.html
```

The intro, toy-model and TinyStories pages link to each other as `intro.html`,
`llm.html` and `tinystories.html`, so write them to one folder under those names.

## Notes

- `blog_data.json` holds the numbers behind the write-up; the figure scripts read
  only that file, so they don't need the experiments to be rerun.
- `blog_data.json` contains the key `gpt2_arithmetic` twice; JSON loaders keep the
  second one.
- The research log refers to a few earlier scripts (`pca_vs_sparse.py`,
  `condensation_explorer.py`) that were superseded and are not included.

## License

MIT, see [LICENSE](LICENSE).
