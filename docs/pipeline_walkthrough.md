# The Condensation-Scoring Pipeline, Step by Step

*Every step of `tinystories_condensation.py`, with every choice point flagged.
✅ = principled / forced by the theory.
⚠️ = arbitrary / we picked something / sensitive to the choice.
❓ = genuinely open / we don't know the right answer.*

---

## Step 0 — What are the observations X_i?

**What we do:** X_i = the i-th word in an 8-word sentence opening from
TinyStories. So I = {1, …, 8}, |observations| = 8, each observation is a
word from a 256-word vocabulary.

| choice | status | notes |
|---|---|---|
| X_i = token at position i (vs sample-indexed, vs task-indexed) | ⚠️ | §3.1 of the work package lists three options. We picked position-indexed because it's where SAEs operate. The theory is agnostic. |
| Window length N = 8 | ⚠️ | Tractability: 2^8−1 = 255 subsets, all enumerable. N is otherwise free. |
| Sentence-aligned windows | ⚠️ | This is what *creates* the "Once upon a time" structure. With random-position windows (GPT-2 §8.15), the SAE-vs-PCA gap shrinks. **This choice partly manufactures the result.** |
| Word-level, vocab=256 | ⚠️ | Char-level had too little cross-position structure (§8.7). Full BPE vocab makes entropy estimation harder. 256 is a Goldilocks pick. |

## Step 1 — Get candidate facts (features)

**What we do:** Train a small LM. Read the residual stream at the *last
position* of the *final layer*. Decompose with {SAE, PCA, ICA, random}.

| choice | status | notes |
|---|---|---|
| Residual stream as the feature substrate | ✅ | This is just "where SAE features live." Not a condensation choice. |
| Read at the *last* position only | ⚠️ | Last position has seen all 8 words via attention, so its features *can* be about anything. But this also means every feature is a function of all 8 words, which biases toward full-set scopes. Reading at *every* position (or max-pooling) gives different results — we tried max-pool first and it washed out positional structure (§8.7). |
| Read at the *final* layer | ⚠️ | Arbitrary. Mid-layer would give different features. |
| TopK SAE, K=256/512, k=16/24 | ⚠️ | Standard SAE hyperparams. We didn't sweep these. |
| PCA/ICA/random as comparisons | ✅ | These are the natural baselines. |

## Step 2 — Discretize features into facts

**What we do (revised, §8.17):** For each feature, take its activation at
the last position. Sweep the ON-rate r ∈ {5, 10, 15, 20, 30, 50}%: ON = top-r
fraction by activation. Compute χ at each r; report the **minimum**. (Original
behaviour was fixed r = median, which conflates SAE's natural sparsity with
scope quality — see notes.)

| choice | status | notes |
|---|---|---|
| Features → discrete facts at all | ✅ | Theory is discrete. Some discretization is forced. |
| Binarize (1 bit) vs quantize (q levels) | ❓ | Throws away most of each feature's information. q-level quantization is the obvious next step; we haven't tried it. |
| **Threshold = argmin_r χ(r)** | ✅ | The score defines its own optimal discretization. On the ground-truth toy, SAE's argmin lands on the *true* factor rate (15%) and reaches 86% of oracle; PCA's argmin wanders and falls 1-2 bits short. **This was the fix** — at any *fixed* r the SAE-vs-PCA ordering depends on r; at min-over-r it's robust. |
| ~~Median as the threshold~~ | ⚠️ | (Original.) Median = "fired" for SAE (~5% ON) but "sign" for PCA (~50% ON) — not budget-matched, conflates sparsity-match with scope-match. Replaced by min-over-r. |
| One bit *per window* (vs per (window, position)) | ⚠️ | Features have a value at every position; we collapse to one via "value at last position." A per-position discretization would give N bits per feature and a different scope semantics. |

## Step 3 — Assign scope to each fact (tagging)

**What we do:** For each binarized feature, compute MI(feature; X_i) for
i = 1..8. Scope = {i : MI_i > ½·max_j MI_j  AND  MI_i > 0.02}.

| choice | status | notes |
|---|---|---|
| MI as the scope criterion (vs attribution, patching) | ❓ | **The load-bearing choice.** §8.6 showed attribution gives structurally different scopes (the autoregressive miss). MI = "what is this fact about"; attribution = "what does this fact affect." Different semantics. We picked MI because it recovers the generative structure on the toy — but that's "the one that makes the theory work," not "the right one." |
| Relative threshold (½·max) vs absolute (> τ) | ⚠️ | Relative gives each feature a scope at the positions it's *most* about, regardless of magnitude. Absolute gives full-set scopes to anything with flat MI. §8.9 swept τ ∈ {0.3, 0.5, 0.7} — SAE-vs-others ordering survived, but PCA's tag-size hist changed a lot. **The SAE-vs-PCA aggregate at GPT-2 flips on this choice.** |
| The ½ in ½·max | ⚠️ | Unmotivated. Swept it; ordering survived on TinyStories. |
| The 0.02 absolute floor | ⚠️ | Noise threshold. Unmotivated magnitude. |

## Step 4 — Select which facts to use (budget M)

**What we do:** Rank features by ΣMI = Σ_i MI(feature; X_i). Keep top M.

| choice | status | notes |
|---|---|---|
| Select at all (vs use all K) | ⚠️ | We need a budget so methods are compared fairly (each gets M bits of latent). Also estimation: large M breaks the entropy estimators (§8.9-8.10). |
| Rank by ΣMI | ⚠️ | "Total informativeness." Could rank by max-MI, or by contribution to score, or randomly. Unswept. |
| M ∈ {4, 8} | ⚠️ | Tractability + estimation reliability. The trustworthy regime. |

## Step 5 — Build the latent variable model

**What we do:** For each scope A that some selected feature has: Y_A = the
tuple of those features' bits. Then Y_{i} = X_i (the raw token) at every
singleton, so the LVM is *valid* (each X_i recoverable from its overlapping
Y's).

| choice | status | notes |
|---|---|---|
| Features sharing a scope → tuple | ✅ | The theory has one Y_A per A; multiple facts at the same scope just means Y_A is their joint. |
| Y_{i} = X_i fallback | ❓ | **This dominates χ at small \|A\|** — singletons carry full tokens (~5.5 bits each), features add ≤M bits total. Theory wants Y_{i} = "what's left of X_i after factoring out shared facts." We can't do that cleanly for discrete tokens. The trivial baseline IS this fallback alone, so Δχ = χ_method − χ_trivial measures only what the features add on top. |
| Features with empty scope → file at full set I | ⚠️ | Conservative default. Could drop them instead. |

## Step 6 — Compute χ(A)

**What we do:** For each occupied scope B: h_B = Ĥ(Y_B | Y_{C : C⊋B}).
Then χ(A) = Σ_{B : B∩A≠∅} h_B. Two estimators for Ĥ.

| choice | status | notes |
|---|---|---|
| χ(A) formula | ✅ | Straight from the paper (Def 3.2). |
| Ĥ via plug-in | ⚠️ | Biased low when conditioning on > log₂(B/10) bits (the §8.9 artifact). Fine at M ≤ 8. |
| Ĥ via parametric (held-out logistic CE) | ⚠️ | Biased high (additive misspecification). Brackets the truth with plug-in. **We made χ_trivial use the same estimator so the bias cancels in Δχ** (§8.15 fix). |
| Full enumeration of 2^N − 1 subsets | ⚠️ | Forced at N=8; needs sampling at N>14. |

## Step 7 — Aggregate and report

**What we do:** Δχ(A) = χ_method(A) − χ_trivial(A). Average by subset size,
then aggregate with binomial weights C(N,|A|).

| choice | status | notes |
|---|---|---|
| Compare to trivial (Δχ) rather than to H(X_A) | ⚠️ | H(X_A) is unestimable at |A|≥3 with vocab≥256. Δχ makes the comparison method-vs-method, not method-vs-ideal. |
| Binomial-weighted aggregate | ⚠️ | Uniform-over-subsets. The theory's λ-aggregate (Def 3.3) allows any weighting; this is one. **A different weighting can flip SAE-vs-PCA** (§8.13). The *profile shape* (SAE↓, PCA↑) is invariant; the aggregate isn't. |

---

## Summary of arbitrary/open bits, ranked by how much they scare me

1. ❓ **Scope assignment (MI vs attribution)** — load-bearing, semantically
   different, we picked the one that makes the theory work.
2. ✅ **Binarization rate** — *was* #1-scary; **resolved by min-over-rate**
   (§8.17). On the ground-truth toy, min_r χ(r) gives SAE-L1 ≺ PCA ≺ random
   robustly across τ and M, and SAE's argmin lands on the true factor rate.
   Still open: binary vs q-level quantize.
3. ⚠️ **Sentence-aligned windows** — partly *manufactures* the structure
   the SAE finds. (GPT-2 §8.16.2: immaterial for χ; matters for auto-interp.)
4. ❓ **Y_{i} = X_i fallback** — dominates χ; theory wants something we can't
   compute.
5. ⚠️ **Relative-vs-absolute tagging threshold** — flips SAE-vs-PCA at GPT-2.
6. ⚠️ **The aggregate weighting** — can flip the headline number; profile
   shape is robust.
7. ⚠️ **Read-at-last-position, final-layer, TopK hyperparams, ΣMI ranking,
   the ½ and the 0.02** — unswept or lightly swept; probably second-order.

What survives all of it on the ground-truth toy: **min_r χ(r) ordering
SAE-L1 ≺ PCA ≺ random** (every τ, every M), **profile shape**, and **scope
recovery** (SAE 6/7 exact, PCA 5/7, random 2/7). To verify on real text:
re-run TinyStories and GPT-2 with min-over-rate.
