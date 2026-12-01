# Condensation as an Evaluation Metric for Latent Variable Discovery

## Work Package — April 2026

---

## 1. Background: What is Condensation?

Condensation (Eisenstat 2025) is an information-theoretic theory of concept formation. Unlike Shannon's information theory which optimizes for *compression* (minimizing total code length), condensation optimizes for *retrieval cost* (minimizing how much information you need to pull out to answer a specific question about the data).

### Core Objects

- **Random variable model** $M = (\Omega, (X_i)_{i \in I})$: a probability space with observed variables.
- **Latent variable model** $L$: posits latent variables $Y_A$ indexed by **every non-empty subset** $A \subseteq I$, such that each $X_i$ can be recovered from $\{Y_A : i \in A\}$. Most $Y_A$ are trivial (constant).

### Core Metric: The Conditioned Score

$$\chi_L(A) = \sum_{\substack{B \in \mathcal{P}^+(I) \\ B \cap A \neq \emptyset}} H(Y_B \mid Y_{\supsetneq B})$$

This is the retrieval cost for answering a question about the variables in $A$: the sum of conditional entropies of all latents whose tags overlap with $A$, where each latent is conditioned on its "parent" latents (strict supersets).

Lower bound (Prop 4.2): $\sigma_L(A) \geq \chi_L(A) \geq H(X_A)$ holds **for any valid LVM** (i.e., one satisfying Definition 3.2 — each $X_i$ a.e. recoverable from $\{Y_B : i \in B\}$). If the recoverability constraint is violated (as in our PCA experiment with too few components), the bound does *not* hold and gaps can go negative. When equality $\chi_L(A) = H(X_A)$ holds for all $A$, we have **perfect condensation** (Def 4.3).

### Key Results

1. **Theorem 4.9**: Perfect condensation $\iff$ each $Y_A$ is deterministic from any single $X_i$ with $i \in A$, plus an ordered Markov condition on the latents.
2. **Theorem 4.15 (Comparison)**: For two perfect condensations $L = (Y_A)$ and $L' = (Z_A)$ of the same model, in any amalgamation $Y_A$ is a function of $Z_{\supseteq A}$ a.e., and reciprocally $Z_A$ is a function of $Y_{\supseteq A}$. So they don't necessarily agree level-by-level, but the *cumulative* information at and above any subset matches. Different agents who condense well share the same concepts up to how they're distributed across the lattice.
3. **Theorem 5.8 (Approximate)**: Quantitative version — if both systems have small conditioned-score gaps and approximately satisfy Markov conditions, they approximately agree.

### What the Theory Does NOT Provide

- No algorithm for *finding* good condensations from data
- No treatment of computational cost (only retrieval cost)
- The tag-retrieval model (retrieve all tagged notebooks) is assumed, not derived
- All formal results are in the discrete setting with finite entropy

### Key References

- Eisenstat (2025), "Condensation: a theory of concepts" — [paper](https://www.sameisenstat.net/doc/condensation-25-07.pdf)
- Demski (2025), "Condensation" — [LessWrong review](https://www.lesswrong.com/posts/BstHXPgQyfeNnLjjp/condensation)
- Gillen & Daniel C (2026), "A summary of Condensation and its relation to Natural Latents" — [LessWrong](https://www.lesswrong.com/posts/agw7HhW4cWjADpBgo/a-summary-of-condensation-and-its-relation-to-natural)
- Demski (2025), "Condensation & Relevance" — [LessWrong followup](https://www.lesswrong.com/posts/2x9yatKKTRMabQAWq/condensation-and-relevance)

---

## 2. Research Question

**Can the conditioned score be used as a principled evaluation metric to compare different latent variable discovery methods (PCA, ICA, SAEs, etc.)?**

The intuition: decomposition methods differ in how they distribute information across the subset lattice.

- **PCA**: Dense components → all information lands in $Y_I$ (the full set). Good compression, terrible for answering questions about subsets.
- **ICA**: Independent components → should find sources, but doesn't respect hierarchical structure.
- **SAEs**: Sparse *activations* (each input fires few features). Note this is **not** the same as sparse *loadings* (each feature affects few dimensions) — see §3.3. Whether SAE features distribute well across the subset lattice depends on the choice of $X_i$.

If the conditioned score correctly captures "how well a decomposition discovers the true latent structure," then methods that produce sparser, more structured decompositions should score better — providing an information-theoretic justification for why SAEs produce more interpretable features than PCA.

### Why This Would Be Interesting

1. **Bridges theory and practice**: Condensation theory is purely characterizational (uniqueness, not existence). Using the conditioned score as an eval metric is a first step toward computational applications.
2. **Principled SAE evaluation**: Current SAE evaluation relies on autointerp scores (LLM judges), downstream loss recovery, or sparse probing. The conditioned score would be a purely information-theoretic alternative that doesn't require a judge model.
3. **Algorithmic direction**: If the conditioned score works as an eval metric, it could eventually serve as a training objective for structured latent variable models.

---

## 3. Translation Challenges

Several nontrivial decisions need to be made to apply the discrete condensation framework to continuous ML decompositions.

### 3.1 What are the X_i?

| Choice | Pros | Cons |
|--------|------|------|
| **X_i = dimension of an observation vector** | Directly maps to how SAEs operate (decomposing a d-dimensional activation). Methods like PCA/ICA/SAE apply directly. | Power set $2^d$ is intractable for $d > ~15$. Need to evaluate only structurally meaningful subsets. |
| **X_i = the i-th observation** (sample-indexed) | Faithful to Gillen's clustering example. Condensation scores are well-defined. | Harder to connect to SAEs. SAEs decompose vectors, not sets of samples. |
| **X_i = downstream task or behavior** | Most faithful to Abram's "questions of interest" framing. | Requires defining tasks, computing task-relevant information. More complex setup. |

**Current best guess**: Option A (X_i = dimension) with evaluation restricted to structurally meaningful subsets defined by the generative model.

### 3.2 Discretization

The theory is discrete. To apply to continuous methods:

- **Binning/quantization**: Simple, but entropy estimates are sensitive to bin count and placement. Quantile-based binning helps with uniformity.
- **Differential entropy**: Extends to continuous case, but conditional differential entropy can be negative, and the lower bound $\chi(A) \geq H(X_A)$ may not hold in the same form.
- **KSG estimators**: Nonparametric mutual information estimators (Kraskov-Stögbauer-Grassberger). More principled for continuous data, but higher variance.

**Open question**: What discretization scheme gives scores that are most faithful to the underlying continuous structure? Do relative comparisons between methods depend on bin count?

### 3.3 Assigning Components to Subsets

Given a decomposition $Z = W X$ (linear) or $Z = \text{encoder}(X)$ (nonlinear), how do we map each component $Z_k$ to a subset $A_k \subseteq I$ to populate the latent variable model?

- **PCA**: Loadings are dense → every component maps to $I$ (full set). PCA has no natural sparsity structure.
- **ICA**: Loadings can be sparse if mixing is sparse, but ICA doesn't guarantee this.
- **SAE**: ⚠️ **Correction**: SAE decoder columns are *not* sparse by construction. The L1 penalty in standard SAEs is on *activations* (each input fires few features), not on decoder atoms. Each decoder column $W_{\text{dec}}[:,k]$ is a dense unit vector in activation space — so under the dimension-indexed interpretation (X_i = dimension i), SAE features map to the full set $I$ just like PCA components. The thresholded assignment $A_k = \{i : |W_{ik}| > \text{threshold}\}$ only yields small subsets if decoder atoms happen to be localized, which is not enforced.

**Implication**: For the conditioned score to distinguish SAEs from PCA under option A, we need *loading* sparsity (each component affects few dimensions), not *activation* sparsity. This points toward **sparse PCA** or **double-sparse dictionary learning** as the right comparison class — or toward option B (X_i = sample), where SAE activation sparsity *does* directly induce subset structure.

**Open question**: Is thresholding the right way to assign subsets, or should we use something softer? What threshold? Does the comparison theorem care about the specific assignment, or only about the resulting score?

### 3.4 The Information Partition Problem

A valid latent variable model should approximately *partition* the information: $\sum_A H(Y_A) \approx H(X_I)$ (for simply-perfect condensation, this is exact). Our first sparse experiment violated this badly — residuals were not properly orthogonalized, so information was duplicated across latents, inflating scores.

**Key constraint**: The sum of latent entropies should not greatly exceed the joint entropy of the observations. If it does, the decomposition is redundant. This suggests that we need to account for the *total information budget* when evaluating methods, not just sparsity of assignment.

### 3.5 Scalability of Scoring

For $|I| = d$, there are $2^d - 1$ possible subsets and thus $2^d - 1$ conditioned scores. For $d > ~15$, we cannot evaluate all of them. Possible approaches:

- **Evaluate at structurally meaningful subsets only**: If the generative model has known block structure, evaluate at the blocks, pairs, singletons, and the full set.
- **Sample subsets**: Random subsets of various sizes, report average gap.
- **Use the aggregated score** $\chi^\lambda_L = \sum_A \lambda_A \chi_L(A)$ from Definition 3.3, with a chosen weighting $\lambda$ (e.g., uniform, or biased toward small subsets).

---

## 4. What We've Learned So Far

### 4.1 Implementation (condensation.py)

Built a discrete condensation framework with:
- Joint distribution representation
- Entropy / conditional entropy computation
- Simple score, conditioned score, reconstruction score
- Perfect/simply-perfect condensation verification
- Four worked examples (independent sources, two-source, autoregressive, biased coins)

Key findings from toy examples:
- Independent sources → simply-perfect (all gaps = 0) ✓
- Two-source with correct assignment → perfect ✓
- Same data with autoregressive structure → fails at singletons ✓
- Biased coins → approximate; gap worsens with more bias buckets ✓

### 4.2 First PCA vs Sparse Experiment (pca_vs_sparse.py)

**Surprising result**: PCA "won" on average gap despite being conceptually wrong.

**Diagnosis**: Two failure modes combined:
- The sparse method *duplicated* information (residuals still contained nearly as much entropy as originals). This inflated $\chi$ because more high-entropy terms entered the sum (max gap ≈ 8.3 bits).
- PCA's LVM was *invalid* — two PCs cannot reconstruct four noisy observations. Invalidity makes $\chi(A) < H(X_A)$ for large subsets (5 of 15 subsets had negative gaps, down to −3.7 bits), pulling the average below zero. **An invalid LVM can score arbitrarily well by simply omitting information**, so average gap is meaningless without a reconstruction-validity check.

**Lesson**: Sparsity of *assignment* is not sufficient. You also need:
1. Minimal entropy per latent (no excess)
2. Information partition (no duplication)
3. Reconstruction validity ($X_i$ recoverable from contributing latents)

The conditioned score punishes violations of all three, but in our experiment #2 dominated #1, making the "wrong" method appear better.

---

## 5. Proposed Experimental Design

### 5.1 Generative Model

A hierarchical Gaussian mixture over dimensions:

```
Global latent    G  ~ N(0, σ²_global)    →  affects all d dimensions
Super-group      G_A, G_B               →  affects dims in each half
Block latents    S_1, S_2, S_3, S_4     →  affects dims in each quarter
Per-dim noise    ε_i                     →  affects dim i only
```

All sources independent. Observation: $X_i = G + G_{\text{group}(i)} + S_{\text{block}(i)} + \epsilon_i$

Parameters to set: $d$ (total dims), relative variance of each level, noise level.

The ground truth condensation tree mirrors the generative hierarchy.

### 5.2 Methods to Compare

1. **PCA** — dense, rotational decomposition
2. **ICA** (FastICA) — finds independent sources, but not necessarily sparse
3. **L1 dictionary learning / sparse coding** — SAE proxy, finds sparse features
4. **sklearn SAE or custom SAE** — actual sparse autoencoder
5. **Oracle** — true latent sources plugged directly into the LVM

### 5.3 Evaluation

For each method:
1. Extract components/features from data
2. Assign each component to a subset based on its loading pattern
3. Construct a discrete latent variable model (discretize everything)
4. Compute conditioned scores at structurally meaningful subsets
5. Report total/average gap

Also report:
- Reconstruction error (to compare like-for-like with SAE lit)
- Total latent entropy (to diagnose information duplication)
- Number of nontrivial latents (to contextualize score differences)

---

## 6. Open Questions

1. **Is the conditioned score the right metric here, or should we use the simple score?** The simple score is easier to compute (no conditioning) and for simply-perfect condensation they coincide. The conditioned score is more refined but requires estimating conditional entropies, which is harder.

2. **How sensitive are the results to discretization?** If PCA vs SAE ordering flips depending on bin count, the metric isn't robust enough.

3. **Should we normalize by total latent entropy?** A method that creates many low-entropy latents might score better than one with few high-entropy latents, even if both reconstruct equally well. Normalization could help, but it's not part of the theory.

4. **Does the comparison theorem tell us anything actionable?** Theorem 4.15 says perfect condensations must agree. But we won't have perfect condensations. Can we use the approximate comparison theorem (5.8) to bound how far two methods can disagree if both have good scores?

5. **Is there a fast way to compute (or approximate) conditioned scores without enumerating the power set?** Possibly by exploiting the lattice structure and Möbius inversion.

6. **What's the relationship to the information plane / information bottleneck?** Both frameworks trade off compression vs. relevance. Condensation's "relevance" is the tag structure; IB's relevance is a target variable. Are there formal connections?

---

## 7. Files Produced

| File | Description |
|------|-------------|
| `condensation.py` | Core framework: discrete LVMs, scoring, worked examples; **+** `build_hierarchical_tuple_lvm` (4-var, 5 misspecifications) and `run_hierarchical_comparison` |
| `pca_vs_sparse.py` | First comparison experiment (PCA vs naive sparse, instructive failure) |
| `condensation_explorer.py` | HTML explorer: 4-var tuple model, 5 latent placements on the full Hasse diagram |
| `condensation_explorer_v2.py` | HTML explorer: 8-var binary-tree hierarchy + **closed-form gap formula** (scales to any \|I\|) |
| `condensation_explorer_intro.py` | Undergrad-level filing-cabinet explainer |
| `condensation_explorer_llm.py` | Explainer for the toy-LM result |
| `condensation_explorer_tinystories.py` | Explainer for the TinyStories §8.7-8.9 result |
| `toy_transformer_v3_tagging.py` | §8.6: Q7 + tagging-method ablation on the v2 toy LM |
| `tinystories_condensation.py` | §8.7-8.9: train/analyze pipeline (char/word, --big, TOP_M×τ×seed sweep, ICA) |
| `plot_tinystories_results.py` | Δχ-vs-\|A\| matplotlib figure from results.pkl |
| `gaussian_condensation.py` | Bivariate Gaussian: differential vs discretized gaps; shows oracle loses to trivial as Δ→0 |
| `toy_transformer_condensation.py` | **The LM pipeline**: train→probe→attribute→tag→score on 3-token topic data |
| `toy_transformer_condensation_v2.py` | 6-token, two-factor hierarchy + actual SAE (in progress) |
| This file | Work package with full context |

---

## 8. Progress — 2026-04-04

### 8.1 The closed-form gap (what the score actually measures)

For a hierarchical *tuple* model — independent sources $s$, each with support $\mathrm{supp}(s) \subseteq I$, and $X_i$ the digit-encoded tuple of sources touching $i$ — the conditioned-score gap of any LVM that places source $s$ at subsets $\mathrm{places}(s)$ is

$$\mathrm{gap}(A) \;=\; \sum_s \log k_s \cdot \Big[\ \#\{B \in \mathrm{top}(\mathrm{places}(s)) : B \cap A \neq \emptyset\} \ -\ \mathbf{1}[\mathrm{supp}(s) \cap A \neq \emptyset]\ \Big]$$

i.e., **excess retrievals per source**. ≥ 0 for any valid LVM; = 0 everywhere iff every source sits at exactly its own support. Derived in `condensation_explorer_v2.py`; verified against brute-force enumeration.

This makes the two failure modes explicit: **too high** → bracket > 0 because the source is retrieved when irrelevant; **too low** → bracket > 0 because the source is duplicated and retrieved multiple times. Gaps are *additive across misplaced sources* and scale with the misplaced source's entropy.

### 8.2 Continuous variables: structural obstruction

Working the bivariate Gaussian (`gaussian_condensation.py`) shows the naive differential-entropy port fails:

- $\chi$ is not reparametrization-invariant; the gap can be made arbitrarily negative.
- Under discretization at width $\Delta$, $\mathrm{gap}_\Delta(A) \approx \mathrm{gap}_{\mathrm{diff}}(A) + \log(1/\Delta)\cdot[\dim Y_{\cap A} - |A|]$. Finite limit iff dimensions match per subset.
- **The only dimension-matched LVM for absolutely-continuous $X$ is the trivial one** ($Y_{\{i\}}=X_i$), with gap = multiinformation. Proof sketch: singletons force $\sum_{B \ni i} \dim Y_B = 1$; any non-singleton $Y_B$ would have to determine multiple $X_j$ from one dimension.
- Perfect condensation needs $f_i(X_i) = f_j(X_j)$ a.s. — this is **Gács–Körner common information**, which is zero for any absolutely-continuous joint. So §4 of the paper is vacuous in the continuous case; only §5 (approximate) applies.
- For $|I|=2$, the achievable score region *is* the **Gray–Wyner** rate region; the continuous analogue is lossy Gray–Wyner. General $|I|$ is an unnamed multiterminal problem.

**Practical consequence:** discretization is not a numerical hack — the bin width *is* the resolution at which you're asking for explanations. Don't take $\Delta \to 0$; pick it at the noise scale.

### 8.3 LM application: $X_i$ = output token, $Y_A$ = attributed features

LLM activations are deterministic functions of discrete inputs, so they have well-defined discrete entropy — but it equals the input entropy (network is injective), which says nothing about structure. The coarsening has to live somewhere. Cleanest: take $X_i$ = output token at position $i$ (natively discrete), and carve $Y_A$ from activations.

**Pipeline** (`toy_transformer_condensation.py`):

1. Decompose activations into features (probe / SAE).
2. **Tag** each feature by attribution: $A_k = \{i : \mathrm{KL}(\text{clean}\,\|\,\text{ablated}) > \tau \text{ at output } i\}$. (Mean-ablation, not zero-ablation — zero-ablation gives spurious effects at constant-residual positions.)
3. Set $Y_{A_k}$ = discretized feature activation; ensure validity via per-position residual $Y_{\{i\}}$.
4. Score with the conditioned score.

**Result on 3-token topic data** (gap in bits; oracle / model-features / trivial):

| {t1} {t2} {t3} | {t1,t2} {t1,t3} | {t2,t3} | {t1,t2,t3} |
|---|---|---|---|
| 0 / 0 / 0 | 0 / **1** / 1 | 0 / **0** / 1 | 0 / **1** / 2 |

Attribution tags the model's topic feature at $\{t2,t3\}$ (it only affects predictions of $t2, t3$). But $t1$'s own representation also encodes topic. **Topic is duplicated.** The 1-bit gap appears at exactly the subsets spanning $t1$ and a later token. This is *structural* for autoregressive models — the feature is computed *from* $t1$, not prior to it — and condensation correctly distinguishes it from both the generative oracle (gap 0) and no-decomposition (gap = multiinformation).

**Subtlety:** the gap measures the *tag*, not the feature. The same feature tagged at $\{t1,t2,t3\}$ scores perfectly (superset-conditioning de-duplicates). So the conditioned score is grading whether the tagging procedure recovered each feature's true generative scope. This makes §3.3 (tag assignment) the load-bearing design decision.

### 8.4 Revised experimental direction

The PCA-vs-SAE-on-dimensions framing (§5) doesn't survive §3.3's correction — SAE activation sparsity doesn't induce loading sparsity. The LM framing (§8.3) is cleaner and more directly interpretability-relevant. Next steps, GPU-scale:

1. **Richer synthetic LM** (`toy_transformer_condensation_v2.py`, **done**): 6 tokens, two nested factors (G@all, S@{4,5,6}), 2-layer transformer + 16-feature SAE.
   - **Result**: With activation-patching tags, `two-probes` matches the analytic gap exactly: $\mathbf{1}[t_1 \in A \wedge A \cap \{2..6\} \neq \emptyset] + \mathbf{1}[t_4 \in A \wedge A \cap \{5,6\} \neq \emptyset]$ — the two autoregressive duplications **compose additively** (max 2 bits at $A=I$, avg 0.87 over 63 subsets).
   - **SAE finds the features but tagging fails**: features k=0, k=8 predict G, S with 100% accuracy, yet ablating them gives KL≈0.04 — the 2-layer model encodes G, S *redundantly* across directions, so single-direction ablation is causally inert. No SAE feature earns a multi-position tag, so `sae-features` degenerates to `trivial` (avg gap 2.68 = trivial). Same failure hits direction-ablation of the S probe.
   - **Methodological lesson**: §3.3's tag assignment needs **activation patching** (counterfactual residual swap), not direction ablation, for anything beyond 1-layer models. The probe/causal gap dominates the comparison otherwise.
2. **Real small LM**: e.g., a 2–4 layer model on TinyStories. Train SAE on a residual-stream layer; attribute each feature across positions; compute conditioned score on a held-out sample of contexts. Compare SAE vs PCA-of-residual vs random features. This is where the H100 is needed.
3. **Tagging method ablation**: causal-reachability tags (suffixes) vs attribution tags vs ground-truth-generative tags. The score gap between attribution and generative tagging *is* the autoregressive penalty — quantifying it on real data would be a result.

### 8.5 New open questions

7. ~~**Is the autoregressive duplication penalty fundamental or fixable by tagging?** If we tag a feature by "positions whose *value* it's mutual-information-with" rather than "positions whose *prediction* it affects," does the model-features LVM reach oracle?~~ **Answered (§8.6): fixable — MI-tagging recovers oracle exactly.**
8. **What's the right LVM-validity relaxation for learned features?** SAE features won't perfectly reconstruct outputs. Options: add a reconstruction-error term to the gap, or work with $\chi(A) - I(X_A; Y_{\cap A})$ instead of $\chi(A) - H(X_A)$.
9. **Does the closed-form gap (§8.1) extend to non-tuple data?** It assumes sources are exactly recoverable. For approximate recovery, is there a soft analogue (excess-retrievals weighted by how-much-of-source-$s$-is-determined)?

### 8.6 Tagging-method ablation (Q7 answered) — `toy_transformer_v3_tagging.py`

Five tagging methods on the same trained 2-layer model + probe features (avg/max gap over all 63 subsets, bits):

| method | G-tag | S-tag | avg gap | max gap |
|---|---|---|---:|---:|
| generative | {1..6} | {4,5,6} | 0.000 | 0.000 |
| **MI** | {1..6} | {4,5,6} | **0.000** | **0.000** |
| reachability | {1..6} | {4,5,6} | 0.000 | 0.000 |
| patching | {2..6} | {5,6} | 0.873 | 2.000 |
| dir-ablate | {2..6} | ∅ | 1.127 | 3.000 |
| trivial | — | — | 2.683 | 7.000 |

**Q7: YES.** Tagging by $I(\text{feature}; X_i) > \tau$ recovers the generative scope exactly and eliminates the autoregressive penalty (max |MI−generative| = 0). The penalty is an artifact of *causal-effect* tagging — patching asks "which *outputs* does this feature change", which structurally excludes the position the feature was *computed from*. MI asks "which *observations* is this feature about", which includes it. Reachability coincides with generative here only because supports are nested suffixes; it would over-tag for non-contiguous support. Dir-ablate misses S entirely (KL≈0.01), confirming v2's redundant-encoding finding.

**SAE rescue.** MI-tagging takes the SAE LVM from degenerate-to-trivial (avg 2.683) to **avg 0.723**. Under MI, 15/16 features earn multi-position tags that fall into exactly the two generative subsets: 12 features → {1..6} (encode G at acc 1.0), 3 → {4,5,6}. The residual 0.723-bit gap is now interpretable as **feature redundancy** — the SAE found G twelve times — a known SAE pathology that the conditioned score correctly penalizes via excess H(Y_A). This is the separation §2 wanted: condensation now distinguishes *found-the-concepts-redundantly* (0.72) from *found-them-once* (0.00) from *found-nothing* (2.68).

**Design implication for §8.4.2 (TinyStories):** use MI-tagging as primary; report patching-gap as the AR-penalty diagnostic. MI is also cheaper (no per-feature forward passes) and applies uniformly to SAE/PCA/random.

### 8.7 First TinyStories pass — `tinystories_condensation.py`

Char-level (vocab=100), 2L/d=128 transformer, 50k held-out windows of N=8 random positions, TopK-16 SAE vs PCA vs random projections, top-8 features per method by ΣMI. Gap = χ(A)−Ĥ(X_A), avg over subsets:

| |A| | SAE | PCA | random | trivial |
|---:|---:|---:|---:|---:|
| 1 | 5.23 | 6.64 | 6.65 | **0.00** |
| 2 | 5.37 | 7.19 | 6.67 | **0.52** |
| 3 | 6.21 | 7.99 | 7.42 | **1.90** |
| Σh_B | 36.6 | 38.5 | 37.7 | **35.3** |

**Result: trivial wins; SAE ≺ random ≺ PCA among methods.** All three add latent entropy (Σh_B > 35.3 = ΣH(X_i)) without offsetting it via reduced singleton conditionals. Even SAE's best feature has ΣMI=0.91 < H(feat)=1 bit, so it's net-negative at every subset.

**Why:** 8 random char positions in TinyStories have very little cross-positional structure to find. Avg pairwise MI ≈ 0.52 bits; multiinformation ≤ ~4 bits total. The conditioned score correctly reports "nothing to condense here". This is a *positive* result for the metric (it doesn't reward decomposition where none is warranted) but uninformative about method quality.

**MI profiles:** All top-8 features for all methods are tagged at the full set with flat MI≈0.05–0.15/position — except SAE k=133 (profile `0.31 0.12 0.10 0.03 0.04 0.01 0.01 0.00`), the only position-specialized feature found by any method. SAE's top features also have ~2× the per-position MI of PCA's (0.15 vs 0.06 max), consistent with §2's intuition.

**Next iteration needs more structured X_i.** Options: (a) word-level tokenization (N=8 *words*, much richer cross-position structure); (b) align windows to sentence starts; (c) increase N. Going with (a)+(b).

**Word-level, sentence-aligned, features read at last position, relative-MI tags** (tag = {i : MIᵢ > ½·maxⱼ MIⱼ}). avg pairwise MI now 1.41 bits (vs 0.52 char). Three findings:

1. **χ crossover at |A|≈5.** With max-pool/abs-τ tagging (all features land at I), every method has χ(A) > trivial for |A|≤4 and χ(A) < trivial for |A|≥5. PCA wins at |A|=8 (χ=39.3 vs trivial 45.6); SAE wins at |A|=1 (gap 3.7 vs PCA 5.7). I.e., PCA compresses the *whole* better; SAE costs less per *part*. This is the generic dense-vs-sparse trade the theory predicts (§2).

2. **Tag-scope distribution is the cleanest separator.** With relative-MI tagging on the full feature set (not just top-8):

   | tag size | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|---|
   | **SAE** (256) | 3 | 176 | 44 | 15 | 4 | 2 | 3 | 6 | **3** |
   | **PCA** (128) | 0 | 115 | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
   | **random** (128) | 0 | 116 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |

   **SAE features span every level of the lattice; PCA/random only sizes 1–2.** SAE allocates 3 features to genuinely global scope ({1..8}, e.g. k=221 with flat MI≈0.2/pos — story-level concepts) *and* 33 features to mid-lattice scopes (|tag|∈3..7, e.g. k=34 → {6,7,8}). PCA at the last position captures variance dominated by the most-recent token, so every component peaks at position 7–8 and gets a singleton/pair tag. **This histogram is exactly the "distribution across the lattice" the conditioned score is supposed to reward**, and it's robust to the LVM-construction choices below.

3. **Budget-matched χ profile** (X_i = inp, so features are deterministic in X; exactly TOP_M=8 features per method placed at their tags incl. singletons). χ_method − χ_trivial by subset size:

   | |A| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
   |---|---|---|---|---|---|---|---|---|---|
   | **SAE** | +1.76 | +2.08 | +2.08 | +1.93 | +1.69 | +1.36 | +0.96 | **+0.47** |
   | **PCA** | +0.78 | +1.46 | +2.03 | +2.49 | +2.85 | +3.11 | +3.26 | **+3.30** |
   | **random** | +0.72 | +1.36 | +1.94 | +2.44 | +2.88 | +3.24 | +3.53 | +3.76 |

   **SAE's excess is flat-then-decreasing; PCA/random's is monotone increasing.** SAE places features at large tags (k=221@{1..8}, k=9@{4..8}) so every position pays ~1-2 bits to retrieve them, but at large |A| the superset-conditioning de-duplicates and the singleton conditionals shrink. PCA places everything at {8}/{7,8}, so χ({1..7}) ≈ trivial but χ({8}) and any A∋8 carries the full 8-feature cost with no de-duplication benefit. Uniform-weight aggregate over all 255 subsets: **SAE −0.11 vs PCA** (small but the right sign). At |A|≥4, SAE strictly dominates.

   **Neither beats trivial anywhere** — 8 binary bits is too small a budget against 44.6 bits of ΣH(X_i). The metric is correctly reporting that 8 binarized features don't constitute a useful condensation of 8 words; the *shape* of the profile is the method-separating signal, not the level.

4. **Feature interpretations** (top words by P(on=1|X_{i*}=w) lift):

   | feature | tag | top words at i* | reading |
   |---|---|---|---|
   | SAE k=221 | {1..8} | X_2 ∈ {upon, there, lived, from} | **story-opening template** ("Once *upon*", "Once *there*", "There *lived*") — genuinely global |
   | SAE k=9 | {4..8} | X_8 ∈ {go, find, found, some} | mid-sentence verb phrase |
   | SAE k=34 | {7,8} | X_8 ∈ {their, small, big, little} | late adjective/determiner |
   | PCA k=2 | {8} | X_8 ∈ {to, and, was, in} | **X_8 is a function word** — purely local, highest-variance direction |
   | PCA k=6 | {8} | X_8 ∈ {was, is, were, could} | X_8 is a copula/aux |

   SAE's top-ΣMI feature is a **story-level concept**; PCA's is a **last-token frequency cluster**. This is the §2 intuition made concrete.

**Summary of §8.7**: On real text, MI-tagging + condensation scoring separates SAE from PCA along exactly the predicted axis — SAE features distribute across the subset lattice (tag sizes 1–8), PCA features concentrate at the read position (tag sizes 1–2). The χ profile shapes differ correspondingly (SAE flat/decreasing, PCA increasing). Absolute gap levels are dominated by the tiny 8-bit feature budget; the method ordering is in the profile shape and the tag-scope histogram, both robust to LVM-construction choices.

### 8.8 Scale-up: TOP_M × seed sweep — `tinystories_condensation.py --stage analyze`

3 SAE seeds × TOP_M ∈ {4,8,16,32,64} on the same word-level acts. Headline:

**Uniform-subset aggregate Δχ = avg over all 255 subsets of χ_method − χ_trivial (lower = better):**

| M | sae0 | sae1 | sae2 | pca | random |
|---:|---:|---:|---:|---:|---:|
| 4 | **+0.20** | +0.36 | +0.47 | +1.25 | +1.10 |
| 8 | **+0.74** | +0.87 | +1.37 | +2.40 | +2.19 |
| 16 | **+1.63** | +2.99 | +2.64 | +4.43 | +3.92 |
| 32 | +4.13 | +4.79 | **+3.96** | +5.05 | +4.88 |
| 64 | **+3.32** | +4.82 | +4.68 | +5.06 | +5.11 |

**SAE wins at every M, every seed**, by 0.6–2.8 bits.

**Δχ at |A|=8 (full set):**

| M | sae0 | sae1 | sae2 | pca | random |
|---:|---:|---:|---:|---:|---:|
| 4 | **−1.31** | **−0.83** | **−1.53** | +1.49 | +2.20 |
| 8 | **−0.97** | −0.56 | **−0.92** | +3.30 | +3.86 |
| 64 | **−6.07** | **−3.41** | **−2.22** | +4.46 | +5.61 |

**Only SAE ever beats trivial.** Δχ(SAE) is monotone-decreasing in |A| (every seed, every M); Δχ(PCA/random) is monotone-increasing. Crossover where SAE starts beating trivial: |A|≥5-6 at M=4, |A|≥6-7 at larger M. PCA/random *never* cross — every PCA/random LVM is strictly worse than no-decomposition at every subset size.

**Tag-size histogram is seed-stable**: all 3 SAE seeds span sizes 0–8 with 5-7 features at the full set; PCA/random always {1: ~115, 2: ~12}. Each SAE seed's top-ΣMI feature is a story-opening template (e.g. seed0 k=221: X_2∈{upon,there,lived}; seed2 k=102: X_2∈{family,upon,played}); PCA's is always X_8-function-words.

**This is the §2 result on real data**: under the conditioned score with MI-tagging, SAE-decomposed activations form a strictly better latent variable model of the observed token sequence than PCA-decomposed or random-projected activations, at every feature budget tested, robustly across SAE seeds. The mechanism is exactly the predicted one — SAE features distribute across the subset lattice, PCA features pile up at the read position.

**Bigger model (4L, d=256, K=512, `--big`) — result strengthens.** Uniform aggregate Δχ:

| M | sae0 | sae1 | sae2 | pca | random |
|---:|---:|---:|---:|---:|---:|
| 4 | **−0.02** | **−0.14** | **−0.37** | +1.38 | +1.87 |
| 64 | +4.92 | +3.77 | **+1.11** | +5.13 | +5.08 |

**At M=4, all three SAE seeds beat trivial on the full-lattice aggregate** — the first method to do so. sae2 at M=4 crosses at |A|=3 (Δχ: +0.63 +0.34 −0.00 −0.36 −0.72 −1.07 −1.43 −1.79). At M=64, sae2 reaches **Δχ(I)=−12.04** (vs PCA −3.47, random +1.86); PCA does eventually beat trivial at |A|≥7 with the bigger model (its tag-size hist now spans 1–7 instead of 1–2 — richer residual space gives some global PCs), but SAE's margin is 3–4× larger. Random never beats trivial at any (M, |A|).

Tag-size hist, big model: SAE spans 0–8 (8–22 features at the full set, ~50 at sizes 5–7); PCA 1–7 (only 2 at size 7, 0 at 8); random 1–6. Top SAE feature across all seeds: X_5∈{there} at {1..8} — the "Once upon a time **there** was" template.

**Robustness summary across both model scales**: SAE strictly dominates PCA on the uniform aggregate at every M and every seed. SAE's Δχ profile is monotone-decreasing in |A|; PCA's is increasing-then-slightly-decreasing (big model only). SAE is the only method that beats trivial at small feature budgets.

### 8.9 ICA, threshold sweep, and the large-M estimation artifact

Added FastICA, swept MI_TAU_REL ∈ {0.3, 0.5, 0.7}, and a drop-top-1 ablation, on big-model acts.

**Robust at small budget.** At M=4, SAE-mean < all others at every τ, surviving drop-top-1:

| τ | SAE mean (range) | PCA | ICA | random | SAE<all |
|---|---|---:|---:|---:|:---:|
| 0.3 | −0.15 (−0.38..+0.08) | +1.59 | +2.49 | +2.08 | ✓ |
| 0.5 | −0.18 (−0.37..−0.02) | +1.38 | +2.66 | +1.87 | ✓ |
| 0.7 | −0.04 (−0.24..+0.11) | +1.26 | +2.55 | +1.54 | ✓ |
| 0.5, drop-top-1 | +0.03 (−0.14..+0.23) | +1.53 | +2.69 | +2.03 | ✓ |

ICA is *worst* at M=4 — its features have ~⅓ the per-feature ΣMI of SAE's (0.55 vs 1.7), so 4 ICA bits buy less than 4 SAE bits.

**ICA "wins" at M≥16 — but this is a finite-sample artifact.** Aggregate Δχ at τ=0.5: ICA = +2.66 (M=4), +3.50 (M=8), **−2.42** (M=16), −5.56 (M=32), −7.50 (M=64). The discontinuous jump at M=16 is the giveaway. ICA's tag-size histogram is {1:54, 2:86, 3:32, 4:15, 5:12, 6:18, 7:25, 8:14} — most features at |tag|≥2, so at M=16+ the singleton conditional H(X_i | features ⊇ {i}) is conditioned on ≥12-16 bits. With B=50k samples, **once #conditioning-bits ≳ log₂(B/10) ≈ 12, every sample has a near-unique conditioning key and plug-in Ĥ(X_i|key)→0 regardless of actual information content.** Same artifact explains why at τ=0.3, M=64 *every* method (incl. PCA −7.9, random −5.6) "beats" trivial — loose τ puts more features at large tags → over-conditioning.

**Tag-size histogram is real, not artifactual.** ICA genuinely spans the lattice more uniformly than SAE (14 at full set, 25 at size 7, vs SAE's 8-22 and 15-22). This is the *expected* behaviour: simply-perfect condensation requires the Y_A to be **independent** (Prop 3.5), which is exactly ICA's training objective. SAE optimizes activation sparsity, not independence. **So condensation theory may actually favour ICA over SAE** — but the χ computation needs an unbiased conditional-entropy estimator (or much larger B) to confirm at M>12.

ICA's top features look less human-interpretable (X_5∈{cat,make,gave,do}; X_8∈{friends,friend,red,best}) than SAE's ("Once upon a time there"). If the unbiased χ still favours ICA, that's a tension between *condensation-optimal* and *human-interpretable* worth understanding.

**Action items:**
- ~~Replace plug-in Ĥ with NSB or JVHW estimator~~ → **done in §8.10** (parametric held-out CE).
- The **M≤8 results stand**: SAE > PCA ≈ random > ICA, robust to τ, seed, and top-feature ablation.

### 8.10 Clean scaling story: parametric Ĥ(·|·) estimator — `H_cond_parametric`

Replaced plug-in Ĥ(Y_B | Y_{⊋B}) with **held-out cross-entropy of multinomial logistic regression** on a bit-expansion of the conditioning variables (recursive base-512 decomposition for large |Y|). This is a valid *upper bound* on the true conditional entropy (logistic-additive misspecification gap), so χ_param ≥ χ_true; and it does **not** collapse to zero when #conditioning-bits > log₂B because the model has O(#bits × |Y|) parameters fit on a train split and evaluated on a disjoint split.

**Aggregate Δχ, big model, τ=0.5:**

| M | est | sae (3-seed range) | pca | ica | random |
|---:|---|---|---:|---:|---:|
| 4 | plugin | −0.37..−0.02 | +1.38 | +2.66 | +1.87 |
| 4 | **param** | −0.14..+0.15 | +1.74 | +3.09 | +2.03 |
| 8 | plugin | +0.47..+0.94 | +2.64 | +3.50 | +3.41 |
| 8 | **param** | +1.02..+1.46 | +3.56 | **+6.41** | +4.19 |
| 64 | plugin | +1.11..+4.92 | +5.13 | **−7.50** | +5.08 |
| 64 | **param** | +18.6..+20.1 | +36.6 | **+52.2** | +29.1 |

**Three conclusions:**

1. **Estimators agree at M=4** (|plugin−param| ≤ 0.43 for every method). The small-budget results in §8.8 are confirmed.

2. **ICA's "win" is entirely artifact.** Under the parametric upper bound, ICA is the *worst* method at every M (+3.1, +6.4, +52.2). The plugin's −7.5 at M=64 is off by **60 bits**. The artifact onset is method-dependent: ICA diverges 2.9 bits already at M=8 (because its large-tag features mean every singleton conditions on ~8 bits at M=8); SAE only 0.5. The conditioning-bits diagnostic (max #features whose tag ⊇ {i}) gives the threshold: M=8 has 8 conditioning bits for all methods, M=16 has 14-16, vs log₂(B/10)≈12.3.

3. **The method ordering SAE ≺ random ≺ PCA ≺ ICA holds at every M under the parametric estimator.** It also holds at M≤8 under plugin (where plugin is trustworthy). The §8.9 "ICA-independence vs SAE-interpretability tension" **does not exist** — SAE wins on both. ICA's tag-size histogram is genuinely well-spread, but its features carry so little per-feature MI (ΣMI≈0.55 vs SAE's 1.7) that the lattice spread doesn't translate into useful conditioning.

**Why the SAE curve bends *upward* at M=64/param.** At M=4, Δχ_param(SAE) is monotone-decreasing in |A| (the §8.8 shape). At M=64 it's monotone-*increasing* (+11 → +23). This is **misspecification slack in the parametric upper bound**, not a property of SAE. Proof: χ(I) = H(all Y_B) = H(X_1..8) (features are deterministic in X) ≤ ΣH(X_i) = 44.6, so the *true* Δχ(I) ≤ 0 for *every* valid LVM. param reports Δχ(I) = +23 for SAE → param overestimates by ≥23 bits at the full set. Mechanism: at M=64 each singleton's h_{i} = Ĥ_param(X_i | ~58 binary features) is the held-out CE of a 256-way logistic regression on 58 inputs. The true P(X_i | 58 features) has high-order interactions that additive logits can't represent; the misspecification gap is roughly Σ_i [H_logit(X_i|f) − H_true(X_i|f)], and it grows with the conditioning dimension. So:

| regime | plug-in | parametric | truth |
|---|---|---|---|
| M ≤ 8 | ≈ truth | ≈ truth | known (estimators agree to ≤0.5 bits) |
| M ≥ 16 | biased **low** (over-conditioning → Ĥ→0) | biased **high** (logit underfits → Ĥ too big) | **bracketed** ∈ [plugin, param] |

The method **ordering** SAE ≺ random ≺ PCA ≺ ICA is preserved by *both* estimators at every M (the bias is structural, not method-specific), so the comparison is sound. The absolute level at M>12 is only bracketed. A tighter upper bound would use a small MLP (or kernel ridge) instead of additive logits — that's a one-line change in `_multilogit_heldout_ce` and would shrink the bracket.

**The scaling story is therefore:** χ's *method ordering* is computable and stable at any M with the parametric estimator. χ's *absolute level* is pinned down at M ≤ log₂(B/10), and bracketed by [plugin, param] above that; tightening the bracket is a model-capacity question, not an estimation-theory one. The script reports both estimators plus the conditioning-bits diagnostic so you can see which regime you're in.

What does *not* yet scale: no method beats trivial in absolute terms under the parametric upper bound at M>4. This is because (a) param is conservative and (b) 64 binarized features carry ≤64 bits but explain far less of ΣH(X_i)≈45 — the binarize-at-median step throws away most of each feature's information. The natural next step is **quantized features** (q levels instead of 2), which would give each feature log₂(q) bits of capacity.

### 8.11 Auto-interpretability — `tinystories_autointerp.py`

Neuron-explainer-style (Bills et al. 2023): for each top-8 feature, show Claude Haiku 4.5 the 12 highest-activating and 12 random-OFF windows, get a ≤20-word explanation, then score it by having the LLM predict ON/OFF for 20 held-out balanced windows from the explanation alone. Uses `interp.api.claude_utils.ask_claude` (the same client `autointerp_eval.py` uses).

| method | mean bal-acc | mean MI(pred;truth) | best feature |
|---|---:|---:|---|
| **SAE** | **0.62** | **0.18** | k=227, acc **0.95**: «detects "once upon a time there was a" at the sentence opening» |
| PCA | 0.55 | 0.05 | k=2, acc 0.55: «detects sentences with high proportions of unknown tokens» |
| ICA | 0.52 | 0.03 | k=43, acc 0.60: «detects "once upon a time there was a little"» |
| random | 0.52 | 0.04 | k=216, acc 0.70: «detects … a character experiencing an emotion» |

**SAE is the only method with above-chance auto-interp.** 3/8 SAE features score acc ≥ 0.80 (k=227 "once upon a time", k=474 "…a little", k=66 "indefinite article in final positions"); the other 5 are at chance. PCA/ICA/random are all at chance (≤0.55 mean) — the LLM's explanations sound plausible but don't predict held-out activations.

**Condensation and auto-interp agree.** The §8.10 ordering (SAE ≺ random ≺ PCA ≺ ICA by χ_param) matches the auto-interp ordering (SAE ≻ PCA ≈ ICA ≈ random by interpretability). The §8.9 worry — that ICA might be "condensation-optimal but human-uninterpretable" — is doubly resolved: ICA is neither. The features that score best on χ (SAE's full-lattice features k=227, k=474) are exactly the ones with the highest auto-interp accuracy.

### 8.12 What scaling to GPT-2 (or larger) would require

The pipeline as built already handles every piece needed for GPT-2-scale; the design choices that change are explicit below. No new estimator or framework is needed — only engineering.

| step | TinyStories (this work) | GPT-2-small | what changes / blockers |
|---|---|---|---|
| **observed X_i** | word at pos i, vocab=256 | token at pos i, vocab=50257 | Ĥ(X_A) unestimable for \|A\|≥2 even at B=10M. **Non-issue**: report Δχ = χ_method − χ_trivial (H(X_A) cancels — already what §8.8-8.10 do). The absolute gap vs the H(X_A) lower bound is unavailable, but method ordering is. |
| **window length N** | 8 (255 subsets, full enumeration) | 16-128 typical | 2^N subsets intractable for N≳14. **Fix**: (a) keep N≤12 with sliding windows, *or* (b) Monte-Carlo: sample K~10³ subsets uniformly from each size stratum and estimate χ̄(\|A\|=s) ± SE, *or* (c) evaluate only at the subsets a downstream task cares about (Def 3.3's λ-aggregate with task-weighted λ). (a) is enough to reproduce the §8.8 result; (b) is what's needed for the χ-profile plot at N>12. |
| **features** | TopK-24 SAE, K=512 | pretrained SAE, K=32768 (e.g. OpenAI/Neuronpedia GPT2-small res-stream SAEs) | None — load instead of train. |
| **MI-tagging** | 512×8×50k = 200M ops | 32768×N×B ≈ 10¹⁰ ops at N=12, B=100k | Embarrassingly parallel; ~30 min on 1 GPU at fp16 (binarize on GPU, batch the 2×V contingency tables). Per-feature MI is a 2×50257 table — well-estimated at B=100k. |
| **H(Y_B \| Y_⊋B)** | plug-in (M≤8) + parametric (any M) | parametric only | The parametric estimator (`H_cond_parametric`) already handles vocab=50257: it's a 50257-way logistic regression on ≤M binary inputs. With B=100k, M=64: ~5s/fit on H100, ~15 fits per (method, M) → minutes per sweep point. **The §8.9 plug-in artifact is gone by construction** at every M. |
| **feature budget M** | 4-64 binary | up to K | Ordering is stable in M (§8.10); just pick M large enough that the top-M-by-ΣMI set is stable across seeds. |

**The one thing that genuinely doesn't scale: "beats trivial".** Under the parametric upper bound, no method beats trivial at M>4 even on TinyStories — not because of estimation, but because binarize-at-median throws away ≥80% of each feature's information. At GPT-2 scale this gap widens (each token carries ~12 bits, each binarized feature still 1). **Fix**: replace binarize-at-median with **q-level quantile binning** (e.g. q=16 → 4 bits/feature) and adapt MI-tagging to use the quantized value. The parametric H_cond already handles this (it bit-expands conditioning to log₂q columns). Alternatively, work in the continuous regime via §8.2's lossy-Gray-Wyner framing, but that's a research extension, not engineering.

**One-paragraph recipe for GPT-2-small:** Load a pretrained res-stream SAE (layer 6, K=32768). Sample B=200k length-12 windows from OpenWebText. Compute SAE/PCA/ICA features at the last position; MI-tag all features (GPU batch); select top-M by ΣMI for M∈{4,8,16,32}. For each (method, M), build the LVM and compute χ with `H_cond_parametric`. Report Δχ profile by \|A\| and the binom-weighted aggregate. Expected runtime: ~2 GPU-hours. Expected outcome (extrapolating §8.10): SAE ≺ PCA ≺ ICA at every M; SAE roughly ties trivial at small M; auto-interp (Superclerp) confirms SAE features are LLM-explainable, others not.

### 8.13 What the aggregate score actually claims (and doesn't)

The "uniform-subset aggregate" Δχ weights size-\|A\| subsets by C(N,\|A\|)/2^N — the binomial weight, peaked at \|A\|=N/2, **not** at small \|A\|. With N=8: sizes 1-3 carry 36% of the weight, size 4 carries 27%, sizes 5-8 carry 36%. At M=4, SAE's Δχ is positive for \|A\|≤3 (loses to trivial), ≈0 at \|A\|=4, negative for \|A\|≥5 (beats trivial). The aggregate is therefore **roughly zero** — sae2 scores −0.37 (plugin) / −0.14 (param), sae0 scores −0.02 / +0.15. **The claim is not "SAE beats trivial"; it's "SAE ties trivial while every other method loses to it by 1.4-3.1 bits."** Trivial *is* a near-optimal LVM for this data (multiinformation is only ~10% of ΣH(X_i)), so tying it with 4 binary features that also have 0.62 auto-interp accuracy is the result.

A different λ-weighting (Def 3.3) would give a different aggregate. Weighting toward large \|A\| (the "explain the whole thing" regime) makes SAE win outright; weighting toward small \|A\| (the "answer single-token questions" regime) makes trivial win and SAE come second. The method ordering SAE ≺ {PCA, ICA, random} is invariant to the weighting — that's the robust claim.

### 8.14 Engineering taxonomy: what's hard about scaling

Three separable challenges; A is conceptual+engineering, B and C are pure engineering.

**A. LVM construction** — given Z₁..Z_K, build (Y_A)_A. The theory gives the target (minimise χ) but no recipe. Our recipe (binarise → MI-tag → place at tag → Y_{i}=X_i fallback) is one heuristic; each step has alternatives:
- *A1 discretisation*: binarise-at-median throws away ≥80% of feature info → why nothing beats trivial absolutely. q-level quantisation, or work in continuous via lossy-Gray-Wyner (§8.2).
- *A2 tag assignment*: §8.6 showed this is load-bearing. Partly conceptual: MI-tag ("informative about") and patching-tag ("causally affects") are different *semantics*, not estimators of the same thing. Soft/learned assignment is unexplored.
- *A3 residual handling*: Y_{i}=X_i dominates χ at small \|A\|. Theory wants Y_{i} = residual after factoring out shared latents; no clean discrete-token analogue.

**B. χ estimation** — given an LVM, compute χ. Current bracket [plug-in, param-logit] is ≤0.5 bits at M≤8, 15-60 bits at M=64. Plug-in biased low when #cond-bits > log₂(B/10); param-logit biased high (additive misspecification + finite-step optimisation slack — the GPT-2 run found a 0.77 bits/token slack from 200 Adam steps not fully fitting a 50257-dim bias, fixed by routing χ_trivial through the same head so slack cancels in Δχ). Tighten via: MLP head; more samples; cross-fit/debiased conditional-MI estimators. Method-ordering survives the bracket; absolute level needs the bracket tightened.

**C. Subset enumeration at large N** — 2^N intractable for N>14. MC-sample by size stratum, or evaluate only at task-relevant subsets (Def 3.3 λ-aggregate). Separable from A/B.

### 8.15 GPT-2-small first pass — `gpt2_condensation.py`

100k length-12 windows from OpenWebText, layer-6 residual at last position, TopK-32 SAE (K=4096, 8k steps, var_exp=0.89), PCA, random; param estimator with χ_trivial routed through the same head (slack cancels in Δχ). N=12, |P|=4095.

**Tag-size histograms** (no estimator involved):

| size→ | 0 | 1 | 2 | 3 | 4-10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SAE** | 2660 | 724 | 209 | 85 | 109 | 19 | **288** |
| **PCA** | 0 | 49 | 200 | 27 | 28 | 4 | **460** |
| **random** | 0 | 114 | 646 | 8 | 0 | 0 | 0 |

**PCA also spans the lattice at GPT-2 scale** — 460/768 components at the full set. Layer-6 residual at the last position has attended to the whole context, so most PC directions are mixtures of everything → flat MI → full-set tag. But PCA's *top-ΣMI* components (the ones that enter the LVM at small M) are tagged at {11,12}/{12} — they're the highest-variance directions, which are dominated by the most recent tokens (per-position MI 0.5-0.7 at pos 12 vs 0.17 at pos 1). SAE's top-ΣMI features are at the full set with flat MI≈0.2/pos. Random stays at sizes 1-3 only.

**Δχ profile, M=4, param** (slack-cancelled):

| |A| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sae0 | +3.64 | +3.52 | +3.40 | +3.28 | +3.16 | +3.04 | +2.92 | +2.80 | +2.67 | +2.55 | +2.43 | +2.31 | +3.04 |
| sae1 | +2.55 | +2.57 | +2.59 | +2.58 | +2.56 | +2.53 | +2.48 | +2.42 | +2.34 | +2.25 | +2.14 | +2.02 | +2.51 |
| **pca** | +0.68 | +1.22 | +1.64 | +1.96 | +2.20 | +2.36 | +2.45 | +2.49 | +2.48 | +2.42 | +2.32 | +2.17 | **+2.26** |
| random | +0.53 | +1.01 | +1.45 | +1.84 | +2.19 | +2.49 | +2.75 | +2.96 | +3.13 | +3.25 | +3.32 | +3.36 | +2.42 |

**Profile shapes match TinyStories** — SAE monotone-decreasing, PCA/random increasing. **Aggregate ordering doesn't**: PCA (+2.26) < random (+2.42) < SAE (+2.51..+3.04). PCA wins because its top-M features are local-high-MI (tagged at {11,12}, MI≈0.6 at pos 12), so they cost nothing for A⊆{1..10} and explain a lot for A∋{11,12}. SAE's are global-lower-MI (full-set tag, MI≈0.2/pos), costing ~4 bits at every singleton. sae1 beats PCA at |A|≥11; sae0 ties at |A|=12; both lose at |A|≤10.

**Three caveats before concluding "PCA wins at GPT-2":**

1. **The SAE is undertrained.** 8k steps, var_exp=0.89, dead=8.6% — vs production GPT-2 SAEs at >0.95, <1% dead. A better SAE's top features may have higher per-position MI (closing the gap to PCA's 0.6).
2. **Windows are random positions, not sentence-aligned.** TinyStories' SAE-win was driven by the "Once upon a time" feature — a position-1-anchored concept. With random windows there's no such anchor; the only structure is autoregressive recency, which is exactly what PCA-at-last-position captures.
3. **The relative-MI tagging hands PCA the win.** PCA's top components have MI 0.17 everywhere except 0.5-0.7 at positions 11-12, so the ½·max threshold tags them at {11,12}. With absolute-τ tagging they'd be at the full set (MI>τ everywhere), and PCA would look like SAE. The aggregate ordering is therefore tag-convention-dependent; the *profile shape* (SAE↓, PCA↑) is robust to it.

**What's robust at GPT-2**: random is strictly worst (only method whose profile monotone-increases all the way); SAE has the §8.7-predicted decreasing shape; SAE and PCA both span the lattice; aggregate ordering between them depends on tagging convention and SAE quality. **Next**: rerun with (a) a longer-trained or pretrained SAE, (b) sentence-aligned windows, (c) auto-interp on the GPT-2 features to see whether SAE's global features are concepts and PCA's are not.

### 8.16 GPT-2 caveat ablations — `gpt2_condensation.py`

#### 8.16.1 Longer SAE training (caveat 1)

Bumped SAE_STEPS 8k→30k, 3 seeds. var_exp 0.894→0.914, but dead 8.6%→24-26% (TopK without resampling accumulates dead features; the 8k point was a reasonable operating point). Top-feature ΣMI essentially unchanged (2.77→2.75). Aggregate Δχ at M=4/rel: SAE mean +2.77→+2.65 (3 seeds: +2.46, +2.72, +2.77). **Ordering vs PCA unchanged: PCA +2.26 still wins under rel-tagging.** A 4× longer train moves SAE by ~0.12 bits — caveat 1 does *not* explain the §8.15 PCA win. (A production SAE with resampling/aux-loss might differ; not tested.)

#### 8.16.3 Tag-convention sweep (caveat 3) — **this is the one that matters**

Same features, two tagging conventions:

| convention | SAE (3-seed) | PCA | random | SAE<all? |
|---|---|---:|---:|:---:|
| **rel** (½·max) | +2.65 (+2.46..+2.77) | **+2.26** | +2.42 | ✗ |
| **abs** (MI>0.02) | +2.65 (+2.46..+2.77) | +2.99 | +3.47 | **✓** |

SAE numbers are identical (its top-M features are full-set-tagged either way). PCA jumps +0.73, random +1.05 — under abs-τ, PCA's top components have MI≈0.17 at *every* position > 0.02, so they're full-set-tagged like SAE's, and SAE wins because its features are more informative per position. **Caveat 3 confirmed: the §8.15 "PCA wins" is entirely tag-convention-dependent.** Under abs-τ the GPT-2 ordering matches TinyStories (SAE ≺ PCA ≺ random). The relative-MI threshold hands PCA an advantage by letting recency-peaked-but-everywhere-informative components claim small tags. **Profile shape (SAE ↓, PCA ↑, random ↑↑) is invariant to tag convention** — that's the robust signal at both scales.

#### 8.16.2 Sentence-aligned windows (caveat 2)

`--aligned`: 100k length-12 windows starting right after `. ! ? \n` boundaries. Same 30k SAE, same analyze.

| windows | tag | SAE (3-seed) | PCA | random | SAE<all? |
|---|---|---|---:|---:|:---:|
| random | rel | +2.65 | +2.26 | +2.42 | ✗ |
| **aligned** | rel | +2.61 (+2.40..+2.73) | +2.20 | +2.50 | ✗ |
| random | abs | +2.65 | +2.99 | +3.47 | ✓ |
| **aligned** | abs | +2.54 (+2.30..+2.68) | +3.09 | +3.47 | ✓ |

**Caveat 2 does *not* explain the result.** Aligned numbers are within ~0.1 bits of random-window at every cell; the rel-vs-abs flip is identical. Tag-size histograms shift down by 1-2 (aligned SAE has only ~12 features at the full set vs 328 random-window, with the mass moving to sizes 9-11) because position-1 entropy is low (sentence-start tokens), but the top-M features and their χ contributions are unchanged. Unlike TinyStories (where alignment created a single dominant template feature), OpenWebText sentence starts are too diverse to anchor a global concept.

**Summary of caveat ablations**: of §8.15's three caveats, only **#3 (tag convention) is load-bearing**. The §8.15 "PCA narrowly wins" is the relative-MI threshold rewarding PCA's recency-peaked-but-everywhere-informative components with small tags. Under abs-τ (or any convention that doesn't), SAE ≺ PCA ≺ random at GPT-2 just as at TinyStories. Longer SAE training (#1) and sentence alignment (#2) move things by <0.15 bits.

#### 8.16.4 Auto-interp at GPT-2 — `gpt2_autointerp.py`

Same explain→score loop as §8.11 (Haiku 4.5, 12 ON + 12 OFF exemplars, 20 held-out predictions), full GPT-2 tokenizer for decoding. Random-window 30k SAE.

| method | mean bal-acc | mean MI | sample explanations |
|---|---:|---:|---|
| sae0 | **0.50** | 0.00 | k=1655 «contains a Wikipedia…», k=2866 «product names», k=516 «dependent clause» — all 0.45-0.50 |
| pca | 0.52 | 0.01 | k=3 «geographic location», k=6 «person's name» — all 0.40-0.60 |
| random | 0.51 | 0.02 | k=43 «contains a quotation» 0.65 (best of any) |

**All methods at chance.** Unlike TinyStories (SAE 0.62, others 0.52), no GPT-2 method's top-ΣMI features are LLM-explainable from 12-token random windows. The LLM generates plausible hypotheses but they don't predict held-out activations. Consistent with the flat MI≈0.2/pos profiles: these features are diffusely informative about token identity (text register, formatting, broad topic) rather than crisply nameable concepts. This is *not* a failure of SAE specifically — PCA and random are equally uninterpretable. The TinyStories auto-interp gap was driven by one crisp template feature ("once upon a time"); OpenWebText random windows have no analogous anchor.

**§8.16 bottom line — what survives from §8.15:**

| §8.15 claim | status |
|---|---|
| Profile shape: SAE ↓, PCA ↑, random ↑↑ | **survives** (both alignments, both tag conventions, 8k & 30k SAE) |
| random strictly worst at large \|A\| | **survives** |
| SAE & PCA both span the lattice | **survives** (random-window); aligned shifts mass to sizes 9-11 |
| "PCA narrowly wins on aggregate" | **artifact of relative-MI tagging** (caveat 3). Under abs-τ, SAE wins by 0.3-0.9 bits. Caveats 1 & 2 are immaterial (<0.15 bits). |
| (TinyStories) SAE > others on auto-interp | **does not transfer** — all GPT-2 methods at chance on 12-token random windows. |

### 8.17 Ground-truth toy: min-over-rate isolates SAE's advantage — `superposition_toy.py` + `threshold_sweep.py`

The TinyStories threshold sweep showed median-binarization confounds **sparsity-match** with **scope-match**: SAE's "fired" gives ~5% ON, PCA's "sign" gives 50%, so SAE's median-win was partly just cheaper facts. At matched ON-rate the methods tied on TinyStories. To test scope-match alone, built a toy with known answers.

**Setup.** 7 binary factors with binary-tree scopes on N=8 ({1..8}, {1..4}, {5..8}, {1,2}, {3,4}, {5,6}, {7,8}), each ~Bernoulli(0.15), packed into ℝ⁶ via W = [I₆ ‖ **1**/√6] (max|cos|=0.41). X_i = digit-encoding of the 3 in-scope factors + a private bit. Oracle (true factors @ true scopes) scores Δχ = **−3.74**.

**Recovery (pipeline-independent).** SAE-L1 (K=64, λ=0.03): mean alignment **0.85** (6/7 factors >0.90). PCA 0.61, random 0.59. So SAE genuinely de-mixed; PCA didn't.

**Pipeline fix: replace "binarize at median" with "binarize at the rate that minimizes χ".** At any *fixed* rate the ordering scrambles; each method's *achievable minimum* is different:

| τ, M | sae-l1 | pca | random |
|---|---|---|---|
| rel, 4 | **−3.22** @15% | −1.34 @10% | −0.69 @10% |
| rel, 7 | **−2.81** @15% | −1.31 @10% | −0.41 @50% |
| abs, 4 | **−3.22** @15% | −2.10 @30% | −1.10 @15% |
| abs, 7 | **−2.87** @15% | −2.27 @30% | −1.07 @50% |

**SAE-L1 ≺ PCA ≺ random at every (τ, M)**, reaching 86% of oracle. SAE-L1's argmin is always **15% — the true factor rate**: minimising χ *finds* the right discretization. PCA's argmin wanders (10–30%); its best is 1-2 bits behind. The min-over-rate comparison is robust to the two choices that previously flipped the ordering (rel/abs τ, M).

**Scope-recovery (direct).** At rate=15%, rel-τ: of the 7 best-aligned features, sae-l1 gets the *exact* true scope for **6/7**; pca 5/7; random 2/7. The χ gap over PCA comes mostly from sae-l1's facts being closer to the true factor *values* (alignment 0.85 vs 0.61) → conditioning on them reduces H(X_i|·) more.

**Upshot.** §8.14-A1 (discretization) is not an arbitrary choice — it's a one-dimensional parameter the score itself optimizes. Min-over-rate makes SAE-vs-PCA robust on ground truth.

**TinyStories min-over-rate** (`threshold_sweep.py`, big model, TopK SAE, rel-τ):

| M | sae | pca | random |
|---|---|---|---|
| 4 | **−0.38** @5% | +0.20 @5% | −0.13 @5% |
| 8 | **+0.02** @5% | +0.81 @5% | +0.36 @5% |

SAE wins under min-over-rate (by 0.6-0.8 over PCA, 0.3 over random). All argmins at 5% — the smallest rate tested — suggesting the true "concept rate" in TinyStories sentence openings is very low. Margin over PCA is smaller than on the toy (0.6 vs 1-2 bits), consistent with TinyStories having less clean factor structure.

**GPT-2 min-over-rate** (30k TopK SAE × 3 seeds, rates {3,5,10,20}%, rel-τ, M=4):

| rate | sae0 | sae1 | sae2 | pca | random |
|---:|---:|---:|---:|---:|---:|
| 3% | +0.56 | +0.43 | **+0.38** | +0.44 | +0.58 |
| 5% | +0.83 | +0.68 | +0.71 | +0.70 | +0.72 |
| 10% | +1.21 | +1.18 | +0.89 | +1.01 | +1.05 |
| 20% | +1.93 | +1.86 | +1.91 | +1.52 | +1.68 |

**Extended to rates {0.5, 1, 2}%**: all curves still monotone-increasing; all argmins at 0.5%. At 0.5%: **pca (+0.09) < random (+0.13) < sae (+0.16..+0.17)**. PCA narrowly wins; all three within 0.08 bits. The curves haven't bottomed — at 0.5% ON only 500/100k samples are ON, so going lower hits estimation noise before resolving the ordering. **At GPT-2 with random 12-token OpenWebText windows, min-over-rate shows no meaningful separation** — consistent with §8.16.4 (auto-interp at chance for all). The score correctly reports "no method found factor structure here."

**§8.17 bottom line.** Min-over-rate makes the comparison robust to the discretization confound. On the ground-truth toy SAE wins by ~2 bits and the score's argmin lands on the true factor rate; on TinyStories SAE wins by ~0.4 bits; on GPT-2 all three methods are within 0.08 bits (no separation). The gap tracks how much clean factor structure the data has — which is what you'd expect if the score is measuring "did you find the factors," and there are progressively fewer to find.

### 8.18 Why the GPT-2 null, and what flips it — `gpt2_condensation.py --dataset tinystories`

#### 8.18a GPT-2 on TinyStories sentence-openings: SAE separates

Same GPT-2-small layer-6 residual, same 30k-step TopK-32 SAE, same N=12 / M=4 / rel-τ / parametric pipeline — only change is the data: 100k length-12 GPT-2-tokenized windows starting at TinyStories sentence boundaries (story-start + post-period) instead of random OpenWebText positions.

| rate | sae0 | pca | random |
|---:|---:|---:|---:|
| 0.5% | −0.15 | +0.01 | +0.05 |
| 1% | **−0.18** | +0.05 | −0.03 |
| 2% | −0.10 | +0.14 | +0.23 |
| 3% | +0.06 | +0.25 | +0.34 |
| 5% | +0.19 | +0.39 | +0.57 |
| 10% | +0.53 | +0.63 | +0.93 |
| 20% | +1.35 | +1.01 | +1.32 |

**Min-over-rate: SAE −0.18 @ 1% < random −0.03 @ 1% < PCA +0.01 @ 0.5%. SAE < all ✓.** SAE is the only method that clearly beats trivial; its curve has a proper minimum at 1% (turns up at 0.5%). PCA is monotone-increasing from 0.5%. Gap SAE-vs-PCA = **0.19 bits** — between TinyStories small-LM (0.4) and GPT-2-OpenWebText (0.08).

**Interpretation.** The §8.17 OpenWebText null was a *data* property, not a model or SAE limitation. GPT-2's residual stream, when exposed to TinyStories sentence-openings, encodes the same slot-aligned structure that the small LM's did (SAE var_exp 0.96; 44% dead features — TinyStories activates a small subspace of GPT-2's representations). The score detects it. The gradient now reads: ground-truth toy (~2 bits) > TinyStories small-LM (~0.4) > **GPT-2 on TinyStories (~0.19)** > GPT-2 on OpenWebText (~0). The metric tracks how slot-structured the *data* are, holding the model+method fixed.

#### 8.18b Literature: how existing GPT-2 SAE work relates to our X_i framing

The standard GPT-2-small SAE setup ([Bloom 2024](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD); Neuronpedia/SAELens) trains on **OpenWebText**, ~300M-1B tokens, no fixed window — features are evaluated per token, not per window. Feature taxonomy work consistently finds that **<0.1% of features are positional** (fire on absolute position; selected by I(act, pos)>0.05 per [Voita et al. 2023 / EleutherAI auto-interp blog](https://blog.eleuther.ai/autointerp/)), concentrated in early layers ([Gurnee et al. 2024](https://arxiv.org/abs/2406.04093v1) report the same for neurons). The vast majority are token-identity, local-context, or topic-level — i.e., features whose activation at position p is determined mostly by the token at p and its immediate neighbours, *not* by which absolute slot p is in.

**Implication for our score.** We define X_i = token at position i and ask "does this feature have MI with multiple X_i?" In random OpenWebText windows, almost every non-positional feature has roughly flat MI across positions (it's a token/context detector, agnostic to slot), so MI-tagging puts everything at the full set or a recency-weighted suffix. The score then sees no scope diversity — exactly the §8.15/§8.17 result. This isn't an SAE failure or a score failure; **random OpenWebText windows have no slot-aligned factor structure for the score to reward**. The TinyStories small-LM result worked because sentence-aligned children's-story openings *do* have slot structure ("Once upon a time there was a [noun]").

A negative datapoint worth noting: [Chaudhary & Geiger 2024 (RAVEL)](https://arxiv.org/abs/2409.04478) find open-source GPT-2 SAEs *underperform* the neuron baseline at disentangling factual attributes (city→country vs city→continent). So "SAE features ≻ baselines" is not a given even on tasks designed for it.

**What this suggests for getting a positive at GPT-2 scale**: use data where positions carry distinct generative roles. Options: (a) GPT-2 on TinyStories sentence-openings (§8.18a); (b) a templated dataset with known slot fills (§8.18c); (c) read residual at *every* position and tag features per-position (changes the X_i semantics — features become per-token, scope becomes "which other tokens this token's feature is about").

#### 8.18c GPT-2 on a templated dataset: the negative control

`--dataset templated`: 10⁴ sentences "{NAME} went to the {PLACE} and saw a {ADJ} {THING}.", each slot from 10 single-GPT-2-token words, N=11. ΣH(X_i)=13.3 bits (4 slots × log₂10; 7 positions constant).

| rate | sae0 | pca | random |
|---:|---:|---:|---:|
| 0.5% | +0.11 | +0.10 | +0.11 |
| 10% | **+0.02** | +0.20 | +0.12 |

Min-over-rate: SAE +0.02 @ **10%** < random +0.07 < PCA +0.10. SAE < all ✓ but the gap is tiny (0.08).

**Why tiny:** the 4 factors are *independent and each at a fixed single position* — there is no cross-positional shared structure. The optimal filing is trivial (each slot in its own singleton); any multi-position fact is wasted. The score correctly reports all methods ≈ trivial. SAE's argmin at 10% is the per-value rate (each slot value occurs 1/10 of the time) — the score again finds the true rate — and SAE gets closest to 0, but there's nothing to win.

**§8.18 synthesis.** The score separates SAE from PCA when, and only when, the data have **shared facts across positions** for SAE to find:

| dataset | shared structure | SAE−PCA gap (min-over-rate, bits) |
|---|---|---:|
| ground-truth toy (§8.17) | 7 hierarchical factors, *known* shared scopes | **1.9** |
| TinyStories (small LM) | story-opening templates, narrative roles | 0.40 |
| **GPT-2 / TinyStories** | same templates, GPT-2's encoding | **0.19** |
| GPT-2 / templated | 4 independent slot fills, *no* shared scopes | 0.08 |
| GPT-2 / OpenWebText | random 12-token windows | −0.07 |

The score is measuring exactly what it should: did the method find the *shared* facts that span positions. Slot-aligned-but-independent (templated) and slot-agnostic (OpenWebText) both correctly null out.

#### 8.18d  Arithmetic — null because GPT-2 can't do the task

" 3 7 + 5 8 = 9 5"-format 2-digit addition (sum<100, 3240 unique problems), residual at "=", layer 8. Min-over-rate: SAE +0.07, PCA +0.09, random +0.05 — null (all within 0.04). **Capability check**: GPT-2's top-1 prediction at "=" is correct for c1 only **0.7%** of the time (digit-constrained 0.7%; chance 10%); c0 8.7% (≤chance). It predicts " 1" 62% of the time regardless of inputs. The residual doesn't encode the carry bit because the model never computes it; the score's null is correct.

#### 8.18e  Induction (50-word pool) — PCA wins; categorical-factor regime

" w1 w2 w3 w4 w5 w1 → w2", 50-word single-token pool, N=7, residual at the repeat (pos 5), layer 5. Task accuracy 75% (top-1, vs 2% chance) — GPT-2's induction heads work. Shared structure: t1 scope {1,6}, **t2 scope {2,7}** (the induction signal). Min-over-rate, M=4: SAE −0.08 @2%, **PCA −0.42 @20%** (still falling), random −0.08 @5%. **PCA wins by 0.34.** Why: t2 is a *50-way categorical* — needs ~5.6 bits to encode. SAE's sparse features at their natural ~2% rate are one-hot ("X_6 = specific word"); 4 of those cover 8% of the space. PCA's 4 coarse 80/20 cuts code ~4 bits — closer to what's needed. The structure is real and the score sees it (all methods beat trivial); **SAE loses because M=4 binary one-hots can't represent a 50-way categorical**. This is the dual of §8.18c: there the slots were *independent* (no shared structure → null); here the shared fact is *high-cardinality categorical* (PCA's coarse cuts win).

#### 8.18e′  Induction (8-word pool) — PCA still wins, gap shrinks

Same as 8.18e with pool=8. Min-over-rate: SAE −0.02 @10%, PCA −0.12 @20%, random −0.04 @20%. PCA still wins by 0.10. So even with the categorical down to 3 bits, 4 SAE one-hots lose to 4 PCA cuts. Argmins all at 10-20% — far from SAE's natural 2% rate.

#### 8.18f  Synthesis: when SAE wins vs PCA under min-over-rate

| dataset | shared-fact type | model computes it? | SAE−PCA gap |
|---|---|---|---:|
| ground-truth toy | sparse binary, hierarchical | (constructed) | **+1.9** |
| TinyStories (small LM & GPT-2) | sparse binary template flags | yes | +0.40 / +0.19 |
| GPT-2 / templated | none (independent slots) | trivially | +0.08 (null) |
| GPT-2 / arithmetic | binary (carry) | **no** (0.7% acc) | +0.02 (null) |
| GPT-2 / OpenWebText | none (no slot alignment) | n/a | −0.07 (null) |
| **GPT-2 / induction (50)** | **50-way categorical, exact-equality** | yes (75% acc) | **−0.34** |
| GPT-2 / induction (8) | 8-way categorical | yes | −0.10 |

The score separates SAE from PCA when the data have **shared facts** that are **sparse-binary** (a few discrete flags spanning positions). It correctly nulls when (a) there's no shared structure, (b) the model didn't compute it, or (c) the shared fact is high-cardinality categorical with exact-equality constraints — where PCA's coarse cuts encode the categorical better than SAE's one-hots at fixed M. (c) is not a score artifact: with M=4 binary features and a 50-way fact, PCA's 4 bits genuinely cover more of it than SAE's 4 one-hots; the score is reporting that correctly. The blog should present (c) honestly as "the score isn't just 'SAE wins'; it distinguishes the regime where SAE's sparsity assumption matches the data."
