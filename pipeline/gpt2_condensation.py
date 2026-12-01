"""
Condensation scoring at GPT-2 scale (§8.12 recipe).

  X_i  = GPT-2 token at position i in a length-N window (i=1..N)
  Y_A  = MI-tagged binarized features (TopK SAE / PCA / random) on the
         layer-L residual stream at the last position of the window

Reuses MI_bits, binarize_and_tag, compute_chi, H_cond_parametric from
tinystories_condensation; only the model + activation extraction differ.

  --stage train   : load GPT-2-small, sample B windows from OpenWebText,
                    dump layer-L residual + tokens.
  --stage sae     : train TopK SAE on the dumped activations, save.
  --stage analyze : MI-tag SAE/PCA/random, compute χ with the parametric
                    estimator, sweep TOP_M, report Δχ profile + ordering.
"""

import argparse
import math
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

import tinystories_condensation as tc

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- knobs -----------------------------------------------------------------
N = 12                  # window length |I|
LAYER = 6               # which residual-stream layer to read
B_WIN = 100_000         # number of windows
D_MODEL = 768           # GPT-2-small
READ_POS = -1           # which position's residual to read (last by default)
K_SAE = 4096
SAE_TOPK = 32
SAE_STEPS = 30000
TOP_M_SWEEP = (4,)          # M=4 only for the min-over-rate run
SAE_SEEDS = (0,)            # one seed; seed variation already established (§8.16)
OUT = tc.out_dir("condensation_out_gpt2")
TAG_MODES = ("rel",)        # rel only; rel/abs already swept (§8.16.3)
BIN_RATES = (0.5, 1, 2, 3, 5, 10, 20)  # §8.17 min-over-rate; low end is where the minima are


# ========================================================== stage: extract acts
@torch.no_grad()
def stage_train():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from datasets import load_dataset
    print("[gpt2] loading model + tokenizer...")
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE).eval()
    print(f"[gpt2] params={sum(p.numel() for p in model.parameters()):,}  "
          f"layers={model.config.n_layer}  d={model.config.n_embd}")

    mode = "sentence-aligned" if ALIGNED else "random-position"
    print(f"[gpt2] dataset={DATASET} {mode}, sampling {B_WIN} length-{N} "
          f"windows...")
    if DATASET == "arithmetic":
        # 2-digit addition with sum < 100, formatted so each symbol is one
        # GPT-2 token.  Few-shot: K_SHOTS fixed examples then the target.
        # X = the 8 target tokens; residual is read at the target's "=" so
        # features are what the model computed *with the shots in context*.
        import itertools, random as pyr
        pyr.seed(0)
        def fmt(a, b):
            return (f" {a//10} {a%10} + {b//10} {b%10} = "
                    f"{(a+b)//10} {(a+b)%10}")
        SHOTS = [(12, 34), (51, 27), (48, 16)][:K_SHOTS]
        prefix = ",".join(fmt(a, b) for a, b in SHOTS)
        prefix_ids = tok(prefix + ",").input_ids if SHOTS else []
        L_PRE = len(prefix_ids)
        wins, full, meta = [], [], []
        for a, b in itertools.product(range(10, 100), repeat=2):
            if a + b >= 100:
                continue
            tgt_ids = tok(fmt(a, b)).input_ids
            assert len(tgt_ids) == 8
            full.append(torch.tensor(prefix_ids + tgt_ids, dtype=torch.long))
            wins.append(torch.tensor(tgt_ids, dtype=torch.long))
            meta.append({"a1": a//10, "a0": a%10, "b1": b//10, "b0": b%10,
                         "c1": (a+b)//10, "c0": (a+b)%10,
                         "carry": int(a%10 + b%10 >= 10)})
        idx = list(range(len(meta))); pyr.shuffle(idx)
        wins = [wins[i] for i in idx]; meta = [meta[i] for i in idx]
        full = [full[i] for i in idx]
        while len(wins) < B_WIN:
            j = pyr.randrange(len(meta))
            wins.append(wins[j].clone()); meta.append(meta[j])
            full.append(full[j].clone())
        wins, meta, full = wins[:B_WIN], meta[:B_WIN], full[:B_WIN]
        X = torch.stack(wins)
        Xfull = torch.stack(full)
        FACTORS = meta
        # task-accuracy probe: does few-shot let GPT-2 predict c1, c0?
        with torch.no_grad():
            lp = model(Xfull[:2000, :L_PRE + 6].to(DEVICE)).logits[:, -1, :]
            pred_c1 = lp.argmax(-1).cpu()
            acc_c1 = (pred_c1 == Xfull[:2000, L_PRE + 6]).float().mean().item()
            lp2 = model(Xfull[:2000, :L_PRE + 7].to(DEVICE)).logits[:, -1, :]
            acc_c0 = (lp2.argmax(-1).cpu() == Xfull[:2000, L_PRE + 7]
                      ).float().mean().item()
        print(f"[gpt2] arithmetic: {tuple(X.shape)}  shots={K_SHOTS} "
              f"prefix_len={L_PRE}  carry-rate="
              f"{sum(m['carry'] for m in meta)/len(meta):.2f}  "
              f"task-acc c1={acc_c1:.3f} c0={acc_c0:.3f}")
        # extract residuals from the FULL prompt (with shots), at target's "="
        print(f"[gpt2] extracting layer-{LAYER} residual at target-'=' "
              f"(full pos {L_PRE + 5})...")
        acts = torch.empty(B_WIN, D_MODEL, dtype=torch.float32)
        bs = 128
        for j in range(0, B_WIN, bs):
            out = model(Xfull[j:j + bs].to(DEVICE), output_hidden_states=True)
            acts[j:j + bs] = out.hidden_states[LAYER][:, L_PRE + 5, :].float().cpu()
            if j % (bs * 80) == 0:
                print(f"  {j}/{B_WIN}")
        os.makedirs(OUT, exist_ok=True)
        torch.save({"acts": acts, "X": X, "vocab": tok.vocab_size,
                    "layer": LAYER, "factors": FACTORS,
                    "itos": [tok.decode([i]) for i in range(1000)]},
                   f"{OUT}/gpt2_acts.pt")
        print(f"[gpt2] saved → {OUT}/gpt2_acts.pt  acts={tuple(acts.shape)}")
        return  # skip the generic extraction below
    elif DATASET == "induction":
        # AB...A→B induction. 5 distinct words from a 50-word single-token
        # pool, then repeat w1; X_7 = w2 (the induction answer).  N=7.
        # Read at the repeat (pos 5, 0-indexed).  GPT-2 does this at ~76% acc.
        # Factors: t1..t5 (which word, 0..49).  Shared structure: t1 has scope
        # {1,6}; t2 has scope {2,7} — that's the induction signal.
        import random as pyr
        pyr.seed(0)
        full_pool = ("cat dog red sun box hat car cup bed map pen key bag fan "
                     "jar leg net owl pig rat tea van web yak zip arm bus cow "
                     "den fox gym hen ice jam kid log mud nun oak pan rug sea "
                     "toe vet wax zoo ash bay cob fig").split()
        POOL = full_pool[:POOL_SIZE]
        pool_ids = [tok(" " + w).input_ids[0] for w in POOL]
        assert all(len(tok(" " + w).input_ids) == 1 for w in POOL)
        wins, meta = [], []
        for _ in range(B_WIN):
            picks = pyr.sample(range(len(POOL)), 5)
            ids = [pool_ids[picks[j]] for j in range(5)]
            ids += [pool_ids[picks[0]], pool_ids[picks[1]]]  # repeat, answer
            wins.append(torch.tensor(ids, dtype=torch.long))
            meta.append({f"t{j+1}": picks[j] for j in range(5)})
        X = torch.stack(wins)
        FACTORS = meta
        # quick task-accuracy probe
        with torch.no_grad():
            logp = model(X[:2000, :6].to(DEVICE)).logits[:, -1, :]
            acc = (logp.argmax(-1).cpu() == X[:2000, 6]).float().mean().item()
        print(f"[gpt2] induction: {tuple(X.shape)}  pool={len(POOL)}  "
              f"task-acc(top1)={acc:.3f}")
        SENT_END = set(); ds = []
    elif DATASET == "templated":
        # GPT-2-scale analogue of the superposition toy: known slot structure.
        # 4 independent factors (name/place/adj/thing) at known token positions.
        # All slot words chosen so the GPT-2 tokenization is exactly 1 token
        # in their position → fixed slot indices: NAME=X_1, PLACE=X_5,
        # ADJ=X_9, THING=X_10 (1-indexed); template length = 11 → use --n 11.
        import itertools, random as pyr
        NAMES = "Tom Sam Max Anna Ben Jack John Tim Kate Bob".split()
        PLACES = "park store lake school farm city woods house hill road".split()
        ADJS = "big red old small blue happy tiny soft new dark".split()
        THINGS = "dog cat bird tree car book ball fish hat rock".split()
        pyr.seed(0)
        wins, meta = [], []
        combos = list(itertools.product(range(10), repeat=4))
        pyr.shuffle(combos)
        for n, p, aj, t in combos[:B_WIN]:
            s = (f"{NAMES[n]} went to the {PLACES[p]} and saw a "
                 f"{ADJS[aj]} {THINGS[t]}.")
            ids = tok(s, return_tensors="pt").input_ids[0]
            if len(ids) >= N:
                wins.append(ids[:N].clone())
                meta.append((n, p, aj, t))
        # pad to B_WIN by resampling if needed
        while len(wins) < B_WIN:
            j = pyr.randrange(len(wins))
            wins.append(wins[j].clone()); meta.append(meta[j])
        X = torch.stack(wins)
        print(f"[gpt2] templated windows: {tuple(X.shape)}  "
              f"unique={len(set(meta))}  vocab={tok.vocab_size}")
        # skip the streaming-ds loop below
        SENT_END = set(); ds = []
    elif DATASET == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train",
                          streaming=True)
        # TinyStories sentences are short and templated; sentence-aligned
        # gives the analogue of the small-LM TinyStories experiment.
        ALIGNED_LOCAL = True
    else:
        ds = load_dataset("Skylion007/openwebtext", split="train",
                          streaming=True, trust_remote_code=True)
        ALIGNED_LOCAL = ALIGNED
    if DATASET not in ("templated", "arithmetic", "induction"):
        SENT_END = {tok.encode(t)[0] for t in (".", "!", "?", ".\n", "!\n",
                                               "?\n", ".\"", "!\"", "?\"")}
        wins = []
    for rec in ds:
        ids = tok(rec["text"], return_tensors="pt").input_ids[0]
        if len(ids) < N + 4:
            continue
        if ALIGNED_LOCAL:
            # also include j=-1 → window starts at the very first token
            # (story openings), since TinyStories sentences begin the file.
            starts = [0] + [j + 1 for j in range(len(ids) - N - 1)
                            if int(ids[j]) in SENT_END]
            starts = starts[:32]
        else:
            starts = list(range(0, len(ids) - N, max(1, len(ids) // 8)))
        for s in starts:
            wins.append(ids[s:s + N].clone())
            if len(wins) >= B_WIN:
                break
        if len(wins) >= B_WIN:
            break
    if DATASET not in ("templated", "arithmetic", "induction"):
        X = torch.stack(wins)                                # (B, N)
        print(f"[gpt2] windows: {tuple(X.shape)}  vocab={tok.vocab_size}")

    print(f"[gpt2] extracting layer-{LAYER} residual at position {READ_POS}...")
    acts = torch.empty(B_WIN, D_MODEL, dtype=torch.float32)
    bs = 256
    for j in range(0, B_WIN, bs):
        out = model(X[j:j + bs].to(DEVICE), output_hidden_states=True)
        acts[j:j + bs] = out.hidden_states[LAYER][:, READ_POS, :].float().cpu()
        if j % (bs * 40) == 0:
            print(f"  {j}/{B_WIN}")
    os.makedirs(OUT, exist_ok=True)
    extra = {"factors": FACTORS} if DATASET in ("arithmetic", "induction") else {}
    torch.save({"acts": acts, "X": X, "vocab": tok.vocab_size, "layer": LAYER,
                **extra,
                "itos": [tok.decode([i]) for i in range(min(1000, tok.vocab_size))]},
               f"{OUT}/gpt2_acts.pt")
    print(f"[gpt2] saved → {OUT}/gpt2_acts.pt  acts={tuple(acts.shape)}")


# ================================================================== stage: SAE
def stage_sae():
    d = torch.load(f"{OUT}/gpt2_acts.pt", weights_only=True)
    acts = d["acts"].to(DEVICE)
    saes = {}
    for seed in SAE_SEEDS:
        print(f"\n[sae] seed={seed}  K={K_SAE}  topk={SAE_TOPK}  "
              f"steps={SAE_STEPS}")
        torch.manual_seed(seed)
        sae = tc.SAE(D_MODEL, K_SAE, SAE_TOPK).to(DEVICE)
        opt = torch.optim.Adam(sae.parameters(), lr=3e-4)
        n = acts.shape[0]
        for step in range(SAE_STEPS):
            idx = torch.randint(0, n, (4096,), device=DEVICE)
            x = acts[idx]
            recon, f = sae(x)
            loss = F.mse_loss(recon, x)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 1000 == 0:
                with torch.no_grad():
                    recon, f = sae(acts[:20000])
                    ve = 1 - (acts[:20000] - recon).var() / acts[:20000].var()
                    dead = (f.sum(0) == 0).float().mean()
                print(f"  step {step:5d}  var_exp={ve:.3f}  dead={dead:.2%}")
        saes[seed] = {k: v.cpu() for k, v in sae.state_dict().items()}
    torch.save(saes, f"{OUT}/gpt2_saes.pt")
    print(f"[sae] saved {len(saes)} SAEs → {OUT}/gpt2_saes.pt")


# ============================================================= stage: analyze
def stage_analyze():
    d = torch.load(f"{OUT}/gpt2_acts.pt", weights_only=True)
    acts_cpu, X_tok, vocab = d["acts"], d["X"], d["vocab"]
    B = acts_cpu.shape[0]
    X = X_tok.numpy().astype(np.int64)  # (B, N)
    I = set(range(1, N + 1))
    P = tc.powerset_nonempty(I)
    print(f"[analyze] acts={tuple(acts_cpu.shape)}  X={tuple(X.shape)}  "
          f"vocab={vocab}  |P|={len(P)}")

    # χ_trivial via the *same* parametric head so Δχ cancels optimisation slack
    tc._H_COND = tc.H_cond_parametric
    tc._VOCAB_SPLIT = vocab
    chi_triv, h_triv = tc.compute_chi(np.zeros((B, 0), np.int8), [], X, P)
    h_plugin = sum(tc.H_from_keys(X[:, i]) for i in range(N))
    print(f"[analyze] Σ H(X_i): plugin={h_plugin:.2f}  param-head={h_triv:.2f} "
          f"(slack={h_triv-h_plugin:+.2f} — cancels in Δχ)")

    acts = acts_cpu.to(DEVICE)
    methods = {}

    saes = torch.load(f"{OUT}/gpt2_saes.pt", weights_only=True)
    for seed, sd in saes.items():
        sae = tc.SAE(D_MODEL, K_SAE, SAE_TOPK).to(DEVICE)
        sae.load_state_dict(sd)
        with torch.no_grad():
            f = []
            for j in range(0, B, 8192):
                _, fj = sae(acts[j:j + 8192])
                f.append(fj.cpu())
        methods[f"sae{seed}"] = torch.cat(f).numpy()[:, None, :]  # (B,1,K)

    K_lin = min(K_SAE, D_MODEL)
    print(f"[analyze] PCA (K={K_lin})...")
    mu = acts.mean(0)
    _, _, Vt = torch.linalg.svd(acts[:40000] - mu, full_matrices=False)
    methods["pca"] = ((acts - mu) @ Vt[:K_lin].T).cpu().numpy()[:, None, :]

    print(f"[analyze] random (K={K_lin})...")
    torch.manual_seed(0)
    Wr = torch.randn(D_MODEL, K_lin, device=DEVICE)
    Wr = Wr / Wr.norm(dim=0, keepdim=True)
    methods["random"] = (acts @ Wr).cpu().numpy()[:, None, :]

    # ---- factor-recovery (arithmetic only): does any feature align with the
    # known factors (a1, a0, b1, b0, carry, c1, c0)?  Pearson |corr|.
    if "factors" in d:
        F = d["factors"]
        keys = list(F[0].keys())
        Z = np.array([[m[k] for k in keys] for m in F], float)  # (B, n_fact)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
        print(f"\n[recovery] max |corr| of any feature with each known factor:")
        print(f"  {'':<8} " + "  ".join(f"{k:>6}" for k in keys) + "   mean")
        for name, feats in methods.items():
            f1 = feats[:, 0, :]
            f1 = (f1 - f1.mean(0)) / (f1.std(0) + 1e-8)
            C = np.abs(f1.T @ Z) / B  # (K, n_fact)
            mx = C.max(0)
            print(f"  {name:<8} " + "  ".join(f"{v:>6.2f}" for v in mx)
                  + f"   {mx.mean():.2f}")
        # also check: which feature best predicts CARRY, and what's its
        # MI-tag scope at the SAE's argmin rate?
        carry_idx = keys.index("carry") if "carry" in keys else None
        if carry_idx is not None:
            print(f"\n[recovery] best carry-predicting feature per method "
                  f"(at rate=argmin from sweep below — we'll fill this in):")

    # MI-tag (reuse tc.binarize_and_tag; READ_POS = -1 reads our single pos)
    by_size = {sz: [A for A in P if len(A) == sz] for sz in range(1, N + 1)}
    w = np.array([math.comb(N, s) for s in range(1, N + 1)], float)
    w /= w.sum()

    def tag_of(mi_row, mode):
        if mode == "rel":
            thr = max(tc.MI_TAU_ABS, tc.MI_TAU_REL * mi_row.max())
        else:
            thr = tc.MI_TAU_ABS
        return frozenset(int(i + 1) for i in np.where(mi_row > thr)[0])

    def binarize_at(f, rate_pct):
        """top-rate% by rank → ON, ties broken by tiny noise."""
        Bn, Kf = f.shape
        fj = f + np.random.default_rng(0).normal(0, 1e-9, f.shape)
        order = np.argsort(-fj, 0)
        on = np.zeros_like(f, dtype=np.int8)
        np.put_along_axis(on, order[:int(Bn * rate_pct / 100)], 1, axis=0)
        return on

    def mi_of(on):
        Kf = on.shape[1]
        f3 = on[:, None, :].astype(np.float32)
        _, _, mi = tc.binarize_and_tag(f3, X)  # GPU-batched MI; binarise is no-op
        return mi

    tagged, results = {}, {}
    for name, feats in methods.items():
        Kf = feats.shape[2]
        f1 = feats[:, 0, :]                        # (B, K)
        print(f"\n[{name}] {Kf} features × {len(BIN_RATES)} rates × "
              f"{len(TAG_MODES)} tag-modes × {N} positions...")
        for rate in BIN_RATES:
            on = binarize_at(f1, rate)
            mi_per = mi_of(on)
            order = np.argsort(-mi_per.sum(1))
            for tm in TAG_MODES:
                tags = [tag_of(mi_per[k], tm) for k in range(Kf)]
                if rate == BIN_RATES[0] and tm == "rel":
                    th = Counter(len(t) for t in tags)
                    print(f"  rate={rate}% rel tag-size hist: "
                          f"{dict(sorted(th.items()))}")
                for M in TOP_M_SWEEP:
                    sel_k = [int(k) for k in order[:M]]
                    sel_tags = [tags[k] if tags[k] else frozenset(I)
                                for k in sel_k]
                    chi, _ = tc.compute_chi(on[:, sel_k], sel_tags, X, P)
                    dprof = [np.mean([chi[A] - chi_triv[A] for A in by_size[sz]])
                             for sz in range(1, N + 1)]
                    agg = float(np.dot(dprof, w))
                    results[(name, M, tm, rate)] = {"d_chi": dprof, "agg": agg}
            print(f"  rate={rate:>2}%  " + "  ".join(
                f"{tm}/M={M}: {results[(name,M,tm,rate)]['agg']:+6.3f}"
                for tm in TAG_MODES for M in TOP_M_SWEEP))

    # ---- report: min-over-rate (§8.17 robust comparison) -------------------
    cols = list(methods.keys())
    sae_cols = [c for c in cols if c.startswith("sae")]
    other = [c for c in cols if not c.startswith("sae")]
    print(f"\n{'='*100}")
    print(f"[gpt2/min-over-rate] min_{{rate}} agg Δχ (parametric), bits:")
    for tm in TAG_MODES:
        print(f"\n  τ={tm}")
        print(f"   M  | " + "  ".join(f"{c:>16}" for c in cols))
        for M in TOP_M_SWEEP:
            mins = {c: min(((results[(c, M, tm, r)]["agg"], r)
                            for r in BIN_RATES), key=lambda t: t[0])
                    for c in cols}
            ranked = sorted(cols, key=lambda c: mins[c][0])
            print(f"  {M:>3} | "
                  + "  ".join(f"{mins[c][0]:>+8.3f}@{mins[c][1]:>2}%"
                              for c in cols)
                  + f"   {' < '.join(ranked)}")
        sa = [min(results[(c, 4, tm, r)]["agg"] for r in BIN_RATES)
              for c in sae_cols]
        ot = {c: min(results[(c, 4, tm, r)]["agg"] for r in BIN_RATES)
              for c in other}
        print(f"   SAE {np.mean(sa):+.2f} ({min(sa):+.2f}..{max(sa):+.2f})  "
              + "  ".join(f"{c}={ot[c]:+.2f}" for c in other)
              + f"   {'SAE<all ✓' if max(sa) < min(ot.values()) else '✗'}")

    print(f"\n[gpt2] χ vs rate, M=4, rel (the curve we're minimising over):")
    print(f"  {'rate':>5} | " + "  ".join(f"{c:>10}" for c in cols))
    for r in BIN_RATES:
        print(f"  {r:>4}% | " + "  ".join(
            f"{results[(c, 4, 'rel', r)]['agg']:>+10.3f}" for c in cols))

    import pickle
    with open(f"{OUT}/gpt2_results.pkl", "wb") as fh:
        pickle.dump({"results": results}, fh)
    print(f"\n[gpt2] → {OUT}/gpt2_results.pkl")


ALIGNED = False  # set via --aligned
DATASET = "openwebtext"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "sae", "analyze", "all"],
                    default="all")
    ap.add_argument("--aligned", action="store_true",
                    help="sentence-aligned windows (start right after . ! ? \\n)")
    ap.add_argument("--dataset", choices=["openwebtext", "tinystories",
                                           "templated", "arithmetic",
                                           "induction"],
                    default="openwebtext")
    ap.add_argument("--n", type=int, default=N,
                    help="window length (override the module-level N)")
    a = ap.parse_args()
    DATASET = a.dataset
    if a.n != N:
        N = a.n
    if a.aligned:
        ALIGNED = True
    if DATASET == "tinystories":
        OUT = tc.out_dir(f"condensation_out_gpt2_ts_n{N}")
    elif DATASET == "templated":
        OUT = tc.out_dir(f"condensation_out_gpt2_tmpl_n{N}")
    elif DATASET == "arithmetic":
        K_SHOTS = int(os.environ.get("K_SHOTS", "3"))
        OUT = tc.out_dir(f"condensation_out_gpt2_arith_fs{K_SHOTS}")
        LAYER = 8       # later layer — addition circuitry is mid-late in GPT-2
        N = 8
        B_WIN = 50_000
    elif DATASET == "induction":
        POOL_SIZE = int(os.environ.get("POOL_SIZE", "50"))
        OUT = tc.out_dir(f"condensation_out_gpt2_induction_p{POOL_SIZE}")
        LAYER = 5       # induction heads are layers 5-6 in GPT-2-small
        READ_POS = 5    # the repeated token (0-indexed); model just attended
                        # back to X_1 and copied X_2's identity into the stream
        N = 7
        B_WIN = 50_000
    elif ALIGNED:
        OUT = tc.out_dir("condensation_out_gpt2_aligned")
    torch.manual_seed(0)
    np.random.seed(0)
    if a.stage in ("train", "all"):
        stage_train()
    if a.stage in ("sae", "all"):
        stage_sae()
    if a.stage in ("analyze", "all"):
        stage_analyze()
