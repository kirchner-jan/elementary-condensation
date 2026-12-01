"""
Condensation scoring on a real (small) LM: TinyStories.

  X_i  = output token at position i in a length-N window (i=1..N)
  Y_A  = binarized features (SAE / PCA / random) MI-tagged at A
  gap  = chi(A) - H_hat(X_A)   (plug-in entropy from held-out samples)

Stages:
  --stage train    : char-tokenize TinyStories, train 2L transformer on H100,
                     dump residual activations + tokens for B held-out windows.
  --stage analyze  : fit SAE / PCA / random on activations; MI-tag each feature;
                     build LVMs; compute conditioned-score gaps; compare.

Design notes:
  - --tok char (vocab≈96) or --tok word (top-WORD_V words + <unk>, sentence-
    aligned windows) so H(X_A) is estimable for |A|≤2-3 from 50k samples.
  - N=8 → 255 subsets; full enumeration is fine.
  - Per method, keep only the top-MAX_FEAT_PER_TAG features per tag so the
    conditioning set in H(Y_{i} | supers) stays ≤ ~12 bits.
  - MI-tagging (work-package §8.6): tag = {i : I(on_k; X_i) > tau}.
"""

import argparse
import math
import os
import itertools
import pickle
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- experiment knobs ------------------------------------------------------
N = 8                  # number of token positions = |I|
D_MODEL = 128
N_LAYERS = 2
N_HEADS = 4
CTX = 64               # training context length
BATCH = 256
TRAIN_STEPS = 4000
B_HELDOUT = 50_000     # number of windows for analysis
WORD_V = 256           # word-level vocab (top words + <unk>)
K = 256                # features per method (SAE overcomplete; PCA/random capped at D_MODEL)
SAE_TOPK = 16          # hard sparsity: TopK SAE
SAE_STEPS = 6000
MI_TAU_ABS = 0.02      # bits; absolute floor (noise)
MI_TAU_REL = 0.5       # tag = {i : MI_i > MI_TAU_REL * max_j MI_j  AND  > MI_TAU_ABS}
TOP_M_SWEEP = (4, 8, 16, 32, 64)
SAE_SEEDS = (0, 1, 2)
READ_POS = -1          # which residual position to read features from
                       # (-1 = last; sees full prefix in a causal LM)
# All outputs (activations, SAEs, results) go under CONDENSATION_OUT_ROOT
# (default: your home directory), one subfolder per experiment variant.
OUT_ROOT = os.path.expanduser(os.environ.get("CONDENSATION_OUT_ROOT", "~"))


def out_dir(name: str) -> str:
    """Output folder for one experiment variant, e.g. out_dir('condensation_out')."""
    return os.path.join(OUT_ROOT, name)


OUT = out_dir("condensation_out")


# =================================================================== utilities
def powerset_nonempty(s):
    s = sorted(s)
    out = []
    for r in range(1, len(s) + 1):
        out += [frozenset(c) for c in itertools.combinations(s, r)]
    return out


def H_plug_in(counts: np.ndarray, n: int) -> float:
    """Plug-in entropy (bits) with Miller-Madow correction."""
    p = counts[counts > 0] / n
    h = -np.sum(p * np.log2(p))
    return float(h + (np.count_nonzero(counts) - 1) / (2 * n * LN2))


def H_from_keys(keys: np.ndarray) -> float:
    """Plug-in entropy of a 1-D int64 array, via unique (no bincount blow-up)."""
    _, c = np.unique(keys, return_counts=True)
    return H_plug_in(c, len(keys))


def MI_bits(a: np.ndarray, b: np.ndarray) -> float:
    """I(a;b) in bits, plug-in. a,b are 1-D int arrays of length n."""
    n = len(a)
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    j = np.zeros((ka, kb), dtype=np.int64)
    np.add.at(j, (a, b), 1)
    Ha = H_plug_in(j.sum(1), n)
    Hb = H_plug_in(j.sum(0), n)
    Hab = H_plug_in(j.ravel(), n)
    return max(0.0, Ha + Hb - Hab)


# ====================================================================== model
class Block(nn.Module):
    def __init__(self, d, h, L):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.register_buffer("mask", torch.triu(torch.ones(L, L), 1).bool())

    def forward(self, x):
        L = x.shape[1]
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                         attn_mask=self.mask[:L, :L], need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab, d=D_MODEL, n_layers=N_LAYERS, h=N_HEADS, L=CTX):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, h, L) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.unembed = nn.Linear(d, vocab, bias=False)

    def residual(self, x):
        h = self.embed(x) + self.pos[:x.shape[1]]
        for b in self.blocks:
            h = b(h)
        return self.ln_f(h)

    def forward(self, x):
        return self.unembed(self.residual(x))


# ============================================================== stage: train
def stage_train(tok: str):
    from datasets import load_dataset
    print(f"[train] loading TinyStories (tok={tok})...")
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    txt = []
    for i, r in enumerate(ds):
        txt.append(r["text"])
        if i >= 30_000:
            break
    print(f"[train] {len(txt)} stories")

    if tok == "char":
        raw = "\n".join(txt)
        chars = sorted(set(raw))
        vocab = len(chars)
        stoi = {c: i for i, c in enumerate(chars)}
        itos = chars
        data = torch.tensor([stoi[c] for c in raw], dtype=torch.long)
        sent_starts = None
    else:  # word: lowercase, strip punctuation, top-WORD_V words + <unk>,
           # record sentence-start indices for aligned window sampling
        import re
        words = []
        sent_starts = [0]
        for story in txt:
            for sent in re.split(r"(?<=[.!?])\s+", story.strip()):
                w = re.findall(r"[a-zA-Z']+", sent.lower())
                if len(w) >= N + 1:
                    words.extend(w)
                    sent_starts.append(len(words))
        cnt = Counter(words)
        top = [w for w, _ in cnt.most_common(WORD_V - 1)]
        stoi = {w: i + 1 for i, w in enumerate(top)}  # 0 = <unk>
        itos = ["<unk>"] + top
        vocab = len(itos)
        data = torch.tensor([stoi.get(w, 0) for w in words], dtype=torch.long)
        sent_starts = torch.tensor(sent_starts[:-1])  # starts of kept sentences
        print(f"[train] {len(words):,} words; {len(sent_starts):,} sentences ≥{N+1}w; "
              f"<unk> rate = {(data == 0).float().mean():.1%}")
    print(f"[train] vocab = {vocab}")
    n_tr = int(0.9 * len(data))
    tr, va = data[:n_tr], data[n_tr:]

    def batch(split):
        d = tr if split == "tr" else va
        ix = torch.randint(0, len(d) - CTX - 1, (BATCH,))
        x = torch.stack([d[i:i + CTX] for i in ix])
        y = torch.stack([d[i + 1:i + CTX + 1] for i in ix])
        return x.to(DEVICE), y.to(DEVICE)

    model = TinyLM(vocab, d=D_MODEL, n_layers=N_LAYERS, h=N_HEADS, L=CTX).to(DEVICE)
    print(f"[train] params = {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    for step in range(TRAIN_STEPS):
        x, y = batch("tr")
        loss = F.cross_entropy(model(x).view(-1, vocab), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == TRAIN_STEPS - 1:
            with torch.no_grad():
                xv, yv = batch("va")
                vloss = F.cross_entropy(model(xv).view(-1, vocab), yv.view(-1))
            print(f"  step {step:5d}  train={loss.item()/LN2:.3f}  "
                  f"val={vloss.item()/LN2:.3f} bits/char")

    # ---- dump activations on held-out windows of length N+1 (so N outputs)
    print(f"[train] extracting {B_HELDOUT} windows of length {N+1}...")
    if sent_starts is not None:
        va_starts = sent_starts[sent_starts >= n_tr]
        va_starts = va_starts[va_starts < len(data) - N - 1]
        idx = torch.randint(0, len(va_starts), (B_HELDOUT,))
        ix = va_starts[idx]
        win = torch.stack([data[i:i + N + 1] for i in ix])  # sentence-aligned
    else:
        ix = torch.randint(0, len(va) - N - 1, (B_HELDOUT,))
        win = torch.stack([va[i:i + N + 1] for i in ix])    # random positions
    inp, tgt = win[:, :-1], win[:, 1:]                # inp:(B,N), tgt:(B,N)
    resid = []
    model.eval()
    with torch.no_grad():
        for j in range(0, B_HELDOUT, 1024):
            r = model.residual(inp[j:j + 1024].to(DEVICE)).cpu()
            resid.append(r)
    resid = torch.cat(resid)  # (B, N, D)
    os.makedirs(OUT, exist_ok=True)
    torch.save({"resid": resid, "inp": inp, "tgt": tgt, "vocab": vocab,
                "itos": itos, "tok": tok}, f"{OUT}/acts.pt")
    print(f"[train] saved → {OUT}/acts.pt  resid={tuple(resid.shape)}  "
          f"tgt={tuple(tgt.shape)}")


# ====================================================================== SAE
class SAE(nn.Module):
    """TopK SAE: hard sparsity, no L1 tuning needed."""
    def __init__(self, d_in, d_h, k):
        super().__init__()
        self.enc = nn.Linear(d_in, d_h)
        self.dec = nn.Linear(d_h, d_in, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.k = k

    def forward(self, x):
        z = self.enc(x - self.b_dec)
        topk = z.topk(self.k, dim=-1)
        f = torch.zeros_like(z).scatter_(-1, topk.indices, F.relu(topk.values))
        return self.dec(f) + self.b_dec, f


def fit_sae(acts):
    sae = SAE(acts.shape[1], K, SAE_TOPK).to(DEVICE)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    n = acts.shape[0]
    for step in range(SAE_STEPS):
        idx = torch.randint(0, n, (4096,), device=DEVICE)
        x = acts[idx]
        recon, f = sae(x)
        loss = F.mse_loss(recon, x)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1500 == 0:
            with torch.no_grad():
                recon, f = sae(acts[:10000])
                ve = 1 - (acts[:10000] - recon).var() / acts[:10000].var()
                dead = (f.sum(0) == 0).float().mean()
            print(f"  sae step {step}  var_exp={ve:.3f}  L0={SAE_TOPK}  "
                  f"dead={dead:.2%}")
    return sae


# ============================================================ stage: analyze
def top_words_for(on_k, x_col, itos, n=4):
    """Words w maximizing P(on=1|X=w) - P(on=1), among words with ≥50 occurrences."""
    V = len(itos)
    cnt = np.zeros(V, np.int64)
    pos = np.zeros(V, np.int64)
    np.add.at(cnt, x_col, 1)
    np.add.at(pos, x_col, on_k)
    base = on_k.mean()
    lift = np.where(cnt >= 50, pos / np.maximum(cnt, 1) - base, -1.0)
    top = np.argsort(-lift)[:n]
    return ",".join(itos[int(w)] for w in top if lift[w] > 0.1)


def stage_analyze():
    d = torch.load(f"{OUT}/acts.pt", weights_only=True)
    # X_i = inp[i-1], not tgt: residual at last position is a deterministic
    # function of inp[0..N-1], so features can't carry information outside X.
    # This makes Σ h_B = Σ H(X_i) exactly when features are placed correctly
    # (the information-partition check, §3.4).
    resid, X_tok, vocab = d["resid"], d["inp"], d["vocab"]
    itos = d.get("itos", [str(i) for i in range(vocab)])
    B = resid.shape[0]
    I = set(range(1, N + 1))
    P = powerset_nonempty(I)
    print(f"[analyze] resid={tuple(resid.shape)}  X={tuple(X_tok.shape)}  "
          f"vocab={vocab}  |P|={len(P)}")

    X = X_tok.numpy().astype(np.int64)  # (B, N) ; X[:,i-1] = X_i

    # ---- H(X_A) for |A|<=3, plug-in ---------------------------------------
    print("[analyze] estimating H(X_A) for |A|≤3...")
    H_XA = {}
    for A in P:
        if len(A) > 3:
            continue
        cols = sorted(A)
        key = X[:, [c - 1 for c in cols]]
        flat = np.zeros(B, dtype=np.int64)
        for j, _ in enumerate(cols):
            flat = flat * vocab + key[:, j]
        H_XA[A] = H_from_keys(flat)
    h_single = np.mean([H_XA[frozenset({i})] for i in I])
    print(f"  avg H(X_i) = {h_single:.3f} bits  (uniform={math.log2(vocab):.2f})")

    # ---- fit decompositions ----------------------------------------------
    acts = resid.reshape(-1, D_MODEL).to(DEVICE)  # (B*N, D)
    methods = {}

    for seed in SAE_SEEDS:
        print(f"\n[analyze] fitting SAE seed={seed} (K={K})...")
        torch.manual_seed(seed)
        sae = fit_sae(acts)
        with torch.no_grad():
            _, f_sae = sae(acts)
        methods[f"sae{seed}"] = f_sae.reshape(B, N, K).cpu().numpy()

    K_lin = min(K, D_MODEL)
    print(f"[analyze] fitting PCA (K={K_lin})...")
    mu = acts.mean(0)
    _, _, Vt = torch.linalg.svd(acts[:50000] - mu, full_matrices=False)
    W_pca = Vt[:K_lin].T  # (D, K_lin)
    f_pca = ((acts - mu) @ W_pca).reshape(B, N, K_lin).cpu().numpy()
    methods["pca"] = f_pca

    print(f"[analyze] fitting ICA (K={K_lin})...")
    from sklearn.decomposition import FastICA
    a_np = (acts - mu).cpu().numpy()
    ica = FastICA(n_components=K_lin, max_iter=400, tol=1e-3, random_state=0,
                  whiten="unit-variance")
    f_ica = ica.fit_transform(a_np[:80000])  # fit on subset for speed
    f_ica = ica.transform(a_np).reshape(B, N, K_lin)
    methods["ica"] = f_ica

    print(f"[analyze] random projections (K={K_lin})...")
    W_rnd = torch.randn(D_MODEL, K_lin, device=DEVICE)
    W_rnd = W_rnd / W_rnd.norm(dim=0, keepdim=True)
    f_rnd = (acts @ W_rnd).reshape(B, N, K_lin).cpu().numpy()
    methods["random"] = f_rnd

    # ---- per method: binarize, MI-tag, sweep TOP_M, build LVM, score ----
    chi_triv, h_triv = compute_chi(np.zeros((B, 0), np.int8), [], X, P)
    by_size = {sz: [A for A in P if len(A) == sz] for sz in range(1, N + 1)}

    tagged = {}
    for name, feats in methods.items():
        Kf = feats.shape[2]
        print(f"\n[{name}] binarize + MI-tag {Kf} features...")
        on, tags, mi_per = binarize_and_tag(feats, X)
        tag_hist = Counter(len(t) for t in tags)
        print(f"  tag-size hist (all {Kf}): {dict(sorted(tag_hist.items()))}")
        mi_tot = mi_per.sum(1)
        order = np.argsort(-mi_tot)
        for k in [int(j) for j in order[:6]]:  # show top-6 once per method
            i_star = int(mi_per[k].argmax())
            interp = top_words_for(on[:, k], X[:, i_star], itos)
            print(f"    k={k:3d}  tag={str(sorted(tags[k])):<24} "
                  f"Σ={mi_tot[k]:5.2f}  "
                  + " ".join(f"{v:.2f}" for v in mi_per[k])
                  + f"   X_{i_star+1}∈{{{interp}}}")
        tagged[name] = (on, tags, order, mi_per)

    # sweep TOP_M × MI_TAU_REL × estimator  (+ drop-top-1 at default tau)
    global _H_COND
    results = {}  # (method, M, tau, drop1, est) -> {"d_chi":[...], ...}
    TAU_SWEEP = (0.3, 0.5, 0.7)
    ESTIMATORS = {"plugin": H_cond, "param": H_cond_parametric}
    for tau in TAU_SWEEP:
        # re-tag at this tau (mi_per is cached in `tagged`)
        retagged = {}
        for name, (on, _, order, mi_per) in tagged.items():
            tags_tau = []
            for k in range(mi_per.shape[0]):
                m = mi_per[k]
                thr = max(MI_TAU_ABS, tau * m.max())
                tags_tau.append(frozenset(int(i + 1)
                                          for i in np.where(m > thr)[0]))
            retagged[name] = (on, tags_tau, order)
        for est, fn in (ESTIMATORS.items() if tau == 0.5
                        else [("plugin", H_cond)]):
            _H_COND = fn
            M_list = TOP_M_SWEEP if est == "plugin" else (4, 8, 64)
            for M in M_list:
                for name, (on, tags_tau, order) in retagged.items():
                    for drop1 in ((False, True) if tau == 0.5 and est == "plugin"
                                  else (False,)):
                        start = 1 if drop1 else 0
                        sel_k = [int(k) for k in order[start:start + M]]
                        sel_tags = [tags_tau[k] if tags_tau[k] else frozenset(I)
                                    for k in sel_k]
                        chi, _ = compute_chi(on[:, sel_k], sel_tags, X, P)
                        d = [np.mean([chi[A] - chi_triv[A] for A in by_size[sz]])
                             for sz in range(1, N + 1)]
                        results[(name, M, tau, drop1, est)] = {
                            "d_chi": d,
                            "uniq": len({t for t in sel_tags if len(t) > 1}),
                        }
                        if est == "param":
                            print(f"    [param] {name} M={M}: "
                                  + " ".join(f"{v:+.2f}" for v in d))
    _H_COND = H_cond

    # ---- report -----------------------------------------------------------
    cols = list(methods.keys())
    w = np.array([math.comb(N, s) for s in range(1, N + 1)], float)
    w /= w.sum()
    agg = lambda r: float(np.dot(r["d_chi"], w))

    print(f"\n{'='*96}")
    PARAM_M = (4, 8, 64)
    for est, Ms in (("plugin", TOP_M_SWEEP), ("param", PARAM_M)):
        print(f"[sweep/{est}] uniform-subset aggregate Δχ (lower=better), tau=0.5:")
        print(f"   M  | " + "  ".join(f"{c:>10}" for c in cols))
        for M in Ms:
            print(f"  {M:>3} | " + "  ".join(
                f"{agg(results[(c, M, 0.5, False, est)]):>+10.3f}" for c in cols))
        print()

    print(f"[estimator-agreement] plugin − param at each M (should be ≈0 at "
          f"M≤8, plugin≪param at M=64 if §8.9 artifact diagnosis is right):")
    print(f"   M  | " + "  ".join(f"{c:>10}" for c in cols))
    for M in PARAM_M:
        print(f"  {M:>3} | " + "  ".join(
            f"{agg(results[(c,M,0.5,False,'plugin')]) - agg(results[(c,M,0.5,False,'param')]):>+10.3f}"
            for c in cols))

    print(f"\n[robust] plugin aggregate Δχ across MI_TAU_REL (drop1=False):")
    print(f"  tau   M  | " + "  ".join(f"{c:>10}" for c in cols))
    for tau in TAU_SWEEP:
        for M in (4, 16, 64):
            print(f"  {tau:.1f} {M:>3}  | " + "  ".join(
                f"{agg(results[(c, M, tau, False, 'plugin')]):>+10.3f}" for c in cols))

    print(f"\n[ablate] plugin aggregate Δχ with top-1 feature DROPPED (tau=0.5):")
    print(f"   M  | " + "  ".join(f"{c:>10}" for c in cols))
    for M in TOP_M_SWEEP:
        print(f"  {M:>3} | " + "  ".join(
            f"{agg(results[(c, M, 0.5, True, 'plugin')]):>+10.3f}" for c in cols))

    # SAE mean±range vs others, key cells
    sae_cols = [c for c in cols if c.startswith("sae")]
    other = [c for c in cols if not c.startswith("sae")]
    print(f"\n[robust] SAE mean (min..max over {len(sae_cols)} seeds) vs others, M=4, plugin:")
    for tau in TAU_SWEEP:
        sa = [agg(results[(c, 4, tau, False, "plugin")]) for c in sae_cols]
        ot = {c: agg(results[(c, 4, tau, False, "plugin")]) for c in other}
        beats = all(max(sa) < ot[c] for c in other)
        print(f"  tau={tau}: SAE {np.mean(sa):+.2f} ({min(sa):+.2f}..{max(sa):+.2f})  "
              + "  ".join(f"{c}={ot[c]:+.2f}" for c in other)
              + f"   {'SAE<all ✓' if beats else '✗'}")

    for est in ("plugin", "param"):
        print(f"\n[sweep/{est}] Δχ profile by |A|, tau=0.5, M=64:")
        print(f"  {'method':<8} | " + " ".join(f"|A|={s}" for s in range(1, N + 1)))
        for name in cols:
            r = results[(name, 64, 0.5, False, est)]
            print(f"  {name:<8} | " + " ".join(f"{v:+6.2f}" for v in r["d_chi"]))

    print(f"\n[sweep] tag-size histogram (full feature set, tau=0.5):")
    for name in cols:
        th = Counter(len(t) for t in
                     [tagged[name][1][k] for k in range(len(tagged[name][1]))])
        print(f"  {name:<8} {dict(sorted(th.items()))}")

    # finite-sample diagnostic: how many conditioning bits hit each singleton?
    print(f"\n[diag] max #features whose tag ⊇ {{i}} (conditioning bits at M; "
          f"trustworthy if ≲ log2(B/10) ≈ {math.log2(B/10):.1f}):")
    for M in TOP_M_SWEEP:
        row = []
        for c in cols:
            sel_k = [int(k) for k in tagged[c][2][:M]]
            sel_tags = [tagged[c][1][k] if tagged[c][1][k] else frozenset(I)
                        for k in sel_k]
            row.append(max(sum(1 for t in sel_tags if i in t)
                           for i in range(1, N + 1)))
        print(f"  M={M:>3}: " + "  ".join(f"{c}={v:>2}" for c, v in zip(cols, row)))

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/results.pkl", "wb") as fh:
        pickle.dump({"results": results}, fh)
    print(f"\n[analyze] results → {OUT}/results.pkl")


def binarize_and_tag(feats, X):
    """feats:(B,*,K) → on:(B,K) binary, tags:[K], mi_per:(K, X.shape[1]).
       Read at READ_POS (last position sees the full prefix via attention);
       binarize at median; relative-MI tag so each feature is tagged at the
       positions it's *most* about, independent of absolute MI scale."""
    Kf = feats.shape[-1]
    Np = X.shape[1]
    fread = feats[:, READ_POS, :]                          # (B,K)
    med = np.median(fread, axis=0)
    on = (fread > med).astype(np.int8)                     # (B,K)
    # Batched MI on GPU: for each position i, build (K,V) contingency via
    # scatter_add, derive I(on_k; X_i) = H(on_k) + H(X_i) − H(on_k, X_i).
    Bn = on.shape[0]
    on_t = torch.from_numpy(on).to(DEVICE).float()               # (B,K)
    p1 = on_t.mean(0)
    H_on = -(torch.where(p1 > 0, p1 * p1.log2(), torch.zeros_like(p1))
             + torch.where(p1 < 1, (1 - p1) * (1 - p1).log2(),
                           torch.zeros_like(p1)))                # (K,)
    mi_per = np.zeros((Kf, Np))
    for i in range(Np):
        x = torch.from_numpy(X[:, i]).to(DEVICE).long()          # (B,)
        V = int(x.max().item()) + 1
        cnt_x = torch.bincount(x, minlength=V).float()           # (V,)
        Hx = _ent_t(cnt_x, Bn)
        cnt_x1 = torch.zeros(Kf, V, device=DEVICE)
        cnt_x1.scatter_add_(1, x.unsqueeze(0).expand(Kf, -1), on_t.T)
        cnt_x0 = cnt_x.unsqueeze(0) - cnt_x1
        Hjoint = _ent_t(cnt_x1, Bn) + _ent_t(cnt_x0, Bn)         # (K,)
        mi_per[:, i] = torch.clamp(H_on + Hx - Hjoint, min=0).cpu().numpy()
    tags = []
    for k in range(Kf):
        m = mi_per[k]
        thr = max(MI_TAU_ABS, MI_TAU_REL * m.max())
        tags.append(frozenset(int(i + 1) for i in np.where(m > thr)[0]))
    return on, tags, mi_per


def _ent_t(cnt, n):
    """Entropy in bits along last dim.  cnt sums to n along that dim."""
    p = cnt / n
    return -(torch.where(p > 0, p * p.log2(), torch.zeros_like(p))).sum(-1)


def compute_chi(on_sel, sel_tags, X, P):
    """LVM: Y_{tag} = tuple of features sharing that tag;  Y_{i} folds in X_i.
       Budget-matched: every feature in on_sel is placed somewhere (|tag|=1
       features fold into Y_{i}, |tag|=0 already remapped to I by caller).
       chi(A) = Σ_{B∩A≠∅} H(Y_B | Y_{⊋B}).  Returns chi, Σ_B h_B."""
    Bn, Np = X.shape
    I_set = set(range(1, Np + 1))
    by_tag = defaultdict(list)
    for k, t in enumerate(sel_tags):
        by_tag[t].append(k)
    Y_val = {}
    for A, ks in by_tag.items():
        v = np.zeros(Bn, dtype=np.int64)
        for k in ks:
            v = v * 2 + on_sel[:, k]
        Y_val[A] = v
    for i in I_set:
        si = frozenset({i})
        xi = X[:, i - 1].astype(np.int64)
        if si in Y_val:
            Y_val[si] = Y_val[si] * (int(xi.max()) + 1) + xi
        else:
            Y_val[si] = xi
    nontrivial = sorted(Y_val.keys(), key=lambda s: (-len(s), tuple(sorted(s))))
    hB = {}
    for Bset in nontrivial:
        supers = [C for C in nontrivial if Bset < C]
        hB[Bset] = _H_COND(Y_val[Bset], [Y_val[C] for C in supers], Bn)
    chi = {A: sum(hB[Bset] for Bset in nontrivial if Bset & A) for A in P}
    return chi, sum(hB.values())


def H_cond(y, conds, n):
    """H(y | conds...) in bits, plug-in.  y:(n,), conds: list of (n,) arrays.
    Conditioning by partitioning on the joint of conds.  Uses np.unique on a
    structured-row view so the conditioning-key space never materializes."""
    if not conds:
        return H_from_keys(y)
    cols = np.stack(conds + [y], axis=1)             # (n, m+1)
    _, c_yc = np.unique(cols, axis=0, return_counts=True)
    _, c_c = np.unique(cols[:, :-1], axis=0, return_counts=True)
    Hyc = H_plug_in(c_yc, n)
    Hc = H_plug_in(c_c, n)
    return max(0.0, Hyc - Hc)


def _to_bits(v):
    m = int(v.max()) + 1
    nb = max(1, (m - 1).bit_length())
    return [((v >> j) & 1).astype(np.float32) for j in range(nb)]


# Folded-singleton Y_{i} is built as feat_tuple * vocab + X_i; the recursive
# decomposition therefore splits at the vocab boundary so the low part is the
# *token* (predicted with a full-vocab softmax, structure-preserving) and the
# high part is the *feature bits* (predicted conditioned on the token).
_VOCAB_SPLIT = 256  # default for tinystories; gpt2_condensation overrides this


def H_cond_parametric(y, conds, n):
    """Ĥ(y | conds...) via held-out cross-entropy of multinomial logistic
    regression on bit-expanded conditioning.

    Handles arbitrarily large |y| by splitting at the vocab boundary:
      H(y|c) = H(y mod V | c)  +  H(y div V | c, onehot-ish(y mod V))
    so for folded singletons the low part is a full-vocab token prediction
    (no information lost to bit-shredding) and the high part is the feature
    tuple conditioned on the token.

    Unlike plug-in this does NOT collapse to 0 when the conditioning key is
    near-unique per sample.  The result is an *upper bound* on H(y|c)
    (logistic-additive misspecification), so χ_param ≥ χ_true.

    The unconditional case (conds=[]) goes through the same logit head (with
    a constant-1 input) so that Δχ = χ_method − χ_trivial cancels the
    head's optimisation slack — otherwise χ_trivial (no conditioning →
    plug-in) and χ_method (conditioning → param) would be on different scales.
    """
    ky = int(y.max()) + 1
    if ky > _VOCAB_SPLIT:
        lo = y % _VOCAB_SPLIT
        hi = y // _VOCAB_SPLIT
        return (H_cond_parametric(lo, conds, n)
                + H_cond_parametric(hi, conds + [lo], n))
    cond_bits = [b for c in conds for b in _to_bits(c)]
    cond_bits.append(np.ones(n, np.float32))             # constant column
    Xc = np.stack(cond_bits, axis=1)                     # (n, d)
    perm = np.random.default_rng(0).permutation(n)
    half = n // 2
    folds = [(perm[:half], perm[half:]), (perm[half:], perm[:half])]
    ce = 0.0
    for tr, te in folds:
        ce += _multilogit_heldout_ce(Xc[tr], y[tr], Xc[te], y[te], ky)
    return max(0.0, ce / (n * LN2))


def _multilogit_heldout_ce(Xtr, ytr, Xte, yte, ky, steps=120, bs=16384):
    """Fit ky-way logistic regression on (Xtr,ytr) with minibatched Adam;
    return summed CE on test in nats.  Minibatching keeps peak memory at
    bs×ky logits, so vocab=50k with bs=16k is ~3 GB."""
    Xt = torch.from_numpy(Xtr).to(DEVICE)
    yt = torch.from_numpy(ytr.astype(np.int64)).to(DEVICE)
    d = Xtr.shape[1]
    W = torch.zeros(d, ky, device=DEVICE, requires_grad=True)
    b = torch.zeros(ky, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.1)
    n_tr = Xt.shape[0]
    for s in range(steps):
        idx = torch.randint(0, n_tr, (min(bs, n_tr),), device=DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(Xt[idx] @ W + b, yt[idx]) + 1e-4 * (W * W).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Xe = torch.from_numpy(Xte).to(DEVICE)
        ye = torch.from_numpy(yte.astype(np.int64)).to(DEVICE)
        ce = 0.0
        for j in range(0, len(ye), bs):
            ce += float(F.cross_entropy(Xe[j:j+bs] @ W + b, ye[j:j+bs],
                                        reduction="sum").item())
    return ce


_H_COND = H_cond  # default; stage_analyze flips this for the parametric sweep


# ======================================================================= main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "analyze", "both"],
                    default="both")
    ap.add_argument("--tok", choices=["char", "word"], default="word")
    ap.add_argument("--big", action="store_true",
                    help="4L/d=256/8k steps; writes to a separate OUT dir")
    a = ap.parse_args()
    if a.big:
        D_MODEL, N_LAYERS, TRAIN_STEPS = 256, 4, 8000
        K, SAE_TOPK = 512, 24
        OUT = out_dir("condensation_out_big")
    torch.manual_seed(0)
    np.random.seed(0)
    if a.stage in ("train", "both"):
        stage_train(a.tok)
    if a.stage in ("analyze", "both"):
        stage_analyze()
