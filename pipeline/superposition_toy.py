"""
Ground-truth toy: hierarchical factors in superposition.

7 binary factors with *known* scopes (binary tree on 8 positions) packed into
a 5-dim residual.  PCA (K=5) cannot de-mix; SAE (K>>7) can.  We know the
oracle (fact, scope) pairs exactly, so we can:

  1. verify SAE recovers the true factors and PCA doesn't (alignment matrix);
  2. sweep the pipeline choices (binarization × tag-convention × M) and see
     under which choices χ correctly orders  oracle < SAE < PCA < random;
  3. diagnose *which* choice breaks the ordering when it does.

If the pipeline can't show SAE > PCA *here*, the pipeline is wrong.
"""
import math
import itertools
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tinystories_condensation as tc

torch.manual_seed(0)
np.random.seed(0)

# ------------------------------------------------------------------ generative
N = 8
I = set(range(1, N + 1))
P = tc.powerset_nonempty(I)
SCOPES = [
    frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
    frozenset({1, 2, 3, 4}), frozenset({5, 6, 7, 8}),
    frozenset({1, 2}), frozenset({3, 4}), frozenset({5, 6}), frozenset({7, 8}),
]
K_TRUE = len(SCOPES)              # 7
D_RESID = 6                       # 7 in 6 → mild superposition (PCA loses 1)
P_ACTIVE = 0.15                   # ≈1 active factor on average
B = 80_000
K_SAE = 64

# 6 orthonormal columns + 1 along the body diagonal → max|cos| = 1/√6 ≈ 0.41
W_true = torch.cat([torch.eye(D_RESID),
                    torch.ones(D_RESID, 1) / math.sqrt(D_RESID)], dim=1)
assert W_true.shape == (D_RESID, K_TRUE)
mc = (W_true.T @ W_true - torch.eye(K_TRUE)).abs().max().item()
print(f"[geom] max|cos|={mc:.3f}  (deterministic: I_6 ‖ diag/√6)")


def make_data():
    z = (torch.rand(B, K_TRUE) < P_ACTIVE).float()           # (B, 7)
    eps = (torch.rand(B, N) < 0.5).long()                    # per-position bit
    resid = z @ W_true.T + 0.02 * torch.randn(B, D_RESID)    # (B, 5)
    # X_i = digit-encoded tuple of the factors whose scope ∋ i, plus eps_i
    X = torch.zeros(B, N, dtype=torch.long)
    for i in range(1, N + 1):
        ks = [k for k, s in enumerate(SCOPES) if i in s]     # always 3 (tree)
        for k in ks:
            X[:, i - 1] = X[:, i - 1] * 2 + z[:, k].long()
        X[:, i - 1] = X[:, i - 1] * 2 + eps[:, i - 1]
    return z, resid, X


# --------------------------------------------------------------------- methods
class TopKSAE(nn.Module):
    def __init__(self, d, K, k):
        super().__init__()
        self.enc = nn.Linear(d, K)
        self.dec = nn.Linear(K, d, bias=False)
        self.b = nn.Parameter(torch.zeros(d))
        self.k = k

    def forward(self, x):
        h = self.enc(x - self.b)
        topk = h.topk(self.k, -1)
        f = torch.zeros_like(h).scatter_(-1, topk.indices, F.relu(topk.values))
        return self.dec(f) + self.b, f


class L1SAE(nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.enc = nn.Linear(d, K)
        self.dec = nn.Linear(K, d, bias=False)
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        f = F.relu(self.enc(x - self.b))
        return self.dec(f) + self.b, f


def fit_sae(r, kind="l1", steps=20000):
    if kind == "topk":
        sae = TopKSAE(D_RESID, K_SAE, k=2).to(tc.DEVICE)
        l1 = 0.0
    else:
        sae = L1SAE(D_RESID, K_SAE).to(tc.DEVICE)
        l1 = 0.03
    opt = torch.optim.Adam(sae.parameters(), lr=2e-3)
    for s in range(steps):
        idx = torch.randint(0, B, (4096,), device=tc.DEVICE)
        x = r[idx]
        recon, f = sae(x)
        loss = F.mse_loss(recon, x) + l1 * f.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        recon, f = sae(r)
        ve = 1 - (r - recon).var() / r.var()
        l0 = (f > 0).float().sum(1).mean()
    print(f"[sae/{kind}] var_exp={ve:.3f}  L0={l0:.2f}")
    return f.cpu().numpy()


def alignment(feats, z):
    """For each true factor j, max |corr| with any feature; also which feature."""
    f = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
    zc = (z - z.mean(0)) / (z.std(0) + 1e-8)
    C = np.abs(f.T @ zc.numpy()) / B                         # (K_feat, K_TRUE)
    return C.max(0), C.argmax(0)                             # (K_TRUE,), (K_TRUE,)


def scope_recovery(tags, best_feat):
    """Of the K_TRUE best-aligned features, how many got tagged at the true
    scope (exact / within ±1 position)?"""
    exact = within1 = 0
    for j, k in enumerate(best_feat):
        t, s = tags[int(k)], SCOPES[j]
        if t == s:
            exact += 1
        if len(t ^ s) <= 1:
            within1 += 1
    return exact, within1


# -------------------------------------------------------------- pipeline sweep
def binarize(f, mode):
    B = f.shape[0]
    if mode == "median":
        return (f > np.median(f, 0)).astype(np.int8)
    r = float(mode[4:]) / 100
    fj = f + np.random.default_rng(0).normal(0, 1e-9, f.shape)
    order = np.argsort(-fj, 0)
    on = np.zeros_like(f, dtype=np.int8)
    np.put_along_axis(on, order[:int(B * r)], 1, axis=0)
    return on


def mi_tag(on, X, mode):
    K = on.shape[1]
    mi = np.zeros((K, N))
    for k in range(K):
        for i in range(N):
            mi[k, i] = tc.MI_bits(on[:, k].astype(np.int64), X[:, i])
    tags = []
    for k in range(K):
        m = mi[k]
        thr = (max(tc.MI_TAU_ABS, tc.MI_TAU_REL * m.max()) if mode == "rel"
               else tc.MI_TAU_ABS)
        tags.append(frozenset(int(i + 1) for i in np.where(m > thr)[0]))
    return mi, tags


def score(on, tags, X, chi_triv, M):
    by_size = {s: [A for A in P if len(A) == s] for s in range(1, N + 1)}
    w = np.array([math.comb(N, s) for s in range(1, N + 1)], float); w /= w.sum()
    order = np.argsort(-np.array([sum(tc.MI_bits(on[:, k].astype(np.int64), X[:, i])
                                       for i in range(N)) for k in range(on.shape[1])]))
    sel = [int(k) for k in order[:M]]
    stags = [tags[k] if tags[k] else frozenset(I) for k in sel]
    chi, _ = tc.compute_chi(on[:, sel], stags, X.numpy(), P)
    d = [np.mean([chi[A] - chi_triv[A] for A in by_size[s]]) for s in range(1, N + 1)]
    return float(np.dot(d, w)), d


# ----------------------------------------------------------------------- main
def main():
    z, resid, X = make_data()
    r_gpu = resid.to(tc.DEVICE)
    Xn = X.numpy().astype(np.int64)
    print(f"[data] B={B} N={N} K_true={K_TRUE} d_resid={D_RESID} (superposition)")
    print(f"[data] X_i alphabet = 16 (3 factor-bits + 1 eps-bit)")

    # ---- decompositions
    feats = {}
    feats["sae-l1"] = fit_sae(r_gpu, "l1")
    feats["sae-tk"] = fit_sae(r_gpu, "topk")
    mu = r_gpu.mean(0)
    _, _, Vt = torch.linalg.svd((r_gpu - mu).cpu(), full_matrices=False)
    feats["pca"] = ((r_gpu - mu) @ Vt.T.to(tc.DEVICE)).cpu().numpy()
    Wr = torch.randn(D_RESID, D_RESID, device=tc.DEVICE)
    Wr = Wr / Wr.norm(0, keepdim=True)
    feats["random"] = (r_gpu @ Wr).cpu().numpy()

    # ---- factor recovery (independent of the pipeline)
    print("\n[recovery] max |corr| with each true factor:")
    print(f"  {'':<8} " + "  ".join(f"{str(sorted(s)):<12}" for s in SCOPES)
          + "   mean")
    rec, best = {}, {}
    for name, f in feats.items():
        a, b = alignment(f, z)
        rec[name], best[name] = a, b
        print(f"  {name:<8} " + "  ".join(f"{v:<12.2f}" for v in a)
              + f"   {a.mean():.2f}")
    if max(rec[n].mean() for n in feats if n.startswith("sae")) < 0.8:
        print("\n[warn] SAE mean recovery < 0.8 — de-mixing failed; "
              "scope-match test will be uninformative.")

    # ---- oracle LVM (true factors at true scopes) & trivial
    tc._H_COND = tc.H_cond
    chi_triv, _ = tc.compute_chi(np.zeros((B, 0), np.int8), [], Xn, P)
    on_oracle = z.numpy().astype(np.int8)
    mi_o, _ = mi_tag(on_oracle, Xn, "abs")
    chi_o, _ = tc.compute_chi(on_oracle, list(SCOPES), Xn, P)
    by_size = {s: [A for A in P if len(A) == s] for s in range(1, N + 1)}
    w = np.array([math.comb(N, s) for s in range(1, N + 1)], float); w /= w.sum()
    d_o = [np.mean([chi_o[A] - chi_triv[A] for A in by_size[s]]) for s in range(1, N + 1)]
    print(f"\n[oracle] agg Δχ = {np.dot(d_o, w):+.3f}   profile: "
          + " ".join(f"{v:+.2f}" for v in d_o))

    # ---- scope-recovery at matched ON-rate (isolates #2 from #1)
    print(f"\n[scope-recovery] at rate={P_ACTIVE:.0%} (the true factor rate); "
          f"of the 7 best-aligned features, how many get tagged at the *true* "
          f"scope?")
    for name, f in feats.items():
        on = binarize(f, f"rate{int(P_ACTIVE*100)}")
        for tm in ("rel", "abs"):
            _, tags = mi_tag(on, Xn, tm)
            ex, w1 = scope_recovery(tags, best[name])
            print(f"  {name:<8} {tm}  exact={ex}/7  within±1={w1}/7   "
                  f"tags: " + " ".join(str(sorted(tags[int(k)]))
                                       for k in best[name]))

    # ---- sweep: report each method's MIN over binarization rate (the
    # rate is unknown in practice, so a fair pipeline would optimise it)
    BIN = tuple(f"rate{r}" for r in
                (0.5, 1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 50)) + ("median",)
    TAG = ("rel",)
    Ms = (4,)
    print(f"\n[sweep] agg Δχ (lower=better; oracle={np.dot(d_o, w):+.2f}):")
    print(f"  {'bin':<8} {'tag':<4} {'M':>2} | "
          + "  ".join(f"{m:>10}" for m in feats) + "   ordering")
    results = {}
    for bm in BIN:
        ons = {m: binarize(f, bm) for m, f in feats.items()}
        for tm in TAG:
            mt = {m: mi_tag(ons[m], Xn, tm) for m in feats}
            for M in Ms:
                aggs = {}
                for m in feats:
                    agg, d = score(ons[m], mt[m][1], X, chi_triv, M)
                    aggs[m] = agg
                    results[(bm, tm, M, m)] = (agg, d)
                print(f"  {bm:<8} {tm:<4} {M:>2} | "
                      + "  ".join(f"{aggs[m]:>+10.3f}" for m in feats))

    # ---- per-method MIN over rate (the proposed robust comparison)
    print(f"\n[robust] min_{{rate}} agg Δχ  (oracle = {np.dot(d_o, w):+.2f}):")
    print(f"  {'tag':<4} {'M':>2} | "
          + "  ".join(f"{m:>14}" for m in feats) + "   ordering ✓?")
    for tm in TAG:
        for M in Ms:
            mins = {m: min((results[(bm, tm, M, m)][0], bm)
                            for bm in BIN if bm != "median")
                    for m in feats}
            ranked = sorted(mins, key=lambda k: mins[k][0])
            ok = (ranked[0] == "sae-l1" and mins["sae-l1"][0] < mins["pca"][0]
                  and mins["pca"][0] < mins["random"][0])
            print(f"  {tm:<4} {M:>2} | "
                  + "  ".join(f"{mins[m][0]:>+7.2f}@{mins[m][1]}" for m in feats)
                  + f"   {' < '.join(ranked)}  {'✓' if ok else '·'}")

    # ---- where does it break?
    print("\n[diagnosis] tag-size hist of top-7 features, per (bin, tag):")
    for bm in BIN:
        for tm in TAG:
            line = []
            for m in feats:
                on = binarize(feats[m], bm)
                _, tags = mi_tag(on, Xn, tm)
                order = np.argsort(-np.array([sum(tc.MI_bits(on[:, k].astype(np.int64), Xn[:, i])
                                                  for i in range(N))
                                              for k in range(on.shape[1])]))
                top_tags = [tags[int(k)] for k in order[:7]]
                line.append(f"{m}:" + str(sorted(Counter(len(t) for t in top_tags).items())))
            print(f"  {bm:<8} {tm:<4}  " + "  ".join(line))


if __name__ == "__main__":
    main()
