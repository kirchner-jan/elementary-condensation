"""
Discretization-threshold sweep on TinyStories big-model acts (§ pipeline step 2).

Question: does the SAE-vs-PCA ordering survive when both methods are
binarized at the same ON-rate?  Current setup: SAE ON≈5% (median=0, so
on=(f>0)=fired); PCA ON≈50% (median≈0, on=sign).  Not budget-matched.

Sweep four binarization modes:
  median  : on = f > per-feat median        (current behaviour)
  p90     : on = f > per-feat 90th pct      (~10% ON for PCA; SAE mostly unchanged)
  rate10  : on = f > per-feat (1−r)-quantile, r=10%   (exactly 10% ON, all methods)
  rate50  : ditto, r=50%                    (exactly 50% ON; for SAE, splits the
                                             *fired* mass — half of fires → ON)

For each (method, mode): MI-tag, top-M, χ_param, report agg Δχ + ON-rate.
"""
import math
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
import tinystories_condensation as tc

# big-model knobs
tc.D_MODEL, tc.N_LAYERS, tc.K, tc.SAE_TOPK = 256, 4, 512, 24
tc.OUT = tc.out_dir("condensation_out_big")
N, I = tc.N, set(range(1, tc.N + 1))
P = tc.powerset_nonempty(I)
TOP_M = (4, 8)

def binarize(f, mode):
    """f:(B,K) continuous → on:(B,K) int8.

    median : on = f > per-feat median   (current; SAE→fired, PCA→sign)
    rate10 : top-10% by rank per feature → ON  (ties broken by tiny noise so
             SAE's zero-mass doesn't make this degenerate)
    rate50 : top-50% by rank per feature → ON  (matches PCA's median behaviour;
             for SAE this is "fired + 45% random zeros" — included as a control)
    """
    B = f.shape[0]
    if mode == "median":
        on = (f > np.median(f, 0)).astype(np.int8)
        return on, on.mean(0)
    r = float(mode[4:]) / 100
    rng = np.random.default_rng(0)
    fj = f + rng.normal(0, 1e-9, f.shape)  # break zero-ties
    order = np.argsort(-fj, 0)
    on = np.zeros_like(f, dtype=np.int8)
    np.put_along_axis(on, order[:int(B * r)], 1, axis=0)
    return on, on.mean(0)


def mi_and_tag(on, X):
    """Compute mi_per:(K,N) and tags from an *already-binarized* on:(B,K)."""
    B, K = on.shape
    Np = X.shape[1]
    on_t = torch.from_numpy(on).to(tc.DEVICE).float()
    p1 = on_t.mean(0)
    H_on = -(torch.where(p1 > 0, p1 * p1.log2(), torch.zeros_like(p1))
             + torch.where(p1 < 1, (1-p1)*(1-p1).log2(), torch.zeros_like(p1)))
    mi = np.zeros((K, Np))
    for i in range(Np):
        x = torch.from_numpy(X[:, i]).to(tc.DEVICE).long()
        V = int(x.max().item()) + 1
        cnt_x = torch.bincount(x, minlength=V).float()
        Hx = tc._ent_t(cnt_x, B)
        cnt1 = torch.zeros(K, V, device=tc.DEVICE)
        cnt1.scatter_add_(1, x.unsqueeze(0).expand(K, -1), on_t.T)
        Hj = tc._ent_t(cnt1, B) + tc._ent_t(cnt_x.unsqueeze(0)-cnt1, B)
        mi[:, i] = torch.clamp(H_on + Hx - Hj, min=0).cpu().numpy()
    tags = []
    for k in range(K):
        m = mi[k]; thr = max(tc.MI_TAU_ABS, tc.MI_TAU_REL * m.max())
        tags.append(frozenset(int(i+1) for i in np.where(m > thr)[0]))
    return mi, tags


def main():
    d = torch.load(f"{tc.OUT}/acts.pt", weights_only=True)
    resid, X_tok = d["resid"], d["inp"]
    B = resid.shape[0]
    X = X_tok.numpy().astype(np.int64)
    acts = resid.reshape(-1, tc.D_MODEL).to(tc.DEVICE)
    print(f"[data] B={B}  N={N}  d={tc.D_MODEL}")

    # --- decompositions (one SAE seed, PCA, random) ---
    methods = {}
    torch.manual_seed(0)
    sae = tc.fit_sae(acts)
    with torch.no_grad():
        _, f = sae(acts)
    methods["sae"] = f.reshape(B, N, tc.K)[:, -1, :].cpu().numpy()
    K_lin = tc.D_MODEL
    mu = acts.mean(0)
    _, _, Vt = torch.linalg.svd(acts[:40000] - mu, full_matrices=False)
    methods["pca"] = ((acts - mu) @ Vt[:K_lin].T
                      ).reshape(B, N, K_lin)[:, -1, :].cpu().numpy()
    torch.manual_seed(0)
    Wr = torch.randn(tc.D_MODEL, K_lin, device=tc.DEVICE)
    Wr = Wr / Wr.norm(0, keepdim=True)
    methods["random"] = (acts @ Wr).reshape(B, N, K_lin)[:, -1, :].cpu().numpy()

    # --- χ_trivial via param head (slack-cancelling) ---
    tc._H_COND = tc.H_cond_parametric
    chi_triv, _ = tc.compute_chi(np.zeros((B, 0), np.int8), [], X, P)
    by_size = {s: [A for A in P if len(A) == s] for s in range(1, N + 1)}
    w = np.array([math.comb(N, s) for s in range(1, N + 1)], float); w /= w.sum()

    # --- sweep ---
    MODES = ("median",) + tuple(f"rate{r}" for r in
             (0.5, 1, 2, 3, 5, 7, 10, 12, 15, 18, 20, 25, 30, 40, 50))
    rows = []
    for name, f in methods.items():
        for mode in MODES:
            on, rate = binarize(f, mode)
            mi_per, tags = mi_and_tag(on, X)
            order = np.argsort(-mi_per.sum(1))
            th = Counter(len(t) for t in tags)
            r_mean = float(rate.mean())
            H_on = -r_mean*np.log2(r_mean) - (1-r_mean)*np.log2(1-r_mean)
            for M in TOP_M:
                sel = [int(k) for k in order[:M]]
                stags = [tags[k] if tags[k] else frozenset(I) for k in sel]
                chi, _ = tc.compute_chi(on[:, sel], stags, X, P)
                d_ = [np.mean([chi[A] - chi_triv[A] for A in by_size[s]])
                      for s in range(1, N + 1)]
                rows.append({"method": name, "mode": mode, "M": M,
                             "agg": float(np.dot(d_, w)), "d": d_,
                             "rate": r_mean, "H_on": H_on,
                             "max_mi": float(mi_per.sum(1).max()),
                             "th": dict(sorted(th.items()))})
                print(f"  {name:<6} {mode:<7} M={M}  rate={r_mean:.3f} "
                      f"H_on={H_on:.2f}  ΣMI_max={rows[-1]['max_mi']:.2f}  "
                      f"agg={rows[-1]['agg']:+.3f}  "
                      f"Δχ@1={d_[0]:+.2f} @8={d_[-1]:+.2f}")

    # --- report ---
    print("\n" + "=" * 90)
    print(f"{'mode':<8} {'M':>2} | "
          + "  ".join(f"{m:>26}" for m in methods))
    for mode in MODES:
        for M in TOP_M:
            cells = []
            for m in methods:
                r = next(r for r in rows if r["method"] == m
                         and r["mode"] == mode and r["M"] == M)
                cells.append(f"agg={r['agg']:+6.2f} r={r['rate']:.2f} "
                             f"H={r['H_on']:.2f}")
            print(f"{mode:<8} {M:>2} | " + "  ".join(f"{c:>26}" for c in cells))
    print("\ntag-size hist (full feature set):")
    for mode in MODES:
        print(f"  [{mode}]")
        for m in methods:
            r = next(r for r in rows if r["method"] == m and r["mode"] == mode)
            print(f"    {m:<6} {r['th']}")
    print("\nΔχ profile by |A|, M=4:")
    for mode in MODES:
        print(f"  [{mode}]")
        for m in methods:
            r = next(r for r in rows if r["method"] == m
                     and r["mode"] == mode and r["M"] == 4)
            print(f"    {m:<6} " + " ".join(f"{v:+5.2f}" for v in r["d"]))

    # --- min-over-rate (the §8.17 robust comparison) ---
    print("\n[robust] min_{rate} agg Δχ per method:")
    print(f"  {'M':>2} | " + "  ".join(f"{m:>18}" for m in methods)
          + "   ordering")
    for M in TOP_M:
        mins = {}
        for m in methods:
            best = min(((r["agg"], r["mode"]) for r in rows
                        if r["method"] == m and r["M"] == M
                        and r["mode"] != "median"),
                       key=lambda t: t[0])
            mins[m] = best
        ranked = sorted(mins, key=lambda k: mins[k][0])
        print(f"  {M:>2} | "
              + "  ".join(f"{mins[m][0]:>+8.3f}@{mins[m][1]:<7}"
                          for m in methods)
              + f"   {' < '.join(ranked)}")


if __name__ == "__main__":
    main()
