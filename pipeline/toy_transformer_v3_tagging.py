"""
Q7 + tagging-method ablation on the v2 6-token, two-factor toy LM.

Question (work package §8.5 Q7): the attribution-tag LVM pays a 1-bit
autoregressive duplication penalty per factor (G between Y_{1} and Y_{2..6},
S between Y_{4} and Y_{5,6}).  Is this fixable by tagging features by what
they're *informative about* (MI with X_i) rather than what they *causally
affect* (KL from ablation/patching)?

This script compares five tagging methods on the same trained model + features:

  generative   : ground-truth scope of the latent factor (G→{1..6}, S→{4..6})
  mi           : {i : I(feature; X_i) > τ}  -- "what is the feature about"
  reachability : {i : i ≥ first position where feature is determinable}
  patching     : {i : KL(clean‖resid-swap) > τ}  -- "what does flipping it change"
  dir-ablate   : {i : KL(clean‖direction-ablated) > τ}  -- v1's method (under-tags)

For the two-probe LVM (probe_G, probe_S), MI/reachability/generative should
coincide (gap≡0); patching gives the additive duplication penalty; dir-ablate
gives whatever the under-tagging produces.  We also re-tag the SAE features
with MI to see whether this rescues sae-features from degenerating to trivial.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from condensation import powerset_nonempty
import toy_transformer_condensation_v2 as v2

torch.manual_seed(0)
LN2 = math.log(2)
N_POS = v2.N_POS
I = v2.I
LATE = v2.LATE


# -------------------------------------------------- new tagging methods
def mutual_info_bits(feat: torch.Tensor, tok: torch.Tensor) -> float:
    """I(feat; tok) in bits.  Both 1-D long tensors over the same sample axis."""
    f_vals = sorted(set(feat.tolist()))
    t_vals = sorted(set(tok.tolist()))
    n = len(feat)
    joint = np.zeros((len(f_vals), len(t_vals)))
    fi = {v: j for j, v in enumerate(f_vals)}
    ti = {v: j for j, v in enumerate(t_vals)}
    for fv, tv in zip(feat.tolist(), tok.tolist()):
        joint[fi[fv], ti[tv]] += 1
    joint /= n
    pf = joint.sum(1, keepdims=True)
    pt = joint.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(joint > 0, joint * np.log(joint / (pf * pt)), 0.0)
    return float(r.sum() / LN2)


def mi_tag(feat: torch.Tensor, seqs: torch.Tensor, thresh=0.5):
    """Tag = {i : I(feat; X_i) > thresh}.  seqs is (B, 7); X_i = seqs[:, i]."""
    mis = [mutual_info_bits(feat, seqs[:, i]) for i in range(1, N_POS + 1)]
    return frozenset(i for i, m in enumerate(mis, 1) if m > thresh), mis


def reachability_tag(first_determinable_pos: int):
    """All positions from where the factor first becomes known onward."""
    return frozenset(range(first_determinable_pos, N_POS + 1))


# -------------------------------------------------- LVM construction per tagging
def two_probe_lvm(tagG, tagS, meta):
    """The 'two-probes' LVM template from v2, with G placed at tagG, S at tagS,
    and singleton residuals chosen to be exactly what's *not* covered by the
    higher latents at that position.  This is what makes the generative LVM
    perfect: each Y_{i} carries only the per-position bit if both factors are
    already accounted for above i."""
    spec = {}
    if tagG:
        spec[tagG] = lambda G, S, w, t: G
    if tagS and tagS != tagG:
        spec[tagS] = lambda G, S, w, t: S
    elif tagS == tagG and tagS:
        # both land on the same subset → combine
        spec[tagG] = lambda G, S, w, t: 2 * G + S
    for i in range(1, N_POS + 1):
        covered_G = i in (tagG or frozenset())
        covered_S = i in (tagS or frozenset()) or i <= 3  # S irrelevant at i≤3
        if covered_G and covered_S:
            spec[frozenset({i})] = (lambda G, S, w, t, i=i: w[i - 1])
        elif covered_G:
            spec[frozenset({i})] = (lambda G, S, w, t, i=i: t[i] % 4)  # (S,w_i)
        elif covered_S:
            spec[frozenset({i})] = (lambda G, S, w, t, i=i: 2 * G + w[i - 1])
        else:
            spec[frozenset({i})] = (lambda G, S, w, t, i=i: t[i])
    return v2.build_lvm(spec, meta)


def sae_lvm_from_tags(feat_info, meta):
    """Same as v2's sae-features LVM but using the .tag already on each feat."""
    by_tag = {}
    for fi in feat_info:
        if fi["tag"] and len(fi["tag"]) > 1:
            by_tag.setdefault(fi["tag"], []).append(fi)
    spec = {}
    idx = {(m[0], m[1], m[2]): j for j, m in enumerate(meta)}
    for tag, fis in by_tag.items():
        ons = [fi["on"] for fi in fis]
        def fn(G, S, w, t, ons=ons, idx=idx):
            j = idx[(G, S, w)]
            key = 0
            for on in ons:
                key = key * 2 + int(on[j])
            return key
        spec[tag] = fn
    for i in range(1, N_POS + 1):
        spec[frozenset({i})] = (lambda G, S, w, t, i=i: t[i])
    return v2.build_lvm(spec, meta), by_tag


# ========================================================================= main
def main():
    seqs, meta = v2.build_dataset()
    inp = seqs[:, :-1]
    G_lab = torch.tensor([m[0] for m in meta])
    S_lab = torch.tensor([m[1] for m in meta])
    P = powerset_nonempty(I)

    print(f"[data] {len(meta)} sequences  vocab={v2.VOCAB}  seq_len={v2.SEQ_LEN}")
    model = v2.train(v2.TinyTransformer(), seqs)
    ce = v2.per_position_ce_bits(model, seqs)
    print(f"[train] CE/pos (bits): " + " ".join(f"{v:.2f}" for v in ce)
          + "   ideal: 2 1 1 2 1 1")

    with torch.no_grad():
        resid = model.residual(inp)
    dG, accG, predG = v2.probe_direction(resid[:, 1, :], G_lab)
    dS, accS, predS = v2.probe_direction(resid[:, 4, :], S_lab)
    print(f"[probes] G@pos1 acc={accG:.3f}  S@pos4 acc={accS:.3f}")

    # ---------- assemble all tags for the two probe-features ------------------
    tags = {}
    tags["generative"] = (frozenset(I), frozenset(LATE))
    tags["reachability"] = (reachability_tag(1), reachability_tag(4))
    tG_mi, miG = mi_tag(predG, seqs)
    tS_mi, miS = mi_tag(predS, seqs)
    tags["mi"] = (tG_mi, tS_mi)
    tG_pa, klG_pa = v2.patching_tag(model, inp, meta, factor_idx=0)
    tS_pa, klS_pa = v2.patching_tag(model, inp, meta, factor_idx=1)
    tags["patching"] = (tG_pa, tS_pa)
    klG_da = v2.kl_per_position(model, inp, v2.mean_ablate_direction(dG))
    klS_da = v2.kl_per_position(model, inp, v2.mean_ablate_direction(dS))
    tags["dir-ablate"] = (v2.tag_from_kl(klG_da), v2.tag_from_kl(klS_da))

    print(f"\n[tagging] per-method tags for the two probe-features:")
    print(f"  {'method':<12} {'G-tag':<20} {'S-tag':<18}")
    for m, (tG, tS) in tags.items():
        print(f"  {m:<12} {str(sorted(tG)):<20} {str(sorted(tS)):<18}")
    print(f"\n  raw scores per position (i=1..6):")
    print(f"    I(probeG;Xi):   " + " ".join(f"{v:5.2f}" for v in miG))
    print(f"    I(probeS;Xi):   " + " ".join(f"{v:5.2f}" for v in miS))
    print(f"    patch-G KL:     " + " ".join(f"{v:5.2f}" for v in klG_pa))
    print(f"    patch-S KL:     " + " ".join(f"{v:5.2f}" for v in klS_pa))
    print(f"    dirabl-G KL:    " + " ".join(f"{v:5.2f}" for v in klG_da))
    print(f"    dirabl-S KL:    " + " ".join(f"{v:5.2f}" for v in klS_da))

    # ---------- two-probe LVMs, one per tagging method ------------------------
    lvms = {m: two_probe_lvm(tG, tS, meta) for m, (tG, tS) in tags.items()}
    lvms["trivial"] = v2.build_lvm(
        {frozenset({i}): (lambda G, S, w, t, i=i: t[i]) for i in range(1, 7)},
        meta)

    print(f"\n[gaps] computing for {len(lvms)} LVMs over {len(P)} subsets...")
    gaps = {name: v2.cached_gaps(lvm) for name, lvm in lvms.items()}

    show = ([frozenset({i}) for i in range(1, 7)]
            + [frozenset({1, 2}), frozenset({1, 4}), frozenset({4, 5}),
               frozenset({1, 2, 3}), frozenset(LATE), frozenset(I)])
    cols = list(lvms.keys())
    print(f"\n[gaps] two-probe LVM, gap = chi(A) − H(X_A) in bits:")
    print(f"  {'A':<14} {'H(X_A)':>6} | " + " ".join(f"{c:>11}" for c in cols))
    for A in show:
        lbl = "{" + ",".join(map(str, sorted(A))) + "}"
        print(f"  {lbl:<14} {v2.H_XA_bits(A):>6} | "
              + " ".join(f"{gaps[c][A]:>11.3f}" for c in cols))
    avg = {c: sum(gaps[c][A] for A in P) / len(P) for c in cols}
    mx = {c: max(gaps[c][A] for A in P) for c in cols}
    print(f"  {'avg/63':<14} {'':>6} | " + " ".join(f"{avg[c]:>11.3f}" for c in cols))
    print(f"  {'max':<14} {'':>6} | " + " ".join(f"{mx[c]:>11.3f}" for c in cols))

    # autoregressive penalty := patching gap − generative gap (per subset)
    ar_pen = {A: gaps["patching"][A] - gaps["generative"][A] for A in P}
    print(f"\n[Q7] autoregressive penalty (patching − generative): "
          f"avg={sum(ar_pen.values())/len(P):.3f}  max={max(ar_pen.values()):.3f}")
    mi_fix = {A: gaps["mi"][A] - gaps["generative"][A] for A in P}
    print(f"[Q7] MI residual (mi − generative):                  "
          f"avg={sum(mi_fix.values())/len(P):.3f}  max={max(mi_fix.values()):.3f}")
    print(f"[Q7] MI-tagging {'DOES' if max(abs(v) for v in mi_fix.values()) < 1e-6 else 'does NOT fully'} "
          f"recover the generative tags (max |mi−gen| = {max(abs(v) for v in mi_fix.values()):.4f}).")

    # ---------- SAE: does MI-tagging rescue it from degenerating? -------------
    print(f"\n" + "=" * 78)
    print(f"[SAE] re-tagging SAE features with MI instead of dir-ablation")
    acts = resid[:, 1:, :].reshape(-1, v2.D_MODEL).detach()
    sae, var_exp, l0 = v2.train_sae(acts)
    print(f"[sae] var_explained={var_exp:.3f}  L0={l0:.1f}")

    r_slice = resid[:, 1:, :]  # inp positions 1..5 → 5 positions per seq
    with torch.no_grad():
        f_all = F.relu(sae.enc(r_slice.reshape(-1, v2.D_MODEL)))
        f_all = f_all.reshape(len(meta), r_slice.shape[1], -1)
    f_max = f_all.max(1).values  # (B, n_feat)  — match v2: max over positions, binarize at median
    n_feat = f_max.shape[1]

    sae_ablate, sae_mi = [], []
    for k in range(n_feat):
        on = (f_max[:, k] > f_max[:, k].median()).long()
        kl = v2.kl_per_position(model, inp, v2.mean_ablate_sae_feature(sae, k))
        tag_abl = v2.tag_from_kl(kl)
        tag_m, mis = mi_tag(on, seqs)
        sae_ablate.append({"k": k, "on": on, "tag": tag_abl, "kl": kl})
        sae_mi.append({"k": k, "on": on, "tag": tag_m, "mi": mis})

    def summarize(feat_info, label):
        multi = [fi for fi in feat_info if len(fi["tag"]) > 1]
        print(f"  {label}: {len(multi)}/{n_feat} features with |tag|>1; "
              f"unique multi-tags = {sorted({fi['tag'] for fi in multi}, key=lambda s:(len(s),sorted(s)))}")
        return multi
    print(f"\n[sae-tags]")
    summarize(sae_ablate, "dir-ablate")
    summarize(sae_mi, "mi        ")

    sae_lvms = {}
    sae_lvms["sae/dir-ablate"], _ = sae_lvm_from_tags(sae_ablate, meta)
    sae_lvms["sae/mi"], by_tag_mi = sae_lvm_from_tags(sae_mi, meta)
    sae_lvms["trivial"] = lvms["trivial"]
    sae_gaps = {name: v2.cached_gaps(lvm) for name, lvm in sae_lvms.items()}
    sae_avg = {c: sum(sae_gaps[c][A] for A in P) / len(P) for c in sae_lvms}
    sae_max = {c: max(sae_gaps[c][A] for A in P) for c in sae_lvms}
    print(f"\n[sae-gaps] avg/max gap over 63 subsets:")
    for c in sae_lvms:
        print(f"  {c:<16}  avg={sae_avg[c]:6.3f}  max={sae_max[c]:6.3f}")
    print(f"\n[sae] MI-tagging "
          f"{'rescues' if sae_avg['sae/mi'] < sae_avg['trivial'] - 0.05 else 'does NOT rescue'}"
          f" sae-features from trivial "
          f"(Δavg = {sae_avg['trivial'] - sae_avg['sae/mi']:+.3f} bits).")

    # which SAE features got the generative tags under MI?
    if by_tag_mi:
        print(f"\n[sae] MI-tagged feature groups and what they encode:")
        for tag, fis in sorted(by_tag_mi.items(), key=lambda kv: -len(kv[0])):
            ks = [fi["k"] for fi in fis]
            # check if the combined key correlates with G or S
            combo = sum(int(fis[0]["on"][j]) for j in range(len(meta)))  # just to use it
            accG = max((fis[0]["on"] == G_lab).float().mean().item(),
                       (fis[0]["on"] != G_lab).float().mean().item())
            accS = max((fis[0]["on"] == S_lab).float().mean().item(),
                       (fis[0]["on"] != S_lab).float().mean().item())
            print(f"    tag={sorted(tag)}  features={ks}  "
                  f"first-feat→G acc={accG:.2f}, →S acc={accS:.2f}")


if __name__ == "__main__":
    main()
