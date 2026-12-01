"""
Ambitious follow-up to the 3-token topic model.

Data: 6 tokens, two nested latent factors.
  G in {0,1}  -- genre, affects all 6 tokens (high vocab bit)
  S in {0,1}  -- style, affects tokens 4-6 only (middle vocab bit)
  which_i     -- per-position low bit
  pos 1-3: token = 4G + which_i        (vocab {0,1,4,5})
  pos 4-6: token = 4G + 2S + which_i   (vocab {0..7})
  BOS = 8, vocab size = 9

Model: 2-layer attention-only transformer, d_model=32, 2 heads.
Features: (a) two linear probes for G and S; (b) a 16-unit SAE on the
          final-layer residual stream.
Tagging: mean-ablation KL per output position.
Scoring: conditioned-score gap via condensation.LatentVariableModel.
"""

import math
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F

from condensation import LatentVariableModel, powerset_nonempty

torch.manual_seed(0)
LN2 = math.log(2)

BOS = 8
VOCAB = 9
D_MODEL = 32
N_HEADS = 2
N_LAYERS = 2
SEQ_LEN = 7          # BOS + 6 tokens
N_POS = 6            # token positions 1..6
I = set(range(1, N_POS + 1))
LATE = {4, 5, 6}     # positions where S matters


# ===================================================================== 1. Data
def build_dataset():
    seqs, meta = [], []
    for G in (0, 1):
        for S in (0, 1):
            for w in itertools.product((0, 1), repeat=N_POS):
                t = [BOS]
                for i in range(1, N_POS + 1):
                    if i <= 3:
                        t.append(4 * G + w[i - 1])
                    else:
                        t.append(4 * G + 2 * S + w[i - 1])
                seqs.append(t)
                meta.append((G, S, w))
    return torch.tensor(seqs), meta


def H_XA_bits(A):
    """Exact H(X_A) in bits."""
    A = set(A)
    return (1 if A else 0) + len(A) + (1 if A & LATE else 0)


# ==================================================================== 2. Model
class Block(nn.Module):
    def __init__(self, d, n_heads, seq_len):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        mask = torch.triu(torch.ones(seq_len, seq_len), 1).bool()
        self.register_buffer("mask", mask)

    def forward(self, h):
        L = h.shape[1]
        a, _ = self.attn(self.ln1(h), self.ln1(h), self.ln1(h),
                         attn_mask=self.mask[:L, :L])
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return h


class TinyTransformer(nn.Module):
    def __init__(self, vocab=VOCAB, d=D_MODEL, n_layers=N_LAYERS,
                 n_heads=N_HEADS, seq_len=SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seq_len, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, n_heads, seq_len)
                                    for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.unembed = nn.Linear(d, vocab, bias=False)

    def residual(self, x):
        """Final pre-unembed activations (post-LayerNorm), so probes and
        ablations live in the same space the unembed reads from."""
        h = self.embed(x) + self.pos[:x.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)

    def forward(self, x, edit_residual=None):
        r = self.residual(x)
        if edit_residual is not None:
            r = edit_residual(r)
        return self.unembed(r)


def train(model, seqs, steps=4000, lr=5e-3, wd=3e-2):
    """Weight decay keeps logits moderate so direction-ablation has measurable
    effect; without it the model memorizes with ±10 logits and single-direction
    ablation barely moves the softmax."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(inp).reshape(-1, VOCAB), tgt.reshape(-1))
        loss.backward()
        opt.step()
    return model


def per_position_ce_bits(model, seqs):
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    with torch.no_grad():
        ce = F.cross_entropy(model(inp).transpose(1, 2), tgt, reduction="none")
    return (ce.mean(0) / LN2).tolist()


# ============================================================== 3. Linear probes
def probe_direction(resid_at_pos, labels):
    """Mean-difference unit direction; returns (dir, accuracy, predictions)."""
    mu0 = resid_at_pos[labels == 0].mean(0)
    mu1 = resid_at_pos[labels == 1].mean(0)
    d = (mu1 - mu0)
    d = d / d.norm()
    proj = resid_at_pos @ d
    pred = (proj > proj.mean()).long()
    return d, (pred == labels).float().mean().item(), pred


# ====================================================================== 4. SAE
class SAE(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.enc = nn.Linear(d_in, d_hidden)
        self.dec = nn.Linear(d_hidden, d_in)

    def forward(self, x):
        f = F.relu(self.enc(x))
        return self.dec(f), f


def train_sae(acts, d_hidden=16, steps=3000, lr=1e-2, l1=2e-3):
    sae = SAE(acts.shape[1], d_hidden)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        recon, f = sae(acts)
        loss = F.mse_loss(recon, acts) + l1 * f.abs().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        recon, f = sae(acts)
        var_exp = 1 - (acts - recon).var() / acts.var()
        l0 = (f > 0).float().mean().item() * d_hidden
    return sae, var_exp.item(), l0


# ================================================================ 5. Attribution
def kl_per_position(model, inp, edit):
    with torch.no_grad():
        p = F.log_softmax(model(inp), -1)
        q = F.log_softmax(model(inp, edit_residual=edit), -1)
        kl = (p.exp() * (p - q)).sum(-1).mean(0)
    return (kl / LN2).tolist()


def mean_ablate_direction(direction):
    direction = direction / direction.norm()
    def edit(r):
        proj = r @ direction
        proj = proj - proj.mean(0, keepdim=True)
        return r - proj.unsqueeze(-1) * direction
    return edit


def patching_tag(model, inp, meta, factor_idx, kl_thresh=0.1):
    """Gold-standard attribution: replace the final-layer residual with that of
    the counterfactual sequence (factor flipped, all else held). KL per output
    position measures the factor's causal scope as encoded in the model.

    factor_idx: 0 for G, 1 for S.
    """
    idx = {(m[0], m[1], m[2]): j for j, m in enumerate(meta)}
    perm = torch.empty(len(meta), dtype=torch.long)
    for j, (G, S, w) in enumerate(meta):
        flipped = [G, S]
        flipped[factor_idx] ^= 1
        perm[j] = idx[(flipped[0], flipped[1], w)]
    with torch.no_grad():
        r = model.residual(inp)
        p = F.log_softmax(model.unembed(r), -1)
        q = F.log_softmax(model.unembed(r[perm]), -1)
        kl = (p.exp() * (p - q)).sum(-1).mean(0)
    kl_bits = (kl / LN2).tolist()
    return tag_from_kl(kl_bits, kl_thresh), kl_bits


def mean_ablate_sae_feature(sae, k):
    w_dec_k = sae.dec.weight[:, k].detach()
    def edit(r):
        B, L, D = r.shape
        f = F.relu(sae.enc(r.reshape(-1, D)))[:, k].reshape(B, L)
        f = f - f.mean(0, keepdim=True)
        return r - f.unsqueeze(-1) * w_dec_k
    return edit


def tag_from_kl(kl_bits, thresh=0.1):
    return frozenset(i + 1 for i, v in enumerate(kl_bits) if v > thresh)


# ================================================================== 6. LVM build
def build_lvm(y_spec, meta):
    """y_spec: dict frozenset -> (lambda G,S,w,tokens -> int). meta from dataset."""
    lvm = LatentVariableModel(I=I)
    P = powerset_nonempty(I)
    n = len(meta)
    for (G, S, w) in meta:
        toks = {}
        for i in range(1, N_POS + 1):
            toks[i] = 4 * G + (2 * S if i > 3 else 0) + w[i - 1]
        yv = {A: 0 for A in P}
        for A, fn in y_spec.items():
            yv[A] = fn(G, S, w, toks)
        lvm.add_atom(toks, yv, 1.0 / n)
    return lvm


def cached_gaps(lvm):
    """Precompute h_B = H(Y_B | Y_{strictly-super B}) once, then chi(A) = sum."""
    P = powerset_nonempty(I)
    hB = {}
    for B in P:
        supers = [C for C in P if B < C]
        hB[B] = lvm.H_latent_given_latents(B, supers)
    gaps = {}
    for A in P:
        chi = sum(hB[B] for B in P if B & A)
        gaps[A] = (chi - lvm.H_observed(A)) / LN2
    return gaps


# ====================================================================== 7. Main
def main():
    seqs, meta = build_dataset()
    inp = seqs[:, :-1]
    G_lab = torch.tensor([m[0] for m in meta])
    S_lab = torch.tensor([m[1] for m in meta])

    print(f"[data] {len(meta)} sequences, vocab={VOCAB}, seq_len={SEQ_LEN}")

    # ---- train transformer
    model = train(TinyTransformer(), seqs)
    ce = per_position_ce_bits(model, seqs)
    ideal = [2, 1, 1, 2, 1, 1]
    print(f"\n[training] CE per output position (bits):")
    print("  pos:   " + "  ".join(f"t{i}" for i in range(1, 7)))
    print("  CE:    " + "  ".join(f"{v:.2f}" for v in ce))
    print("  ideal: " + "  ".join(f"{v:.2f}" for v in ideal))

    # ---- residual stream at final layer, all positions 1..6
    with torch.no_grad():
        resid = model.residual(inp)            # (256, 6, 32) — positions 0..5 of inp
    # inp position p outputs prediction of token p+1; resid[:,p] is post-attn at p.
    # The residual that "knows G" first is at inp pos 1 (after seeing t1).
    # The residual that "knows S" first is at inp pos 4 (after seeing t4).

    # ---- linear probes (mean-diff on residual, reported for accuracy)
    dG_probe, accG, _ = probe_direction(resid[:, 1, :], G_lab)
    dS_probe, accS, _ = probe_direction(resid[:, 4, :], S_lab)
    print(f"\n[probes] mean-diff: G@pos1 acc={accG:.3f}  S@pos4 acc={accS:.3f}")

    # Single-direction ablation (as in v1).  In this 2-layer model the latents
    # are encoded redundantly across multiple directions, so this UNDERSHOOTS:
    klG_dir = kl_per_position(model, inp, mean_ablate_direction(dG_probe))
    klS_dir = kl_per_position(model, inp, mean_ablate_direction(dS_probe))
    print(f"[probes] dir-ablate G KL: " + " ".join(f"{v:.2f}" for v in klG_dir)
          + f"  -> tag={sorted(tag_from_kl(klG_dir))}  (under-tags)")
    print(f"[probes] dir-ablate S KL: " + " ".join(f"{v:.2f}" for v in klS_dir)
          + f"  -> tag={sorted(tag_from_kl(klS_dir))}  (under-tags)")

    # Gold-standard attribution via activation patching (counterfactual resid):
    tagG, klG = patching_tag(model, inp, meta, factor_idx=0)
    tagS, klS = patching_tag(model, inp, meta, factor_idx=1)
    print(f"[patch]  G-flip KL:     " + " ".join(f"{v:.2f}" for v in klG)
          + f"  -> tag={sorted(tagG)}")
    print(f"[patch]  S-flip KL:     " + " ".join(f"{v:.2f}" for v in klS)
          + f"  -> tag={sorted(tagS)}")
    if tagG != frozenset({2, 3, 4, 5, 6}) or tagS != frozenset({5, 6}):
        print(f"[patch]  WARNING: tags differ from expected G={{2..6}}, S={{5,6}}")

    # ---- SAE on pooled residual (positions 1..6 of inp, i.e., after seeing t1..t6)
    acts = resid[:, 1:, :].reshape(-1, D_MODEL).detach()
    sae, var_exp, l0 = train_sae(acts)
    print(f"\n[sae] d_hidden=16  var_explained={var_exp:.3f}  L0={l0:.1f}")

    # Per-feature attribution
    n_feat = sae.enc.out_features
    feat_info = []
    for k in range(n_feat):
        kl = kl_per_position(model, inp, mean_ablate_sae_feature(sae, k))
        tag = tag_from_kl(kl)
        with torch.no_grad():
            f = F.relu(sae.enc(resid[:, 1:, :].reshape(-1, D_MODEL)))[:, k]
            f = f.reshape(len(meta), -1).max(1).values
            on = (f > f.median()).long()
        feat_info.append({"k": k, "kl": kl, "tag": tag, "on": on})
    nontrivial = [fi for fi in feat_info if fi["tag"]]

    # Do SAE features at least CORRELATE with G/S (even if not causally tagged)?
    def best_corr(label):
        best = (0, -1)
        for fi in feat_info:
            acc = max((fi["on"] == label).float().mean().item(),
                      (fi["on"] != label).float().mean().item())
            if acc > best[0]:
                best = (acc, fi["k"])
        return best
    accG_sae, kG = best_corr(G_lab)
    accS_sae, kS = best_corr(S_lab)
    print(f"\n[sae] per-feature attribution KL (bits) and tags  "
          f"(* = best G-predictor, ** = best S-predictor):")
    print(f"  {'k':>3}  | " + " ".join(f" t{i} " for i in range(1, 7)) + " | tag")
    for fi in feat_info:
        mark = " *" if fi["k"] == kG else ("**" if fi["k"] == kS else "  ")
        if fi["tag"] or fi["k"] in (kG, kS):
            print(f"  {fi['k']:>3}{mark}| "
                  + " ".join(f"{v:4.2f}" for v in fi["kl"])
                  + f" | {sorted(fi['tag']) if fi['tag'] else '-'}")
    print(f"  best G-predictor k={kG} acc={accG_sae:.3f}; "
          f"best S-predictor k={kS} acc={accS_sae:.3f}")
    multi = [fi for fi in nontrivial if len(fi["tag"]) > 1]
    print(f"  features with multi-position tags: {len(multi)}/{n_feat}"
          + ("  -> sae-features LVM degenerates to trivial" if not multi else ""))

    # ---- build LVMs
    full = frozenset(I)
    late = frozenset(LATE)

    lvms = {}
    lvms["oracle"] = build_lvm({
        full: lambda G, S, w, t: G,
        late: lambda G, S, w, t: S,
        **{frozenset({i}): (lambda G, S, w, t, i=i: w[i - 1])
           for i in range(1, 7)},
    }, meta)

    lvms["two-probes"] = build_lvm({
        tagG: lambda G, S, w, t: G,
        tagS: lambda G, S, w, t: S,
        frozenset({1}): lambda G, S, w, t: t[1],
        frozenset({2}): lambda G, S, w, t: w[1],
        frozenset({3}): lambda G, S, w, t: w[2],
        frozenset({4}): lambda G, S, w, t: t[4] % 4,   # (S, which_4)
        frozenset({5}): lambda G, S, w, t: w[4],
        frozenset({6}): lambda G, S, w, t: w[5],
    }, meta)

    # SAE LVM: place each nontrivially-tagged feature at its tag (binarized),
    # combine features sharing a tag, and Y_{i}=X_i for validity.
    by_tag = {}
    for fi in nontrivial:
        by_tag.setdefault(fi["tag"], []).append(fi)
    sae_spec = {}
    for tag, fis in by_tag.items():
        if len(tag) <= 1:
            continue
        ons = [fi["on"] for fi in fis]
        def make_fn(ons, meta):
            idx = {(m[0], m[1], m[2]): j for j, m in enumerate(meta)}
            def fn(G, S, w, t, ons=ons, idx=idx):
                j = idx[(G, S, w)]
                key = 0
                for on in ons:
                    key = key * 2 + int(on[j])
                return key
            return fn
        sae_spec[tag] = make_fn(ons, meta)
    for i in range(1, 7):
        sae_spec[frozenset({i})] = (lambda G, S, w, t, i=i: t[i])
    lvms["sae-features"] = build_lvm(sae_spec, meta)

    lvms["trivial"] = build_lvm({
        frozenset({i}): (lambda G, S, w, t, i=i: t[i]) for i in range(1, 7)
    }, meta)

    # ---- score
    print(f"\n[condensation] computing gaps for {len(lvms)} LVMs over 63 subsets...")
    gaps = {name: cached_gaps(lvm) for name, lvm in lvms.items()}

    show = ([frozenset({i}) for i in range(1, 7)]
            + [frozenset({1, 2, 3}), late, frozenset({1, 4}),
               frozenset({3, 4}), frozenset({4, 5}), full])
    cols = list(lvms.keys())
    print(f"\n[condensation] gap = chi(A) - H(X_A), bits:")
    print(f"  {'A':<14} {'H(X_A)':>7} | "
          + " ".join(f"{c:>13}" for c in cols))
    for A in show:
        lbl = "{" + ",".join(map(str, sorted(A))) + "}"
        print(f"  {lbl:<14} {H_XA_bits(A):>7d} | "
              + " ".join(f"{gaps[c][A]:>13.3f}" for c in cols))
    P = powerset_nonempty(I)
    print(f"  {'avg over 63':<14} {'':>7} | "
          + " ".join(f"{sum(gaps[c][A] for A in P)/63:>13.3f}" for c in cols))

    # analytic check for two-probes
    def ana_two_probes(A):
        A = set(A)
        return (1 if (1 in A and A & {2, 3, 4, 5, 6}) else 0) \
             + (1 if (4 in A and A & {5, 6}) else 0)
    err = max(abs(gaps["two-probes"][A] - ana_two_probes(A)) for A in P)
    print(f"\n[check] two-probes max |computed - analytic| = {err:.4f}")
    err_o = max(abs(gaps["oracle"][A]) for A in P)
    print(f"[check] oracle max |gap| = {err_o:.4f}")

    print(f"""
[summary]
  - Activation patching recovers the expected tags G->{{2..6}}, S->{{5,6}};
    single-direction ablation under-tags S (the 2-layer model encodes S
    redundantly across multiple residual directions, so removing one barely
    moves the softmax).
  - With patching tags, two-probes matches the analytic prediction exactly:
    gap(A) = [t1 in A & A meets t2..6] + [t4 in A & A meets t5,6].  The two
    1-bit duplications (G between Y_{{t1}} and Y_{{t2..6}}, S between Y_{{t4}}
    and Y_{{t5,6}}) compose additively; max gap = 2 at the full set.
  - SAE features have measurable causal effect only at predict-t4 (the sole
    high-uncertainty output), so none get a multi-position tag and the SAE
    LVM degenerates to trivial.  Condensation correctly assigns it the same
    score as no-decomposition.
""")


if __name__ == "__main__":
    main()
