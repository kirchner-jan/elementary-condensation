"""
Worked micro-example: condensation scoring of a toy transformer's features.

Data: topic T in {0,1}; X1,X2,X3 iid ~ Unif{2T, 2T+1}. Seq = [BOS, X1, X2, X3].
Model: 1-layer causal-attention transformer, d_model=16. Trained on all 16 seqs.
Feature: linear-probe "topic" direction in the post-attention residual stream.
Tag: output positions whose prediction changes (KL > thresh) when that direction
     is ablated.
Score: conditioned-score gap chi(A) - H(X_A) for three latent variable models.
"""

import math
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F

from condensation import LatentVariableModel, powerset_nonempty

torch.manual_seed(0)
LN2 = math.log(2)
BOS = 4
VOCAB = 5
D_MODEL = 16
SEQ_LEN = 4


# ---------------------------------------------------------------- 1. Data
def build_dataset():
    seqs, topics = [], []
    for T in (0, 1):
        for x1, x2, x3 in itertools.product((2 * T, 2 * T + 1), repeat=3):
            seqs.append([BOS, x1, x2, x3])
            topics.append(T)
    return torch.tensor(seqs), torch.tensor(topics)


# ---------------------------------------------------------------- 2. Model
class TinyTransformer(nn.Module):
    def __init__(self, vocab=VOCAB, d=D_MODEL, seq_len=SEQ_LEN):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(seq_len, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, num_heads=1, batch_first=True)
        self.unembed = nn.Linear(d, vocab, bias=False)
        mask = torch.triu(torch.ones(seq_len, seq_len), 1).bool()
        self.register_buffer("mask", mask)

    def residual(self, x):
        L = x.shape[1]
        h = self.embed(x) + self.pos[:L]
        a, _ = self.attn(h, h, h, attn_mask=self.mask[:L, :L])
        return h + a

    def forward(self, x, ablate_dir=None):
        r = self.residual(x)
        if ablate_dir is not None:
            # mean-ablation: remove only the input-varying part of the projection
            proj = r @ ablate_dir
            proj = proj - proj.mean(0, keepdim=True)
            r = r - proj.unsqueeze(-1) * ablate_dir
        return self.unembed(r)


def train(model, seqs, steps=3000, lr=5e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    for _ in range(steps):
        opt.zero_grad()
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1))
        loss.backward()
        opt.step()
    return model


def per_position_ce_bits(model, seqs):
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    with torch.no_grad():
        logits = model(inp)
        ce = F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
    return (ce.mean(0) / LN2).tolist()


# ---------------------------------------------------------------- 3/4. Probe + attribution
def topic_probe(model, seqs, topics):
    with torch.no_grad():
        r = model.residual(seqs[:, :-1])[:, 1, :]       # post-attn at position 1
    mu0, mu1 = r[topics == 0].mean(0), r[topics == 1].mean(0)
    d = mu1 - mu0
    d = d / d.norm()
    proj = r @ d
    thresh = proj.mean()
    pred = (proj > thresh).long()
    acc = (pred == topics).float().mean().item()
    return d, acc, pred


def attribution_tag(model, seqs, direction, kl_thresh=0.05):
    inp = seqs[:, :-1]
    with torch.no_grad():
        p = F.log_softmax(model(inp), -1)
        q = F.log_softmax(model(inp, ablate_dir=direction), -1)
        kl = (p.exp() * (p - q)).sum(-1).mean(0)        # mean over seqs, per position
    kl_bits = (kl / LN2).tolist()
    tag = frozenset(i + 1 for i, v in enumerate(kl_bits) if v > kl_thresh)
    return tag, kl_bits


# ---------------------------------------------------------------- 5. LVMs
def build_lvm(y_spec):
    """y_spec: dict frozenset -> (lambda T,x1,x2,x3 -> int)."""
    I = {1, 2, 3}
    lvm = LatentVariableModel(I=I)
    P = powerset_nonempty(I)
    for T in (0, 1):
        for x1, x2, x3 in itertools.product((2 * T, 2 * T + 1), repeat=3):
            xv = {1: x1, 2: x2, 3: x3}
            yv = {A: 0 for A in P}
            for A, fn in y_spec.items():
                yv[A] = fn(T, x1, x2, x3)
            lvm.add_atom(xv, yv, 1 / 16)
    return lvm


def gap_table(lvms):
    P = sorted(powerset_nonempty({1, 2, 3}), key=lambda A: (len(A), sorted(A)))
    rows = []
    for A in P:
        H = lvms["oracle"].H_observed(A) / LN2
        row = {"A": "{" + ",".join(map(str, sorted(A))) + "}", "H(X_A)": H}
        for name, lvm in lvms.items():
            row[name] = (lvm.conditioned_score(A) - lvm.H_observed(A)) / LN2
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 6. Main
def main():
    seqs, topics = build_dataset()
    model = train(TinyTransformer(), seqs)

    ce = per_position_ce_bits(model, seqs)
    print("\n[training] cross-entropy per output position (bits):")
    for i, v in enumerate(ce, 1):
        print(f"  predict X{i}: {v:.3f}   (ideal: {2.0 if i == 1 else 1.0:.1f})")

    direction, acc, probe_T = topic_probe(model, seqs, topics)
    print(f"\n[probe] topic direction at residual pos 1: accuracy = {acc:.3f}")

    tag, kls = attribution_tag(model, seqs, direction)
    print(f"\n[attribution] KL(clean || ablated) per output position (bits):")
    for i, v in enumerate(kls, 1):
        print(f"  X{i}: {v:.4f}")
    print(f"  -> topic-feature tag = {set(tag)}")

    probe_map = {(int(seqs[k, 1]), int(seqs[k, 2]), int(seqs[k, 3])): int(probe_T[k])
                 for k in range(len(seqs))}

    lvms = {
        "oracle": build_lvm({
            frozenset({1, 2, 3}): lambda T, x1, x2, x3: T,
            frozenset({1}): lambda T, x1, x2, x3: x1 % 2,
            frozenset({2}): lambda T, x1, x2, x3: x2 % 2,
            frozenset({3}): lambda T, x1, x2, x3: x3 % 2,
        }),
        "model-features": build_lvm({
            tag: lambda T, x1, x2, x3: probe_map[(x1, x2, x3)],
            frozenset({1}): lambda T, x1, x2, x3: x1,
            frozenset({2}): lambda T, x1, x2, x3: x2 % 2,
            frozenset({3}): lambda T, x1, x2, x3: x3 % 2,
        }),
        "trivial": build_lvm({
            frozenset({1}): lambda T, x1, x2, x3: x1,
            frozenset({2}): lambda T, x1, x2, x3: x2,
            frozenset({3}): lambda T, x1, x2, x3: x3,
        }),
    }

    print("\n[condensation] gap = chi(A) - H(X_A), in bits:")
    rows = gap_table(lvms)
    cols = ["A", "H(X_A)"] + list(lvms.keys())
    print("  " + "".join(f"{c:>16}" for c in cols))
    for r in rows:
        print("  " + "".join(f"{r[c]:>16}" if c == "A" else f"{r[c]:>16.3f}"
                             for c in cols))

    print(f"""
[interpretation]
  Attribution correctly tags the model's topic feature with {{2,3}} — ablating
  it perturbs predictions of X2 and X3 but not X1 (which is predicted from BOS
  alone). But the resulting LVM has Y_{{1}} = X1, which *also* encodes the
  topic (X1's high bit). So topic information is duplicated between Y_{{2,3}}
  and Y_{{1}}, and the conditioned score detects exactly this: a 1-bit gap at
  every subset that spans position 1 and a later position. This is a structural
  property of autoregressive features — the topic concept is *computed from* X1
  rather than existing prior to it — and condensation distinguishes it from the
  oracle (topic at the top, gap 0 everywhere) and from no-decomposition
  (trivial, gap = I(X_A) at every multi-element A).
""")


if __name__ == "__main__":
    main()
