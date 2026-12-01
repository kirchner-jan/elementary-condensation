"""
Auto-interpretability for tinystories_condensation features (neuron-explainer
style: Bills et al. 2023).

For each top-M feature of each decomposition method:
  1. show an LLM the windows where the feature is most ON and most OFF;
     ask for a short natural-language explanation;
  2. score the explanation by asking the LLM to predict ON/OFF on held-out
     windows from the explanation alone, then computing balanced accuracy
     and MI(prediction; truth).

Outputs a JSON + markdown table per method.  Uses the same acts.pt and the
same deterministic SAE/PCA/ICA fits as tinystories_condensation.py.
"""

import argparse
import json
import os
import re
import numpy as np
import torch
import torch.nn.functional as F

import tinystories_condensation as tc

# -------------------------------------------------- LLM client ----------------

def get_sampler():
    """Return a callable str→str backed by the Anthropic SDK.
    Needs ANTHROPIC_API_KEY in the environment; the model can be changed
    with AUTOINTERP_MODEL."""
    model = os.environ.get("AUTOINTERP_MODEL", "claude-haiku-4-5-20251001")
    import anthropic  # type: ignore
    client = anthropic.Anthropic()
    def call(prompt: str) -> str:
        r = client.messages.create(model=model, max_tokens=400,
                                   messages=[{"role": "user",
                                              "content": prompt}])
        return "".join(b.text for b in r.content if hasattr(b, "text"))
    print(f"[llm] using anthropic SDK / {model}")
    return call


# -------------------------------------------------- prompts -------------------

EXPLAIN_PROMPT = """You are analysing a single binary feature extracted from a language model's
hidden state at the end of an 8-word sentence opening.

Below are 12 sentence-openings where the feature is ON, and 12 where it is OFF.
Your job: state, in ONE short sentence (≤20 words), what property of the
opening the feature detects. Be specific and literal; do not hedge.

ON:
{on}

OFF:
{off}

Explanation (one sentence):"""

SCORE_PROMPT = """A binary feature is described as detecting:
  "{explanation}"

For each of the following 8-word sentence openings, predict whether the
feature is ON or OFF. Answer with a single line of {n} space-separated
tokens, each either ON or OFF, in order. No other text.

{items}

Predictions:"""


# -------------------------------------------------- core ----------------------

def render(win_ids, itos):
    return " ".join(itos[int(t)] for t in win_ids)


def explain_and_score(feat_vals, X, itos, llm, n_ex=12, n_score=20, seed=0):
    """feat_vals: (B,) continuous activations.  Returns dict with explanation,
    bal_acc, mi_bits, and the example windows shown."""
    B = len(feat_vals)
    rng = np.random.default_rng(seed)
    on_mask = feat_vals > np.median(feat_vals)
    order = np.argsort(-feat_vals)

    # exemplars: top-on by activation, random-off
    ex_on = order[:n_ex]
    off_idx = np.where(~on_mask)[0]
    ex_off = rng.choice(off_idx, size=min(n_ex, len(off_idx)), replace=False)
    on_txt = "\n".join(f"  {i+1:>2}. {render(X[j], itos)}" for i, j in enumerate(ex_on))
    off_txt = "\n".join(f"  {i+1:>2}. {render(X[j], itos)}" for i, j in enumerate(ex_off))
    expl = llm(EXPLAIN_PROMPT.format(on=on_txt, off=off_txt)).strip()
    expl = re.sub(r"\s+", " ", expl)[:200]

    # held-out scoring set: balanced ON/OFF, disjoint from exemplars
    used = set(ex_on.tolist()) | set(ex_off.tolist())
    pool_on = [j for j in np.where(on_mask)[0] if j not in used]
    pool_off = [j for j in off_idx if j not in used]
    half = n_score // 2
    sc_idx = (rng.choice(pool_on, half, replace=False).tolist()
              + rng.choice(pool_off, n_score - half, replace=False).tolist())
    rng.shuffle(sc_idx)
    truth = on_mask[sc_idx].astype(int)
    items = "\n".join(f"  {i+1:>2}. {render(X[j], itos)}"
                      for i, j in enumerate(sc_idx))
    raw = llm(SCORE_PROMPT.format(explanation=expl, n=n_score, items=items))
    preds = [1 if t.upper().startswith("ON") else 0
             for t in re.findall(r"ON|OFF", raw.upper())][:n_score]
    if len(preds) < n_score:
        preds += [0] * (n_score - len(preds))
    preds = np.array(preds)
    # balanced accuracy
    tp = ((preds == 1) & (truth == 1)).sum()
    tn = ((preds == 0) & (truth == 0)).sum()
    p = max(1, (truth == 1).sum())
    n = max(1, (truth == 0).sum())
    bal_acc = 0.5 * (tp / p + tn / n)
    mi = tc.MI_bits(preds.astype(np.int64), truth.astype(np.int64))
    return {"explanation": expl, "bal_acc": float(bal_acc), "mi": float(mi),
            "ex_on": [render(X[j], itos) for j in ex_on[:4]],
            "ex_off": [render(X[j], itos) for j in ex_off[:4]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--methods", default="sae0,pca,ica,random")
    a = ap.parse_args()
    if a.big:
        tc.D_MODEL, tc.N_LAYERS = 256, 4
        tc.K, tc.SAE_TOPK = 512, 24
        tc.OUT = tc.out_dir("condensation_out_big")

    d = torch.load(f"{tc.OUT}/acts.pt", weights_only=True)
    resid, X_tok, itos = d["resid"], d["inp"], d["itos"]
    X = X_tok.numpy().astype(np.int64)
    B = X.shape[0]
    acts = resid.reshape(-1, tc.D_MODEL).to(tc.DEVICE)
    print(f"[data] B={B}  N={tc.N}  vocab={len(itos)}")

    # rebuild the same decompositions as tinystories_condensation
    feats_by_method = {}
    if any(m.startswith("sae") for m in a.methods.split(",")):
        for seed in (0, 1, 2):
            name = f"sae{seed}"
            if name not in a.methods:
                continue
            torch.manual_seed(seed)
            sae = tc.fit_sae(acts)
            with torch.no_grad():
                _, f = sae(acts)
            feats_by_method[name] = f.reshape(B, tc.N, tc.K).cpu().numpy()
    K_lin = min(tc.K, tc.D_MODEL)
    if "pca" in a.methods:
        mu = acts.mean(0)
        _, _, Vt = torch.linalg.svd(acts[:50000] - mu, full_matrices=False)
        feats_by_method["pca"] = ((acts - mu) @ Vt[:K_lin].T
                                  ).reshape(B, tc.N, K_lin).cpu().numpy()
    if "ica" in a.methods:
        from sklearn.decomposition import FastICA
        mu = acts.mean(0)
        a_np = (acts - mu).cpu().numpy()
        ica = FastICA(n_components=K_lin, max_iter=400, tol=1e-3,
                      random_state=0, whiten="unit-variance")
        ica.fit(a_np[:80000])
        feats_by_method["ica"] = ica.transform(a_np).reshape(B, tc.N, K_lin)
    if "random" in a.methods:
        torch.manual_seed(0)
        Wr = torch.randn(tc.D_MODEL, K_lin, device=tc.DEVICE)
        Wr = Wr / Wr.norm(dim=0, keepdim=True)
        feats_by_method["random"] = (acts @ Wr).reshape(B, tc.N, K_lin
                                                        ).cpu().numpy()

    llm = get_sampler()
    out = {}
    for name, feats in feats_by_method.items():
        print(f"\n[{name}] auto-interp top-{a.top_m} features...")
        on, tags, mi_per = tc.binarize_and_tag(feats, X)
        order = np.argsort(-mi_per.sum(1))
        rows = []
        for rank, k in enumerate([int(j) for j in order[:a.top_m]]):
            fv = feats[:, tc.READ_POS, k]
            r = explain_and_score(fv, X, itos, llm, seed=rank)
            r.update({"k": k, "tag": sorted(tags[k]),
                      "sum_mi": float(mi_per[k].sum()),
                      "max_mi": float(mi_per[k].max())})
            rows.append(r)
            print(f"  k={k:3d} tag={r['tag']}  acc={r['bal_acc']:.2f} "
                  f"mi={r['mi']:.2f}  «{r['explanation']}»")
        out[name] = rows
        # method-level summary
        ba = np.mean([r["bal_acc"] for r in rows])
        mi = np.mean([r["mi"] for r in rows])
        print(f"  → mean bal_acc={ba:.3f}  mean explain-MI={mi:.3f}")

    path = f"{tc.OUT}/autointerp.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[out] → {path}")

    # markdown summary
    print("\n| method | mean bal-acc | mean MI | best explanation |")
    print("|---|---:|---:|---|")
    for name, rows in out.items():
        ba = np.mean([r["bal_acc"] for r in rows])
        mi = np.mean([r["mi"] for r in rows])
        best = max(rows, key=lambda r: r["bal_acc"])
        print(f"| {name} | {ba:.2f} | {mi:.2f} | k={best['k']}: "
              f"{best['explanation'][:70]} |")


if __name__ == "__main__":
    main()
