"""
Auto-interp for GPT-2 features (§8.16.4).  Same explain→score loop as
tinystories_autointerp, but decodes windows with the full GPT-2 tokenizer
and reads features from gpt2_acts.pt + gpt2_saes.pt.
"""

import argparse
import json
import os
import numpy as np
import torch

import tinystories_condensation as tc
import gpt2_condensation as gc
from tinystories_autointerp import explain_and_score, get_sampler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-m", type=int, default=8)
    ap.add_argument("--methods", default="sae0,pca")
    ap.add_argument("--aligned", action="store_true")
    a = ap.parse_args()
    out = tc.out_dir("condensation_out_gpt2"
                     + ("_aligned" if a.aligned else ""))

    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    itos_full = [tok.decode([i]) for i in range(tok.vocab_size)]

    d = torch.load(f"{out}/gpt2_acts.pt", weights_only=True)
    acts = d["acts"].to(DEVICE)
    X = d["X"].numpy().astype(np.int64)
    B = X.shape[0]
    print(f"[data] B={B}  N={gc.N}  vocab={tok.vocab_size}")

    methods = {}
    if any(m.startswith("sae") for m in a.methods.split(",")):
        saes = torch.load(f"{out}/gpt2_saes.pt", weights_only=True)
        for seed, sd in saes.items():
            name = f"sae{seed}"
            if name not in a.methods:
                continue
            sae = tc.SAE(gc.D_MODEL, gc.K_SAE, gc.SAE_TOPK).to(DEVICE)
            sae.load_state_dict(sd)
            with torch.no_grad():
                f = []
                for j in range(0, B, 8192):
                    _, fj = sae(acts[j:j + 8192])
                    f.append(fj.cpu())
            methods[name] = torch.cat(f).numpy()[:, None, :]
    if "pca" in a.methods:
        K_lin = min(gc.K_SAE, gc.D_MODEL)
        mu = acts.mean(0)
        _, _, Vt = torch.linalg.svd(acts[:40000] - mu, full_matrices=False)
        methods["pca"] = ((acts - mu) @ Vt[:K_lin].T).cpu().numpy()[:, None, :]
    if "random" in a.methods:
        K_lin = min(gc.K_SAE, gc.D_MODEL)
        torch.manual_seed(0)
        Wr = torch.randn(gc.D_MODEL, K_lin, device=DEVICE)
        Wr = Wr / Wr.norm(dim=0, keepdim=True)
        methods["random"] = (acts @ Wr).cpu().numpy()[:, None, :]

    llm = get_sampler()
    out_data = {}
    for name, feats in methods.items():
        print(f"\n[{name}] auto-interp top-{a.top_m}...")
        on, tags, mi_per = tc.binarize_and_tag(feats, X)
        order = np.argsort(-mi_per.sum(1))
        rows = []
        for rank, k in enumerate([int(j) for j in order[:a.top_m]]):
            fv = feats[:, -1, k]
            r = explain_and_score(fv, X, itos_full, llm, seed=rank)
            r.update({"k": int(k), "tag": sorted(tags[k]),
                      "sum_mi": float(mi_per[k].sum())})
            rows.append(r)
            print(f"  k={k:4d} tag={r['tag']}  acc={r['bal_acc']:.2f} "
                  f"mi={r['mi']:.2f}  «{r['explanation']}»")
        out_data[name] = rows
        ba = np.mean([r["bal_acc"] for r in rows])
        mi = np.mean([r["mi"] for r in rows])
        print(f"  → mean bal_acc={ba:.3f}  mean MI={mi:.3f}")

    path = f"{out}/gpt2_autointerp.json"
    with open(path, "w") as fh:
        json.dump(out_data, fh, indent=2)
    print(f"\n[out] → {path}")
    print("\n| method | mean bal-acc | mean MI | best |")
    print("|---|---:|---:|---|")
    for name, rows in out_data.items():
        ba = np.mean([r["bal_acc"] for r in rows])
        mi = np.mean([r["mi"] for r in rows])
        best = max(rows, key=lambda r: r["bal_acc"])
        print(f"| {name} | {ba:.2f} | {mi:.2f} | k={best['k']} acc={best['bal_acc']:.2f}: "
              f"{best['explanation'][:60]} |")


if __name__ == "__main__":
    main()
