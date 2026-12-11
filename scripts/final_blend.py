"""Final OOF blend: log-loss weights, true-group and recovered-cluster evaluation."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, log_loss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import assign_unique, fit_clusters, split_large_clusters  # noqa: E402

DATA = "/Users/owen/Desktop/NameThatLLM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, "work", "final_blend.json"))
    ap.add_argument("--k-clusters", type=int, default=160)
    args = ap.parse_args()

    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    classes = np.sort(tr.model.unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = tr.model.map(ci).to_numpy()
    pid = tr.prompt_id.to_numpy()
    true_labels = pd.factorize(pid)[0]

    P, names = [], []
    for path in args.oof:
        if not os.path.exists(path):
            print("missing", path)
            continue
        name = os.path.splitext(os.path.basename(os.path.dirname(path)))[0] + "_" + \
            os.path.splitext(os.path.basename(path))[0]
        p = np.load(path)
        if p.sum() == 0:
            print("skip empty", path)
            continue
        P.append(np.clip(p, 1e-9, 1.0))
        names.append(name)
        print(f"{name:30s} BA={balanced_accuracy_score(y, p.argmax(1)):.4f}")
    P = np.stack(P, 0)
    m = P.shape[0]

    def obj(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        mix = np.tensordot(w, P, axes=1)
        mix /= mix.sum(1, keepdims=True)
        return log_loss(y, mix, labels=np.arange(P.shape[2]))

    best = None
    for init in [np.zeros(m), np.ones(m) * 0.3]:
        r = minimize(obj, init, method="Powell", options={"maxiter": 2000, "xtol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    mix = np.tensordot(w, P, axes=1)
    mix /= mix.sum(1, keepdims=True)
    print("weights:", {n: round(float(x), 3) for n, x in zip(names, w)})

    # recovered prompt clusters (unsupervised, deployment path)
    cl, Z = fit_clusters(tr.text.astype(str).tolist(), k=args.k_clusters)
    cl = split_large_clusters(cl, Z)

    res = {
        "names": names,
        "weights": w.tolist(),
        "oof_logloss": float(best.fun),
        "ba_argmax": float(balanced_accuracy_score(y, mix.argmax(1))),
        "ba_true_groups": float(balanced_accuracy_score(y, assign_unique(mix, true_labels))),
        "ba_recovered_clusters": float(balanced_accuracy_score(y, assign_unique(mix, cl))),
    }
    print(json.dumps(res, indent=2))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
