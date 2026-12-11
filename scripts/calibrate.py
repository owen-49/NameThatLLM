"""Blend OOF probabilities and tune per-class multipliers for balanced accuracy.

Balanced accuracy weights each class equally. Cross-entropy training on balanced
data already approximates the right posterior, but per-class multipliers can
correct residual decision bias. Tuning is done with coordinate ascent directly
on balanced accuracy, with an optional prompt-group assignment step that mirrors
the inference-time cluster constraint.

Usage: python3 scripts/calibrate.py --oof work/oof_linear_char.npy work/oof_deberta.npy
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = "/Users/owen/Desktop/NameThatLLM"


def assign_groups(p, group_index):
    """Hungarian assignment within each prompt group (clusters <= n_classes)."""
    pred = p.argmax(1)
    k = p.shape[1]
    for idx in group_index:
        idx = np.asarray(idx)
        if 2 <= len(idx) <= k:
            r, c = linear_sum_assignment(-np.log(np.clip(p[idx], 1e-12, 1)))
            pred[idx[r]] = c
    return pred


def ba_with_optional_assignment(p, y, groups=None):
    pred = p.argmax(1) if groups is None else assign_groups(p, groups)
    return balanced_accuracy_score(y, pred)


def tune_multipliers(p, y, groups=None, lo=0.65, hi=1.55, n_grid=19, passes=4):
    k = p.shape[1]
    logp = np.log(np.clip(p, 1e-12, 1))
    w = np.ones(k, dtype=np.float64)
    best = ba_with_optional_assignment(p, y, groups)
    grid = np.geomspace(lo, hi, n_grid)
    for _ in range(passes):
        improved = False
        for c in range(k):
            cur = w[c]
            best_c, best_val = cur, best
            for g in grid:
                if abs(g - cur) < 1e-9:
                    continue
                w[c] = g
                val = ba_with_optional_assignment(np.exp(logp + np.log(w)), y, groups)
                if val > best_val + 1e-9:
                    best_val, best_c = val, g
            w[c] = best_c
            if best_val > best + 1e-9:
                best = best_val
                improved = True
        w /= w.mean()
        if not improved:
            break
    return w, best


def blend_logloss_weights(oofs, y):
    """Non-negative weights minimizing OOF log loss (scale invariant)."""
    P = np.stack(oofs, axis=0)  # (m, n, k)
    m = P.shape[0]
    P = np.clip(P, 1e-9, 1.0)
    logP = np.log(P)

    def obj(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        mix = np.tensordot(w, P, axes=1)
        mix /= mix.sum(1, keepdims=True)
        return log_loss(y, mix, labels=np.arange(P.shape[2]))

    best = None
    for init in [np.zeros(m), np.ones(m) * 0.3]:
        res = minimize(obj, init, method="Powell", options={"maxiter": 2000, "xtol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    return w, best.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "work", "blend_params.json"))
    ap.add_argument("--no-nested", action="store_true")
    args = ap.parse_args()

    tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    classes = np.sort(tr["model"].unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = tr["model"].map(ci).to_numpy()
    groups = [np.array(list(g)) for _, g in tr.groupby("prompt_id").groups.items()]
    prompt_ids = tr["prompt_id"].to_numpy()

    oofs = []
    names = []
    for path in args.oof:
        name = os.path.splitext(os.path.basename(path))[0]
        p = np.load(path)
        oofs.append(p)
        names.append(name)
        print(f"{name:35s} BA={balanced_accuracy_score(y, p.argmax(1)):.4f} "
              f"BA+assign={balanced_accuracy_score(y, assign_groups(p, groups)):.4f} "
              f"logloss={log_loss(y, np.clip(p,1e-9,1), labels=np.arange(len(classes))):.4f}")

    if len(oofs) > 1:
        w, ll = blend_logloss_weights(oofs, y)
        print("\nblend weights:", {n: round(float(x), 3) for n, x in zip(names, w)},
              f"logloss={ll:.4f}")
        mix = sum(x * p for x, p in zip(w, oofs))
        mix /= mix.sum(1, keepdims=True)
    else:
        w = np.ones(1)
        mix = oofs[0] / oofs[0].sum(1, keepdims=True)

    print(f"blend BA={balanced_accuracy_score(y, mix.argmax(1)):.4f} "
          f"blend BA+assign={balanced_accuracy_score(y, assign_groups(mix, groups)):.4f}")

    # in-sample multiplier tuning (reported for reference, nested below)
    mw, mba = tune_multipliers(mix, y, groups=None, passes=3)
    print(f"\nmultipliers (no assign): in-sample BA={mba:.4f} w_range=({mw.min():.2f},{mw.max():.2f})")
    mwa, mbaa = tune_multipliers(mix, y, groups=groups, passes=3)
    print(f"multipliers (assign):    in-sample BA={mbaa:.4f} w_range=({mwa.min():.2f},{mwa.max():.2f})")

    # nested CV estimate: fit multipliers on 4 folds, score held-out fold
    nested = {}
    if not args.no_nested:
        def local_groups(idx):
            pos = {g: i for i, g in enumerate(idx)}
            out = []
            for g in groups:
                s = np.intersect1d(g, idx)
                if len(s):
                    out.append(np.array([pos[x] for x in s]))
            return out

        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        folds = list(splitter.split(np.arange(len(y)), y, prompt_ids))
        for mode, use_groups in [("plain", False), ("assign", True)]:
            fold_scores = []
            for itr, iva in folds:
                tr_groups = local_groups(itr) if use_groups else None
                w_f, _ = tune_multipliers(mix[itr], y[itr], tr_groups, passes=3)
                p_va = np.exp(np.log(np.clip(mix[iva], 1e-12, 1)) + np.log(w_f))
                if use_groups:
                    pred = assign_groups(p_va, local_groups(iva))
                else:
                    pred = p_va.argmax(1)
                fold_scores.append(balanced_accuracy_score(y[iva], pred))
            nested[mode] = {"mean": float(np.mean(fold_scores)),
                            "folds": [float(x) for x in fold_scores]}
            print(f"nested {mode}: {np.mean(fold_scores):.4f} {np.round(fold_scores,4).tolist()}")

    baseline = {"plain": balanced_accuracy_score(y, mix.argmax(1)),
                "assign": balanced_accuracy_score(y, assign_groups(mix, groups))}
    params = {
        "classes": classes.tolist(),
        "oof_paths": args.oof,
        "blend_weights": {n: float(x) for n, x in zip(names, w)},
        "multipliers_plain": mw.tolist(),
        "multipliers_assign": mwa.tolist(),
        "oof_ba": baseline,
        "nested_cv": nested,
    }
    with open(args.out, "w") as f:
        json.dump(params, f, indent=2)
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
