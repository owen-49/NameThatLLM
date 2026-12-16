"""Build the P1 class-LM head/feature probe notebook.

Inputs on Kaggle:
- competition data (train.csv / test.csv)
- sanpier/ntl-classlm-gpt4 (ntl_classlm_head.json, adapter, reference json)
- qwen-lm/qwen-3/Transformers/4b-base/1 (Qwen3-4B-Base)

It extracts per-token tag log-probs for the 600 official GPT-5.x train texts
using the existing adapter, reproduces the 54-feature LR baseline with
prompt-grouped CV, and tests richer features/heads. Nothing is submitted.
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
REF = os.path.join(ROOT, "0-735-ember-glm-classlm-tiebreak-lora24-cl525.ipynb")
DST = os.path.join(ROOT, "notebooks", "classlm_head_probe.ipynb")

ref = json.load(open(REF))
clm_src = "".join(ref["cells"][60]["source"])  # %%writefile clm_member.py

CELL0 = """# P1: GPT-5.x class-LM head/feature probe.
# Inputs: competition data + sanpier/ntl-classlm-gpt4 + Qwen3-4B-Base model.
# Settings: GPU T4 x2, Internet Off. Writes only to /kaggle/working.
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

G = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]


def find_comp():
    for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"):
        if os.path.isfile(os.path.join(p, "train.csv")) and os.path.isfile(os.path.join(p, "test.csv")):
            return p
    for h in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        d = os.path.dirname(h)
        if os.path.isfile(os.path.join(d, "test.csv")):
            return d
    raise FileNotFoundError("competition data not found")


DATA = find_comp()
train = pd.read_csv(os.path.join(DATA, "train.csv"), dtype={"id": str})
print("DATA", DATA, "train", train.shape)

heads = sorted(glob.glob("/kaggle/input/**/ntl_classlm_head.json", recursive=True))
assert heads, "ntl_classlm_head.json not found: attach sanpier/ntl-classlm-gpt4"
ASSETS = os.path.dirname(heads[0])
H = json.load(open(heads[0]))
print("ASSETS", ASSETS)
print("head keys", list(H.keys()))
print({k: H.get(k) for k in ("format", "classes", "prefix", "max_text_tokens", "arm", "lora_scale", "lora_modules")})
assert H["classes"] == G, H["classes"]
assert os.path.isfile(os.path.join(ASSETS, "ntl_classlm_adapter.safetensors"))
assert os.path.isfile(os.path.join(ASSETS, "ntl_classlm_reference.json"))

cfgs = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if "/qwen-3/" in c.lower() and "/4b-base/" in c.lower()]
assert cfgs, "Qwen3-4B-Base config.json not found: attach qwen-lm/qwen-3/Transformers/4b-base/1"
BASE = os.path.dirname(cfgs[0])
print("BASE", BASE)

gpt_rows = train[train.model.isin(G)].reset_index(drop=True)
print("gpt rows", gpt_rows.shape, gpt_rows.model.value_counts().to_dict())
gpt_rows[["id", "text"]].to_csv("/kaggle/working/gpt4_train_texts.csv", index=False)
print("wrote /kaggle/working/gpt4_train_texts.csv")
"""

CELL2 = """# Run the validated class-LM member on the 600 official GPT-5.x train texts.
OUT = "/kaggle/working/clm_gpt4_train.npz"
cmd = [sys.executable, "-u", "clm_member.py",
       "--base", BASE, "--assets", ASSETS,
       "--train_csv", os.path.join(DATA, "train.csv"),
       "--texts", "/kaggle/working/gpt4_train_texts.csv",
       "--out", OUT, "--save_lp", "--bs", "8", "--device", "cuda:0", "--dtype", "fp16"]
print("running:", " ".join(cmd))
t0 = time.time()
r = subprocess.run(cmd, cwd="/kaggle/working", capture_output=True, text=True)
print(r.stdout[-4000:])
print(r.stderr[-2000:])
if r.returncode != 0:
    print("retry with --no_ref (reference check failed / version drift)")
    r = subprocess.run(cmd + ["--no_ref"], cwd="/kaggle/working", capture_output=True, text=True)
    print(r.stdout[-4000:])
    print(r.stderr[-2000:])
assert r.returncode == 0, "clm_member failed"
print("done in %.1f min" % ((time.time() - t0) / 60))
"""

CELL3 = """# Load per-token log-probs and reproduce the 54-feature baseline.
sys.path.insert(0, "/kaggle/working")
import clm_member as CLM

z = np.load(OUT, allow_pickle=False)
ids = z["ids"].astype(str)
ok = z["ok"].astype(bool)
feats54 = z["feats"].astype(np.float64)
p_stored = z["p"].astype(np.float64)
off = z["off"].astype(int)
lp_all = z["lp"]
print("npz ids", ids.shape, "ok", int(ok.sum()), "feats", feats54.shape, "lp", lp_all.shape)
assert ok.all(), "some rows not ok"

tr = train.set_index("id").loc[ids]
y = tr["model"].map({c: i for i, c in enumerate(G)}).to_numpy()
groups = tr["prompt_id"].to_numpy()
lps = [lp_all[:, off[i]:off[i + 1]].astype(np.float64) for i in range(len(ids))]
lens = np.array([x.shape[1] for x in lps])
print("label counts", np.bincount(y), "groups", len(np.unique(groups)),
      "len min/med/max", int(lens.min()), int(np.median(lens)), int(lens.max()))
print("stored head in-sample acc", round(accuracy_score(y, p_stored.argmax(1)), 4))


def cv_eval(X, y, groups, model_fn, n_splits=5):
    oof = np.zeros((len(y), 4))
    gkf = GroupKFold(n_splits=n_splits)
    for itr, iva in gkf.split(X, y, groups):
        m = model_fn()
        m.fit(X[itr], y[itr])
        oof[iva] = m.predict_proba(X[iva])
    return (accuracy_score(y, oof.argmax(1)),
            balanced_accuracy_score(y, oof.argmax(1)), oof)


base_results = []
for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    acc, ba, _ = cv_eval(feats54, y, groups,
                         lambda C=C: make_pipeline(StandardScaler(),
                                                   LogisticRegression(C=C, max_iter=5000)))
    base_results.append((acc, ba, C))
    print(f"feats54 LR C={C:<5} OOF acc={acc:.4f} ba={ba:.4f}")
print("note: 0.735 class-LM head offline 4-way reference = 0.672")
"""

CELL4 = """# Richer tag-difference features and stronger heads.
def feats_v2(lp):
    lp = np.asarray(lp, dtype=np.float64)
    T = lp.shape[1]
    base = np.asarray(CLM.feats(lp), dtype=np.float64)
    D = lp - lp.mean(0, keepdims=True)
    P = np.exp(lp - lp.max(0, keepdims=True))
    P /= P.sum(0, keepdims=True)
    ent = -(P * np.log(P + 1e-12)).sum(0)
    srt = np.sort(D, axis=0)
    margin = srt[-1] - srt[-2]
    best = D.argmax(0)

    out = []

    def add(x):
        out.extend(np.asarray(x, dtype=np.float64).ravel().tolist())

    for a in (ent, margin, P.max(0)):
        add([a.mean(), a.std(), np.percentile(a, 5), np.percentile(a, 10),
             np.percentile(a, 25), np.percentile(a, 50), np.percentile(a, 75),
             np.percentile(a, 90), np.percentile(a, 95), a.min(), a.max()])
    for c in range(4):
        d = D[c]
        add([np.percentile(d, 1), np.percentile(d, 5), np.percentile(d, 95),
             np.percentile(d, 99), d.max(), d.min(),
             np.mean(np.maximum(d, 0)), np.mean(np.minimum(d, 0)),
             np.mean(d > 0), np.mean(d < -0.5), np.mean(d > 0.5)])
        b = (best == c).astype(int)
        runs, cur = [], 0
        for v in b:
            if v:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        add([np.mean(runs) if runs else 0.0, np.max(runs) if runs else 0,
             len(runs) / T, b.mean()])
        add([d[:8].mean(), d[-8:].mean(), d[0], d[-1],
             np.average(d, weights=np.linspace(1.0, 0.0, T))])
        h = T // 2
        add([d[:h].mean(), d[h:].mean()])
    for a in range(4):
        for b in range(a + 1, 4):
            e = lp[a] - lp[b]
            add([e.mean(), e.std(), np.percentile(e, 10), np.percentile(e, 25),
                 np.percentile(e, 50), np.percentile(e, 75), np.percentile(e, 90),
                 e.min(), e.max(), np.mean(e > 0)])
    return base.tolist() + out


X2 = np.array([feats_v2(lp) for lp in lps], dtype=np.float64)
print("X2", X2.shape, "finite", bool(np.isfinite(X2).all()))

v2_results = []
for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    acc, ba, _ = cv_eval(X2, y, groups,
                         lambda C=C: make_pipeline(StandardScaler(),
                                                   LogisticRegression(C=C, max_iter=5000)))
    v2_results.append((acc, ba, C))
    print(f"feats_v2 LR C={C:<5} OOF acc={acc:.4f} ba={ba:.4f}")

try:
    import lightgbm as lgb
    for name, X in [("feats54", feats54), ("feats_v2", X2)]:
        acc, ba, _ = cv_eval(
            X, y, groups,
            lambda: lgb.LGBMClassifier(objective="multiclass", num_class=4,
                                       n_estimators=200, learning_rate=0.03,
                                       num_leaves=7, min_child_samples=20,
                                       subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.7, reg_lambda=1.0,
                                       random_state=42, verbosity=-1))
        print(f"{name} LGBM OOF acc={acc:.4f} ba={ba:.4f}")
except Exception as e:
    print("lightgbm unavailable/failed:", repr(e))

from sklearn.neural_network import MLPClassifier
for name, X in [("feats54", feats54), ("feats_v2", X2)]:
    acc, ba, _ = cv_eval(X, y, groups,
                         lambda: make_pipeline(StandardScaler(),
                                               MLPClassifier(hidden_layer_sizes=(32,),
                                                             alpha=1.0, max_iter=1500,
                                                             random_state=0)))
    print(f"{name} MLP OOF acc={acc:.4f} ba={ba:.4f}")
"""

CELL5 = """# Save the best v2 LR head (if it clearly beats the 54-feature baseline).
best_base = max(base_results, key=lambda t: t[1])
best_v2 = max(v2_results, key=lambda t: t[1])
print("best feats54 LR", best_base, "best feats_v2 LR", best_v2)

if best_v2[1] > best_base[1] + 0.005:
    C = best_v2[2]
    scaler = StandardScaler().fit(X2)
    lr = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(X2), y)
    head2 = dict(H)
    head2["mean"] = scaler.mean_.tolist()
    head2["scale"] = scaler.scale_.tolist()
    head2["coef"] = lr.coef_.tolist()
    head2["intercept"] = lr.intercept_.tolist()
    head2["feat_spec"] = "v2"
    head2["n_features"] = int(X2.shape[1])
    head2["best_C"] = float(C)
    with open("/kaggle/working/head_v2.json", "w") as f:
        json.dump(head2, f)
    np.save("/kaggle/working/classlm_v2_train_feats.npy", X2)
    print("saved /kaggle/working/head_v2.json (needs clm_member.feats -> feats_v2 for A/B)")
else:
    print("v2 does not beat feats54 by >0.005 OOF; no head saved")

# Save OOF probabilities for the best v2 LR for later analysis.
C = best_v2[2]
acc, ba, oof = cv_eval(X2, y, groups,
                       lambda: make_pipeline(StandardScaler(),
                                             LogisticRegression(C=C, max_iter=5000)))
np.save("/kaggle/working/classlm_v2_oof.npy", oof)
np.save("/kaggle/working/classlm_gpt4_ids.npy", ids)
print("saved OOF; acc=%.4f ba=%.4f" % (acc, ba))
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = []
for text in (CELL0, clm_src, CELL2, CELL3, CELL4, CELL5):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": source(text)})

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(DST, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", DST, "cells:", len(cells))
