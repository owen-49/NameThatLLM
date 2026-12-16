"""Build a cl5-only inference notebook from the public cl5 assets.

Inputs (attach on Kaggle):
- competition data
- aikhmelnytskyy/name-that-llm-merged-part-01 (ntl_cl_weights + ntl_bases)

The notebook writes cl1_load.py / cl5_infer_worker.py from the public reference,
runs train OOF + test for m01/m02/m04/m05, prints OOF BA, and writes
submission.parquet.
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
REF = os.path.join(ROOT, "0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb")
DST = os.path.join(ROOT, "notebooks", "name_that_llm_cl5_infer.ipynb")

ref = json.load(open(REF))
cell_load = "".join(ref["cells"][8]["source"])   # %%writefile cl1_load.py
cell_worker = "".join(ref["cells"][9]["source"])  # %%writefile cl5_infer_worker.py

CELL0 = """# cl5-only inference for Name That LLM.
#
# Attach on Kaggle:
#   - competition data (train.csv / test.csv)
#   - aikhmelnytskyy/name-that-llm-merged-part-01  (ntl_cl_weights + ntl_bases)
# Settings: GPU T4 x2 (one GPU is enough), Internet Off.
#
# It writes cl1_load.py / cl5_infer_worker.py from the public 0.730 reference,
# runs train OOF + test for m01/m02/m04/m05, prints OOF BA, writes submission.

import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

import torch

assert torch.cuda.is_available(), "GPU required: Settings -> Accelerator -> GPU T4 x2"


def find_comp():
    for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"):
        if os.path.isfile(os.path.join(p, "train.csv")) and os.path.isfile(os.path.join(p, "test.csv")):
            return p
    for h in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        d = os.path.dirname(h)
        if os.path.isfile(os.path.join(d, "test.csv")):
            return d
    raise FileNotFoundError("competition train.csv/test.csv not found")


DATA = find_comp()
train = pd.read_csv(os.path.join(DATA, "train.csv"), dtype={"id": str})
test = pd.read_csv(os.path.join(DATA, "test.csv"), dtype={"id": str})
CLASSES = sorted(train.model.unique())
print("DATA", DATA, "train", train.shape, "test", test.shape, "classes", len(CLASSES))

_WS = re.compile(r"[\\s\\u00a0\\u200b\\u200c\\u200d\\u2060\\ufeff]+")


def clean(t):
    return _WS.sub(" ", str(t)).strip()
"""

CELL3 = """# Locate the cl5 assets under /kaggle/input.
hits = sorted(glob.glob("/kaggle/input/**/ntl_cl_weights/m01/info.json", recursive=True))
if not hits:
    raise FileNotFoundError(
        "ntl_cl_weights/m01/info.json not found. Attach "
        "aikhmelnytskyy/name-that-llm-merged-part-01 via Add Input -> Datasets."
    )
WROOT = os.path.dirname(os.path.dirname(hits[0]))   # .../ntl_cl_weights
ROOT = os.path.dirname(WROOT)                       # .../name-that-llm-merged-part-01
BROOT = os.path.join(ROOT, "ntl_bases")
print("ROOT", ROOT)
print("WROOT", WROOT)
print("BROOT", BROOT)

CL5_USE = ["m01", "m02", "m04", "m05"]
FOLDS = ["f0", "f1", "f2", "f3", "f4"]
MODELS = {}
for code in CL5_USE:
    wdir = os.path.join(WROOT, code)
    bdir = os.path.join(BROOT, code)
    if not os.path.isdir(wdir):
        raise FileNotFoundError(wdir)
    if not os.path.isdir(bdir):
        raise FileNotFoundError(bdir)
    info = json.load(open(os.path.join(wdir, "info.json")))
    bi = json.load(open(os.path.join(bdir, "base_info.json")))
    for k in ("START", "END", "D", "PAD"):
        assert int(info[k]) == int(bi[k]), (code, k, info[k], bi[k])
    assert list(info["classes"]) == CLASSES, (code, "class order differs")
    ck = {f: os.path.join(wdir, info["fold_ckpts"][f]) for f in FOLDS}
    assert all(os.path.exists(p) for p in ck.values()), (code, "fold checkpoint missing")
    bfiles = sorted(os.listdir(bdir))
    if not any(f.endswith((".safetensors", ".bin")) for f in bfiles):
        raise FileNotFoundError(f"{code}: no base weights in {bdir}: {bfiles[:12]}")
    if not any(f in bfiles for f in ("tokenizer.json", "tokenizer.model", "spm.model",
                                     "vocab.json", "merges.txt")):
        print("WARNING:", code, "no tokenizer file in", bdir, "- trying anyway")
    MODELS[code] = dict(
        BASE=bdir,
        START=int(info["START"]),
        END=int(info["END"]),
        D=int(info["D"]),
        PAD=int(info["PAD"]),
        NC=len(CLASSES),
        MAXTOK=int(info["MAXTOK"]),
        FOLD_CKPTS=ck,
        NAME=bi.get("name", code),
    )
    print(code, MODELS[code]["NAME"], "layers", info["START"], info["END"],
          "maxlen", info["MAXTOK"], "base files", bfiles[:8])

WORK = "/kaggle/temp/cl5"
os.makedirs(WORK, exist_ok=True)

y = train.model.map({c: i for i, c in enumerate(CLASSES)}).values
fold_of = np.zeros(len(train), dtype=int)
for k, (_, b) in enumerate(GroupKFold(5).split(np.arange(len(train)), y, train.prompt_id)):
    fold_of[b] = k

jobs = {
    "train": dict(texts=[clean(t) for t in train.text.fillna("")],
                  folds=[[FOLDS[fold_of[i]]] for i in range(len(train))]),
    "test": dict(texts=[clean(t) for t in test.text.fillna("")],
                 folds=[FOLDS] * len(test)),
}
cfg = dict(HERE="/kaggle/working", WORK=WORK, MODELS=MODELS, JOBS=jobs,
           FOLDS=FOLDS, BS=32, CHUNK=256, AMP=True, CPU=False, FEATS=False)
cfg_path = os.path.join(WORK, "cfg.json")
with open(cfg_path, "w") as f:
    json.dump(cfg, f)

print("cfg written", cfg_path)
print("running cl5 worker on GPU 0 ...")
t0 = time.time()
subprocess.run(
    [sys.executable, "-u", "cl5_infer_worker.py", cfg_path, "0", ",".join(CL5_USE)],
    cwd="/kaggle/working",
    env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false"),
    check=True,
)
print("worker done in %.1f min" % ((time.time() - t0) / 60))
"""

CELL4 = """# Parse cl5 outputs, print OOF BA, write submission.
def lsm(G):
    G = G - G.max(-1, keepdims=True)
    return G - np.log(np.exp(G).sum(-1, keepdims=True))


y = train.model.map({c: i for i, c in enumerate(CLASSES)}).values
oof_logp = np.zeros((len(train), len(CLASSES)), dtype=np.float64)
test_logp = np.zeros((len(test), len(CLASSES)), dtype=np.float64)
n_models = 0
for code in CL5_USE:
    path = os.path.join(WORK, "res_%s.npz" % code)
    if not os.path.exists(path):
        print("MISSING", path)
        continue
    z = np.load(path)
    if "train" in z.files:
        Gt = z["train"].astype(np.float64)   # (5, n_train, 18), one finite fold per row
        oof_logp += np.nanmean(Gt, axis=0)
    G = z["test"].astype(np.float64)         # (5, n_test, 18)
    test_logp += lsm(G.mean(0))
    n_models += 1
assert n_models > 0, "no cl5 result files"
oof_logp /= n_models
test_logp /= n_models

HOUSES = [
    ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
     "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
    ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
     "kimi-k3", "qwen3.8-max"],
]
H = [[CLASSES.index(c) for c in h] for h in HOUSES]


def decide(G):
    pred = G.argmax(1).copy()
    pg = np.exp(G - G.max(1, keepdims=True))
    hp = np.stack([pg[:, ix].sum(1) for ix in H], 1).argmax(1)
    for h, ix in enumerate(H):
        r = hp == h
        ix = np.array(ix)
        if r.any():
            pred[r] = ix[G[r][:, ix].argmax(1)]
    return pred


print("cl5 OOF argmax BA", round(balanced_accuracy_score(y, oof_logp.argmax(1)), 4))
print("cl5 OOF house BA ", round(balanced_accuracy_score(y, decide(oof_logp)), 4))

# Save probabilities for later blending / stacking.
np.save("/kaggle/working/cl5_oof_logp.npy", oof_logp)
np.save("/kaggle/working/cl5_test_logp.npy", test_logp)
np.save("/kaggle/working/cl5_test_ids.npy", test.id.astype(str).to_numpy())
with open("/kaggle/working/cl5_classes.json", "w") as f:
    json.dump(CLASSES, f)

pred = decide(test_logp)
submission = pd.DataFrame({"id": test.id.astype(str),
                           "model": [CLASSES[i] for i in pred]})
assert len(submission) == len(test) and submission.id.is_unique
assert submission.model.isin(CLASSES).all()
submission.to_parquet("/kaggle/working/submission.parquet", index=False)
print(submission.head())
print(submission.model.value_counts().to_string())
print("wrote /kaggle/working/submission.parquet")
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = []
for text in (CELL0, cell_load, cell_worker, CELL3, CELL4):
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
