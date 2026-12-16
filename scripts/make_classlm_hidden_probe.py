"""Build the class-LM hidden-state probe notebook (P8).

Uses the existing Qwen3-4B-Base + class-LM LoRA adapter to extract pooled
hidden states for the 600 official GPT-5.x train texts under the four tags,
then evaluates prompt-grouped 4-way CV against the lp-feature baseline
(0.685 / 0.690).
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
REF = os.path.join(ROOT, "0-735-ember-glm-classlm-tiebreak-lora24-cl525.ipynb")
DST = os.path.join(ROOT, "notebooks", "classlm_hidden_probe.ipynb")

ref = json.load(open(REF))
clm_src = "".join(ref["cells"][60]["source"])  # %%writefile clm_member.py

CELL0 = """# P8: GPT-5.x class-LM hidden-state probe.
# Inputs: competition data + sanpier/ntl-classlm-gpt4 + Qwen3-4B-Base model.
# Settings: GPU T4 x2, Internet Off. Writes only to /kaggle/working.
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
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
print({k: H.get(k) for k in ("format", "classes", "prefix", "max_text_tokens", "arm", "lora_scale", "lora_modules")})
assert H["classes"] == G, H["classes"]
assert os.path.isfile(os.path.join(ASSETS, "ntl_classlm_adapter.safetensors"))

cfgs = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if "/qwen-3/" in c.lower() and "/4b-base/" in c.lower()]
assert cfgs, "Qwen3-4B-Base config.json not found: attach qwen-lm/qwen-3/Transformers/4b-base/1"
BASE = os.path.dirname(cfgs[0])
print("BASE", BASE)

gpt_rows = train[train.model.isin(G)].reset_index(drop=True)
print("gpt rows", gpt_rows.shape, gpt_rows.model.value_counts().to_dict())
"""

CELL_HIDDEN = """# Extract pooled hidden states for 600 texts x 4 tags with the class-LM adapter.
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/kaggle/working")
import clm_member as CLM

assert CLM.sha256(os.path.join(ASSETS, "ntl_classlm_adapter.safetensors")) == H["adapter_sha256"]
assert H["format"] == "ntl-classlm-head-1" and H["prefix"] == "Model: {c}\\n"
MAXT = int(H["max_text_tokens"])
prefix_ids = H["prefix_ids"]
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
pad = tok.pad_token_id or 0
assert [tok(H["prefix"].format(c=c), add_special_tokens=False).input_ids for c in G] == prefix_ids

text_ids = [tok(str(t), add_special_tokens=False).input_ids[:MAXT] for t in gpt_rows.text.tolist()]
ids = gpt_rows.id.astype(str).to_numpy()
y = gpt_rows.model.map({c: i for i, c in enumerate(G)}).to_numpy()
groups = gpt_rows.prompt_id.astype(str).to_numpy()

device = "cuda:0"
assert torch.cuda.is_available(), "GPU required: Accelerator -> GPU T4 x2"
t0 = time.time()
model = CLM.load_model(BASE, torch.float16, device)
n_lora = CLM.merge_lora(model, os.path.join(ASSETS, "ntl_classlm_adapter.safetensors"), H["lora_scale"])
assert n_lora == H["lora_modules"], (n_lora, H["lora_modules"])
print("model loaded + lora merged in %.0fs" % (time.time() - t0), flush=True)

hid = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
n = len(text_ids)
mean_h = np.zeros((n, 4, hid), dtype=np.float32)
last_h = np.zeros((n, 4, hid), dtype=np.float32)
final_h = np.zeros((n, 4, hid), dtype=np.float32)

items = [(i, c) for i in range(n) for c in range(4)]
items.sort(key=lambda ic: -(len(prefix_ids[ic[1]]) + len(text_ids[ic[0]])))
BS = 8
done = 0
with torch.no_grad():
    for b0 in range(0, len(items), BS):
        jb = items[b0:b0 + BS]
        maxlen = max(len(prefix_ids[c]) + len(text_ids[i]) for i, c in jb)
        x = np.full((len(jb), maxlen), pad, dtype=np.int64)
        att = np.zeros((len(jb), maxlen), dtype=np.int64)
        for r, (i, c) in enumerate(jb):
            seq = prefix_ids[c] + text_ids[i]
            x[r, :len(seq)] = seq
            att[r, :len(seq)] = 1
        xt = torch.from_numpy(x).to(device)
        at = torch.from_numpy(att).to(device)
        hs = model.model(input_ids=xt, attention_mask=at, use_cache=False).last_hidden_state
        hs = hs.float().cpu().numpy()
        for r, (i, c) in enumerate(jb):
            h = len(prefix_ids[c])
            T = len(text_ids[i])
            if T == 0:
                continue
            hm = hs[r, h - 1:h - 1 + T]      # hidden states that predict each text token
            mean_h[i, c] = hm.mean(0)
            last_h[i, c] = hm[-1]
            final_h[i, c] = hs[r, h + T - 1]  # after the last text token
        done += len(jb)
        if done % 400 == 0:
            print("hidden %d/%d in %.0fs" % (done, len(items), time.time() - t0), flush=True)

del model
torch.cuda.empty_cache()
np.savez_compressed("/kaggle/working/clm_hidden_pools.npz",
                    mean=mean_h, last=last_h, final=final_h,
                    ids=ids, labels=y, groups=groups)
print("saved /kaggle/working/clm_hidden_pools.npz in %.1f min" % ((time.time() - t0) / 60))
print("shapes", mean_h.shape, last_h.shape, final_h.shape)
"""

CELL_PROBE = """# Prompt-grouped CV on hidden-state features.
z = np.load("/kaggle/working/clm_hidden_pools.npz", allow_pickle=True)
ids = z["ids"].astype(str)
y = z["labels"].astype(int)
groups = z["groups"].astype(str)
pools = {"mean": z["mean"].astype(np.float64),
         "last": z["last"].astype(np.float64),
         "final": z["final"].astype(np.float64)}


def cv_eval(X, y, groups, model_fn, n_splits=5):
    oof = np.zeros((len(y), 4))
    gkf = GroupKFold(n_splits=n_splits)
    for itr, iva in gkf.split(X, y, groups):
        m = model_fn()
        m.fit(X[itr], y[itr])
        oof[iva] = m.predict_proba(X[iva])
    return (accuracy_score(y, oof.argmax(1)),
            balanced_accuracy_score(y, oof.argmax(1)), oof)


results = []
for pname, arr in pools.items():
    n = arr.shape[0]
    Xc = arr.reshape(n, -1)                                   # 4 tags concat
    Xd = (arr - arr.mean(1, keepdims=True)).reshape(n, -1)    # tag differences
    for tag, X in [("concat", Xc), ("diff", Xd)]:
        for k in [64, 128, 256]:
            for C in [0.03, 0.1, 0.3]:
                acc, ba, _ = cv_eval(
                    X, y, groups,
                    lambda k=k, C=C: make_pipeline(
                        StandardScaler(),
                        PCA(n_components=k, random_state=0),
                        LogisticRegression(C=C, max_iter=5000)))
                results.append((ba, acc, pname, tag, k, C))
                print(f"hidden {pname:5s} {tag:6s} k={k:<3} C={C:<4} OOF acc={acc:.4f} ba={ba:.4f}")

results.sort(reverse=True)
print("\\nTOP 10:")
for r in results[:10]:
    print("  ba=%.4f acc=%.4f pool=%s tag=%s k=%d C=%s" % r)
print("reference lp-feature baselines: 54-feature LR 0.685, v2 LR 0.690")
"""

CELL_SAVE = """# Save the best hidden-state pipeline only if it clearly beats the lp baseline.
best = results[0]
print("best hidden:", best)
if best[0] > 0.695:
    ba, acc, pname, tag, k, C = best
    n = pools[pname].shape[0]
    X = pools[pname].reshape(n, -1) if tag == "concat" else (
        pools[pname] - pools[pname].mean(1, keepdims=True)).reshape(n, -1)
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=0),
                         LogisticRegression(C=C, max_iter=5000))
    pipe.fit(X, y)
    import joblib
    joblib.dump(pipe, "/kaggle/working/hidden_probe_best.joblib")
    cfg = {"pool": pname, "tag": tag, "pca": int(k), "C": float(C),
           "oof_ba": float(ba), "oof_acc": float(acc),
           "hidden": int(pools[pname].shape[2]), "classes": G}
    json.dump(cfg, open("/kaggle/working/hidden_probe_best.json", "w"), indent=1)
    print("saved hidden_probe_best.joblib/json")
else:
    print("hidden states do not beat 0.695; 4B class-LM hidden signal is saturated")
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = []
for text in (CELL0, clm_src, CELL_HIDDEN, CELL_PROBE, CELL_SAVE):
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
