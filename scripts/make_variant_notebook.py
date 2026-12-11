"""Create a tiny offline notebook that reuses a full run's saved track probs.

Artifacts written by the full pipeline:
  test_ids.npy, test_mix.npy, test_clusters.npy, classes.json,
  oof_tracks.npz, test_tracks.npz, y.npy, prompt_labels.npy, metrics.json

Attach that output as a Kaggle Dataset here and flip config flags to test
variants (assignment on/off, drop cluster-mean tracks) in about a minute.
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
DST = os.path.join(ROOT, "notebooks", "submit_variant.ipynb")

CELL1 = """# Fast variant submitter — OOF / visible-sample inspection only.
#
# IMPORTANT: a normal version run only sees the VISIBLE test sample (1-3 rows).
# Its saved test_tracks.npy / test_ids.npy therefore have 1-3 rows, not the
# hidden ~4000. Kaggle does not expose the hidden scoring rerun's artifacts.
# Do NOT submit this notebook for hidden-test scoring: it will write a 3-row
# submission and be rejected. Use it to inspect OOF blend weights, then run the
# FULL pipeline with the desired flag for hidden-test A/B.
#
# 1. Run the full pipeline once (name_that_llm_offline.ipynb).
# 2. From that version's Output (/kaggle/working), create a Kaggle Dataset.
# 3. Open this notebook, + Add Input -> attach that artifacts dataset.
# 4. Inspect OOF weights / visible-sample predictions. For hidden-test A/B,
#    rerun the full pipeline with USE_ASSIGNMENT / EXCLUDE flags.
#
# Diagnostics:
# - USE_ASSIGNMENT=False vs True isolates whether the hidden test is actually
#   prompt-grouped. If False scores higher, turn assignment off.
# - EXCLUDE_TRACKS=("resid_svd","deberta_emb") drops models that rely on test
#   cluster means. Try this if the test is not prompt-grouped.

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.metrics import balanced_accuracy_score, log_loss

USE_ASSIGNMENT = False
EXCLUDE_TRACKS = ()  # e.g. ("resid_svd", "deberta_emb")
MIN_CLUSTER = 2
MAX_CLUSTER = 18
"""

CELL2 = """def find_artifact(name):
    for root, _, files in os.walk("/kaggle/input"):
        if name in files:
            return os.path.join(root, name)
    raise FileNotFoundError(
        name + " not found under /kaggle/input. Attach the artifacts dataset "
        "created from the full run's /kaggle/working output."
    )


def assign_unique(probs, labels, min_size=MIN_CLUSTER, max_size=MAX_CLUSTER):
    pred = probs.argmax(1).copy()
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if min_size <= len(idx) <= max_size:
            r, col = linear_sum_assignment(-logp[idx])
            pred[idx[r]] = col
    return pred


ids = np.load(find_artifact("test_ids.npy"), allow_pickle=True)
clusters = np.load(find_artifact("test_clusters.npy"))
classes = np.array(json.load(open(find_artifact("classes.json"))))
y = np.load(find_artifact("y.npy"))
prompt_labels = np.load(find_artifact("prompt_labels.npy"))
oof = dict(np.load(find_artifact("oof_tracks.npz")))
test = dict(np.load(find_artifact("test_tracks.npz")))

names = [n for n in oof if n in test and n not in EXCLUDE_TRACKS]
assert names, "all tracks excluded"
print("tracks:", names)
print("excluded:", [n for n in oof if n not in names])

P = np.stack([np.clip(oof[n], 1e-9, 1.0) for n in names], 0)
T = np.stack([np.clip(test[n], 1e-9, 1.0) for n in names], 0)
k = P.shape[2]

if len(names) == 1:
    w = np.ones(1)
    mix = P[0] / P[0].sum(1, keepdims=True)
else:
    def obj(z):
        ww = np.exp(z - z.max())
        ww /= ww.sum()
        mm = np.tensordot(ww, P, axes=1)
        mm /= mm.sum(1, keepdims=True)
        return log_loss(y, mm, labels=np.arange(k))

    best = None
    for init in [np.zeros(len(names)), np.ones(len(names)) * 0.3]:
        r = minimize(obj, init, method="Powell", options={"maxiter": 2000, "xtol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    mix = np.tensordot(w, P, axes=1)
    mix /= mix.sum(1, keepdims=True)

print("weights:", {n: round(float(x), 3) for n, x in zip(names, w)})
print("OOF argmax BA:", round(balanced_accuracy_score(y, mix.argmax(1)), 4))
print("OOF assign BA:", round(balanced_accuracy_score(
    y, assign_unique(mix, prompt_labels)), 4))

test_mix = np.tensordot(w, T, axes=1)
test_mix /= test_mix.sum(1, keepdims=True)
pred = assign_unique(test_mix, clusters) if USE_ASSIGNMENT else test_mix.argmax(1)
submission = pd.DataFrame({"id": ids, "model": classes[pred]})
assert len(submission) == len(ids)
assert submission["id"].is_unique
assert submission["model"].isin(classes).all()
assert submission[["id", "model"]].notna().all().all()
submission.to_parquet("submission.parquet", index=False)
pd.DataFrame({"id": ids, "model": classes[test_mix.argmax(1)]}).to_parquet(
    "submission_argmax.parquet", index=False)
print("assignment:", USE_ASSIGNMENT, "rows:", len(submission))
print(submission["model"].value_counts().to_string())
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = [
    {"cell_type": "code", "execution_count": None, "metadata": {},
     "outputs": [], "source": source(CELL1)},
    {"cell_type": "code", "execution_count": None, "metadata": {},
     "outputs": [], "source": source(CELL2)},
]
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
