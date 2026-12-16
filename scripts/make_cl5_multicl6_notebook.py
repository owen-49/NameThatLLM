"""Build a cl5 + multi-cl6 (llama32_3b/olmo2_7b/gemma3_4b) notebook.

Starts from the validated cl5+cl6 notebook (cl5 runs first and writes a
cl5-only fallback submission), replaces the single-model cl6 driver with a
loop over three cl6 models, and replaces the blend with a capped 4-reader
blend.
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
BASE_NB = os.path.join(ROOT, "notebooks", "name_that_llm_cl5_cl6_infer.ipynb")
DST = os.path.join(ROOT, "notebooks", "name_that_llm_cl5_multicl6_infer.ipynb")

base = json.load(open(BASE_NB))

CELL_CL6 = """# cl6 multi-model test inference: llama32_3b, olmo2_7b, gemma3_4b.
# The cl5-only submission is already written; any model that fails is skipped.
cl6_ok = {}
oof6 = {}
test6 = {}
CL6_MODELS = ["llama32_3b", "olmo2_7b", "gemma3_4b"]
TOK_BUDGET = {"llama32_3b": 16384, "olmo2_7b": 4096, "gemma3_4b": 4096}

for MODEL6 in CL6_MODELS:
    try:
        import glob
        import json
        import os
        import subprocess
        import sys
        import time

        import numpy as np
        from sklearn.metrics import balanced_accuracy_score

        hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_weights/%s/info.json" % MODEL6,
                                 recursive=True))
        if not hits:
            print("skip", MODEL6, "weights missing")
            continue
        WDIR6 = os.path.dirname(hits[0])
        info6 = json.load(open(os.path.join(WDIR6, "info.json")))
        model = info6.get("MODEL") or MODEL6
        base_hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_base/%s" % model,
                                     recursive=True))
        if not base_hits:
            print("skip", model, "base missing")
            continue
        BASE6 = base_hits[0]
        tpu_hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_tpu/%s" % model,
                                    recursive=True))
        PART01 = os.path.dirname(os.path.dirname(tpu_hits[0])) if tpu_hits else None
        print("=== cl6", model, "wdir", WDIR6, "base", BASE6, "tpu", PART01)

        LOCAL_BASE = "/kaggle/working/cl6_base_%s" % model
        os.makedirs(LOCAL_BASE, exist_ok=True)
        for f in os.listdir(BASE6):
            src = os.path.join(BASE6, f)
            dst = os.path.join(LOCAL_BASE, f)
            if os.path.isfile(src) and not os.path.exists(dst):
                os.symlink(src, dst)
        have = set(os.listdir(LOCAL_BASE))
        if not (have & {"tokenizer.json", "tokenizer.model", "spm.model"}):
            fb = {"llama32_3b": "m01", "olmo2_7b": "m02"}.get(model)
            if fb:
                mfb = sorted(glob.glob("/kaggle/input/**/ntl_bases/%s" % fb,
                                       recursive=True))
                if mfb:
                    for f in os.listdir(mfb[0]):
                        if "token" in f or f in ("vocab.json", "merges.txt", "spm.model"):
                            src = os.path.join(mfb[0], f)
                            dst = os.path.join(LOCAL_BASE, f)
                            if os.path.isfile(src) and not os.path.exists(dst):
                                os.symlink(src, dst)
        print("cl6", model, "local base files", sorted(os.listdir(LOCAL_BASE))[:12])

        LOCAL_ROOT = "/kaggle/working/cl6_root_%s" % model
        os.makedirs(LOCAL_ROOT, exist_ok=True)
        link = os.path.join(LOCAL_ROOT, info6["BASE_DIR"])
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if not os.path.exists(link):
            os.symlink(LOCAL_BASE, link)

        WORK6 = "/kaggle/temp/cl6_%s" % model
        os.makedirs(WORK6, exist_ok=True)
        tb = TOK_BUDGET.get(model, 4096)
        subprocess.run(
            [sys.executable, "-u", "cl6_worker.py", "--mode", "test",
             "--wdir", WDIR6, "--root", LOCAL_ROOT, "--data", DATA,
             "--folds", "0,1,2,3,4", "--out", WORK6, "--tok_budget", str(tb),
             "--deadline", str(time.time() + 2400)],
            cwd="/kaggle/working",
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0",
                     TOKENIZERS_PARALLELISM="false"),
            check=True,
        )

        Gs = []
        for k in range(5):
            p = os.path.join(WORK6, "cl6_f%d.npz" % k)
            if not os.path.exists(p):
                continue
            z = np.load(p)
            assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist()
            Gs.append(z["plain"].astype(np.float64))
        if not Gs:
            raise RuntimeError("no cl6 folds written for " + model)
        test6[model] = lsm(np.mean(np.stack(Gs, 0), 0))
        print("cl6", model, "test folds used", len(Gs))

        if PART01:
            oof = np.full((len(train), len(CLASSES)), np.nan)
            for k in range(5):
                p = os.path.join(PART01, "ntl_cl6_tpu", model, "job_f%d.npz" % k)
                if not os.path.exists(p):
                    continue
                z = np.load(p)
                ev = z["ev"]
                G = z["s2_G"]
                G = G[-1] if G.ndim == 3 else G
                oof[ev] = G.astype(np.float64)
            if np.isfinite(oof).all(1).mean() > 0.99:
                oof6[model] = lsm(oof)
                print("cl6", model, "OOF BA",
                      round(balanced_accuracy_score(y, decide(oof6[model])), 4))
                np.save("/kaggle/working/cl6_%s_oof_logp.npy" % model, oof6[model])

        np.save("/kaggle/working/cl6_%s_test_logp.npy" % model, test6[model])
        cl6_ok[model] = True
        print("cl6", model, "OK")
    except Exception as e:
        print("cl6", MODEL6, "failed; skipped:", repr(e))
        cl6_ok[MODEL6] = False
"""

CELL_BLEND = """# Blend cl5 + available cl6 models over all subsets; cl5 has a floor weight.
import itertools

models = [m for m in oof6 if m in test6]
if models:
    ba5 = balanced_accuracy_score(y, decide(oof_logp))
    for m in models:
        print("cl6 OOF", m, round(balanced_accuracy_score(y, decide(oof6[m])), 4))
    grid = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    best = (-1.0, 1.0, ())
    for r in range(1, len(models) + 1):
        for subset in itertools.combinations(models, r):
            for w5 in grid:
                w6 = (1.0 - w5) / len(subset)
                G = w5 * oof_logp + sum(w6 * oof6[m] for m in subset)
                ba = balanced_accuracy_score(y, decide(G))
                if ba > best[0] + 1e-9:
                    best = (ba, w5, subset)
    ba_best, w5, subset = best
    print("cl5 OOF", round(ba5, 4), "best blend OOF", round(ba_best, 4),
          "w5", w5, "subset", subset)
    if ba_best > ba5 + 1e-4 and w5 < 1.0:
        w6 = (1.0 - w5) / len(subset)
        Gt = w5 * test_logp + sum(w6 * test6[m] for m in subset)
        pred = decide(Gt)
        submission = pd.DataFrame({"id": test.id.astype(str),
                                   "model": [CLASSES[i] for i in pred]})
        assert len(submission) == len(test) and submission.id.is_unique
        submission.to_parquet("/kaggle/working/submission.parquet", index=False)
        np.save("/kaggle/working/blend_test_logp.npy", Gt)
        print("wrote blended submission w5", w5, "w6 each", w6, "subset", subset)
    else:
        print("no OOF gain; keep cl5-only")
else:
    print("no cl6 models available; keep cl5-only")
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = list(base["cells"])
# cells 0-3: cl5 driver/parse; 4: cl5 submission; 5: cl6 worker; 6: old single driver; 7: old blend
assert len(cells) == 8, len(cells)
cells[6] = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source(CELL_CL6)}
cells[7] = {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source(CELL_BLEND)}

nb = {
    "cells": cells,
    "metadata": base.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(DST, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", DST, "cells:", len(cells))
