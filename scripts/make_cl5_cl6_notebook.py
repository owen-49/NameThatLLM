"""Build a cl5+cl6 notebook on top of the validated cl5 inference notebook.

cl5 runs first and writes a valid cl5-only submission (0.584 baseline). cl6
(llama32_3b) then runs in a try/except; if it succeeds and improves OOF, the
submission is overwritten with a capped blend. If cl6 fails, cl5-only stays.
"""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
BASE_NB = os.path.join(ROOT, "notebooks", "name_that_llm_cl5_infer.ipynb")
REF = os.path.join(ROOT, "0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb")
DST = os.path.join(ROOT, "notebooks", "name_that_llm_cl5_cl6_infer.ipynb")

base = json.load(open(BASE_NB))
ref = json.load(open(REF))
cl6_worker = "".join(ref["cells"][7]["source"])  # %%writefile cl6_worker.py

CELL6 = """# cl6 (llama32_3b) test inference. cl5-only submission is already written;
# if anything here fails, keep the cl5 submission.
cl6_ok = False
oof6 = None
test6 = None
try:
    import glob
    import json
    import os
    import subprocess
    import sys

    import numpy as np
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score

    MODEL6 = "llama32_3b"
    hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_weights/%s/info.json" % MODEL6,
                             recursive=True))
    assert hits, "ntl_cl6_weights/%s/info.json not found; attach merged-part-02" % MODEL6
    WDIR6 = os.path.dirname(hits[0])
    info6 = json.load(open(os.path.join(WDIR6, "info.json")))
    MODEL6 = info6.get("MODEL") or MODEL6
    print("cl6 wdir", WDIR6, "model", MODEL6, "base_dir", info6.get("BASE_DIR"))

    base_hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_base/%s" % MODEL6,
                                 recursive=True))
    assert base_hits, "ntl_cl6_base/%s not found; attach merged-part-01" % MODEL6
    BASE6 = base_hits[0]
    print("cl6 base", BASE6)

    tpu_hits = sorted(glob.glob("/kaggle/input/**/ntl_cl6_tpu/%s" % MODEL6,
                                recursive=True))
    PART01 = os.path.dirname(os.path.dirname(tpu_hits[0])) if tpu_hits else None
    print("cl6 tpu root", PART01)

    # Local base with symlinks; add a tokenizer if the cut base lacks one.
    LOCAL_BASE = "/kaggle/working/cl6_base_%s" % MODEL6
    os.makedirs(LOCAL_BASE, exist_ok=True)
    for f in os.listdir(BASE6):
        src = os.path.join(BASE6, f)
        dst = os.path.join(LOCAL_BASE, f)
        if os.path.isfile(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    have = set(os.listdir(LOCAL_BASE))
    if not (have & {"tokenizer.json", "tokenizer.model", "spm.model"}):
        m01 = sorted(glob.glob("/kaggle/input/**/ntl_bases/m01", recursive=True))
        if m01:
            for f in os.listdir(m01[0]):
                if "token" in f or f in ("vocab.json", "merges.txt", "spm.model"):
                    src = os.path.join(m01[0], f)
                    dst = os.path.join(LOCAL_BASE, f)
                    if os.path.isfile(src) and not os.path.exists(dst):
                        os.symlink(src, dst)
    print("cl6 local base files", sorted(os.listdir(LOCAL_BASE))[:12])

    # Worker resolves BASE = root / info['BASE_DIR'].
    LOCAL_ROOT = "/kaggle/working/cl6_root"
    os.makedirs(LOCAL_ROOT, exist_ok=True)
    link = os.path.join(LOCAL_ROOT, info6["BASE_DIR"])
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.exists(link):
        os.symlink(LOCAL_BASE, link)

    WORK6 = "/kaggle/temp/cl6"
    os.makedirs(WORK6, exist_ok=True)
    subprocess.run(
        [sys.executable, "-u", "cl6_worker.py", "--mode", "test",
         "--wdir", WDIR6, "--root", LOCAL_ROOT, "--data", DATA,
         "--folds", "0,1,2,3,4", "--out", WORK6, "--tok_budget", "16384"],
        cwd="/kaggle/working",
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false"),
        check=True,
    )

    Gs = []
    for k in range(5):
        p = os.path.join(WORK6, "cl6_f%d.npz" % k)
        assert os.path.exists(p), p
        z = np.load(p)
        assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist()
        Gs.append(z["plain"].astype(np.float64))
    test6 = lsm(np.mean(np.stack(Gs, 0), 0))
    print("cl6 test folds used", len(Gs))

    if PART01:
        oof = np.full((len(train), len(CLASSES)), np.nan)
        for k in range(5):
            p = os.path.join(PART01, "ntl_cl6_tpu", MODEL6, "job_f%d.npz" % k)
            if not os.path.exists(p):
                continue
            z = np.load(p)
            ev = z["ev"]
            G = z["s2_G"]
            G = G[-1] if G.ndim == 3 else G
            oof[ev] = G.astype(np.float64)
        if np.isfinite(oof).all(1).mean() > 0.99:
            oof6 = lsm(oof)
            print("cl6 OOF BA", round(balanced_accuracy_score(y, decide(oof6)), 4))
            np.save("/kaggle/working/cl6_oof_logp.npy", oof6)

    np.save("/kaggle/working/cl6_test_logp.npy", test6)
    cl6_ok = True
    print("cl6 inference OK")
except Exception as e:
    print("cl6 failed; keeping the cl5-only submission:", repr(e))
    cl6_ok = False
"""

CELL_BLEND = """# Blend cl5 + cl6 only if cl6 improves OOF; cap cl6 at 0.4 weight.
if cl6_ok and oof6 is not None and test6 is not None:
    ba5 = balanced_accuracy_score(y, decide(oof_logp))
    ba6 = balanced_accuracy_score(y, decide(oof6))
    best = (-1.0, 1.0)
    for w5 in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
        G = w5 * oof_logp + (1.0 - w5) * oof6
        ba = balanced_accuracy_score(y, decide(G))
        if ba > best[0] + 1e-9:
            best = (ba, w5)
    print("cl5 OOF", round(ba5, 4), "cl6 OOF", round(ba6, 4),
          "blend OOF", round(best[0], 4), "w5", best[1])
    if best[0] > ba5 + 1e-4 and best[1] < 1.0:
        w5 = best[1]
        Gt = w5 * test_logp + (1.0 - w5) * test6
        pred = decide(Gt)
        submission = pd.DataFrame({"id": test.id.astype(str),
                                   "model": [CLASSES[i] for i in pred]})
        assert len(submission) == len(test) and submission.id.is_unique
        submission.to_parquet("/kaggle/working/submission.parquet", index=False)
        np.save("/kaggle/working/blend_test_logp.npy", Gt)
        print("wrote blended submission with w_cl5", w5)
    else:
        print("cl6 did not improve OOF; keep the cl5-only submission")
else:
    print("cl6 unavailable; keep the cl5-only submission")
"""


def source(text):
    lines = text.strip("\n").splitlines()
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


cells = list(base["cells"])
cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": source(cl6_worker)})
cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": source(CELL6)})
cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": source(CELL_BLEND)})

nb = {
    "cells": cells,
    "metadata": base.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(DST, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", DST, "cells:", len(cells))
