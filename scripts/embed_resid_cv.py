"""Promp-mean-residual linear probe on frozen DeBERTa embeddings, 5-fold.

For each fold checkpoint, extract CLS+mean pooled embeddings, subtract the
prompt mean (test: recovered cluster mean), and fit a logistic regression.
This was the strongest single model in the fold-0 probe (0.459 BA at 3 epochs).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_utils import fit_clusters, split_large_clusters  # noqa: E402
from train_encoder import EncoderClassifier, TextDataset, collate  # noqa: E402

DATA = "/Users/owen/Desktop/NameThatLLM"
MODEL = "microsoft/deberta-v3-base"
MAXLEN = 384
CKPT_DIR = os.environ.get("CKPT_DIR", os.path.join(DATA, "work", "deberta_5fold_3ep"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(DATA, "work"))
FOLDS = [int(x) for x in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]

tr = pd.read_csv(os.path.join(DATA, "train.csv"))
te = pd.read_csv(os.path.join(DATA, "test.csv"))
texts = tr.text.astype(str).tolist()
test_texts = te.text.astype(str).tolist()
classes = np.sort(tr.model.unique())
ci = {c: i for i, c in enumerate(classes)}
y = tr.model.map(ci).to_numpy()
pid = tr.prompt_id.to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, y, pid))

device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(texts, truncation=True, max_length=MAXLEN, add_special_tokens=True)["input_ids"]
test_ids = tok(test_texts, truncation=True, max_length=MAXLEN, add_special_tokens=True)["input_ids"]

test_clusters, test_Z = fit_clusters(test_texts)
if len(test_texts) >= 3 * len(classes):
    test_clusters = split_large_clusters(test_clusters, test_Z)


@torch.no_grad()
def embed(model, ids_subset, batch_size=8):
    ds = TextDataset(ids_subset)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    n_layers = model.encoder.config.num_hidden_layers
    layers = sorted({int(round(f * n_layers)) for f in (0.58, 0.75, 0.92)})
    out = []
    for b in dl:
        bi = b["input_ids"].to(device)
        bm = b["attention_mask"].to(device)
        hs = model.encoder(input_ids=bi, attention_mask=bm,
                           output_hidden_states=True).hidden_states
        m = bm.unsqueeze(-1).to(hs[0].dtype)
        pooled = None
        for l in layers:
            h = hs[l]
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            pooled = mean if pooled is None else pooled + mean
        pooled = pooled / len(layers)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, 0)


def resid(E, labels):
    E = E.copy()
    for g in np.unique(labels):
        m = labels == g
        E[m] -= E[m].mean(0)
    return E


oof_res = np.zeros((len(y), len(classes)), dtype=np.float32)
test_res = np.zeros((len(test_texts), len(classes)), dtype=np.float32)
oof_raw = np.zeros((len(y), len(classes)), dtype=np.float32)
test_raw = np.zeros((len(test_texts), len(classes)), dtype=np.float32)

for fi in FOLDS:
    t0 = time.time()
    ckpt = os.path.join(CKPT_DIR, f"model_fold{fi}.pt")
    if not os.path.exists(ckpt):
        print("missing", ckpt, flush=True)
        continue
    model = EncoderClassifier(MODEL, len(classes)).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    itr, iva = folds[fi]
    Etr = embed(model, [ids[i] for i in itr])
    Eva = embed(model, [ids[i] for i in iva])
    Ete = embed(model, test_ids)
    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    Rtr = resid(Etr, pid[itr])
    Rva = resid(Eva, pid[iva])
    Rte = resid(Ete, test_clusters)
    for C, Xtr, Xva, Xte, oof, tp, name in [
        (3.0, Rtr, Rva, Rte, oof_res, test_res, "resid"),
        (1.0, Etr, Eva, Ete, oof_raw, test_raw, "raw"),
    ]:
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(Xtr, y[itr])
        oof[iva] = clf.predict_proba(Xva)
        test_assign = tp
        test_assign[:] += clf.predict_proba(Xte) / len(FOLDS)
        print(f"fold {fi} {name} BA={balanced_accuracy_score(y[iva], oof[iva].argmax(1)):.4f} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(OUT_DIR, f"embed_oof_fold{fi}.npy"), oof_res[iva])

np.save(os.path.join(OUT_DIR, "oof_emb_resid.npy"), oof_res)
np.save(os.path.join(OUT_DIR, "test_emb_resid.npy"), test_res)
np.save(os.path.join(OUT_DIR, "oof_emb_raw.npy"), oof_raw)
np.save(os.path.join(OUT_DIR, "test_emb_raw.npy"), test_raw)
mask = np.isin(np.arange(len(y)), np.concatenate([folds[f][1] for f in FOLDS]))
print("OOF resid BA", round(balanced_accuracy_score(y[mask], oof_res[mask].argmax(1)), 4))
print("OOF raw   BA", round(balanced_accuracy_score(y[mask], oof_raw[mask].argmax(1)), 4))
