"""Probe: linear classifier on frozen DeBERTa pooled embeddings, with and
without prompt-mean residualization. Uses a saved fold-0 checkpoint.

This tests whether a cheap linear head on encoder features can complement the
encoder's own logits, and whether removing prompt content helps.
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
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_encoder import EncoderClassifier, TextDataset, collate  # noqa: E402

DATA = "/Users/owen/Desktop/NameThatLLM"
CKPT = os.path.join(DATA, "work", "deberta_probe3ep", "model_fold0.pt")
MODEL = "microsoft/deberta-v3-base"
MAXLEN = 384

tr = pd.read_csv(os.path.join(DATA, "train.csv"))
texts = tr.text.astype(str).tolist()
classes = np.sort(tr.model.unique())
ci = {c: i for i, c in enumerate(classes)}
y = tr.model.map(ci).to_numpy()
pid = tr.prompt_id.to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, y, pid))
itr, iva = folds[0]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(texts, truncation=True, max_length=MAXLEN, add_special_tokens=True)["input_ids"]

model = EncoderClassifier(MODEL, len(classes)).to(device)
state = torch.load(CKPT, map_location=device)
model.load_state_dict(state)
model.eval()


@torch.no_grad()
def embed(indices, batch_size=8):
    ds = TextDataset([ids[i] for i in indices])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    out = []
    for b in dl:
        bi = b["input_ids"].to(device)
        bm = b["attention_mask"].to(device)
        h = model.encoder(input_ids=bi, attention_mask=bm).last_hidden_state
        m = bm.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        out.append(torch.cat([h[:, 0], mean], dim=-1).float().cpu().numpy())
    return np.concatenate(out, 0)


t0 = time.time()
Etr = embed(itr)
Eva = embed(iva)
print("embeddings", Etr.shape, Eva.shape, f"{time.time()-t0:.0f}s", flush=True)
np.save(os.path.join(DATA, "work", "emb_fold0_train.npy"), Etr)
np.save(os.path.join(DATA, "work", "emb_fold0_val.npy"), Eva)


def resid(E, labels):
    E = E.copy()
    for g in np.unique(labels):
        m = labels == g
        E[m] -= E[m].mean(0)
    return E


for name, Xtr, Xva in [
    ("raw", Etr, Eva),
    ("resid", resid(Etr, pid[itr]), resid(Eva, pid[iva])),
    ("raw+resid", np.hstack([normalize(Etr), normalize(resid(Etr, pid[itr]))]),
     np.hstack([normalize(Eva), normalize(resid(Eva, pid[iva]))])),
]:
    for C in [0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(Xtr, y[itr])
        pred = clf.predict(Xva)
        print(f"{name:10s} C={C:<5} BA={balanced_accuracy_score(y[iva], pred):.4f}", flush=True)
