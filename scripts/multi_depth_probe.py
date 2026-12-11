"""Probe multi-depth DeBERTa embeddings for the B2 residual linear probe.

Extracts mean-pooled hidden states from every layer once, then evaluates
layer combinations with prompt-mean residualization + logistic regression.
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
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
ids = tok(texts, truncation=True, max_length=MAXLEN, add_special_tokens=True)["input_ids"]

model = EncoderClassifier(MODEL, len(classes)).float().to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

CACHE = os.path.join(DATA, "work", "multidepth_fold0.npz")
if os.path.exists(CACHE):
    z = np.load(CACHE)
    Etr, Eva = z["train"], z["val"]
    print("loaded cache", Etr.shape, Eva.shape, flush=True)
else:
    @torch.no_grad()
    def extract(indices, batch_size=8):
        ds = TextDataset([ids[i] for i in indices])
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
                        num_workers=0)
        n_layers = model.encoder.config.num_hidden_layers + 1
        out = None
        for b in dl:
            bi = b["input_ids"].to(device)
            bm = b["attention_mask"].to(device)
            hs = model.encoder(input_ids=bi, attention_mask=bm,
                               output_hidden_states=True).hidden_states
            m = bm.unsqueeze(-1).to(hs[0].dtype)
            if out is None:
                out = [[] for _ in range(n_layers)]
            for l, h in enumerate(hs):
                mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
                out[l].append(mean.float().cpu().numpy())
        return np.stack([np.concatenate(x, 0) for x in out], 0)  # L,n,H

    t0 = time.time()
    Etr = extract(itr)
    Eva = extract(iva)
    print("extracted", Etr.shape, Eva.shape, f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(CACHE, train=Etr, val=Eva)


def resid(E, labels):
    E = E.copy()
    for g in np.unique(labels):
        m = labels == g
        E[m] -= E[m].mean(0)
    return E


# Etr/Eva: L x n x H. Try combinations of layers (0=embeddings, 12=last).
combos = [
    (12,), (11,), (10,), (9,), (8,), (6,),
    (6, 12), (8, 12), (9, 12), (10, 12),
    (4, 8, 12), (6, 9, 12), (3, 6, 9, 12),
    (8, 10, 12), (6, 8, 10, 12), (0, 6, 12),
]
for layers in combos:
    A = np.concatenate([Etr[l] for l in layers], axis=1)
    B = np.concatenate([Eva[l] for l in layers], axis=1)
    A = resid(A, pid[itr])
    B = resid(B, pid[iva])
    best = (0.0, None)
    for C in [0.3, 1.0, 3.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=5000)
        clf.fit(A, y[itr])
        ba = balanced_accuracy_score(y[iva], clf.predict(B))
        if ba > best[0]:
            best = (ba, C)
    print(f"layers={layers} dim={A.shape[1]:4d} best_C={best[1]:<4} BA={best[0]:.4f}", flush=True)
