"""Fine-tune DeBERTa-v3 for 18-way LLM authorship attribution.

Prompt-grouped 5-fold CV, matching scripts/baseline_tfidf.py folds.
Saves OOF probabilities and per-fold averaged test probabilities.

Usage:
  python3 scripts/train_encoder.py --model microsoft/deberta-v3-base --epochs 6
"""
import argparse
import gc
import json
import math
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

DATA_DIR = "/Users/owen/Desktop/NameThatLLM"
TRAIN = os.path.join(DATA_DIR, "train.csv")
TEST = os.path.join(DATA_DIR, "test.csv")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, ids_list, labels=None):
        self.ids_list = ids_list
        self.labels = labels

    def __len__(self):
        return len(self.ids_list)

    def __getitem__(self, i):
        item = {"input_ids": torch.tensor(self.ids_list[i], dtype=torch.long)}
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


PAD_BUCKETS = [64, 96, 128, 160, 192, 224, 256, 288, 320, 352]


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    maxlen = next((b for b in PAD_BUCKETS if b >= maxlen), maxlen)
    n = len(batch)
    ids = torch.zeros(n, maxlen, dtype=torch.long)
    mask = torch.zeros(n, maxlen, dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = b["input_ids"]
        mask[i, :L] = 1
    out = {"input_ids": ids, "attention_mask": mask}
    if "label" in batch[0]:
        out["labels"] = torch.stack([b["label"] for b in batch])
    return out


class EncoderClassifier(nn.Module):
    def __init__(self, model_name, n_classes, dropout=0.15, msd=1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        self.msd = msd

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        x = torch.cat([h[:, 0], mean], dim=-1)
        if self.training and self.msd > 1:
            logits = torch.stack(
                [self.classifier(self.dropout(x)) for _ in range(self.msd)], dim=0
            ).mean(0)
        else:
            logits = self.classifier(self.dropout(x))
        return logits


def make_optimizer(model, backbone_lr, head_lr, weight_decay, llrd):
    n_layers = model.encoder.config.num_hidden_layers
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier"):
            lr = head_lr
        else:
            m = re.search(r"\.layer\.(\d+)\.", name)
            depth = (n_layers - int(m.group(1))) if m else (n_layers + 1)
            lr = backbone_lr * (llrd ** depth)
        wd = 0.0 if (param.ndim <= 1 or name.endswith(".bias")) else weight_decay
        groups.setdefault((round(lr, 12), wd), []).append(param)
    param_groups = [
        {"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()
    ]
    return torch.optim.AdamW(param_groups)


def autocast_ctx(precision, device):
    if device.type == "cuda" and precision in ("fp16", "bf16"):
        return torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
    if device.type == "mps" and precision in ("fp16", "bf16"):
        return torch.autocast("mps", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


@torch.no_grad()
def predict(model, loader, device, precision):
    model.eval()
    probs = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        with autocast_ctx(precision, device):
            logits = model(ids, mask)
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--llrd", type=float, default=0.9)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--msd", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "work", "deberta_base"))
    ap.add_argument("--init-ckpt", default="", help="optional checkpoint to warm-start from")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap train size")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} precision={args.precision} model={args.model}", flush=True)

    tr = pd.read_csv(TRAIN)
    te = pd.read_csv(TEST)
    texts = tr["text"].astype(str).tolist()
    test_texts = te["text"].astype(str).tolist()
    classes = np.sort(tr["model"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = tr["model"].map(cls_to_idx).to_numpy()
    groups = tr["prompt_id"].to_numpy()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids_list = tok(texts, truncation=True, max_length=args.max_len, add_special_tokens=True)["input_ids"]
    test_ids = tok(test_texts, truncation=True, max_length=args.max_len, add_special_tokens=True)["input_ids"]
    lens = [len(x) for x in ids_list]
    print(f"token len max={max(lens)} mean={np.mean(lens):.1f}", flush=True)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(texts, y, groups))
    fold_ids = [int(x) for x in args.folds.split(",") if x != ""]

    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    test_probs = []
    fold_metrics = {}

    for fi in fold_ids:
        t0 = time.time()
        itr, iva = folds[fi]
        if args.max_train:
            itr = itr[: args.max_train]
        train_ds = TextDataset([ids_list[i] for i in itr], y[itr])
        val_ds = TextDataset([ids_list[i] for i in iva], y[iva])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False,
                                collate_fn=collate, num_workers=0)

        model = EncoderClassifier(args.model, len(classes), dropout=args.dropout, msd=args.msd)
        model = model.float()
        if args.init_ckpt:
            state = torch.load(args.init_ckpt, map_location="cpu")
            model.load_state_dict(state)
            print(f"warm-started from {args.init_ckpt}", flush=True)
        if args.grad_checkpoint:
            model.encoder.gradient_checkpointing_enable()
        model.to(device)
        optimizer = make_optimizer(model, args.backbone_lr, args.head_lr,
                                   args.weight_decay, args.llrd)
        steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_steps * args.warmup), total_steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        for epoch in range(args.epochs):
            model.train()
            running = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader):
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with autocast_ctx(args.precision, device):
                    logits = model(ids, mask)
                    loss = loss_fn(logits, labels) / args.grad_accum
                loss.backward()
                running += loss.item() * args.grad_accum
                if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            val_probs = predict(model, val_loader, device, args.precision)
            val_pred = val_probs.argmax(1)
            ba = balanced_accuracy_score(y[iva], val_pred)
            acc = accuracy_score(y[iva], val_pred)
            print(f"fold {fi} epoch {epoch+1}/{args.epochs} loss={running/len(train_loader):.4f} "
                  f"val_acc={acc:.4f} val_ba={ba:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()

        oof[iva] = val_probs
        test_probs.append(predict(model, DataLoader(
            TextDataset(test_ids), batch_size=args.eval_batch_size, shuffle=False,
            collate_fn=collate, num_workers=0), device, args.precision))
        fold_metrics[fi] = {"val_ba": float(balanced_accuracy_score(y[iva], val_probs.argmax(1))),
                            "val_acc": float(accuracy_score(y[iva], val_probs.argmax(1)))}
        np.save(os.path.join(args.out, f"oof_fold{fi}.npy"), val_probs)
        torch.save(model.state_dict(), os.path.join(args.out, f"model_fold{fi}.pt"))
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        print(f"fold {fi} done in {time.time()-t0:.0f}s", flush=True)

    done = sorted(fold_metrics)
    mask = np.zeros(len(y), dtype=bool)
    for fi in done:
        mask[folds[fi][1]] = True
    if mask.sum():
        pred = oof[mask].argmax(1)
        ba = balanced_accuracy_score(y[mask], pred)
        acc = accuracy_score(y[mask], pred)
        print(f"\nOOF ({len(done)} folds) acc={acc:.4f} balanced_acc={ba:.4f}", flush=True)
        rep = classification_report(y[mask], pred, labels=np.arange(len(classes)),
                                    target_names=classes, zero_division=0, output_dict=True)
        print("per-class recall:", {c: round(rep[c]["recall"], 3) for c in classes}, flush=True)
        summary = {"oof_balanced_acc": float(ba), "oof_acc": float(acc),
                   "folds": fold_metrics, "classes": classes.tolist(),
                   "args": vars(args)}
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(summary, f, indent=2)
    np.save(os.path.join(args.out, "oof.npy"), oof)
    if test_probs:
        np.save(os.path.join(args.out, "test_probs.npy"), np.mean(test_probs, axis=0))


if __name__ == "__main__":
    main()
