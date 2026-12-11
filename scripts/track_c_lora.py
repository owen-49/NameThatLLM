"""Optional Track C: LoRA fine-tuning of a decoder-only model.

Status: OPTIONAL / not validated locally. A 7-9B QLoRA 5-fold run is risky under
Kaggle's 9-hour limit; this script targets a 1.5B-3B base (Qwen2.5) on a 16GB GPU
with fp16 autocast and gradient checkpointing. Use it as an extra ensemble member
only if you have validated its OOF on your own hardware.

Install: pip install peft
Usage:
  python3 scripts/track_c_lora.py --model Qwen/Qwen2.5-1.5B --epochs 2 \
      --batch-size 2 --grad-accum 8 --out work/lora_qwen
"""
import argparse
import gc
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

try:
    from peft import LoraConfig, TaskType, get_peft_model
except Exception as e:  # pragma: no cover
    raise SystemExit("peft is required: pip install peft") from e

DATA = "/Users/owen/Desktop/NameThatLLM"
TRAIN = os.path.join(DATA, "train.csv")
TEST = os.path.join(DATA, "test.csv")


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


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    ids = torch.zeros(len(batch), maxlen, dtype=torch.long)
    mask = torch.zeros(len(batch), maxlen, dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = b["input_ids"]
        mask[i, :L] = 1
    out = {"input_ids": ids, "attention_mask": mask}
    if "label" in batch[0]:
        out["labels"] = torch.stack([b["label"] for b in batch])
    return out


class LastTokenClassifier(nn.Module):
    def __init__(self, model_name, n_classes, dropout=0.1):
        super().__init__()
        self.base = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        hidden = self.base.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, input_ids, attention_mask):
        h = self.base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = attention_mask.sum(1) - 1
        idx = idx.clamp(min=0)
        pooled = h[torch.arange(h.size(0), device=h.device), idx]
        return self.head(self.dropout(pooled))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(ids, mask)
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=os.path.join(DATA, "work", "lora"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device, flush=True)

    tr = pd.read_csv(TRAIN)
    te = pd.read_csv(TEST)
    texts = tr.text.astype(str).tolist()
    test_texts = te.text.astype(str).tolist()
    classes = np.sort(tr.model.unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = tr.model.map(ci).to_numpy()
    pid = tr.prompt_id.to_numpy()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = tok(texts, truncation=True, max_length=args.max_len, add_special_tokens=True)["input_ids"]
    test_ids = tok(test_texts, truncation=True, max_length=args.max_len,
                   add_special_tokens=True)["input_ids"]

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, y, pid))
    fold_ids = [int(x) for x in args.folds.split(",") if x]

    oof = np.zeros((len(y), len(classes)), dtype=np.float32)
    testp = np.zeros((len(test_texts), len(classes)), dtype=np.float32)
    n_done = 0

    for fi in fold_ids:
        t0 = time.time()
        itr, iva = folds[fi]
        train_loader = DataLoader(TextDataset([ids[i] for i in itr], y[itr]),
                                  batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate, num_workers=0, drop_last=True)
        val_loader = DataLoader(TextDataset([ids[i] for i in iva], y[iva]),
                                batch_size=args.eval_batch_size, shuffle=False,
                                collate_fn=collate, num_workers=0)
        test_loader = DataLoader(TextDataset(test_ids), batch_size=args.eval_batch_size,
                                 shuffle=False, collate_fn=collate, num_workers=0)

        model = LastTokenClassifier(args.model, len(classes)).to(device)
        if device.type == "cuda":
            model.base.gradient_checkpointing_enable()
        lora = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=args.lora_r,
                          lora_alpha=args.lora_alpha, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])
        model.base = get_peft_model(model.base, lora)
        model.base.print_trainable_parameters()

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(steps * 0.05), steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

        for epoch in range(args.epochs):
            model.train()
            running = 0.0
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader):
                b_ids = batch["input_ids"].to(device)
                b_mask = batch["attention_mask"].to(device)
                b_y = batch["labels"].to(device)
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    loss = loss_fn(model(b_ids, b_mask), b_y) / args.grad_accum
                loss.backward()
                running += loss.item() * args.grad_accum
                if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            vp = predict(model, val_loader, device)
            print(f"fold {fi} epoch {epoch+1}/{args.epochs} loss={running/len(train_loader):.4f} "
                  f"val_ba={balanced_accuracy_score(y[iva], vp.argmax(1)):.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        oof[iva] = vp
        testp += predict(model, test_loader, device)
        n_done += 1
        np.save(os.path.join(args.out, f"oof_fold{fi}.npy"), vp)
        del model, opt, sched, train_loader, val_loader, test_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if n_done:
        testp /= n_done
        mask = np.zeros(len(y), dtype=bool)
        for fi in fold_ids:
            mask[folds[fi][1]] = True
        print("OOF BA", balanced_accuracy_score(y[mask], oof[mask].argmax(1)))
        np.save(os.path.join(args.out, "oof.npy"), oof)
        np.save(os.path.join(args.out, "test_probs.npy"), testp)


if __name__ == "__main__":
    main()
