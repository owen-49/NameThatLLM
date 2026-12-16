# %% [markdown]
# # Name That LLM — 18-way authorship attribution
#
# Pipeline:
# - Track A: stylometry + TF-IDF linear models + LightGBM + prompt-mean residual model
# - Track B: DeBERTa-v3 fine-tuning (LLRD, multi-sample dropout, CLS+mean pooling)
# - Track B2: prompt-mean-residual linear probe on frozen DeBERTa embeddings
# - Blend on OOF log loss, per-class multipliers for balanced accuracy
# - Test-time prompt-group recovery + Hungarian uniqueness decoding
#
# **Kaggle setup (Code Competition = internet must be OFF)**
# 1. Notebook editor → Settings → Internet → **Off**. Submissions are rejected
#    if internet is enabled.
# 2. Package the DeBERTa files as a Kaggle Dataset and add it via "+ Add Input":
#    `config.json`, `pytorch_model.bin` (or `model.safetensors`), `spm.model`,
#    `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`.
#    The project already has this folder at `models/deberta-v3-base/`; upload
#    it as a private Kaggle Dataset (or use `kaggle datasets create -p ...`).
#    The notebook auto-detects the folder under `/kaggle/input`; you can also
#    set `MODEL_DIR` explicitly below.
# 3. If the dataset is missing, the notebook prints a warning and runs Track A
#    only (valid submission, lower score).
# 4. Expected runtime: Track A ~10-25 min, Track B ~2-4 h on a T4/P100
#    (Track B2 embedding probe adds ~15-25 min), inference a few minutes.
#    The notebook falls back to Track A if Track B fails.
#
# The train set is a prompt x model cross-product. Test passages are expected to
# share that structure, so we recover prompt groups from content and enforce
# at most one prediction per model per group (Hungarian assignment). On local
# grouped CV this adds several points of balanced accuracy.
#
# Local fold-0 validation (3-epoch encoder): Track A + Track B2 + recovered-cluster
# assignment reached 0.5815 balanced accuracy. The notebook uses 8 epochs, so
# expect a higher score.

# %%
import gc
import json
import math
import os
import random
import re
import time

# Code Competition forbids internet access. Force HF/transformers offline so no
# library silently attempts a network call.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

# %% [markdown]
# ## Config

# %%
SEED = 42
N_FOLDS = 5
N_CLASSES = 18
MAX_LEN = 384
EPOCHS = 8
BATCH_SIZE = 4
GRAD_ACCUM = 4
EVAL_BATCH = 8
BACKBONE_LR = 2e-5
HEAD_LR = 1e-4
ENCODER_MODEL = "microsoft/deberta-v3-base"  # or deberta-v3-large with BATCH_SIZE=2, GRAD_ACCUM=8
MODEL_DIR = os.environ.get("MODEL_DIR", "")  # optional offline path
# Competition notebooks have no internet. Keep False; only set True for local
# experiments where you intentionally want to download from the HF hub.
ALLOW_HUB_FALLBACK = False
USE_ASSIGNMENT = False
# LB evidence: OOF 0.471 argmax / 0.524 with assignment, but public LB 0.374.
# The hidden test is likely not prompt-grouped, or clustering is unreliable.
# Keep False by default; submit_variant.ipynb can test True on saved probabilities.
OVERCLUSTER = 1.2
# Nested CV on Track A showed per-class multipliers add 0.0 points out-of-fold
# (in-sample +0.11 was decision-boundary overfitting). Kept as an option.
USE_MULTIPLIERS = False
# B2 depth: layer-12 mean is the config that scored LB 0.400. Multi-depth
# mean(7,9,11) lifted fold-0 OOF to 0.567 but regressed LB to 0.353, so keep it
# off by default and treat it as an experiment switch.
B2_MULTIDEPTH = False
B2_RAW_C = 0.1
# Diagnostic switch: True trains Track A only (~15 min) and skips DeBERTa/B2.
# Useful to check whether Track A alone transfers to the hidden LB.
SKIP_ENCODER = False

DATA_DIR = os.environ.get("DATA_DIR", "")
WORK_DIR = os.environ.get("WORK_DIR", ".")
SMOKE = os.environ.get("SMOKE", "0") == "1"
if SMOKE:
    N_FOLDS = 2
    EPOCHS = 1
    USE_MULTIPLIERS = False
os.makedirs(WORK_DIR, exist_ok=True)


def find_file(name):
    candidates = [
        os.path.join(DATA_DIR, name) if DATA_DIR else "",
        f"/kaggle/input/competitions/name-that-llm/{name}",
        f"/kaggle/input/name-that-llm/{name}",
        os.path.join("/Users/owen/Desktop/NameThatLLM", name),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    hits = []
    for root, _, files in os.walk("/kaggle/input"):
        if name in files:
            hits.append(os.path.join(root, name))
    if hits:
        if name == "test.csv":
            comp = [p for p in hits if "name-that-llm" in p or "competitions" in p]
            if comp:
                return comp[0]
            print("WARNING: test.csv is not under a name-that-llm path; using",
                  hits[0], "- verify this is the competition test set.", flush=True)
        return hits[0]
    listing = os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else []
    raise FileNotFoundError(
        f"{name} not found under /kaggle/input. Add the competition data via "
        f"Add Input -> Competitions (Name That LLM), or attach a dataset containing "
        f"train.csv/test.csv. /kaggle/input contains: {listing}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
if device.type == "cpu":
    print("WARNING: no GPU detected. Set Settings -> Accelerator to GPU T4 x2 "
          "or P100; Track B (DeBERTa) will be skipped on CPU.", flush=True)

# %% [markdown]
# ## Data and folds

# %%
train = pd.read_csv(find_file("train.csv"))
test = pd.read_csv(find_file("test.csv"))
texts = train["text"].astype(str).tolist()
test_texts = test["text"].astype(str).tolist()
classes = np.sort(train["model"].unique())
cls_to_idx = {c: i for i, c in enumerate(classes)}
y = train["model"].map(cls_to_idx).to_numpy()
prompt_ids = train["prompt_id"].to_numpy()
groups = [np.array(list(g)) for _, g in train.groupby("prompt_id").groups.items()]
folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=42).split(
    texts, y, prompt_ids))
print("train", train.shape, "test", test.shape, "classes", len(classes))

# %% [markdown]
# ## Offline encoder discovery
#
# Code Competition has no internet, so the DeBERTa weights must come from a
# Kaggle Dataset under `/kaggle/input` (or `MODEL_DIR`). If missing, Track B is
# skipped and Track A still produces a valid submission.

# %%
def find_model_dir():
    if MODEL_DIR and os.path.exists(MODEL_DIR):
        return MODEL_DIR
    if os.path.isdir("/kaggle/input"):
        for root, _, files in os.walk("/kaggle/input"):
            if "config.json" in files and ("pytorch_model.bin" in files or
                                           "model.safetensors" in files):
                try:
                    with open(os.path.join(root, "config.json")) as f:
                        cfg = json.load(f)
                    if cfg.get("model_type") == "deberta-v2":
                        print("found encoder at", root, flush=True)
                        return root
                except Exception:
                    pass
    return None


model_path = find_model_dir()
if model_path is None:
    if ALLOW_HUB_FALLBACK:
        model_path = ENCODER_MODEL
        print("MODEL_DIR not found; ALLOW_HUB_FALLBACK=True -> HF hub.", flush=True)
    else:
        print("WARNING: no offline DeBERTa model found under /kaggle/input. "
              "Attach the deberta-v3-base dataset (Add Input) or set MODEL_DIR. "
              "Track B will be skipped; Track A still produces a valid submission.",
              flush=True)
else:
    print("offline encoder:", model_path, flush=True)

# %% [markdown]
# ## Prompt-group clustering utilities

# %%
def fit_clusters(texts_, k=None, overcluster=OVERCLUSTER, dims=256, seed=SEED):
    if len(texts_) < 3:
        return np.zeros(len(texts_), dtype=int), np.zeros((len(texts_), 1), dtype=np.float32)
    if k is None:
        k = max(1, int(round(overcluster * len(texts_) / N_CLASSES)))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, lowercase=False, max_features=200_000)
    ncomp = min(dims, max(2, len(texts_) - 1))
    Z = normalize(TruncatedSVD(n_components=ncomp, random_state=seed).fit_transform(
        vec.fit_transform(texts_)))
    labels = KMeans(n_clusters=min(k, len(texts_)), n_init=10, random_state=seed).fit_predict(Z)
    return labels, Z


def split_large_clusters(labels, Z, max_size=N_CLASSES, seed=SEED):
    labels = labels.copy()
    next_label = labels.max() + 1
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) <= max_size:
            continue
        parts = int(np.ceil(len(idx) / max_size))
        sub = KMeans(n_clusters=parts, n_init=10, random_state=seed).fit_predict(Z[idx])
        for j in range(parts):
            sel = idx[sub == j]
            if j == 0:
                labels[sel] = c
            else:
                labels[sel] = next_label
                next_label += 1
    return labels


def assign_unique(probs, labels, min_size=2, max_size=N_CLASSES):
    pred = probs.argmax(1).copy()
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if min_size <= len(idx) <= max_size:
            r, col = linear_sum_assignment(-logp[idx])
            pred[idx[r]] = col
    return pred


def residualize(Z, labels):
    Z = Z.copy()
    for c in np.unique(labels):
        m = labels == c
        Z[m] -= Z[m].mean(0)
    return normalize(Z)

# %% [markdown]
# ## Track A: stylometry + TF-IDF + LightGBM + residual model

# %%
STOPWORDS = """a an the and or but if while because as of to in on at by for with from into
about over under between through during before after above below up down out off again further
then once here there when where why how all any both each few more most other some such no nor
not only own same so than too very can will just should now is are was were be been being have
has had do does did doing would could might must shall may i you he she it we they me him her us
them my your his its our their this that these those what which who whom whose""".split()

TRANSITIONS = """however moreover furthermore nevertheless nonetheless therefore thus hence
consequently additionally similarly conversely meanwhile ultimately indeed notably importantly
crucially significantly essentially fundamentally arguably perhaps possibly likely probably certainly
clearly obviously simply merely largely relatively particularly especially specifically typically
generally usually often sometimes always never also even still yet already rather quite very really
actually basically literally practically virtually approximately roughly inevitably curiously
intriguingly surprisingly interestingly happily unfortunately thankfully""".split()

HEDGES = """may might could would should can seem seems seemed suggest suggests suggested
appear appears appeared indicate indicates indicated imply implies implied tend tends tended
likely unlikely possibly perhaps probably potentially arguably roughly approximately""".split()

PRONOUNS = """i me my mine we us our ours you your yours he him his she her hers it its they them
their theirs one""".split()


def safe_div(a, b):
    return a / b if b else 0.0


def extract_stylo(text):
    f = {}
    n_chars = len(text)
    words = re.findall(r"[A-Za-z0-9'’\-]+", text)
    lw = [w.lower() for w in words]
    n_words = len(words)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    n_sents = len(sents)
    word_lens = np.array([len(w) for w in words], dtype=float) if words else np.array([0.0])

    f["n_chars"] = n_chars
    f["n_words"] = n_words
    f["n_sents"] = n_sents
    f["n_paragraphs"] = text.count("\n\n") + 1
    f["n_newlines"] = text.count("\n")
    f["avg_word_len"] = word_lens.mean()
    f["std_word_len"] = word_lens.std()
    f["max_word_len"] = word_lens.max()
    f["frac_short_words"] = np.mean(word_lens <= 3) if n_words else 0
    f["frac_long_words"] = np.mean(word_lens >= 8) if n_words else 0
    f["avg_sent_words"] = safe_div(n_words, n_sents)
    slens = np.array([len(s.split()) for s in sents], dtype=float) if sents else np.array([0.0])
    f["std_sent_words"] = slens.std()
    f["min_sent_words"] = slens.min()
    f["max_sent_words"] = slens.max()

    for ch, name in [
        (",", "comma"), (".", "period"), (";", "semicolon"), (":", "colon"),
        ("—", "emdash"), ("–", "endash"), ("-", "hyphen"), ("(", "lparen"),
        (")", "rparen"), ("[", "lbracket"), ("]", "rbracket"), ("“", "lquote"),
        ("”", "rquote"), ('"', "straight_quote"), ("‘", "lsquote"), ("’", "rsquote"),
        ("'", "apostrophe"), ("…", "ellipsis"), ("!", "exclam"), ("?", "question"),
        ("/", "slash"), ("*", "asterisk"), ("#", "hash"), ("%", "percent"),
        ("&", "amp"), ("@", "at"), ("_", "underscore"), ("|", "pipe"), ("=", "equals"),
        ("+", "plus"), ("<", "lt"), (">", "gt"), ("$", "dollar"),
    ]:
        f[f"c_{name}"] = text.count(ch)
        f[f"r_{name}"] = safe_div(text.count(ch), n_chars) * 1000

    f["emdash_spaced"] = text.count(" — ")
    f["emdash_unspaced"] = text.count("—") - text.count(" — ")
    f["curly_apos"] = text.count("’")
    f["straight_apos"] = text.count("'")
    f["double_space"] = text.count("  ")
    f["digits"] = sum(c.isdigit() for c in text)
    f["frac_digits"] = safe_div(f["digits"], n_chars)
    f["uppercase"] = sum(c.isupper() for c in text)
    f["frac_uppercase"] = safe_div(f["uppercase"], n_chars)
    f["lowercase"] = sum(c.islower() for c in text)
    f["frac_lowercase"] = safe_div(f["lowercase"], n_chars)
    f["allcaps_words"] = sum(1 for w in words if len(w) > 1 and w.isupper())
    f["titlecase_words"] = sum(1 for w in words if w[:1].isupper() and w[1:].islower())
    f["frac_titlecase_words"] = safe_div(f["titlecase_words"], n_words)

    f["md_bold"] = text.count("**")
    f["md_heading"] = len(re.findall(r"(?m)^#{1,6}\s", text))
    f["md_bullet_dash"] = len(re.findall(r"(?m)^\s*[-*]\s+", text))
    f["md_numbered"] = len(re.findall(r"(?m)^\s*\d+[.)]\s+", text))
    f["md_blockquote"] = len(re.findall(r"(?m)^\s*>\s", text))
    f["backticks"] = text.count("`")
    f["fence"] = text.count("```")
    f["md_link"] = len(re.findall(r"\[[^\]]+\]\([^)]+\)", text))
    f["colon_newline"] = text.count(":\n")

    f["ttr"] = safe_div(len(set(lw)), n_words)
    vc = pd.Series(lw).value_counts() if lw else pd.Series(dtype=int)
    f["hapax_ratio"] = safe_div(int((vc == 1).sum()), n_words)
    bigrams = list(zip(lw, lw[1:]))
    trigrams = list(zip(lw, lw[1:], lw[2:]))
    f["bigram_repeat"] = safe_div(len(bigrams) - len(set(bigrams)), max(len(bigrams), 1))
    f["trigram_repeat"] = safe_div(len(trigrams) - len(set(trigrams)), max(len(trigrams), 1))
    f["stopword_ratio"] = safe_div(sum(w in STOPWORDS for w in lw), n_words)

    for suf in ["ing", "ly", "tion", "ed", "s", "ness", "ment", "ous", "ive", "al", "ity", "ize"]:
        f[f"suf_{suf}"] = safe_div(sum(w.endswith(suf) for w in lw), n_words)
    f["contractions"] = len(re.findall(
        r"\b\w+(?:'|’)t\b|\b\w+(?:'|’)s\b|\b\w+(?:'|’)re\b|\b\w+(?:'|’)ve\b|"
        r"\b\w+(?:'|’)ll\b|\b\w+(?:'|’)d\b", text))

    syll = sum(max(1, len(re.findall(r"[aeiouy]+", w))) for w in lw)
    f["avg_syllables"] = safe_div(syll, n_words)
    f["flesch"] = 206.835 - 1.015 * safe_div(n_words, n_sents) - 84.6 * safe_div(syll, n_words)

    for w in STOPWORDS:
        f[f"fw_{w}"] = safe_div(int(vc.get(w, 0)), n_words) * 100
    for w in TRANSITIONS:
        f[f"tr_{w}"] = safe_div(int(vc.get(w, 0)), n_words) * 100
    for w in HEDGES:
        f[f"hd_{w}"] = safe_div(int(vc.get(w, 0)), n_words) * 100
    for w in PRONOUNS:
        f[f"pr_{w}"] = safe_div(int(vc.get(w, 0)), n_words) * 100

    starts = [s.split()[0].lower() for s in sents if s.split()]
    for w in ["the", "this", "it", "in", "a", "an", "when", "if", "as", "but",
              "however", "ultimately", "yet", "because", "for", "to", "we", "you",
              "they", "i", "there", "these", "its", "each", "no", "not", "so",
              "while", "with", "by", "from", "on", "at", "many", "most", "some",
              "such", "what", "why", "how"]:
        f[f"start_{w}"] = safe_div(sum(x == w for x in starts), max(len(starts), 1)) * 100
    f["ends_period"] = float(text.rstrip().endswith("."))
    f["ends_question"] = float(text.rstrip().endswith("?"))
    f["ends_exclaim"] = float(text.rstrip().endswith("!"))
    f["ends_quote"] = float(text.rstrip().endswith(("”", '"')))
    f["starts_quote"] = float(text.lstrip().startswith(("“", '"')))
    f["starts_capital"] = float(bool(text[:1].isupper()))
    f["paren_balance"] = abs(text.count("(") - text.count(")"))
    f["quote_balance"] = abs(text.count("“") - text.count("”"))
    return f


def build_stylo(texts_):
    df = pd.DataFrame([extract_stylo(t) for t in texts_]).astype(np.float32)
    return df.replace([np.inf, -np.inf], 0).fillna(0).to_numpy()

# %% [markdown]
# ### Track A training

# %%
def train_track_a(texts_, y_, prompt_ids_, folds_, test_texts_, test_clusters, classes_):
    n, k = len(y_), len(classes_)
    names = ["linear_char", "linear_word", "linear_union",
             "lgb_stylo", "lgb_stylo_svd", "resid_svd"]
    oof = {m: np.zeros((n, k), dtype=np.float32) for m in names}
    testp = {m: np.zeros((len(test_texts_), k), dtype=np.float32) for m in names}

    S = build_stylo(texts_)
    S_test = build_stylo(test_texts_)
    print("stylo", S.shape, flush=True)

    for fi, (itr, iva) in enumerate(folds_):
        t0 = time.time()
        tr_texts = [texts_[i] for i in itr]
        va_texts = [texts_[i] for i in iva]

        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                             sublinear_tf=True, lowercase=False, max_features=300_000)
        vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                             sublinear_tf=True, lowercase=False, token_pattern=r"\S+",
                             max_features=200_000)
        Ctr = vc.fit_transform(tr_texts)
        Cva, Cte = vc.transform(va_texts), vc.transform(test_texts_)
        Wtr = vw.fit_transform(tr_texts)
        Wva, Wte = vw.transform(va_texts), vw.transform(test_texts_)
        from scipy.sparse import hstack as sp_hstack
        Utr = sp_hstack([Ctr, Wtr]).tocsr()
        Uva, Ute = sp_hstack([Cva, Wva]).tocsr(), sp_hstack([Cte, Wte]).tocsr()

        for name, Xa, Xb, Xc in [("linear_char", Ctr, Cva, Cte),
                                 ("linear_word", Wtr, Wva, Wte),
                                 ("linear_union", Utr, Uva, Ute)]:
            clf = LogisticRegression(C=10.0, max_iter=1000, tol=1e-4)
            clf.fit(Xa, y_[itr])
            oof[name][iva] = clf.predict_proba(Xb)
            testp[name] += clf.predict_proba(Xc) / len(folds_)

        Str, Sva, Ste = S[itr], S[iva], S_test
        if HAS_LGBM:
            clf = lgb.LGBMClassifier(objective="multiclass", num_class=k,
                                     n_estimators=500, learning_rate=0.04, num_leaves=31,
                                     min_child_samples=20, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.7, reg_lambda=1.0, n_jobs=-1,
                                     random_state=SEED, verbosity=-1)
            clf.fit(Str, y_[itr])
            oof["lgb_stylo"][iva] = clf.predict_proba(Sva)
            testp["lgb_stylo"] += clf.predict_proba(Ste) / len(folds_)

        svd = TruncatedSVD(n_components=128, random_state=SEED)
        Ztr = svd.fit_transform(Utr)
        Zva, Zte = svd.transform(Uva), svd.transform(Ute)
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler()
        Ztr, Zva, Zte = sc.fit_transform(Ztr), sc.transform(Zva), sc.transform(Zte)
        if HAS_LGBM:
            clf = lgb.LGBMClassifier(objective="multiclass", num_class=k,
                                     n_estimators=600, learning_rate=0.04, num_leaves=31,
                                     min_child_samples=20, subsample=0.8, subsample_freq=1,
                                     colsample_bytree=0.7, reg_lambda=1.0, n_jobs=-1,
                                     random_state=SEED, verbosity=-1)
            clf.fit(np.hstack([Str, Ztr]), y_[itr])
            oof["lgb_stylo_svd"][iva] = clf.predict_proba(np.hstack([Sva, Zva]))
            testp["lgb_stylo_svd"] += clf.predict_proba(np.hstack([Ste, Zte])) / len(folds_)

        # residual model: remove prompt/cluster mean in SVD space
        svd2 = TruncatedSVD(n_components=min(512, Ctr.shape[1] - 1), random_state=SEED)
        Rtr = normalize(svd2.fit_transform(Ctr))
        Rva, Rte = normalize(svd2.transform(Cva)), normalize(svd2.transform(Cte))
        Rtr = residualize(Rtr, prompt_ids_[itr])
        Rva = residualize(Rva, prompt_ids_[iva])
        Rte = residualize(Rte, test_clusters)
        clf = LogisticRegression(C=10.0, max_iter=2000)
        clf.fit(Rtr, y_[itr])
        oof["resid_svd"][iva] = clf.predict_proba(Rva)
        testp["resid_svd"] += clf.predict_proba(Rte) / len(folds_)
        print(f"  trackA fold {fi} done {time.time()-t0:.0f}s", flush=True)
        gc.collect()

    return oof, testp, names

# %% [markdown]
# ## Track B: DeBERTa-v3

# %%
PAD_BUCKETS = [64, 96, 128, 160, 192, 224, 256, 288, 320, 352]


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
    maxlen = next((b for b in PAD_BUCKETS if b >= maxlen), maxlen)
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


class EncoderClassifier(nn.Module):
    def __init__(self, model_path, n_classes, dropout=0.15, msd=2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_path, local_files_only=os.path.isdir(model_path),
            torch_dtype=torch.float32)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self.msd = msd

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        x = torch.cat([h[:, 0], mean], dim=-1)
        if self.training and self.msd > 1:
            logits = torch.stack([self.classifier(self.dropout(x)) for _ in range(self.msd)],
                                 dim=0).mean(0)
        else:
            logits = self.classifier(self.dropout(x))
        return logits


def make_optimizer(model, backbone_lr, head_lr, weight_decay, llrd):
    n_layers = model.encoder.config.num_hidden_layers
    groups_ = {}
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
        groups_.setdefault((round(lr, 12), wd), []).append(param)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd}
                              for (lr, wd), ps in groups_.items()])


@torch.no_grad()
def predict_probs(model, loader, dev):
    model.eval()
    out = []
    for batch in loader:
        ids = batch["input_ids"].to(dev)
        mask = batch["attention_mask"].to(dev)
        logits = model(ids, mask)
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def embed_ids(model, ids_subset, dev, batch_size=8):
    """Mean-pooled embeddings for the B2 linear probe.

    Default: last hidden layer (LB 0.400 config). B2_MULTIDEPTH=True switches to
    mean(58%, 75%, 92% depth); that lifted fold-0 OOF from 0.480 to 0.567 but
    regressed the public LB from 0.400 to 0.353, so it is off by default.
    """
    ds = TextDataset(ids_subset)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
                    num_workers=0)
    model.eval()
    if B2_MULTIDEPTH:
        n_layers = model.encoder.config.num_hidden_layers
        layers = sorted({int(round(f * n_layers)) for f in (0.58, 0.75, 0.92)})
    out = []
    for b in dl:
        bi = b["input_ids"].to(dev)
        bm = b["attention_mask"].to(dev)
        if B2_MULTIDEPTH:
            hs = model.encoder(input_ids=bi, attention_mask=bm,
                               output_hidden_states=True).hidden_states
            m = bm.unsqueeze(-1).to(hs[0].dtype)
            pooled = None
            for l in layers:
                h = hs[l]
                mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
                pooled = mean if pooled is None else pooled + mean
            pooled = pooled / len(layers)
        else:
            h = model.encoder(input_ids=bi,
                              attention_mask=bm).last_hidden_state
            m = bm.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, 0)


def resid_emb(E, labels):
    """Subtract the prompt/cluster mean without row normalization."""
    E = E.copy()
    for c in np.unique(labels):
        m = labels == c
        E[m] -= E[m].mean(0)
    return E


def train_track_b(texts_, y_, prompt_ids_, folds_, test_texts_, test_clusters_,
                  classes_, model_path):
    k = len(classes_)
    tok = AutoTokenizer.from_pretrained(
        model_path, local_files_only=os.path.isdir(model_path))
    ids = tok(texts_, truncation=True, max_length=MAX_LEN, add_special_tokens=True)["input_ids"]
    test_ids = tok(test_texts_, truncation=True, max_length=MAX_LEN,
                   add_special_tokens=True)["input_ids"]
    oof = np.zeros((len(y_), k), dtype=np.float32)
    testp = np.zeros((len(test_texts_), k), dtype=np.float32)
    oof_emb = np.zeros((len(y_), k), dtype=np.float32)
    test_emb = np.zeros((len(test_texts_), k), dtype=np.float32)
    oof_emb_raw = np.zeros((len(y_), k), dtype=np.float32)
    test_emb_raw = np.zeros((len(test_texts_), k), dtype=np.float32)

    for fi, (itr, iva) in enumerate(folds_):
        t0 = time.time()
        train_ds = TextDataset([ids[i] for i in itr], y_[itr])
        val_ds = TextDataset([ids[i] for i in iva], y_[iva])
        test_ds = TextDataset(test_ids)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  collate_fn=collate, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=EVAL_BATCH, shuffle=False,
                                collate_fn=collate, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=EVAL_BATCH, shuffle=False,
                                 collate_fn=collate, num_workers=0)

        model = EncoderClassifier(model_path, k).float().to(device)
        opt = make_optimizer(model, BACKBONE_LR, HEAD_LR, 0.01, 0.9)
        steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
        total_steps = steps_per_epoch * EPOCHS
        sched = get_linear_schedule_with_warmup(
            opt, int(total_steps * 0.1), total_steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

        for epoch in range(EPOCHS):
            model.train()
            running = 0.0
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader):
                b_ids = batch["input_ids"].to(device)
                b_mask = batch["attention_mask"].to(device)
                b_y = batch["labels"].to(device)
                logits = model(b_ids, b_mask)
                loss = loss_fn(logits, b_y) / GRAD_ACCUM
                loss.backward()
                running += loss.item() * GRAD_ACCUM
                if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            vp = predict_probs(model, val_loader, device)
            ba = balanced_accuracy_score(y_[iva], vp.argmax(1))
            print(f"  fold {fi} epoch {epoch+1}/{EPOCHS} loss={running/len(train_loader):.4f} "
                  f"val_ba={ba:.4f} elapsed={time.time()-t0:.0f}s", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()

        oof[iva] = vp
        testp += predict_probs(model, test_loader, device) / len(folds_)

        # prompt-mean-residual linear probe on frozen encoder embeddings
        Etr = embed_ids(model, [ids[i] for i in itr], device)
        Eva = embed_ids(model, [ids[i] for i in iva], device)
        Ete = embed_ids(model, test_ids, device)
        Rtr = resid_emb(Etr, prompt_ids_[itr])
        Rva = resid_emb(Eva, prompt_ids_[iva])
        Rte = resid_emb(Ete, test_clusters_)
        lr = LogisticRegression(C=3.0, max_iter=5000)
        lr.fit(Rtr, y_[itr])
        oof_emb[iva] = lr.predict_proba(Rva)
        test_emb += lr.predict_proba(Rte) / len(folds_)
        print(f"  trackB fold {fi} emb_probe_ba="
              f"{balanced_accuracy_score(y_[iva], oof_emb[iva].argmax(1)):.4f}", flush=True)

        # raw-embedding probe: no prompt/cluster mean, safer if the hidden test
        # is not prompt-grouped
        lr_raw = LogisticRegression(C=B2_RAW_C, max_iter=5000)
        lr_raw.fit(Etr, y_[itr])
        oof_emb_raw[iva] = lr_raw.predict_proba(Eva)
        test_emb_raw += lr_raw.predict_proba(Ete) / len(folds_)
        print(f"  trackB fold {fi} emb_raw_ba="
              f"{balanced_accuracy_score(y_[iva], oof_emb_raw[iva].argmax(1)):.4f}", flush=True)

        del model, opt, sched, train_loader, val_loader, test_loader
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  trackB fold {fi} done {time.time()-t0:.0f}s", flush=True)

    return oof, testp, oof_emb, test_emb, oof_emb_raw, test_emb_raw

# %% [markdown]
# ## Blending and balanced-accuracy multipliers

# %%
def blend_logloss_weights(oofs, y_, names):
    P = np.stack([np.clip(o, 1e-9, 1.0) for o in oofs], 0)
    m = P.shape[0]

    def obj(z):
        w = np.exp(z - z.max())
        w /= w.sum()
        mix = np.tensordot(w, P, axes=1)
        mix /= mix.sum(1, keepdims=True)
        return log_loss(y_, mix, labels=np.arange(P.shape[2]))

    best = None
    for init in [np.zeros(m), np.ones(m) * 0.3]:
        res = minimize(obj, init, method="Powell", options={"maxiter": 2000, "xtol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    mix = np.tensordot(w, P, axes=1)
    mix /= mix.sum(1, keepdims=True)
    print("blend weights:", {n: round(float(x), 3) for n, x in zip(names, w)})
    return w, mix


def tune_multipliers(p, y_, groups_, lo=0.85, hi=1.2, n_grid=9, passes=2):
    k = p.shape[1]
    logp = np.log(np.clip(p, 1e-12, 1))
    w = np.ones(k)
    best = balanced_accuracy_score(y_, assign_unique(np.exp(logp), groups_))
    grid = np.geomspace(lo, hi, n_grid)
    for _ in range(passes):
        improved = False
        for c in range(k):
            cur, best_c, best_val = w[c], w[c], best
            for g in grid:
                w[c] = g
                val = balanced_accuracy_score(y_, assign_unique(np.exp(logp + np.log(w)), groups_))
                if val > best_val + 1e-9:
                    best_val, best_c = val, g
            w[c] = best_c
            if best_val > best + 1e-9:
                best, improved = best_val, True
        w /= w.mean()
        if not improved:
            break
    return w, best

# %% [markdown]
# ## Train both tracks

# %%
test_clusters, test_Z = fit_clusters(test_texts)
if len(test_texts) >= 3 * N_CLASSES:
    test_clusters = split_large_clusters(test_clusters, test_Z)
print("test clusters:", len(np.unique(test_clusters)), "sizes:",
      np.bincount(test_clusters).tolist()[:10], "...")

t_start = time.time()
oof_a, test_a, names_a = train_track_a(texts, y, prompt_ids, folds, test_texts,
                                       test_clusters, classes)
print(f"Track A done {time.time()-t_start:.0f}s", flush=True)

oof_b = np.zeros((len(y), len(classes)), dtype=np.float32)
test_b = np.zeros((len(test_texts), len(classes)), dtype=np.float32)
oof_emb = np.zeros((len(y), len(classes)), dtype=np.float32)
test_emb = np.zeros((len(test_texts), len(classes)), dtype=np.float32)
oof_emb_raw = np.zeros((len(y), len(classes)), dtype=np.float32)
test_emb_raw = np.zeros((len(test_texts), len(classes)), dtype=np.float32)
has_b = False
if device.type == "cpu":
    print("No GPU detected; skipping Track B (encoder).", flush=True)
elif model_path is None:
    print("Skipping Track B: encoder weights not available offline.", flush=True)
elif SKIP_ENCODER:
    print("SKIP_ENCODER=True; Track A-only diagnostic run.", flush=True)
else:
    try:
        oof_b, test_b, oof_emb, test_emb, oof_emb_raw, test_emb_raw = train_track_b(
            texts, y, prompt_ids, folds, test_texts, test_clusters, classes, model_path)
        has_b = True
        print(f"Track B done {time.time()-t_start:.0f}s", flush=True)
    except Exception as e:
        print("Track B failed, continuing with Track A only:", repr(e), flush=True)

np.save(os.path.join(WORK_DIR, "oof_track_a.npy"), oof_a)
np.save(os.path.join(WORK_DIR, "oof_deberta.npy"), oof_b)
np.save(os.path.join(WORK_DIR, "test_track_a.npy"), test_a)
np.save(os.path.join(WORK_DIR, "test_deberta.npy"), test_b)
with open(os.path.join(WORK_DIR, "classes.json"), "w") as f:
    json.dump(classes.tolist(), f)

# %% [markdown]
# ## Blend, calibrate, assign

# %%
oofs = []
names = []
for n in names_a:
    if float(np.abs(oof_a[n]).sum()) > 0:
        oofs.append(oof_a[n])
        names.append(n)
if has_b:
    oofs.append(oof_b)
    names.append("deberta")
    oofs.append(oof_emb)
    names.append("deberta_emb")
    oofs.append(oof_emb_raw)
    names.append("deberta_emb_raw")
w, mix_oof = blend_logloss_weights(oofs, y, names)

track_ba = {}
for n, o in zip(names, oofs):
    track_ba[n] = float(balanced_accuracy_score(y, o.argmax(1)))
    print(f"OOF {n}: {track_ba[n]:.4f}", flush=True)

oof_argmax_ba = float(balanced_accuracy_score(y, mix_oof.argmax(1)))
true_labels = pd.factorize(prompt_ids)[0]
oof_assign_ba = float(balanced_accuracy_score(y, assign_unique(mix_oof, true_labels)))
print("OOF argmax BA", round(oof_argmax_ba, 4))
print("OOF BA + assignment", round(oof_assign_ba, 4))

metrics = {
    "n_folds": len(folds),
    "epochs": EPOCHS,
    "track_oof_ba": track_ba,
    "blend_weights": {n: float(x) for n, x in zip(names, w)},
    "oof_argmax_ba": oof_argmax_ba,
    "oof_assign_ba": oof_assign_ba,
    "test_clusters": int(len(np.unique(test_clusters))),
}
with open(os.path.join(WORK_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
np.savez_compressed(os.path.join(WORK_DIR, "oof_tracks.npz"),
                    **{n: o.astype(np.float32) for n, o in zip(names, oofs)})

mult = None
if USE_MULTIPLIERS:
    mult, mba = tune_multipliers(mix_oof, y, true_labels)
    base_ba = balanced_accuracy_score(y, assign_unique(mix_oof, true_labels))
    print(f"multipliers: {np.round(mult, 3).tolist()} in-sample {mba:.4f} (base {base_ba:.4f})")
    if mba < base_ba:
        mult = None
        print("multipliers did not improve; disabled")

# %% [markdown]
# ## Test prediction and submission

# %%
test_by_name = dict(test_a)
test_by_name["deberta"] = test_b
test_by_name["deberta_emb"] = test_emb
test_by_name["deberta_emb_raw"] = test_emb_raw
test_mix = sum(w_i * test_by_name[n] for w_i, n in zip(w, names))
test_mix /= test_mix.sum(1, keepdims=True)

if mult is not None:
    test_mix = np.exp(np.log(np.clip(test_mix, 1e-12, 1)) + np.log(mult))
    test_mix /= test_mix.sum(1, keepdims=True)

np.save(os.path.join(WORK_DIR, "test_mix.npy"), test_mix.astype(np.float32))
np.save(os.path.join(WORK_DIR, "test_ids.npy"), test["id"].to_numpy())
np.save(os.path.join(WORK_DIR, "y.npy"), y)
np.save(os.path.join(WORK_DIR, "prompt_labels.npy"), pd.factorize(prompt_ids)[0])
np.save(os.path.join(WORK_DIR, "test_clusters.npy"), test_clusters)
np.savez_compressed(os.path.join(WORK_DIR, "test_tracks.npz"),
                    **{n: test_by_name[n].astype(np.float32) for n in names})
with open(os.path.join(WORK_DIR, "classes.json"), "w") as f:
    json.dump(classes.tolist(), f)

sizes = np.bincount(test_clusters)
print("test cluster sizes: clusters=", len(sizes), "median=", float(np.median(sizes)),
      "min/max=", int(sizes.min()), int(sizes.max()), flush=True)

if USE_ASSIGNMENT:
    pred = assign_unique(test_mix, test_clusters)
else:
    pred = test_mix.argmax(1)

submission = pd.DataFrame({"id": test["id"].to_numpy(), "model": classes[pred]})
assert len(submission) == len(test)
assert submission["id"].is_unique
assert submission["model"].isin(classes).all()
assert submission[["id", "model"]].notna().all().all()
submission.to_parquet(os.path.join(WORK_DIR, "submission.parquet"), index=False)
submission.to_csv(os.path.join(WORK_DIR, "submission.csv"), index=False)

pred_argmax = test_mix.argmax(1)
sub_argmax = pd.DataFrame({"id": test["id"].to_numpy(), "model": classes[pred_argmax]})
sub_argmax.to_parquet(os.path.join(WORK_DIR, "submission_argmax.parquet"), index=False)

print(submission.head())
print(f"wrote submission.parquet (assignment={USE_ASSIGNMENT}) and "
      f"submission_argmax.parquet")
