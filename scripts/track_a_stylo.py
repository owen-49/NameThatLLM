"""Track A: stylometric features + TF-IDF linear models + LightGBM.

Same prompt-grouped folds as the other tracks. Saves OOF probabilities for
blending. All feature extractors/vectorizers are fit inside each fold.
"""
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack as sparse_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

DATA_DIR = "/Users/owen/Desktop/NameThatLLM"
OUT = os.path.join(DATA_DIR, "work")
os.makedirs(OUT, exist_ok=True)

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
their theirs one one's""".split()


def safe_div(a, b):
    return a / b if b else 0.0


def extract_stylo(text):
    f = {}
    n_chars = len(text)
    words = re.findall(r"[A-Za-z0-9'’\-]+", text)
    lower_words = [w.lower() for w in words]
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

    utt = text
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
        f[f"c_{name}"] = utt.count(ch)
        f[f"r_{name}"] = safe_div(utt.count(ch), n_chars) * 1000

    f["emdash_spaced"] = utt.count(" — ")
    f["emdash_unspaced"] = utt.count("—") - utt.count(" — ")
    f["curly_apos"] = utt.count("’")
    f["straight_apos"] = utt.count("'")
    f["double_space"] = utt.count("  ")
    f["digits"] = sum(c.isdigit() for c in utt)
    f["frac_digits"] = safe_div(f["digits"], n_chars)
    f["uppercase"] = sum(c.isupper() for c in utt)
    f["frac_uppercase"] = safe_div(f["uppercase"], n_chars)
    f["lowercase"] = sum(c.islower() for c in utt)
    f["frac_lowercase"] = safe_div(f["lowercase"], n_chars)
    f["allcaps_words"] = sum(1 for w in words if len(w) > 1 and w.isupper())
    f["titlecase_words"] = sum(1 for w in words if w[:1].isupper() and w[1:].islower())
    f["frac_titlecase_words"] = safe_div(f["titlecase_words"], n_words)

    # markdown / formatting
    f["md_bold"] = utt.count("**")
    f["md_heading"] = len(re.findall(r"(?m)^#{1,6}\s", utt))
    f["md_bullet_dash"] = len(re.findall(r"(?m)^\s*[-*]\s+", utt))
    f["md_numbered"] = len(re.findall(r"(?m)^\s*\d+[.)]\s+", utt))
    f["md_blockquote"] = len(re.findall(r"(?m)^\s*>\s", utt))
    f["backticks"] = utt.count("`")
    f["fence"] = utt.count("```")
    f["md_link"] = len(re.findall(r"\[[^\]]+\]\([^)]+\)", utt))
    f["colon_newline"] = utt.count(":\n")

    # vocabulary richness
    lw = [w for w in lower_words if w]
    f["ttr"] = safe_div(len(set(lw)), n_words)
    f["hapax_ratio"] = safe_div(sum(1 for w, c in pd.Series(lw).value_counts().items() if c == 1),
                                n_words) if lw else 0
    bigrams = list(zip(lw, lw[1:]))
    trigrams = list(zip(lw, lw[1:], lw[2:]))
    f["bigram_repeat"] = safe_div(len(bigrams) - len(set(bigrams)), max(len(bigrams), 1))
    f["trigram_repeat"] = safe_div(len(trigrams) - len(set(trigrams)), max(len(trigrams), 1))
    f["stopword_ratio"] = safe_div(sum(w in STOPWORDS for w in lw), n_words)

    # suffixes / morphology
    for suf in ["ing", "ly", "tion", "ed", "s", "ness", "ment", "ous", "ive", "al", "ity", "ize"]:
        f[f"suf_{suf}"] = safe_div(sum(w.endswith(suf) for w in lw), n_words)
    f["contractions"] = len(re.findall(r"\b\w+(?:'|’)t\b|\b\w+(?:'|’)s\b|\b\w+(?:'|’)re\b|\b\w+(?:'|’)ve\b|\b\w+(?:'|’)ll\b|\b\w+(?:'|’)d\b", utt))

    # syllables / readability
    syll = 0
    for w in lw:
        syll += max(1, len(re.findall(r"[aeiouy]+", w)))
    f["avg_syllables"] = safe_div(syll, n_words)
    f["flesch"] = 206.835 - 1.015 * safe_div(n_words, n_sents) - 84.6 * safe_div(syll, n_words)

    # function-word and discourse-marker rates
    counts = pd.Series(lw).value_counts() if lw else pd.Series(dtype=int)
    for w in STOPWORDS:
        f[f"fw_{w}"] = safe_div(int(counts.get(w, 0)), n_words) * 100
    for w in TRANSITIONS:
        f[f"tr_{w}"] = safe_div(int(counts.get(w, 0)), n_words) * 100
    for w in HEDGES:
        f[f"hd_{w}"] = safe_div(int(counts.get(w, 0)), n_words) * 100
    for w in PRONOUNS:
        key = w.replace("'", "")
        f[f"pr_{key}"] = safe_div(int(counts.get(w, 0)), n_words) * 100

    # sentence starts and endings
    starts = [s.split()[0].lower() for s in sents if s.split()]
    for w in ["the", "this", "it", "in", "a", "an", "when", "if", "as", "but", "however",
              "ultimately", "yet", "because", "for", "to", "we", "you", "they", "i",
              "there", "these", "its", "each", "no", "not", "so", "while", "with", "by",
              "from", "on", "at", "many", "most", "some", "such", "what", "why", "how"]:
        f[f"start_{w}"] = safe_div(sum(x == w for x in starts), max(len(starts), 1)) * 100
    f["ends_period"] = float(utt.rstrip().endswith("."))
    f["ends_question"] = float(utt.rstrip().endswith("?"))
    f["ends_exclaim"] = float(utt.rstrip().endswith("!"))
    f["ends_quote"] = float(utt.rstrip().endswith(("”", '"')))
    f["starts_quote"] = float(utt.lstrip().startswith(("“", '"')))
    f["starts_capital"] = float(bool(utt[:1].isupper()))

    # quote balance / parentheses balance
    f["paren_balance"] = abs(utt.count("(") - utt.count(")"))
    f["quote_balance"] = abs(utt.count("“") - utt.count("”"))
    return f


def build_stylo(texts):
    rows = [extract_stylo(t) for t in texts]
    df = pd.DataFrame(rows).astype(np.float32)
    return df


def main():
    t0 = time.time()
    tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    texts = tr["text"].astype(str).tolist()
    classes = np.sort(tr["model"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = tr["model"].map(cls_to_idx).to_numpy()
    groups = tr["prompt_id"].to_numpy()

    print("extracting stylometry ...", flush=True)
    S = build_stylo(texts)
    S = S.replace([np.inf, -np.inf], 0).fillna(0)
    print("stylo shape", S.shape, f"{time.time()-t0:.0f}s", flush=True)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(texts, y, groups))

    n = len(y)
    k = len(classes)
    names = ["linear_char", "linear_word", "linear_union", "lgb_stylo", "lgb_stylo_svd"]
    oof = {name: np.zeros((n, k), dtype=np.float32) for name in names}
    feat_imp = None

    for fi, (itr, iva) in enumerate(folds):
        t1 = time.time()
        Xtr_text = [texts[i] for i in itr]
        Xva_text = [texts[i] for i in iva]

        vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                   sublinear_tf=True, lowercase=False, max_features=300_000)
        vec_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                   sublinear_tf=True, lowercase=False,
                                   token_pattern=r"\S+", max_features=200_000)
        Ctr = vec_char.fit_transform(Xtr_text)
        Cva = vec_char.transform(Xva_text)
        Wtr = vec_word.fit_transform(Xtr_text)
        Wva = vec_word.transform(Xva_text)
        Utr = sparse_hstack([Ctr, Wtr]).tocsr()
        Uva = sparse_hstack([Cva, Wva]).tocsr()

        for name, Xa, Xb in [("linear_char", Ctr, Cva), ("linear_word", Wtr, Wva),
                             ("linear_union", Utr, Uva)]:
            clf = LogisticRegression(C=10.0, max_iter=1000, tol=1e-4)
            clf.fit(Xa, y[itr])
            oof[name][iva] = clf.predict_proba(Xb)
            print(f"  fold{fi} {name} done {time.time()-t1:.0f}s", flush=True)

        Str = S.iloc[itr].to_numpy()
        Sva = S.iloc[iva].to_numpy()

        lgbm = lgb.LGBMClassifier(
            objective="multiclass", num_class=k, n_estimators=500, learning_rate=0.04,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=1.0, n_jobs=6, verbosity=-1)
        lgbm.fit(Str, y[itr])
        oof["lgb_stylo"][iva] = lgbm.predict_proba(Sva)
        fi_ = pd.Series(lgbm.feature_importances_, index=S.columns)
        feat_imp = fi_.sort_values(ascending=False) if feat_imp is None else feat_imp.add(
            fi_.sort_values(ascending=False), fill_value=0)
        print(f"  fold{fi} lgb_stylo done {time.time()-t1:.0f}s", flush=True)

        svd = TruncatedSVD(n_components=128, random_state=42)
        Ztr = svd.fit_transform(Utr)
        Zva = svd.transform(Uva)
        sc = StandardScaler()
        Ztr = sc.fit_transform(Ztr)
        Zva = sc.transform(Zva)
        Xtr_s = np.hstack([Str, Ztr])
        Xva_s = np.hstack([Sva, Zva])
        lgbm2 = lgb.LGBMClassifier(
            objective="multiclass", num_class=k, n_estimators=600, learning_rate=0.04,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=1.0, n_jobs=6, verbosity=-1)
        lgbm2.fit(Xtr_s, y[itr])
        oof["lgb_stylo_svd"][iva] = lgbm2.predict_proba(Xva_s)
        print(f"  fold{fi} lgb_stylo_svd done {time.time()-t1:.0f}s", flush=True)

    print(f"\ntotal {time.time()-t0:.0f}s")
    results = {}
    for name in names:
        pred = oof[name].argmax(1)
        ba = balanced_accuracy_score(y, pred)
        acc = accuracy_score(y, pred)
        results[name] = ba
        print(f"{name:15s} acc={acc:.4f} balanced_acc={ba:.4f}")
        np.save(os.path.join(OUT, f"oof_{name}.npy"), oof[name])

    # equal-weight blend of track A members
    blend = sum(oof[n] for n in names) / len(names)
    print(f"{'blend_equal':15s} balanced_acc={balanced_accuracy_score(y, blend.argmax(1)):.4f}")
    np.save(os.path.join(OUT, "oof_trackA_blend.npy"), blend)

    pred = blend.argmax(1)
    rep = classification_report(y, pred, labels=np.arange(k), target_names=classes,
                                zero_division=0, output_dict=True)
    print("per-class recall:", {c: round(rep[c]["recall"], 3) for c in classes})
    print("\ntop stylo features:")
    print(feat_imp.sort_values(ascending=False).head(30).to_string())


if __name__ == "__main__":
    main()
