"""Learn a same-prompt pair classifier from the train cross-product.

Positive pairs: two passages answering the same prompt (one per model).
Negative pairs: passages from different prompts.

Uses the classifier to (a) estimate the average prompt-group size and thus the
number of clusters k for unseen test passages, and (b) score cluster quality so
uniqueness-constrained assignment is only applied when groups look real.
"""
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize

DATA = "/Users/owen/Desktop/NameThatLLM"
STOP = set("""a an the and or but if while because as of to in on at by for with from into about
over under between through during before after above below up down out off again further then once
here there when where why how all any both each few more most other some such no nor not only own
same so than too very can will just should now is are was were be been being have has had do does
did doing would could might must shall may i you he she it we they me him her us them my your his
its our their this that these those what which who whom whose""".split())


def content_matrix(texts):
    """Binary content-word matrix for Jaccard/intersection features."""
    vec = CountVectorizer(binary=True, lowercase=True, token_pattern=r"[A-Za-z][A-Za-z'’-]+",
                          stop_words=list(STOP))
    X = vec.fit_transform(texts)
    lens = np.asarray(X.sum(1)).ravel().astype(np.float32)
    return X.astype(np.float32), lens


def pair_features(texts, char_max=120_000, word_max=80_000):
    t0 = time.time()
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                         sublinear_tf=True, lowercase=False, max_features=char_max)
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                         sublinear_tf=True, lowercase=False, token_pattern=r"\S+",
                         max_features=word_max)
    C = normalize(vc.fit_transform(texts))
    W = normalize(vw.fit_transform(texts))
    B, blens = content_matrix(texts)
    inter = np.asarray((B @ B.T).todense(), dtype=np.float32)
    union = blens[:, None] + blens[None, :] - inter
    jac = inter / np.maximum(union, 1.0)
    cos_c = np.asarray((C @ C.T).todense(), dtype=np.float32)
    cos_w = np.asarray((W @ W.T).todense(), dtype=np.float32)
    n = len(texts)
    lw = np.array([len(t.split()) for t in texts], dtype=np.float32)
    lr = np.minimum(lw[:, None], lw[None, :]) / np.maximum(lw[:, None], lw[None, :])
    np.fill_diagonal(cos_c, 0); np.fill_diagonal(cos_w, 0); np.fill_diagonal(jac, 0)
    feat = np.stack([cos_c, cos_w, jac, lr], axis=-1)  # n,n,4
    print(f"pair features {n}x{n} in {time.time()-t0:.0f}s", flush=True)
    return feat


def enumerate_pairs(groups, max_pos=None, neg_ratio=3, seed=0):
    rng = np.random.default_rng(seed)
    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    pos = []
    for g, idx in by_group.items():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pos.append((idx[a], idx[b]))
    if max_pos and len(pos) > max_pos:
        sel = rng.choice(len(pos), max_pos, replace=False)
        pos = [pos[i] for i in sel]
    n = len(groups)
    neg = []
    while len(neg) < len(pos) * neg_ratio:
        i, j = rng.integers(0, n, 2)
        if groups[i] != groups[j]:
            neg.append((i, j))
    pairs = np.array(pos + neg, dtype=np.int64)
    labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.float32)
    return pairs, labels


def pair_X(feat, pairs):
    return np.stack([feat[pairs[:, 0], pairs[:, 1], c] for c in range(feat.shape[2])], axis=1)


def estimate_k(probs_matrix, n, cap=40.0):
    """Average group size = 1 + sum_j P(same prompt). k = n / avg size."""
    s = probs_matrix.sum(1)  # excludes self (diagonal 0)
    sizes = np.clip(1.0 + s, 1.0, cap)
    return n / sizes.mean(), sizes


def main():
    tr = pd.read_csv(f"{DATA}/train.csv")
    texts = tr.text.astype(str).tolist()
    groups = tr.prompt_id.to_numpy()
    y = tr.model.astype(str).to_numpy()
    n = len(texts)
    feat = pair_features(texts)
    pairs, plabels = enumerate_pairs(groups, max_pos=40_000, neg_ratio=3, seed=0)
    Xp = pair_X(feat, pairs)
    print("pair dataset", Xp.shape, "pos rate", plabels.mean(), flush=True)

    # grouped CV by prompt: train pair classifier on 4/5 prompts, score held-out
    unique_groups = np.unique(groups)
    gkf = GroupKFold(n_splits=5)
    aucs, k_hats, aris = [], [], []
    for itr_g, iva_g in gkf.split(unique_groups, groups=unique_groups):
        tr_groups = set(unique_groups[itr_g])
        va_groups = set(unique_groups[iva_g])
        tr_mask = np.array([groups[p0] in tr_groups for p0, p1 in pairs])
        va_mask = np.array([groups[p0] in va_groups and groups[p1] in va_groups
                            for p0, p1 in pairs])
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit(Xp[tr_mask], plabels[tr_mask])
        pv = clf.predict_proba(Xp[va_mask])[:, 1]
        auc = roc_auc_score(plabels[va_mask], pv) if len(np.unique(plabels[va_mask])) > 1 else np.nan
        aucs.append(auc)
        # build full held-out pair-prob matrix (only for val passages)
        va_idx = np.where(np.isin(groups, list(va_groups)))[0]
        # predict all val-val pairs
        sub = feat[np.ix_(va_idx, va_idx)]  # m,m,4
        m = len(va_idx)
        allpairs = np.array([(i, j) for i in range(m) for j in range(m) if i < j])
        Xvv = np.stack([sub[allpairs[:, 0], allpairs[:, 1], c] for c in range(4)], axis=1)
        pv_full = clf.predict_proba(Xvv)[:, 1]
        P = np.zeros((m, m), dtype=np.float32)
        P[allpairs[:, 0], allpairs[:, 1]] = pv_full
        P = P + P.T
        k_hat, sizes = estimate_k(P, m)
        k_hats.append(k_hat)
        from sklearn.decomposition import TruncatedSVD
        vv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                             sublinear_tf=True, lowercase=False, max_features=200_000)
        Z = normalize(TruncatedSVD(n_components=256, random_state=0).fit_transform(
            vv.fit_transform([texts[i] for i in va_idx])))
        kk = int(np.clip(round(k_hat), 2, m))
        cl = KMeans(n_clusters=kk, n_init=10, random_state=0).fit_predict(Z)
        ari = adjusted_rand_score(groups[va_idx], cl)
        aris.append(ari)
        print(f"fold: AUC={auc:.4f} true_avg_size={m/len(va_groups):.2f} "
              f"k_hat={k_hat:.1f} k_true={len(va_groups)} ARI={ari:.3f}", flush=True)

    print(f"\nmean AUC={np.mean(aucs):.4f} k_hat={np.mean(k_hats):.1f} ARI={np.mean(aris):.3f}")
    np.save(f"{DATA}/work/pair_feat.npy", feat)
    np.save(f"{DATA}/work/pair_labels.npy", plabels)
    np.save(f"{DATA}/work/pair_pairs.npy", pairs)


if __name__ == "__main__":
    main()
