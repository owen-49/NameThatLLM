"""Prompt-group recovery and uniqueness-constrained decoding utilities.

Train was generated as a prompt x model cross-product (each prompt answered by
all 18 models). Test passages are expected to share that structure. We recover
prompt groups unsupervised from passage content and enforce at most one
prediction per model within each group via the Hungarian algorithm.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

N_CLASSES = 18


def fit_clusters(texts, k=None, overcluster=1.2, dims=256, seed=0):
    """Cluster passages by prompt content; returns labels and SVD space."""
    if len(texts) < 3:
        return np.zeros(len(texts), dtype=int), np.zeros((len(texts), 1), dtype=np.float32)
    if k is None:
        k = max(1, int(round(overcluster * len(texts) / N_CLASSES)))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, lowercase=False, max_features=200_000)
    Z = normalize(TruncatedSVD(n_components=min(dims, max(2, len(texts) - 1)),
                               random_state=seed).fit_transform(vec.fit_transform(texts)))
    labels = KMeans(n_clusters=min(k, len(texts)), n_init=10, random_state=seed).fit_predict(Z)
    return labels, Z


def split_large_clusters(labels, Z, max_size=N_CLASSES, seed=0):
    """Recursively split clusters larger than max_size (merged prompts)."""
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
    """Argmax, then Hungarian within each cluster to force distinct classes."""
    pred = probs.argmax(1).copy()
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if not (min_size <= len(idx) <= max_size):
            continue
        r, col = linear_sum_assignment(-logp[idx])
        pred[idx[r]] = col
    return pred


def cluster_confidence(labels, pair_prob):
    """Mean within-cluster same-prompt probability, for gating assignment."""
    out = {}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) < 2:
            out[c] = 0.0
            continue
        ii, jj = np.triu_indices(len(idx), k=1)
        out[c] = float(pair_prob[np.ix_(idx, idx)][ii, jj].mean())
    return out
