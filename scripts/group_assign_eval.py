"""Evaluate prompt-cluster recovery + uniqueness-constrained decoding on OOF.

Uses unsupervised clustering of passages (no labels) to recover prompt groups,
then enforces at-most-one-prediction-per-model within each cluster, which
matches the train generation structure (one passage per model per prompt).
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.preprocessing import normalize

DATA = "/Users/owen/Desktop/NameThatLLM"


def cluster_texts(texts, k):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, lowercase=False, max_features=200_000)
    Z = normalize(TruncatedSVD(n_components=256, random_state=0).fit_transform(vec.fit_transform(texts)))
    return KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Z), Z


def hungarian_cluster(probs, idx, classes=18):
    """Enforce distinct classes when cluster <= n_classes, else recursive split."""
    idx = np.asarray(idx)
    sub_pred = np.full(len(idx), -1)
    if len(idx) <= classes:
        r, c = linear_sum_assignment(-np.log(np.clip(probs[idx], 1e-12, 1)))
        sub_pred[r] = c
        return idx, sub_pred
    # split merged cluster into ceil(n/18) parts via KMeans on prob vectors
    parts = int(np.ceil(len(idx) / classes))
    lab = KMeans(n_clusters=parts, n_init=10, random_state=0).fit_predict(
        normalize(np.log(np.clip(probs[idx], 1e-9, 1))))
    out_pred = np.full(len(idx), -1)
    for j in range(parts):
        sel = idx[lab == j]
        if len(sel) == 0:
            continue
        if len(sel) <= classes:
            r, c = linear_sum_assignment(-np.log(np.clip(probs[sel], 1e-12, 1)))
            out_pred[lab == j] = -1
            out_pred[np.where(lab == j)[0][r]] = c
        else:
            out_pred[np.where(lab == j)[0]] = probs[sel].argmax(1)
    return idx, out_pred


def greedy_unique(probs, idx, penalty, order="conf"):
    idx = np.asarray(idx)
    logp = np.log(np.clip(probs[idx], 1e-12, 1))
    if order == "conf":
        conf = logp.max(1)
        order_idx = np.argsort(-conf)
    else:
        order_idx = np.arange(len(idx))
    counts = np.zeros(probs.shape[1])
    pred = np.zeros(len(idx), dtype=int)
    for t in order_idx:
        score = logp[t] - penalty * counts
        c = int(score.argmax())
        pred[t] = c
        counts[c] += 1
    return idx, pred


def main():
    tr = pd.read_csv(f"{DATA}/train.csv")
    texts = tr.text.astype(str).tolist()
    classes = np.sort(tr.model.unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = tr.model.map(ci).to_numpy()
    truth = tr.prompt_id.to_numpy()

    for oof_name in ["oof_char_wb_2_5", "oof_trackA_blend"]:
        try:
            p = np.load(f"{DATA}/work/{oof_name}.npy")
        except FileNotFoundError:
            continue
        p = np.clip(p, 1e-12, 1)
        print(f"\n=== {oof_name} ===")
        base = p.argmax(1)
        print(f"argmax BA={balanced_accuracy_score(y, base):.4f} acc={(y==base).mean():.4f}")

        for k in [150, 160]:
            cl, _ = cluster_texts(texts, k)
            ari = adjusted_rand_score(truth, cl)
            # exact Hungarian (true groups) reference
            pred_true = base.copy()
            for pid, g in tr.groupby("prompt_id").groups.items():
                idx = np.array(list(g))
                if len(idx) == 18:
                    r, c = linear_sum_assignment(-np.log(p[idx]))
                    pred_true[idx[r]] = c
            print(f"k={k} ARI={ari:.3f} true_group_hungarian_BA={balanced_accuracy_score(y, pred_true):.4f}")

            # cluster hungarian
            pred = base.copy()
            for cid in np.unique(cl):
                idx = np.where(cl == cid)[0]
                _, sub = hungarian_cluster(p, idx)
                pred[idx] = sub
            print(f"  cluster_hungarian   BA={balanced_accuracy_score(y, pred):.4f} acc={(y==pred).mean():.4f}")

            # greedy penalties
            for pen in [0.5, 1.0, 2.0, 4.0, 8.0]:
                pred = base.copy()
                for cid in np.unique(cl):
                    idx = np.where(cl == cid)[0]
                    _, sub = greedy_unique(p, idx, pen)
                    pred[idx] = sub
                print(f"  greedy pen={pen:<4} BA={balanced_accuracy_score(y, pred):.4f}")

            # only apply to clusters size in [10,18] - conservative
            pred = base.copy()
            for cid in np.unique(cl):
                idx = np.where(cl == cid)[0]
                if 10 <= len(idx) <= 18:
                    _, sub = hungarian_cluster(p, idx)
                    pred[idx] = sub
            print(f"  hungarian size10-18 BA={balanced_accuracy_score(y, pred):.4f}")


if __name__ == "__main__":
    main()
