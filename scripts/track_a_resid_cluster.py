"""Track A residual model evaluated on the deployment path.

Training uses true prompt-group means (available in train). Validation uses
unsupervised cluster means (available at test time), simulating inference.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings("ignore")

DATA = "/Users/owen/Desktop/NameThatLLM"
tr = pd.read_csv(f"{DATA}/train.csv")
texts = tr.text.astype(str).tolist()
classes = np.sort(tr.model.unique()); ci = {c: i for i, c in enumerate(classes)}
y = tr.model.map(ci).to_numpy(); pid = tr.prompt_id.to_numpy()
n = len(y)

# unsupervised clustering used for both residualization and assignment
vec_all = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, lowercase=False, max_features=200_000)
Z_all = normalize(TruncatedSVD(n_components=256, random_state=0).fit_transform(
    vec_all.fit_transform(texts)))
clus = KMeans(n_clusters=160, n_init=10, random_state=0).fit_predict(Z_all)

folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts, y, pid))
DIMS = 512
oof = np.zeros((n, 18))
for fi, (itr, iva) in enumerate(folds):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                          sublinear_tf=True, lowercase=False, max_features=300_000)
    Xtr = vec.fit_transform([texts[i] for i in itr])
    Xva = vec.transform([texts[i] for i in iva])
    svd = TruncatedSVD(n_components=DIMS, random_state=0)
    Ztr = normalize(svd.fit_transform(Xtr)); Zva = normalize(svd.transform(Xva))
    # train: true prompt mean
    for g in np.unique(pid[itr]):
        m = pid[itr] == g
        Ztr[m] -= Ztr[m].mean(0)
    # val: recovered cluster mean (restricted to val indices)
    for c in np.unique(clus[iva]):
        m = clus[iva] == c
        Zva[m] -= Zva[m].mean(0)
    Ztr = normalize(Ztr); Zva = normalize(Zva)
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(Ztr, y[itr])
    oof[iva] = clf.predict_proba(Zva)
    print(f"fold {fi} done", flush=True)

np.save(f"{DATA}/work/oof_resid_cluster.npy", oof)
print("argmax BA", round(balanced_accuracy_score(y, oof.argmax(1)), 4))
pred = oof.argmax(1)
for c in np.unique(clus):
    idx = np.where(clus == c)[0]
    if 2 <= len(idx) <= 18:
        r, cc = linear_sum_assignment(-np.log(np.clip(oof[idx], 1e-12, 1)))
        pred[idx[r]] = cc
print("assign BA", round(balanced_accuracy_score(y, pred), 4))
