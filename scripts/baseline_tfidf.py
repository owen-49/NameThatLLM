"""Quick TF-IDF baselines with prompt-grouped 5-fold CV.

All vectorizers are fit inside each fold (no test-fold leakage).
CV is StratifiedGroupKFold on prompt_id so no prompt appears in both
train and validation folds.
"""
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, classification_report, confusion_matrix

DATA = "/Users/owen/Desktop/NameThatLLM/train.csv"
tr = pd.read_csv(DATA)
X = tr["text"].tolist()
y = tr["model"].to_numpy()
groups = tr["prompt_id"].to_numpy()
classes = np.unique(y)
print(f"n={len(y)} classes={len(classes)} groups={len(np.unique(groups))}")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(cv.split(X, y, groups))

CONFIGS = {
    "char_wb_2_5": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                        sublinear_tf=True, lowercase=False, max_features=300_000),
    "word_1_2_punct": dict(analyzer="word", ngram_range=(1, 2), min_df=2,
                           sublinear_tf=True, lowercase=False,
                           token_pattern=r"\S+", max_features=300_000),
}

for name, vec_kw in CONFIGS.items():
    t0 = time.time()
    oof = np.zeros((len(y), len(classes)))
    for fi, (itr, iva) in enumerate(folds):
        vec = TfidfVectorizer(**vec_kw)
        Xtr = vec.fit_transform([X[i] for i in itr])
        Xva = vec.transform([X[i] for i in iva])
        clf = LogisticRegression(C=10.0, max_iter=1000, tol=1e-4)
        clf.fit(Xtr, y[itr])
        oof[iva] = clf.predict_proba(Xva)
        acc = accuracy_score(y[iva], classes[oof[iva].argmax(1)])
        print(f"  [{name}] fold {fi}: acc={acc:.4f} nfeat={Xtr.shape[1]}")
    pred = classes[oof.argmax(1)]
    ba = balanced_accuracy_score(y, pred)
    acc = accuracy_score(y, pred)
    print(f"[{name}] OOF acc={acc:.4f} balanced_acc={ba:.4f} time={time.time()-t0:.0f}s")
    rep = classification_report(y, pred, labels=classes, zero_division=0, output_dict=True)
    recalls = {c: round(rep[c]["recall"], 3) for c in classes}
    print("  per-class recall:", recalls)
    cm = confusion_matrix(y, pred, labels=classes)
    # top confusions off-diagonal
    off = [(cm[i, j], classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes)) if i != j]
    off.sort(reverse=True)
    print("  top confusions:", [(int(n), a, b) for n, a, b in off[:15]])
    np.save(f"/Users/owen/Desktop/NameThatLLM/work/oof_{name}.npy", oof)
    print()
