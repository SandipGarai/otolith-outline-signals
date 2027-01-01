# %% [markdown]
# # 04 · Species classification with nested, repeated cross-validation
# Design
# * Unit of analysis = one unique otolith image (duplicates removed in step 01).
# * Outer loop: stratified 4-fold CV repeated 25 times (the smallest species
#   has 8 otoliths, so every test fold contains ≥ 2 otoliths per species).
# * Inner loop: stratified 3-fold grid search (balanced accuracy) for the
#   hyper-parameters of each model. Scaling is fitted inside each training
#   fold only.
# * Feature sets (see featuresets.py): hand-crafted (shape indices, EFA,
#   CDFD, all shape, all shape + texture), decomposition (MODWT, CEEMDAN and
#   their combinations, step 09), frozen deep embeddings (step 10) and one
#   fusion set fixed a priori.
# * Models: shrinkage LDA, multinomial logistic regression (L2), RBF-SVM,
#   k-nearest neighbours, random forest; a stratified-random dummy model is the
#   chance baseline.
# * For each repeat the out-of-fold predictions of the 4 folds are pooled and
#   balanced accuracy, accuracy, macro-F1 and Cohen's κ are computed, giving
#   25 values per model × feature set.
#
# Long step (~15–25 min on 16 cores with all feature sets). Set
# OTOLITH_N_JOBS to control cores.

# %%
from __future__ import annotations

import itertools
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from cvdesign import fish_groups, fit, outer_splits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CV_FOLDS, CV_REPEATS, DERIVED, INNER_FOLDS, N_JOBS, SEED
from featuresets import load_feature_sets

warnings.filterwarnings("ignore")

feats, FS = load_feature_sets()
y = feats.species.values
GROUPS = fish_groups(feats.image_id)   # fish = unit of resampling (s12)
CLASSES = np.unique(y)


# %% Model definitions ---------------------------------------------------
def make_models() -> dict:
    inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=SEED)

    def gs(est, grid):
        pipe = Pipeline([("scale", StandardScaler()), ("clf", est)])
        if not grid:
            return pipe
        return GridSearchCV(pipe, {f"clf__{k}": v for k, v in grid.items()}, cv=inner,
                            scoring="balanced_accuracy", n_jobs=1)

    return {
        "Chance (dummy)": gs(DummyClassifier(strategy="stratified", random_state=SEED), None),
        "LDA": gs(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), None),
        "Logistic regression": gs(LogisticRegression(max_iter=5000),
                                  {"C": [0.01, 0.1, 1, 10, 100]}),
        "SVM (RBF)": gs(SVC(kernel="rbf", class_weight="balanced"),
                        {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.003, 0.01, 0.03, 0.1]}),
        "k-NN": gs(KNeighborsClassifier(), {"n_neighbors": [1, 3, 5, 7], "weights": ["uniform", "distance"]}),
        # Random forest is run with standard settings (no inner tuning) to keep
        # the run CPU-friendly; RF is known to be robust to these defaults.
        "Random forest": gs(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                   random_state=SEED, n_jobs=1), None),
    }


MODELS = make_models()
SPLITS = outer_splits(y, GROUPS, CV_REPEATS)


def run_fold(model_name, fs_name, fold_idx):
    tr, te = SPLITS[fold_idx]
    X = FS[fs_name].X
    m = clone(MODELS[model_name])
    if model_name.startswith("Chance"):  # new random guesses in every fold
        m.set_params(clf__random_state=SEED + fold_idx)
    fit(m, X[tr], y[tr], GROUPS[tr])
    best = getattr(m, "best_params_", {})
    proba = m.predict_proba(X[te]) if hasattr(m, "predict_proba") else None
    return model_name, fs_name, fold_idx, te, m.predict(X[te]), best, proba


def metrics(y_true, y_pred) -> dict:
    return dict(balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
                accuracy=accuracy_score(y_true, y_pred),
                macro_f1=f1_score(y_true, y_pred, average="macro"),
                kappa=cohen_kappa_score(y_true, y_pred))


# %% Run all model × feature-set × fold fits -----------------------------
if __name__ == "__main__":
    t0 = time.time()
    jobs = list(itertools.product(MODELS, FS, range(len(SPLITS))))
    out = joblib.Parallel(n_jobs=N_JOBS, verbose=0)(joblib.delayed(run_fold)(*j) for j in jobs)
    print(f"{len(jobs)} outer fits in {time.time() - t0:.0f} s")

    # Pool predictions per repeat
    pred_rows, score_rows, param_rows = [], [], []
    for model_name, fs_name, f, te, pred, best, proba in out:
        rep = f // CV_FOLDS
        for n_, (i, p) in enumerate(zip(te, pred)):
            pr = proba[n_] if proba is not None else [np.nan] * len(CLASSES)
            pred_rows.append((model_name, fs_name, rep, feats.image_id[i], GROUPS[i], y[i], p, *pr))
        param_rows.append(dict(model=model_name, feature_set=fs_name, fold=f,
                               **{k.replace("clf__", ""): str(v) for k, v in best.items()}))
    preds = pd.DataFrame(pred_rows, columns=["model", "feature_set", "repeat", "image_id", "fish_id",
                                             "observed", "predicted", *[f"p_{c}" for c in CLASSES]])
    preds.to_csv(DERIVED / "cv_predictions.csv", index=False)
    pd.DataFrame(param_rows).to_csv(DERIVED / "cv_selected_hyperparameters.csv", index=False)

    for (m, fs, r), d in preds.groupby(["model", "feature_set", "repeat"]):
        score_rows.append(dict(model=m, feature_set=fs, repeat=r, **metrics(d.observed, d.predicted)))
    scores = pd.DataFrame(score_rows)
    scores.to_csv(DERIVED / "cv_scores_by_repeat.csv", index=False)

    # Fold-level balanced accuracy (for the corrected resampled t-test)
    fold_rows = []
    for model_name, fs_name, f, te, pred, *_ in out:
        fold_rows.append(dict(model=model_name, feature_set=fs_name, fold=f,
                              balanced_accuracy=balanced_accuracy_score(y[te], pred)))
    pd.DataFrame(fold_rows).to_csv(DERIVED / "cv_scores_by_fold.csv", index=False)

    summ = (scores.groupby(["feature_set", "model"])
            .agg(**{f"{k}_{s}": (k, fn) for k in ("balanced_accuracy", "accuracy", "macro_f1", "kappa")
                    for s, fn in (("mean", "mean"), ("sd", "std"))})
            .reset_index().sort_values("balanced_accuracy_mean", ascending=False))
    summ.insert(1, "family", summ.feature_set.map({k: v.family for k, v in FS.items()}))
    summ.to_csv(DERIVED / "cv_summary.csv", index=False)

    # Fish-level prediction: mean class probability of the otoliths of a fish
    pcols = [f"p_{c}" for c in CLASSES]
    fish_rows = []
    for (m, fs, r), d in preds.dropna(subset=pcols).groupby(["model", "feature_set", "repeat"]):
        f_ = d.groupby("fish_id").agg(observed=("observed", "first"), **{c: (c, "mean") for c in pcols})
        f_["predicted"] = CLASSES[f_[pcols].values.argmax(1)]
        fish_rows.append(dict(model=m, feature_set=fs, repeat=r, n_fish=len(f_),
                              balanced_accuracy=balanced_accuracy_score(f_.observed, f_.predicted)))
    fl = pd.DataFrame(fish_rows)
    fl.to_csv(DERIVED / "cv_scores_fish_level_by_repeat.csv", index=False)
    (fl.groupby(["feature_set", "model"]).balanced_accuracy.agg(["mean", "std"])
     .rename(columns={"mean": "balanced_accuracy_mean", "std": "balanced_accuracy_sd"}).reset_index()
     .to_csv(DERIVED / "cv_summary_fish_level.csv", index=False))
    print(summ[["feature_set", "model", "balanced_accuracy_mean", "balanced_accuracy_sd",
                "macro_f1_mean", "kappa_mean"]].round(3).to_string(index=False))
