# %% [markdown]
# # 06 · Evaluation of the selected model
# Uses the cross-validation outputs of step 04.
# 1. **Model comparison** – Nadeau–Bengio corrected resampled t-test of the
#    fold-level balanced accuracy of each model × feature set against the best
#    shape-only model (Holm correction).
# 2. **Permutation test** – is the selected model better than chance? Labels
#    are permuted 200 times and the full repeated CV is re-run (5 repeats per
#    permutation for speed).
# 3. **Confusion matrix and per-species metrics** – pooled over the 25 repeats.
# 4. **Feature importance** – out-of-fold permutation importance (drop in
#    balanced accuracy when a feature, or a whole feature set, is shuffled in
#    the test fold), averaged over all outer folds.
# 5. **Leakage check** – the same CV run on all 91 supplied images, i.e.
#    keeping the duplicated photographs, to show how duplicates inflate
#    accuracy.

# %%
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests

from config import CV_FOLDS, CV_REPEATS, DERIVED, MODEL_DIR, N_JOBS, N_PERMUTATIONS, SEED, rng
from cvdesign import fit, outer_splits
from s04_classification import FS, GROUPS, MODELS, SPLITS, feats, y

warnings.filterwarnings("ignore")

summ = pd.read_csv(DERIVED / "cv_summary.csv")
fold = pd.read_csv(DERIVED / "cv_scores_by_fold.csv")
preds = pd.read_csv(DERIVED / "cv_predictions.csv")

# Selected model: best mean balanced accuracy among shape-only feature sets
# (the study's objectives concern shape; texture is reported as an extension).
# This step evaluates the best *hand-crafted shape* model in depth (step 13
# compares it with the decomposition and deep-learning feature sets).
shape_only = summ[summ.feature_set.isin(["Shape indices", "EFA", "CDFD", "All shape"])
                  & ~summ.model.str.startswith("Chance")]
best = shape_only.iloc[0]
BEST_MODEL, BEST_FS = best.model, best.feature_set
pd.DataFrame([dict(model=BEST_MODEL, feature_set=BEST_FS)]).to_csv(DERIVED / "selected_model.csv", index=False)
print("Selected:", BEST_MODEL, "|", BEST_FS)

# %% 1. Corrected resampled t-test (Nadeau & Bengio 2003) ---------------
n_tr = len(SPLITS[0][0]); n_te = len(SPLITS[0][1]); J = len(SPLITS)
ref = fold.query("model == @BEST_MODEL and feature_set == @BEST_FS").sort_values("fold").balanced_accuracy.values
rows = []
HAND = ["Shape indices", "EFA", "CDFD", "All shape", "All shape + texture"]
for (m, fs), d in fold[fold.feature_set.isin(HAND)].groupby(["model", "feature_set"]):
    if (m, fs) == (BEST_MODEL, BEST_FS):
        continue
    diff = ref - d.sort_values("fold").balanced_accuracy.values
    var = diff.var(ddof=1)
    t = diff.mean() / np.sqrt((1 / J + n_te / n_tr) * var) if var > 0 else np.inf
    rows.append(dict(model=m, feature_set=fs, mean_difference=diff.mean(), t=t,
                     p=2 * stats.t.sf(abs(t), J - 1)))
cmp_ = pd.DataFrame(rows)
cmp_["p_holm"] = multipletests(cmp_.p, method="holm")[1]
cmp_.sort_values("mean_difference").to_csv(DERIVED / "model_comparison_corrected_ttest.csv", index=False)

# %% 2. Permutation test --------------------------------------------------
X = FS[BEST_FS].X
est = MODELS[BEST_MODEL]


def cv_bacc(labels, seed, repeats):
    spl = outer_splits(labels, GROUPS, repeats, seed)
    out = []
    for r in range(repeats):
        pred = np.empty(len(labels), dtype=object)
        for tr, te in spl[r * CV_FOLDS:(r + 1) * CV_FOLDS]:
            pred[te] = fit(clone(est), X[tr], labels[tr], GROUPS[tr]).predict(X[te])
        out.append(balanced_accuracy_score(labels, pred))
    return np.mean(out)


g = rng(SEED + 1)
obs = cv_bacc(y, SEED, 5)
# labels are permuted between fish (both otoliths of a fish keep one label)
fish_ids, fish_idx = np.unique(GROUPS, return_inverse=True)
fish_lab = pd.Series(y).groupby(fish_idx).first().values
perm_y = [g.permutation(fish_lab)[fish_idx] for _ in range(N_PERMUTATIONS)]
null = np.array(joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(cv_bacc)(py, SEED, 5) for py in perm_y))
p_perm = (1 + (null >= obs).sum()) / (N_PERMUTATIONS + 1)
pd.DataFrame(dict(null_balanced_accuracy=null)).to_csv(DERIVED / "permutation_null.csv", index=False)
pd.DataFrame([dict(observed=obs, null_mean=null.mean(), null_sd=null.std(), null_max=null.max(),
                   p=p_perm, permutations=N_PERMUTATIONS)]).to_csv(DERIVED / "permutation_test.csv", index=False)
print(f"Permutation test: observed {obs:.3f}, null {null.mean():.3f}±{null.std():.3f}, p={p_perm:.4f}")

# %% 3. Confusion matrix and per-species metrics -------------------------
bp = preds.query("model == @BEST_MODEL and feature_set == @BEST_FS")
labels = sorted(np.unique(y))
cm = confusion_matrix(bp.observed, bp.predicted, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(DERIVED / "confusion_matrix_counts.csv")
rep = classification_report(bp.observed, bp.predicted, labels=labels, output_dict=True)
per = pd.DataFrame({s: rep[s] for s in labels}).T.rename(columns={"recall": "sensitivity"})
per["n_otoliths"] = pd.Series(y).value_counts().reindex(labels).values
per[["n_otoliths", "precision", "sensitivity", "f1-score"]].to_csv(DERIVED / "per_species_metrics.csv")
# Otoliths most often misclassified
mis = (bp.assign(wrong=bp.observed != bp.predicted).groupby(["image_id", "observed"])
       .agg(error_rate=("wrong", "mean"),
            most_common_prediction=("predicted", lambda s: s.value_counts().index[0]))
       .reset_index().query("error_rate > 0").sort_values("error_rate", ascending=False))
mis.to_csv(DERIVED / "misclassified_otoliths.csv", index=False)


# %% 4. Out-of-fold permutation importance -------------------------------
cols = FS[BEST_FS].columns
fs_map = pd.read_csv(DERIVED / "feature_sets.csv").set_index("feature").feature_set
groups = {g_: [cols.index(c) for c in cols if fs_map[c] == g_] for g_ in fs_map[cols].unique()}
N_SHUF = 10


def fold_importance(k):
    tr, te = SPLITS[k]
    m = fit(clone(est), X[tr], y[tr], GROUPS[tr])
    base = balanced_accuracy_score(y[te], m.predict(X[te]))
    gg = rng(SEED + 100 + k)
    feat_drop = np.zeros(len(cols))
    for j in range(len(cols)):
        s = 0
        for _ in range(N_SHUF):
            Xp = X[te].copy(); Xp[:, j] = gg.permutation(Xp[:, j])
            s += base - balanced_accuracy_score(y[te], m.predict(Xp))
        feat_drop[j] = s / N_SHUF
    grp_drop = {}
    for name, idx in groups.items():
        s = 0
        for _ in range(N_SHUF):
            Xp = X[te].copy(); perm = gg.permutation(len(te)); Xp[:, idx] = Xp[perm][:, idx]
            s += base - balanced_accuracy_score(y[te], m.predict(Xp))
        grp_drop[name] = s / N_SHUF
    return feat_drop, grp_drop


res = joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(fold_importance)(k) for k in range(len(SPLITS)))
fi = np.array([r[0] for r in res])
pd.DataFrame(dict(feature=cols, feature_set=fs_map[cols].values, importance_mean=fi.mean(0),
                  importance_sd=fi.std(0))).sort_values("importance_mean", ascending=False
                                                       ).to_csv(DERIVED / "feature_importance.csv", index=False)
gi = pd.DataFrame([r[1] for r in res])
pd.DataFrame(dict(feature_set=gi.columns, importance_mean=gi.mean().values,
                  importance_sd=gi.std().values)).sort_values("importance_mean", ascending=False
                                                             ).to_csv(DERIVED / "feature_set_importance.csv", index=False)

# Final model on all data, and LDA ordination scores (eigen solver with the
# same shrinkage, on standardised features) for the ordination figure.
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

final = fit(clone(est), X, y, GROUPS)
joblib.dump(final, MODEL_DIR / "final_model.joblib")
Zs = StandardScaler().fit_transform(X)
ld = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Zs, y)
sc = ld.transform(Zs)
pd.DataFrame(dict(image_id=feats.image_id, species=y, LD1=sc[:, 0], LD2=sc[:, 1])
             ).to_csv(DERIVED / "lda_scores.csv", index=False)
pd.DataFrame(dict(axis=[f"LD{i + 1}" for i in range(sc.shape[1])],
                  explained=ld.explained_variance_ratio_[:sc.shape[1]])
             ).to_csv(DERIVED / "lda_variance.csv", index=False)

# %% 5. Leakage check with the duplicated images kept ----------------------
man = pd.read_csv(DERIVED / "image_manifest.csv")
man = man[man.excluded.fillna("") == ""]          # duplicates kept, excluded otoliths out
fidx = feats.set_index("otolith_id")
Xall = fidx.loc[man.otolith_id, FS[BEST_FS].columns].values
yall = man.species.values
rows = []
for r in range(CV_REPEATS):
    cv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=1, random_state=SEED + r)
    pred = np.empty(len(yall), dtype=object)
    for tr, te in cv.split(Xall, yall):
        pred[te] = clone(est).fit(Xall[tr], yall[tr]).predict(Xall[te])
    rows.append(dict(data=f"All {len(yall)} images (copies kept, images split at random)", repeat=r,
                     balanced_accuracy=balanced_accuracy_score(yall, pred)))
lk = pd.DataFrame(rows)
dedup = pd.read_csv(DERIVED / "cv_scores_by_repeat.csv").query(
    "model == @BEST_MODEL and feature_set == @BEST_FS")[["repeat", "balanced_accuracy"]]
lk = pd.concat([lk, dedup.assign(data=f"{len(y)} otoliths, split by fish (main design)")], ignore_index=True)
lk.to_csv(DERIVED / "leakage_check.csv", index=False)
print(lk.groupby("data").balanced_accuracy.agg(["mean", "std"]).round(3))
