# %% [markdown]
# # 13 · Comparison of method families
# Brings together the cross-validated results of
# * hand-crafted shape features (step 04),
# * MODWT/CEEMDAN decomposition features (steps 09 + 04),
# * frozen deep embeddings (steps 10 + 04), RGB versus silhouette input,
# * end-to-end fine-tuning (step 11),
# and tests each against the best hand-crafted shape model with the
# Nadeau–Bengio corrected resampled t-test on the identical outer splits.
# Also: Kruskal–Wallis tests for the decomposition features and the paired
# RGB − silhouette difference for each pretrained backbone.

# %%
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
from statsmodels.stats.multitest import multipletests

from config import CV_FOLDS, CV_REPEATS, DERIVED
from featuresets import load_feature_sets

feats, FS = load_feature_sets()
fam = {k: v.family for k, v in FS.items()}
summ = pd.read_csv(DERIVED / "cv_summary.csv")
fold = pd.read_csv(DERIVED / "cv_scores_by_fold.csv")
rep = pd.read_csv(DERIVED / "cv_scores_by_repeat.csv")
sel = pd.read_csv(DERIVED / "selected_model.csv").iloc[0]
real = summ[~summ.model.str.startswith("Chance")].copy()
real["family"] = real.feature_set.map(fam)

# Fine-tuning results expressed in the same format
ft_path = DERIVED / "finetune_scores_by_repeat.csv"
if ft_path.exists():
    ft = pd.read_csv(ft_path)
    ft_f = pd.read_csv(DERIVED / "finetune_scores_by_fold.csv")
    for v, d in ft.groupby("input"):
        name = f"ConvNeXt-T fine-tuned ({v})"
        real = pd.concat([real, pd.DataFrame([dict(
            feature_set=name, model="End-to-end", family="Deep (fine-tuned)",
            balanced_accuracy_mean=d.balanced_accuracy.mean(), balanced_accuracy_sd=d.balanced_accuracy.std(),
            macro_f1_mean=d.macro_f1.mean(), macro_f1_sd=d.macro_f1.std(),
            kappa_mean=d.kappa.mean(), kappa_sd=d.kappa.std())])], ignore_index=True)
        fold = pd.concat([fold, ft_f[ft_f.input == v].assign(model="End-to-end", feature_set=name)
                          [["model", "feature_set", "fold", "balanced_accuracy"]]], ignore_index=True)

# %% Best classifier for every feature set, and best per family -----------------
best_set = real.loc[real.groupby("feature_set").balanced_accuracy_mean.idxmax()]
best_set = best_set.sort_values(["family", "balanced_accuracy_mean"], ascending=[True, False])
best_set.to_csv(DERIVED / "best_model_per_feature_set.csv", index=False)
best_fam = best_set.loc[best_set.groupby("family").balanced_accuracy_mean.idxmax()]
best_fam.to_csv(DERIVED / "best_per_family.csv", index=False)

# %% Corrected resampled t-test against the reference hand-crafted model ------
J = CV_FOLDS * CV_REPEATS
n = len(feats)
n_te = n / CV_FOLDS
n_tr = n - n_te
ref = fold.query("model == @sel.model and feature_set == @sel.feature_set").sort_values("fold")
ref = ref.balanced_accuracy.values
rows = []
for _, r in best_set.iterrows():
    if (r.model, r.feature_set) == (sel.model, sel.feature_set):
        continue
    other = fold.query("model == @r.model and feature_set == @r.feature_set").sort_values("fold")
    k = len(other)
    d = other.balanced_accuracy.values - ref[:k]
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_te / n_tr) * var) if var > 0 else 0.0
    rows.append(dict(feature_set=r.feature_set, model=r.model, family=r.family,
                     difference_vs_reference=d.mean(), t=t, p=2 * stats.t.sf(abs(t), k - 1), folds=k))
cmp_ = pd.DataFrame(rows)
cmp_["p_holm"] = multipletests(cmp_.p, method="holm")[1]
cmp_.sort_values("difference_vs_reference", ascending=False).to_csv(
    DERIVED / "family_comparison_corrected_ttest.csv", index=False)

# %% RGB versus silhouette for each frozen backbone -------------------------
deep = real[real.family == "Deep (frozen)"].copy()
deep["backbone"] = deep.feature_set.str.replace(r" \((RGB|silhouette)\)$", "", regex=True)
deep["input"] = deep.feature_set.str.extract(r"\((RGB|silhouette)\)$")[0]
bb = deep.loc[deep.groupby("feature_set").balanced_accuracy_mean.idxmax()]
piv = bb.pivot(index="backbone", columns="input", values="balanced_accuracy_mean")
piv["RGB_minus_silhouette"] = piv["RGB"] - piv["silhouette"]
piv.reset_index().to_csv(DERIVED / "deep_rgb_vs_silhouette.csv", index=False)

# %% Kruskal–Wallis for the decomposition features ---------------------------
dec_cols = [c for c in pd.read_csv(DERIVED / "features_decomposition.csv").columns
            if c.startswith(("modwt_", "ceemdan_")) and c != "ceemdan_n_imfs"]
dec = feats[["image_id", "species"]].merge(pd.read_csv(DERIVED / "features_decomposition.csv")
                                           .drop(columns=["species", "otolith_id"]), on="image_id")
k_, n_ = dec.species.nunique(), len(dec)
kw = []
for c in dec_cols:
    H, p = stats.kruskal(*[g[c].values for _, g in dec.groupby("species")])
    kw.append(dict(feature=c, H=H, p=p, epsilon2=(H - k_ + 1) / (n_ - k_)))
kw = pd.DataFrame(kw)
kw["p_fdr"] = multipletests(kw.p, method="fdr_bh")[1]
kw.sort_values("epsilon2", ascending=False).to_csv(DERIVED / "kruskal_wallis_decomposition.csv", index=False)
dec.groupby("species")[dec_cols].median().to_csv(DERIVED / "decomposition_medians_by_species.csv")

# %% Confusion matrix of the overall best configuration ------------------------
top = best_set.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
if top.model == "End-to-end":
    p = pd.read_csv(DERIVED / "finetune_predictions.csv")
    p = p[p.input == top.feature_set.split("(")[1].rstrip(")")]
else:
    p = pd.read_csv(DERIVED / "cv_predictions.csv").query("model == @top.model and feature_set == @top.feature_set")
labels = sorted(feats.species.unique())
pd.DataFrame(confusion_matrix(p.observed, p.predicted, labels=labels), index=labels, columns=labels
             ).to_csv(DERIVED / "confusion_matrix_overall_best.csv")
pd.DataFrame([dict(feature_set=top.feature_set, model=top.model, family=top.family)]
             ).to_csv(DERIVED / "overall_best.csv", index=False)
# best decomposition configuration (shape-only, best of the new route)
dtop = best_set[best_set.family == "Decomposition"].sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
pdc = pd.read_csv(DERIVED / "cv_predictions.csv").query("model == @dtop.model and feature_set == @dtop.feature_set")
pd.DataFrame(confusion_matrix(pdc.observed, pdc.predicted, labels=labels), index=labels, columns=labels
             ).to_csv(DERIVED / "confusion_matrix_decomposition_best.csv")
pd.DataFrame([dict(feature_set=dtop.feature_set, model=dtop.model)]).to_csv(DERIVED / "decomposition_best.csv", index=False)

print(best_fam[["family", "feature_set", "model", "balanced_accuracy_mean", "balanced_accuracy_sd"]].round(3))
print(cmp_.sort_values("difference_vs_reference", ascending=False).round(3).head(12).to_string(index=False))
print(piv.round(3))
print(kw.sort_values("epsilon2", ascending=False).head(8).round(3).to_string(index=False))
