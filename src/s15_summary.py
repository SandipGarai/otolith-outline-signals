# %% [markdown]
# # 15 · One summary file with every reported number
# Collects every number quoted in the text into results/summary.json, so
# every figure, table and report reads identical values and
# nothing is typed by hand.

# %%
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import (CV_FOLDS, CV_REPEATS, DERIVED, EXCLUDED_IMAGES, EXCLUSION_REASON, INNER_FOLDS, N_CDFD, N_HARMONICS,
                    N_PERMUTATIONS, RESULTS, SPECIES, SPECIES_FAMILY, SPECIES_NAMES)

D = lambda f: pd.read_csv(DERIVED / f)  # noqa: E731


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


S: dict = {"species": {c: dict(name=SPECIES_NAMES[c], family=SPECIES_FAMILY[c]) for c in SPECIES}}

# Data audit ---------------------------------------------------------------------
a = D("data_audit_summary.csv").set_index("species")
man = D("image_manifest.csv")
thr = D("duplicate_thresholds.csv").iloc[0]
S["data"] = dict(
    n_images=int(a.loc["Total", "images_supplied"]), n_unique=int(a.loc["Total", "unique_otoliths"]),
    n_duplicates=int(a.loc["Total", "duplicates_removed"]),
    n_excluded=int(a.loc["Total", "excluded"]), n_otoliths=int(a.loc["Total", "otoliths_analysed"]),
    per_species={c: dict(supplied=int(a.loc[c, "images_supplied"]), unique=int(a.loc[c, "unique_otoliths"]),
                         analysed=int(a.loc[c, "otoliths_analysed"])) for c in SPECIES},
    image_sizes=[f"{w} × {h}" for w, h in man[["width", "height"]].drop_duplicates().values],
    dup_max_mad=r3(thr.max_mad_within_duplicates), distinct_min_mad=r3(thr.min_mad_between_distinct_images),
    excluded=EXCLUDED_IMAGES, exclusion_reason=EXCLUSION_REASON)
S["design"] = dict(cv_folds=CV_FOLDS, cv_repeats=CV_REPEATS, inner_folds=INNER_FOLDS,
                   n_outer_splits=CV_FOLDS * CV_REPEATS, n_permutations=N_PERMUTATIONS,
                   n_harmonics=N_HARMONICS, n_cdfd=N_CDFD)
fs = D("feature_sets.csv").feature_set.value_counts().to_dict()
S["features"] = {k: int(v) for k, v in fs.items()}

# Statistics ---------------------------------------------------------------------
kw = D("kruskal_wallis.csv")
pm = D("permanova.csv").set_index("test")
pw = D("permanova_pairwise.csv").sort_values("R2")
pv, lv = D("pca_variance.csv"), D("lda_variance.csv")
kwd = D("kruskal_wallis_decomposition.csv")
S["stats"] = dict(
    kw_sig=int((kw.p_fdr < 0.05).sum()), kw_n=len(kw), kw_top=kw.iloc[0].feature, kw_top_eps=r3(kw.epsilon2.iloc[0]),
    kw_dec_sig=int((kwd.p_fdr < 0.05).sum()), kw_dec_n=len(kwd), kw_dec_top=kwd.iloc[0].feature,
    kw_dec_top_eps=r3(kwd.epsilon2.iloc[0]),
    permanova_F=r3(pm.loc["PERMANOVA", "value"]), permanova_R2=r3(pm.loc["PERMANOVA", "R2"]),
    permanova_p=r3(pm.loc["PERMANOVA", "p"]), permanova_perm=int(pm.loc["PERMANOVA", "permutations"]),
    disp_F=r3(pm.loc["Dispersion (PERMDISP)", "value"]), disp_p=r3(pm.loc["Dispersion (PERMDISP)", "p"]),
    pair_min=pw.pair.iloc[0], pair_min_R2=r3(pw.R2.iloc[0]), pair_max=pw.pair.iloc[-1],
    pair_max_R2=r3(pw.R2.iloc[-1]), pair_max_p=r3(pw.p_holm.max()),
    pc1=r3(pv.explained[0]), pc2=r3(pv.explained[1]), ld1=r3(lv.explained[0]), ld2=r3(lv.explained[1]))

# Classification (hand-crafted reference) ------------------------------------------
cv = D("cv_summary.csv")
sel = D("selected_model.csv").iloc[0]


def row(m, f):
    r = cv.query("model == @m and feature_set == @f").iloc[0]
    return dict(model=m, feature_set=f, bacc=r3(r.balanced_accuracy_mean), bacc_sd=r3(r.balanced_accuracy_sd),
                acc=r3(r.accuracy_mean), f1=r3(r.macro_f1_mean), kappa=r3(r.kappa_mean))


S["reference"] = row(sel.model, sel.feature_set)
ch = cv[cv.model.str.startswith("Chance")]
S["chance"] = dict(bacc=r3(ch.balanced_accuracy_mean.mean()), bacc_sd=r3(ch.balanced_accuracy_sd.mean()))
pt = D("permutation_test.csv").iloc[0]
S["permutation"] = dict(observed=r3(pt.observed), null_mean=r3(pt.null_mean), null_sd=r3(pt.null_sd),
                        null_max=r3(pt.null_max), p=r3(pt.p))
ps = D("per_species_metrics.csv").rename(columns={"Unnamed: 0": "sp"}).set_index("sp")
S["per_species"] = {c: dict(sensitivity=r3(ps.loc[c, "sensitivity"]), precision=r3(ps.loc[c, "precision"]))
                    for c in ps.index}
gi = D("feature_set_importance.csv").set_index("feature_set").importance_mean
fi = D("feature_importance.csv")
S["importance"] = dict(sets={k: r3(v) for k, v in gi.items()},
                       top=[dict(feature=r.feature, value=r3(r.importance_mean)) for _, r in fi.head(6).iterrows()])
lk = D("leakage_check.csv").groupby("data").balanced_accuracy.agg(["mean", "std"])
dup = lk[lk.index.str.startswith("All")].iloc[0]
S["leakage"] = dict(bacc_with_duplicates=r3(dup["mean"]), sd=r3(dup["std"]),
                    inflation=r3(dup["mean"] - S["reference"]["bacc"]))
mis = D("misclassified_otoliths.csv")
S["misclassified"] = dict(n_ever=len(mis), always=[dict(image=r.image_id, observed=r.observed,
                                                       predicted=r.most_common_prediction)
                                                  for _, r in mis[mis.error_rate >= 0.999].iterrows()])
cm = D("confusion_matrix_counts.csv").set_index("Unnamed: 0")
cmp_ = cm.div(cm.sum(axis=1), axis=0)
S["confusion_reference"] = {o: {p: r3(cmp_.loc[o, p]) for p in cmp_.columns} for o in cmp_.index}

# Method families -------------------------------------------------------------------
bs = D("best_model_per_feature_set.csv")
S["feature_sets"] = [dict(feature_set=r.feature_set, family=r.family, model=r.model,
                          bacc=r3(r.balanced_accuracy_mean), bacc_sd=r3(r.balanced_accuracy_sd),
                          f1=r3(r.macro_f1_mean), kappa=r3(r.kappa_mean)) for _, r in bs.iterrows()]
bf = D("best_per_family.csv")
S["best_per_family"] = {r.family: dict(feature_set=r.feature_set, model=r.model, bacc=r3(r.balanced_accuracy_mean),
                                       bacc_sd=r3(r.balanced_accuracy_sd), kappa=r3(r.kappa_mean))
                        for _, r in bf.iterrows()}
ob = D("overall_best.csv").iloc[0]
S["overall_best"] = dict(feature_set=ob.feature_set, model=ob.model, family=ob.family,
                         bacc=r3(bs.set_index("feature_set").loc[ob.feature_set, "balanced_accuracy_mean"]),
                         bacc_sd=r3(bs.set_index("feature_set").loc[ob.feature_set, "balanced_accuracy_sd"]))
fc = D("family_comparison_corrected_ttest.csv")
S["family_tests"] = [dict(feature_set=r.feature_set, model=r.model, family=r.family,
                          diff=r3(r.difference_vs_reference), t=r3(r.t), p_holm=r3(r.p_holm))
                     for _, r in fc.iterrows()]
S["n_better_sig"] = int(((fc.difference_vs_reference > 0) & (fc.p_holm < 0.05)).sum())
S["n_worse_sig"] = int(((fc.difference_vs_reference < 0) & (fc.p_holm < 0.05)).sum())
rv = D("deep_rgb_vs_silhouette.csv")
S["rgb_vs_silhouette"] = [dict(backbone=r.backbone, rgb=r3(r.RGB), silhouette=r3(r.silhouette),
                               diff=r3(r.RGB_minus_silhouette)) for _, r in rv.iterrows()]
S["rgb_minus_sil_mean"] = r3(rv.RGB_minus_silhouette.mean())
pmod = D("pretrained_models.csv")
S["pretrained"] = pmod.to_dict(orient="records")
S["deep_env"] = D("deep_environment.csv").iloc[0].to_dict()
ftset = DERIVED / "finetune_settings.csv"
if ftset.exists():
    S["finetune_settings"] = D("finetune_settings.csv").iloc[0].to_dict()
cmo = D("confusion_matrix_overall_best.csv").set_index("Unnamed: 0")
cmo = cmo.div(cmo.sum(axis=1), axis=0)
S["confusion_overall_best"] = {o: {p: r3(cmo.loc[o, p]) for p in cmo.columns} for o in cmo.index}

cmd = D("confusion_matrix_decomposition_best.csv").set_index("Unnamed: 0")
cmd = cmd.div(cmd.sum(axis=1), axis=0)
S["confusion_decomposition"] = {o: {p: r3(cmd.loc[o, p]) for p in cmd.columns} for o in cmd.index}
db = D("decomposition_best.csv").iloc[0]
S["decomposition_best"] = row(db.model, db.feature_set)
S["modwt_only"] = row("LDA", "MODWT")
S["ceemdan_only"] = row("LDA", "CEEMDAN")
S["deep_best_silhouette"] = max((r for r in S["feature_sets"] if r["feature_set"].endswith("(silhouette)")),
                                key=lambda r: r["bacc"])
S["modwt_ceemdan"] = row("LDA", "MODWT + CEEMDAN")
_mc = cv[(cv.feature_set == "MODWT + CEEMDAN") & ~cv.model.str.startswith("Chance")].sort_values("balanced_accuracy_mean").iloc[-1]
S["modwt_ceemdan_best"] = row(_mc.model, _mc.feature_set)
S["deep_best_sil_frozen"] = max((r for r in S["feature_sets"] if r["feature_set"].endswith("(silhouette)")
                                 and r["family"] == "Deep (frozen)"), key=lambda r: r["bacc"])
S["deep_best_rgb_frozen"] = max((r for r in S["feature_sets"] if r["feature_set"].endswith("(RGB)")
                                 and r["family"] == "Deep (frozen)"), key=lambda r: r["bacc"])
ftr = {r["feature_set"]: r for r in S["feature_sets"] if r["family"] == "Deep (fine-tuned)"}
S["finetune"] = {("rgb" if "RGB" in k else "silhouette"): v for k, v in ftr.items()}
# Growth zones ------------------------------------------------------------------------
go = D("growth_zone_overall.csv").iloc[0]
gsx = D("growth_zone_species_summary.csv").set_index("species")
S["growth"] = dict(median_agreement=r3(go.median_agreement), share_ge_half=r3(go.share_agreement_ge_0_5),
                   median_iqr=r3(go.median_iqr), neighbour_corr=r3(go.median_neighbour_corr),
                   corr_90=r3(go.median_corr_90deg),
                   rho={c: r3(gsx.loc[c, "spearman_rho_size_bands"]) for c in gsx.index},
                   p={c: r3(gsx.loc[c, "p_size_bands"]) for c in gsx.index},
                   n={c: int(gsx.loc[c, "n"]) for c in gsx.index})

S["n_feature_sets"] = len([r for r in S["feature_sets"] if r["family"] != "Deep (fine-tuned)"])
S["n_configs"] = len(cv[~cv.model.str.startswith("Chance")])
ok = [r for r in S["family_tests"]]
S["max_abs_diff"] = r3(max(abs(r["diff"]) for r in ok if r["family"] != "Deep (fine-tuned)" and r["diff"] > -0.05))
S["min_p_holm"] = r3(min(r["p_holm"] for r in ok))

# Sensitivity of the decomposition features to their settings (s16)
wpath, cpath = DERIVED / "wavelet_sensitivity.csv", DERIVED / "ceemdan_sensitivity.csv"
if wpath.exists():
    w = pd.read_csv(wpath)
    wm, wc = w[w.feature_set == "MODWT"], w[w.feature_set == "MODWT + CEEMDAN"]
    smooth = wm[wm.wavelet != "haar"]
    S["sens_wavelet"] = dict(
        n_settings=int(len(wm)), n_wavelets=int(w.wavelet.nunique()),
        levels=sorted(int(v) for v in w.levels.unique()),
        modwt_min=r3(wm.balanced_accuracy_mean.min()), modwt_max=r3(wm.balanced_accuracy_mean.max()),
        modwt_smooth_min=r3(smooth.balanced_accuracy_mean.min()),
        modwt_haar_max=r3(wm[wm.wavelet == "haar"].balanced_accuracy_mean.max()),
        comb_min=r3(wc.balanced_accuracy_mean.min()), comb_max=r3(wc.balanced_accuracy_mean.max()),
        comb_median=r3(wc.balanced_accuracy_mean.median()))
if cpath.exists():
    c = pd.read_csv(cpath)
    cc, cb = c[c.feature_set == "CEEMDAN"], c[c.feature_set == "MODWT + CEEMDAN"]
    S["sens_ceemdan"] = dict(
        noise=[float(v) for v in c.noise_amplitude.unique()],
        ceemdan_min=r3(cc.balanced_accuracy_mean.min()), ceemdan_max=r3(cc.balanced_accuracy_mean.max()),
        comb_min=r3(cb.balanced_accuracy_mean.min()), comb_max=r3(cb.balanced_accuracy_mean.max()))

# Side of the sagitta and fish (s12) ------------------------------------------------
d = D("side_pairs_distances.csv")
fp = D("fish_pairs.csv")
ck = D("fish_pairing_check.csv").iloc[0]
sides = fp.groupby("species").side.value_counts().unstack().fillna(0)
m = d[d.mirror_better]
pr = fp[fp.mate.fillna("") != ""].drop_duplicates("fish_id")
S["side"] = dict(
    n_pairs_compared=int(len(d)), mirror_better=r3(d.mirror_better.mean()),
    mirror_better_min=r3(d.groupby("species").mirror_better.mean().min()),
    mirror_better_max=r3(d.groupby("species").mirror_better.mean().max()),
    median_gain=r3((m.d_same / m.d_mirror).median()),
    sides={c: [int(sides.loc[c, 1]), int(sides.loc[c, 2])] for c in sides.index},
    n_fish=int(ck.n_fish), n_fish_pairs=int(ck.n_pairs), n_single=int(ck.n_single),
    n_adjacent=int(ck.n_adjacent), expected_adjacent=r3(ck.expected_adjacent), p_adjacent=r3(ck.p_adjacent),
    fish_per_species={c: int(g.fish_id.nunique()) for c, g in fp.groupby("species")})

# Fish-level accuracy (mean class probability of a fish's otoliths)
fl = D("cv_summary_fish_level.csv").set_index(["feature_set", "model"])
def fish(m_, f_):
    return r3(fl.loc[(f_, m_), "balanced_accuracy_mean"]) if (f_, m_) in fl.index else None
S["fish_level"] = dict(reference=fish(sel.model, sel.feature_set), decomposition=fish(db.model, db.feature_set),
                       deep_rgb=fish(S["deep_best_rgb_frozen"]["model"], S["deep_best_rgb_frozen"]["feature_set"]),
                       deep_sil=fish(S["deep_best_sil_frozen"]["model"], S["deep_best_sil_frozen"]["feature_set"]),
                       modwt_ceemdan=fish("LDA", "MODWT + CEEMDAN"), modwt=fish("LDA", "MODWT"))
ffl = DERIVED / "finetune_scores_fish_level_by_repeat.csv"
if ffl.exists():
    f2 = pd.read_csv(ffl).groupby("input").balanced_accuracy.mean()
    S["fish_level"]["finetune_rgb"] = r3(f2.get("RGB"))
    S["fish_level"]["finetune_sil"] = r3(f2.get("silhouette"))

# Buffered cross-validation: possible errors in the left-right matching (s17)
bf = D("buffered_cv.csv")
bv = bf.set_index(["feature_set", "design"]).balanced_accuracy_mean
S["buffer"] = {k: {d_: r3(bv[(f_, d_)]) for d_ in ("main", "buffer", "control")} for k, f_ in
               dict(shape="All shape", modwt="MODWT", dec="MODWT + CEEMDAN", all="All shape + MODWT + CEEMDAN").items()}
S["buffer"]["size"] = r3(bf.mean_buffer.iloc[0])

# Head-to-head with the established otolith wavelet methods (s18)
ew = D("established_wavelets.csv").set_index(["method", "orientation", "classifier"])["mean"]
et = D("established_wavelets_tests.csv").set_index(["method", "orientation"])
S["established"] = {}
for k, m_ in dict(aforo="AFORO search", atrous="À trous details, one level", shaper="shapeR coefficients").items():
    for o_, ok in (("as photographed", "photo"), ("aligned", "aligned"), ("orientation-free", "free")):
        if (m_, o_) in et.index:
            v = ew.loc[(m_, o_)].drop("1-NN", errors="ignore")
            S["established"][f"{k}_{ok}"] = dict(main=r3(v.get("LDA", v.iloc[0])), best=r3(v.max()), best_classifier=v.idxmax(),
                                                 diff=r3(et.loc[(m_, o_), "difference"]), p_holm=r3(et.loc[(m_, o_), "p_holm"]))
_g = lambda ok, f, q: f(v_[q] for n_, v_ in S["established"].items() if n_.endswith(ok))  # noqa: E731
S["established"]["range"] = dict(photo_main_min=_g("photo", min, "main"), photo_main_max=_g("photo", max, "main"),
                                 photo_best_min=_g("photo", min, "best"), photo_best_max=_g("photo", max, "best"),
                                 aligned_main_min=_g("aligned", min, "main"), aligned_main_max=_g("aligned", max, "main"),
                                 photo_drop_min=r3(min(S["established"][k_ + "_aligned"]["main"] - S["established"][k_ + "_photo"]["main"] for k_ in ("aforo", "atrous", "shaper"))),
                                 photo_drop_max=r3(max(S["established"][k_ + "_aligned"]["main"] - S["established"][k_ + "_photo"]["main"] for k_ in ("aforo", "atrous", "shaper"))),
                                 aligned_min_p=_g("aligned", min, "p_holm"), photo_max_p=_g("photo", max, "p_holm"))

out = RESULTS / "summary.json"
out.write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print("wrote", out, f"({len(json.dumps(S))} bytes)")
