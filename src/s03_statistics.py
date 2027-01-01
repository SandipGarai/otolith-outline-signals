# %% [markdown]
# # 03 · Statistical analysis of interspecific shape differences
# * Kruskal–Wallis test per feature, Benjamini–Hochberg FDR control and the
#   epsilon-squared effect size  ε² = (H − k + 1)/(n − k).
# * Multivariate test: PERMANOVA (Euclidean distance on standardised shape
#   features, 9999 permutations) with a PERMDISP-style dispersion check.
# * Unsupervised ordination: PCA of standardised shape features (scores saved
#   for the figure script).

# %%
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from config import DERIVED, SEED, rng

feats = pd.read_csv(DERIVED / "features.csv")
sets = pd.read_csv(DERIVED / "feature_sets.csv")
shape_cols = sets.loc[sets.feature_set != "texture", "feature"].tolist()
all_cols = sets.feature.tolist()
y = feats.species.values
k, n = len(np.unique(y)), len(y)

# %% Univariate tests ----------------------------------------------------
rows = []
for c in all_cols:
    H, p = stats.kruskal(*[feats.loc[y == s, c] for s in np.unique(y)])
    rows.append(dict(feature=c, feature_set=sets.set_index("feature").feature_set[c],
                     H=H, p=p, epsilon2=(H - k + 1) / (n - k)))
uni = pd.DataFrame(rows)
uni["p_fdr"] = multipletests(uni.p, method="fdr_bh")[1]
uni = uni.sort_values("epsilon2", ascending=False)
uni.to_csv(DERIVED / "kruskal_wallis.csv", index=False)

desc = feats.groupby("species")[all_cols].agg(["median", lambda v: v.quantile(.75) - v.quantile(.25)])
desc.columns = [f"{a}|{'median' if b == 'median' else 'iqr'}" for a, b in desc.columns]
desc.to_csv(DERIVED / "descriptive_by_species.csv")


# %% PERMANOVA -----------------------------------------------------------
def pseudo_f(D2: np.ndarray, g: np.ndarray) -> float:
    N = len(g)
    groups = np.unique(g)
    sst = D2[np.triu_indices(N, 1)].sum() / N
    ssw = sum(D2[np.ix_(g == s, g == s)][np.triu_indices((g == s).sum(), 1)].sum() / (g == s).sum()
              for s in groups)
    a = len(groups)
    return ((sst - ssw) / (a - 1)) / (ssw / (N - a)), 1 - ssw / sst


Z = StandardScaler().fit_transform(feats[shape_cols])
D = squareform(pdist(Z))
D2 = D**2
F_obs, R2 = pseudo_f(D2, y)
g = rng(SEED)
NPERM = 9999
F_perm = np.array([pseudo_f(D2, g.permutation(y))[0] for _ in range(NPERM)])
p_perm = (1 + (F_perm >= F_obs).sum()) / (NPERM + 1)

# Dispersion (PERMDISP analogue): distances to species centroid, ANOVA
cent = {s: Z[y == s].mean(0) for s in np.unique(y)}
dcen = np.array([np.linalg.norm(Z[i] - cent[y[i]]) for i in range(n)])
F_disp, p_disp = stats.f_oneway(*[dcen[y == s] for s in np.unique(y)])

perm = pd.DataFrame([dict(test="PERMANOVA", statistic="pseudo-F", value=F_obs, R2=R2,
                          p=p_perm, permutations=NPERM, n_features=len(shape_cols)),
                     dict(test="Dispersion (PERMDISP)", statistic="F", value=F_disp, R2=np.nan,
                          p=p_disp, permutations=np.nan, n_features=len(shape_cols))])
perm.to_csv(DERIVED / "permanova.csv", index=False)

# Pairwise PERMANOVA with Holm correction
pairs = []
sp = np.unique(y)
for i in range(len(sp)):
    for j in range(i + 1, len(sp)):
        idx = np.isin(y, [sp[i], sp[j]])
        Dij, yij = D2[np.ix_(idx, idx)], y[idx]
        f0, r2 = pseudo_f(Dij, yij)
        fp = np.array([pseudo_f(Dij, g.permutation(yij))[0] for _ in range(4999)])
        pairs.append(dict(pair=f"{sp[i]}–{sp[j]}", pseudo_F=f0, R2=r2,
                          p=(1 + (fp >= f0).sum()) / 5000))
pairs = pd.DataFrame(pairs)
pairs["p_holm"] = multipletests(pairs.p, method="holm")[1]
pairs.to_csv(DERIVED / "permanova_pairwise.csv", index=False)

# %% PCA -----------------------------------------------------------------
pca = PCA(random_state=SEED).fit(Z)
sc = pca.transform(Z)[:, :3]
pd.DataFrame(dict(image_id=feats.image_id, species=y, PC1=sc[:, 0], PC2=sc[:, 1], PC3=sc[:, 2])
             ).to_csv(DERIVED / "pca_scores.csv", index=False)
pd.DataFrame(dict(component=np.arange(1, len(pca.explained_variance_ratio_) + 1),
                  explained=pca.explained_variance_ratio_)).to_csv(DERIVED / "pca_variance.csv", index=False)

print(uni.head(12).round(4).to_string(index=False))
print("significant (FDR<0.05):", (uni.p_fdr < 0.05).sum(), "of", len(uni))
print(perm.round(4).to_string(index=False))
print(pairs.round(4).to_string(index=False))
print("PCA var:", pca.explained_variance_ratio_[:3].round(3))
