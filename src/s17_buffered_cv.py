# %% [markdown]
# # 17 · What if some left–right matches are wrong?
# The fish in s12 are inferred from shape. If two sagittae of one fish were not
# matched to each other, they can fall in different folds, and the model may be
# tested on the mirror image of a training otolith. Here the cross-validation is
# repeated with a buffer: before each test otolith is predicted, every otolith
# that could plausibly be its other sagitta is removed from the training data:
# the matched one, opposite-side otoliths of the species with an adjacent image
# number, and the K nearest opposite-side outlines (mirrored distance).
# Removing otoliths of the true species also shrinks its training sample, so a
# control removes the same number of randomly chosen otoliths of the species.
#
# Output: data/derived/buffered_cv.csv

# %%
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from config import CV_FOLDS, CV_REPEATS, DERIVED, N_JOBS, SEED
from s04_classification import FS, MODELS, SPLITS, feats, y

K = 3
SETS = ["All shape", "MODWT", "MODWT + CEEMDAN", "All shape + MODWT + CEEMDAN"]
ids = feats.image_id.astype(str).values
pos = {i: n for n, i in enumerate(ids)}
num = np.array([int(i.split("_")[1]) for i in ids])
fp = pd.read_csv(DERIVED / "fish_pairs.csv").set_index("image_id")
side = fp.side.loc[ids].values
D = pd.read_csv(DERIVED / "side_pairs_distances.csv")
dm = np.full((len(ids), len(ids)), np.inf)
for r in D.itertuples():
    dm[pos[r.i], pos[r.j]] = dm[pos[r.j], pos[r.i]] = r.d_mirror

BUFFER = []
for i in range(len(ids)):
    opp = np.where((y == y[i]) & (side != side[i]))[0]
    b = set(opp[np.argsort(dm[i, opp])[:K]]) | set(opp[np.abs(num[opp] - num[i]) == 1])
    mate = fp.mate.loc[ids[i]]
    if isinstance(mate, str) and mate in pos:
        b.add(pos[mate])
    BUFFER.append(b)


def one_repeat(fs: str, rep: int, design: str) -> float:
    X, rng = FS[fs].X, np.random.default_rng(SEED + rep)
    pred = np.empty(len(y), dtype=object)
    for tr, te in SPLITS[rep * CV_FOLDS:(rep + 1) * CV_FOLDS]:
        for i in te:
            drop = [t for t in tr if t in BUFFER[i]]
            if design == "control":
                same = [t for t in tr if y[t] == y[i]]
                drop = rng.choice(same, len(drop), replace=False)
            keep = tr if design == "main" else np.setdiff1d(tr, drop)
            pred[i] = clone(MODELS["LDA"]).fit(X[keep], y[keep]).predict(X[[i]])[0]
    return balanced_accuracy_score(y, pred)


if __name__ == "__main__":
    rows = []
    for fs in SETS:
        for design in ("main", "buffer", "control"):
            s = joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(one_repeat)(fs, r, design) for r in range(CV_REPEATS))
            rows.append(dict(feature_set=fs, design=design, balanced_accuracy_mean=np.mean(s),
                             balanced_accuracy_sd=np.std(s, ddof=1), mean_buffer=np.mean([len(b) for b in BUFFER])))
    res = pd.DataFrame(rows)
    res.to_csv(DERIVED / "buffered_cv.csv", index=False)
    print(res.round(4).to_string(index=False))
