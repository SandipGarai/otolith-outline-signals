# %% [markdown]
# # s16 – Sensitivity of the decomposition features to their settings
#
# The main analysis fixes the MODWT settings a priori (Daubechies-4, J = 8).
# A reviewer may ask whether the result depends on that choice. Here the
# MODWT features are recomputed for 7 filters × 3 depths and evaluated with the
# same classifier (shrinkage LDA, the best decomposition model) on the identical
# 100 outer cross-validation splits, alone and together with the (unchanged)
# CEEMDAN features. The CEEMDAN noise amplitude (main setting 0.005) is varied
# in the same way, with the MODWT settings fixed at db4, J = 8.
#
# The decomposition is computed per otolith with no fitted parameters, so it
# cannot leak information between training and test folds.
#
# Output: data/derived/wavelet_sensitivity.csv, data/derived/ceemdan_sensitivity.csv

# %% Imports ----------------------------------------------------------------
import itertools

import joblib
import numpy as np
import pandas as pd
import pywt
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from config import CV_FOLDS, DERIVED, N_JOBS
from s04_classification import MODELS, SPLITS, feats, y
from s09_signal_decomposition import EPS, SEED, TRIALS, ceemdan_features, radius_signal

WAVELETS = ["haar", "db2", "db4", "db8", "sym4", "sym8", "coif3"]
LEVELS = [6, 7, 8]
C = dict(np.load(DERIVED / "contours.npz"))
dec = feats[["image_id"]].merge(pd.read_csv(DERIVED / "features_decomposition.csv"), on="image_id")
sets = pd.read_csv(DERIVED / "feature_sets.csv")
CEEM_COLS = sets[sets.feature_set == "ceemdan"].feature.tolist()
MODWT_COLS = sets[sets.feature_set == "modwt"].feature.tolist()
CEEM = dec[CEEM_COLS].to_numpy(float)
MODWT_MAIN = dec[MODWT_COLS].to_numpy(float)
NOISE = [0.002, 0.005, 0.02, 0.05]


def modwt_matrix(wavelet: str, J: int) -> np.ndarray:
    rows = []
    for iid in feats.image_id:
        x = radius_signal(C[iid])
        co = pywt.swt(x, wavelet, level=J, trim_approx=True, norm=True)
        S, det = co[0], co[1:][::-1]
        e = np.array([np.sum(d**2) for d in det] + [np.sum(S**2)])
        rel = e / e.sum()
        rows.append(np.r_[np.log10(rel + 1e-12), -(rel * np.log(rel + 1e-12)).sum(), np.log(x.var())])
    return np.array(rows)


def cv_bacc(X: np.ndarray) -> tuple[float, float]:
    pred = np.empty((len(SPLITS) // CV_FOLDS, len(y)), dtype=object)
    for f, (tr, te) in enumerate(SPLITS):
        m = clone(MODELS["LDA"]).fit(X[tr], y[tr])
        pred[f // CV_FOLDS, te] = m.predict(X[te])
    b = np.array([balanced_accuracy_score(y, p) for p in pred])
    return b.mean(), b.std(ddof=1)


def one(wavelet: str, J: int) -> list[dict]:
    W = modwt_matrix(wavelet, J)
    out = []
    for name, X in (("MODWT", W), ("MODWT + CEEMDAN", np.c_[W, CEEM])):
        m, s = cv_bacc(X)
        out.append(dict(wavelet=wavelet, levels=J, feature_set=name, n_features=X.shape[1],
                        balanced_accuracy_mean=m, balanced_accuracy_sd=s,
                        main_setting=(wavelet == "db4" and J == 8)))
    return out


def ceemdan_one(i: int, iid: str, eps: float) -> dict:
    return ceemdan_features(radius_signal(C[iid]), SEED + i, TRIALS, eps)[0]


# %% Run --------------------------------------------------------------------
if __name__ == "__main__":
    res = joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(one)(w, j)
                                         for w, j in itertools.product(WAVELETS, LEVELS))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(DERIVED / "wavelet_sensitivity.csv", index=False)
    print(df.groupby("feature_set").balanced_accuracy_mean.describe().round(3))
    print(df[df.main_setting].round(4).to_string(index=False))

    rows = []
    for eps in NOISE:
        if eps == EPS:
            Xc = CEEM
        else:
            fc = joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(ceemdan_one)(i, iid, eps)
                                                for i, iid in enumerate(feats.image_id))
            Xc = pd.DataFrame(fc)[CEEM_COLS].to_numpy(float)
        for name, X in (("CEEMDAN", Xc), ("MODWT + CEEMDAN", np.c_[MODWT_MAIN, Xc])):
            m, s = cv_bacc(X)
            rows.append(dict(noise_amplitude=eps, feature_set=name, n_features=X.shape[1],
                             balanced_accuracy_mean=m, balanced_accuracy_sd=s,
                             main_setting=(eps == EPS)))
        print(f"eps {eps} done", flush=True)
    dc = pd.DataFrame(rows)
    dc.to_csv(DERIVED / "ceemdan_sensitivity.csv", index=False)
    print(dc.round(4).to_string(index=False))
