# %% [markdown]
# # 18 · Energy fingerprint against the established otolith wavelet methods
# Head-to-head comparison on the same otoliths and the same train-test splits
# (nested design of s04, split by fish). The established methods are
# re-implemented from their publications:
#
# * **AFORO search** (Parisi-Baradad et al. 2010): radius as a function of
#   angle (1024 points), à trous transform with a B3 spline, 10 scales; the
#   query is compared with the reference otoliths by Euclidean distance on the
#   approximation signal, from the coarsest to the finest scale, keeping fewer
#   candidates at each of 11 iterations (their proportionality factors, 9 kept
#   at the end). The nearest otolith gives the species.
# * **À trous details, one level** (as AFORO data are used in stock studies,
#   Vasconcelos et al. 2025): 512 points, detail signal of one of nine levels;
#   the level is chosen inside each training set.
# * **shapeR coefficients** (Libungan & Pálsson 2015): decimated Daubechies
#   least-asymmetric transform of 512 radii, 64 coarsest coefficients (filter
#   with 10 vanishing moments, the wavethresh default; the paper gives no number).
#
# These methods keep position along the contour, so they need every otolith in
# the same orientation and from the same side. Each is therefore run twice:
# * *as photographed*: angles measured in the image frame;
# * *aligned*: each outline rotated and, if needed, mirrored to a template
#   estimated from the training otoliths only, without species labels.
# The AFORO search is also run *orientation-free* (each pair of outlines at its
# own best rotation and mirroring), its most favourable case.
# The energy fingerprint needs no alignment and is used as it is.
#
# Output: data/derived/established_wavelets{,_folds,_levels,_tests}.csv

# %%
from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
import pywt
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CV_FOLDS, CV_REPEATS, DERIVED, INNER_FOLDS, N_JOBS, SEED
from cvdesign import fit
from s04_classification import FS, GROUPS, MODELS, SPLITS, feats, y

ALPHA = [0, 1.5, 1.5, 1.5, 1.5, 1, 1, .5, .5, .5, .5]     # Parisi-Baradad et al. 2010
N_KEEP = 9
CLF = ["LDA", "Logistic regression", "SVM (RBF)", "k-NN", "Random forest"]
C = dict(np.load(DERIVED / "contours.npz"))


# %% Signals ---------------------------------------------------------------
def polar(c: np.ndarray, n: int) -> np.ndarray:
    """Outermost radius at n equal angles, outline area scaled to 1."""
    c = c.astype(float)
    x, z = c[:, 0], c[:, 1]
    cr = x * np.roll(z, -1) - np.roll(x, -1) * z
    A = cr.sum() / 2
    cen = np.array([((x + np.roll(x, -1)) * cr).sum(), ((z + np.roll(z, -1)) * cr).sum()]) / (6 * A)
    p = (c - cen) / np.sqrt(abs(A))
    q = np.roll(p, -1, 0)
    th = 2 * np.pi * np.arange(n) / n
    d = np.c_[np.cos(th), np.sin(th)]
    e = q - p                                              # ray t·d = p + s·e
    den = d[:, :1] * e[:, 1] - d[:, 1:] * e[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) / den
        s = (p[:, 0] * d[:, 1:] - p[:, 1] * d[:, :1]) / den
    t = np.where((s >= -1e-9) & (s <= 1 + 1e-9) & (t > 0), t, -np.inf)
    r = t.max(1)
    assert np.isfinite(r).all()
    return r


def atrous(x: np.ndarray, J: int) -> np.ndarray:
    """Approximations θ_0 … θ_J (last axis = position, periodic)."""
    out = [x]
    for j in range(J):
        s, a = 2 ** j, out[-1]
        out.append((6 * a + 4 * (np.roll(a, s, -1) + np.roll(a, -s, -1))
                    + np.roll(a, 2 * s, -1) + np.roll(a, -2 * s, -1)) / 16)
    return np.stack(out)


def mirror(r: np.ndarray) -> np.ndarray:
    return np.roll(r[..., ::-1], 1, -1)                    # angle θ -> −θ


def to_template(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Rotate / mirror signal r to the best least-squares match with t."""
    F = np.fft.rfft(t)
    best = (-np.inf, None)
    for v in (r, mirror(r)):
        cc = np.fft.irfft(F * np.conj(np.fft.rfft(v)), len(r))
        k = int(cc.argmax())
        if cc[k] > best[0]:
            best = (cc[k], np.roll(v, k))
    return best[1]


def align(R: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """Align all signals to a template built from the training otoliths."""
    t = R[tr[0]]
    for _ in range(10):
        t = np.mean([to_template(R[i], t) for i in tr], 0)
    return np.array([to_template(r, t) for r in R])


R1024 = np.array([polar(C[i], 1024) for i in feats.image_id])
R512 = R1024[:, ::2]


# %% Established descriptors -------------------------------------------------
def shaper(R: np.ndarray) -> np.ndarray:
    out = []
    with warnings.catch_warnings():                        # periodic signal: boundary note not relevant
        warnings.simplefilter("ignore")
        for r in R:
            w = pywt.wavedec(r, "sym10", mode="periodization", level=6)   # 8 + 8+16+32 = 64
            out.append(np.concatenate(w[:4]))
    return np.array(out)


def aforo_counts(M: int) -> list[int]:
    cut = np.cumsum(ALPHA) * (M - N_KEEP) / 10
    return [int(round(M - c)) for c in cut]


def aforo_predict(D: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """D[scale, i, j]: distances between approximation signals; scales 10 … 0."""
    pred, counts = [], aforo_counts(len(tr))
    for i in te:
        cand = tr
        for k, n in zip(range(10, -1, -1), counts):
            cand = cand[np.argsort(D[k, i, cand], kind="stable")[:max(n, N_KEEP)]]
        pred.append(y[cand[0]])
    return np.array(pred)


def dist_scales(R: np.ndarray) -> np.ndarray:
    T = atrous(R, 10)
    return np.stack([np.sqrt(((t[:, None] - t[None]) ** 2).sum(-1)) for t in T])


def dist_scales_free(R: np.ndarray) -> np.ndarray:
    T = atrous(R, 10)
    n, L = R.shape
    fine = np.zeros((11, n, n))
    for i in range(n):
        for j in range(i):
            tj = to_template(R[j], R[i])                   # one pose per pair, from the full outline
            d = np.sqrt(((T[:, i] - atrous(tj, 10)) ** 2).sum(-1))
            fine[:, i, j] = fine[:, j, i] = d
    return fine


ONE_NN = make_pipeline(StandardScaler(), KNeighborsClassifier(1))
D_PHOTO, D_FREE = dist_scales(R1024), dist_scales_free(R1024)


def level_choice(Z: dict, tr: np.ndarray) -> int:
    cv = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    sc = {}
    for lev, X in Z.items():
        s = [balanced_accuracy_score(y[tr][b], clone(MODELS["LDA"]).fit(X[tr][a], y[tr][a]).predict(X[tr][b]))
             for a, b in cv.split(tr, y[tr], GROUPS[tr])]
        sc[lev] = np.mean(s)
    return max(sc, key=lambda k: (sc[k], k))


def one_split(f: int) -> list:
    tr, te = SPLITS[f]
    out = []
    add = lambda m, o, c, p, lev=None: out.append((m, o, c, f, te, p, lev))  # noqa: E731
    A = align(R1024, tr)
    for o, R in (("as photographed", R1024), ("aligned", A)):
        D = D_PHOTO if o == "as photographed" else dist_scales(A)
        add("AFORO search", o, "coarse-to-fine search", aforo_predict(D, tr, te))
        T = atrous(R[:, ::2], 9)
        Z = {j: T[j - 1] - T[j] for j in range(1, 10)}
        lev = level_choice(Z, tr)
        for m, X in (("À trous details, one level", Z[lev]), ("shapeR coefficients", shaper(R[:, ::2]))):
            for c in CLF:
                add(m, o, c, fit(clone(MODELS[c]), X[tr], y[tr], GROUPS[tr]).predict(X[te]),
                    lev if m.startswith("À") else None)
            add(m, o, "1-NN", clone(ONE_NN).fit(X[tr], y[tr]).predict(X[te]))
    add("AFORO search", "orientation-free", "coarse-to-fine search", aforo_predict(D_FREE, tr, te))
    for m in ("MODWT", "MODWT + CEEMDAN", "All shape"):
        X = FS[m].X
        for c in CLF:
            add(m, "not needed", c, fit(clone(MODELS[c]), X[tr], y[tr], GROUPS[tr]).predict(X[te]))
        add(m, "not needed", "1-NN", clone(ONE_NN).fit(X[tr], y[tr]).predict(X[te]))
    return out


# %% Run ---------------------------------------------------------------------
if __name__ == "__main__":
    assert aforo_counts(1480)[-1] == N_KEEP
    print("search sizes for 1480 references:", aforo_counts(1480), "(paper: 1480 1260 1038 818 597 450 303 230 156 83 9)")
    res = [r for rr in joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(one_split)(f) for f in range(len(SPLITS))) for r in rr]
    P, folds, lev = {}, [], []
    for m, o, c, f, te, p, l in res:
        P.setdefault((m, o, c, f // CV_FOLDS), np.empty(len(y), dtype=object))[te] = p
        folds.append((m, o, c, f, balanced_accuracy_score(y[te], p)))
        if l is not None and c == "LDA":
            lev.append((o, f, l))
    s = pd.DataFrame([(*k, balanced_accuracy_score(y, p)) for k, p in P.items()],
                     columns=["method", "orientation", "classifier", "repeat", "bacc"])
    summ = s.groupby(["method", "orientation", "classifier"]).bacc.agg(["mean", "std"]).reset_index()
    summ.to_csv(DERIVED / "established_wavelets.csv", index=False)
    F = pd.DataFrame(folds, columns=["method", "orientation", "classifier", "fold", "bacc"])
    F.to_csv(DERIVED / "established_wavelets_folds.csv", index=False)
    pd.DataFrame(lev, columns=["orientation", "fold", "level"]).value_counts(["orientation", "level"]).rename("n_splits") \
        .reset_index().to_csv(DERIVED / "established_wavelets_levels.csv", index=False)

    # corrected resampled t-test against the fingerprint (LDA for all; the search for AFORO), Holm
    W = F.pivot_table(index="fold", columns=["method", "orientation", "classifier"], values="bacc")
    ref = W[("MODWT + CEEMDAN", "not needed", "LDA")]
    J, ratio = len(SPLITS), np.mean([len(te) / len(tr) for tr, te in SPLITS])
    T = []
    for m, o, c in W.columns:
        if m in ("MODWT", "MODWT + CEEMDAN", "All shape") or c not in ("LDA", "coarse-to-fine search"):
            continue
        d = ref - W[(m, o, c)]
        t = d.mean() / np.sqrt((1 / J + ratio) * d.var(ddof=1))
        T.append(dict(method=m, orientation=o, classifier=c, difference=d.mean(), t=t, p=2 * stats.t.sf(abs(t), J - 1)))
    T = pd.DataFrame(T).sort_values("p").reset_index(drop=True)
    T["p_holm"] = np.minimum(1, np.maximum.accumulate(T.p * (len(T) - np.arange(len(T)))))
    T.to_csv(DERIVED / "established_wavelets_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.pivot_table(index=["method", "orientation"], columns="classifier", values="mean").round(4).to_string())
    print(summ[summ.classifier.isin(["LDA", "coarse-to-fine search"])].round(4).to_string())
    print(T.round(4).to_string())
