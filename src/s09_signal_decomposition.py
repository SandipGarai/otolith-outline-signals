# %% [markdown]
# # 09 · Multiscale decomposition of the outline signal (MODWT and CEEMDAN)
# The closed outline of each otolith is turned into a one-dimensional,
# periodic "radius signal": the distance from the centroid to 512 equally
# spaced contour points, divided by its mean (removing size) and centred
# (r/mean − 1). This is analysed like a time series, with two
# decomposition methods commonly used in forecasting:
#
# * **MODWT** (maximal-overlap discrete wavelet transform; computed as the
#   energy-normalised stationary wavelet transform with periodic boundary,
#   Daubechies-4 filter, J = 8 levels; with 512 points detail Dj covers
#   512/2^(j+1)–512/2^j cycles per outline, e.g. D8 = 1–2 and D7 = 2–4
#   cycles). Being undecimated, its level energies do not depend on where the
#   contour starts. Features: log10 relative energy of details D1–D8 and the
#   smooth S8, wavelet (energy) entropy and log total variance.
# * **CEEMDAN** (complete ensemble empirical mode decomposition with adaptive
#   noise; 100 noise realisations, noise amplitude 0.005 SD). EMD methods
#   assume a finite series, so the periodic outline is first tiled three
#   times and only the middle copy is kept (circular padding, which removes
#   end effects). Features: log10 relative energy of IMF1–IMF6 and the residue
#   (IMFs beyond the 6th are added to the residue), IMF energy entropy, and
#   the mean instantaneous frequency (cycles per outline, from the Hilbert
#   transform) of IMF1–IMF4.
#
# Scale: one "cycle per outline" is one undulation around the whole otolith;
# a value of 2 corresponds to elongation, larger values to lobes and
# crenulations of the margin.

# %%
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pywt
from PyEMD import CEEMDAN
from scipy.signal import hilbert

from config import DERIVED, N_JOBS, SEED

WAVELET, J = "db4", 8
N_IMF = 6
TRIALS, EPS = 100, 0.005

feats = pd.read_csv(DERIVED / "features.csv")[["image_id", "otolith_id", "species"]]
C = dict(np.load(DERIVED / "contours.npz"))


def radius_signal(c: np.ndarray) -> np.ndarray:
    r = np.sqrt(((c - c.mean(0)) ** 2).sum(1))
    return r / r.mean() - 1.0


def modwt_features(x: np.ndarray) -> tuple[dict, np.ndarray]:
    coeffs = pywt.swt(x, WAVELET, level=J, trim_approx=True, norm=True)
    # trim_approx=True returns [S_J, D_J, ..., D_1]
    S, details = coeffs[0], coeffs[1:][::-1]          # details now D1..DJ
    e = np.array([np.sum(d**2) for d in details] + [np.sum(S**2)])
    rel = e / e.sum()
    out = {f"modwt_D{j + 1}": float(np.log10(rel[j] + 1e-12)) for j in range(J)}
    out[f"modwt_S{J}"] = float(np.log10(rel[J] + 1e-12))
    out["modwt_entropy"] = float(-(rel * np.log(rel + 1e-12)).sum())
    out["modwt_log_var"] = float(np.log(x.var()))
    return out, np.vstack(details + [S])


def ceemdan_features(x: np.ndarray, seed: int, trials: int = TRIALS,
                     eps: float = EPS) -> tuple[dict, np.ndarray]:
    n = len(x)
    xp = np.tile(x, 3)
    ce = CEEMDAN(trials=trials, epsilon=eps, parallel=False)
    ce.noise_seed(seed)
    imfs = ce.ceemdan(xp)
    res = xp - imfs.sum(0)
    comps = list(imfs[:N_IMF])
    resid = res + (imfs[N_IMF:].sum(0) if len(imfs) > N_IMF else 0)
    while len(comps) < N_IMF:
        comps.append(np.zeros_like(xp))
    full = np.vstack(comps + [resid])
    mid = full[:, n:2 * n]
    e = (mid**2).sum(1)
    rel = e / e.sum()
    out = {f"ceemdan_IMF{k + 1}": float(np.log10(rel[k] + 1e-12)) for k in range(N_IMF)}
    out["ceemdan_residue"] = float(np.log10(rel[N_IMF] + 1e-12))
    out["ceemdan_entropy"] = float(-(rel * np.log(rel + 1e-12)).sum())
    out["ceemdan_n_imfs"] = float(len(imfs))
    for k in range(4):
        ph = np.unwrap(np.angle(hilbert(full[k])))[n:2 * n]
        # instantaneous frequency in cycles per outline (n samples = 1 outline)
        f = np.diff(ph) / (2 * np.pi) * n
        out[f"ceemdan_IF{k + 1}"] = float(np.median(np.abs(f)))
    return out, mid


def one(i: int, image_id: str):
    x = radius_signal(C[image_id])
    fw, W = modwt_features(x)
    fc, M = ceemdan_features(x, SEED + i)
    return image_id, fw, fc, x, W, M


# %% Run (parallel over otoliths) -----------------------------------------
if __name__ == "__main__":
    out = joblib.Parallel(n_jobs=min(N_JOBS, 16))(
        joblib.delayed(one)(i, iid) for i, iid in enumerate(feats.image_id))
    rows, sig = [], {}
    for iid, fw, fc, x, W, M in out:
        rows.append(dict(image_id=iid) | fw | fc)
        sig[f"{iid}__x"], sig[f"{iid}__modwt"], sig[f"{iid}__ceemdan"] = x, W, M
    dec = feats.merge(pd.DataFrame(rows), on="image_id")
    dec.to_csv(DERIVED / "features_decomposition.csv", index=False)
    np.savez_compressed(DERIVED / "decomposition_signals.npz", **sig)

    # register the new feature sets (CEEMDAN count of IMFs kept as descriptive only)
    sets = pd.read_csv(DERIVED / "feature_sets.csv")
    sets = sets[~sets.feature_set.isin(["modwt", "ceemdan"])]
    new = [("modwt", c) for c in dec.columns if c.startswith("modwt_")] + \
          [("ceemdan", c) for c in dec.columns if c.startswith("ceemdan_") and c != "ceemdan_n_imfs"]
    sets = pd.concat([sets, pd.DataFrame(new, columns=["feature_set", "feature"])], ignore_index=True)
    sets.to_csv(DERIVED / "feature_sets.csv", index=False)
    print(dec.groupby("species")[[c for c in dec.columns if c.startswith(("modwt_D", "ceemdan_IF"))]]
          .median().round(3).T)
