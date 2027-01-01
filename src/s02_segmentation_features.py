# %% [markdown]
# # 02 · Segmentation and feature extraction
# For every unique otolith image (``keep == True`` in the manifest):
#
# 1. **Segmentation** – grey image (maximum of the RGB channels), Gaussian
#    blur, Otsu threshold, morphological closing/opening, largest connected
#    component, hole filling. The outer contour is resampled to
#    ``N_CONTOUR`` points equally spaced along the arc.
# 2. **Features** (all invariant to position, scale, rotation, contour starting
#    point and left/right mirroring, because left and right sagittae are mixed
#    and the images carry no scale bar):
#    * *shape indices* – classical dimensionless descriptors;
#    * *EFA* – elliptic Fourier amplitude of harmonics 2…N, each divided by the
#      amplitude of harmonic 1;
#    * *CDFD* – centroid-distance Fourier descriptors |F_k|/|F_0|, k = 1…N;
#    * *texture* – grey-level statistics and GLCM properties inside the mask
#      (used only as an additional, appearance-based feature set).
#    Pixel-based size measures are stored for reference but are **not** used
#    for classification because the photographs (3.2x) carry no scale bar.

# %%
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pyefd
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops

from config import DERIVED, N_CDFD, N_CONTOUR, N_HARMONICS, RAW_DIR

man = pd.read_csv(DERIVED / "image_manifest.csv")
man = man[man.keep].reset_index(drop=True)


# %% Segmentation ---------------------------------------------------------
def segment(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (mask, grey image, Otsu threshold)."""
    grey = img_bgr.max(axis=2)
    blur = cv2.GaussianBlur(grey, (5, 5), 0)
    thr, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = ndi.binary_fill_holes(lab == big)
    return mask.astype(np.uint8), grey, float(thr)


def outer_contour(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)[:, 0, :].astype(float)


def resample(c: np.ndarray, n: int = N_CONTOUR) -> np.ndarray:
    """Resample a closed contour to n points equally spaced along its arc."""
    c = np.vstack([c, c[:1]])
    seg = np.sqrt((np.diff(c, axis=0) ** 2).sum(1))
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])])


# %% Feature functions ----------------------------------------------------
def feret(c: np.ndarray) -> tuple[float, float]:
    """Maximum Feret length and the width perpendicular to it (calliper)."""
    hull = cv2.convexHull(c.astype(np.float32))[:, 0, :]
    d = ((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmax(d), d.shape)
    u = (hull[j] - hull[i]) / np.sqrt(d[i, j])
    v = np.array([-u[1], u[0]])
    return float(np.sqrt(d[i, j])), float(np.ptp(hull @ v))


def box_fractal_dimension(c: np.ndarray) -> float:
    """Box-counting dimension of the outline (scale-normalised)."""
    p = (c - c.min(0)) / np.ptp(c, axis=0).max()
    sizes = 2.0 ** -np.arange(2, 7)
    counts = [len(np.unique(np.floor(p / s), axis=0)) for s in sizes]
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])


def shape_indices(mask: np.ndarray, c: np.ndarray) -> dict:
    area = float(mask.sum())
    cc = c.astype(np.float32).reshape(-1, 1, 2)
    per = cv2.arcLength(cc, True)
    hull = cv2.convexHull(cc)
    hull_area, hull_per = cv2.contourArea(hull), cv2.arcLength(hull, True)
    L, W = feret(c)
    (_, _), (ew, eh), _ = cv2.fitEllipse(cc)
    major, minor = max(ew, eh), min(ew, eh)
    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    # Marginal lobes/denticles: convexity defects deeper than 2 % of length
    hi = cv2.convexHull(c.astype(np.int32).reshape(-1, 1, 2), returnPoints=False)
    defects = cv2.convexityDefects(c.astype(np.int32).reshape(-1, 1, 2), np.sort(hi, axis=0))
    depth = np.zeros(0) if defects is None else defects.reshape(-1, 4)[:, 3] / 256.0 / L
    deep = depth[depth > 0.02]
    f = dict(
        circularity=4 * np.pi * area / per**2,
        roundness=4 * area / (np.pi * L**2),
        aspect_ratio=L / W,
        rectangularity=area / (L * W),
        solidity=area / hull_area,
        convexity=hull_per / per,
        ellipse_axis_ratio=minor / major,
        fractal_dimension=box_fractal_dimension(c),
        n_marginal_lobes=float(len(deep)),
        mean_lobe_depth=float(deep.mean()) if len(deep) else 0.0,
    )
    for k in range(6):  # Hu 1-6 are mirror invariant; Hu 7 changes sign
        f[f"hu{k + 1}"] = float(hu[k])
    size = dict(area_px=area, perimeter_px=per, length_px=L, width_px=W)
    return f, size


def efa_amplitudes(c: np.ndarray) -> dict:
    """Frobenius norm of each harmonic's 2x2 coefficient matrix / harmonic 1.

    Invariant to translation, scale, rotation, starting point and mirroring.
    """
    co = pyefd.elliptic_fourier_descriptors(c, order=N_HARMONICS, normalize=False)
    amp = np.sqrt((co**2).sum(1))
    return {f"efa_h{h + 1:02d}": float(amp[h] / amp[0]) for h in range(1, N_HARMONICS)}


def cdfd(c: np.ndarray) -> dict:
    r = np.sqrt(((c - c.mean(0)) ** 2).sum(1))
    F = np.abs(np.fft.rfft(r))
    return {f"cdfd_{k:02d}": float(F[k] / F[0]) for k in range(1, N_CDFD + 1)}


def texture(grey: np.ndarray, mask: np.ndarray) -> dict:
    vals = grey[mask > 0].astype(float)
    z = (grey.astype(float) - vals.mean()) / (vals.std() + 1e-9)  # illumination-normalised
    q = np.clip((z * 32 + 128), 0, 255).astype(np.uint8) // 8   # 32 levels
    ys, xs = np.where(mask)
    sub = q[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].copy()
    sm = mask[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    sub[sm == 0] = 0
    g = graycomatrix(sub, [2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                     symmetric=True, normed=False).astype(float)
    g[0, :, :, :] = 0
    g[:, 0, :, :] = 0  # drop background pairs
    g /= g.sum(axis=(0, 1), keepdims=True)
    out = {f"glcm_{p}": float(graycoprops(g, p).mean())
           for p in ("contrast", "homogeneity", "energy", "correlation")}
    out["grey_cv"] = float(vals.std() / vals.mean())
    out["grey_skew"] = float(((vals - vals.mean()) ** 3).mean() / vals.std() ** 3)
    return out


# %% Run ------------------------------------------------------------------
rows, contours, qc = [], {}, []
for _, r in man.iterrows():
    img = cv2.imread(str(RAW_DIR / r.file))
    mask, grey, thr = segment(img)
    c = outer_contour(mask)
    cr = resample(c)
    sh, size = shape_indices(mask, c)
    feat = dict(image_id=r.image_id, otolith_id=r.otolith_id, species=r.species)
    feat |= sh | efa_amplitudes(cr) | cdfd(cr) | texture(grey, mask)
    rows.append(feat)
    touches = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    qc.append(dict(image_id=r.image_id, species=r.species, otsu_threshold=thr,
                   mask_fraction=float(mask.mean()), touches_border=touches) | size)
    contours[r.image_id] = cr

feats = pd.DataFrame(rows)
feats.to_csv(DERIVED / "features.csv", index=False)
pd.DataFrame(qc).to_csv(DERIVED / "segmentation_qc.csv", index=False)
np.savez_compressed(DERIVED / "contours.npz", **contours)

groups = {
    "shape_indices": [c for c in feats.columns if c in
                      ("circularity roundness aspect_ratio rectangularity solidity "
                       "convexity ellipse_axis_ratio fractal_dimension n_marginal_lobes "
                       "mean_lobe_depth").split() or c.startswith("hu")],
    "efa": [c for c in feats.columns if c.startswith("efa_")],
    "cdfd": [c for c in feats.columns if c.startswith("cdfd_")],
    "texture": [c for c in feats.columns if c.startswith(("glcm_", "grey_"))],
}
fsets = pd.DataFrame([(g, c) for g, cs in groups.items() for c in cs], columns=["feature_set", "feature"])
old = DERIVED / "feature_sets.csv"
if old.exists():  # keep the decomposition rows added by s09 when s02 is re-run on its own
    prev = pd.read_csv(old)
    fsets = pd.concat([fsets, prev[~prev.feature_set.isin(list(groups))]], ignore_index=True)
fsets.to_csv(old, index=False)
print(feats.shape, {g: len(v) for g, v in groups.items()})
print(pd.DataFrame(qc).groupby("species")[["mask_fraction", "touches_border"]].agg(["mean", "sum"]))
