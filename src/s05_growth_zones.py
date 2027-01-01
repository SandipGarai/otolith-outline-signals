# %% [markdown]
# # 05 · Opaque/translucent zone analysis (research question 2) – feasibility
# Under reflected light on a dark background, opaque (fast-calcifying) zones
# appear bright and translucent zones appear dark. A seasonal zone would
# therefore show up as a bright band that runs roughly *concentrically* around
# the core, at the same relative distance from the core along neighbouring
# radii.
#
# For each unique otolith:
# 1. The core is approximated by the mask centroid (the primordium is not
#    reliably visible in these whole-otolith images).
# 2. Grey-level profiles are sampled along 72 radii (5° apart) from core to
#    edge, with distance rescaled to 0 (core) … 1 (edge).
# 3. Each profile is smoothed (Gaussian, σ = 1.5 % of radius) and de-trended
#    (minus a Gaussian with σ = 10 % of radius); bright bands are peaks with
#    prominence ≥ 0.5 SD of the de-trended profile, at least 5 % of the radius
#    apart, inside 0.10–0.95 of the radius.
# 4. Per otolith we record the median band count, the agreement of counts
#    across radii (share of radii equal to the modal count), and the
#    concentricity of the band pattern: the mean correlation of de-trended
#    profiles of neighbouring radii (5° apart). A genuine concentric band
#    pattern gives high neighbour correlation; noise, radial ridges or
#    surface sculpture give low values.
#
# No validated ages are available, so the output is a feasibility assessment,
# not an age estimate.

# %%
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from config import DERIVED, RAW_DIR

N_RAYS, N_SAMP = 72, 200
R_MIN, R_MAX = 0.10, 0.95



def ray_profiles(grey: np.ndarray, contour: np.ndarray):
    cx, cy = contour.mean(0)
    ang = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    # Edge distance along each ray: farthest contour point within ±2.5° of the ray
    v = contour - [cx, cy]
    ca = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
    cd = np.hypot(v[:, 0], v[:, 1])
    edges = []
    for a in ang:
        d = np.abs((ca - a + np.pi) % (2 * np.pi) - np.pi)
        sel = d < np.deg2rad(2.5)
        edges.append(cd[sel].max() if sel.any() else cd[np.argmin(d)])
    t = np.linspace(0, 1, N_SAMP)
    prof = np.empty((N_RAYS, N_SAMP))
    for k, (a, e) in enumerate(zip(ang, edges)):
        xs, ys = cx + np.cos(a) * e * t, cy + np.sin(a) * e * t
        prof[k] = map_coordinates(grey.astype(float), [ys, xs], order=1)
    return prof, (cx, cy), ang, np.array(edges)


def detrend(p: np.ndarray) -> np.ndarray:
    sm = gaussian_filter1d(p, 0.015 * N_SAMP, mode="nearest")
    return sm - gaussian_filter1d(p, 0.10 * N_SAMP, mode="nearest")


def bands(d: np.ndarray) -> np.ndarray:
    lo, hi = int(R_MIN * N_SAMP), int(R_MAX * N_SAMP)
    seg = d[lo:hi]
    pk, _ = find_peaks(seg, prominence=0.5 * seg.std(), distance=int(0.05 * N_SAMP))
    return (pk + lo) / (N_SAMP - 1)


def main():
    man = pd.read_csv(DERIVED / "image_manifest.csv").query("keep").reset_index(drop=True)
    qc = pd.read_csv(DERIVED / "segmentation_qc.csv").set_index("image_id")
    C = np.load(DERIVED / "contours.npz")
    rows, keep_profiles = [], {}
    for _, r in man.iterrows():
        img = cv2.imread(str(RAW_DIR / r.file))
        grey = img.max(axis=2)
        prof, core, ang, edges = ray_profiles(grey, C[r.image_id])
        D = np.array([detrend(p) for p in prof])
        counts = np.array([len(bands(d)) for d in D])
        lo, hi = int(R_MIN * N_SAMP), int(R_MAX * N_SAMP)
        seg = D[:, lo:hi]
        neigh = np.array([np.corrcoef(seg[k], seg[(k + 1) % N_RAYS])[0, 1] for k in range(N_RAYS)])
        opp = np.array([np.corrcoef(seg[k], seg[(k + N_RAYS // 4) % N_RAYS])[0, 1] for k in range(N_RAYS)])
        mode = stats.mode(counts, keepdims=False).mode
        rows.append(dict(image_id=r.image_id, species=r.species,
                         median_bands=float(np.median(counts)),
                         iqr_bands=float(np.subtract(*np.percentile(counts, [75, 25]))),
                         min_bands=int(counts.min()), max_bands=int(counts.max()),
                         modal_bands=int(mode), agreement_modal=float((counts == mode).mean()),
                         neighbour_corr=float(np.nanmean(neigh)),
                         corr_90deg=float(np.nanmean(opp)),
                         area_px=qc.loc[r.image_id, "area_px"]))
        keep_profiles[r.image_id] = D

    res = pd.DataFrame(rows)
    res.to_csv(DERIVED / "growth_zone_profiles_summary.csv", index=False)
    np.savez_compressed(DERIVED / "growth_zone_detrended_profiles.npz", **keep_profiles)

    # Species summary and size association (size in pixels, no scale bar: a weak age proxy)
    summ = res.groupby("species").agg(
        n=("image_id", "size"),
        median_bands=("median_bands", "median"),
        bands_range_min=("median_bands", "min"), bands_range_max=("median_bands", "max"),
        within_otolith_iqr=("iqr_bands", "median"),
        agreement_modal=("agreement_modal", "median"),
        neighbour_corr=("neighbour_corr", "median"),
        corr_90deg=("corr_90deg", "median")).reset_index()
    sp_rows = []
    for s, d in res.groupby("species"):
        if d.median_bands.nunique() > 1:
            rho, p = stats.spearmanr(d.area_px, d.median_bands)
        else:  # constant band count: correlation undefined
            rho, p = np.nan, np.nan
        sp_rows.append(dict(species=s, spearman_rho_size_bands=rho, p_size_bands=p))
    summ = summ.merge(pd.DataFrame(sp_rows), on="species")
    summ.to_csv(DERIVED / "growth_zone_species_summary.csv", index=False)

    overall = dict(
        n=len(res),
        median_agreement=res.agreement_modal.median(),
        share_agreement_ge_0_5=(res.agreement_modal >= 0.5).mean(),
        median_iqr=res.iqr_bands.median(),
        median_neighbour_corr=res.neighbour_corr.median(),
        median_corr_90deg=res.corr_90deg.median(),
    )
    pd.DataFrame([overall]).to_csv(DERIVED / "growth_zone_overall.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print(pd.Series(overall).round(3))


if __name__ == "__main__":
    main()
