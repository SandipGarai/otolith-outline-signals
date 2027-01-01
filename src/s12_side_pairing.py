# %% [markdown]
# # 12 · Left and right sagittae: side groups and fish
# The photographs mix left and right sagittae, and no fish identifier was
# recorded. Left and right sagittae of a fish are near mirror images, so
# (i) within each species every pair of outlines is superimposed by a full
# Procrustes fit (translation, scale, rotation and contour start point free),
# once as recorded and once mirrored; the otoliths split into two
# mirror-image groups ("side 1", "side 2"; which is right cannot be read from
# the photographs);
# (ii) the two groups are matched one-to-one by minimum mirrored distance
# (Hungarian algorithm); every match is treated as one fish, and otoliths
# left over in the larger group are single fish. The matches are
# estimates; s17 tests what wrong matches would do to the accuracy. As an
# independent check, the share of matches whose two images
# carry consecutive numbers (the order of photography) is compared with the
# share expected under random matching (10 000 random one-to-one matchings).
# For information, each match is also compared with the median nearest-
# neighbour distance between otoliths of the same side in that species.
# The fish identifier is then the grouping unit of every cross-validation.
#
# Output: data/derived/side_pairs_distances.csv, data/derived/fish_pairs.csv,
#         data/derived/fish_pairing_check.csv, data/derived/final_images.csv

# %%
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from config import DERIVED

N_PTS = 256
feats = pd.read_csv(DERIVED / "features.csv")[["image_id", "species"]]
C = dict(np.load(DERIVED / "contours.npz"))


def prep(c: np.ndarray) -> np.ndarray:
    c = c.astype(float)
    area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if area < 0:
        c = c[::-1]                                   # common traversal direction
    c = c[np.linspace(0, len(c), N_PTS, endpoint=False).astype(int)]
    c = c - c.mean(0)
    return c / np.sqrt((c ** 2).sum())


def mirror(c: np.ndarray) -> np.ndarray:
    m = c.copy()
    m[:, 0] *= -1
    return m[::-1]                                     # keep traversal direction


def dist(A: np.ndarray, B: np.ndarray) -> float:
    """Full Procrustes distance, proper rotations only, minimised over start point."""
    best = np.inf
    for s in range(0, len(B), 2):
        U, S, Vt = np.linalg.svd(A.T @ np.roll(B, s, 0))
        d = np.sign(np.linalg.det(U @ Vt))
        best = min(best, 2 - 2 * (S[0] + d * S[1]))
    return best


P = {i: prep(C[i]) for i in feats.image_id}
num = {i: int(str(i).split("_")[1]) for i in feats.image_id}

# %% (i) pairwise distances, as recorded and mirrored ---------------------------
rows = []
for sp, g in feats.groupby("species"):
    ids = g.image_id.tolist()
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            A, B = P[ids[a]], P[ids[b]]
            rows.append((sp, ids[a], ids[b], dist(A, B), dist(A, mirror(B))))
D = pd.DataFrame(rows, columns=["species", "i", "j", "d_same", "d_mirror"])
D["mirror_better"] = D.d_mirror < D.d_same
D.to_csv(DERIVED / "side_pairs_distances.csv", index=False)


def lookup(sp, a, b, col):
    d = D[(D.species == sp) & (((D.i == a) & (D.j == b)) | ((D.i == b) & (D.j == a)))]
    return float(d[col].iloc[0])


# %% (ii) side groups and one-to-one matching -----------------------------------
out, chance_rows = [], []
fish_no = 0
for sp, g in feats.groupby("species"):
    ids = g.image_id.tolist()
    k = {x: n for n, x in enumerate(ids)}
    M = np.zeros((len(ids), len(ids)))
    for r in D[D.species == sp].itertuples():
        M[k[r.i], k[r.j]] = M[k[r.j], k[r.i]] = -1 if r.mirror_better else 1
    v = np.linalg.eigh(M)[1][:, -1]
    v = v * (np.sign(v.sum()) or 1)
    side = {x: (1 if v[k[x]] >= 0 else 2) for x in ids}
    s1 = [x for x in ids if side[x] == 1]
    s2 = [x for x in ids if side[x] == 2]
    # threshold: median nearest-neighbour distance within a side group
    nn = [min(lookup(sp, x, o, "d_same") for o in grp if o != x)
          for grp in (s1, s2) if len(grp) > 1 for x in grp]
    thr = float(np.median(nn))
    cost = np.array([[lookup(sp, a, b, "d_mirror") for b in s2] for a in s1])
    ra, cb = linear_sum_assignment(cost)
    paired = {s1[a_]: (s2[b_], cost[a_, b_]) for a_, b_ in zip(ra, cb)}
    # random one-to-one matchings: expected number of consecutive-number pairs
    rng = np.random.default_rng(20261228)
    small, big = (s1, s2) if len(s1) <= len(s2) else (s2, s1)
    sims = [sum(abs(num[a] - num[b]) == 1 for a, b in zip(small, rng.permutation(big)[:len(small)]))
            for _ in range(10000)]
    chance_rows.append(dict(species=sp, expected_adjacent=float(np.mean(sims)), sims=np.array(sims)))
    done = set()
    for x in s1 + s2:
        if x in done:
            continue
        fish_no += 1
        fid = f"F{fish_no:03d}"
        if x in paired:
            mate, d = paired[x]
            for img in (x, mate):
                out.append(dict(image_id=img, species=sp, side=side[img], fish_id=fid,
                                mate=mate if img == x else x, mirrored_distance=d,
                                within_nn_threshold=d <= thr, adjacent_number=abs(num[x] - num[mate]) == 1))
            done |= {x, mate}
        else:
            out.append(dict(image_id=x, species=sp, side=side[x], fish_id=fid, mate="",
                            mirrored_distance=np.nan, within_nn_threshold=False, adjacent_number=False))
            done.add(x)

F = pd.DataFrame(out).sort_values(["species", "fish_id", "side"])
F.to_csv(DERIVED / "fish_pairs.csv", index=False)
# The images used, with fish and side, and the original file name
man_ = pd.read_csv(DERIVED / "image_manifest.csv")[["image_id", "file"]]
F.merge(man_, on="image_id").assign(side=lambda d: "side " + d.side.astype(str))[
    ["species", "fish_id", "side", "image_id", "file", "mate", "adjacent_number", "mirrored_distance"]].rename(
    columns={"file": "original_file", "mate": "pair_mate", "adjacent_number": "photographed_consecutively"}
).to_csv(DERIVED / "final_images.csv", index=False)
summ = F.groupby("species").agg(otoliths=("image_id", "size"), fish=("fish_id", "nunique"),
                                side1=("side", lambda s: int((s == 1).sum())),
                                side2=("side", lambda s: int((s == 2).sum())))
summ["pairs"] = summ.otoliths - summ.fish
pr = F[F.mate.fillna("") != ""].drop_duplicates("fish_id")
obs = int(pr.adjacent_number.sum())
null = np.sum([r["sims"] for r in chance_rows], axis=0)       # species-wise random matchings, summed
check = pd.DataFrame([dict(n_otoliths=len(F), n_fish=F.fish_id.nunique(), n_pairs=len(pr),
                           n_single=int((F.mate.fillna("") == "").sum()), n_adjacent=obs,
                           expected_adjacent=float(null.mean()), p_adjacent=float((null >= obs).mean()),
                           n_within_nn=int(pr.within_nn_threshold.sum()))])
check.to_csv(DERIVED / "fish_pairing_check.csv", index=False)
print(summ.to_string()); print(check.round(4).to_string(index=False))
