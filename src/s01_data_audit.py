# %% [markdown]
# # 01 · Data audit
# Builds an image manifest and detects duplicated images.
#
# Duplicates are detected in two ways:
# 1. identical file bytes (MD5 hash);
# 2. identical decoded pixels (MD5 of the pixel array), which also catches
#    copies that were re-saved with different metadata.
#
# Each set of identical images is given one `otolith_id`; only the first file
# of each set is kept for analysis (`keep = True`). Keeping both copies would
# let the same otolith appear in training and test folds (data leakage).

# %%
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pandas as pd

from config import DERIVED, EXCLUDED_IMAGES, EXCLUSION_REASON, RAW_DIR, list_images

# %%
rows = []
for p in list_images():
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    rows.append(
        dict(
            file=str(p.relative_to(RAW_DIR)).replace("\\", "/"),
            species=p.parent.name,
            image_id=p.stem,
            width=img.shape[1],
            height=img.shape[0],
            bytes=p.stat().st_size,
            md5_file=hashlib.md5(p.read_bytes()).hexdigest(),
            md5_pixels=hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest(),
        )
    )
man = pd.DataFrame(rows)

# %% Near-identical check on decoded pixels
# Some copies differ only by a few re-encoded bytes (e.g. max difference of
# 2 grey levels in <0.1 % of pixels). Two images of the same size are treated
# as the same photograph when their mean absolute pixel difference is below
# NEAR_DUP_MAD grey levels (genuinely different photographs differ by > 3).
NEAR_DUP_MAD = 0.5
arrays = [cv2.imread(str(RAW_DIR / f)).astype(np.int16) for f in man.file]
parent = list(range(len(man)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


pair_rows, min_distinct = [], np.inf
for i in range(len(man)):
    for j in range(i + 1, len(man)):
        if arrays[i].shape != arrays[j].shape:
            continue
        mad = float(np.abs(arrays[i] - arrays[j]).mean())
        if mad >= NEAR_DUP_MAD:
            min_distinct = min(min_distinct, mad)
        if mad < NEAR_DUP_MAD:
            parent[find(j)] = find(i)
            pair_rows.append(dict(image_a=man.image_id[i], image_b=man.image_id[j],
                                  species_a=man.species[i], species_b=man.species[j],
                                  mean_abs_diff=round(mad, 5)))
pd.DataFrame(pair_rows).to_csv(DERIVED / "duplicate_pairs.csv", index=False)
pd.DataFrame([dict(near_dup_threshold=NEAR_DUP_MAD, max_mad_within_duplicates=max(r["mean_abs_diff"] for r in pair_rows),
                   min_mad_between_distinct_images=min_distinct)]).to_csv(DERIVED / "duplicate_thresholds.csv", index=False)
print("Smallest difference between distinct images:", round(min_distinct, 2))

# %% Group identical images and keep the first of each group
man["group"] = [find(i) for i in range(len(man))]
man["otolith_id"] = man.groupby("group", sort=False).ngroup().map(lambda i: f"O{i + 1:03d}")
man["unique"] = ~man.duplicated("group", keep="first")
# exclusion applies to the otolith, i.e. to every copy of an excluded image
excl_groups = set(man.loc[man.image_id.isin(EXCLUDED_IMAGES), "group"])
man["excluded"] = np.where(man.group.isin(excl_groups), EXCLUSION_REASON, "")
man["keep"] = man.unique & (man.excluded == "")
first = man[man.unique].set_index("group")["image_id"]
man["duplicate_of"] = np.where(man.unique, "", man.group.map(first))
man = man.drop(columns="group")

# Species consistency check: a duplicated image must not carry two labels
lab = man.groupby("otolith_id")["species"].nunique()
assert (lab == 1).all(), "Identical images found under different species"

man.to_csv(DERIVED / "image_manifest.csv", index=False)

# Images not used, with the reason (copies and excluded otoliths)
nu = man[~man.keep].copy()
nu["reason"] = [("copy of " + d + "; " if d else "") + e if e else "copy of " + d
                for d, e in zip(nu.duplicate_of.fillna(""), nu.excluded.fillna(""))]
nu[["species", "image_id", "file", "reason"]].to_csv(DERIVED / "images_not_used.csv", index=False)

# %% Summary table
summ = (
    man.groupby("species")
    .agg(images_supplied=("file", "size"), unique_otoliths=("unique", "sum"),
         excluded=("excluded", lambda e: int(((e != "") & man.loc[e.index, "unique"]).sum())),
         otoliths_analysed=("keep", "sum"))
    .assign(duplicates_removed=lambda d: d.images_supplied - d.unique_otoliths)
    [["images_supplied", "duplicates_removed", "unique_otoliths", "excluded", "otoliths_analysed"]]
    .reset_index()
)
tot = summ.drop(columns="species").sum().to_frame().T.assign(species="Total")
summ = pd.concat([summ, tot], ignore_index=True)
summ.to_csv(DERIVED / "data_audit_summary.csv", index=False)
print(summ.to_string(index=False))
print("\nImage sizes:", man[["width", "height"]].drop_duplicates().values.tolist())
print("Duplicate pairs:\n", man.loc[~man.unique, ["image_id", "duplicate_of"]].to_string(index=False))
print("Excluded:", man.loc[man.excluded != "", "image_id"].tolist())
