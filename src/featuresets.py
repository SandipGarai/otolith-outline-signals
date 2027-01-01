"""Registry of all feature sets used for classification.

Each feature set is a matrix with one row per unique otolith, in the row
order of ``data/derived/features.csv``. Sets whose input files have not been
produced yet (decomposition, deep embeddings) are skipped, so the
classification step also runs on the hand-crafted features alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import DERIVED

# Deep-embedding model fused with the hand-crafted features (fixed a priori,
# not chosen after looking at results): the largest self-supervised model,
# on the shape-only silhouette input.
FUSION_DEEP = "DINOv2 ViT-B/14|silhouette"


@dataclass
class FeatureSet:
    name: str
    family: str          # Hand-crafted, Decomposition, Deep (frozen), Fusion
    X: np.ndarray
    columns: list[str] | None   # named columns (None for deep embeddings)


def load_feature_sets() -> tuple[pd.DataFrame, dict[str, FeatureSet]]:
    feats = pd.read_csv(DERIVED / "features.csv")
    sets = pd.read_csv(DERIVED / "feature_sets.csv")
    cols = lambda *g: sets[sets.feature_set.isin(g)].feature.tolist()  # noqa: E731
    FS: dict[str, FeatureSet] = {}

    def add(name, family, df, columns):
        FS[name] = FeatureSet(name, family, df[columns].to_numpy(float), columns)

    add("Shape indices", "Hand-crafted", feats, cols("shape_indices"))
    add("EFA", "Hand-crafted", feats, cols("efa"))
    add("CDFD", "Hand-crafted", feats, cols("cdfd"))
    add("All shape", "Hand-crafted", feats, cols("shape_indices", "efa", "cdfd"))
    add("All shape + texture", "Hand-crafted", feats, cols("shape_indices", "efa", "cdfd", "texture"))

    dec_path = DERIVED / "features_decomposition.csv"
    if dec_path.exists():
        dec = feats[["image_id"]].merge(pd.read_csv(dec_path), on="image_id", how="left")
        both = feats.merge(dec.drop(columns=["otolith_id", "species"]), on="image_id")
        add("MODWT", "Decomposition", dec, cols("modwt"))
        add("CEEMDAN", "Decomposition", dec, cols("ceemdan"))
        add("MODWT + CEEMDAN", "Decomposition", dec, cols("modwt", "ceemdan"))
        add("All shape + MODWT + CEEMDAN", "Decomposition", both,
            cols("shape_indices", "efa", "cdfd", "modwt", "ceemdan"))

    emb_path = DERIVED / "deep_embeddings.npz"
    if emb_path.exists():
        E = np.load(emb_path, allow_pickle=True)
        order = pd.Series(range(len(E["image_id"])), index=E["image_id"]).loc[feats.image_id].values
        keys = pd.read_csv(DERIVED / "deep_embedding_keys.csv")
        for _, k in keys.iterrows():
            name = f"{k.model} ({k.input})"
            FS[name] = FeatureSet(name, "Deep (frozen)", E[k.key][order], None)
        fk = keys[(keys.model + "|" + keys.input) == FUSION_DEEP]
        if dec_path.exists() and len(fk):
            hand = FS["All shape + MODWT + CEEMDAN"].X
            deep = E[fk.key.iloc[0]][order]
            FS["Shape + decomposition + DINOv2-B silhouette"] = FeatureSet(
                "Shape + decomposition + DINOv2-B silhouette", "Fusion", np.hstack([hand, deep]), None)
    return feats, FS
