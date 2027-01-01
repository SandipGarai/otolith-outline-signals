"""Cross-validation design shared by all modelling steps.

The unit of resampling is the fish: the two sagittae matched to one fish in
``s12_side_pairing.py`` always fall in the same fold, in the outer and in the
inner (tuning) cross-validation, so no fish is ever in training and test at once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from config import CV_FOLDS, DERIVED, SEED


def fish_groups(image_ids) -> np.ndarray:
    """Fish identifier for each image (from data/derived/fish_pairs.csv)."""
    fp = pd.read_csv(DERIVED / "fish_pairs.csv").set_index("image_id").fish_id
    return fp.loc[list(image_ids)].values


def outer_splits(y, groups, n_repeats: int, seed: int = SEED) -> list:
    """n_repeats × CV_FOLDS (train, test) index pairs, stratified by species, grouped by fish."""
    out = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed + r)
        out.extend(cv.split(np.zeros(len(y)), y, groups))
    return out


def fit(model, X, y, groups):
    """Fit; a tuned model receives the fish groups so its inner folds are grouped too."""
    if isinstance(model, GridSearchCV):
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)
