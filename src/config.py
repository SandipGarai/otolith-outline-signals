"""Shared paths, constants and helpers for the otolith analysis.

All scripts import from here so that paths and random seeds are defined once.
The raw images are in ``data/raw/<species code>/`` inside the repository
(91 JPEG files, as supplied). Override with the environment variable
``OTOLITH_RAW_DIR`` if the images live elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("OTOLITH_RAW_DIR", REPO / "data" / "raw"))

DERIVED = REPO / "data" / "derived"          # data behind every table/figure
RESULTS = REPO / "results"
MODEL_DIR = RESULTS / "models"
for _d in (DERIVED, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Study constants
# --------------------------------------------------------------------------
SEED = 20261203
SPECIES = ["AC", "CD", "ED", "JG", "MC"]      # folder codes as supplied
SPECIES_NAMES = {                              # binomials supplied by the authors
    "AC": "Anodontostoma chacunda",
    "CD": "Coilia dussumieri",
    "ED": "Epinephelus diacanthus",
    "JG": "Johnius glaucus",
    "MC": "Mugil cephalus",
}
SPECIES_FAMILY = {"AC": "Dorosomatidae", "CD": "Engraulidae", "ED": "Epinephelidae",
                  "JG": "Sciaenidae", "MC": "Mugilidae"}
SPECIES_SHORT = {k: f"{v.split()[0][0]}. {v.split()[1]}" for k, v in SPECIES_NAMES.items()}
# Images excluded before analysis: the otoliths had not been properly cleaned
# before photography (information from the first author, who prepared them)
EXCLUDED_IMAGES = ["403_5", "603_42"]
EXCLUSION_REASON = "otolith not properly cleaned before photography"
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

N_HARMONICS = 20      # elliptic Fourier harmonics
N_CDFD = 20           # centroid-distance Fourier descriptors
N_CONTOUR = 512       # contour points after resampling

# Cross-validation design (smallest class has 8 unique otoliths)
CV_FOLDS = 4
CV_REPEATS = 25
INNER_FOLDS = 3
N_PERMUTATIONS = 200

N_JOBS = int(os.environ.get("OTOLITH_N_JOBS", max(1, (os.cpu_count() or 2) - 1)))


def rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def list_images() -> list[Path]:
    """All raw image files, sorted by species then numeric id."""
    files = [p for p in RAW_DIR.rglob("*") if p.suffix.lower() in IMG_EXT]

    def key(p: Path):
        stem = p.stem
        num = int(stem.split("_")[-1]) if stem.split("_")[-1].isdigit() else 0
        return (p.parent.name, num)

    return sorted(files, key=key)
