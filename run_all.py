"""Run the complete pipeline in order.

    python run_all.py              # everything; GPU steps only if a CUDA GPU is present
    python run_all.py --gpu        # force the GPU steps (s10, s11)
    python run_all.py --no-gpu     # reuse the saved deep-learning outputs in data/derived

Each step writes its outputs to data/derived, results/ or logs/, so any step can
also be run alone (cd src; python s12_side_pairing.py).
Times: CPU steps about 40 min on 2 cores (s04 about 32 min); s10 a few minutes and
s11 about 42 min (5 repeats) on one RTX PRO 6000.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
LOGS = REPO / "logs"
LOGS.mkdir(exist_ok=True)


def has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


gpu = "--gpu" in sys.argv or ("--no-gpu" not in sys.argv and has_cuda())

STEPS = [
    "s01_data_audit.py",             # duplicates, manifest
    "s02_segmentation_features.py",  # outlines, classical features
    "s12_side_pairing.py",           # left/right side groups, sagittae matched into fish
    "s03_statistics.py",             # Kruskal-Wallis, PERMANOVA, PCA, LDA
    "s09_signal_decomposition.py",   # MODWT and CEEMDAN features
    *(["s10_deep_features.py",       # frozen embeddings (GPU)
       "s11_finetune.py"] if gpu else []),  # fine-tuning (GPU)
    "s04_classification.py",         # nested repeated CV, all feature sets
    "s05_growth_zones.py",           # opaque / translucent zone feasibility
    "s06_model_evaluation.py",       # reference model, importance, leakage
    "s13_advanced_evaluation.py",    # route comparison, corrected t-tests
    "s16_decomposition_sensitivity.py",  # wavelet filter/depth, CEEMDAN noise
    "s17_buffered_cv.py",            # effect of possible wrong left-right matches
    "s18_established_wavelets.py",   # head-to-head with AFORO and shapeR methods
    "s15_summary.py",                # results/summary.json (every reported number)
]
if not gpu:
    need = ["deep_embeddings.npz", "finetune_predictions.csv"]
    missing = [f for f in need if not (REPO / "data" / "derived" / f).exists()]
    if missing:
        sys.exit(f"No GPU and saved deep-learning outputs missing: {missing}")
    print("No GPU: reusing saved embeddings and fine-tuning predictions in data/derived.")

os.environ.setdefault("OTOLITH_FT_REPEATS", "5")
for step in STEPS:
    t0 = time.time()
    print(f"=== {step}", flush=True)
    with open(LOGS / f"{step[:-3]}.log", "w") as log:
        subprocess.run([sys.executable, step], cwd=REPO / "src", check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    print(f"--- done in {time.time() - t0:.0f} s", flush=True)

print("All done.")
