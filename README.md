# Otolith outline as a signal: species identification from sagittal otolith images

Data and code for:

> Mallik A†, Garai S†\*, Paul RK, Misra T\*. *Otolith outlines as signals: wavelet–CEEMDAN energy fingerprints and mirror-image pairing for interpretable, leakage-aware fish species identification.* (manuscript in preparation; † equal contribution, \* corresponding authors)
>
> Contact: Sandip Garai, <sandipnicksandy@gmail.com>; Tanuj Misra, <tanujmisra102@gmail.com>

This repository holds the photographs, every analysis script and every derived data file. One command (`./run_all.sh`) reproduces every number of the article in `results/summary.json`. The figures and tables of the article are published with the article; each one is drawn from the derived data files in `data/derived`.

## What the study does

* **Data:** 91 photographs of sagittal otoliths of five species. An audit finds 25 exact or near-exact duplicates (66 unique otoliths); two otoliths that were not properly cleaned are excluded, so the analysis uses 64 otoliths. Left and right sagittae are matched into 35 fish, and every cross-validation splits by fish.

| Code | Species | Family | Images | Unique |
|---|---|---|---|---|
| AC | *Anodontostoma chacunda* | Dorosomatidae | 20 | 13 |
| CD | *Coilia dussumieri* | Engraulidae | 16 | 8 |
| ED | *Epinephelus diacanthus* | Epinephelidae | 13 | 12 |
| JG | *Johnius glaucus* | Sciaenidae | 16 | 8 |
| MC | *Mugil cephalus* | Mugilidae | 26 | 25 |

* **Three routes to species identification:**
  1. classical shape indices, elliptic Fourier and centroid-distance Fourier descriptors;
  2. the outline read as a periodic signal and decomposed with **MODWT** (wavelet) and **CEEMDAN**. The decomposition only produces features (energy per scale, entropy, instantaneous frequency); these features are then classified like any other feature set ("decompose, then model");
  3. pretrained networks (ResNet-50, ConvNeXt-Tiny, DINOv2 ViT-S/14 and ViT-B/14), used frozen or fine-tuned, on colour photographs and on silhouettes.
* **Classifiers:** shrinkage LDA, logistic regression, RBF-SVM, k-NN and random forest, all evaluated with nested, stratified 4-fold cross-validation repeated 25 times. Comparisons use the corrected resampled t-test with Holm adjustment.
* **Growth zones:** a feasibility test of counting opaque and translucent zones along 72 radii.

Main results are in `results/summary.json`; plain-language methods with equations are in `docs/METHODS.md`.

## Repository layout

```
otolith_ml/
├── data/
│   ├── raw/{AC,CD,ED,JG,MC}/      91 photographs as supplied (JPEG)
│   ├── derived/                   every data file behind a reported number, table or figure (CSV / NPZ)
│   │   ├── final_images.csv       the 64 images used: species, fish, side, original file, its pair
│   │   └── images_not_used.csv    the 27 images left out and why (25 copies; 2 otoliths not properly cleaned)
│   └── LICENSE.md                 CC BY 4.0 for photographs and derived data
├── src/                           analysis scripts (VS Code "# %%" cells; each runs alone)
│   ├── config.py                  paths, species, seed, CV settings
│   ├── featuresets.py             registry of the 18 feature sets
│   ├── s01_data_audit.py          manifest, exact and near-exact duplicates
│   ├── s02_segmentation_features.py  segmentation, outlines, classical features
│   ├── s12_side_pairing.py        left/right side groups; sagittae matched into fish (CV groups)
│   ├── cvdesign.py                fish-grouped outer and inner cross-validation
│   ├── s03_statistics.py          Kruskal–Wallis, PERMANOVA, PCA, LDA
│   ├── s04_classification.py      nested repeated CV, 5 classifiers × 18 feature sets
│   ├── s05_growth_zones.py        radial grey-level profiles
│   ├── s06_model_evaluation.py    reference model, permutation test, importance, leakage
│   ├── s09_signal_decomposition.py   MODWT and CEEMDAN features
│   ├── s10_deep_features.py       frozen embeddings of 4 pretrained networks   [GPU]
│   ├── s11_finetune.py            fine-tuned ConvNeXt-Tiny                     [GPU]
│   ├── s13_advanced_evaluation.py route comparison, corrected t-tests
│   ├── s16_decomposition_sensitivity.py  wavelet filter/depth and CEEMDAN noise settings
│   ├── s17_buffered_cv.py         CV with every plausible other sagitta removed from training
│   ├── s18_established_wavelets.py  same splits: AFORO search, à trous details, shapeR coefficients
│   └── s15_summary.py             results/summary.json: the single source of numbers
├── results/
│   ├── models/                    final fitted reference model (joblib)
│   └── summary.json
├── docs/METHODS.md                plain-language methods with equations
├── requirements.txt, requirements-gpu.txt
├── run_all.sh, run_all.py         one-command reproduction
├── CITATION.cff, .zenodo.json, LICENSE (MIT, code)
```

## Installation

Tested with Python 3.13. With [uv](https://docs.astral.sh/uv/) or plain venv:

```bash
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                             # CPU steps
pip install PyWavelets==1.10.0 EMD-signal==1.10.16          # decomposition (s09)
```

For the GPU steps (s10, s11), add PyTorch built for your CUDA version, then the rest:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
```

Blackwell GPUs (RTX PRO 6000, RTX 50xx) need a CUDA ≥ 12.8 build.

**Pretrained weights** are downloaded from the Hugging Face hub on first use (timm names in Table 2 of the paper). On a machine with slow or no internet, download `model.safetensors` from `https://huggingface.co/timm/<timm name>/resolve/main/model.safetensors`, save it as `<weights dir>/<timm name>.safetensors`, and run with

```bash
export OTOLITH_WEIGHTS_DIR=/path/to/weights HF_HUB_OFFLINE=1
```

## Reproducing everything

```bash
./run_all.sh              # GPU steps run only if a CUDA GPU is found
./run_all.sh --no-gpu     # CPU only: reuses the saved embeddings and fine-tuning predictions
./run_all.sh --gpu        # force the GPU steps
```

(On Windows: `python run_all.py …` with the same options.) Each step writes a log to `logs/`.

* **CPU workers:** `OTOLITH_N_JOBS` sets the number of CPU workers (default: all cores but one). On a shared server set it to a fair share, e.g. `OTOLITH_N_JOBS=16 ./run_all.sh`.
* **Run time:** `s04` (5 classifiers × 18 feature sets × 100 outer splits, with inner grid search) is the longest CPU step; the whole CPU-only run (`--no-gpu`) takes about 40 min on 2 cores and reproduces `results/summary.json` exactly.
* **Fine-tuning:** `s11` takes about 42 min for 5 repeats × 4 folds per input type on one RTX PRO 6000. `OTOLITH_FT_REPEATS` sets the number of repeats; the published results use 5.
* **Long jobs on a server:** run them in `tmux` or with `nohup ./run_all.sh > run.log 2>&1 &`.

## Reproducibility notes

* One seed (`SEED = 20261203` in `config.py`) controls all splits, permutations and models. All methods share identical cross-validation splits.
* The unit of analysis is the **fish**: `data/derived/duplicate_pairs.csv` lists the duplicates, `data/derived/images_not_used.csv` every image left out and why, and `data/derived/final_images.csv` the images used with their fish and side (left and right sagittae matched by shape in `s12`; side 1/side 2 are the two mirror-image groups). `s06` shows how ignoring copies and fish inflates accuracy.
* Cross-validation splits by fish (both sagittae of a fish in the same fold), hyper-parameters are tuned inside the training folds only (nested CV, also split by fish), and scaling is fitted on training data only.
* Every reported number is written by `src/s15_summary.py` to `results/summary.json`.
* The deep-learning steps were run with PyTorch 2.11.0 (CUDA 12.8) and timm 1.0.32 on an NVIDIA RTX PRO 6000 Blackwell (`data/derived/deep_environment.csv`). GPU arithmetic is not bit-identical across hardware, so re-running s10–s11 elsewhere may change the last digits.

## Licence and citation

Code: MIT (`LICENSE`). Photographs and derived data: CC BY 4.0 (`data/LICENSE.md`). Please cite the dataset (`CITATION.cff`; https://doi.org/10.5281/zenodo.25861004) and the article.
