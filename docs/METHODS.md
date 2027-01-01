# Methods in plain language

This note explains, step by step and without jargon where possible, what the
analysis does. The equations are the same as in the accompanying article.

## 1. Data and data check (`s01_data_audit.py`)

* 91 photographs of sagittal otoliths of five species were supplied, one folder
  per species: AC *Anodontostoma chacunda*, CD *Coilia dussumieri*, ED
  *Epinephelus diacanthus*, JG *Johnius glaucus*, MC *Mugil cephalus*.
* All fish came from one sampling programme in the creeks around Mumbai,
  north-eastern Arabian Sea (18°50′–19°20′ N, 72°47′–72°55′ E; Gorai, Manori,
  Versova, Karanja), November 2021 – November 2022 (gill and dol nets); sagittae
  photographed under an Olympus SZX16 stereo microscope at 3.2×. Four of the
  species from this programme are described in Mallik et al. (2024), Acta
  Zoologica Bulgarica 76(1): 97–104.
* Before any modelling, every pair of images was compared pixel by pixel.
  25 images were exact or near-exact copies of another image (same photograph
  saved twice). Each set of copies counts as one otolith, leaving 66 unique
  otoliths. Two of them (403_5, *A. chacunda*; 603_42, *E. diacanthus*) had not
  been properly cleaned before photography and are excluded (`EXCLUDED_IMAGES`
  in `config.py`), leaving **64 otoliths**.
* Why it matters: if one copy is used for training and the other for testing,
  the model is tested on something it has already seen (*data leakage*), and
  accuracy looks better than it is.

## 2. Outline extraction (`s02_segmentation_features.py`)

The otolith is bright on a dark background. Otsu's method picks the grey
level that best separates the two, the largest bright region is kept and
holes are filled. The outline is resampled to 512 points spaced evenly
along its length.

## 3. Classical shape features (`s02`)

* **16 shape indices**: circularity, roundness, aspect ratio, rectangularity,
  solidity, convexity, ellipse axis ratio, fractal dimension, number and depth
  of marginal lobes, and six Hu moments.

  $$C = \frac{4\pi A}{P^{2}},\; R = \frac{4A}{\pi L^{2}},\; \mathrm{AR} = \frac{L}{W},\; \mathrm{Rect} = \frac{A}{LW},\; S = \frac{A}{A_H},\; \mathrm{Cvx} = \frac{P_H}{P}$$

* **19 elliptic Fourier amplitudes**: the outline is rebuilt from ellipses of
  increasing detail (harmonics). The size of each harmonic relative to the
  first does not change if the otolith is rotated, flipped (left vs right) or
  enlarged:

  $$E_n = \frac{\sqrt{a_n^2+b_n^2+c_n^2+d_n^2}}{\sqrt{a_1^2+b_1^2+c_1^2+d_1^2}}$$

* **20 centroid-distance Fourier descriptors**: the Fourier spectrum of the
  distance from the centre to the outline.

All features ignore size, because the photographs (taken at 3.2×) carry no scale bar.

## 4. The outline as a time series (`s09_signal_decomposition.py`)

Wavelets have been used on otolith contours since 2005, as signals or
coefficients along the outline (AFORO, shapeR) or as a few selected
wavelet-packet bases (local discriminant bases). New here, to our knowledge:
using the energy of each complete scale as the descriptor itself, and using
CEEMDAN on otoliths.

Walking around the outline and recording the distance from the centre gives
a wave with 512 values, which can be treated like a price or rainfall
series:

$$x_k = \frac{r_k}{\bar r} - 1$$

* **MODWT** (maximal-overlap discrete wavelet transform, Daubechies-4, 8
  levels) splits the wave into layers from fine teeth (D1) to overall
  elongation (D8 = 1–2 undulations per outline). The share of the wave's
  energy in each layer, on a log scale, is a *wavelet energy fingerprint*.
  The undecimated transform does not depend on where the walk started.
* **CEEMDAN** (complete ensemble empirical mode decomposition with adaptive
  noise; 100 noise copies, noise size 0.005) splits the wave into intrinsic
  mode functions (IMFs) chosen by the data, not by a fixed filter. For each
  IMF we keep its energy share and its typical frequency (undulations per
  outline, from the Hilbert transform). Because the outline is closed, the
  wave is repeated three times and only the middle copy is used, so the ends
  do not distort the decomposition.

**Decompose, then model.** As in hybrid forecasting, the decomposition itself
predicts nothing. In forecasting, a model is fitted to each component and the
component forecasts are added back together. Here each component is
summarised by a few numbers (11 MODWT and 12 CEEMDAN features per otolith),
and these numbers go to the same classifiers as every other feature set (LDA,
logistic regression, SVM, k-NN, random forest; section 6). The best was LDA.

Wavelet analysis of otolith outlines has been used before (Parisi-Baradad et
al. 2005). To our knowledge, CEEMDAN has not; it is borrowed from the
decomposition-based forecasting models of Garai & Paul (2023).

## 5. Pretrained deep networks (`s10_deep_features.py`, `s11_finetune.py`; GPU)

* Each otolith is rotated so its long axis is horizontal, cropped, padded to a
  square and resized to 224 × 224 pixels. Two versions are used: the colour
  photograph (background black) and the black-and-white silhouette.
* **Frozen networks** (no retraining): ResNet-50, ConvNeXt-Tiny, DINOv2
  ViT-S/14 and DINOv2 ViT-B/14 turn each image into a list of numbers
  (384–2048 values). The list is averaged over four flips/rotations so it does
  not depend on the side of the fish. A simple classifier is then trained on
  these numbers. Model details (parameters, pretraining data, weights) are in
  `data/derived/pretrained_models.csv` and in the accompanying article.
* **Fine-tuning**: ConvNeXt-Tiny is retrained end to end inside every
  cross-validation split (fixed recipe: AdamW, 40 epochs, random rotation,
  flips and scaling).

## 6. Fair testing (`s04_classification.py`, `s06`, `s13`)

* The photographs include both sagittae of many fish (`s12_side_pairing.py`).
  Left and right sagittae are mirror images, so within a species every two
  outlines are fitted onto each other (Procrustes) as photographed and
  mirrored; the species split into two mirror-image groups (side 1, side 2),
  which are matched one-to-one by the smallest mirrored distance (Hungarian
  algorithm). Result: 29 pairs and 6 single otoliths, i.e. 35 fish. Check: 20
  of the 29 pairs carry consecutive image numbers (photographed one after the
  other), against about 6 expected by chance.
* The **fish** is the unit of testing: 4-fold cross-validation split by fish
  (both otoliths of a fish always in the same part), repeated 25 times with
  different splits (100 train–test splits). The tuning folds inside each
  training part are split by fish too (`src/cvdesign.py`).
* All tuning happens inside the training part (nested cross-validation).
* Per-fish result: the class probabilities of a fish's otoliths are averaged.
* Score: **balanced accuracy**, the mean of the five species' correct rates
  (chance = 20 %):

  $$\mathrm{BA} = \frac{1}{K}\sum_{k=1}^{K}\frac{TP_k}{n_k}$$

* Two methods are compared on identical splits with the corrected resampled
  t-test (Nadeau & Bengio 2003), which accounts for overlapping training sets.

## 7. Robustness

* RGB versus silhouette shows whether deep networks use shape or photographic
  appearance (lighting and colour differ between photo sessions, which could
  act as a shortcut).

* Wrong left–right matches (`s17_buffered_cv.py`): the cross-validation is
  repeated after removing from the training data every otolith that could be the
  other sagitta of the test otolith. Accuracy stays within 1 percentage point.
* Established wavelet methods (`s18_established_wavelets.py`): the AFORO
  coarse-to-fine search, à trous details of one level and shapeR coefficients,
  re-implemented from their papers and run on the same splits, on the outlines
  as photographed and after aligning them to a template from the training
  otoliths. After alignment they are as accurate as the energy fingerprint;
  without it they are much weaker, because they keep position along the outline.

## 8. Opaque and translucent zones (`s05_growth_zones.py`)

Grey levels are read along 72 lines from the centre to the edge. If seasonal
rings were visible, every line would show the same number of bright bands.
They do not, so these photographs cannot be used for ageing.
