# %% [markdown]
# # 11 · Fine-tuning a pretrained network inside the outer cross-validation (GPU)
# The frozen-feature approach of step 10 is complemented by end-to-end
# fine-tuning: all weights of a pretrained ConvNeXt-Tiny are updated on the
# training otoliths of each outer split and the held-out otoliths are then
# predicted. The training recipe is fixed in advance (no tuning on test
# data); there is no inner validation set, so the number of epochs is fixed.
#
# Recipe: AdamW (lr 1e-4 for the backbone, 1e-3 for the new 5-class head,
# weight decay 0.05), cosine schedule with 3 warm-up epochs, 40 epochs,
# batch 16, bfloat16 mixed precision, class-weighted cross-entropy with
# label smoothing 0.1. Augmentation on the GPU: random rotation (0–360°),
# horizontal/vertical flips, scaling 0.85–1.15 and translation ±5 %; for RGB
# input also brightness/contrast ±20 %. Test-time augmentation averages the
# four flip/rotation variants used in step 10.
#
# The same outer splits as step 04 are used (OTOLITH_FT_REPEATS, default 25
# repeats × 4 folds), for both RGB and silhouette inputs.

# %%
from __future__ import annotations

import math
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

from config import CV_FOLDS, DERIVED, SEED
from cvdesign import fish_groups, outer_splits

ARCH = "convnext_tiny.fb_in22k_ft_in1k"
EPOCHS, BATCH, WARMUP = 40, 16, 3
LR_BACKBONE, LR_HEAD, WD = 1e-4, 1e-3, 0.05
REPEATS = int(os.environ.get("OTOLITH_FT_REPEATS", 25))
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
torch.set_num_threads(1)

D = np.load(DERIVED / "dl_inputs.npz", allow_pickle=True)
feats = pd.read_csv(DERIVED / "features.csv")
order = pd.Series(range(len(D["image_id"])), index=D["image_id"]).loc[feats.image_id].values
y_str = feats.species.values
CLASSES = np.unique(y_str)
y = np.searchsorted(CLASSES, y_str)
GROUPS = fish_groups(feats.image_id)
SPLITS = outer_splits(y_str, GROUPS, REPEATS)  # identical to step 04 for the first REPEATS


def augment(x: torch.Tensor, rgb: bool, g: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    ang = torch.rand(n, generator=g, device=x.device) * 2 * math.pi
    sc = 0.85 + 0.30 * torch.rand(n, generator=g, device=x.device)
    tx, ty = (torch.rand(2, n, generator=g, device=x.device) - 0.5) * 0.10
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    flip = torch.where(torch.rand(n, generator=g, device=x.device) < 0.5, -1.0, 1.0)
    theta[:, 0, 0] *= flip
    theta[:, 1, 0] *= flip
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    if rgb:
        b = 1 + (torch.rand(n, 1, 1, 1, generator=g, device=x.device) - 0.5) * 0.4
        c = 1 + (torch.rand(n, 1, 1, 1, generator=g, device=x.device) - 0.5) * 0.4
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
    return x.clamp(0, 1)


def run_split(k: int, variant: str, X01: torch.Tensor, mean, std):
    tr, te = SPLITS[k]
    torch.manual_seed(SEED + k)
    g = torch.Generator(device=device).manual_seed(SEED + k)
    model = timm.create_model(ARCH, pretrained=True, num_classes=len(CLASSES)).to(device)
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": LR_BACKBONE}, {"params": head, "lr": LR_HEAD}],
                            weight_decay=WD)
    steps_per_epoch = math.ceil(len(tr) / BATCH)
    total = EPOCHS * steps_per_epoch

    def lr_lambda(step):
        w = WARMUP * steps_per_epoch
        return (step + 1) / w if step < w else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    counts = np.bincount(y[tr], minlength=len(CLASSES))
    w_cls = torch.tensor(len(tr) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    ytr = torch.tensor(y[tr], device=device)
    Xtr = X01[tr]
    model.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr), generator=g, device=device)
        for s in range(steps_per_epoch):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            xb = (augment(Xtr[idx], variant == "RGB", g) - mean) / std
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = F.cross_entropy(model(xb).float(), ytr[idx], weight=w_cls, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    xt = (X01[te] - mean) / std
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        p = torch.stack([model(v).float().softmax(1) for v in
                         (xt, xt.flip(-1), xt.flip(-2), xt.flip(-1).flip(-2))]).mean(0)
    del model, opt
    return te, p.float().cpu().numpy()


# %%
if __name__ == "__main__":
    cfg = timm.data.resolve_data_config({}, model=timm.create_model(ARCH, pretrained=False))
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    pred_rows, t0 = [], time.time()
    for variant, key in (("silhouette", "silhouette"), ("RGB", "rgb")):
        X01 = torch.tensor(D[key][order], device=device).permute(0, 3, 1, 2).float() / 255.0
        for k in range(len(SPLITS)):
            te, prob = run_split(k, variant, X01, mean, std)
            for i, pr in zip(te, prob):
                pred_rows.append(dict(model="ConvNeXt-T fine-tuned", input=variant, repeat=k // CV_FOLDS,
                                      fold=k, image_id=feats.image_id[i], fish_id=GROUPS[i], observed=y_str[i],
                                      predicted=CLASSES[pr.argmax()], **{f"p_{c}": pr[j] for j, c in enumerate(CLASSES)}))
            print(f"{variant}: {k + 1}/{len(SPLITS)} splits, {time.time() - t0:.0f} s", flush=True)
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(DERIVED / "finetune_predictions.csv", index=False)
    rows = []
    for (v, r), d in preds.groupby(["input", "repeat"]):
        rows.append(dict(model="ConvNeXt-T fine-tuned", input=v, repeat=r,
                         balanced_accuracy=balanced_accuracy_score(d.observed, d.predicted),
                         macro_f1=f1_score(d.observed, d.predicted, average="macro"),
                         kappa=cohen_kappa_score(d.observed, d.predicted)))
    sc = pd.DataFrame(rows)
    sc.to_csv(DERIVED / "finetune_scores_by_repeat.csv", index=False)
    pcols = [f"p_{c}" for c in CLASSES]
    fl = []
    for (v, r), d in preds.groupby(["input", "repeat"]):
        f_ = d.groupby("fish_id").agg(observed=("observed", "first"), **{c: (c, "mean") for c in pcols})
        fl.append(dict(input=v, repeat=r, balanced_accuracy=balanced_accuracy_score(
            f_.observed, CLASSES[f_[pcols].values.argmax(1)])))
    pd.DataFrame(fl).to_csv(DERIVED / "finetune_scores_fish_level_by_repeat.csv", index=False)
    fold_rows = [dict(input=v, fold=f, balanced_accuracy=balanced_accuracy_score(d.observed, d.predicted))
                 for (v, f), d in preds.groupby(["input", "fold"])]
    pd.DataFrame(fold_rows).to_csv(DERIVED / "finetune_scores_by_fold.csv", index=False)
    pd.DataFrame([dict(architecture=ARCH, epochs=EPOCHS, batch=BATCH, lr_backbone=LR_BACKBONE,
                       lr_head=LR_HEAD, weight_decay=WD, warmup_epochs=WARMUP, label_smoothing=0.1,
                       repeats=REPEATS, folds=CV_FOLDS, seconds=round(time.time() - t0))]
                 ).to_csv(DERIVED / "finetune_settings.csv", index=False)
    print(sc.groupby("input")[["balanced_accuracy", "macro_f1", "kappa"]].agg(["mean", "std"]).round(3))
