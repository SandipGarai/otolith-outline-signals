# %% [markdown]
# # 10 · Deep features from pretrained vision models (transfer learning; GPU)
# With 66 otoliths, training a network from scratch is not sensible. Instead,
# networks pretrained on millions of natural images are used as fixed
# feature extractors ("frozen backbones"), and a simple classifier is
# trained on their output in step 04, under the same nested CV as the
# hand-crafted features.
#
# Input images
# * The otolith mask from step 02 is rotated so that its major axis is
#   horizontal, cropped with an 8 % margin and padded to a square, then
#   resized to 224 × 224 pixels.
# * Two input versions: **RGB** (colour photograph, background set to black)
#   and **silhouette** (white otolith on black, shape only). Comparing them
#   shows whether a network relies on shape or on appearance (colour,
#   illumination), which may differ between photo sessions.
# * Test-time augmentation: the embedding is the average over the identity,
#   horizontal flip, vertical flip and 180° rotation, so it does not depend
#   on whether a left or right otolith was photographed.
#
# Models (timm weights from the Hugging Face hub; details written to
# data/derived/pretrained_models.csv): ResNet-50, ConvNeXt-Tiny,
# DINOv2 ViT-S/14 and DINOv2 ViT-B/14.

# %%
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch

from config import DERIVED, RAW_DIR, SEED

MODELS = {
    "ResNet-50": "resnet50.a1_in1k",
    "ConvNeXt-T": "convnext_tiny.fb_in22k_ft_in1k",
    "DINOv2 ViT-S/14": "vit_small_patch14_dinov2.lvd142m",
    "DINOv2 ViT-B/14": "vit_base_patch14_dinov2.lvd142m",
}
PRETRAIN = {
    "resnet50.a1_in1k": "ImageNet-1k (1.28 M labelled images), supervised; timm A1 training recipe",
    "convnext_tiny.fb_in22k_ft_in1k": "ImageNet-22k (≈14 M labelled images), supervised, fine-tuned on ImageNet-1k",
    "vit_small_patch14_dinov2.lvd142m": "LVD-142M (142 M curated unlabelled images), self-supervised DINOv2",
    "vit_base_patch14_dinov2.lvd142m": "LVD-142M (142 M curated unlabelled images), self-supervised DINOv2",
}
SIZE, MARGIN = 224, 0.08
# Optional local weight files (same files as on the hub), e.g. when the hub
# download stalls: OTOLITH_WEIGHTS_DIR/<timm_name>.safetensors
WEIGHTS_DIR = os.environ.get("OTOLITH_WEIGHTS_DIR", "")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)

man = pd.read_csv(DERIVED / "image_manifest.csv").query("keep").reset_index(drop=True)
C = dict(np.load(DERIVED / "contours.npz"))


# %% Image preparation ----------------------------------------------------
def prepare(img_bgr: np.ndarray, contour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned square RGB (masked) and silhouette images, uint8."""
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [contour.astype(np.int32)], 255)
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    cx, cy = pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov((pts - [cx, cy]).T))
    major = evec[:, np.argmax(ev)]
    ang = np.degrees(np.arctan2(major[1], major[0]))
    big = int(np.ceil(np.hypot(h, w))) + 4
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[:, 2] += [big / 2 - cx, big / 2 - cy]
    rgb = cv2.warpAffine(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), M, (big, big), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(mask, M, (big, big), flags=cv2.INTER_NEAREST)
    rgb[m == 0] = 0
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN))
    cxx, cyy = (x0 + x1) // 2, (y0 + y1) // 2
    pad = side
    rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    m = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sl = np.s_[cyy + pad - side // 2: cyy + pad - side // 2 + side, cxx + pad - side // 2: cxx + pad - side // 2 + side]
    rgb = cv2.resize(rgb[sl], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    sil = cv2.resize(m[sl], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return rgb, np.repeat(sil[:, :, None], 3, axis=2)


def tta(x: torch.Tensor) -> list[torch.Tensor]:
    return [x, x.flip(-1), x.flip(-2), x.flip(-1).flip(-2)]


# %%
if __name__ == "__main__":
    rgbs, sils = [], []
    for _, r in man.iterrows():
        a, b = prepare(cv2.imread(str(RAW_DIR / r.file)), C[r.image_id])
        rgbs.append(a)
        sils.append(b)
    np.savez_compressed(DERIVED / "dl_inputs.npz", rgb=np.stack(rgbs), silhouette=np.stack(sils),
                        image_id=man.image_id.values, species=man.species.values)

    info, emb_store = [], {}
    for label, name in MODELS.items():
        t0 = time.time()
        kw = dict(pretrained=True, num_classes=0)
        local = os.path.join(WEIGHTS_DIR, f"{name}.safetensors") if WEIGHTS_DIR else ""
        if local and os.path.exists(local):
            kw["pretrained_cfg_overlay"] = dict(file=local)
        if "vit" in name:
            kw["img_size"] = SIZE
        model = timm.create_model(name, **kw)
        model.eval().to(device)
        cfg = timm.data.resolve_data_config({}, model=model)
        mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
        for variant, arr in (("RGB", rgbs), ("silhouette", sils)):
            x = torch.tensor(np.stack(arr), device=device).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                e = torch.stack([model(v).float() for v in tta(x)]).mean(0)
            emb_store[f"{label}|{variant}"] = e.cpu().numpy()
        n_params = sum(p.numel() for p in model.parameters())
        pt_cfg = getattr(model, "pretrained_cfg", {}) or {}
        info.append(dict(model=label, timm_name=name, hf_hub_id=pt_cfg.get("hf_hub_id", ""),
                         architecture=type(model).__name__, parameters_million=round(n_params / 1e6, 1),
                         embedding_dim=int(e.shape[1]), pretraining=PRETRAIN[name],
                         native_input=str(pt_cfg.get("input_size", "")), input_used=f"3x{SIZE}x{SIZE}",
                         normalisation_mean=str(tuple(round(v, 3) for v in cfg["mean"])),
                         normalisation_std=str(tuple(round(v, 3) for v in cfg["std"])),
                         license=pt_cfg.get("license", ""), seconds=round(time.time() - t0, 1)))
        print(info[-1], flush=True)
        del model
        torch.cuda.empty_cache()

    np.savez_compressed(DERIVED / "deep_embeddings.npz", image_id=man.image_id.values,
                        **{k.replace("/", "_"): v for k, v in emb_store.items()})
    keys = pd.DataFrame([(k.split("|")[0], k.split("|")[1], k.replace("/", "_")) for k in emb_store],
                        columns=["model", "input", "key"])
    keys.to_csv(DERIVED / "deep_embedding_keys.csv", index=False)
    pd.DataFrame(info).to_csv(DERIVED / "pretrained_models.csv", index=False)
    env = dict(torch=torch.__version__, timm=timm.__version__, cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    pd.DataFrame([env]).to_csv(DERIVED / "deep_environment.csv", index=False)
    print(env)
