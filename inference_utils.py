"""
================================================================================
  inference_utils.py
  Pure utility functions extracted from 05_inference.py so they can be
  imported by server.py without running the full script.

  DO NOT modify — keep in sync with 05_inference.py if you update it.
================================================================================
"""

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path: str) -> np.ndarray:
    return nib.load(path).get_fdata(dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# NORMALISATION  (must match 04_train.py / 05_inference.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_ct(vol: np.ndarray) -> np.ndarray:
    return ((np.clip(vol, -1000.0, 3000.0) + 1000.0) / 4000.0).astype(np.float32)


def normalize_pet(vol: np.ndarray) -> np.ndarray:
    return (np.clip(vol, 0.0, 20.0) / 20.0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# RESAMPLING
# ─────────────────────────────────────────────────────────────────────────────

def safe_resample(vol: np.ndarray, target_shape: tuple, order: int) -> np.ndarray:
    if vol.shape == target_shape:
        return vol
    factors = np.array(target_shape, dtype=float) / np.array(vol.shape, dtype=float)
    out     = zoom(vol, factors, order=order, prefilter=False)
    result  = np.zeros(target_shape, dtype=vol.dtype)
    s       = tuple(slice(0, min(out.shape[i], target_shape[i])) for i in range(3))
    result[s] = out[s]
    return result


def upsample_depth(vol: np.ndarray, target_depth: int, order: int = 1) -> np.ndarray:
    D      = vol.shape[0]
    factor = target_depth / D
    out    = zoom(vol, (factor, 1.0, 1.0), order=order, prefilter=False)
    if out.shape[0] < target_depth:
        pad = target_depth - out.shape[0]
        out = np.pad(out, ((0, pad), (0, 0), (0, 0)), mode='edge')
    elif out.shape[0] > target_depth:
        out = out[:target_depth]
    return out.astype(vol.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# SLIDING-WINDOW INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_volume(
    model,
    ct_vol:       np.ndarray,
    pet_vol,                    # np.ndarray or None (CT-only mode)
    target_depth: int,
    patch_size:   tuple,
    device,
    step:         float = 0.5,
) -> np.ndarray:
    """
    Sliding-window inference on a full volume.
    50% overlap (step=0.5) averages predictions across patches.
    pet_vol=None → CT-only mode (PET channel zeroed).
    Returns binary uint8 mask same spatial size as upsampled volume.
    """
    if pet_vol is None:
        pet_vol = np.zeros_like(ct_vol)

    ct_up  = upsample_depth(ct_vol,  target_depth, order=1)
    pet_up = upsample_depth(pet_vol, target_depth, order=1)

    volume     = np.stack([pet_up, ct_up], axis=0)   # [2, D, H, W]
    D, H, W    = ct_up.shape
    pd, ph, pw = patch_size

    acc = np.zeros((2, D, H, W), dtype=np.float32)
    cnt = np.zeros((   D, H, W), dtype=np.float32)

    sd = max(1, int(pd * step))
    sh = max(1, int(ph * step))
    sw = max(1, int(pw * step))

    model.eval()
    for d0 in range(0, max(D - pd + 1, 1), sd):
        d0 = min(d0, D - pd)
        for h0 in range(0, max(H - ph + 1, 1), sh):
            h0 = min(h0, H - ph)
            for w0 in range(0, max(W - pw + 1, 1), sw):
                w0    = min(w0, W - pw)
                patch = volume[:, d0:d0+pd, h0:h0+ph, w0:w0+pw]
                t     = torch.tensor(patch[None], dtype=torch.float32).to(device)
                prob  = F.softmax(model(t), 1)[0].cpu().numpy()
                acc[:, d0:d0+pd, h0:h0+ph, w0:w0+pw] += prob
                cnt[   d0:d0+pd, h0:h0+ph, w0:w0+pw] += 1.0

    cnt = np.maximum(cnt, 1)
    return np.argmax(acc / cnt[None], axis=0).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# STATS  (no ground truth needed)
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats_from_mask(mask: np.ndarray, affine: np.ndarray) -> dict:
    """Compute tumour volume from predicted mask only (no GT needed)."""
    vox_dims = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    vox_vol  = float(np.prod(vox_dims))
    n_vox    = int(np.sum(mask > 0))
    vol_cc   = round((n_vox * vox_vol) / 1000, 2)
    return {
        "voxel_count": n_vox,
        "volume_cc":   vol_cc,
    }
