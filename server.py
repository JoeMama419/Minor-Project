"""
================================================================================
  server.py  —  FastAPI backend for EndoScan AI
  Place this file in your MA3DSEG_FINAL folder alongside 05_inference.py

  USAGE:
    conda activate <your_env>
    cd D:/ECPC-IDS/MA3DSEG_FINAL
    pip install fastapi uvicorn[standard] python-multipart
    uvicorn server:app --reload --port 8000

  Then open: http://localhost:8000
================================================================================
"""

import os
import sys
import uuid
import shutil

import numpy as np
import nibabel as nib
import torch

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# ── Import inference utilities directly from your existing script ────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ma3dseg_model import MA3DSeg
from inference_utils import (          # see note below if this fails
    load_nifti,
    normalize_ct,
    normalize_pet,
    safe_resample,
    predict_volume,
    compute_stats_from_mask,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — edit CHECKPOINT_PATH if your best checkpoint has a different name
# ─────────────────────────────────────────────────────────────────────────────

CHECKPOINT_PATH = "./checkpoints/checkpoint_best.pth"
JOBS_DIR        = "./inference_jobs"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(JOBS_DIR, exist_ok=True)

# ── Load model once at startup (not per request) ─────────────────────────────
print(f"\n[Server] Loading checkpoint from {CHECKPOINT_PATH} ...")

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found at {CHECKPOINT_PATH}. "
        "Run 04_train.py first or update CHECKPOINT_PATH in server.py."
    )

ckpt  = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
cfg   = ckpt["config"]

model = MA3DSeg(
    in_ch       = cfg["in_ch"],
    num_classes = cfg["num_classes"],
    base        = cfg["base"],
).to(DEVICE)

model.load_state_dict(ckpt["model"])
model.eval()

print(f"[Server] Model ready — epoch {ckpt['epoch']}, "
      f"best_dice {ckpt['best_dice']:.4f}")
print(f"[Server] Device: {DEVICE}\n")

# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="EndoScan AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_volume(path: str, normalizer):
    """Load a NIfTI file and normalise it."""
    raw = load_nifti(path)
    return normalizer(raw), nib.load(path).affine


def compute_mask_stats(mask: np.ndarray, affine: np.ndarray) -> dict:
    """Compute tumour volume stats from a predicted binary mask."""
    vox_dims  = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))   # mm per voxel side
    vox_vol   = float(np.prod(vox_dims))                      # mm³
    n_vox     = int(np.sum(mask > 0))
    vol_cc    = round((n_vox * vox_vol) / 1000, 2)            # cm³
    return {
        "voxel_count": n_vox,
        "volume_cc":   vol_cc,
    }


def find_uploaded_file(directory: str, label: str) -> str | None:
    """Return path to first NIfTI file in directory, or None."""
    for f in os.listdir(directory):
        if f.endswith((".nii", ".nii.gz")):
            return os.path.join(directory, f)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":     "ok",
        "device":     str(DEVICE),
        "epoch":      ckpt["epoch"],
        "best_dice":  round(float(ckpt["best_dice"]), 4),
    }


@app.post("/predict")
async def predict(
    modality:   str              = Form(...),   # "ct" or "ctpet"
    model_type: str              = Form(...),   # "segmentation" or "detection"
    files:      list[UploadFile] = File(...)
):
    job_id    = str(uuid.uuid4())
    job_dir   = os.path.join(JOBS_DIR, job_id)
    input_dir = os.path.join(job_dir, "input")
    out_dir   = os.path.join(job_dir, "output")
    os.makedirs(input_dir)
    os.makedirs(out_dir)

    # ── Save uploaded files ───────────────────────────────────────────────────
    saved = {}
    for f in files:
        dest = os.path.join(input_dir, f.filename)
        with open(dest, "wb") as fp:
            shutil.copyfileobj(f.file, fp)
        name_lower = f.filename.lower()
        if "pet" in name_lower:
            saved["pet"] = dest
        else:
            saved["ct"]  = dest   # default: treat as CT

    # ── Validate uploads ──────────────────────────────────────────────────────
    if "ct" not in saved:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "detail": "No CT file found. "
                     "Name your file so it does NOT contain 'pet' in the filename."}
        )

    if modality == "ctpet" and "pet" not in saved:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "detail": "CT+PET selected but no PET file found. "
                     "Make sure the PET filename contains 'pet'."}
        )

    # ── Load & preprocess ─────────────────────────────────────────────────────
    ct_vol, affine = load_volume(saved["ct"], normalize_ct)

    if modality == "ctpet" and "pet" in saved:
        pet_raw = load_nifti(saved["pet"])
        # Resample PET to CT shape if needed
        if pet_raw.shape != ct_vol.shape:
            pet_raw = safe_resample(pet_raw, ct_vol.shape, order=1)
        pet_vol = normalize_pet(pet_raw)
        use_pet = True
    else:
        pet_vol = None
        use_pet = False

    # ── Run inference ─────────────────────────────────────────────────────────
    try:
        pred_mask = predict_volume(
            model        = model,        # PyTorch model loaded at startup
            ct_vol       = ct_vol,
            pet_vol      = pet_vol,
            target_depth = cfg["target_depth"],
            patch_size   = cfg["patch_size"],
            device       = DEVICE,
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "detail": f"Inference failed: {str(e)}"}
        )

    # ── Save predicted NIfTI mask ─────────────────────────────────────────────
    mask_filename = f"pred_{job_id[:8]}.nii.gz"
    mask_path     = os.path.join(out_dir, mask_filename)
    nib.save(
        nib.Nifti1Image(pred_mask.astype(np.uint8), affine),
        mask_path
    )

    # ── Compute stats ─────────────────────────────────────────────────────────
    stats = compute_mask_stats(pred_mask, affine)

    return {
        "status":    "done",
        "job_id":    job_id,
        "modality":  modality,
        "model":     model_type,
        "use_pet":   use_pet,
        "stats":     stats,
        "download":  f"/download/{job_id}/{mask_filename}",
    }


@app.get("/download/{job_id}/{filename}")
def download_mask(job_id: str, filename: str):
    path = os.path.join(JOBS_DIR, job_id, "output", filename)
    if not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"error": "File not found"})
    return FileResponse(
        path,
        media_type="application/gzip",
        filename=filename,
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# ── Serve frontend last so API routes take priority ───────────────────────────
if os.path.isdir("./frontend"):
    app.mount("/", StaticFiles(directory="./frontend", html=True), name="frontend")
