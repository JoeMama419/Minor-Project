"""
================================================================================
  FILE 1 OF 5 — DATASET CONVERSION
  convert_dicom_to_nifti.py

  Converts the full ECPC-IDS dataset (subset_A + subset_B) from DICOM
  to aligned 3D NIfTI volumes ready for training.

  INPUT STRUCTURE (your existing dataset):
  -----------------------------------------
  ECPC-IDS/
    ├── subset_A/
    │     ├── part_CT/
    │     │     ├── ImageSet/DICOM/  001/ 002/ ... 155/
    │     │     └── LabelSet/DICOM/  001/ 002/ ... 155/
    │     └── part_PET/
    │           ├── ImageSet/DICOM/  001/ 002/ ... 155/
    │           └── LabelSet/DICOM/  001/ 002/ ... 155/
    └── subset_B/
          ├── part_CT/  (same structure)
          └── part_PET/ (same structure)

  OUTPUT STRUCTURE:
  -----------------
  ECPC-IDS/
    └── dataset_3d/
          ├── CT/    001.nii.gz ... (subset_A + subset_B combined)
          ├── PET/   001.nii.gz ...
          └── MASK/  001.nii.gz ...

  WHAT THIS DOES:
  ---------------
  1. Scans both subsets, collects all matched CT / PET / Mask patient folders
  2. For each patient:
       - Reads all DICOM slices
       - Sorts them by anatomical Z position (correct slice order)
       - Applies HU rescaling to CT (RescaleSlope / RescaleIntercept)
       - Stacks to proper 3D volume (D, H, W)
       - Resamples PET (192x192) to CT resolution (512x512)
       - Binarises mask (tumour=1, background=0)
  3. Saves each patient as one .nii.gz file
  4. Prints a full verification report

  USAGE:
  ------
  pip install pydicom nibabel numpy scipy tqdm
  python 01_convert_dicom_to_nifti.py
================================================================================
"""

import os
import glob
import warnings
import numpy as np
import nibabel as nib
from tqdm import tqdm
from collections import Counter
from scipy.ndimage import zoom

try:
    import pydicom
except ImportError:
    raise ImportError("Install pydicom:  pip install pydicom")

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← EDIT DATA_ROOT
# ─────────────────────────────────────────────────────────────────────────────

DATA_ROOT = "D:/ECPC-IDS"
OUT_DIR   = os.path.join(DATA_ROOT, "dataset_3d")
SUBSETS   = ["subset_A", "subset_B"]

for sub in ["CT", "PET", "MASK"]:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# DICOM UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def find_dicom_files(folder: str) -> list:
    """Find all valid DICOM files in a patient folder."""
    candidates = (
        glob.glob(os.path.join(folder, "**", "*.dcm"), recursive=True) +
        glob.glob(os.path.join(folder, "*.dcm"))
    )
    # Also check files without extension (common in DICOM datasets)
    for f in glob.glob(os.path.join(folder, "*")):
        if os.path.isfile(f) and not any(
            f.endswith(e) for e in
            [".nii", ".nii.gz", ".png", ".jpg", ".xml",
             ".txt", ".json", ".csv", ".dcm"]
        ):
            candidates.append(f)

    valid = []
    for f in set(candidates):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
            if hasattr(ds, "Rows") and hasattr(ds, "Columns"):
                valid.append(f)
        except Exception:
            pass
    return valid


def sort_slices(dicom_files: list) -> list:
    """Sort DICOM slices into correct anatomical order using Z position."""
    info = []
    for f in dicom_files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
            z  = float(ds.ImagePositionPatient[2]) \
                 if hasattr(ds, "ImagePositionPatient") else None
            n  = int(ds.InstanceNumber) \
                 if hasattr(ds, "InstanceNumber") else None
            info.append({"path": f, "z": z, "n": n})
        except Exception:
            info.append({"path": f, "z": None, "n": None})

    with_z    = sorted([s for s in info if s["z"] is not None],
                        key=lambda x: x["z"])
    with_n    = sorted([s for s in info if s["z"] is None and s["n"] is not None],
                        key=lambda x: x["n"])
    fallback  = sorted([s for s in info if s["z"] is None and s["n"] is None],
                        key=lambda x: x["path"])
    return [s["path"] for s in with_z + with_n + fallback]


def read_pixel(ds) -> np.ndarray:
    """Read pixel array with HU rescaling for CT."""
    px        = ds.pixel_array.astype(np.float32)
    slope     = float(getattr(ds, "RescaleSlope",     1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return px * slope + intercept


def get_slice_spacing(sorted_files: list) -> float:
    """Compute slice spacing in mm from DICOM metadata."""
    if len(sorted_files) < 2:
        return 1.0
    try:
        d0 = pydicom.dcmread(sorted_files[0],  force=True)
        d1 = pydicom.dcmread(sorted_files[-1], force=True)
        if hasattr(d0, "ImagePositionPatient") and \
           hasattr(d1, "ImagePositionPatient"):
            z0 = float(d0.ImagePositionPatient[2])
            z1 = float(d1.ImagePositionPatient[2])
            return abs(z1 - z0) / max(len(sorted_files) - 1, 1)
    except Exception:
        pass
    try:
        ds = pydicom.dcmread(sorted_files[0], force=True)
        if hasattr(ds, "SliceThickness"):
            return float(ds.SliceThickness)
    except Exception:
        pass
    return 1.0


def build_affine(ds, spacing: float) -> np.ndarray:
    """Build NIfTI affine matrix from DICOM spatial metadata."""
    try:
        ps       = ds.PixelSpacing
        row_sp   = float(ps[0])
        col_sp   = float(ps[1])
    except Exception:
        row_sp = col_sp = 1.0

    try:
        iop      = [float(x) for x in ds.ImageOrientationPatient]
        row_cos  = np.array(iop[:3])
        col_cos  = np.array(iop[3:])
    except Exception:
        row_cos  = np.array([1., 0., 0.])
        col_cos  = np.array([0., 1., 0.])

    slice_cos = np.cross(row_cos, col_cos)

    try:
        ipp = [float(x) for x in ds.ImagePositionPatient]
    except Exception:
        ipp = [0., 0., 0.]

    affine          = np.eye(4)
    affine[:3, 0]   = row_cos   * col_sp
    affine[:3, 1]   = col_cos   * row_sp
    affine[:3, 2]   = slice_cos * spacing
    affine[:3, 3]   = ipp
    return affine


def resample_to_shape(vol: np.ndarray,
                       target: tuple,
                       order: int = 1) -> np.ndarray:
    """
    Resample volume to target shape.
    order=1 → trilinear (images)
    order=0 → nearest-neighbour (masks, preserves binary labels)
    """
    if vol.shape == target:
        return vol
    factors = np.array(target, dtype=float) / np.array(vol.shape, dtype=float)
    out     = zoom(vol, factors, order=order, prefilter=False)
    # Guarantee exact shape (zoom can be off by ±1 voxel)
    result  = np.zeros(target, dtype=vol.dtype)
    s       = tuple(slice(0, min(out.shape[i], target[i])) for i in range(3))
    result[s] = out[s]
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PATIENT CONVERSION
# ─────────────────────────────────────────────────────────────────────────────

def folder_to_volume(patient_folder: str,
                      is_mask: bool = False):
    """
    Convert one patient DICOM folder to a (D, H, W) numpy array.
    Returns (volume, affine) or (None, None) on failure.
    """
    dcm_files = find_dicom_files(patient_folder)
    if not dcm_files:
        return None, None

    sorted_files = sort_slices(dcm_files)
    spacing      = get_slice_spacing(sorted_files)
    slices, ref_ds = [], None

    for f in sorted_files:
        try:
            ds = pydicom.dcmread(f, force=True)
            px = read_pixel(ds).squeeze()
            if px.ndim != 2:
                continue
            if is_mask:
                px = (px > 0).astype(np.float32)
            slices.append(px)
            if ref_ds is None:
                ref_ds = ds
        except Exception:
            continue

    if not slices:
        return None, None

    # Fix inconsistent slice shapes — keep most common shape
    shapes = [s.shape for s in slices]
    if len(set(shapes)) > 1:
        target = Counter(shapes).most_common(1)[0][0]
        fixed  = []
        for s in slices:
            if s.shape == target:
                fixed.append(s)
            else:
                zy = target[0] / s.shape[0]
                zx = target[1] / s.shape[1]
                o  = 0 if is_mask else 1
                fixed.append(zoom(s, (zy, zx), order=o))
        slices = fixed

    # Stack (H, W, D) then transpose to (D, H, W)
    vol    = np.stack(slices, axis=-1).astype(np.float32)
    vol    = np.transpose(vol, (2, 0, 1))
    affine = build_affine(ref_ds, spacing) if ref_ds else np.eye(4)
    return vol, affine


# ─────────────────────────────────────────────────────────────────────────────
# DATASET SCANNING
# ─────────────────────────────────────────────────────────────────────────────

def collect_patients(data_root: str, subsets: list) -> list:
    """
    Scan all subsets and return list of matched patient dicts.
    Each dict: {subset, local_id, ct_folder, pet_folder, mask_folder}
    """
    patients = []
    for subset in subsets:
        subset_path = os.path.join(data_root, subset)
        if not os.path.isdir(subset_path):
            print(f"  [Skip] {subset} not found")
            continue

        ct_img  = os.path.join(subset_path, "part_CT",  "ImageSet",  "DICOM")
        pet_img = os.path.join(subset_path, "part_PET", "ImageSet",  "DICOM")
        ct_lbl  = os.path.join(subset_path, "part_CT",  "LabelSet",  "DICOM")
        pet_lbl = os.path.join(subset_path, "part_PET", "LabelSet",  "DICOM")

        # Mask is either in CT LabelSet or PET LabelSet
        mask_root = ct_lbl if os.path.isdir(ct_lbl) else pet_lbl

        missing = [(p, n) for p, n in
                   [(ct_img, "CT images"),
                    (pet_img, "PET images"),
                    (mask_root, "Masks")]
                   if not os.path.isdir(p)]
        if missing:
            for path, name in missing:
                print(f"  [{subset}] Missing {name}: {path}")
            continue

        def get_pats(d):
            return {os.path.basename(p): p
                    for p in glob.glob(os.path.join(d, "*"))
                    if os.path.isdir(p)}

        ct_pats   = get_pats(ct_img)
        pet_pats  = get_pats(pet_img)
        mask_pats = get_pats(mask_root)
        common    = sorted(set(ct_pats) & set(pet_pats) & set(mask_pats))

        print(f"  [{subset}] CT:{len(ct_pats)} PET:{len(pet_pats)} "
              f"Mask:{len(mask_pats)} → Matched:{len(common)}")

        for pid in common:
            patients.append({
                "subset":      subset,
                "local_id":    pid,
                "ct_folder":   ct_pats[pid],
                "pet_folder":  pet_pats[pid],
                "mask_folder": mask_pats[pid],
            })
    return patients


# ─────────────────────────────────────────────────────────────────────────────
# BATCH CONVERSION
# ─────────────────────────────────────────────────────────────────────────────

def convert_all(patients: list, out_dir: str) -> list:
    results = []
    for i, p in enumerate(tqdm(patients, desc="Converting")):
        pid     = f"{i+1:03d}"
        ct_out  = os.path.join(out_dir, "CT",   f"{pid}.nii.gz")
        pet_out = os.path.join(out_dir, "PET",  f"{pid}.nii.gz")
        msk_out = os.path.join(out_dir, "MASK", f"{pid}.nii.gz")

        if all(os.path.isfile(f) for f in [ct_out, pet_out, msk_out]):
            results.append({"id": pid, "status": "skipped",
                             "shape": nib.load(ct_out).shape})
            continue

        ct_vol,   ct_aff   = folder_to_volume(p["ct_folder"],   is_mask=False)
        pet_vol,  pet_aff  = folder_to_volume(p["pet_folder"],  is_mask=False)
        mask_vol, mask_aff = folder_to_volume(p["mask_folder"], is_mask=True)

        if ct_vol is None or pet_vol is None or mask_vol is None:
            tqdm.write(f"  !! FAILED {p['subset']}/{p['local_id']}")
            results.append({"id": pid, "status": "failed"})
            continue

        ct_shape = ct_vol.shape

        # Align depth axis
        if pet_vol.shape[0] != ct_shape[0]:
            pet_vol = resample_to_shape(
                pet_vol, (ct_shape[0], pet_vol.shape[1], pet_vol.shape[2]), order=1)
        if mask_vol.shape[0] != ct_shape[0]:
            mask_vol = resample_to_shape(
                mask_vol, (ct_shape[0], mask_vol.shape[1], mask_vol.shape[2]), order=0)

        # Align H×W — resample PET and Mask to CT resolution
        if pet_vol.shape != ct_shape:
            pet_vol = resample_to_shape(pet_vol, ct_shape, order=1)
        if mask_vol.shape != ct_shape:
            mask_vol = resample_to_shape(mask_vol, ct_shape, order=0)

        # Binarise mask
        mask_vol = (mask_vol > 0.5).astype(np.float32)

        nib.save(nib.Nifti1Image(ct_vol,   ct_aff),   ct_out)
        nib.save(nib.Nifti1Image(pet_vol,  pet_aff),  pet_out)
        nib.save(nib.Nifti1Image(mask_vol, mask_aff), msk_out)

        results.append({
            "id":     pid,
            "source": f"{p['subset']}/{p['local_id']}",
            "status": "ok",
            "shape":  ct_shape,
            "tumour": int(mask_vol.sum()),
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def verify(results: list, out_dir: str):
    ok      = [r for r in results if r["status"] in ("ok", "skipped")]
    failed  = [r for r in results if r["status"] == "failed"]
    depths  = []
    tumours = []

    for r in ok:
        if "shape" in r:
            depths.append(r["shape"][0])
        if "tumour" in r:
            tumours.append(r["tumour"])

    print(f"\n{'='*60}")
    print("  CONVERSION COMPLETE")
    print(f"{'='*60}")
    print(f"  Converted : {len([r for r in results if r['status']=='ok'])}")
    print(f"  Skipped   : {len([r for r in results if r['status']=='skipped'])}")
    print(f"  Failed    : {len(failed)}")
    if failed:
        print(f"  Failed IDs: {[r['id'] for r in failed]}")

    if depths:
        depths  = np.array(depths)
        tumours = np.array(tumours) if tumours else np.array([0])
        print(f"\n  Depth range  : {depths.min()} – {depths.max()} slices")
        print(f"  Depth mean   : {depths.mean():.1f}")
        print(f"  Tumour voxels: min={tumours.min()}  max={tumours.max()}"
              f"  mean={tumours.mean():.0f}")
        no_tumour = [r["id"] for r in ok if r.get("tumour", 1) == 0]
        if no_tumour:
            print(f"  !! No-tumour patients: {no_tumour}")

    print(f"\n  Output saved to: {out_dir}")
    print(f"\n  Next step → run:  python 02_verify_dataset.py")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ECPC-IDS DICOM → 3D NIfTI CONVERSION")
    print("=" * 60)
    print(f"\n  Data root : {DATA_ROOT}")
    print(f"  Subsets   : {SUBSETS}")
    print(f"  Output    : {OUT_DIR}\n")

    print("STEP 1: Scanning dataset ...")
    patients = collect_patients(DATA_ROOT, SUBSETS)
    print(f"\n  Total patients found: {len(patients)}\n")

    if not patients:
        print("  No patients found. Check DATA_ROOT and folder structure.")
        exit(1)

    print("STEP 2: Converting to 3D NIfTI ...")
    results = convert_all(patients, OUT_DIR)

    print("\nSTEP 3: Verification ...")
    verify(results, OUT_DIR)
