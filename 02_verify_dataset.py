"""
================================================================================
  FILE 2 OF 5 — DATASET VERIFICATION
  02_verify_dataset.py

  Verifies the converted 3D NIfTI dataset before training.
  Shows sample slices, checks shapes, reports tumour statistics,
  and confirms that depth augmentation will work correctly.

  RUN AFTER: 01_convert_dicom_to_nifti.py
  RUN BEFORE: 03_train.py

  USAGE:
  ------
  python 02_verify_dataset.py
================================================================================
"""

import os
import glob
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← Must match 01_convert_dicom_to_nifti.py
# ─────────────────────────────────────────────────────────────────────────────

DATA_ROOT    = "D:/ECPC-IDS"
DATASET_DIR  = os.path.join(DATA_ROOT, "dataset_3d")
CT_DIR       = os.path.join(DATASET_DIR, "CT")
PET_DIR      = os.path.join(DATASET_DIR, "PET")
MASK_DIR     = os.path.join(DATASET_DIR, "MASK")
VERIFY_DIR   = os.path.join(DATASET_DIR, "verification_plots")

os.makedirs(VERIFY_DIR, exist_ok=True)

TARGET_DEPTH = 64    # depth augmentation target — must match 03_train.py


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def stems(d):
    files = glob.glob(os.path.join(d, "*.nii*"))
    result = {}
    for f in files:
        b = os.path.basename(f)
        for ext in (".nii.gz", ".nii"):
            if b.endswith(ext):
                b = b[:-len(ext)]
                break
        result[b] = f
    return result


def load(path):
    return nib.load(path).get_fdata(dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — FILE COUNTS AND MATCHING
# ─────────────────────────────────────────────────────────────────────────────

def check_matching():
    ct_map   = stems(CT_DIR)
    pet_map  = stems(PET_DIR)
    mask_map = stems(MASK_DIR)
    common   = sorted(set(ct_map) & set(pet_map) & set(mask_map))

    print(f"\n{'='*60}")
    print("  STEP 1: FILE MATCHING")
    print(f"{'='*60}")
    print(f"  CT   files : {len(ct_map)}")
    print(f"  PET  files : {len(pet_map)}")
    print(f"  Mask files : {len(mask_map)}")
    print(f"  Matched    : {len(common)}")

    ct_only   = set(ct_map)   - set(pet_map) - set(mask_map)
    pet_only  = set(pet_map)  - set(ct_map)  - set(mask_map)
    mask_only = set(mask_map) - set(ct_map)  - set(pet_map)

    if ct_only:
        print(f"  !! CT only (no PET/Mask): {sorted(ct_only)[:5]}")
    if pet_only:
        print(f"  !! PET only (no CT/Mask): {sorted(pet_only)[:5]}")
    if mask_only:
        print(f"  !! Mask only (no CT/PET): {sorted(mask_only)[:5]}")

    return common, ct_map, pet_map, mask_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — SHAPE AND STATISTICS REPORT
# ─────────────────────────────────────────────────────────────────────────────

def shape_report(common, ct_map, pet_map, mask_map):
    print(f"\n{'='*60}")
    print("  STEP 2: SHAPE AND STATISTICS")
    print(f"{'='*60}")

    depths        = []
    h_sizes       = []
    w_sizes       = []
    tumour_voxels = []
    no_tumour     = []
    shape_mismatches = []

    for pid in tqdm(common, desc="  Checking"):
        ct   = load(ct_map[pid])
        pet  = load(pet_map[pid])
        mask = load(mask_map[pid])

        depths.append(ct.shape[0])
        h_sizes.append(ct.shape[1])
        w_sizes.append(ct.shape[2])

        tv = int((mask > 0).sum())
        tumour_voxels.append(tv)

        if tv == 0:
            no_tumour.append(pid)
        if ct.shape != pet.shape:
            shape_mismatches.append(pid)

    depths        = np.array(depths)
    tumour_voxels = np.array(tumour_voxels)

    print(f"\n  Depth (slices per patient):")
    print(f"    Min    : {depths.min()}")
    print(f"    Max    : {depths.max()}")
    print(f"    Mean   : {depths.mean():.1f}")
    print(f"    Median : {np.median(depths):.1f}")
    print(f"    → After depth augmentation to {TARGET_DEPTH}:")
    print(f"      Upscale factor range: "
          f"{TARGET_DEPTH/depths.max():.1f}× – "
          f"{TARGET_DEPTH/depths.min():.1f}×")

    print(f"\n  Spatial resolution (H × W):")
    print(f"    Most common: {sorted(set(zip(h_sizes, w_sizes)), key=lambda x: -(h_sizes+w_sizes).count(x[0]))[0]}")

    print(f"\n  Tumour voxels per patient:")
    print(f"    Min    : {tumour_voxels.min()}")
    print(f"    Max    : {tumour_voxels.max()}")
    print(f"    Mean   : {tumour_voxels.mean():.0f}")
    print(f"    Median : {np.median(tumour_voxels):.0f}")

    if no_tumour:
        print(f"\n  !! {len(no_tumour)} patients with EMPTY masks: {no_tumour}")
        print(f"  These will not contribute to tumour learning.")
    else:
        print(f"\n  ✓ All {len(common)} patients have tumour voxels in their masks.")

    if shape_mismatches:
        print(f"\n  !! {len(shape_mismatches)} CT/PET shape mismatches — "
              f"resampling will handle these in training.")
    else:
        print(f"  ✓ All CT and PET volumes share the same shape.")

    return depths, tumour_voxels, no_tumour


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — SAVE DISTRIBUTION PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_distributions(depths, tumour_voxels, common):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle("ECPC-IDS Dataset Statistics", fontsize=13, fontweight='bold')

    # Depth distribution
    axes[0].hist(depths, bins=20, color='#2196F3', edgecolor='white', linewidth=0.5)
    axes[0].axvline(depths.mean(), color='red', linestyle='--', label=f'Mean: {depths.mean():.1f}')
    axes[0].axvline(TARGET_DEPTH, color='green', linestyle='--',
                    label=f'Target depth: {TARGET_DEPTH}')
    axes[0].set_title("Slice Depth Distribution", fontweight='bold')
    axes[0].set_xlabel("Number of Slices")
    axes[0].set_ylabel("Patient Count")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Tumour voxel distribution
    axes[1].hist(tumour_voxels, bins=25, color='#FF5722', edgecolor='white', linewidth=0.5)
    axes[1].axvline(tumour_voxels.mean(), color='blue', linestyle='--',
                    label=f'Mean: {tumour_voxels.mean():.0f}')
    axes[1].set_title("Tumour Voxel Distribution", fontweight='bold')
    axes[1].set_xlabel("Tumour Voxels per Patient")
    axes[1].set_ylabel("Patient Count")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Depth vs tumour scatter
    axes[2].scatter(depths, tumour_voxels, alpha=0.6, color='#4CAF50', s=30)
    axes[2].set_title("Depth vs Tumour Voxels", fontweight='bold')
    axes[2].set_xlabel("Slice Depth")
    axes[2].set_ylabel("Tumour Voxels")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(VERIFY_DIR, "dataset_statistics.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [Saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — VISUAL SAMPLE VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def visualise_samples(common, ct_map, pet_map, mask_map, n_samples=6):
    """Save sample CT/PET/Mask slices for the first N patients."""
    print(f"\n{'='*60}")
    print(f"  STEP 4: SAVING SAMPLE VISUALISATIONS ({n_samples} patients)")
    print(f"{'='*60}")

    sample_ids = common[:n_samples]
    fig, axes  = plt.subplots(n_samples, 4, figsize=(16, 3 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["CT (mid slice)", "PET (mid slice)",
                  "Mask (mid slice)", "CT + Mask Overlay"]

    for row, pid in enumerate(sample_ids):
        ct   = load(ct_map[pid])
        pet  = load(pet_map[pid])
        mask = (load(mask_map[pid]) > 0).astype(np.uint8)

        # Pick mid-depth slice, or slice with most tumour if available
        tumour_by_slice = mask.sum(axis=(1, 2))
        if tumour_by_slice.max() > 0:
            mid = int(tumour_by_slice.argmax())
        else:
            mid = ct.shape[0] // 2

        ct_sl   = ct[mid,   :, :]
        pet_sl  = pet[mid,  :, :]
        mask_sl = mask[mid, :, :]

        # Normalise CT for display
        ct_disp = np.clip(ct_sl, -1000, 400)
        ct_disp = (ct_disp - ct_disp.min()) / (ct_disp.max() - ct_disp.min() + 1e-8)

        # Normalise PET
        pet_disp = (pet_sl - pet_sl.min()) / (pet_sl.max() - pet_sl.min() + 1e-8)

        axes[row, 0].imshow(ct_disp.T,   cmap='gray',  origin='lower')
        axes[row, 1].imshow(pet_disp.T,  cmap='hot',   origin='lower')
        axes[row, 2].imshow(mask_sl.T,   cmap='gray',  origin='lower')

        # Overlay
        axes[row, 3].imshow(ct_disp.T, cmap='gray', origin='lower')
        overlay = np.zeros((*mask_sl.T.shape, 4))
        overlay[mask_sl.T > 0] = [1, 0, 0, 0.5]
        axes[row, 3].imshow(overlay, origin='lower')

        axes[row, 0].set_ylabel(f"Patient {pid}\n"
                                 f"D:{ct.shape[0]} H:{ct.shape[1]} W:{ct.shape[2]}\n"
                                 f"Tumour vox:{int(mask.sum())}",
                                 fontsize=7)

        for col in range(4):
            axes[row, col].axis('off')

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(VERIFY_DIR, "sample_slices.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — DEPTH AUGMENTATION PREVIEW
# ─────────────────────────────────────────────────────────────────────────────

def preview_depth_augmentation(common, ct_map, target_depth=TARGET_DEPTH):
    """Show what one patient looks like before and after depth upsampling."""
    from scipy.ndimage import zoom as spzoom

    pid = common[0]
    ct  = load(ct_map[pid])

    D_orig = ct.shape[0]
    factor = target_depth / D_orig
    ct_up  = spzoom(ct, (factor, 1.0, 1.0), order=1, prefilter=False)
    if ct_up.shape[0] != target_depth:
        if ct_up.shape[0] < target_depth:
            pad = target_depth - ct_up.shape[0]
            ct_up = np.pad(ct_up, ((0, pad), (0, 0), (0, 0)), mode='edge')
        else:
            ct_up = ct_up[:target_depth]

    mid_h = ct.shape[1] // 2

    # Show coronal view (all slices)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Depth Augmentation Preview — Patient {pid}",
                 fontsize=12, fontweight='bold')

    orig_coronal = ct[:, mid_h, :]
    up_coronal   = ct_up[:, mid_h, :]

    def norm(x):
        x = np.clip(x, -1000, 400)
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    axes[0].imshow(norm(orig_coronal).T, cmap='gray', origin='lower', aspect='auto')
    axes[0].set_title(f"Original: {D_orig} slices", fontweight='bold')
    axes[0].set_xlabel("Slice index (depth)")
    axes[0].set_ylabel("Width")

    axes[1].imshow(norm(up_coronal).T, cmap='gray', origin='lower', aspect='auto')
    axes[1].set_title(f"After depth augmentation: {target_depth} slices",
                      fontweight='bold')
    axes[1].set_xlabel("Slice index (depth)")
    axes[1].set_ylabel("Width")

    plt.tight_layout()
    path = os.path.join(VERIFY_DIR, "depth_augmentation_preview.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ECPC-IDS DATASET VERIFICATION")
    print("=" * 60)

    # Check folders exist
    for d, name in [(CT_DIR, "CT"), (PET_DIR, "PET"), (MASK_DIR, "MASK")]:
        if not os.path.isdir(d):
            print(f"\n  !! {name} folder not found: {d}")
            print("  Run 01_convert_dicom_to_nifti.py first.")
            exit(1)

    common, ct_map, pet_map, mask_map = check_matching()

    if not common:
        print("  No matched patients. Run 01_convert_dicom_to_nifti.py first.")
        exit(1)

    depths, tumour_voxels, no_tumour = shape_report(
        common, ct_map, pet_map, mask_map)

    print(f"\n{'='*60}")
    print("  STEP 3: SAVING DISTRIBUTION PLOTS")
    print(f"{'='*60}")
    plot_distributions(depths, tumour_voxels, common)

    visualise_samples(common, ct_map, pet_map, mask_map, n_samples=6)

    print(f"\n{'='*60}")
    print("  STEP 5: DEPTH AUGMENTATION PREVIEW")
    print(f"{'='*60}")
    preview_depth_augmentation(common, ct_map)

    print(f"\n{'='*60}")
    print("  VERIFICATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Total patients : {len(common)}")
    print(f"  Depth range    : {depths.min()} – {depths.max()} slices")
    print(f"  Tumour present : {len(common) - len(no_tumour)} / {len(common)}")
    print(f"  Plots saved to : {VERIFY_DIR}")
    print(f"\n  Next step → run:  python 03_train.py")
    print(f"{'='*60}\n")
