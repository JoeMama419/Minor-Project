"""
================================================================================
  FILE 5 OF 5 — INFERENCE AND VISUALISATION
  05_inference.py

  Loads the best checkpoint and runs inference on the held-out test set.

  OUTPUTS PER PATIENT:
  --------------------
  1. Side-by-side figure:
       Axial / Coronal / Sagittal views
       Each row: CT | PET | Ground Truth | Prediction | Overlay
       Dice and IoU printed in the figure title

  2. Predicted mask as .nii.gz (open in 3D Slicer / ITK-SNAP)

  3. Summary metrics table across all test patients

  4. Training history plots (if not already plotted during training)

  RUN AFTER: 04_train.py

  USAGE:
  ------
  python 05_inference.py                  # PET + CT inference (default)
  python 05_inference.py --ct_only        # CT-only (PET zeroed)
  python 05_inference.py --num_patients 10  # how many test patients to process
================================================================================
"""

import os
import sys
import glob
import argparse
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from tqdm import tqdm
from scipy.ndimage import zoom
from sklearn.model_selection import train_test_split

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma3dseg_model import MA3DSeg


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← Must match 04_train.py
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    DATA_ROOT    = "D:/ECPC-IDS/dataset_3d"
    CT_DIR       = os.path.join(DATA_ROOT, "CT")
    PET_DIR      = os.path.join(DATA_ROOT, "PET")
    MASK_DIR     = os.path.join(DATA_ROOT, "MASK")

    SAVE_DIR     = "./checkpoints"
    VIS_DIR      = "./visualisations"
    PLOT_DIR     = "./plots"

    TARGET_DEPTH = 64
    TEST_SPLIT   = 0.20
    VAL_SPLIT    = 0.125
    SEED         = 42

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for _d in [VIS_DIR, PLOT_DIR]:
        os.makedirs(_d, exist_ok=True)


CKPT_BEST = "checkpoint_best.pth"


# ─────────────────────────────────────────────────────────────────────────────
# DATA UTILITIES  (mirrors 04_train.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path):
    return nib.load(path).get_fdata(dtype=np.float32)


def normalize_ct(vol):
    return ((np.clip(vol, -1000.0, 3000.0) + 1000.0) / 4000.0).astype(np.float32)


def normalize_pet(vol):
    return (np.clip(vol, 0.0, 20.0) / 20.0).astype(np.float32)


def safe_resample(vol, target_shape, order):
    if vol.shape == target_shape:
        return vol
    factors = np.array(target_shape, dtype=float) / np.array(vol.shape, dtype=float)
    out     = zoom(vol, factors, order=order, prefilter=False)
    result  = np.zeros(target_shape, dtype=vol.dtype)
    s       = tuple(slice(0, min(out.shape[i], target_shape[i])) for i in range(3))
    result[s] = out[s]
    return result


def load_patient(ct_path, pet_path, mask_path):
    ct   = normalize_ct(load_nifti(ct_path))
    pet  = normalize_pet(load_nifti(pet_path))
    mask = (load_nifti(mask_path) > 0.5).astype(np.int64)
    if pet.shape != ct.shape:
        pet = safe_resample(pet, ct.shape, 1).astype(np.float32)
    if mask.shape != ct.shape:
        mask = (safe_resample(mask.astype(np.float32), ct.shape, 0) > 0.5).astype(np.int64)
    return ct, pet, mask


def upsample_depth(vol, target_depth, order=1):
    """Deterministic depth upsampling for inference (no random scale)."""
    D      = vol.shape[0]
    factor = target_depth / D
    out    = zoom(vol, (factor, 1.0, 1.0), order=order, prefilter=False)
    if out.shape[0] < target_depth:
        pad = target_depth - out.shape[0]
        out = np.pad(out, ((0, pad), (0, 0), (0, 0)), mode='edge')
    elif out.shape[0] > target_depth:
        out = out[:target_depth]
    return out.astype(vol.dtype)


def find_patients(ct_dir, pet_dir, mask_dir):
    def stems(d):
        result = {}
        for f in glob.glob(os.path.join(d, "*.nii*")):
            b = os.path.basename(f)
            for ext in (".nii.gz", ".nii"):
                if b.endswith(ext):
                    b = b[:-len(ext)]; break
            result[b] = f
        return result
    ct_map   = stems(ct_dir)
    pet_map  = stems(pet_dir)
    mask_map = stems(mask_dir)
    common   = sorted(set(ct_map) & set(pet_map) & set(mask_map))
    return [{"id": pid, "ct": ct_map[pid],
             "pet": pet_map[pid], "mask": mask_map[pid]}
            for pid in common]


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def dice_score(pred, target, smooth=1e-5):
    p = (pred == 1).astype(float)
    t = (target == 1).astype(float)
    return (2 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth)


def iou_score(pred, target, smooth=1e-5):
    p     = (pred == 1).astype(float)
    t     = (target == 1).astype(float)
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return (inter + smooth) / (union + smooth)


def precision_recall(pred, target, smooth=1e-5):
    p  = (pred == 1).astype(float)
    t  = (target == 1).astype(float)
    tp = (p * t).sum()
    return (tp + smooth) / (p.sum() + smooth), \
           (tp + smooth) / (t.sum() + smooth)


# ─────────────────────────────────────────────────────────────────────────────
# SLIDING-WINDOW INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_volume(model, ct_vol, pet_vol, target_depth,
                   patch_size, device, step=0.5):
    """
    Sliding-window inference on a full volume.
    50% overlap (step=0.5) averages predictions across patches.
    pet_vol=None → CT-only mode (PET channel zeroed).
    """
    if pet_vol is None:
        pet_vol = np.zeros_like(ct_vol)

    # Apply deterministic depth upsampling (same as training)
    ct_up  = upsample_depth(ct_vol,  target_depth, order=1)
    pet_up = upsample_depth(pet_vol, target_depth, order=1)

    volume   = np.stack([pet_up, ct_up], axis=0)   # [2, D, H, W]
    D, H, W  = ct_up.shape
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
                w0 = min(w0, W - pw)
                patch = volume[:, d0:d0+pd, h0:h0+ph, w0:w0+pw]
                t     = torch.tensor(patch[None], dtype=torch.float32).to(device)
                prob  = F.softmax(model(t), 1)[0].cpu().numpy()
                acc[:, d0:d0+pd, h0:h0+ph, w0:w0+pw] += prob
                cnt[   d0:d0+pd, h0:h0+ph, w0:w0+pw] += 1.0

    cnt = np.maximum(cnt, 1)
    return np.argmax(acc / cnt[None], axis=0).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def visualise_patient(patient, model, device, cfg, vis_dir, use_pet=True):
    """
    Generate and save a 3×5 figure showing three orthogonal views:
      Axial / Coronal / Sagittal
    Each row: CT | PET | Ground Truth | Prediction | Overlay
    """
    pid = patient["id"]
    ct_vol, pet_vol, gt_mask = load_patient(
        patient["ct"], patient["pet"], patient["mask"])

    pred_mask = predict_volume(
        model,
        ct_vol, pet_vol if use_pet else None,
        cfg["target_depth"], cfg["patch_size"], device
    )

    # Upsample GT to same depth as prediction for display
    gt_up = upsample_depth(gt_mask.astype(np.float32),
                            cfg["target_depth"], order=0).astype(np.uint8)
    ct_up  = upsample_depth(ct_vol,  cfg["target_depth"], order=1)
    pet_up = upsample_depth(pet_vol, cfg["target_depth"], order=1)

    # Find best slice — centre of tumour mass
    tv = gt_up.sum(axis=(1, 2))
    if tv.max() > 0:
        z_ax = int(tv.argmax())
    else:
        z_ax = ct_up.shape[0] // 2
    z_co = ct_up.shape[1] // 2
    z_sa = ct_up.shape[2] // 2

    dice = dice_score(pred_mask, gt_up)
    iou  = iou_score(pred_mask,  gt_up)
    prec, rec = precision_recall(pred_mask, gt_up)
    mode = "PET+CT" if use_pet else "CT-only"

    views = [
        ("Axial",
         ct_up[z_ax,:,:],  pet_up[z_ax,:,:],
         gt_up[z_ax,:,:],  pred_mask[z_ax,:,:]),
        ("Coronal",
         ct_up[:,z_co,:],  pet_up[:,z_co,:],
         gt_up[:,z_co,:],  pred_mask[:,z_co,:]),
        ("Sagittal",
         ct_up[:,:,z_sa],  pet_up[:,:,z_sa],
         gt_up[:,:,z_sa],  pred_mask[:,:,z_sa]),
    ]

    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"Patient {pid}  [{mode}]   "
        f"Dice:{dice:.4f}  IoU:{iou:.4f}  "
        f"Prec:{prec:.4f}  Rec:{rec:.4f}",
        fontsize=12, fontweight='bold'
    )
    gs = gridspec.GridSpec(3, 5, figure=fig, hspace=0.3, wspace=0.05)
    col_titles = ["CT", "PET", "Ground Truth", "Prediction", "Overlay"]

    def norm_ct(x):
        x = np.clip(x, -1000, 400)
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    def norm_pet(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    for row, (vname, ct_sl, pet_sl, gt_sl, pred_sl) in enumerate(views):
        for col in range(5):
            ax = fig.add_subplot(gs[row, col])

            if col == 0:
                ax.imshow(norm_ct(ct_sl).T,  cmap='gray', origin='lower', aspect='auto')
            elif col == 1:
                ax.imshow(norm_pet(pet_sl).T, cmap='hot', origin='lower', aspect='auto')
            elif col == 2:
                ax.imshow(norm_ct(ct_sl).T,  cmap='gray', origin='lower', aspect='auto')
                ov = np.zeros((*gt_sl.T.shape, 4))
                ov[gt_sl.T > 0] = [0, 1, 0, 0.5]
                ax.imshow(ov, origin='lower', aspect='auto')
            elif col == 3:
                ax.imshow(norm_ct(ct_sl).T,  cmap='gray', origin='lower', aspect='auto')
                ov = np.zeros((*pred_sl.T.shape, 4))
                ov[pred_sl.T > 0] = [1, 0, 0, 0.5]
                ax.imshow(ov, origin='lower', aspect='auto')
            else:
                # Overlay: GT green, Prediction red
                ax.imshow(norm_ct(ct_sl).T, cmap='gray', origin='lower', aspect='auto')
                gt_ov   = np.zeros((*gt_sl.T.shape,   4))
                pred_ov = np.zeros((*pred_sl.T.shape, 4))
                gt_ov[gt_sl.T     > 0] = [0, 1, 0, 0.45]
                pred_ov[pred_sl.T > 0] = [1, 0, 0, 0.45]
                ax.imshow(gt_ov,   origin='lower', aspect='auto')
                ax.imshow(pred_ov, origin='lower', aspect='auto')

            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel(vname, fontsize=9)
            ax.axis('off')

    # Legend
    handles = [
        mpatches.Patch(color='green', alpha=0.6, label='Ground Truth'),
        mpatches.Patch(color='red',   alpha=0.6, label='Prediction'),
    ]
    fig.legend(handles=handles, loc='lower right', fontsize=9, framealpha=0.8)

    mode_str = "pet_ct" if use_pet else "ct_only"
    out_path = os.path.join(vis_dir, f"patient_{pid}_{mode_str}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Vis] {out_path}")
    return dice, iou, prec, rec


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_test_summary(pids, dice_list, iou_list, prec_list, rec_list, vis_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Test Set Inference Results", fontsize=13, fontweight='bold')

    metrics = [
        (dice_list, 'Dice Score', '#2196F3', axes[0,0]),
        (iou_list,  'IoU',        '#FF5722', axes[0,1]),
        (prec_list, 'Precision',  '#4CAF50', axes[1,0]),
        (rec_list,  'Recall',     '#9C27B0', axes[1,1]),
    ]

    for vals, title, color, ax in metrics:
        x = range(len(pids))
        ax.bar(x, vals, color=color, alpha=0.8, edgecolor='gray')
        ax.axhline(np.mean(vals), color='black', linestyle='--', linewidth=1.5,
                   label=f'Mean: {np.mean(vals):.4f}')
        ax.set_title(title, fontweight='bold')
        ax.set_xticks(list(x))
        ax.set_xticklabels(pids, rotation=45, ha='right', fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(vis_dir, "test_summary.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Summary] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(use_pet=True, num_patients=5):
    device    = Config.DEVICE
    ckpt_path = os.path.join(Config.SAVE_DIR, CKPT_BEST)

    if not os.path.isfile(ckpt_path):
        print(f"\n  !! No checkpoint found at {ckpt_path}")
        print("  Run 04_train.py first.")
        return

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["config"]

    model = MA3DSeg(
        in_ch       = cfg["in_ch"],
        num_classes = cfg["num_classes"],
        base        = cfg["base"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"\n[Inference] Loaded checkpoint — epoch {ckpt['epoch']}"
          f"  best_dice {ckpt['best_dice']:.4f}")
    print(f"[Inference] Mode: {'PET+CT' if use_pet else 'CT-only'}\n")

    # Load test patients
    test_path = os.path.join(Config.SAVE_DIR, "test_patients.npy")
    if os.path.isfile(test_path):
        test_pts = list(np.load(test_path, allow_pickle=True))
    else:
        # Recreate split from saved seed
        patients  = find_patients(Config.CT_DIR, Config.PET_DIR, Config.MASK_DIR)
        test_pts, _ = train_test_split(patients, test_size=Config.TEST_SPLIT,
                                        random_state=Config.SEED)
        _, test_pts = train_test_split(patients, test_size=Config.TEST_SPLIT,
                                        random_state=Config.SEED)

    n         = min(num_patients, len(test_pts))
    dice_list = []
    iou_list  = []
    prec_list = []
    rec_list  = []
    pid_list  = []

    for patient in test_pts[:n]:
        d, i, p, r = visualise_patient(
            patient, model, device, cfg, Config.VIS_DIR, use_pet=use_pet)

        # Also save predicted NIfTI mask
        ct_vol, pet_vol, _ = load_patient(
            patient["ct"], patient["pet"], patient["mask"])
        pred_mask = predict_volume(
            model,
            ct_vol, pet_vol if use_pet else None,
            cfg["target_depth"], cfg["patch_size"], device
        )
        mask_out = os.path.join(
            Config.VIS_DIR,
            f"patient_{patient['id']}_pred.nii.gz")
        ref   = nib.load(patient["ct"])
        nib.save(nib.Nifti1Image(pred_mask.astype(np.uint8), ref.affine), mask_out)

        dice_list.append(d); iou_list.append(i)
        prec_list.append(p); rec_list.append(r)
        pid_list.append(patient["id"])
        print(f"  Patient {patient['id']}: "
              f"Dice={d:.4f}  IoU={i:.4f}  "
              f"Prec={p:.4f}  Rec={r:.4f}")

    print(f"\n{'='*55}")
    print(f"  TEST RESULTS ({n} patients)")
    print(f"{'='*55}")
    print(f"  Dice :  {np.mean(dice_list):.4f} ± {np.std(dice_list):.4f}")
    print(f"  IoU  :  {np.mean(iou_list):.4f} ± {np.std(iou_list):.4f}")
    print(f"  Prec :  {np.mean(prec_list):.4f} ± {np.std(prec_list):.4f}")
    print(f"  Rec  :  {np.mean(rec_list):.4f} ± {np.std(rec_list):.4f}")
    print(f"{'='*55}\n")

    if len(pid_list) > 1:
        plot_test_summary(pid_list, dice_list, iou_list,
                          prec_list, rec_list, Config.VIS_DIR)

    # Plot training history from checkpoint
    if "history" in ckpt and ckpt["history"].get("train_loss"):
        from matplotlib.gridspec import GridSpec
        history = ckpt["history"]
        ep = range(1, len(history["train_loss"]) + 1)

        fig = plt.figure(figsize=(18, 10))
        fig.suptitle("MA3DSeg Training History — ECPC-IDS",
                     fontsize=13, fontweight='bold')
        gs = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

        def subplot(ax, title, tr_k, vl_k, ylabel):
            if tr_k and history.get(tr_k):
                ax.plot(ep, history[tr_k], '#2196F3', label='Train', linewidth=1.5)
            if vl_k and history.get(vl_k):
                ax.plot(ep, history[vl_k], '#FF5722', label='Val',
                        linestyle='--', linewidth=1.5)
            ax.set_title(title, fontweight='bold')
            ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        subplot(fig.add_subplot(gs[0,0]), 'Loss',      'train_loss','val_loss', 'Loss')
        subplot(fig.add_subplot(gs[0,1]), 'Dice',      'train_dice','val_dice', 'Dice')
        subplot(fig.add_subplot(gs[0,2]), 'IoU',       None,        'val_iou',  'IoU')
        subplot(fig.add_subplot(gs[1,0]), 'Precision', None,        'val_prec', 'Precision')
        subplot(fig.add_subplot(gs[1,1]), 'Recall',    None,        'val_rec',  'Recall')

        ax = fig.add_subplot(gs[1,2])
        if history.get('val_prec') and history.get('val_rec'):
            p  = np.array(history['val_prec'])
            r  = np.array(history['val_rec'])
            f1 = 2 * p * r / np.clip(p + r, 1e-8, None)
            ax.plot(ep, f1, '#4CAF50', label='Val F1', linewidth=1.5)
            ax.set_title('F1 Score', fontweight='bold')
            ax.set_xlabel('Epoch'); ax.set_ylabel('F1')
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(Config.PLOT_DIR, "training_history.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [Plot] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct_only",      action="store_true",
                        help="CT-only inference (PET channel zeroed)")
    parser.add_argument("--num_patients", type=int, default=5,
                        help="Number of test patients to process (default 5)")
    args = parser.parse_args()

    run_inference(use_pet=not args.ct_only,
                  num_patients=args.num_patients)
