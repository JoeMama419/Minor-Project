"""
================================================================================
  FILE 4 OF 5 — TRAINING PIPELINE
  04_train.py

  Full MA3DSeg training pipeline with:
  ✓ Depth augmentation (1-22 slices → 64 synthetic slices via trilinear interp)
  ✓ Tumour-centred patch sampling (handles class imbalance)
  ✓ PET channel dropout (enables CT-only inference at deployment)
  ✓ DiceFocal loss with deep supervision
  ✓ Full checkpoint system (stop and resume at any epoch)
  ✓ Metric plots saved every 10 epochs

  RUN AFTER: 01_convert_dicom_to_nifti.py + 02_verify_dataset.py
  RUN BEFORE: 05_inference.py

  USAGE:
  ------
  python 04_train.py                 # train from scratch
  python 04_train.py --resume        # resume from latest checkpoint
================================================================================
"""

import os
import sys
import glob
import random
import argparse
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm
from scipy.ndimage import zoom
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# Import model from file 3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma3dseg_model import MA3DSeg


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

class Config:
    # ── Paths (must match 01_convert_dicom_to_nifti.py output) ───────────────
    DATA_ROOT = "D:/ECPC-IDS/dataset_3d"
    CT_DIR    = os.path.join(DATA_ROOT, "CT")
    PET_DIR   = os.path.join(DATA_ROOT, "PET")
    MASK_DIR  = os.path.join(DATA_ROOT, "MASK")

    SAVE_DIR  = "D:/ECPC-IDS/MA3DSEG_FINAL/checkpoints"
    PLOT_DIR  = "D:/ECPC-IDS/MA3DSEG_FINAL/plots"

    # ── Depth augmentation ───────────────────────────────────────────────────
    # Trilinear interpolation of 1-22 real slices → TARGET_DEPTH synthetic slices
    # Medically valid: CT tissue is spatially continuous between acquired slices
    TARGET_DEPTH      = 64
    DEPTH_SCALE_RANGE = (0.8, 1.2)   # random scale ±20% during training only
    SLICE_JITTER_STD  = 0.02          # per-slice noise on interpolated slices

    # ── Patch ─────────────────────────────────────────────────────────────────
    # After depth augmentation: (64, H, W) — use full depth, crop spatially
    # Reduce H/W to 64 if CUDA OOM on your GPU
    PATCH_SIZE      = (64, 96, 96)   # (D, H, W)
    IN_CHANNELS     = 2                # channel 0 = PET, channel 1 = CT
    NUM_CLASSES     = 2                # 0 = background, 1 = tumour

    # ── Model ─────────────────────────────────────────────────────────────────
    BASE_FILTERS    = 32               # encoder: [32, 64, 128, 256]

    # ── Training ──────────────────────────────────────────────────────────────
    EPOCHS          = 100
    BATCH_SIZE      = 1                # reduce to 1 if CUDA OOM
    LR              = 1e-4
    WEIGHT_DECAY    = 1e-5
    PATCHES_PER_PAT = 8                # patches sampled per patient per epoch

    # ── Split ─────────────────────────────────────────────────────────────────
    TEST_SPLIT  = 0.20    # held out completely — NEVER seen during training
    VAL_SPLIT   = 0.125   # 0.125 × 0.80 = 10% of total
    SEED        = 42

    # ── Augmentation ──────────────────────────────────────────────────────────
    PET_DROP_PROB = 0.3   # zero PET 30% of patches → CT-only support

    # ── Device ────────────────────────────────────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for _d in [SAVE_DIR, PLOT_DIR]:
        os.makedirs(_d, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path):
    return nib.load(path).get_fdata(dtype=np.float32)


def normalize_ct(vol: np.ndarray) -> np.ndarray:
    lo, hi = -160.0, 240.0
    vol = np.clip(vol, lo, hi)
    return ((vol - lo) / (hi - lo)).astype(np.float32)


def normalize_pet(vol):
    return (np.clip(vol, 0.0, 20.0) / 20.0).astype(np.float32)


def find_patients(ct_dir, pet_dir, mask_dir):
    def stems(d):
        result = {}
        for f in glob.glob(os.path.join(d, "*.nii*")):
            b = os.path.basename(f)
            for ext in (".nii.gz", ".nii"):
                if b.endswith(ext):
                    b = b[:-len(ext)]
                    break
            result[b] = f
        return result

    ct_map   = stems(ct_dir)
    pet_map  = stems(pet_dir)
    mask_map = stems(mask_dir)
    common   = sorted(set(ct_map) & set(pet_map) & set(mask_map))

    if not common:
        raise RuntimeError(
            f"No matched patients.\n"
            f"CT:{len(ct_map)} PET:{len(pet_map)} Mask:{len(mask_map)}\n"
            "Run 01_convert_dicom_to_nifti.py first."
        )
    print(f"[Dataset] {len(common)} patients matched")
    return [{"id": pid, "ct": ct_map[pid],
             "pet": pet_map[pid], "mask": mask_map[pid]}
            for pid in common]


def safe_resample(vol, target_shape, order):
    """Resample vol to target_shape. Guarantees exact output shape."""
    if vol.shape == target_shape:
        return vol
    factors = np.array(target_shape, dtype=float) / np.array(vol.shape, dtype=float)
    out     = zoom(vol, factors, order=order, prefilter=False)
    result  = np.zeros(target_shape, dtype=vol.dtype)
    s       = tuple(slice(0, min(out.shape[i], target_shape[i])) for i in range(3))
    result[s] = out[s]
    return result


def load_patient(ct_path, pet_path, mask_path):
    """Load and normalise one patient. Align shapes if needed."""
    ct   = normalize_ct(load_nifti(ct_path))
    pet  = normalize_pet(load_nifti(pet_path))
    mask = (load_nifti(mask_path) > 0.5).astype(np.int64)

    # Resample PET and mask to CT shape if conversion left any mismatch
    if pet.shape != ct.shape:
        pet = safe_resample(pet, ct.shape, order=1).astype(np.float32)
    if mask.shape != ct.shape:
        mask = (safe_resample(mask.astype(np.float32),
                              ct.shape, order=0) > 0.5).astype(np.int64)
    return ct, pet, mask


# ─────────────────────────────────────────────────────────────────────────────
# DEPTH AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def upsample_depth(vol, target_depth, order=1, scale=1.0):
    """
    Upsample vol from native depth to target_depth via interpolation.
    order=1 for images (trilinear), order=0 for masks (nearest-neighbour).
    scale adds random variation to the zoom factor during training.
    """
    D = vol.shape[0]
    effective = max(1, int(target_depth * scale))
    factor_d  = effective / D
    out = zoom(vol, (factor_d, 1.0, 1.0), order=order, prefilter=False)

    # Guarantee exact target_depth
    if out.shape[0] < target_depth:
        pad = target_depth - out.shape[0]
        out = np.pad(out, ((0, pad), (0, 0), (0, 0)), mode='edge')
    elif out.shape[0] > target_depth:
        out = out[:target_depth]

    return out.astype(vol.dtype)


def slice_jitter(vol, std=0.02):
    """Add per-slice intensity variation to prevent overfitting to smooth interps."""
    scales = 1.0 + np.random.normal(0, std, (vol.shape[0], 1, 1)).astype(np.float32)
    return np.clip(vol * scales, 0.0, 1.0)


def depth_augment(ct, pet, mask, target_depth, is_train,
                  scale_range=(0.8, 1.2), jitter_std=0.02):
    """
    Full depth augmentation for one patient.
    Training: random scale factor + per-slice jitter.
    Validation/Test: deterministic exact upsampling, no jitter.
    """
    scale = random.uniform(*scale_range) if is_train else 1.0
    ct_up   = upsample_depth(ct,                      target_depth, order=1, scale=scale)
    pet_up  = upsample_depth(pet,                     target_depth, order=1, scale=scale)
    mask_up = upsample_depth(mask.astype(np.float32), target_depth, order=0, scale=scale)
    mask_up = (mask_up > 0.5).astype(np.int64)

    if is_train and jitter_std > 0:
        ct_up  = slice_jitter(ct_up,  jitter_std)
        pet_up = slice_jitter(pet_up, jitter_std * 0.5)

    return ct_up, pet_up, mask_up


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class ECPCDataset(Dataset):
    """
    Patch-based 3D dataset with depth augmentation.

    Each __getitem__:
      1. Select a patient
      2. Apply depth augmentation (1-22 → 64 slices)
      3. Sample a spatial patch (tumour-centred 50% of the time)
      4. Apply spatial augmentation (flips, noise, intensity scale)
      5. Apply PET dropout (30% of patches)
      6. Return image [2, D, H, W] and mask [D, H, W]
    """

    def __init__(self, patient_list,
                 patch_size      = Config.PATCH_SIZE,
                 target_depth    = Config.TARGET_DEPTH,
                 augment         = True,
                 pet_drop_prob   = Config.PET_DROP_PROB,
                 patches_per_pat = Config.PATCHES_PER_PAT):

        self.patch_size      = patch_size
        self.target_depth    = target_depth
        self.augment         = augment
        self.pet_drop_prob   = pet_drop_prob
        self.patches_per_pat = patches_per_pat

        print("[Dataset] Loading volumes ...")
        self.data = []
        native_depths = []

        for p in tqdm(patient_list, desc="  Loading"):
            ct, pet, mask = load_patient(p["ct"], p["pet"], p["mask"])
            native_depths.append(ct.shape[0])

            # Pre-compute depth upsampling ONCE at load time
            ct_up   = upsample_depth(ct,   target_depth, order=1, scale=1.0)
            pet_up  = upsample_depth(pet,  target_depth, order=1, scale=1.0)
            mask_up = (upsample_depth(mask.astype(np.float32),
                    target_depth, order=0, scale=1.0) > 0.5).astype(np.int64)

            self.data.append({"ct": ct_up, "pet": pet_up,
                      "mask": mask_up, "id": p["id"]})

        depths = np.array(native_depths)
        print(f"  Loaded {len(self.data)} patients")
        print(f"  Native depth: {depths.min()}–{depths.max()} slices "
              f"(mean {depths.mean():.1f})")
        print(f"  → Depth augmentation: all volumes → {target_depth} slices")

    def __len__(self):
        return len(self.data) * self.patches_per_pat

    def __getitem__(self, idx):
        vol = self.data[idx % len(self.data)]
        ct, pet, mask = vol["ct"], vol["pet"], vol["mask"]

        # Depth already pre-computed in __init__
        # Apply light per-slice jitter only (no heavy scipy zoom here)
        if self.augment and Config.SLICE_JITTER_STD > 0:
            ct  = slice_jitter(ct,  Config.SLICE_JITTER_STD)
            pet = slice_jitter(pet, Config.SLICE_JITTER_STD * 0.5)

        # Step 2: spatial patch crop
        ct_p, pet_p, mask_p = self._crop(ct, pet, mask)

        # Step 3: spatial augmentation
        if self.augment:
            ct_p, pet_p, mask_p = self._augment(ct_p, pet_p, mask_p)
            # Step 4: PET dropout
            if random.random() < self.pet_drop_prob:
                pet_p = np.zeros_like(pet_p)

        # Stack channels: [PET, CT]
        image = np.stack([pet_p, ct_p], axis=0).astype(np.float32)
        return (torch.from_numpy(image),
                torch.from_numpy(mask_p.astype(np.int64)))

    def _crop(self, ct, pet, mask):
        D, H, W = ct.shape
        pd, ph, pw = self.patch_size

        tumour  = np.argwhere(mask > 0)
        centred = len(tumour) > 0 and random.random() < 0.5

        if centred:
            c  = tumour[random.randint(0, len(tumour) - 1)]
            d0 = int(np.clip(c[0] - pd // 2, 0, max(D - pd, 0)))
            h0 = int(np.clip(c[1] - ph // 2, 0, max(H - ph, 0)))
            w0 = int(np.clip(c[2] - pw // 2, 0, max(W - pw, 0)))
        else:
            d0 = random.randint(0, max(D - pd, 0))
            h0 = random.randint(0, max(H - ph, 0))
            w0 = random.randint(0, max(W - pw, 0))

        sl = np.s_[d0:d0+pd, h0:h0+ph, w0:w0+pw]
        return ct[sl].copy(), pet[sl].copy(), mask[sl].copy()

    def _augment(self, ct, pet, mask):
        # Random axis flips
        for axis in range(3):
            if random.random() < 0.5:
                ct   = np.flip(ct,   axis).copy()
                pet  = np.flip(pet,  axis).copy()
                mask = np.flip(mask, axis).copy()
        # Gaussian noise on CT
        if random.random() < 0.3:
            ct = np.clip(ct + np.random.normal(
                0, 0.02, ct.shape).astype(np.float32), 0, 1)
        # Intensity scale on PET
        if random.random() < 0.3:
            pet = np.clip(pet * random.uniform(0.8, 1.2), 0, 1)
        return ct, pet, mask


# ─────────────────────────────────────────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, 1)[:, 1]
        tgt   = targets.float()
        inter = (probs * tgt).sum()
        union = probs.sum() + tgt.sum()
        return 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce  = F.cross_entropy(logits, targets, reduction='none')
        pt  = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class DiceFocalLoss(nn.Module):
    def __init__(self, dw=0.5, fw=0.5):
        super().__init__()
        self.dice  = DiceLoss()
        self.focal = FocalLoss()
        self.dw    = dw
        self.fw    = fw

    def forward(self, logits, targets):
        return self.dw * self.dice(logits, targets) + \
               self.fw * self.focal(logits, targets)


def deep_supervision_loss(outputs, targets, criterion):
    """Main + ds3 + ds2 with weights 1.0 / 0.4 / 0.2."""
    main, ds3, ds2 = outputs
    return (1.0 * criterion(main, targets) +
            0.4 * criterion(ds3,  targets) +
            0.2 * criterion(ds2,  targets))


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def dice_score(pred, target, smooth=1e-5):
    p = (pred == 1).float()
    t = (target == 1).float()
    return ((2 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth)).item()


def iou_score(pred, target, smooth=1e-5):
    p = (pred == 1).float()
    t = (target == 1).float()
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return ((inter + smooth) / (union + smooth)).item()


def precision_recall(pred, target, smooth=1e-5):
    p  = (pred == 1).float()
    t  = (target == 1).float()
    tp = (p * t).sum()
    return ((tp + smooth) / (p.sum() + smooth)).item(), \
           ((tp + smooth) / (t.sum() + smooth)).item()


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

CKPT_LATEST = "checkpoint_latest.pth"
CKPT_BEST   = "checkpoint_best.pth"


def empty_history():
    return {"train_loss": [], "train_dice": [],
            "val_loss":   [], "val_dice":   [],
            "val_iou":    [], "val_prec":   [], "val_rec": []}


def save_checkpoint(state, is_best, save_dir):
    import shutil
    path = os.path.join(save_dir, CKPT_LATEST)
    torch.save(state, path)
    if is_best:
        shutil.copyfile(path, os.path.join(save_dir, CKPT_BEST))
        print(f"  ✓ New best Dice {state['best_dice']:.4f} → {CKPT_BEST}")


def load_checkpoint(save_dir, model, optimizer, scheduler):
    path = os.path.join(save_dir, CKPT_LATEST)
    if not os.path.isfile(path):
        print("[Resume] No checkpoint found — starting from scratch.")
        return 0, 0.0, empty_history()
    ckpt = torch.load(path, map_location=Config.DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    print(f"[Resume] epoch={ckpt['epoch']}  best_dice={ckpt['best_dice']:.4f}")
    return ckpt["epoch"], ckpt["best_dice"], ckpt.get("history", empty_history())


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING AND VALIDATION LOOPS
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    tot_loss = tot_dice = 0.0
    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = deep_supervision_loss(outputs, masks, criterion)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            tot_loss += loss.item()
            tot_dice += dice_score(outputs[0].argmax(1), masks)
    n = len(loader)
    return tot_loss / n, tot_dice / n


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    tl = td = ti = tp = tr = 0.0
    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        pred   = logits.argmax(1)
        tl += criterion(logits, masks).item()
        td += dice_score(pred, masks)
        ti += iou_score(pred, masks)
        p, r = precision_recall(pred, masks)
        tp += p;  tr += r
    n = len(loader)
    return tl/n, td/n, ti/n, tp/n, tr/n


# ─────────────────────────────────────────────────────────────────────────────
# METRIC PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_metrics(history, plot_dir):
    ep = range(1, len(history["train_loss"]) + 1)
    if not ep:
        return

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("MA3DSeg Training Metrics — ECPC-IDS", fontsize=13,
                 fontweight='bold', y=1.01)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    def subplot(ax, title, tr_key, vl_key, ylabel):
        if tr_key and history.get(tr_key):
            ax.plot(ep, history[tr_key], color='#2196F3', label='Train', linewidth=1.5)
        if vl_key and history.get(vl_key):
            ax.plot(ep, history[vl_key], color='#FF5722', label='Val',
                    linestyle='--', linewidth=1.5)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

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
        ax.plot(ep, f1, color='#4CAF50', label='Val F1', linewidth=1.5)
        ax.set_title('F1 Score', fontweight='bold')
        ax.set_xlabel('Epoch'); ax.set_ylabel('F1')
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(plot_dir, 'metrics_dashboard.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train(resume=False):
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    random.seed(Config.SEED)

    device = Config.DEVICE
    print(f"\n{'='*60}")
    print(f"  Device : {device}", end="")
    if device.type == "cuda":
        print(f"  ←  {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory // 1024**2
        print(f"  VRAM   : {vram} MB")
    else:
        print(f"  ←  CPU (slow — GPU recommended)")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    patients = find_patients(Config.CT_DIR, Config.PET_DIR, Config.MASK_DIR)
    train_val, test_pts = train_test_split(
        patients, test_size=Config.TEST_SPLIT, random_state=Config.SEED)
    train_pts, val_pts  = train_test_split(
        train_val, test_size=Config.VAL_SPLIT, random_state=Config.SEED)

    print(f"[Split]  Train:{len(train_pts)}  Val:{len(val_pts)}  Test:{len(test_pts)}\n")

    # Save test split for inference
    np.save(os.path.join(Config.SAVE_DIR, "test_patients.npy"),
            np.array(test_pts, dtype=object), allow_pickle=True)

    train_ds = ECPCDataset(train_pts, augment=True)
    val_ds   = ECPCDataset(val_pts,   augment=False, pet_drop_prob=0.0)

    train_loader = DataLoader(train_ds, Config.BATCH_SIZE,
                          shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   1,
                          shuffle=False, num_workers=0, pin_memory=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MA3DSeg(
        in_ch       = Config.IN_CHANNELS,
        num_classes = Config.NUM_CLASSES,
        base        = Config.BASE_FILTERS,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] MA3DSeg  params:{n_params:,}\n")

    optimizer = optim.AdamW(model.parameters(),
                            lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.EPOCHS, eta_min=1e-6)
    criterion = DiceFocalLoss()

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 0
    best_dice   = 0.0
    history     = empty_history()

    if resume:
        start_epoch, best_dice, history = load_checkpoint(
            Config.SAVE_DIR, model, optimizer, scheduler)

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"Training epoch {start_epoch+1} → {Config.EPOCHS}\n")

    for epoch in range(start_epoch + 1, Config.EPOCHS + 1):
        print(f"Epoch [{epoch:3d}/{Config.EPOCHS}]")

        tr_loss, tr_dice            = train_one_epoch(
            model, train_loader, optimizer, criterion, device)
        vl_loss, vl_dice, vl_iou, vl_prec, vl_rec = validate(
            model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_dice"].append(tr_dice)
        history["val_loss"].append(vl_loss)
        history["val_dice"].append(vl_dice)
        history["val_iou"].append(vl_iou)
        history["val_prec"].append(vl_prec)
        history["val_rec"].append(vl_rec)

        is_best = vl_dice > best_dice
        if is_best:
            best_dice = vl_dice

        print(f"  Train → loss:{tr_loss:.4f}  dice:{tr_dice:.4f}")
        print(f"  Val   → loss:{vl_loss:.4f}  dice:{vl_dice:.4f}"
              f"  iou:{vl_iou:.4f}  prec:{vl_prec:.4f}  rec:{vl_rec:.4f}")

        save_checkpoint({
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
            "best_dice":  best_dice,
            "history":    history,
            "config": {
                "in_ch":       Config.IN_CHANNELS,
                "num_classes": Config.NUM_CLASSES,
                "base":        Config.BASE_FILTERS,
                "patch_size":  Config.PATCH_SIZE,
                "target_depth":Config.TARGET_DEPTH,
            },
        }, is_best, Config.SAVE_DIR)

        if epoch % 10 == 0:
            plot_metrics(history, Config.PLOT_DIR)

        print()

    print(f"[Done] Best val Dice: {best_dice:.4f}")
    plot_metrics(history, Config.PLOT_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from latest checkpoint")
    args = parser.parse_args()
    train(resume=args.resume)
