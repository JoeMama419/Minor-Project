# debug_inference.py
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma3dseg_model import MA3DSeg

# ── 1. Check raw volume values ─────────────────────────────────────────────
CT_PATH   = "D:/ECPC-IDS/dataset_3d/CT/082.nii.gz"
PET_PATH  = "D:/ECPC-IDS/dataset_3d/PET/082.nii.gz"
MASK_PATH = "D:/ECPC-IDS/dataset_3d/MASK/082.nii.gz"
CKPT_PATH = "D:/ECPC-IDS/MA3DSEG_FINAL/checkpoints/checkpoint_best.pth"

ct_raw  = nib.load(CT_PATH).get_fdata(dtype=np.float32)
pet_raw = nib.load(PET_PATH).get_fdata(dtype=np.float32)
mask    = nib.load(MASK_PATH).get_fdata(dtype=np.float32)

print("=== RAW VALUES ===")
print(f"CT   shape:{ct_raw.shape}  range:[{ct_raw.min():.1f}, {ct_raw.max():.1f}]")
print(f"PET  shape:{pet_raw.shape} range:[{pet_raw.min():.1f}, {pet_raw.max():.1f}]")
print(f"Mask tumour voxels: {(mask>0).sum()}")

# ── 2. Normalise ───────────────────────────────────────────────────────────
ct = np.clip(ct_raw, -1000.0, 3000.0)
ct = ((ct + 1000.0) / 4000.0).astype(np.float32)

nonzero = pet_raw[pet_raw > 0]
p99     = float(np.percentile(nonzero, 99)) if len(nonzero) > 0 else 1.0
pet     = np.clip(pet_raw / p99, 0.0, 1.0).astype(np.float32)

print("\n=== AFTER NORMALISATION ===")
print(f"CT  range: [{ct.min():.4f}, {ct.max():.4f}]  mean:{ct.mean():.4f}")
print(f"PET range: [{pet.min():.4f}, {pet.max():.4f}]  mean:{pet.mean():.4f}")
print(f"PET p99 value used: {p99:.1f}")

# ── 3. Load model ──────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt   = torch.load(CKPT_PATH, map_location=device)
cfg    = ckpt["config"]
print(f"\n=== CHECKPOINT ===")
print(f"Epoch: {ckpt['epoch']}  Best Dice: {ckpt['best_dice']:.4f}")
print(f"Config: {cfg}")

model = MA3DSeg(in_ch=cfg["in_ch"],
                num_classes=cfg["num_classes"],
                base=cfg["base"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# ── 4. Run one patch through model ─────────────────────────────────────────
from scipy.ndimage import zoom

def upsample(vol, target=64, order=1):
    D = vol.shape[0]
    out = zoom(vol, (target/D, 1.0, 1.0), order=order, prefilter=False)
    if out.shape[0] < target:
        out = np.pad(out, ((0, target-out.shape[0]),(0,0),(0,0)), mode='edge')
    return out[:target]

ct_up   = upsample(ct,  64, order=1)
pet_up  = upsample(pet, 64, order=1)
mask_up = upsample((mask>0).astype(np.float32), 64, order=0)

print(f"\n=== AFTER DEPTH UPSAMPLE ===")
print(f"CT  shape:{ct_up.shape}  range:[{ct_up.min():.4f},{ct_up.max():.4f}]")
print(f"PET shape:{pet_up.shape} range:[{pet_up.min():.4f},{pet_up.max():.4f}]")
print(f"Mask tumour voxels after upsample: {(mask_up>0).sum()}")

# ── 5. Extract one patch and check model output ───────────────────────────
pd, ph, pw = cfg["patch_size"]
print(f"\nPatch size from checkpoint: {cfg['patch_size']}")

# Take patch centred on tumour
tumour_vox = np.argwhere(mask_up > 0)
if len(tumour_vox) > 0:
    c  = tumour_vox[len(tumour_vox)//2]
    d0 = int(np.clip(c[0]-pd//2, 0, max(ct_up.shape[0]-pd, 0)))
    h0 = int(np.clip(c[1]-ph//2, 0, max(ct_up.shape[1]-ph, 0)))
    w0 = int(np.clip(c[2]-pw//2, 0, max(ct_up.shape[2]-pw, 0)))
else:
    d0 = h0 = w0 = 0

patch_ct  = ct_up[d0:d0+pd, h0:h0+ph, w0:w0+pw]
patch_pet = pet_up[d0:d0+pd, h0:h0+ph, w0:w0+pw]
patch_msk = mask_up[d0:d0+pd, h0:h0+ph, w0:w0+pw]

image = np.stack([patch_pet, patch_ct], axis=0)
t     = torch.tensor(image[None], dtype=torch.float32).to(device)

print(f"\n=== MODEL OUTPUT ===")
with torch.no_grad():
    logits = model(t)
    probs  = F.softmax(logits, dim=1)[0].cpu().numpy()

print(f"Logits shape: {logits.shape}")
print(f"Prob background — min:{probs[0].min():.4f}  max:{probs[0].max():.4f}  mean:{probs[0].mean():.4f}")
print(f"Prob tumour    — min:{probs[1].min():.4f}  max:{probs[1].max():.4f}  mean:{probs[1].mean():.4f}")
print(f"Patch GT tumour voxels: {(patch_msk>0).sum()}")
print(f"Predicted tumour voxels (>0.3): {(probs[1]>0.3).sum()}")
print(f"Predicted tumour voxels (>0.5): {(probs[1]>0.5).sum()}")
print(f"Predicted tumour voxels (>0.1): {(probs[1]>0.1).sum()}")