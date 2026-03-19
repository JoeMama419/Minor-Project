"""
================================================================================
  FILE 3 OF 5 — MA3DSeg MODEL ARCHITECTURE
  03_model.py

  Contains the full MA3DSeg architecture as published in:
  "A lightweight multiscale attention network for 3D tumor segmentation
   in PET images" — Scientific Reports, November 2025

  COMPONENTS:
  -----------
  DXBlock3D     — Lightweight depthwise-separable encoder block (ConvNeXt-style)
  ChannelAttn   — Squeeze-and-excitation channel attention
  SpatialAttn   — 3D spatial attention via pooling + convolution
  MAFEModule    — Multiscale Attention-Guided Feature Enhancement (decoder)
  IBSModule     — Interaction Boundary Semantic (edge sharpening)
  ResBlock3D    — Standard 3D residual block (used inside IBS)
  MA3DSeg       — Full encoder-decoder with deep supervision

  IMPORTED BY: 04_train.py and 05_inference.py
  DO NOT RUN DIRECTLY.
================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — safe GroupNorm groups
# ─────────────────────────────────────────────────────────────────────────────

def safe_gn(num_channels: int, preferred: int = 32) -> nn.GroupNorm:
    """Return GroupNorm with largest valid num_groups <= preferred."""
    for g in range(min(preferred, num_channels), 0, -1):
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)


# ─────────────────────────────────────────────────────────────────────────────
# 3D-DX BLOCK — lightweight encoder
# ─────────────────────────────────────────────────────────────────────────────

class DXBlock3D(nn.Module):
    """
    Lightweight 3D encoder block inspired by ConvNeXt + 3D UX-Net.
    Uses depthwise-separable convolution to reduce parameters vs standard conv.

    Architecture:
        Depthwise Conv3d (kernel=7, groups=in_ch)  ← large receptive field
        GroupNorm
        Pointwise Conv3d (expand to mid = out_ch × 4)
        GELU
        Pointwise Conv3d (project to out_ch)
        + Skip connection (1×1 conv if channels differ)
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch * 4

        self.dw      = nn.Conv3d(in_ch, in_ch, 7, padding=3,
                                 groups=in_ch, bias=False)
        self.norm    = safe_gn(in_ch)
        self.pw1     = nn.Conv3d(in_ch, mid,    1)
        self.act     = nn.GELU()
        self.pw2     = nn.Conv3d(mid,   out_ch, 1)
        self.skip    = nn.Conv3d(in_ch, out_ch, 1, bias=False) \
                       if in_ch != out_ch else nn.Identity()
        self.out_norm = safe_gn(out_ch)

    def forward(self, x):
        r = self.skip(x)
        x = self.norm(self.dw(x))
        x = self.pw2(self.act(self.pw1(x)))
        return self.out_norm(x + r)


# ─────────────────────────────────────────────────────────────────────────────
# CHANNEL ATTENTION
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttn3D(nn.Module):
    """Squeeze-and-Excitation channel attention for 3D feature maps."""

    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        mid = max(ch // reduction, 4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc   = nn.Sequential(
            nn.Linear(ch, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, ch), nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.shape[:2]
        w    = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * w


# ─────────────────────────────────────────────────────────────────────────────
# SPATIAL ATTENTION
# ─────────────────────────────────────────────────────────────────────────────

class SpatialAttn3D(nn.Module):
    """3D spatial attention via channel-wise pooling then convolution."""

    def __init__(self, kernel: int = 7):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel, padding=kernel // 2, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx, _ = x.max(1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg, mx], 1)))


# ─────────────────────────────────────────────────────────────────────────────
# MAFE MODULE — decoder attention block
# ─────────────────────────────────────────────────────────────────────────────

class MAFEModule(nn.Module):
    """
    Multiscale Attention-Guided Feature Enhancement.

    At each decoder stage:
      1. Upsample via transposed convolution
      2. Concatenate with encoder skip connection
      3. Apply channel attention — which feature maps matter?
      4. Apply spatial attention — where in the volume to focus?
      5. Refine with output convolution
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2)
        fused     = out_ch + skip_ch
        self.fuse = nn.Sequential(
            nn.Conv3d(fused, out_ch, 3, padding=1, bias=False),
            safe_gn(out_ch), nn.GELU()
        )
        self.ca  = ChannelAttn3D(out_ch)
        self.sa  = SpatialAttn3D()
        self.out = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            safe_gn(out_ch), nn.GELU()
        )

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch from odd-dimension inputs
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:],
                              mode='trilinear', align_corners=False)
        x = self.fuse(torch.cat([x, skip], 1))
        x = self.ca(x)
        x = self.sa(x)
        return self.out(x)


# ─────────────────────────────────────────────────────────────────────────────
# RESIDUAL BLOCK — used inside IBS
# ─────────────────────────────────────────────────────────────────────────────

class ResBlock3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            safe_gn(ch), nn.ReLU(inplace=True),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            safe_gn(ch)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.body(x))


# ─────────────────────────────────────────────────────────────────────────────
# IBS MODULE — boundary sharpening
# ─────────────────────────────────────────────────────────────────────────────

class IBSModule(nn.Module):
    """
    Interaction Boundary Semantic module.

    Combines:
      - Explicit difference: finite-difference voxel gradient (boundary = high diff)
      - Implicit difference: learned dilated convolutions (captures boundary context)
    Based on diffusion theory. A ResBlock refines the boundary prediction.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.implicit = nn.Sequential(
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            safe_gn(ch), nn.GELU(),
            nn.Conv3d(ch, ch, 3, padding=2, dilation=2, bias=False),
            safe_gn(ch), nn.GELU()
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(ch * 2, ch, 1, bias=False),
            safe_gn(ch), nn.GELU()
        )
        self.res  = ResBlock3D(ch)

    def forward(self, x):
        # Explicit difference: approximate depth-axis gradient
        shifted  = F.pad(x, (0, 0, 0, 0, 1, 0))[:, :, :-1, :, :]
        explicit = torch.abs(x - shifted)
        # Implicit difference via dilated convolutions
        implicit = self.implicit(x)
        fused    = self.fuse(torch.cat([explicit, implicit], 1))
        return self.res(x + fused)


# ─────────────────────────────────────────────────────────────────────────────
# MA3DSeg — FULL NETWORK
# ─────────────────────────────────────────────────────────────────────────────

class MA3DSeg(nn.Module):
    """
    Full MA3DSeg network:

    Encoder (4 stages):
        DXBlock3D → MaxPool3d(2)
        Channels: [base, base×2, base×4, base×8]

    Bottleneck:
        2 × DXBlock3D (deepest, most abstract features)

    Decoder (4 stages):
        Each stage: MAFEModule (upsample + skip + attention) + IBSModule (edges)

    Heads:
        main     : 1×1 Conv → NUM_CLASSES  (primary output)
        ds_head3 : auxiliary head at decoder stage 3  (deep supervision)
        ds_head2 : auxiliary head at decoder stage 2  (deep supervision)

    Training returns (main, ds3, ds2) — three outputs for weighted loss.
    Inference returns main only.
    """

    def __init__(self,
                 in_ch:       int = 2,
                 num_classes: int = 2,
                 base:        int = 32):
        super().__init__()
        f = [base, base*2, base*4, base*8]   # [32, 64, 128, 256]

        # Encoder
        self.enc1 = DXBlock3D(in_ch, f[0])
        self.enc2 = DXBlock3D(f[0],  f[1])
        self.enc3 = DXBlock3D(f[1],  f[2])
        self.enc4 = DXBlock3D(f[2],  f[3])
        self.pool = nn.MaxPool3d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            DXBlock3D(f[3], f[3]),
            DXBlock3D(f[3], f[3])
        )

        # Decoder
        self.dec4 = MAFEModule(f[3], f[3], f[2])
        self.ibs4 = IBSModule(f[2])
        self.dec3 = MAFEModule(f[2], f[2], f[1])
        self.ibs3 = IBSModule(f[1])
        self.dec2 = MAFEModule(f[1], f[1], f[0])
        self.ibs2 = IBSModule(f[0])
        self.dec1 = MAFEModule(f[0], f[0], f[0])
        self.ibs1 = IBSModule(f[0])

        # Segmentation heads
        self.head     = nn.Conv3d(f[0], num_classes, 1)
        self.ds_head3 = nn.Conv3d(f[1], num_classes, 1)
        self.ds_head2 = nn.Conv3d(f[0], num_classes, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Encoder — save skip connections
        s1 = self.enc1(x)                      # [B, 32,  D,    H,    W   ]
        s2 = self.enc2(self.pool(s1))           # [B, 64,  D/2,  H/2,  W/2 ]
        s3 = self.enc3(self.pool(s2))           # [B, 128, D/4,  H/4,  W/4 ]
        s4 = self.enc4(self.pool(s3))           # [B, 256, D/8,  H/8,  W/8 ]
        b  = self.bottleneck(self.pool(s4))     # [B, 256, D/16, H/16, W/16]

        # Decoder
        d4 = self.ibs4(self.dec4(b,  s4))      # [B, 128, D/8,  H/8,  W/8 ]
        d3 = self.ibs3(self.dec3(d4, s3))      # [B, 64,  D/4,  H/4,  W/4 ]
        d2 = self.ibs2(self.dec2(d3, s2))      # [B, 32,  D/2,  H/2,  W/2 ]
        d1 = self.ibs1(self.dec1(d2, s1))      # [B, 32,  D,    H,    W   ]

        out = self.head(d1)

        if self.training:
            # Upsample auxiliary outputs to input resolution for loss
            ds3 = F.interpolate(self.ds_head3(d3), x.shape[2:],
                                mode='trilinear', align_corners=False)
            ds2 = F.interpolate(self.ds_head2(d2), x.shape[2:],
                                mode='trilinear', align_corners=False)
            return out, ds3, ds2

        return out


# ─────────────────────────────────────────────────────────────────────────────
# QUICK SANITY CHECK
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running MA3DSeg architecture sanity check ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = MA3DSeg(in_ch=2, num_classes=2, base=32).to(device)

    total  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total:,}")

    # Forward pass — training mode
    x = torch.randn(1, 2, 64, 64, 64).to(device)
    model.train()
    out, ds3, ds2 = model(x)
    print(f"  Train output:  main={out.shape}  ds3={ds3.shape}  ds2={ds2.shape}")

    # Forward pass — inference mode
    model.eval()
    with torch.no_grad():
        out = model(x)
    print(f"  Infer output:  {out.shape}")
    print("  ✓ Architecture OK")
