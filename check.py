# save as check_model.py
import torch
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ma3dseg_model import MA3DSeg

CKPT = "D:/ECPC-IDS/MA3DSEG_FINAL/checkpoints/checkpoint_best.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt  = torch.load(CKPT, map_location=device)
model = MA3DSeg(in_ch=2, num_classes=2, base=32).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# Feed pure zeros — what does model predict?
with torch.no_grad():
    x     = torch.zeros(1, 2, 64, 96, 96).to(device)
    out   = torch.softmax(model(x), dim=1)
    print(f"Zero input  → tumour prob max: {out[0,1].max().item():.4f}")

# Feed pure ones
with torch.no_grad():
    x     = torch.ones(1, 2, 64, 96, 96).to(device)
    out   = torch.softmax(model(x), dim=1)
    print(f"Ones input  → tumour prob max: {out[0,1].max().item():.4f}")

# Check output bias
final_layer = model.head
print(f"\nFinal layer bias: {final_layer.bias.data}")
print(f"Background bias: {final_layer.bias[0].item():.4f}")
print(f"Tumour bias:     {final_layer.bias[1].item():.4f}")
