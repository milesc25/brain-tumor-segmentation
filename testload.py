import os
import torch
from model import ImprovedUNet

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
ckptdir=os.path.join(BASE_DIR,"checkpoints")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=ImprovedUNet().to(device)
if not os.path.exists(ckptdir):
    print("no checkpoint folder, start from scratch.")
else:
    ckptfiles = sorted([
        f for f in os.listdir(ckptdir)
        if f.startswith("unet_model_epoch_") and f.endswith(".pth")
    ])

    if not ckptfiles:
        print("no checkpoints, start from scratch")
    else:
        latest=ckptfiles[-1]
        path=os.path.join(ckptdir,latest)

        print(f"loading checkpoint:{path}")

        checkpoint =torch.load(path,map_location=device)

        if isinstance(checkpoint,dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("checkpoint load success")