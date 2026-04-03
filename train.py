import os
import re
import random
import numpy as np
from glob import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import BrainTumorDataset
from model import ImprovedUNet

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def extract_epoch(path):
    match = re.search(r'unet_model_epoch_(\d+)\.pth',path)
    return int(match.group(1)) if match else -1
def main():
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BASE_DIR=os.path.dirname(os.path.abspath(__file__))
    path=os.path.join(BASE_DIR,"kaggle_3m")
    ckptdir=os.path.join(BASE_DIR,"checkpoints")
    os.makedirs(ckptdir,exist_ok=True)
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])
    dataset = BrainTumorDataset(path,transform=transform)
    dataloader = DataLoader(dataset,batch_size=8,shuffle=True,num_workers=2)
    model = ImprovedUNet().to(device)
    crit = nn.BCELoss()
    opt = optim.Adam(model.parameters(),lr=0.001)

    start_epoch = 0

    ckptfiles=glob(os.path.join(ckptdir,"unet_model_epoch_*.pth"))
    ckptfiles=sorted(ckptfiles,key=extract_epoch)
    if ckptfiles:
        latest_checkpoint=ckptfiles[-1]
        print(f"resuming from checkpoint:{latest_checkpoint}")
        model.load_state_dict(torch.load(latest_checkpoint,map_location=device))
        start_epoch=extract_epoch(latest_checkpoint)
    else:
        print("no checkpoint found, starting at epoch 1")
    epochs=30
    for epoch in range(start_epoch,epochs):
        model.train()
        rloss=0.0
        for batch_idx,(images,masks) in enumerate(dataloader):
            images, masks =images.to(device),masks.to(device)
            opt.zero_grad()
            outputs=model(images)
            loss=crit(outputs,masks)
            loss.backward()
            opt.step()
            rloss+=loss.item()
        eloss = rloss/len(dataloader)
        print(f"training epoch {epoch+1},loss: {eloss:.4f}")
        ckptpath=os.path.join(
            ckptdir,
            f"unet_model_epoch_{epoch+1}.pth"
        )
        torch.save(model.state_dict(),ckptpath)
if __name__ == "__main__":
    main()