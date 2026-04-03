import os
import re
import torch
from torchvision import transforms
from matplotlib import pyplot as plt
from dataset import BrainTumorDataset
from model import ImprovedUNet
import random
from glob import glob
import pickle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
datapath=os.path.join(BASE_DIR, "kaggle_3m")
ckptdir=os.path.join(BASE_DIR, "checkpoints")
transform=transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])
dataset= BrainTumorDataset(datapath,transform=transform)
def extract_epoch(path):
    match=re.search(r'unet_model_epoch_(\d+)\.pth', path)
    return int(match.group(1)) if match else -1

files = glob(os.path.join(ckptdir, "unet_model_epoch_*.pth"))
files = sorted(files,key=extract_epoch)
if not files:
    raise FileNotFoundError("no checkpoint files could be found")
latest = files[-1]
print(f"Using checkpoint: {latest}")
model = ImprovedUNet().to(device)
model.load_state_dict(torch.load(latest,map_location=device))
model.eval()
cache= os.path.join(BASE_DIR, "valids.pkl")
if os.path.exists(cache):
    print("loading valid indices")
    with open(cache,"rb") as f:
        valids=pickle.load(f)
else:
    print("finding valid indices")
    valids=[]

    for i in range(len(dataset)):
        _,mask=dataset[i]
        if mask.sum()> 0:
            valids.append(i)
    with open(cache,  "wb") as f:
        pickle.dump(valids,f)
if not valids:
    raise ValueError("no masks found")
index = random.choice(valids)
print(f"Selected sample:{index}")
img, truth =dataset[index]
input_img =img.unsqueeze(0).to(device)
with torch.no_grad():
    predicted = model(input_img)
predicted = predicted.squeeze().cpu().numpy()
truth =truth.squeeze().cpu().numpy()
img = img.squeeze().cpu().numpy()
predbin = (predicted>0.5).astype(float)
bin = (truth>0.5).astype(float)
correct = (predbin==bin).sum()
total = bin.size
accuracy = (correct/total)*100
fig,axs = plt.subplots(1,3,figsize=(12, 4))

axs[0].imshow(img,cmap='gray')
axs[0].set_title("input scan")
axs[0].axis('off')

axs[1].imshow(bin, cmap='gray')
axs[1].set_title("ground truth")
axs[1].axis('off')

axs[2].imshow(predbin, cmap='gray')
axs[2].set_title("predicted")
axs[2].axis('off')
fig.suptitle(f"pixel accuracy: {accuracy:.2f}%", fontsize=14)
plt.tight_layout()
plt.show()