import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class BrainTumorDataset(Dataset):
    def __init__(self,root,transform=None):
        self.root=root
        self.transform= transform
        self.pairs=[]
        for fold in os.listdir(root):
            path = os.path.join(root,fold)
            if not os.path.isdir(path):
                continue
            all=os.listdir(path)
            images=[f for f in all if f.endswith(".tif") and "_mask" not in f]
            for image_file in images:
                mask_file=image_file.replace(".tif", "_mask.tif")
                if mask_file in all:
                    self.pairs.append((
                        os.path.join(path,image_file),
                        os.path.join(path,mask_file)
                    ))

    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        imgpath,mask_path = self.pairs[idx]
        image=Image.open(imgpath).convert("L")
        mask=Image.open(mask_path).convert("L")
        if self.transform:
            image=self.transform(image)
            mask= self.transform(mask)
        return image,mask
