import torch

import os


import torch

import torchvision.transforms as transforms
from PIL import Image


from torch.utils.data.dataset import Dataset
from torchvision import transforms

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import torch

import importlib
import model

importlib.reload(model)

path = 'BCCD Dataset with mask' 


def dice_coefficient(y_pred, y_true, smooth=1e-6):

    y_pred = torch.sigmoid(y_pred)

    y_pred = (y_pred > 0.5).float()

    y_pred = y_pred.view(-1)
    y_true = y_true.view(-1)

    intersection = (y_pred * y_true).sum()

    dice = (2. * intersection + smooth) / (
        y_pred.sum() + y_true.sum() + smooth
    )

    return dice


class BloodCellDataset(Dataset):
    def __init__(self, root_path, split="train", limit=None):
        img_dir = os.path.join(root_path, split, "original")
        mask_dir = os.path.join(root_path, split, "mask")

        self.images = sorted([os.path.join(img_dir, i) for i in os.listdir(img_dir)])[:limit]
        self.masks = sorted([os.path.join(mask_dir, i) for i in os.listdir(mask_dir)])[:limit]

        self.img_transform = transforms.Compose([
            transforms.Resize((180, 180)),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((180, 180), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: (x > 0.5).float()) #binariser le masque de segmentation 
        ])

    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert("RGB")
        mask = Image.open(self.masks[index]).convert("L")
        return self.img_transform(img), self.mask_transform(mask)

    def __len__(self):
        return len(self.images)