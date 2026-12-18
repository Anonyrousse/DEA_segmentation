

import copy
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from tqdm import tqdm
import imageio
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

path = 'BCCD Dataset with mask' 
LEARNING_RATE = 3e-4
BATCH_SIZE = 8

EPOCHS = 10

class UNet(nn.Module):

    def __init__(self, in_channels, num_classes):
            super().__init__()
            self.down_convolution_1 = DownSample(in_channels, 64)
            self.down_convolution_2 = DownSample(64, 128)
            self.down_convolution_3 = DownSample(128, 256)
            self.down_convolution_4 = DownSample(256, 512)

            self.bottle_neck = DoubleConv(512, 1024)

            self.up_convolution_1 = UpSample(1024, 512)
            self.up_convolution_2 = UpSample(512, 256)
            self.up_convolution_3 = UpSample(256, 128)
            self.up_convolution_4 = UpSample(128, 64)

            self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)

        out = self.out(up_4)
        return out


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            #2 convolutions avec kernel 3x3 et padding 1 pour conserver la taille de l'image
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_op(x)


class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = DoubleConv(in_channels, out_channels)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        p = self.pool(down)

        return down, p


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
            super().__init__()
            self.up = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Adapter les dimensions du décodeur
        # à celles de la skip connection
        x1 = F.interpolate(
            x1,
            size=x2.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x1, x2], dim=1)

        return self.conv(x)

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



train_dataset = BloodCellDataset(root_path=path, split="train")
test_dataset = BloodCellDataset(root_path=path, split="test")
generator = torch.Generator().manual_seed(25)
train_dataset, val_dataset = random_split(train_dataset, [0.9, 0.1], generator=generator)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

test_dataloader = DataLoader(dataset=test_dataset,
                            num_workers=0, pin_memory=False,
                            batch_size=BATCH_SIZE,
                            shuffle=True)

