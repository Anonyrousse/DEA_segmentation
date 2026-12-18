# tres peu de positif image => reseau peut afficher une image toute noire pour avoir bonne perf
# quand on utilise un DICE il ignore les négatifs, il sera intéressé que par le blanc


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
from model import UNet
from utils import dice_coefficient, BloodCellDataset, path

#__________________________ ptrouver fichiers _______________________



print(os.getcwd())


path = 'BCCD Dataset with mask' 

path_train = path + '/train'

path_test = path + '/test'


dir_img_train = os.path.join(path_train, 'original')
dir_mask_train = os.path.join(path_train, 'mask')

image_liste_train = sorted(os.listdir(dir_img_train))
mask_liste_train = sorted(os.listdir(dir_mask_train))

#______________________ partie affichage image et mask _______________________ 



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


print(image_liste_train[1])
""" 
N = 2
img  = imageio.imread(os.path.join(dir_img_train, image_liste_train[N]))
mask = imageio.imread(os.path.join(dir_mask_train, mask_liste_train[N]))

fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(img)
ax[0].set_title("Image")
ax[0].axis("off")

ax[1].imshow(mask[:, :, 0] if mask.ndim == 3 else mask, cmap="gray")
ax[1].set_title("Mask")
ax[1].axis("off")
plt.show() """



#_______________________ unet_____________________________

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

input_image = torch.rand((1,3,512,512))
model = UNet(3,10)
output = model(input_image)
print(output.size())
# You should get torch.Size([1, 10, 512, 512]) as a result

path = "BCCD Dataset with mask"

#_______________________ data loading and data split_____________________________

# train : 88 % et test 12%. 
# extraction de 10% de train pour le val 

train_dataset = BloodCellDataset(root_path=path, split="train")
test_dataset = BloodCellDataset(root_path=path, split="test")
generator = torch.Generator().manual_seed(25)
train_dataset, val_dataset = random_split(train_dataset, [0.8, 0.2], generator=generator)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# Vérification rapide
print(f"Train : {len(train_dataset)} images | Test : {len(test_dataset)} images | Val : {len(val_dataset)}")



device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    num_workers = torch.cuda.device_count() * 4 #num_workers pour que gpu puisse travailler sur plusieurs processus 



LEARNING_RATE = 3e-4
BATCH_SIZE = 8

train_dataloader = DataLoader(dataset=train_dataset,
                              num_workers=0, pin_memory=False,
                              batch_size=BATCH_SIZE,
                              shuffle=True)
val_dataloader = DataLoader(dataset=val_dataset,
                            num_workers=0, pin_memory=False,
                            batch_size=BATCH_SIZE,
                            shuffle=True)

test_dataloader = DataLoader(dataset=test_dataset,
                            num_workers=0, pin_memory=False,
                            batch_size=BATCH_SIZE,
                            shuffle=True)

model = UNet(in_channels=3, num_classes=1).to(device)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCEWithLogitsLoss()



#_______________________ Running the experiment_____________________________

def dice_coefficient(prediction, target, epsilon=1e-07):
    prediction_copy = prediction.clone()

    prediction_copy[prediction_copy < 0] = 0
    prediction_copy[prediction_copy > 0] = 1

    intersection = abs(torch.sum(prediction_copy * target))
    union = abs(torch.sum(prediction_copy) + torch.sum(target))
    dice = (2. * intersection + epsilon) / (union + epsilon)
    
    return dice

torch.cuda.empty_cache()


EPOCHS = 10

train_losses = []
train_dcs = []
val_losses = []
val_dcs = []

for epoch in tqdm(range(EPOCHS)):
    model.train()
    train_running_loss = 0
    train_running_dc = 0
    
    for idx, img_mask in enumerate(tqdm(train_dataloader, position=0, leave=True)):
        img = img_mask[0].float().to(device)
        mask = img_mask[1].float().to(device)
        
        y_pred = model(img)
        optimizer.zero_grad()
        
        dc = dice_coefficient(y_pred, mask)
        loss = criterion(y_pred, mask)
        
        train_running_loss += loss.item()
        train_running_dc += dc.item()

        loss.backward()
        optimizer.step()

    train_loss = train_running_loss / (idx + 1)
    train_dc = train_running_dc / (idx + 1)
    
    train_losses.append(train_loss)
    train_dcs.append(train_dc)

    model.eval()
    val_running_loss = 0
    val_running_dc = 0
    
    with torch.no_grad():
        for idx, img_mask in enumerate(tqdm(val_dataloader, position=0, leave=True)):
            img = img_mask[0].float().to(device)
            mask = img_mask[1].float().to(device)

            y_pred = model(img)
            loss = criterion(y_pred, mask)
            dc = dice_coefficient(y_pred, mask)
            
            val_running_loss += loss.item()
            val_running_dc += dc.item()

        val_loss = val_running_loss / (idx + 1)
        val_dc = val_running_dc / (idx + 1)
    
    val_losses.append(val_loss)
    val_dcs.append(val_dc)

    print("-" * 30)
    print(f"Training Loss EPOCH {epoch + 1}: {train_loss:.4f}")
    print(f"Training DICE EPOCH {epoch + 1}: {train_dc:.4f}")
    print("\n")
    print(f"Validation Loss EPOCH {epoch + 1}: {val_loss:.4f}")
    print(f"Validation DICE EPOCH {epoch + 1}: {val_dc:.4f}")
    print("-" * 30)

# Saving the model
save_dir = "/net/travail/eturck/DAE_marie/checkpoints"
os.makedirs(save_dir, exist_ok=True)
torch.save(model.state_dict(), os.path.join(save_dir, "my_checkpoint.pth"))


epochs_list = list(range(1, EPOCHS + 1))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_list, train_losses, label='Training Loss')
plt.plot(epochs_list, val_losses, label='Validation Loss')
plt.xticks(ticks=list(range(1, EPOCHS + 1, 1))) 
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid()
plt.tight_layout()

plt.legend()


plt.subplot(1, 2, 2)
plt.plot(epochs_list, train_dcs, label='Training DICE')
plt.plot(epochs_list, val_dcs, label='Validation DICE')
plt.xticks(ticks=list(range(1, EPOCHS + 1, 1)))  
plt.title('DICE Coefficient over epochs')
plt.xlabel('Epochs')
plt.ylabel('DICE')
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()