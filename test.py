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

import torch
from tqdm import tqdm
import importlib

from model import UNet, EPOCHS, test_loader, test_dataloader




from utils import dice_coefficient, BloodCellDataset, path

criterion = nn.BCEWithLogitsLoss()







device = "cuda" if torch.cuda.is_available() else "cpu"



model_pth = '../checkpoints/my_checkpoint.pth'

test_dataset = BloodCellDataset(root_path=path, split="test")
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

trained_model = UNet(in_channels=3, num_classes=1).to(device)
trained_model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))

trained_model.eval()

test_running_loss = 0
test_running_dc = 0

with torch.no_grad():
    for idx, img_mask in enumerate(tqdm(test_loader, position=0, leave=True)):
        img = img_mask[0].float().to(device)
        mask = img_mask[1].float().to(device)

        y_pred = trained_model(img)
        loss = criterion(y_pred, mask)
        dc = dice_coefficient(y_pred, mask)

        test_running_loss += loss.item()
        test_running_dc += dc.item()

    test_loss = test_running_loss / (idx + 1)
    test_dc = test_running_dc / (idx + 1)


print("\n========== RÉSULTATS DU TEST ==========")
print(f"Test Loss : {test_loss:.4f}")
print(f"Test Dice Coefficient : {test_dc:.4f}")
print("=======================================")

print(f"Nombre d'images testées : {len(test_dataset)}")
print(f"Test Loss : {test_loss:.4f}")
print(f"Test Dice : {test_dc:.4f}")

""" ========== RÉSULTATS DU TEST ==========
Test Loss : 0.0732
Test Dice Coefficient : 0.9550
=======================================
Nombre d'images testées : 159
Test Loss : 0.0732
Test Dice : 0.9550  """




def random_images_inference(image_tensors, mask_tensors, image_paths, model_pth, device):
    model = UNet(in_channels=3, num_classes=1).to(device)
    model.load_state_dict(torch.load(model_pth, map_location=torch.device(device)))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((180, 180))
    ])

    # Iterate for the images, masks and paths
    for image_pth, mask_pth, image_paths in zip(image_tensors, mask_tensors, image_paths):
        # Load the image
        img = transform(image_pth)
        
        # Predict the imagen with the model
        
        with torch.no_grad():
            pred_mask = model(img.unsqueeze(0))
            pred_mask = pred_mask.squeeze(0).permute(1,2,0)
             
        
        # Load the mask to compare
        mask = transform(mask_pth).permute(1, 2, 0).to(device)
        
        print(f"Image: {os.path.basename(image_paths)}, DICE coefficient: {round(float(dice_coefficient(pred_mask, mask)),5)}")
        
        # Show the images
        img = img.cpu().detach().permute(1, 2, 0)
        pred_mask = pred_mask.cpu().detach()
        pred_mask[pred_mask < 0] = 0
        pred_mask[pred_mask > 0] = 1
        os.makedirs("predicted_masks", exist_ok=True)
        mask_img = (pred_mask.squeeze().numpy() * 255).astype(np.uint8)
        Image.fromarray(mask_img).save(os.path.join("predicted_masks", os.path.basename(image_paths))) 
        
        plt.figure(figsize=(15, 16))
        plt.subplot(131), plt.imshow(img), plt.title("original")
        plt.subplot(132), plt.imshow(pred_mask, cmap="gray"), plt.title("predicted")
        plt.subplot(133), plt.imshow(mask, cmap="gray"), plt.title("mask")
        plt.show()


n = 10

image_tensors = []
mask_tensors = []
image_paths = []



for _ in range(n):
    random_index = random.randint(0, len(test_dataloader.dataset) - 1)
    random_sample = test_dataloader.dataset[random_index]

    image_tensors.append(random_sample[0])  
    mask_tensors.append(random_sample[1]) 
    image_paths.append(test_dataloader.dataset.images[random_index])


model_path = '../checkpoints/my_checkpoint.pth'

random_images_inference(image_tensors, mask_tensors, image_paths, model_path, device="cpu")

