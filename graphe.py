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
import model

importlib.reload(model)
from model import UNet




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


""" print("\n========== RÉSULTATS DU TEST ==========")
print(f"Test Loss : {test_loss:.4f}")
print(f"Test Dice Coefficient : {test_dc:.4f}")
print("=======================================")

print(f"Nombre d'images testées : {len(test_dataset)}")
print(f"Test Loss : {test_loss:.4f}")
print(f"Test Dice : {test_dc:.4f}")

========== RÉSULTATS DU TEST ==========
Test Loss : 0.0732
Test Dice Coefficient : 0.9550
=======================================
Nombre d'images testées : 159
Test Loss : 0.0732
Test Dice : 0.9550 """