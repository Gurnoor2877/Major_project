import os
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =========================
# CONFIG
# =========================

DATASET_ROOT = "/home/ubuntu/keshav/dataset_split"

TRAIN_PATH = os.path.join(DATASET_ROOT, "train")
VAL_PATH = os.path.join(DATASET_ROOT, "val")

BATCH_SIZE = 8          # Safe for 512x512
EPOCHS = 40
LR = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# DATASET (FULL 512)
# =========================

class BrainTumorSegmentation(Dataset):
    def __init__(self, folder_path):
        self.files = glob.glob(os.path.join(folder_path, "*.mat"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        with h5py.File(file, 'r') as f:
            cjdata = f['cjdata']
            image = np.array(cjdata['image']).T
            mask = np.array(cjdata['tumorMask']).T

        image = image.astype(np.float32)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        mask = mask.astype(np.float32)

        image = torch.tensor(image).unsqueeze(0)   # (1, 512, 512)
        mask = torch.tensor(mask).unsqueeze(0)     # (1, 512, 512)

        return image, mask

train_loader = DataLoader(
    BrainTumorSegmentation(TRAIN_PATH),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4
)

val_loader = DataLoader(
    BrainTumorSegmentation(VAL_PATH),
    batch_size=BATCH_SIZE,
    num_workers=4
)

# =========================
# U-NET MODEL
# =========================

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.down1 = DoubleConv(1, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        self.upconv1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up1 = DoubleConv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up2 = DoubleConv(256, 128)

        self.upconv3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up3 = DoubleConv(128, 64)

        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d4 = self.down4(self.pool(d3))

        u1 = self.upconv1(d4)
        u1 = torch.cat([u1, d3], dim=1)
        u1 = self.up1(u1)

        u2 = self.upconv2(u1)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.up2(u2)

        u3 = self.upconv3(u2)
        u3 = torch.cat([u3, d1], dim=1)
        u3 = self.up3(u3)

        return torch.sigmoid(self.final(u3))

model = UNet().to(DEVICE)

# =========================
# LOSS
# =========================

bce = nn.BCELoss()

def dice_loss(pred, target, smooth=1e-6):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# TRAINING LOOP (NO PATIENCE)
# =========================

best_dice = 0

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0

    for images, masks in tqdm(train_loader):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)

        loss = bce(outputs, masks) + dice_loss(outputs, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # =========================
    # VALIDATION
    # =========================

    model.eval()
    dice_score = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)
            dice = 1 - dice_loss(outputs, masks)
            dice_score += dice.item()

    dice_score /= len(val_loader)

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
    print("Train Loss:", train_loss)
    print("Validation Dice:", dice_score)

    # Save best model only
    if dice_score > best_dice:
        best_dice = dice_score
        torch.save(model.state_dict(), "unet_512_best.pth")
        print("Best 512x512 segmentation model saved!")

print("\nTraining Complete.")
print("Best Validation Dice Score:", best_dice)
