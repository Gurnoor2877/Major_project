import os
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =========================
# CONFIG
# =========================

DATASET_ROOT = "/home/ubuntu/keshav/dataset_split"

TRAIN_PATH = os.path.join(DATASET_ROOT, "train")
VAL_PATH = os.path.join(DATASET_ROOT, "val")
TEST_PATH = os.path.join(DATASET_ROOT, "test")

BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
PATIENCE = 7   # early stopping patience

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# DATASET CLASS
# =========================

class BrainTumorDataset(Dataset):
    def __init__(self, folder_path):
        self.files = glob.glob(os.path.join(folder_path, "*.mat"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        with h5py.File(file, 'r') as f:
            cjdata = f['cjdata']
            image = np.array(cjdata['image']).T
            label = int(np.array(cjdata['label'])[0][0]) - 1

        image = image.astype(np.float32)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        image = torch.tensor(image).unsqueeze(0)
        image = F.interpolate(image.unsqueeze(0), size=(224,224), mode='bilinear').squeeze(0)
        image = image.repeat(3,1,1)

        return image, label

# =========================
# LOAD DATA
# =========================

train_dataset = BrainTumorDataset(TRAIN_PATH)
val_dataset = BrainTumorDataset(VAL_PATH)
test_dataset = BrainTumorDataset(TEST_PATH)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=4)

print("Train samples:", len(train_dataset))
print("Val samples:", len(val_dataset))
print("Test samples:", len(test_dataset))

# =========================
# MODEL
# =========================

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# Mixed precision
scaler = torch.cuda.amp.GradScaler()

# =========================
# TRAINING LOOP
# =========================

best_val_acc = 0
epochs_without_improvement = 0

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0

    for images, labels in tqdm(train_loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    scheduler.step()

    train_loss = running_loss / len(train_loader)

    # =========================
    # VALIDATION
    # =========================

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = correct / total

    print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
    print("Train Loss:", train_loss)
    print("Validation Accuracy:", val_acc)

    # =========================
    # CHECKPOINT + EARLY STOPPING
    # =========================

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print("Best model saved!")
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping triggered.")
        break

# =========================
# LOAD BEST MODEL
# =========================

print("\nLoading best model...")
model.load_state_dict(torch.load("best_model.pth"))

# =========================
# FINAL TEST EVALUATION
# =========================

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print("\nBest Validation Accuracy:", best_val_acc)
print("Final Test Accuracy:", correct / total)
