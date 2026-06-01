import os
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# CONFIG
# =========================

DATASET_ROOT = "/home/anubhav/Desktop/gurnoor /server_data/keshav/dataset_split"
TEST_PATH = os.path.join(DATASET_ROOT, "test")

MODEL_PATH = "/home/anubhav/Desktop/gurnoor /server_data/keshav/best_model.pth"

BATCH_SIZE = 32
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

test_dataset = BrainTumorDataset(TEST_PATH)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Test samples:", len(test_dataset))

# =========================
# LOAD MODEL
# =========================

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# =========================
# TESTING
# =========================

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# =========================
# METRICS
# =========================

accuracy = np.mean(np.array(all_preds) == np.array(all_labels))

print("\nTest Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=[
    "Meningioma",
    "Glioma",
    "Pituitary"
]))
