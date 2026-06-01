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
import pennylane as qml

# =========================
# CONFIG
# =========================

DATASET_ROOT = "/home/ubuntu/keshav/dataset_split"

TRAIN_PATH = os.path.join(DATASET_ROOT, "train")
VAL_PATH = os.path.join(DATASET_ROOT, "val")

BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-4
PATIENCE = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# =========================
# DATASET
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

train_loader = DataLoader(BrainTumorDataset(TRAIN_PATH), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(BrainTumorDataset(VAL_PATH), batch_size=BATCH_SIZE, num_workers=4)

# =========================
# QUANTUM LAYER (3 Layers)
# =========================

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# 🔥 3 quantum layers instead of 2
weight_shapes = {"weights": (3, n_qubits, 3)}
qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

# =========================
# MODEL
# =========================

class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = models.resnet18(pretrained=True)
        self.cnn.fc = nn.Identity()

        self.feature_reduction = nn.Linear(512, n_qubits)
        self.q_layer = qlayer
        self.classifier = nn.Linear(n_qubits, 3)

    def forward(self, x):
        x = self.cnn(x)
        x = self.feature_reduction(x)
        x = torch.tanh(x)
        x = self.q_layer(x)
        x = self.classifier(x)
        return x

model = HybridModel().to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# =========================
# TRAINING LOOP
# =========================

best_val_acc = 0
epochs_no_improve = 0

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for images, labels in tqdm(train_loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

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

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "cnn_qnn_3layer_best.pth")
        print("Best 3-Layer QNN model saved!")
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= PATIENCE:
        print("Early stopping triggered.")
        break

print("\nTraining Complete.")
print("Best Validation Accuracy (3-Layer QNN):", best_val_acc)
