import os
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pennylane as qml

# ========================
# CONFIG
# ========================
DATASET_ROOT = "/home/anubhav/Desktop/gurnoor /server_data/keshav/dataset_split"
TEST_PATH = os.path.join(DATASET_ROOT, "test")
MODEL_DIR = "/home/anubhav/Desktop/gurnoor /server_data/keshav"
OUTPUT_DIR = "/home/anubhav/Desktop/gurnoor /server_data/keshav/eval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]

# ========================
# DATASET
# ========================
class BrainTumorDataset(Dataset):
    def __init__(self, folder_path):
        self.files = glob.glob(os.path.join(folder_path, "**", "*.mat"), recursive=True)
        if not self.files:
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
        image = F.interpolate(image.unsqueeze(0), size=(224, 224), mode='bilinear').squeeze(0)
        image = image.repeat(3, 1, 1)
        return image, label

test_dataset = BrainTumorDataset(TEST_PATH)
test_loader  = DataLoader(test_dataset, batch_size=16, num_workers=2)
print(f"Test samples: {len(test_dataset)}")

# ========================
# QUANTUM SETUP (for hybrid models)
# ========================
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

def make_qlayer(n_layers=2):
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    return qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

# ========================
# MODEL DEFINITIONS
# ========================
def make_classical_cnn():
    """Plain ResNet-18 with fc replaced — matches train.py exactly."""
    m = models.resnet18(pretrained=False)
    m.fc = nn.Linear(m.fc.in_features, 3)
    return m

class HybridModel(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.cnn = models.resnet18(pretrained=False)
        self.cnn.fc = nn.Identity()
        self.feature_reduction = nn.Linear(512, n_qubits)
        self.q_layer = make_qlayer(n_layers)
        self.classifier = nn.Linear(n_qubits, 3)

    def forward(self, x):
        x = self.cnn(x)
        x = self.feature_reduction(x)
        x = torch.tanh(x)
        x = self.q_layer(x)
        x = self.classifier(x)
        return x

# ========================
# EVALUATION FUNCTION
# ========================
def evaluate_model(model, loader, model_name):
    print(f"\n{'='*50}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*50}")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Classification Report
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        digits=4
    )
    print(report)

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion Matrix:")
    print(cm)

    # Save confusion matrix image
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap='Blues', colorbar=True)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=15)
    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "")
    save_path = os.path.join(OUTPUT_DIR, f"cm_{safe_name}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # Save report to text file
    with open(os.path.join(OUTPUT_DIR, f"report_{safe_name}.txt"), "w") as f:
        f.write(f"Model: {model_name}\n\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n{cm}\n")

    return report, cm

# ========================
# LOAD & EVALUATE MODELS
# ========================

# Model 1 — Classical CNN
print("\nLoading Model 1: Classical CNN (best_model.pth)...")
m1 = make_classical_cnn().to(DEVICE)
m1.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_model.pth"), map_location=DEVICE))
evaluate_model(m1, test_loader, "Model 1 — Classical CNN (best_model.pth)")

# Model 2 — Hybrid 2-Layer QNN
print("\nLoading Model 2: Hybrid 2-Layer QNN (cnn_qnn_best.pth)...")
m2 = HybridModel(n_layers=2).to(DEVICE)
m2.load_state_dict(torch.load(os.path.join(MODEL_DIR, "cnn_qnn", "cnn_qnn_best.pth"), map_location=DEVICE))
evaluate_model(m2, test_loader, "Model 2 — Hybrid 2-Layer QNN (cnn_qnn_best.pth)")

# Model 3 — Hybrid 2-Layer QNN v2
print("\nLoading Model 3: Hybrid 2-Layer QNN v2 (cnn_qnn_best1.pth)...")
m3 = HybridModel(n_layers=2).to(DEVICE)
m3.load_state_dict(torch.load(os.path.join(MODEL_DIR, "cnn_qnn", "cnn_qnn_best1.pth"), map_location=DEVICE))
evaluate_model(m3, test_loader, "Model 3 — Hybrid 2-Layer QNN v2 (cnn_qnn_best1.pth)")

# Model 4 — Hybrid 3-Layer QNN
print("\nLoading Model 4: Hybrid 3-Layer QNN (cnn_qnn_3layer_best.pth)...")
m4 = HybridModel(n_layers=3).to(DEVICE)
m4.load_state_dict(torch.load(os.path.join(MODEL_DIR, "cnn_qnn", "cnn_qnn_3layer_best.pth"), map_location=DEVICE))
evaluate_model(m4, test_loader, "Model 4 — Hybrid 3-Layer QNN (cnn_qnn_3layer_best.pth)")

print(f"\n✅ All results saved to: {OUTPUT_DIR}")
