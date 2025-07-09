import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, jaccard_score
from torch.utils.data import DataLoader
import torch.nn as nn

# Ajouter le répertoire parent au path pour accéder au module models
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from dataset import HousePointCloudDataset
from models.pointnet2 import PointNet2Seg

# Config
val_dir = "../../data/pointclouds_npz/val"
checkpoint_path = "../../checkpoints/run_pointnet2/best_pointnet2.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 3

# Dataset
val_dataset = HousePointCloudDataset(val_dir, max_points=2048)
val_loader = DataLoader(val_dataset, batch_size=4)

# Modèle
model = PointNet2Seg(num_classes=num_classes).to(device)
model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
model.eval()

criterion = nn.CrossEntropyLoss()

# Métriques cumulatives
total_loss = 0
all_preds = []
all_labels = []
total_correct = 0
total_points = 0

# Evaluation
with torch.no_grad():
    for points, labels in val_loader:
        points, labels = points.to(device), labels.to(device)
        outputs = model(points)

        loss = criterion(outputs.reshape(-1, num_classes), labels.reshape(-1))
        total_loss += loss.item()

        preds = outputs.argmax(dim=2)
        total_correct += (preds == labels).sum().item()
        total_points += labels.numel()

        all_preds.append(preds.cpu().numpy().reshape(-1))
        all_labels.append(labels.cpu().numpy().reshape(-1))

# Fusion des prédictions
all_preds = np.concatenate(all_preds)
all_labels = np.concatenate(all_labels)

# Métriques
val_acc = total_correct / total_points
val_loss = total_loss / len(val_loader)
iou = jaccard_score(all_labels, all_preds, average=None)
mean_iou = jaccard_score(all_labels, all_preds, average="macro")

print("\n--- Évaluation finale ---")
print(f"Loss moyenne       : {val_loss:.4f}")
print(f"Accuracy globale   : {val_acc*100:.2f}%")
print(f"IoU par classe     : {iou}")
print(f"IoU moyenne (mIoU) : {mean_iou:.4f}")

# Affichage des métriques
fig, axs = plt.subplots(1, 2, figsize=(12, 5))

# Confusion matrix
unique_labels = np.unique(np.concatenate([all_labels, all_preds]))
label_names = ['Mur', 'Porte', 'Fenêtre']
present_labels = [label_names[i] for i in unique_labels if i < len(label_names)]

cm = confusion_matrix(all_labels, all_preds, labels=unique_labels)
cmd = ConfusionMatrixDisplay(cm, display_labels=present_labels)
cmd.plot(ax=axs[0], colorbar=False)
axs[0].set_title("Matrice de confusion")

# IoU barplot  
colors = ['blue', 'red', 'green']
present_colors = [colors[i] for i in unique_labels if i < len(colors)]
axs[1].bar(present_labels, iou, color=present_colors)
axs[1].set_ylim(0, 1)
axs[1].set_ylabel("IoU")
axs[1].set_title("IoU par classe")

plt.tight_layout()
plt.show()
# Visualisation des prédictions
for i in range(min(5, len(val_dataset))):
    points, labels = val_dataset[i]
    points = points.unsqueeze(0).to(device)
    labels = labels.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(points)
        preds = outputs.argmax(dim=2).squeeze().cpu().numpy()

    points_np = points.squeeze().cpu().numpy()  # (N, 3)
    labels_np = labels.squeeze().cpu().numpy()  # (N,)

    fig = plt.figure(figsize=(10, 5))

    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], c=labels_np, cmap='bwr', s=2)
    ax1.set_title("Ground Truth")

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], c=preds, cmap='bwr', s=2)
    ax2.set_title("Prédiction")

    plt.tight_layout()
    plt.show()