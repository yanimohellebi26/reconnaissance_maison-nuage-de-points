import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Ajouter le répertoire parent au path pour accéder au module models
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from training.train_pointnet.dataset import HousePointCloudDataset
from models.pointnet import PointNetSeg

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_dir = "../data/pointclouds_npz/val"
checkpoint_path = "../checkpoints/run_pointnet/pointnet_epoch0.pth"  # à adapter si besoin
num_classes = 2  # Correspond au modèle sauvegardé

# Dataset & loader
val_dataset = HousePointCloudDataset(val_dir, max_points=2048)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# Modèle
model = PointNetSeg(num_classes=num_classes).to(device)
model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
model.eval()

# Evaluation simple
with torch.no_grad():
    for i, (points, labels) in enumerate(val_loader):
        points, labels = points.to(device), labels.to(device)
        outputs = model(points)  # (1, N, num_classes)
        preds = outputs.argmax(dim=2).squeeze().cpu().numpy()  # (N,)

        points_np = points.squeeze().cpu().numpy()  # (N, 3)
        labels_np = labels.squeeze().cpu().numpy()  # (N,)

        # Visualisation simple
        fig = plt.figure(figsize=(10, 5))

        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], c=labels_np, cmap='bwr', s=2)
        ax1.set_title("Ground Truth")

        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(points_np[:, 0], points_np[:, 1], points_np[:, 2], c=preds, cmap='bwr', s=2)
        ax2.set_title("Prédiction")

        plt.tight_layout()
        plt.show()

        if i == 4:  # On affiche 5 nuages max
            break
