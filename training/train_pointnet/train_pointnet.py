import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ajouter le répertoire parent au path pour accéder au module models
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from training.train_pointnet.dataset import HousePointCloudDataset
from models.pointnet import PointNetSeg

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_root = "../data/pointclouds_npz"
num_classes = 2  # Wall=0, Door=1, Window=2
batch_size = 8
num_epochs = 100
learning_rate = 0.001

# Dataset
train_dataset = HousePointCloudDataset(os.path.join(data_root, "train"), max_points=2048)
val_dataset = HousePointCloudDataset(os.path.join(data_root, "val"), max_points=2048)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# Modèle
model = PointNetSeg(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Entraînement
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total_points = 0

    for points, labels in train_loader:
        points, labels = points.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(points)  # (B, N, num_classes)

        outputs = outputs.view(-1, num_classes)
        labels = labels.view(-1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total_points += labels.numel()

    train_acc = correct / total_points
    avg_loss = total_loss / len(train_loader)
    print(f"\n[EPOCH {epoch+1}] Train Loss: {avg_loss:.4f} | Accuracy: {train_acc*100:.2f}%")

    # Validation
    model.eval()
    val_correct = 0
    val_points = 0
    with torch.no_grad():
        for val_points_batch, val_labels_batch in val_loader:
            val_points_batch, val_labels_batch = val_points_batch.to(device), val_labels_batch.to(device)
            outputs = model(val_points_batch)
            preds = outputs.argmax(dim=2)
            val_correct += (preds == val_labels_batch).sum().item()
            val_points += val_labels_batch.numel()

    val_acc = val_correct / val_points
    print(f"          Val Accuracy: {val_acc*100:.2f}%")

    # Sauvegarde
    os.makedirs("../checkpoints/run_pointnet", exist_ok=True)
    torch.save(model.state_dict(), f"../checkpoints/run_pointnet/pointnet_epoch{epoch+1:03d}.pth")
