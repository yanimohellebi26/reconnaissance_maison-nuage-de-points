import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ajouter le répertoire parent au path pour accéder au module models
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))

from dataset import HousePointCloudDataset
from models.pointnet2 import PointNet2Seg

# Configurations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_root = "../../data/pointclouds_npz"
num_classes = 3
batch_size = 8
num_epochs = 100
learning_rate = 0.001
checkpoint_dir = "../../checkpoints/run_pointnet2"
os.makedirs(checkpoint_dir, exist_ok=True)

# Datasets
train_dataset = HousePointCloudDataset(os.path.join(data_root, "train"), max_points=2048)
val_dataset = HousePointCloudDataset(os.path.join(data_root, "val"), max_points=2048)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# Modèle
model = PointNet2Seg(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
best_val_acc = 0.0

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
        loss = criterion(outputs.contiguous().view(-1, num_classes), labels.contiguous().view(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=2)
        correct += (preds == labels).sum().item()
        total_points += labels.numel()

    train_acc = correct / total_points
    avg_loss = total_loss / len(train_loader)
    print(f"\n[EPOCH {epoch+1}] Train Loss: {avg_loss:.4f} | Accuracy: {train_acc*100:.2f}%")

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for val_points, val_labels in val_loader:
            val_points, val_labels = val_points.to(device), val_labels.to(device)
            outputs = model(val_points)
            preds = outputs.argmax(dim=2)
            val_correct += (preds == val_labels).sum().item()
            val_total += val_labels.numel()

    val_acc = val_correct / val_total
    print(f"          Val Accuracy: {val_acc*100:.2f}%")

    # Sauvegarde du meilleur modèle
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_model_path = os.path.join(checkpoint_dir, "best_pointnet2.pth")
        torch.save(model.state_dict(), best_model_path)
        print(f"          ✔ Nouveau meilleur modèle sauvegardé: {best_model_path}")
