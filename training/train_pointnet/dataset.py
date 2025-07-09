import os
import numpy as np
import torch
from torch.utils.data import Dataset
import random
from torch.utils.data import DataLoader

class HousePointCloudDataset(Dataset):
    def __init__(self, root_dir, transform=None, max_points=None):

        self.root_dir = root_dir
        self.files = [f for f in os.listdir(root_dir) if f.endswith('.npz')]
        self.transform = transform
        self.max_points = max_points

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = os.path.join(self.root_dir, self.files[idx])
        data = np.load(file_path)

        points = data['points'].astype(np.float32)
        labels = data['labels'].astype(np.int64)

        # Sous-échantillonnage aléatoire si trop de points
        if self.max_points and len(points) > self.max_points:
            indices = np.random.choice(len(points), self.max_points, replace=False)
            points = points[indices]
            labels = labels[indices]

        # Transformations (ex: jitter, rotation)
        if self.transform:
            points, labels = self.transform(points, labels)

        return torch.from_numpy(points), torch.from_numpy(labels)


# Exemple d'utilisation (à inclure dans un script de test)
if __name__ == "__main__":
   

    train_dir = "/home/yani/Projets/IA/reconnaissance_maison/data/pointclouds3features_npz/train"
    dataset = HousePointCloudDataset(train_dir, max_points=2048)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    for batch_idx, (points, labels) in enumerate(loader):
        print(f"Batch {batch_idx}: points {points.shape}, labels {labels.shape}")
        if batch_idx == 1:
            break