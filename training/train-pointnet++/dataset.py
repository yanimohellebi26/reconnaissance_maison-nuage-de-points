import os
import numpy as np
import torch
from torch.utils.data import Dataset

class HousePointCloudDataset(Dataset):
    def __init__(self, root_dir, max_points=2048, transform=None):
        self.root_dir = root_dir
        self.file_list = [f for f in os.listdir(root_dir) if f.endswith(".npz")]
        self.max_points = max_points
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.root_dir, self.file_list[idx])
        data = np.load(file_path)
        points = data['points'].astype(np.float32)  # (N, 3)
        labels = data['labels'].astype(np.int64)    # (N,)

        if len(points) > self.max_points:
            indices = np.random.choice(len(points), self.max_points, replace=False)
        else:
            indices = np.random.choice(len(points), self.max_points, replace=True)

        points = points[indices]
        labels = labels[indices]

        if self.transform:
            points = self.transform(points)

        points = torch.tensor(points, dtype=torch.float32)     # (max_points, 3)
        labels = torch.tensor(labels, dtype=torch.long)        # (max_points,)

        return points, labels