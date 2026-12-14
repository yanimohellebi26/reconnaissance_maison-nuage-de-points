"""PointNet pour la segmentation sémantique de nuages de points.

Qi et al., « PointNet: Deep Learning on Point Sets for 3D Classification and
Segmentation », CVPR 2017. Entrée : ``(B, N, 3)`` ; sortie : logits ``(B, N, C)``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """Réseau d'alignement : prédit une matrice ``k x k`` appliquée aux points."""

    def __init__(self, k=3):
        super().__init__()
        self.k = k

        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=False)[0]

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        identity = torch.eye(self.k, device=x.device).view(1, self.k * self.k)
        x = x + identity.repeat(batch_size, 1)
        return x.view(-1, self.k, self.k)


class PointNetSeg(nn.Module):
    """PointNet de segmentation : caractéristiques locales + vecteur global."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.input_transform = TNet(k=3)

        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        self.fcn1 = nn.Conv1d(1088, 512, 1)
        self.fcn2 = nn.Conv1d(512, 256, 1)
        self.fcn3 = nn.Conv1d(256, 128, 1)
        self.fcn4 = nn.Conv1d(128, num_classes, 1)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(128)

    def forward(self, x):
        _, n_points, _ = x.size()
        x = x.transpose(2, 1)  # (B, 3, N)

        trans = self.input_transform(x)  # (B, 3, 3)
        x = torch.bmm(x.transpose(2, 1), trans)  # (B, N, 3)
        x = x.transpose(2, 1)

        x1 = F.relu(self.bn1(self.conv1(x)))  # (B, 64, N)
        x2 = F.relu(self.bn2(self.conv2(x1)))  # (B, 128, N)
        x3 = self.bn3(self.conv3(x2))  # (B, 1024, N)

        global_feat = torch.max(x3, 2, keepdim=True)[0]  # (B, 1024, 1)
        global_feat = global_feat.repeat(1, 1, n_points)  # (B, 1024, N)

        concat_feat = torch.cat([x1, global_feat], 1)  # (B, 1088, N)

        x = F.relu(self.bn4(self.fcn1(concat_feat)))
        x = F.relu(self.bn5(self.fcn2(x)))
        x = F.relu(self.bn6(self.fcn3(x)))
        x = self.fcn4(x)  # (B, num_classes, N)

        return x.transpose(2, 1).contiguous()  # (B, N, num_classes)
