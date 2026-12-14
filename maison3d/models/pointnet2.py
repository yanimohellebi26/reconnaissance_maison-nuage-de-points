"""PointNet++ (segmentation) en PyTorch pur, sans extension CUDA.

Qi et al., « PointNet++: Deep Hierarchical Feature Learning on Point Sets in a
Metric Space », NeurIPS 2017.

La première version du projet dépendait de ``pointnet2_ops`` (extension CUDA
compilée). Les opérations (échantillonnage par point le plus éloigné, recherche
par boule, interpolation sur les 3 plus proches voisins) sont réécrites ici en
PyTorch : le modèle tourne sur CPU comme sur GPU, sans compilation. L'architecture
(rayons, nombre de centres, MLP, tête de segmentation) est celle de la première version.

Entrée : ``(B, N, 3)`` ; sortie : logits ``(B, N, C)``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def square_distance(src, dst):
    """Distances euclidiennes au carré entre ``src (B, N, 3)`` et ``dst (B, M, 3)``."""
    dist = -2 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src**2, -1).unsqueeze(-1)
    dist += torch.sum(dst**2, -1).unsqueeze(1)
    return dist.clamp_min_(0)


def index_points(points, idx):
    """Sélectionne ``points (B, N, C)`` aux indices ``idx (B, ...)`` -> ``(B, ..., C)``."""
    batch_size = points.shape[0]
    view_shape = [batch_size] + [1] * (idx.dim() - 1)
    batch_indices = torch.arange(batch_size, device=points.device).view(view_shape)
    return points[batch_indices.expand_as(idx), idx, :]


def farthest_point_sample(xyz, npoint):
    """Échantillonnage par point le plus éloigné : indices ``(B, npoint)``.

    Déterministe : on part du premier point de chaque nuage.
    """
    batch_size, n_points, _ = xyz.shape
    centroids = torch.zeros(batch_size, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((batch_size, n_points), float("inf"), device=xyz.device)
    farthest = torch.zeros(batch_size, dtype=torch.long, device=xyz.device)
    batch_indices = torch.arange(batch_size, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.minimum(distance, dist)
        farthest = torch.max(distance, -1)[1]
    return centroids


def ball_query(radius, nsample, xyz, new_xyz):
    """Pour chaque centre, ``nsample`` voisins à moins de ``radius`` : ``(B, S, nsample)``.

    S'il y a moins de ``nsample`` voisins, le premier est répété (comme ``pointnet2_ops``).
    Le centre fait partie de ``xyz`` : chaque groupe contient au moins un point.
    """
    batch_size, n_points, _ = xyz.shape
    n_centers = new_xyz.shape[1]
    group_idx = torch.arange(n_points, device=xyz.device).view(1, 1, n_points)
    group_idx = group_idx.repeat(batch_size, n_centers, 1)
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius**2] = n_points
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, :1].expand_as(group_idx)
    mask = group_idx == n_points
    group_idx[mask] = group_first[mask]
    return group_idx


class SetAbstraction(nn.Module):
    """Couche « Set Abstraction » : échantillonnage + regroupement + mini-PointNet."""

    def __init__(self, npoint, radius, nsample, in_channels, mlp):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        layers = []
        last = in_channels + 3  # coordonnées relatives concaténées aux caractéristiques
        for out in mlp:
            layers += [nn.Conv2d(last, out, 1), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            last = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, features):
        """``xyz (B, N, 3)``, ``features (B, C, N)`` ou ``None``."""
        # Un nuage plus petit que ``npoint`` garde tous ses points comme centres.
        fps_idx = farthest_point_sample(xyz, min(self.npoint, xyz.shape[1]))
        new_xyz = index_points(xyz, fps_idx)  # (B, S, 3)
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)  # (B, S, K)
        grouped_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)  # (B, S, K, 3)
        if features is not None:
            grouped = index_points(features.transpose(1, 2), idx)  # (B, S, K, C)
            grouped = torch.cat([grouped_xyz, grouped], dim=-1)
        else:
            grouped = grouped_xyz
        grouped = grouped.permute(0, 3, 1, 2)  # (B, C+3, S, K)
        new_features = self.mlp(grouped).max(dim=-1)[0]  # (B, C', S)
        return new_xyz, new_features


class FeaturePropagation(nn.Module):
    """Couche « Feature Propagation » : interpolation inverse à la distance (3-NN) + MLP."""

    def __init__(self, in_channels, mlp):
        super().__init__()
        layers = []
        last = in_channels
        for out in mlp:
            layers += [nn.Conv1d(last, out, 1), nn.BatchNorm1d(out), nn.ReLU(inplace=True)]
            last = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, unknown_xyz, known_xyz, unknown_feats, known_feats):
        """Propage ``known_feats (B, C2, M)`` vers les points ``unknown_xyz (B, N, 3)``."""
        dists = square_distance(unknown_xyz, known_xyz)  # (B, N, M)
        k = min(3, known_xyz.shape[1])
        dists, idx = dists.topk(k, dim=-1, largest=False)
        # Poids en 1 / distance (et non distance au carré), comme ``pointnet2_ops``.
        weights = 1.0 / (dists.sqrt() + 1e-8)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        neighbours = index_points(known_feats.transpose(1, 2), idx)  # (B, N, k, C2)
        interpolated = torch.sum(neighbours * weights.unsqueeze(-1), dim=2)  # (B, N, C2)
        interpolated = interpolated.transpose(1, 2)  # (B, C2, N)
        if unknown_feats is not None:
            interpolated = torch.cat([interpolated, unknown_feats], dim=1)
        return self.mlp(interpolated)


class PointNet2Seg(nn.Module):
    """PointNet++ à deux niveaux (SSG) pour la segmentation point par point."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.sa1 = SetAbstraction(
            npoint=512, radius=0.2, nsample=32, in_channels=0, mlp=[64, 64, 128]
        )
        self.sa2 = SetAbstraction(
            npoint=128, radius=0.4, nsample=64, in_channels=128, mlp=[128, 128, 256]
        )
        self.fp2 = FeaturePropagation(in_channels=256 + 128, mlp=[256, 256])
        self.fp1 = FeaturePropagation(in_channels=256, mlp=[256, 128])

        self.fc1 = nn.Conv1d(128, 128, 1)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        l0_xyz = xyz.contiguous()  # (B, N, 3)
        l1_xyz, l1_feats = self.sa1(l0_xyz, None)  # (B, 512, 3), (B, 128, 512)
        l2_xyz, l2_feats = self.sa2(l1_xyz, l1_feats)  # (B, 128, 3), (B, 256, 128)

        l1_feats = self.fp2(l1_xyz, l2_xyz, l1_feats, l2_feats)  # (B, 256, 512)
        l0_feats = self.fp1(l0_xyz, l1_xyz, None, l1_feats)  # (B, 128, N)

        x = self.dropout(F.relu(self.fc1(l0_feats)))
        x = self.fc2(x)  # (B, num_classes, N)
        return x.transpose(1, 2).contiguous()  # (B, N, num_classes)
