import torch
import torch.nn as nn
import torch.nn.functional as F
from pointnet2_ops.pointnet2_modules import PointnetFPModule, PointnetSAModule

class PointNet2Seg(nn.Module):
    def __init__(self, num_classes=3):
        super(PointNet2Seg, self).__init__()

        # Set Abstraction layers (sampling + grouping + MLP)
        self.sa1 = PointnetSAModule(
            npoint=512,
            radius=0.2,
            nsample=32,
            mlp=[0, 64, 64, 128],  # 0 features au début, seulement xyz
            use_xyz=True
        )
        self.sa2 = PointnetSAModule(
            npoint=128,
            radius=0.4,
            nsample=64,
            mlp=[128, 128, 128, 256],
            use_xyz=True
        )

        # Feature Propagation layers (upsampling + interpolation + MLP)
        self.fp2 = PointnetFPModule(mlp=[256 + 128, 256, 256])
        self.fp1 = PointnetFPModule(mlp=[256, 256, 128])

        # Output segmentation head
        self.fc1 = nn.Conv1d(128, 128, 1)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, xyz):
        # xyz: (B, N, 3)
        B, N, _ = xyz.size()

        l0_points = None  # Pas de features au début, seulement xyz
        l0_xyz = xyz

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)  # -> (B, 512, 128)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)  # -> (B, 128, 256)

        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)  # upsample to 512
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)  # upsample to N

        # l0_points shape: (B, C, N) où C est le nombre de features
        x = self.fc1(l0_points)  # (B, 128, N)
        x = self.dropout(F.relu(x))
        x = self.fc2(x)          # (B, num_classes, N)
        return x.transpose(1, 2) # (B, N, num_classes)