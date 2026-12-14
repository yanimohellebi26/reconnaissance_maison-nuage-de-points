"""Architectures de segmentation de nuages de points."""

from maison3d.models.pointnet import PointNetSeg
from maison3d.models.pointnet2 import PointNet2Seg

MODELS = {
    "pointnet": PointNetSeg,
    "pointnet2": PointNet2Seg,
}


def build_model(name, num_classes):
    """Instancie un modèle par son nom (``pointnet`` ou ``pointnet2``)."""
    try:
        cls = MODELS[name]
    except KeyError:
        raise ValueError(f"Modèle inconnu : {name!r} (choix : {', '.join(MODELS)})") from None
    return cls(num_classes=num_classes)


__all__ = ["MODELS", "PointNet2Seg", "PointNetSeg", "build_model"]
