"""Briques communes à l'entraînement, à l'évaluation et à l'inférence."""

import random
from pathlib import Path

import numpy as np
import torch

from maison3d.metrics import confusion_matrix
from maison3d.models import build_model


def select_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_loader(model, loader, device, num_classes, criterion=None):
    """Passe d'inférence sur un ``DataLoader`` : matrice de confusion et perte moyenne."""
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    total_loss, batches = 0.0, 0
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)
        logits = model(points)
        if criterion is not None:
            total_loss += criterion(logits.reshape(-1, num_classes), labels.reshape(-1)).item()
            batches += 1
        preds = logits.argmax(dim=-1)
        cm += confusion_matrix(labels.cpu().numpy(), preds.cpu().numpy(), num_classes)
    loss = total_loss / batches if batches else float("nan")
    return cm, loss


def save_checkpoint(path, model, config):
    """Poids + configuration nécessaire pour recharger le modèle (format ``weights_only``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path, device="cpu"):
    """Recharge un modèle sauvegardé par ``save_checkpoint`` ; renvoie ``(model, config)``."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model"], len(config["class_names"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, config
