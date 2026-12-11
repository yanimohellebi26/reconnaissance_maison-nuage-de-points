"""Jeux de données compacts (``.npz``) et ``Dataset`` PyTorch.

Format d'un fichier ``data/<nom>.npz`` (lisible sans ``pickle``) :

- ``class_names`` : ``(C,)`` noms des classes, dans l'ordre des labels ;
- pour chaque split ``train``, ``val``, ``test`` :
  ``<split>_points`` ``(P, 3)`` float32, ``<split>_labels`` ``(P,)`` uint8,
  ``<split>_offsets`` ``(S + 1,)`` int64 (le nuage ``i`` occupe
  ``offsets[i]:offsets[i + 1]``) et ``<split>_names`` ``(S,)`` (fichier d'origine).

Les fichiers sont produits par ``scripts/export_datasets.py`` à partir des
sorties des scripts Blender (``simple/generation``, ``complexe/preparation_données``).
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SPLITS = ("train", "val", "test")

DATASETS = {
    "simple": DATA_DIR / "simple.npz",
    "complexe": DATA_DIR / "complexe.npz",
}


@dataclass
class PointCloudSplit:
    """Nuages d'un split : listes alignées de points, labels et noms."""

    points: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    names: list = field(default_factory=list)
    class_names: list = field(default_factory=list)

    def __len__(self):
        return len(self.points)

    @property
    def num_classes(self):
        return len(self.class_names)

    def subset(self, limit):
        """Les ``limit`` premiers nuages (pour les tests rapides)."""
        if limit is None:
            return self
        return PointCloudSplit(
            self.points[:limit], self.labels[:limit], self.names[:limit], self.class_names
        )


def resolve_dataset(name_or_path):
    """Chemin du fichier ``.npz`` : nom connu (``simple``, ``complexe``) ou chemin."""
    if name_or_path in DATASETS:
        return DATASETS[name_or_path]
    return Path(name_or_path)


def load_split(path, split):
    """Charge un split d'un fichier compact."""
    if split not in SPLITS:
        raise ValueError(f"Split inconnu : {split!r} (choix : {', '.join(SPLITS)})")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Jeu de données introuvable : {path}. "
            "Voir le README (section Données) ou scripts/export_datasets.py."
        )
    with np.load(path, allow_pickle=False) as archive:
        class_names = [str(c) for c in archive["class_names"]]
        points = archive[f"{split}_points"].astype(np.float32)
        labels = archive[f"{split}_labels"].astype(np.int64)
        offsets = archive[f"{split}_offsets"]
        names = [str(n) for n in archive[f"{split}_names"]]
    clouds = [points[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    cloud_labels = [labels[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    return PointCloudSplit(clouds, cloud_labels, names, class_names)


def save_compact(path, class_names, splits):
    """Écrit un fichier compact.

    ``splits`` : ``{split: [(nom, points (n, 3), labels (n,)), ...]}``.
    """
    if len(class_names) > 256:
        raise ValueError("Au plus 256 classes (labels stockés en uint8).")
    arrays = {"class_names": np.array(class_names, dtype=str)}
    for split in SPLITS:
        samples = splits.get(split, [])
        sizes = [len(points) for _, points, _ in samples]
        offsets = np.zeros(len(samples) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        if samples:
            points = np.concatenate([np.asarray(p, dtype=np.float32) for _, p, _ in samples])
            labels = np.concatenate([np.asarray(lab) for _, _, lab in samples])
        else:
            points = np.zeros((0, 3), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.uint8)
        if labels.size and (labels.min() < 0 or labels.max() >= len(class_names)):
            raise ValueError(f"Labels hors de [0, {len(class_names) - 1}] dans le split {split}.")
        arrays[f"{split}_points"] = points.reshape(-1, 3)
        arrays[f"{split}_labels"] = labels.astype(np.uint8)
        arrays[f"{split}_offsets"] = offsets
        arrays[f"{split}_names"] = np.array([name for name, _, _ in samples], dtype=str)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def normalize_unit_sphere(points):
    """Centre le nuage et le ramène dans la boule unité."""
    centered = points - points.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centered, axis=1).max()
    if scale > 0:
        centered = centered / scale
    return centered.astype(np.float32)


def resample_indices(n_available, num_points, rng):
    """Indices pour obtenir exactement ``num_points`` points (tirage avec remise si besoin)."""
    replace = n_available < num_points
    return rng.choice(n_available, num_points, replace=replace)


def augment(points, rng):
    """Rotation autour de l'axe vertical, mise à l'échelle et bruit.

    Ne touche qu'aux coordonnées : l'ordre des points (donc l'alignement avec les
    labels) est conservé.
    """
    theta = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    points = points @ rotation.T
    points = points * rng.uniform(0.9, 1.1)
    points = points + np.clip(rng.normal(0, 0.01, points.shape), -0.05, 0.05)
    return points.astype(np.float32)


class PointCloudDataset(Dataset):
    """Nuages ramenés à ``num_points`` points, normalisés (boule unité).

    Sans augmentation, le tirage des points dépend seulement de ``seed`` et de
    l'indice : deux passages donnent les mêmes points.
    """

    def __init__(self, split, num_points=2048, augment=False, seed=0):
        self.split = split
        self.num_points = num_points
        self.augment = augment
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.split)

    def __getitem__(self, idx):
        rng = self._rng if self.augment else np.random.default_rng((self.seed, idx))
        points = self.split.points[idx]
        labels = self.split.labels[idx]
        indices = resample_indices(len(points), self.num_points, rng)
        points = normalize_unit_sphere(points[indices])
        labels = labels[indices]
        if self.augment:
            points = augment(points, rng)
        return torch.from_numpy(points), torch.from_numpy(labels.astype(np.int64))


def class_weights(split):
    """Poids inverses de la fréquence des classes (moyenne 1), pour la perte."""
    counts = np.zeros(split.num_classes, dtype=np.float64)
    for labels in split.labels:
        counts += np.bincount(labels, minlength=split.num_classes)[: split.num_classes]
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1), 0.0)
    weights = weights / weights[weights > 0].mean()
    return torch.tensor(weights, dtype=torch.float32)
