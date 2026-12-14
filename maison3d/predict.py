"""Segmente un nuage de points quelconque avec un modèle entraîné.

Exemple ::

    python -m maison3d.predict --checkpoint runs/simple-pointnet2/best.pt \\
        --input maison.xyz --out prediction

Entrée : ``.npz`` (clé ``points``) ou fichier texte ``.xyz`` / ``.txt`` / ``.csv``
(trois premières colonnes = x, y, z). Sorties : ``<out>.npz`` (``points``,
``labels``, ``class_names``) et ``<out>.png``.

Tous les points sont étiquetés : le nuage, normalisé une seule fois, est découpé
en paquets aléatoires de ``num_points`` points (le dernier est complété par des
points répétés), chaque paquet passant dans le réseau comme à l'entraînement.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from maison3d.data import normalize_unit_sphere
from maison3d.engine import load_checkpoint, select_device


def load_points(path):
    """Coordonnées ``(N, 3)`` float32 d'un ``.npz`` ou d'un fichier texte."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            points = archive["points"]
    else:
        delimiter = "," if path.suffix == ".csv" else None
        points = np.loadtxt(path, delimiter=delimiter, ndmin=2)
    points = np.asarray(points, dtype=np.float32)[:, :3]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{path} : attendu un tableau (N, 3), reçu {points.shape}")
    return points


@torch.no_grad()
def predict_points(model, points, num_points, device="cpu", seed=0):
    """Label prédit pour chacun des ``N`` points (``(N,)`` int64)."""
    rng = np.random.default_rng(seed)
    normalized = normalize_unit_sphere(points)
    order = rng.permutation(len(points))
    n_chunks = -(-len(points) // num_points)  # arrondi supérieur
    padding = n_chunks * num_points - len(points)
    padded = np.concatenate([order, rng.choice(order, padding, replace=True)]) if padding else order
    chunks = padded.reshape(n_chunks, num_points)
    labels = np.empty(len(points), dtype=np.int64)
    model.eval()
    for chunk in chunks:
        batch = torch.from_numpy(normalized[chunk]).unsqueeze(0).to(device)
        pred = model(batch).argmax(-1).squeeze(0).cpu().numpy()
        labels[chunk] = pred  # les points répétés reçoivent la même valeur
    return labels


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m maison3d.predict", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("prediction"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = select_device(args.device)
    model, config = load_checkpoint(args.checkpoint, device)
    points = load_points(args.input)
    labels = predict_points(model, points, config["num_points"], device, args.seed)
    class_names = config["class_names"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        points=points,
        labels=labels.astype(np.uint8),
        class_names=np.array(class_names),
    )
    from maison3d.viz import save_cloud

    save_cloud(points, labels, class_names, args.out.with_suffix(".png"), title=args.input.name)
    counts = np.bincount(labels, minlength=len(class_names))
    summary = ", ".join(
        f"{n} {c / len(labels):.1%}" for n, c in zip(class_names, counts, strict=True)
    )
    print(f"{len(points)} points -> {summary}")
    print(f"Résultats : {args.out.with_suffix('.npz')}, {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
