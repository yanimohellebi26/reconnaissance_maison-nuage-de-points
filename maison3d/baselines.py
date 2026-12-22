"""Références sans apprentissage profond, évaluées comme les réseaux (mêmes points de test).

Exemple ::

    python -m maison3d.baselines --out results

- ``majorite`` : chaque point reçoit la classe la plus fréquente de l'entraînement ;
- ``maison-proche`` : on cherche la maison d'entraînement la plus ressemblante
  (distance de Chamfer entre nuages normalisés), puis chaque point reçoit
  l'étiquette du point le plus proche de cette maison.

Écrit ``<out>/<jeu>-<référence>/metrics.json``, au format de ``maison3d.evaluate``.
Calcul déterministe, sur CPU, en quelques minutes au plus.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from maison3d.data import DATASETS, PointCloudDataset, load_split, resolve_dataset
from maison3d.metrics import summarize_clouds


def majority_predictions(train_labels, test_set):
    """Classe la plus fréquente de l'entraînement, pour tous les points."""
    majority = int(np.bincount(np.concatenate(train_labels)).argmax())
    return [np.full(len(labels), majority) for _, labels in test_set]


def nearest_house_predictions(train_set, test_set):
    """Étiquettes copiées depuis la maison d'entraînement la plus proche (Chamfer)."""
    train = [train_set[i] for i in range(len(train_set))]
    predictions = []
    for i in range(len(test_set)):
        points, _ = test_set[i]
        best_distance, best_labels = float("inf"), None
        for train_points, train_labels in train:
            distances = torch.cdist(points, train_points)
            to_train, nearest = distances.min(dim=1)
            chamfer = (to_train.mean() + distances.min(dim=0).values.mean()).item()
            if chamfer < best_distance:
                best_distance, best_labels = chamfer, train_labels[nearest]
        predictions.append(best_labels.numpy())
    return predictions


def run(dataset, num_points=2048, seed=0, limit=None):
    """Métriques des deux références sur le test d'un jeu : ``{référence: métriques}``."""
    path = resolve_dataset(dataset)
    train_split = load_split(path, "train").subset(limit)
    test_split = load_split(path, "test").subset(limit)
    train_set = PointCloudDataset(train_split, num_points, augment=False, seed=seed)
    test_set = PointCloudDataset(test_split, num_points, augment=False, seed=seed)
    test_samples = [test_set[i] for i in range(len(test_set))]
    truth = [labels.numpy() for _, labels in test_samples]
    predictions = {
        "majorite": majority_predictions(train_split.labels, test_samples),
        "maison-proche": nearest_house_predictions(train_set, test_samples),
    }
    return {
        name: {
            "model": name,
            "dataset": path.stem,
            "split": "test",
            "clouds": len(test_split),
            "num_points": num_points,
            "seed": seed,
            **summarize_clouds(truth, preds, test_split.class_names, test_split.names),
        }
        for name, preds in predictions.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m maison3d.baselines", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--dataset", nargs="+", default=sorted(DATASETS, reverse=True))
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0, help="graine du tirage des points")
    parser.add_argument("--limit", type=int, default=None, help="nuages par split (test rapide)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    for dataset in args.dataset:
        for name, metrics in run(dataset, args.num_points, args.seed, args.limit).items():
            out = args.out / f"{metrics['dataset']}-{name}"
            out.mkdir(parents=True, exist_ok=True)
            text = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
            (out / "metrics.json").write_text(text, encoding="utf-8")
            print(
                f"{metrics['dataset']} / {name} : précision {metrics['accuracy']:.3f}, "
                f"mIoU {metrics['mean_iou']:.3f}"
            )


if __name__ == "__main__":
    main()
