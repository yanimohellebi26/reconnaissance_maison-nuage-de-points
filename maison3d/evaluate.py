"""Évalue un modèle entraîné sur un split (``test`` par défaut) et produit les figures.

Exemple ::

    python -m maison3d.evaluate --checkpoint runs/simple-pointnet2/best.pt --split test

Sorties dans ``--out`` (par défaut ``<dossier du checkpoint>/eval-<split>``) :
``metrics.json`` (précision, mIoU, IoU par classe, matrice de confusion, détail
par nuage), ``predictions.npz`` (points, labels et prédictions de chaque nuage),
``confusion.png``, ``sample_*.png`` (vérité / prédiction / erreurs) et, avec
``--gif``, ``prediction.gif``.

Chaque nuage est ramené à ``num_points`` points tirés avec une graine fixe :
deux évaluations du même checkpoint donnent les mêmes chiffres.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from maison3d.data import PointCloudDataset, load_split, resolve_dataset
from maison3d.engine import load_checkpoint, select_device
from maison3d.metrics import summarize_clouds


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m maison3d.evaluate", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", default=None, help="par défaut : celui de l'entraînement")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="graine du tirage des points")
    parser.add_argument("--figures", type=int, default=3, help="nuages à dessiner")
    parser.add_argument("--gif", action="store_true", help="GIF tournant du premier nuage")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None, help="nuages évalués (test rapide)")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


@torch.no_grad()
def predict_split(model, data, device, batch_size):
    """Points, labels et prédictions de tous les nuages : tableaux ``(nuages, points[, 3])``."""
    batches = []
    for points, labels in DataLoader(data, batch_size=batch_size):
        preds = model(points.to(device)).argmax(dim=-1).cpu()
        batches.append((points.numpy(), labels.numpy(), preds.numpy()))
    return tuple(np.concatenate(arrays) for arrays in zip(*batches, strict=True))


def evaluate(args):
    from maison3d import viz  # matplotlib n'est chargé que pour l'évaluation

    device = select_device(args.device)
    model, config = load_checkpoint(args.checkpoint, device)
    dataset = args.dataset or config["dataset"]
    split = load_split(resolve_dataset(dataset), args.split).subset(args.limit)
    class_names = config["class_names"]
    if split.class_names != class_names:
        raise SystemExit(f"Classes différentes : modèle {class_names}, données {split.class_names}")
    out = args.out or args.checkpoint.parent / f"eval-{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    data = PointCloudDataset(split, config["num_points"], augment=False, seed=args.seed)
    points, labels, preds = predict_split(model, data, device, args.batch_size)
    metrics = {
        "checkpoint": str(args.checkpoint),
        "model": config["model"],
        "dataset": dataset,
        "split": args.split,
        "clouds": len(split),
        "num_points": config["num_points"],
        "seed": args.seed,
        "train_seed": config.get("seed"),
        "epochs": config.get("epochs"),
        "best_epoch": config.get("best_epoch"),
        **summarize_clouds(labels, preds, class_names, split.names),
    }
    text = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    (out / "metrics.json").write_text(text, encoding="utf-8")
    np.savez_compressed(
        out / "predictions.npz",
        class_names=np.array(class_names, dtype=str),
        names=np.array(split.names, dtype=str),
        points=points.astype(np.float16),  # pour l'affichage : trois décimales suffisent
        labels=labels.astype(np.uint8),
        predictions=preds.astype(np.uint8),
    )
    viz.save_confusion(np.asarray(metrics["confusion_matrix"]), class_names, out / "confusion.png")
    for i in range(min(args.figures, len(split))):
        path = out / f"sample_{i:03d}.png"
        viz.save_comparison(points[i], labels[i], preds[i], class_names, path, title=split.names[i])
    if args.gif:
        viz.save_rotating_gif(
            points[0],
            [labels[0], preds[0]],
            class_names,
            out / "prediction.gif",
            titles=["Vérité terrain", "Prédiction"],
        )

    iou = ", ".join(
        f"{name} {value:.3f}" if value is not None else f"{name} —"
        for name, value in metrics["iou"].items()
    )
    print(f"{config['model']} / {dataset} / {args.split} ({len(split)} nuages)")
    print(f"précision {metrics['accuracy']:.3f} | mIoU {metrics['mean_iou']:.3f} | IoU : {iou}")
    print(f"Résultats : {out}")
    return metrics


def main(argv=None):
    evaluate(parse_args(argv))


if __name__ == "__main__":
    main()
