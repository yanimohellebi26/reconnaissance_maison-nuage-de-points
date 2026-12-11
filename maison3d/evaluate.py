"""Évalue un modèle entraîné sur un split (``test`` par défaut) et produit les figures.

Exemple ::

    python -m maison3d.evaluate --checkpoint runs/simple-pointnet2/best.pt --split test

Sorties dans ``--out`` (par défaut ``<dossier du checkpoint>/eval-<split>``) :
``metrics.json`` (précision, mIoU, IoU par classe, matrice de confusion),
``confusion.png``, ``sample_*.png`` (vérité / prédiction / erreurs) et, avec
``--gif``, ``prediction.gif``.

Chaque nuage est ramené à ``num_points`` points tirés avec une graine fixe :
deux évaluations du même checkpoint donnent les mêmes chiffres.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from maison3d.data import PointCloudDataset, load_split, resolve_dataset
from maison3d.engine import evaluate_loader, load_checkpoint, select_device
from maison3d.metrics import summarize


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
    loader = DataLoader(data, batch_size=args.batch_size)
    cm, _ = evaluate_loader(model, loader, device, len(class_names))
    metrics = {
        "checkpoint": str(args.checkpoint),
        "model": config["model"],
        "dataset": dataset,
        "split": args.split,
        "clouds": len(split),
        "num_points": config["num_points"],
        "seed": args.seed,
        **summarize(cm, class_names),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    viz.save_confusion(cm, class_names, out / "confusion.png")

    with torch.no_grad():
        for i in range(min(args.figures, len(data))):
            points, labels = data[i]
            pred = model(points.unsqueeze(0).to(device)).argmax(-1).squeeze(0).cpu().numpy()
            points, labels = points.numpy(), labels.numpy()
            viz.save_comparison(
                points, labels, pred, class_names, out / f"sample_{i:03d}.png", title=split.names[i]
            )
            if args.gif and i == 0:
                viz.save_rotating_gif(
                    points,
                    [labels, pred],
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
