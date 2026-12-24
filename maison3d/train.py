"""Entraîne PointNet ou PointNet++ sur un jeu compact (``simple`` ou ``complexe``).

Exemples ::

    python -m maison3d.train --dataset simple --model pointnet2
    python -m maison3d.train --dataset complexe --model pointnet --epochs 150 --class-weights

Sorties dans ``--out`` (par défaut ``runs/<jeu>-<modèle>``) : ``best.pt`` (meilleure
mIoU de validation), ``history.json``, ``history.png`` et ``config.json``.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from maison3d.data import (
    DATASETS,
    PointCloudDataset,
    class_weights,
    load_split,
    resolve_dataset,
)
from maison3d.engine import evaluate_loader, save_checkpoint, select_device, set_seed
from maison3d.metrics import summarize
from maison3d.models import MODELS, build_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m maison3d.train", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--dataset", default="simple", help="simple, complexe ou chemin d'un .npz")
    parser.add_argument("--model", default="pointnet2", choices=sorted(MODELS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-points", type=int, default=2048, help="points par nuage")
    parser.add_argument("--class-weights", action="store_true", help="perte pondérée par classe")
    parser.add_argument("--no-augment", action="store_true", help="sans rotation / bruit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1…")
    parser.add_argument("--workers", type=int, default=0, help="processus de chargement")
    parser.add_argument("--limit", type=int, default=None, help="nuages par split (test rapide)")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def train(args):
    set_seed(args.seed)
    device = select_device(args.device)
    data_path = resolve_dataset(args.dataset)
    train_split = load_split(data_path, "train").subset(args.limit)
    val_split = load_split(data_path, "val").subset(args.limit)
    class_names = train_split.class_names
    num_classes = len(class_names)
    known = args.dataset in DATASETS
    dataset_name = args.dataset if known else data_path.stem
    # Ce que l'évaluation devra relire : le nom court, ou le chemin absolu d'un autre fichier.
    dataset_ref = args.dataset if known else str(data_path.resolve())
    out = args.out or Path("runs") / f"{dataset_name}-{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    train_set = PointCloudDataset(
        train_split, args.num_points, augment=not args.no_augment, seed=args.seed
    )
    val_set = PointCloudDataset(val_split, args.num_points, augment=False, seed=args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        generator=generator,
        # la normalisation par lot refuse un dernier lot d'une seule maison
        drop_last=len(train_set) % args.batch_size == 1,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers)

    model = build_model(args.model, num_classes).to(device)
    weights = class_weights(train_split).to(device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    config = {
        "model": args.model,
        "dataset": dataset_ref,
        "class_names": class_names,
        "num_points": args.num_points,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "class_weights": bool(args.class_weights),
        "augment": not args.no_augment,
        "seed": args.seed,
        "train_clouds": len(train_split),
        "val_clouds": len(val_split),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"{args.model} sur {dataset_name} ({num_classes} classes : {', '.join(class_names)})")
    print(f"{len(train_split)} nuages d'entraînement, {len(val_split)} de validation, {device}")

    history, best_miou = [], -1.0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for points, labels in train_loader:
            points, labels = points.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(points)
            loss = criterion(logits.reshape(-1, num_classes), labels.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        cm, val_loss = evaluate_loader(model, val_loader, device, num_classes, criterion)
        summary = summarize(cm, class_names)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_loss": val_loss,
            "val_accuracy": summary["accuracy"],
            "val_mean_iou": summary["mean_iou"],
            "seconds": round(time.perf_counter() - start, 2),
        }
        history.append(record)
        improved = summary["mean_iou"] > best_miou
        if improved:
            best_miou = summary["mean_iou"]
            save_checkpoint(out / "best.pt", model, {**config, "best_epoch": epoch})
        print(
            f"[{epoch:3d}/{args.epochs}] perte {record['train_loss']:.4f} | "
            f"val : précision {record['val_accuracy']:.3f}, mIoU {record['val_mean_iou']:.3f}"
            + (" *" if improved else "")
        )
        (out / "history.json").write_text(json.dumps(history, indent=2))

    from maison3d.viz import save_history  # import tardif : matplotlib seulement à la fin

    save_history(history, out / "history.png")
    print(f"Meilleure mIoU de validation : {best_miou:.3f} -> {out / 'best.pt'}")
    return out


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
