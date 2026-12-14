"""Tableau Markdown des évaluations : ``runs/*/eval-test/metrics.json``.

Usage ::

    python scripts/results_table.py runs
"""

import argparse
import json
from pathlib import Path


def load_metrics(root, split):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(root).glob(f"*/eval-{split}/metrics.json"))
    ]


def table(metrics):
    lines = [
        "| Jeu | Modèle | Nuages | Précision | mIoU | IoU par classe |",
        "|---|---|---|---|---|---|",
    ]
    for m in metrics:
        dataset = Path(m["dataset"]).stem
        iou = ", ".join(
            f"{name} {value:.2f}" if value is not None else f"{name} —"
            for name, value in m["iou"].items()
        )
        lines.append(
            f"| {dataset} | {m['model']} | {m['clouds']} | {m['accuracy']:.1%} "
            f"| {m['mean_iou']:.3f} | {iou} |"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--split", default="test")
    args = parser.parse_args(argv)
    metrics = load_metrics(args.root, args.split)
    if not metrics:
        raise SystemExit(f"Aucun {args.root}/*/eval-{args.split}/metrics.json")
    print(table(metrics))


if __name__ == "__main__":
    main()
