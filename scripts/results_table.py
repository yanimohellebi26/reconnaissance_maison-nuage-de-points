"""Tableau Markdown des résultats versionnés : ``results/*/metrics.json``.

Usage ::

    python scripts/results_table.py                      # affiche le tableau
    python scripts/results_table.py --write README.md    # le remplace dans le README

Les exécutions d'un même modèle avec des graines différentes sont réunies sur une
ligne : moyenne ± écart-type (d'échantillon, n - 1).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

START, END = "<!-- RESULTATS:DEBUT -->", "<!-- RESULTATS:FIN -->"
DATASETS = ["simple", "complexe"]
METHODS = {
    "majorite": "Classe majoritaire (référence)",
    "maison-proche": "Maison la plus proche (référence)",
    "pointnet": "PointNet",
    "pointnet2": "PointNet++",
}


def load_metrics(root):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(root).glob("*/metrics.json"))
    ]


def spread(values, digits=3, percent=False):
    """``moyenne ± écart-type``, ou la valeur seule s'il n'y en a qu'une."""
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    scale, unit = (100, " %") if percent else (1, "")
    text = f"{mean(values) * scale:.{digits}f}"
    if len(values) > 1:
        text += f" ± {stdev(values) * scale:.{digits}f}"
    return text.replace(".", ",") + unit


def group_runs(metrics):
    """``{(jeu, modèle): [métriques]}`` ; refuse des exécutions non comparables."""
    groups = defaultdict(list)
    for m in metrics:
        groups[Path(m["dataset"]).stem, m["model"]].append(m)
    for key, runs in groups.items():
        seeds = [m.get("train_seed") for m in runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{key} : graine d'entraînement en double ({seeds})")
        if len({(m.get("epochs"), m["clouds"], m["num_points"], m["seed"]) for m in runs}) > 1:
            raise ValueError(f"{key} : exécutions faites avec des réglages différents")
    return groups


def table(metrics):
    lines = [
        "| Jeu | Méthode | Graines | Précision | mIoU | IoU par classe |",
        "|---|---|---|---|---|---|",
    ]
    methods = list(METHODS)
    groups = group_runs(metrics)
    order = sorted(groups, key=lambda k: (DATASETS.index(k[0]), methods.index(k[1])))
    for dataset, model in order:
        runs = groups[dataset, model]
        seeds = len(runs) if runs[0].get("train_seed") is not None else "—"
        iou = "<br>".join(
            f"{name} {spread([m['iou'][name] for m in runs])}" for name in runs[0]["iou"]
        )
        lines.append(
            f"| `{dataset}` | {METHODS[model]} | {seeds} "
            f"| {spread([m['accuracy'] for m in runs], 1, percent=True)} "
            f"| {spread([m['mean_iou'] for m in runs])} | {iou} |"
        )
    return "\n".join(lines)


def replace_block(text, content):
    """Remplace ce qui se trouve entre les deux marqueurs."""
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"Marqueurs {START} et {END} attendus une fois chacun")
    before, rest = text.split(START)
    return f"{before}{START}\n{content}\n{END}{rest.split(END)[1]}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--write", type=Path, metavar="README", help="fichier à mettre à jour")
    args = parser.parse_args(argv)
    metrics = load_metrics(args.root)
    if not metrics:
        raise SystemExit(f"Aucun {args.root}/*/metrics.json")
    content = table(metrics)
    print(content)
    if args.write:
        text = args.write.read_text(encoding="utf-8")
        args.write.write_text(replace_block(text, content), encoding="utf-8")


if __name__ == "__main__":
    main()
