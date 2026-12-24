"""Données de la démo : prédictions déjà calculées, relues par demo/index.html.

Usage ::

    python scripts/export_demo.py   # écrit demo/maisons.json et demo/maisons.bin

Règle de choix, fixée sans regarder les scores : les deux premières maisons de test de
chaque type par ordre alphabétique, avec les réseaux de la graine 0. Aucun calcul de
modèle ici : tout vient de results/.

maisons.bin contient, maison après maison : les points (int16, x y z, divisés par
32767), puis la vérité, les classes de PointNet++ et celles de PointNet (uint8).
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DEMO = ROOT / "demo"
TYPES = ["farmhouse", "palazzo", "townhouse", "villa"]
MODELS = ["pointnet2", "pointnet"]
PER_TYPE = 2


def choose(names):
    """Indices des ``PER_TYPE`` premières maisons de chaque type, par ordre alphabétique."""
    ordered = sorted(range(len(names)), key=lambda i: names[i])
    return [i for t in TYPES for i in [j for j in ordered if names[j].endswith(t)][:PER_TYPE]]


def scores(cloud):
    return {"accuracy": cloud["accuracy"], "mean_iou": cloud["mean_iou"], "iou": cloud["iou"]}


def build():
    runs = {m: np.load(RESULTS / f"complexe-{m}-graine0/predictions.npz") for m in MODELS}
    metrics = {
        m: json.loads((RESULTS / f"complexe-{m}-graine0/metrics.json").read_text(encoding="utf-8"))
        for m in MODELS
    }
    first = runs[MODELS[0]]
    names = [str(n) for n in first["names"]]
    for run in runs.values():
        if not np.array_equal(run["points"], first["points"]):
            raise ValueError("Les deux modèles n'ont pas été évalués sur les mêmes points.")

    houses, chunks = [], []
    for i in choose(names):
        per_model = {}
        for m in MODELS:
            cloud = metrics[m]["per_cloud"][i]
            if cloud["name"] != names[i]:
                raise ValueError(f"{names[i]} : metrics.json et predictions.npz ne concordent pas.")
            per_model[m] = scores(cloud)
        _, number, kind = names[i].removeprefix("italian_").split("_")
        houses.append({"name": names[i], "number": number, "type": kind, "models": per_model})
        points = np.round(np.clip(first["points"][i].astype(np.float64), -1, 1) * 32767)
        chunks.append(points.astype("<i2").tobytes())
        chunks += [first["labels"][i].tobytes()]
        chunks += [runs[m]["predictions"][i].tobytes() for m in MODELS]
    data = {
        "classes": [str(c) for c in first["class_names"]],
        "points": int(first["points"].shape[1]),
        "models": MODELS,
        "test": {m: scores(metrics[m]) for m in MODELS},
        "houses": houses,
    }
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n", b"".join(chunks)


def main():
    text, binary = build()
    (DEMO / "maisons.json").write_text(text, encoding="utf-8")
    (DEMO / "maisons.bin").write_bytes(binary)
    print(f"{text.count('number')} maisons, {len(binary) / 1e3:.0f} Ko")


if __name__ == "__main__":
    main()
