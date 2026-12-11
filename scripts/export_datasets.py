"""Convertit les sorties des scripts Blender en fichiers compacts ``data/*.npz``.

Sources (produites localement par Blender, non versionnées) :

- ``simple`` : ``simple/data/pointclouds3features_npz/{train,val,test}/*.npz``
  (sortie de ``simple/generation/convert_to_pointcloud3features.py``) —
  3 classes : mur, porte, fenêtre ;
- ``complexe`` : ``complexe/data/dataset_4classes_150/{train,val,test}/<split>_data.pkl``
  (sortie de ``complexe/preparation_données/pointnet_data_preparation.py``) —
  4 classes : mur, toit, porte, fenêtre.

Les fichiers produits (``data/simple.npz``, ``data/complexe.npz``) sont versionnés :
ils suffisent pour entraîner et évaluer sans Blender.

Usage ::

    python scripts/export_datasets.py            # les deux jeux
    python scripts/export_datasets.py simple     # un seul
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from maison3d.data import DATASETS, SPLITS, save_compact  # noqa: E402

SIMPLE_SOURCE = REPO_ROOT / "simple" / "data" / "pointclouds3features_npz"
SIMPLE_CLASSES = ["mur", "porte", "fenêtre"]

COMPLEXE_SOURCE = REPO_ROOT / "complexe" / "data" / "dataset_4classes_150"
COMPLEXE_CLASSES = ["mur", "toit", "porte", "fenêtre"]


def read_simple(source):
    """Un ``.npz`` par maison, clés ``points`` et ``labels`` (les autres clés sont ignorées)."""
    splits = {}
    for split in SPLITS:
        samples = []
        for path in sorted((source / split).glob("*.npz")):
            # Seules les clés numériques sont lues : pas besoin de ``allow_pickle``.
            with np.load(path, allow_pickle=False) as archive:
                samples.append((path.stem, archive["points"], archive["labels"]))
        splits[split] = samples
    return splits


def read_complexe(source):
    """Une liste de dictionnaires (``points``, ``labels``, ``filename``) par split.

    Les ``.pkl`` sont produits localement par ``pointnet_data_preparation.py`` :
    ne lancer ce script que sur des fichiers dont on connaît l'origine.
    """
    splits = {}
    for split in SPLITS:
        with open(source / split / f"{split}_data.pkl", "rb") as handle:
            records = pickle.load(handle)  # noqa: S301 — fichiers locaux, voir ci-dessus
        samples = [
            (Path(r["filename"]).stem, np.asarray(r["points"]), np.asarray(r["labels"]))
            for r in records
        ]
        splits[split] = sorted(samples, key=lambda sample: sample[0])
    return splits


EXPORTERS = {
    "simple": (read_simple, SIMPLE_SOURCE, SIMPLE_CLASSES),
    "complexe": (read_complexe, COMPLEXE_SOURCE, COMPLEXE_CLASSES),
}


def export(name):
    reader, source, class_names = EXPORTERS[name]
    if not source.exists():
        raise SystemExit(f"Source introuvable pour {name!r} : {source}")
    splits = reader(source)
    out = DATASETS[name]
    save_compact(out, class_names, splits)
    sizes = ", ".join(f"{split} {len(splits[split])}" for split in SPLITS)
    print(
        f"{name}: {out.relative_to(REPO_ROOT)} ({sizes} nuages, {out.stat().st_size / 1e6:.1f} Mo)"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "names", nargs="*", help=f"jeux à exporter ({', '.join(EXPORTERS)} par défaut)"
    )
    args = parser.parse_args(argv)
    unknown = set(args.names) - set(EXPORTERS)
    if unknown:
        parser.error(f"jeu inconnu : {', '.join(sorted(unknown))} (choix : {', '.join(EXPORTERS)})")
    for name in args.names or EXPORTERS:
        export(name)


if __name__ == "__main__":
    main()
