"""Figures du README : une maison de chaque jeu, colorée par classe (vérité terrain).

Usage ::

    python scripts/make_figures.py   # écrit docs/images/*.png et *.gif

Ce sont des données d'entrée étiquetées, pas des prédictions : aucun modèle n'est
utilisé ici.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402

from maison3d import viz  # noqa: E402
from maison3d.data import DATASETS, load_split, normalize_unit_sphere  # noqa: E402

OUT = REPO_ROOT / "docs" / "images"
# Maisons choisies pour être lisibles (toutes les classes visibles), dans le split de test.
EXAMPLES = {"simple": "realistic_house_044_U_shape", "complexe": "italian_house_023_palazzo"}


def example(name):
    split = load_split(DATASETS[name], "test")
    idx = split.names.index(EXAMPLES[name])
    return normalize_unit_sphere(split.points[idx]), split.labels[idx], split.class_names


def overview(path):
    fig = plt.figure(figsize=(10, 5))
    for i, name in enumerate(("simple", "complexe"), start=1):
        points, labels, class_names = example(name)
        ax = fig.add_subplot(1, 2, i, projection="3d")
        viz.scatter_classes(ax, points, labels, class_names, size=4)
        viz.style_3d(ax, points, f"Jeu « {name} » — {EXAMPLES[name]}")
        ax.view_init(elev=22, azim=-60)
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=c, label=n)
            for n, c in zip(class_names, viz.class_colors(class_names), strict=True)
        ]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08),
                  ncol=len(handles), frameon=False, labelcolor=viz.INK_SECONDARY)  # fmt: skip
    fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.05, wspace=0)
    viz.save_figure(fig, path)


def main():
    overview(OUT / "apercu_jeux.png")
    points, labels, class_names = example("complexe")
    viz.save_rotating_gif(
        points, [labels], class_names, OUT / "maison_complexe.gif",
        titles=[f"{EXAMPLES['complexe']} (vérité terrain)"], frames=40,
    )  # fmt: skip
    for path in sorted(OUT.iterdir()):
        print(f"{path.relative_to(REPO_ROOT)} ({path.stat().st_size / 1e3:.0f} Ko)")


if __name__ == "__main__":
    main()
