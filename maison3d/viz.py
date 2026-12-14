"""Figures : nuages colorés par classe, comparaison vérité / prédiction, confusion.

La couleur suit la classe (même couleur pour « fenêtre » dans les deux jeux) :
les murs, majoritaires, restent en gris neutre ; les éléments à repérer prennent
les trois teintes d'une palette vérifiée pour les daltonismes courants.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

CLASS_COLORS = {
    "mur": "#a0a0a0",
    "fenêtre": "#257de0",
    "porte": "#f47230",
    "toit": "#00b894",
}
FALLBACK_COLORS = ["#6a4ce2", "#ee7fac", "#008a17", "#f2a600"]
CORRECT_COLOR = "#c8c8c8"
ERROR_COLOR = "#d03b3b"
INK = "#191919"
INK_SECONDARY = "#666666"


def class_colors(class_names):
    """Couleur de chaque classe, dans l'ordre des labels."""
    fallback = iter(FALLBACK_COLORS)
    return [CLASS_COLORS.get(name) or next(fallback) for name in class_names]


def style_3d(ax, points, title):
    ax.set_title(title, color=INK, fontsize=11)
    ax.set_axis_off()
    # Même échelle sur les trois axes : la maison n'est pas déformée.
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    radius = (points.max(axis=0) - points.min(axis=0)).max() / 2
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center, strict=True):
        setter(c - radius, c + radius)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)


def scatter_classes(ax, points, labels, class_names, size=3.0):
    """Nuage coloré par classe ; les murs sont dessinés en premier (en arrière-plan)."""
    colors = class_colors(class_names)
    for label in range(len(class_names)):
        mask = labels == label
        if not mask.any():
            continue
        alpha = 0.5 if class_names[label] == "mur" else 0.9
        ax.scatter(
            *points[mask].T,
            s=size,
            c=colors[label],
            alpha=alpha,
            linewidths=0,
            label=class_names[label],
            depthshade=False,
        )


def _legend(fig, class_names, extra=()):
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=color, label=name)
        for name, color in zip(class_names, class_colors(class_names), strict=True)
    ]
    handles += [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=color, label=name)
        for name, color in extra
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        labelcolor=INK_SECONDARY,
    )


def save_cloud(points, labels, class_names, path, title=""):
    """Un nuage coloré par classe (PNG)."""
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    scatter_classes(ax, points, labels, class_names)
    style_3d(ax, points, title)
    _legend(fig, class_names)
    save_figure(fig, path)


def save_comparison(points, truth, pred, class_names, path, title=""):
    """Trois vues côte à côte : vérité terrain, prédiction, erreurs."""
    fig = plt.figure(figsize=(13, 4.8))
    panels = [("Vérité terrain", truth), ("Prédiction", pred)]
    for i, (name, labels) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        scatter_classes(ax, points, labels, class_names)
        style_3d(ax, points, name)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    wrong = truth != pred
    ax.scatter(*points[~wrong].T, s=3, c=CORRECT_COLOR, alpha=0.4, linewidths=0, depthshade=False)
    ax.scatter(*points[wrong].T, s=4, c=ERROR_COLOR, alpha=0.9, linewidths=0, depthshade=False)
    style_3d(ax, points, f"Erreurs ({wrong.mean():.1%} des points)")
    if title:
        fig.suptitle(title, color=INK)
    _legend(fig, class_names, extra=[("bien classé", CORRECT_COLOR), ("erreur", ERROR_COLOR)])
    save_figure(fig, path)


def save_confusion(cm, class_names, path, title="Matrice de confusion (normalisée par ligne)"):
    """Matrice de confusion normalisée par ligne (rappel), effectifs en petit."""
    cm = np.asarray(cm, dtype=np.float64)
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.3 * n + 2, 1.1 * n + 1.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ink = "white" if norm[i, j] > 0.6 else INK
            ax.text(
                j,
                i,
                f"{norm[i, j]:.0%}\n({int(cm[i, j])})",
                ha="center",
                va="center",
                color=ink,
                fontsize=9,
            )
    ax.set_xticks(range(n), class_names)
    ax.set_yticks(range(n), class_names)
    ax.set_xlabel("classe prédite", color=INK_SECONDARY)
    ax.set_ylabel("classe réelle", color=INK_SECONDARY)
    ax.set_title(title, color=INK, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, path)


def save_history(history, path):
    """Courbes d'apprentissage : perte d'entraînement, précision et mIoU de validation."""
    epochs = [h["epoch"] for h in history]
    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax_loss.plot(epochs, [h["train_loss"] for h in history], color="#257de0", linewidth=2)
    ax_loss.set_title("Perte d'entraînement", color=INK, fontsize=11)
    ax_val.plot(
        epochs,
        [h["val_accuracy"] for h in history],
        color="#257de0",
        linewidth=2,
        label="précision",
    )
    ax_val.plot(
        epochs, [h["val_mean_iou"] for h in history], color="#f47230", linewidth=2, label="mIoU"
    )
    ax_val.set_ylim(0, 1)
    ax_val.set_title("Validation", color=INK, fontsize=11)
    ax_val.legend(frameon=False)
    for ax in (ax_loss, ax_val):
        ax.set_xlabel("époque", color=INK_SECONDARY)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    save_figure(fig, path)


def save_rotating_gif(points, label_sets, class_names, path, titles=None, frames=36, fps=12):
    """GIF d'un ou plusieurs nuages tournant autour de l'axe vertical.

    ``label_sets`` : liste de vecteurs de labels (une vue par vecteur, côte à côte).
    """
    n_views = len(label_sets)
    titles = titles or [""] * n_views
    fig = plt.figure(figsize=(4 * n_views, 4.3))
    axes = []
    for i, (labels, title) in enumerate(zip(label_sets, titles, strict=True), start=1):
        ax = fig.add_subplot(1, n_views, i, projection="3d")
        scatter_classes(ax, points, labels, class_names, size=4)
        style_3d(ax, points, title)
        axes.append(ax)
    _legend(fig, class_names)
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.08, wspace=0)

    def update(frame):
        for ax in axes:
            ax.view_init(elev=22, azim=frame * 360 / frames)
        return axes

    animation = FuncAnimation(fig, update, frames=frames, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
