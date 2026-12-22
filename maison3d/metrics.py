"""Métriques de segmentation : matrice de confusion, précision globale, IoU."""

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes):
    """Matrice ``(C, C)`` : ligne = classe réelle, colonne = classe prédite."""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Tailles différentes : {y_true.shape} et {y_pred.shape}")
    flat = y_true * num_classes + y_pred
    counts = np.bincount(flat, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def per_class_iou(cm):
    """IoU par classe (``NaN`` si la classe n'apparaît ni dans la vérité ni dans la prédiction)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def accuracy(cm):
    """Proportion de points bien classés."""
    cm = np.asarray(cm)
    total = cm.sum()
    return float(np.trace(cm) / total) if total else float("nan")


def summarize(cm, class_names):
    """Dictionnaire sérialisable en JSON : précision, mIoU, IoU et effectif par classe."""
    iou = per_class_iou(cm)
    valid = ~np.isnan(iou)
    return {
        "accuracy": accuracy(cm),
        "mean_iou": float(iou[valid].mean()) if valid.any() else float("nan"),
        "iou": {
            name: (None if np.isnan(v) else float(v))
            for name, v in zip(class_names, iou, strict=True)
        },
        "support": {
            name: int(n) for name, n in zip(class_names, np.asarray(cm).sum(axis=1), strict=True)
        },
        "confusion_matrix": np.asarray(cm).astype(int).tolist(),
    }


def summarize_clouds(y_true, y_pred, class_names, names):
    """``summarize`` sur tous les nuages réunis, plus le détail de chacun (``per_cloud``)."""
    n = len(class_names)
    matrices = [confusion_matrix(t, p, n) for t, p in zip(y_true, y_pred, strict=True)]
    per_cloud = []
    for name, cm in zip(names, matrices, strict=True):
        summary = summarize(cm, class_names)
        per_cloud.append({"name": name, **{k: summary[k] for k in ("accuracy", "mean_iou", "iou")}})
    total = np.sum(matrices, axis=0) if matrices else np.zeros((n, n), dtype=np.int64)
    return {**summarize(total, class_names), "per_cloud": per_cloud}
