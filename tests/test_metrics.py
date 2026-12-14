import math

import numpy as np
import pytest

from maison3d.metrics import accuracy, confusion_matrix, per_class_iou, summarize


def test_confusion_matrix_counts_rows_as_truth():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    cm = confusion_matrix(y_true, y_pred, 3)
    expected = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]])
    np.testing.assert_array_equal(cm, expected)


def test_confusion_matrix_rejects_mismatched_sizes():
    with pytest.raises(ValueError):
        confusion_matrix([0, 1], [0], 2)


def test_iou_and_accuracy_known_values():
    cm = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 1]])
    # classe 0 : TP 1, FP 1, FN 1 -> 1/3 ; classe 1 : 2/3 ; classe 2 : 1/2
    np.testing.assert_allclose(per_class_iou(cm), [1 / 3, 2 / 3, 1 / 2])
    assert accuracy(cm) == pytest.approx(4 / 6)


def test_absent_class_is_ignored_in_mean_iou():
    cm = confusion_matrix([0, 0, 1], [0, 0, 1], 3)  # classe 2 absente partout
    iou = per_class_iou(cm)
    assert math.isnan(iou[2])
    summary = summarize(cm, ["mur", "porte", "fenêtre"])
    assert summary["mean_iou"] == pytest.approx(1.0)
    assert summary["iou"]["fenêtre"] is None
    assert summary["support"] == {"mur": 2, "porte": 1, "fenêtre": 0}
