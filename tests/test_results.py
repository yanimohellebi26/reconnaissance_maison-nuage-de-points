"""Références sans apprentissage et tableau de résultats du README."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from maison3d.metrics import summarize_clouds

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("results_table", ROOT / "scripts/results_table.py")
results_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results_table)


def fake_run(seed, accuracy, **extra):
    return {
        "dataset": "simple", "model": "pointnet", "clouds": 15, "num_points": 2048, "seed": 0,
        "train_seed": seed, "epochs": 100, "accuracy": accuracy, "mean_iou": 0.5,
        "iou": {"mur": 0.5}, **extra,
    }  # fmt: skip


def test_summarize_clouds_pools_points_and_keeps_each_cloud():
    truth, preds = [[0, 0, 1], [1]], [[0, 1, 1], [0]]
    summary = summarize_clouds(truth, preds, ["mur", "porte"], ["a", "b"])
    assert summary["accuracy"] == pytest.approx(2 / 4)
    assert [c["name"] for c in summary["per_cloud"]] == ["a", "b"]
    assert [c["accuracy"] for c in summary["per_cloud"]] == pytest.approx([2 / 3, 0])


def test_baselines_on_known_clouds():
    torch = pytest.importorskip("torch")
    from maison3d.baselines import majority_predictions, nearest_house_predictions

    rng = np.random.default_rng(0)

    def cloud(offset, labels):
        points = torch.tensor(rng.normal(size=(30, 3)) + offset, dtype=torch.float32)
        return points, torch.tensor(labels)

    near, far = cloud(0, rng.integers(0, 2, 30)), cloud(50, rng.integers(0, 2, 30))
    # La maison de test est une copie de « near » : ses labels doivent être retrouvés.
    (pred,) = nearest_house_predictions([far, near], [near])
    np.testing.assert_array_equal(pred, near[1].numpy())

    (pred,) = majority_predictions([np.array([0, 1, 1]), np.array([1, 0])], [near])
    assert set(pred) == {1} and len(pred) == 30


def test_table_gives_mean_and_sample_deviation_over_seeds():
    row = results_table.table([fake_run(0, 0.7), fake_run(1, 0.8), fake_run(2, 0.9)])
    assert "| `simple` | PointNet | 3 | 80,0 ± 10,0 % | 0,500 ± 0,000 | mur 0,500 ± 0,000 |" in row


@pytest.mark.parametrize("other", [fake_run(0, 0.8), fake_run(1, 0.8, epochs=1)])
def test_table_rejects_duplicate_seeds_and_mixed_settings(other):
    with pytest.raises(ValueError):
        results_table.table([fake_run(0, 0.7), other])


def test_readme_table_matches_versioned_results():
    """Les chiffres du README viennent des fichiers de results/, sans retouche."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    content = results_table.table(results_table.load_metrics(ROOT / "results"))
    assert results_table.replace_block(readme, content) == readme
