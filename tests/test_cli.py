"""Bout en bout sur un petit jeu synthétique : entraînement, évaluation, inférence."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maison3d import evaluate, predict, train  # noqa: E402
from maison3d.data import save_compact  # noqa: E402


@pytest.fixture
def tiny_dataset(tmp_path):
    """Deux classes séparables : points du bas (label 0) et du haut (label 1)."""
    rng = np.random.default_rng(0)

    def cloud(name):
        points = rng.uniform(-1, 1, size=(80, 3))
        return name, points, (points[:, 2] > 0).astype(np.int64)

    splits = {s: [cloud(f"{s}_{i}") for i in range(3)] for s in ("train", "val", "test")}
    path = tmp_path / "mini.npz"
    save_compact(path, ["bas", "haut"], splits)
    return path


@pytest.mark.parametrize("model", ["pointnet", "pointnet2"])
def test_train_evaluate_predict(tmp_path, tiny_dataset, model):
    run = tmp_path / "run"
    train.main(
        [
            "--dataset", str(tiny_dataset), "--model", model, "--epochs", "2",
            "--num-points", "64", "--batch-size", "3", "--device", "cpu", "--out", str(run),
        ]
    )  # fmt: skip
    assert (run / "best.pt").exists()
    history = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert (run / "history.png").exists()

    metrics = evaluate.evaluate(
        evaluate.parse_args(
            ["--checkpoint", str(run / "best.pt"), "--figures", "1", "--device", "cpu"]
        )
    )
    assert metrics["clouds"] == 3
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert np.asarray(metrics["confusion_matrix"]).sum() == 3 * 64
    out_dir = run / "eval-test"
    assert (out_dir / "metrics.json").exists() and (out_dir / "confusion.png").exists()
    assert (out_dir / "sample_000.png").exists()

    # Inférence sur un nuage de taille quelconque : chaque point reçoit un label.
    points = np.random.default_rng(1).uniform(-1, 1, size=(150, 3))
    np.savetxt(tmp_path / "maison.xyz", points)
    predict.main(
        [
            "--checkpoint", str(run / "best.pt"), "--input", str(tmp_path / "maison.xyz"),
            "--out", str(tmp_path / "pred"), "--device", "cpu",
        ]
    )  # fmt: skip
    with np.load(tmp_path / "pred.npz") as result:
        assert result["labels"].shape == (150,)
        assert set(np.unique(result["labels"])) <= {0, 1}
        np.testing.assert_allclose(result["points"], points.astype(np.float32))
    assert (tmp_path / "pred.png").exists()


def test_checkpoint_round_trip_gives_identical_predictions(tmp_path):
    from maison3d.engine import load_checkpoint, save_checkpoint
    from maison3d.models import build_model

    torch.manual_seed(0)
    model = build_model("pointnet", 3).eval()
    config = {"model": "pointnet", "class_names": ["a", "b", "c"], "num_points": 32}
    save_checkpoint(tmp_path / "m.pt", model, config)
    loaded, loaded_config = load_checkpoint(tmp_path / "m.pt")
    assert loaded_config == config
    x = torch.randn(1, 32, 3)
    with torch.no_grad():
        torch.testing.assert_close(model(x), loaded(x))
