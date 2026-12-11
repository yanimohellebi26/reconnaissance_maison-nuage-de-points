import numpy as np
import pytest

torch = pytest.importorskip("torch")

from maison3d.data import (  # noqa: E402
    DATASETS,
    PointCloudDataset,
    augment,
    class_weights,
    load_split,
    normalize_unit_sphere,
    save_compact,
)


def make_samples(rng, sizes, num_classes=3):
    return [
        (f"maison_{i}", rng.normal(size=(n, 3)) * 5 + 10, rng.integers(0, num_classes, n))
        for i, n in enumerate(sizes)
    ]


def test_compact_format_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    splits = {"train": make_samples(rng, [50, 70]), "val": make_samples(rng, [30]), "test": []}
    path = tmp_path / "jeu.npz"
    save_compact(path, ["mur", "porte", "fenêtre"], splits)

    train = load_split(path, "train")
    assert train.class_names == ["mur", "porte", "fenêtre"]
    assert train.names == ["maison_0", "maison_1"]
    for (_, points, labels), got_points, got_labels in zip(
        splits["train"], train.points, train.labels, strict=True
    ):
        np.testing.assert_allclose(got_points, points.astype(np.float32))
        np.testing.assert_array_equal(got_labels, labels)
    assert len(load_split(path, "test")) == 0


def test_compact_format_rejects_out_of_range_labels(tmp_path):
    samples = [("x", np.zeros((3, 3)), np.array([0, 1, 5]))]
    with pytest.raises(ValueError):
        save_compact(tmp_path / "x.npz", ["a", "b"], {"train": samples})


def test_missing_dataset_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        load_split(tmp_path / "absent.npz", "train")


def test_normalize_unit_sphere():
    points = np.random.default_rng(1).normal(size=(200, 3)) * 7 + 3
    out = normalize_unit_sphere(points)
    np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-5)
    assert np.linalg.norm(out, axis=1).max() == pytest.approx(1.0, abs=1e-5)


def test_dataset_resamples_and_is_deterministic_without_augmentation(tmp_path):
    rng = np.random.default_rng(2)
    path = tmp_path / "jeu.npz"
    save_compact(path, ["mur", "porte", "fenêtre"], {"train": make_samples(rng, [40, 500])})
    split = load_split(path, "train")
    data = PointCloudDataset(split, num_points=128, augment=False, seed=3)
    for idx in range(len(data)):  # 40 points -> tirage avec remise ; 500 -> sans
        points, labels = data[idx]
        assert points.shape == (128, 3) and labels.shape == (128,)
        assert points.dtype == torch.float32 and labels.dtype == torch.int64
        again_points, again_labels = data[idx]
        assert torch.equal(points, again_points) and torch.equal(labels, again_labels)


def test_augmentation_keeps_points_aligned_with_labels():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(64, 3)).astype(np.float32)
    out = augment(points, rng)
    assert out.shape == points.shape
    # Rotation autour de z + échelle : la hauteur relative de chaque point est conservée
    # à l'échelle et au bruit près, ce qui ne serait pas le cas si l'ordre changeait.
    corr = np.corrcoef(points[:, 2], out[:, 2])[0, 1]
    assert corr > 0.99


def test_class_weights_favour_rare_classes(tmp_path):
    labels = np.array([0] * 80 + [1] * 15 + [2] * 5)
    path = tmp_path / "jeu.npz"
    save_compact(path, ["mur", "porte", "fenêtre"], {"train": [("m", np.zeros((100, 3)), labels)]})
    weights = class_weights(load_split(path, "train"))
    assert weights[0] < weights[1] < weights[2]
    assert weights.mean().item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("name", "class_names"),
    [("simple", ["mur", "porte", "fenêtre"]), ("complexe", ["mur", "toit", "porte", "fenêtre"])],
)
def test_versioned_datasets(name, class_names):
    """Les jeux versionnés dans data/ gardent leur contenu (non-régression)."""
    path = DATASETS[name]
    if not path.exists():
        pytest.skip(f"{path} absent")
    sizes = {"simple": (70, 15, 15), "complexe": (129, 27, 29)}[name]
    for split, expected in zip(("train", "val", "test"), sizes, strict=True):
        data = load_split(path, split)
        assert data.class_names == class_names
        assert len(data) == expected
        all_labels = np.concatenate(data.labels)
        assert set(np.unique(all_labels)) == set(range(len(class_names)))
        for points, labels in zip(data.points, data.labels, strict=True):
            assert points.shape[1] == 3 and len(points) == len(labels)
    names = [set(load_split(path, s).names) for s in ("train", "val", "test")]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
