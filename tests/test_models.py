import pytest

torch = pytest.importorskip("torch")

from maison3d.models import MODELS, PointNet2Seg, build_model  # noqa: E402
from maison3d.models.pointnet2 import (  # noqa: E402
    ball_query,
    farthest_point_sample,
    square_distance,
)


@pytest.mark.parametrize(("name", "n_points"), [("pointnet", 200), ("pointnet2", 600)])
def test_forward_returns_one_logit_vector_per_point(name, n_points):
    torch.manual_seed(0)
    model = build_model(name, num_classes=4).eval()
    with torch.no_grad():
        out = model(torch.randn(2, n_points, 3))
    assert out.shape == (2, n_points, 4)
    assert torch.isfinite(out).all()


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="inconnu"):
        build_model("dgcnn", 3)
    assert set(MODELS) == {"pointnet", "pointnet2"}


def test_pointnet2_handles_clouds_smaller_than_its_centres():
    model = PointNet2Seg(num_classes=3).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 100, 3))  # 100 < 512 centres de la première couche
    assert out.shape == (1, 100, 3)


def test_eval_mode_is_deterministic_and_order_equivariant():
    """En évaluation, permuter les points permute les prédictions (pas de dépendance à l'ordre)."""
    torch.manual_seed(1)
    model = build_model("pointnet", 3).eval()
    points = torch.randn(1, 128, 3)
    perm = torch.randperm(128)
    with torch.no_grad():
        out = model(points)
        out_perm = model(points[:, perm])
    torch.testing.assert_close(out[:, perm], out_perm, rtol=1e-4, atol=1e-5)


def test_square_distance_matches_cdist():
    a, b = torch.randn(2, 30, 3), torch.randn(2, 20, 3)
    torch.testing.assert_close(square_distance(a, b), torch.cdist(a, b) ** 2, rtol=1e-4, atol=1e-4)


def test_farthest_point_sample_spreads_points():
    xyz = torch.tensor([[[0.0, 0, 0], [0.1, 0, 0], [10, 0, 0], [0, 10, 0], [0.2, 0, 0]]])
    idx = farthest_point_sample(xyz, 3)
    assert idx.shape == (1, 3)
    assert idx[0, 0].item() == 0  # premier point par convention
    assert set(idx[0].tolist()) == {0, 2, 3}  # les deux extrêmes, pas les voisins proches


def test_ball_query_returns_only_neighbours_within_radius():
    torch.manual_seed(2)
    xyz = torch.rand(1, 200, 3)
    centres = xyz[:, :10]
    radius, nsample = 0.2, 16
    idx = ball_query(radius, nsample, xyz, centres)
    assert idx.shape == (1, 10, nsample)
    dist = torch.cdist(centres, xyz)[0]  # (10, 200)
    for c in range(10):
        chosen = idx[0, c]
        assert (dist[c, chosen] <= radius + 1e-5).all()
        n_within = int((dist[c] <= radius).sum())
        assert len(set(chosen.tolist())) == min(n_within, nsample)
