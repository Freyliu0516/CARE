import torch
from cross import expmap_origin, hyperbolic_distance


def test_distance_matches_independent_closed_form():
    generator = torch.Generator().manual_seed(3)
    a = expmap_origin(torch.randn(8, 5, generator=generator, dtype=torch.float64) * 0.1)
    b = expmap_origin(torch.randn(8, 5, generator=generator, dtype=torch.float64) * 0.1)
    expected = torch.acosh(1 + 2 * ((a-b)**2).sum(1) /
                          ((1-(a*a).sum(1)) * (1-(b*b).sum(1))))
    torch.testing.assert_close(hyperbolic_distance(a, b), expected)
    torch.testing.assert_close(hyperbolic_distance(a, b), hyperbolic_distance(b, a))


def test_origin_and_boundary_are_finite():
    points = expmap_origin(torch.tensor([[0., 0.], [100., 0.]]))
    assert torch.all(points.norm(dim=1) < 1)
    assert torch.isfinite(hyperbolic_distance(points[0], points[1]))
    torch.testing.assert_close(hyperbolic_distance(points[0], points[0]), torch.tensor(0.))
