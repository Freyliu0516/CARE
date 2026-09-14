import torch
from cross import HyperbolicRepresentation, fit_representation


def test_training_updates_parameters_with_finite_gradients():
    torch.manual_seed(4)
    model = HyperbolicRepresentation(12, hidden_dim=24, output_dim=5)
    before = model.direction.weight.detach().clone()
    data = torch.randn(24, 12)
    fit_representation(model, data, epochs=2, batch_size=12)
    assert not torch.equal(before, model.direction.weight)
    assert not model.training
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    coordinates = model(data)
    assert torch.isfinite(coordinates).all()
    assert torch.all(coordinates.norm(dim=1) < 1)
