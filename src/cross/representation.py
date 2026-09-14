"""Text-only projection trained by local neighborhood preservation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import expmap_origin, hyperbolic_distance


class HyperbolicRepresentation(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, output_dim=64,
                 curvature=1.0, max_tangent_norm=1.5):
        super().__init__()
        if curvature <= 0 or max_tangent_norm <= 0:
            raise ValueError("curvature and max_tangent_norm must be positive")
        self.curvature = float(curvature)
        self.max_tangent_norm = float(max_tangent_norm)
        self.input_norm = nn.LayerNorm(input_dim)
        self.backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.direction = nn.Linear(hidden_dim, output_dim)
        self.radius = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.direction.weight, std=1e-3)
        nn.init.zeros_(self.direction.bias)
        nn.init.normal_(self.radius.weight, std=1e-3)
        fraction = min(max(0.2 / max_tangent_norm, 1e-4), 1 - 1e-4)
        nn.init.constant_(self.radius.bias, math.log(fraction / (1 - fraction)))

    def forward(self, embeddings):
        hidden = self.backbone(self.input_norm(embeddings))
        direction = F.normalize(self.direction(hidden), dim=-1)
        radius = self.max_tangent_norm * torch.sigmoid(self.radius(hidden))
        return expmap_origin(direction * radius, self.curvature)


def neighborhood_loss(frozen, projected, curvature=1.0, neighbors=8,
                      teacher_temperature=0.1, student_temperature=0.1):
    """Match teacher probabilities over local neighbors without class labels."""
    if neighbors < 1 or min(teacher_temperature, student_temperature) <= 0:
        raise ValueError("neighbors and temperatures must be positive")
    if len(frozen) < 2:
        return projected.sum() * 0
    teacher = F.normalize(frozen.detach(), dim=-1)
    similarities = teacher @ teacher.T
    similarities.fill_diagonal_(float("-inf"))
    indices = similarities.topk(min(neighbors, len(frozen) - 1), dim=1).indices
    target = F.softmax(similarities.gather(1, indices) / teacher_temperature, dim=1)
    distances = hyperbolic_distance(projected[:, None], projected[None, :], curvature)
    logits = -distances.gather(1, indices) / student_temperature
    return F.kl_div(F.log_softmax(logits, dim=1), target, reduction="batchmean")


def fit_representation(model, pool_embeddings, epochs=30, batch_size=256,
                       learning_rate=1e-3, seed=42, **loss_options):
    """Fit an initialized model on frozen pool embeddings; return the model."""
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("invalid training settings")
    parameter = next(model.parameters())
    data = torch.as_tensor(pool_embeddings, dtype=parameter.dtype).detach().cpu()
    if data.ndim != 2 or len(data) < 2 or not torch.isfinite(data).all():
        raise ValueError("pool_embeddings must be a finite matrix with at least two rows")
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True,
                                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                 betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(parameter.device)
            loss = neighborhood_loss(batch, model(batch), model.curvature, **loss_options)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()
