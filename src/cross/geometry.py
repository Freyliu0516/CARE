"""Poincare-ball projection and geodesic distance."""
import math
import torch


def project_ball(x, curvature=1.0, eps=1e-5):
    if curvature <= 0:
        raise ValueError("curvature must be positive")
    norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x * ((1 - eps) / math.sqrt(curvature) / norm).clamp_max(1)


def expmap_origin(tangent, curvature=1.0):
    if curvature <= 0:
        raise ValueError("curvature must be positive")
    scaled_norm = math.sqrt(curvature) * tangent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return project_ball(torch.tanh(scaled_norm) * tangent / scaled_norm, curvature)


def hyperbolic_distance(x, y, curvature=1.0):
    """Broadcastable geodesic distance in the Poincare ball."""
    x, y = project_ball(x, curvature), project_ball(y, curvature)
    a = -x
    aa = (a * a).sum(-1, keepdim=True)
    yy = (y * y).sum(-1, keepdim=True)
    ay = (a * y).sum(-1, keepdim=True)
    numerator = (1 + 2 * curvature * ay + curvature * yy) * a + (1 - curvature * aa) * y
    denominator = 1 + 2 * curvature * ay + curvature**2 * aa * yy
    difference = project_ball(numerator / denominator.clamp_min(1e-8), curvature)
    norm = math.sqrt(curvature) * difference.norm(dim=-1)
    return 2 * torch.atanh(norm.clamp(max=1 - 1e-7)) / math.sqrt(curvature)
