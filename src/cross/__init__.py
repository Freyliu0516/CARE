"""Core algorithms for hyperbolic retrieval and conservative routing."""

from .geometry import expmap_origin, hyperbolic_distance, project_ball
from .representation import HyperbolicRepresentation, fit_representation, neighborhood_loss
from .selection import hyperbolic_topk, volume_select, relevance_kernel
from .features import RoutingFeatures
from .router import ConservativeRouter
from .encoding import encode_raw_texts, masked_mean_pool
from .pipeline import CROSS, BranchEvidence, Demonstration

__all__ = [
    "expmap_origin", "hyperbolic_distance", "project_ball",
    "HyperbolicRepresentation", "fit_representation", "neighborhood_loss",
    "hyperbolic_topk", "volume_select", "RoutingFeatures", "ConservativeRouter",
    "relevance_kernel", "encode_raw_texts", "masked_mean_pool",
    "CROSS", "BranchEvidence", "Demonstration",
]
