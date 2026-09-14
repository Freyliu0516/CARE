"""Hyperbolic nearest neighbors and relevance-weighted volume selection."""
import numpy as np
import torch
from .geometry import hyperbolic_distance
from ._arrays import unit_rows


@torch.no_grad()
def hyperbolic_topk(query, pool, budget=10, curvature=1.0, candidate_indices=None):
    """Return pool indices, optionally restricted to an upstream candidate set."""
    if query.ndim != 1 or pool.ndim != 2 or query.shape[0] != pool.shape[1]:
        raise ValueError("expected one query vector and a pool matrix")
    ids = (torch.arange(len(pool), device=pool.device) if candidate_indices is None
           else torch.as_tensor(candidate_indices, dtype=torch.long, device=pool.device))
    if ids.ndim != 1 or ids.unique().numel() != ids.numel() or bool(((ids < 0) | (ids >= len(pool))).any()):
        raise ValueError("candidate indices must be unique and in range")
    if not 0 <= budget <= len(ids):
        raise ValueError("budget exceeds candidate count")
    distances = hyperbolic_distance(query, pool[ids], curvature)
    return ids[torch.argsort(distances, stable=True)[:budget]]


def relevance_kernel(query, candidates, scale=0.1, quality_transform="cosine"):
    """Construct L(q) in Sections 3.1/3.4, Eqs. (5) and (13).

    The default applies Eq. (13) directly to cosine similarity. The optional
    shifted_cosine transform applies (cosine + 1)/2 before quality weighting.
    """
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if quality_transform not in {"cosine", "shifted_cosine"}:
        raise ValueError("unknown quality transform")
    candidates = unit_rows(candidates)
    query = unit_rows(np.asarray(query).reshape(1, -1))[0]
    if len(candidates) == 0:
        raise ValueError("candidates must be nonempty")
    relevance = candidates @ query
    quality_scores = relevance if quality_transform == "cosine" else (relevance + 1) / 2
    quality = np.exp((quality_scores - quality_scores.max()) / (2 * scale))
    similarity = (candidates @ candidates.T + 1) / 2
    return quality[:, None] * similarity * quality[None, :]


def volume_select(query, pool, budget=10, candidate_count=50, scale=0.1,
                  quality_transform="cosine", shortlist_metric="cosine"):
    """Approximate Eq. (14) through greedy principal-minor volume growth.

    Eq. (13) with cosine shortlisting is the default. For the archived retrieval
    convention, use shifted_cosine quality and inner_product shortlisting.
    Rank-deficient cases fill remaining slots by cosine relevance without repeats.
    """
    raw_pool = np.asarray(pool, dtype=np.float64)
    raw_query = np.asarray(query, dtype=np.float64).reshape(-1)
    pool = unit_rows(pool)
    query = unit_rows(np.asarray(query).reshape(1, -1))[0]
    if not 0 <= budget <= min(candidate_count, len(pool)):
        raise ValueError("invalid scale, candidate count, or budget")
    if shortlist_metric not in {"cosine", "inner_product"}:
        raise ValueError("unknown shortlist metric")
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    relevance = pool @ query
    shortlist_scores = relevance if shortlist_metric == "cosine" else raw_pool @ raw_query
    ids = np.argsort(-shortlist_scores, kind="stable")[:candidate_count]
    kernel = relevance_kernel(query, pool[ids], scale, quality_transform)
    residual = np.diag(kernel).copy()
    factors = np.zeros((budget, len(ids)))
    selected = []
    available = np.ones(len(ids), dtype=bool)
    for step in range(budget):
        pivot = int(np.argmax(np.where(available, residual, -np.inf)))
        if residual[pivot] <= 1e-12:
            remaining = np.flatnonzero(available)
            remaining = remaining[np.argsort(-relevance[ids[remaining]], kind="stable")]
            selected.extend(remaining[:budget - step].tolist())
            break
        selected.append(pivot)
        available[pivot] = False
        update = (kernel[pivot] - factors[:step, pivot] @ factors[:step]) / np.sqrt(residual[pivot])
        factors[step] = update
        residual = np.maximum(residual - update**2, 0)
    selected = np.asarray(selected, dtype=np.int64)
    return ids[selected[np.argsort(-relevance[ids[selected]], kind="stable")]]
