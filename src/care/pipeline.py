"""Hyperbolic retrieval, volume selection, and routing with a shared ICL predictor."""

from dataclasses import dataclass
from typing import Callable, Hashable, Sequence

import numpy as np
import torch

from .features import RoutingFeatures
from .router import ConservativeRouter
from .selection import hyperbolic_topk, volume_select


@dataclass(frozen=True)
class Demonstration:
    text: str
    label: Hashable


@dataclass
class BranchEvidence:
    hyperbolic_indices: list[np.ndarray]
    volume_indices: list[np.ndarray]
    hyperbolic_predictions: np.ndarray
    volume_predictions: np.ndarray
    features: np.ndarray


Predictor = Callable[[str, Sequence[Demonstration]], Hashable | None]


class CARE:
    """Calibrated Conservative Routing with Hyperbolic Distillation for In-Context Learning.

    The representation must already be fitted on the pool. Construction freezes
    it and caches pool coordinates. predictor(query_text, demonstrations) must
    use one fixed model, prompt template, generation setup, and output parser for
    both branches. It returns a legal scalar class identifier or None.
    Pool row order must match across texts, labels, and both embedding matrices.
    """

    def __init__(self, representation, pool_texts, pool_labels, target_pool_embeddings,
                 semantic_pool_embeddings, label_vectors, predictor: Predictor,
                 budget=10, candidate_count=50, scale=0.1,
                 quality_transform="cosine", shortlist_metric="cosine", router=None):
        self.pool = [Demonstration(text, label) for text, label in zip(pool_texts, pool_labels)]
        size = len(self.pool)
        if size != len(pool_texts) or size != len(pool_labels):
            raise ValueError("pool texts and labels must align")
        if size != len(target_pool_embeddings) or size != len(semantic_pool_embeddings):
            raise ValueError("pool embeddings must align with demonstrations")
        if not 1 <= budget <= min(size, candidate_count):
            raise ValueError("budget must fit the candidate pool")
        self.representation = representation.eval().requires_grad_(False)
        self.semantic_pool = np.asarray(semantic_pool_embeddings, dtype=np.float64)
        self.feature_builder = RoutingFeatures(self.semantic_pool, pool_labels, label_vectors)
        self.pool_ball = self._project(target_pool_embeddings)
        self.predictor = predictor
        self.budget, self.candidate_count, self.scale = budget, candidate_count, scale
        self.quality_transform, self.shortlist_metric = quality_transform, shortlist_metric
        self.router = router if router is not None else ConservativeRouter()
        self.legal_labels = set(pool_labels)
        if any(label is None for label in self.legal_labels):
            raise ValueError("None is reserved for invalid predictions")

    @torch.inference_mode()
    def _project(self, embeddings):
        parameter = next(self.representation.parameters())
        values = torch.as_tensor(embeddings, dtype=parameter.dtype, device=parameter.device)
        if values.ndim != 2 or not torch.isfinite(values).all():
            raise ValueError("target embeddings must be a finite matrix")
        return self.representation(values)

    def _parsed_prediction(self, query_text, indices):
        prediction = self.predictor(query_text, [self.pool[int(index)] for index in indices])
        return prediction if prediction in self.legal_labels else None

    def branch_evidence(self, query_texts, target_query_embeddings, semantic_query_embeddings):
        """Run both prediction pathways and build prediction-relative routing features."""
        if len(query_texts) != len(target_query_embeddings) or len(query_texts) != len(semantic_query_embeddings):
            raise ValueError("query text and embedding rows must align")
        query_ball = self._project(target_query_embeddings)
        semantic_queries = np.asarray(semantic_query_embeddings, dtype=np.float64)
        if semantic_queries.shape != (len(query_texts), self.semantic_pool.shape[1]):
            raise ValueError("semantic query dimensions must match the pool")
        top_sets, volume_sets, top_predictions, volume_predictions, features = [], [], [], [], []
        for i, query_text in enumerate(query_texts):
            top_ids = hyperbolic_topk(query_ball[i], self.pool_ball, self.budget,
                                      self.representation.curvature).cpu().numpy()
            volume_ids = volume_select(semantic_queries[i], self.semantic_pool,
                                       self.budget, self.candidate_count, self.scale,
                                       self.quality_transform, self.shortlist_metric)
            top = self._parsed_prediction(query_text, top_ids)
            volume = self._parsed_prediction(query_text, volume_ids)
            row = np.zeros(12, dtype=np.float64)
            if top is not None and volume is not None and top != volume:
                row = self.feature_builder(semantic_queries[i], top, volume, top_ids)
            top_sets.append(top_ids)
            volume_sets.append(volume_ids)
            top_predictions.append(top)
            volume_predictions.append(volume)
            features.append(row)
        return BranchEvidence(top_sets, volume_sets,
                              np.asarray(top_predictions, dtype=object),
                              np.asarray(volume_predictions, dtype=object),
                              np.asarray(features, dtype=np.float64).reshape(-1, 12))

    def calibrate(self, query_texts, target_query_embeddings, semantic_query_embeddings, labels):
        """Fit the router using a pool-disjoint, train-derived calibration split."""
        evidence = self.branch_evidence(query_texts, target_query_embeddings, semantic_query_embeddings)
        self.router.fit(evidence.features, evidence.hyperbolic_predictions,
                        evidence.volume_predictions, labels)
        return self

    def predict(self, query_texts, target_query_embeddings, semantic_query_embeddings):
        """Route inference queries without gold-label inputs."""
        if self.router.model is None:
            raise RuntimeError("calibrate the router before prediction")
        evidence = self.branch_evidence(query_texts, target_query_embeddings, semantic_query_embeddings)
        return self.router.predict(evidence.features, evidence.hyperbolic_predictions,
                                   evidence.volume_predictions)
