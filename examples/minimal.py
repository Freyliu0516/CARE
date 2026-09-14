"""Offline walkthrough; synthetic data and toy predictions, not an evaluation."""

import json
from pathlib import Path

import numpy as np
import torch

from cross import (
    ConservativeRouter, HyperbolicRepresentation, RoutingFeatures,
    fit_representation, hyperbolic_topk, volume_select,
)


def main():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "method.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    torch.manual_seed(config["training"]["seed"])
    rng = np.random.default_rng(0)
    dimension = 16
    pool_labels = np.repeat([0, 1], 30)
    centers = rng.normal(size=(2, dimension))
    pool = centers[pool_labels] + 0.4 * rng.normal(size=(60, dimension))

    model = HyperbolicRepresentation(dimension, hidden_dim=32, output_dim=8)
    fit_representation(model, pool, epochs=2, batch_size=30)
    with torch.no_grad():
        pool_ball = model(torch.tensor(pool, dtype=torch.float32))

    feature_builder = RoutingFeatures(pool, pool_labels, dict(enumerate(centers)))

    def prepare(query_vectors, topk_predictions, volume_predictions):
        rows, selections = [], []
        with torch.no_grad():
            query_ball = model(torch.tensor(query_vectors, dtype=torch.float32))
        for i, query in enumerate(query_vectors):
            top_ids = hyperbolic_topk(query_ball[i], pool_ball, budget=10).cpu().numpy()
            volume_ids = volume_select(query, pool, **config["selection"])
            selections.append((top_ids, volume_ids))
            # In a real application, run the same predictor on each selected set
            # here and parse its output. This example supplies toy predictions.
            rows.append(feature_builder(query, topk_predictions[i], volume_predictions[i], top_ids))
        return np.stack(rows), selections

    calibration_labels = np.tile([0, 1], 20)
    calibration_queries = centers[calibration_labels] + 0.4 * rng.normal(size=(40, dimension))
    # Deliberately complementary toy predictions give each branch calibration wins.
    calibration_topk = np.ones(40, dtype=int)
    calibration_volume = np.zeros(40, dtype=int)
    calibration_features, _ = prepare(calibration_queries, calibration_topk, calibration_volume)
    router = ConservativeRouter(**config["router"]).fit(
        calibration_features, calibration_topk, calibration_volume, calibration_labels,
    )

    query_vectors = rng.normal(size=(4, dimension))
    topk_predictions = np.array([1, 1, 0, 0])
    volume_predictions = np.array([0, 0, 0, 0])
    query_features, selections = prepare(query_vectors, topk_predictions, volume_predictions)
    predictions = router.predict(query_features, topk_predictions, volume_predictions)
    print("Hyperbolic Top-K indices:", selections[0][0].tolist())
    print("Volume selection indices:", selections[0][1].tolist())
    print("Final toy predictions:", predictions.tolist())


if __name__ == "__main__":
    main()
