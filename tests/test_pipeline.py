import numpy as np
import torch

from cross import CROSS, HyperbolicRepresentation


def make_system(predictor):
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    labels = np.repeat([0, 1], 6)
    centers = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    pool = centers[labels] + 0.05 * rng.normal(size=(12, 4))
    representation = HyperbolicRepresentation(4, hidden_dim=8, output_dim=3)
    system = CROSS(representation, [f"item {i}" for i in range(12)], labels,
                   pool, pool, dict(enumerate(centers)), predictor,
                   budget=4, candidate_count=10)
    return system, centers


def test_both_branches_share_callback_and_router_uses_calibration_only():
    calls = []
    def predictor(text, demonstrations):
        calls.append((text, demonstrations))
        # Controlled toy outputs make both calibration outcomes observable.
        return 1 if len(calls) % 2 else 0

    system, centers = make_system(predictor)
    labels = np.tile([0, 1], 10)
    queries = centers[labels]
    texts = [f"calibration {i}" for i in range(len(labels))]
    system.calibrate(texts, queries, queries, labels)
    summary = dict(system.router.calibration_summary)
    assert len(calls) == 40
    assert all(len(demos) == 4 for _, demos in calls)
    assert calls[0][0] == calls[1][0] == texts[0]
    assert summary["actionable_count"] == 20
    result = system.predict(["test 0", "test 1"], centers, centers)
    assert len(calls) == 44
    assert result.tolist() == [0, 1]
    assert system.router.calibration_summary == summary
    assert all(not p.requires_grad for p in system.representation.parameters())


def test_invalid_and_agreement_rows_skip_feature_extraction():
    answers = iter([999, 0, 1, 1])
    system, centers = make_system(lambda text, demos: next(answers))
    evidence = system.branch_evidence(["invalid", "agreement"], centers, centers)
    assert evidence.hyperbolic_predictions.tolist() == [None, 1]
    assert evidence.volume_predictions.tolist() == [0, 1]
    assert np.all(evidence.features == 0)
