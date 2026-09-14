import numpy as np
import pytest
from cross import ConservativeRouter, RoutingFeatures


def fitted_router():
    labels = np.tile([0, 1], 20)
    features = np.zeros((40, 12))
    features[:, 0] = 2 * labels - 1
    router = ConservativeRouter().fit(features, [1]*40, [0]*40, labels)
    return router, features


def test_router_switches_only_valid_disagreements():
    router, features = fitted_router()
    assert np.isfinite(router.threshold)
    assert router.calibration_summary["oof_net_gain"] == (
        router.calibration_summary["oof_rescued"] - router.calibration_summary["oof_damaged"]
    )
    result = router.predict(features[[0, 1, 1, 1, 1]], [1, 1, 0, None, 1], [0, 0, 0, 0, None])
    assert result.tolist() == [0, 1, 0, 0, None]
    assert router.predict(np.empty((0, 12)), [], []).size == 0


def test_insufficient_calibration_is_rejected():
    with pytest.raises(ValueError, match="calibration wins"):
        ConservativeRouter().fit(np.zeros((4, 12)), [1]*4, [0]*4, [1]*4)


def test_feature_support_and_direction():
    pool = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    builder = RoutingFeatures(pool, [0, 0, 1, 1], {0: [1., 0.], 1: [0., 1.]})
    features = builder([1., 0.], 0, 1, [0, 1, 2])
    np.testing.assert_allclose(features[:5], np.ones(5))
    np.testing.assert_allclose(features[5:], [2/3, 1/3, 1/3, 2/3, 1/3, 1, 0])
