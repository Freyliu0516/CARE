"""Calibration-only conservative prediction routing."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ConservativeRouter:
    """Default to volume selection; learn when to switch to hyperbolic Top-K.

    fit accepts only calibration data. predict has no gold-label argument.
    Feature rows must be aligned with predictions; unused rows may be zeros.
    A None prediction is considered unparsed and never triggers a switch.
    """
    def __init__(self, regularization=0.1, folds=5, seed=42, allow_no_switch=False):
        self.regularization, self.folds, self.seed = regularization, folds, seed
        self.allow_no_switch = allow_no_switch
        self.model = None
        self.threshold = float("inf")
        self.calibration_summary = None

    @staticmethod
    def _inputs(features, topk, volume):
        x = np.asarray(features, dtype=np.float64)
        a, b = np.asarray(topk, dtype=object), np.asarray(volume, dtype=object)
        if x.ndim != 2 or x.shape != (len(a), 12) or a.shape != b.shape or a.ndim != 1:
            raise ValueError("expected aligned predictions and twelve feature columns")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        eligible = np.array([u is not None and v is not None and u != v
                             for u, v in zip(a, b)], dtype=bool)
        return x, a, b, eligible

    def _model(self):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=self.regularization, penalty="l2", solver="lbfgs",
            class_weight="balanced", max_iter=2000,
            random_state=self.seed))

    def fit(self, features, topk_predictions, volume_predictions, calibration_labels):
        x, a, b, eligible = self._inputs(features, topk_predictions, volume_predictions)
        gold = np.asarray(calibration_labels, dtype=object)
        if gold.shape != a.shape or any(value is None for value in gold):
            raise ValueError("calibration labels must be present and aligned")
        actionable = eligible & ((a == gold) | (b == gold))
        y = (a[actionable] == gold[actionable]).astype(int)
        folds = min(self.folds, int(np.bincount(y, minlength=2).min()))
        if folds < 2:
            raise ValueError("need at least two calibration wins for each branch")
        train = x[actionable]
        cv = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
        probabilities = cross_val_predict(self._model(), train, y, cv=cv,
                                          method="predict_proba")[:, 1]
        # Search the threshold grid and observed out-of-fold probabilities.
        thresholds = np.unique(np.r_[np.linspace(0.5, 0.99, 100), probabilities])
        if self.allow_no_switch:
            thresholds = np.r_[thresholds, np.inf]
        def score(threshold):
            switch = probabilities >= threshold
            rescued = int(np.sum(switch & (y == 1)))
            damaged = int(np.sum(switch & (y == 0)))
            return rescued - damaged, -damaged, threshold
        threshold = max(thresholds, key=score)
        model = self._model().fit(train, y)
        self.threshold, self.model = float(threshold), model
        net_gain, negative_damage, _ = score(threshold)
        self.calibration_summary = {
            "actionable_count": int(len(y)), "folds": int(folds),
            "hyperbolic_only_wins": int(y.sum()),
            "volume_only_wins": int((1 - y).sum()),
            "threshold": self.threshold,
            "oof_rescued": int(net_gain - negative_damage),
            "oof_damaged": int(-negative_damage),
            "oof_net_gain": int(net_gain),
        }
        return self

    def predict(self, features, topk_predictions, volume_predictions):
        if self.model is None:
            raise RuntimeError("fit the router on calibration data first")
        x, a, b, eligible = self._inputs(features, topk_predictions, volume_predictions)
        output = b.copy()
        if eligible.any():
            ids = np.flatnonzero(eligible)
            probability = self.model.predict_proba(x[ids])[:, 1]
            chosen = ids[probability >= self.threshold]
            output[chosen] = a[chosen]
        return output
