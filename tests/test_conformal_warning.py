import numpy as np
import pytest
from unittest.mock import patch

from soil_hydraulics.models import EnsembleModel


def test_conformal_calibration_failure_emits_warning():
    """If conformal_quantile raises during fit(), a RuntimeWarning is issued
    and the model falls back to the residual-normal PI."""
    rng = np.random.RandomState(0)
    X = rng.rand(200, 6)
    y = rng.rand(200) + 0.1  # positive targets so use_log_target=True works

    with patch(
        "soil_hydraulics.conformal.conformal_quantile",
        side_effect=RuntimeError("simulated calibration failure"),
    ):
        model = EnsembleModel(use_log_target=True)

        with pytest.warns(RuntimeWarning, match="Conformal calibration failed"):
            model.fit(X, y)

    # Calibration dict is empty — fallback will be used
    assert model.conformal_q == {}
    # Residual std is populated — normal-approximation PI still works
    assert model.residual_std is not None
    assert np.isfinite(model.residual_std)

    # Prediction still works via normal fallback
    pred, lo, hi = model.predict_with_pi(X[:5], confidence=0.95)
    assert np.all(np.isfinite(pred))
    assert np.all(lo <= pred) and np.all(pred <= hi)