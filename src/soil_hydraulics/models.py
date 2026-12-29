import os
import joblib
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

FEATURE_NAMES = ["sand", "silt", "clay", "bd", "om", "ph"]


class EnsembleModel:
    """Stacked RF + XGBoost + LightGBM ensemble with residual-bootstrap PI,
    conformal prediction quantiles, and optional log10 target transformation."""

    def __init__(self, use_log_target: bool = False):
        self.use_log_target = bool(use_log_target)
        self.scaler = StandardScaler()
        self.rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        self.xgb = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        self.lgbm = LGBMRegressor(
            n_estimators=300, learning_rate=0.05,
            random_state=42, n_jobs=-1, verbose=-1,
        )
        self.weights = np.array([1/3, 1/3, 1/3])
        self.residual_std = None
        self.residuals = None
        # Conformal prediction state (populated by fit())
        self.conformal_q = {}
        self.use_conformal = True

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if self.use_log_target:
            if np.any(y <= 0):
                raise ValueError("use_log_target=True requires all y > 0.")
            y_fit = np.log10(y)
        else:
            y_fit = y

        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y_fit, test_size=0.2, random_state=42
        )

        X_tr_s = self.scaler.fit_transform(X_tr)
        X_val_s = self.scaler.transform(X_val)

        self.rf.fit(X_tr_s, y_tr)
        self.xgb.fit(X_tr_s, y_tr)
        self.lgbm.fit(X_tr_s, y_tr)

        pred_val_log = self._predict_base(X_val_s)
        self.residuals = y_val - pred_val_log
        self.residual_std = float(np.std(self.residuals, ddof=1))

       # Split-conformal quantiles for the common confidence levels
        try:
            from .conformal import conformal_quantile
            self.conformal_q = {}
            for c in (0.80, 0.90, 0.95, 0.99):
                self.conformal_q[c] = conformal_quantile(
                    self.residuals, confidence=c
                )
        except Exception as exc:
            self.conformal_q = {}
            import warnings
            warnings.warn(
                f"Conformal calibration failed: {exc}. "
                "Prediction intervals will use the residual-normal fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def _predict_base(self, X_scaled):
        p_rf = self.rf.predict(X_scaled)
        p_xgb = self.xgb.predict(X_scaled)
        p_lgbm = self.lgbm.predict(X_scaled)
        return (self.weights[0] * p_rf +
                self.weights[1] * p_xgb +
                self.weights[2] * p_lgbm)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        pred = self._predict_base(self.scaler.transform(X))
        if getattr(self, "use_log_target", False):
            return 10 ** pred
        return pred

    def predict_with_pi(self, X, confidence=0.95):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        pred_raw = self._predict_base(self.scaler.transform(X))

        # Prefer conformal quantile if calibrated and enabled
        half = None
        if getattr(self, "use_conformal", True):
            cq = getattr(self, "conformal_q", None) or {}
            if confidence in cq:
                half = cq[confidence]
            elif cq:
                levels = sorted(cq.keys())
                ge = [l for l in levels if l >= confidence]
                if ge:
                    half = cq[ge[0]]
        if half is None:
            z = stats.norm.ppf(1 - (1 - confidence) / 2)
            half = z * self.residual_std

        if getattr(self, "use_log_target", False):
            pred = 10 ** pred_raw
            lo = 10 ** (pred_raw - half)
            hi = 10 ** (pred_raw + half)
            return pred, lo, hi
        else:
            return pred_raw, pred_raw - half, pred_raw + half

    def save(self, directory="models"):
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self, os.path.join(directory, "ensemble.pkl"))
        joblib.dump(self.scaler, os.path.join(directory, "scaler.pkl"))
        joblib.dump(self.residual_std, os.path.join(directory, "residual_std.pkl"))

    @staticmethod
    def load(directory="models"):
        obj = joblib.load(os.path.join(directory, "ensemble.pkl"))
        obj.scaler = joblib.load(os.path.join(directory, "scaler.pkl"))
        obj.residual_std = joblib.load(os.path.join(directory, "residual_std.pkl"))
        # Backward compatibility for older pickles
        if not hasattr(obj, "use_log_target"):
            obj.use_log_target = False
        if not hasattr(obj, "weights"):
            obj.weights = np.array([1/3, 1/3, 1/3])
        if not hasattr(obj, "conformal_q"):
            obj.conformal_q = {}
        if not hasattr(obj, "use_conformal"):
            obj.use_conformal = True
        return obj