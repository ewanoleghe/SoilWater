import numpy as np


def residual_bootstrap_pi(pred, residuals, confidence=0.95, n_boot=2000, random_state=42):
    rng = np.random.default_rng(random_state)
    residuals = np.asarray(residuals)
    pred = np.asarray(pred)
    boot_preds = []
    for _ in range(n_boot):
        sample = rng.choice(residuals, size=len(pred), replace=True)
        boot_preds.append(pred + sample)
    boot_preds = np.array(boot_preds)
    alpha = 1 - confidence
    lower = np.percentile(boot_preds, 100 * alpha / 2, axis=0)
    upper = np.percentile(boot_preds, 100 * (1 - alpha / 2), axis=0)
    return lower, upper


def calibration_report(y_true, lower, upper, nominal=0.95):
    y_true = np.asarray(y_true)
    inside = (y_true >= lower) & (y_true <= upper)
    empirical = float(np.mean(inside))
    width = float(np.mean(upper - lower))
    return {"nominal": nominal, "empirical": empirical, "mean_width": width}