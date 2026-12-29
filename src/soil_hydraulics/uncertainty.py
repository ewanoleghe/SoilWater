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


def calibration_curve(model, X, y, levels=(0.50, 0.80, 0.90, 0.95, 0.99)):
    """
    Sweep confidence levels and return empirical coverage at each level.

    Returns
    -------
    dict with keys:
      levels    : list of nominal coverage levels
      empirical : list of empirical coverage values
      width     : list of mean PI widths
      r2        : R² of the point predictions on this set
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    levels = list(levels)
    empirical = []
    widths = []

    for lv in levels:
        _, lo, hi = model.predict_with_pi(X, confidence=lv)
        inside = (y >= lo) & (y <= hi)
        empirical.append(float(np.mean(inside)))
        widths.append(float(np.mean(hi - lo)))

    y_pred = model.predict(X)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "levels": levels,
        "empirical": empirical,
        "width": widths,
        "r2": r2,
    }