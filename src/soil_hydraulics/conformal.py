import numpy as np


# ─────────────────────────────────────────────────────────────
# Split-conformal calibration
# ─────────────────────────────────────────────────────────────
def conformal_quantile(residuals, confidence=0.95):
    """
    Compute the split-conformal quantile of absolute residuals.

    For a calibration set of size n, the finite-sample-corrected
    quantile is the ceil((n+1)(1-alpha))/n empirical quantile of
    |residuals|, where alpha = 1 - confidence.

    If the nominal coverage requires an order statistic beyond the
    calibration size (k > n), the interval is unbounded and the
    function returns +inf, following the standard split-conformal
    convention.

    Returns
    -------
    float
        The quantile value. Adding/subtracting this to/from a point
        prediction gives a PI with at least `confidence` coverage
        under exchangeability.
    """
    r = np.abs(np.asarray(residuals, dtype=float))
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return float("nan")

    alpha = 1.0 - confidence
    # Finite-sample correction: k = ceil((n + 1) * (1 - alpha))
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        # Standard split-conformal convention: when the nominal coverage
        # requires an order statistic beyond the calibration size, the
        # interval is unbounded (q = +inf).
        return float("inf")
    k = max(k, 1)
    r_sorted = np.sort(r)
    return float(r_sorted[k - 1])


def conformal_pi(pred, q):
    """
    Build a symmetric PI from a point prediction and conformal quantile.

    Returns (lower, upper). Works on scalars or arrays.
    """
    pred = np.asarray(pred, dtype=float)
    return pred - q, pred + q


# ─────────────────────────────────────────────────────────────
# Empirical coverage check
# ─────────────────────────────────────────────────────────────
def empirical_coverage(y_true, lower, upper):
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))
    return float(np.mean(inside)) if inside.size else float("nan")


# ─────────────────────────────────────────────────────────────
# Convenience: build a full conformal report
# ─────────────────────────────────────────────────────────────
def conformal_report(y_cal, pred_cal, confidence=0.95):
    """
    Given calibration-set targets and predictions, return a dict with:
      - q           : conformal quantile (in model space)
      - coverage    : empirical coverage on the calibration set
      - width       : 2*q (mean PI width)
      - n           : calibration set size
    """
    y_cal = np.asarray(y_cal, dtype=float)
    pred_cal = np.asarray(pred_cal, dtype=float)
    residuals = pred_cal - y_cal
    q = conformal_quantile(residuals, confidence=confidence)
    lo, hi = conformal_pi(pred_cal, q)
    cov = empirical_coverage(y_cal, lo, hi)
    return {
        "q": float(q),
        "coverage": float(cov),
        "width": float(2 * q),
        "n": int(y_cal.size),
        "confidence": float(confidence),
    }