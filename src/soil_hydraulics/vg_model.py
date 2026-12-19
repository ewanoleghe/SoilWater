import numpy as np
from scipy.optimize import curve_fit


def van_genuchten_theta(h, theta_r, theta_s, alpha, n):
    h = np.abs(np.asarray(h, dtype=float))
    m = 1 - 1 / n
    return theta_r + (theta_s - theta_r) / (1 + (alpha * h) ** n) ** m


def van_genuchten_k(h, ksat, theta_r, theta_s, alpha, n):
    h = np.abs(np.asarray(h, dtype=float))
    m = 1 - 1 / n
    se = (1 + (alpha * h) ** n) ** (-m)
    return ksat * se ** 0.5 * (1 - (1 - se ** (1 / m)) ** m) ** 2


def fit_vg_retention(h_obs, theta_obs):
    """Fit van Genuchten retention parameters from observed (h, theta) pairs."""
    h_obs = np.abs(np.asarray(h_obs, dtype=float))
    theta_obs = np.asarray(theta_obs, dtype=float)

    # Drop NaNs/infs so individual treatments with gaps still fit cleanly
    mask = np.isfinite(h_obs) & np.isfinite(theta_obs)
    h_obs = h_obs[mask]
    theta_obs = theta_obs[mask]

    if len(h_obs) < 4:
        return np.array([0.02, 0.45, 0.02, 1.5]), None

    theta_s0 = max(float(np.max(theta_obs)), 0.01)
    theta_r0 = min(float(np.min(theta_obs)) * 0.8, theta_s0 * 0.9)
    alpha0 = 0.02
    n0 = 1.5

    def model(h, theta_r, theta_s, alpha, n):
        return van_genuchten_theta(h, theta_r, theta_s, alpha, n)

    try:
        popt, pcov = curve_fit(
            model, h_obs, theta_obs,
            p0=[theta_r0, theta_s0, alpha0, n0],
            bounds=([0.0, 0.0, 1e-4, 1.01], [0.3, 0.7, 1.0, 10.0]),
            maxfev=20000,
        )
        return popt, pcov
    except Exception:
        return np.array([theta_r0, theta_s0, alpha0, n0]), None