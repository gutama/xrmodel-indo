"""Shared loaders and estimators."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
ST = HERE.parents[2] / CFG["data"]["staging"]
OUT = HERE / "outputs"


def fx() -> pd.DataFrame:
    """Daily USD rates at the ECB fixing, 100 x log, up = weaker currency."""
    d = pd.read_csv(ST / "fx_daily.csv", parse_dates=["date"]).set_index("date")
    return 100 * np.log(d)


def simplex_ls(X: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """argmin |a + Xw - y|^2 + ridge |w|^2, w >= 0, sum(w) = 1, a free."""
    Xc, yc = X - X.mean(0), y - y.mean()
    k = X.shape[1]
    big = 1e4 * max(1.0, np.abs(Xc).max())
    A = np.vstack([Xc, np.sqrt(ridge) * np.eye(k), big * np.ones(k)])
    w, _ = nnls(A, np.r_[yc, np.zeros(k), big], maxiter=50 * k)
    return w / w.sum()


def sdid(y: np.ndarray, Y: np.ndarray, post: np.ndarray, Ypost: np.ndarray) -> dict:
    """Synthetic DiD effect at single post days.

    y (T0,) treated and Y (T0, J) donors before treatment; post (H,) and
    Ypost (H, J) the values at each horizon. Regularisation follows
    Arkhangelsky et al. (2021) with one treated unit and one post period.
    """
    T0 = len(y)
    base, B = y[-1], Y[-1]
    y, Y, post, Ypost = y - base, Y - B, post - base, Ypost - B
    sig = np.diff(Y, axis=0).std(ddof=1)
    w = simplex_ls(Y, y, ridge=sig ** 2 * T0)
    gap = y - Y @ w
    eff = []
    for p, P in zip(post, Ypost):
        lam = simplex_ls(Y.T, P, ridge=(1e-6 * sig) ** 2 * Y.shape[1])
        eff.append((p - P @ w) - lam @ gap)
    w0 = simplex_ls_noint(Y, y)
    return {"sdid": np.array(eff), "sc": post - Ypost @ w0, "anch": post - Ypost @ w, "w": w,
            "sd": float(np.diff(gap).std(ddof=1))}


def simplex_ls_noint(X, y):
    k = X.shape[1]
    big = 1e4 * max(1.0, np.abs(X).max())
    w, _ = nnls(np.vstack([X, big * np.ones(k)]), np.r_[y, big], maxiter=50 * k)
    return w / w.sum()


def nw_ols(y, X, L):
    """OLS with Newey-West standard errors; returns b, se, r2."""
    XX = np.linalg.inv(X.T @ X)
    b = XX @ X.T @ y
    e = y - X @ b
    G = X * e[:, None]
    S = G.T @ G
    for k in range(1, L + 1):
        g = G[k:].T @ G[:-k]
        S += (1 - k / (L + 1)) * (g + g.T)
    n, p = X.shape
    return b, np.sqrt(np.diag(XX @ S @ XX) * n / (n - p)), 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out
