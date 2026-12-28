"""Suppress first-order extrapolation by reweighting the five camera centers."""

import numpy as np


def table(poses, centers, unit, R, C, exclude=None):
    """Select five source cameras and form the projection matrices and weights."""
    delta = centers - C
    d = (np.linalg.norm(delta, axis=1) + np.linalg.norm(delta + unit * (poses[:, 2] - R[2]), axis=1)) / unit
    if exclude is not None:
        d[exclude] = np.inf
    ids = np.argsort(d, kind='stable')[:5]
    S = poses[ids]
    tab = np.empty((5, 14), np.float32)
    mat = tab[:, :12].reshape(5, 3, 4)
    mat[:, :, :3] = S @ R.T
    mat[:, :, 3] = -(S @ delta[ids, :, None])[:, :, 0]
    tab[:, 12] = ids
    tab[:, 13] = 1 / np.maximum(d[ids]**2, np.finfo(np.float32).eps)
    return tab, ids


def balance(tab, ids, centers, unit, C):
    delta = (centers[ids] - C) / unit
    base = tab[:, 13].astype(np.float64)
    # Variance scales with squared pose distance. A common spatial slope
    # contributes a low-rank covariance.
    weights = np.linalg.solve(np.diag(1 / base) + delta @ delta.T, np.ones(5))
    tab[:, 13] = np.maximum(weights, 0.)
