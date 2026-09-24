"""Utilities for fitting one-dimensional slices of parameter landscapes."""

import numpy as np

from .fitter import fit_bezier


def principal_directions(samples, n_components=None):
    """Return PCA directions for a collection of parameter vectors."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or len(samples) < 2:
        raise ValueError("samples must have shape (n_samples, n_dimensions)")
    _, _, vh = np.linalg.svd(samples - samples.mean(axis=0), full_matrices=False)
    if n_components is None:
        n_components = samples.shape[1]
    if not 1 <= n_components <= vh.shape[0]:
        raise ValueError("n_components must be between 1 and the number of dimensions")
    return vh[:n_components]


def fit_loss_along_direction(
    loss,
    center,
    direction,
    span=(-1.0, 1.0),
    n_samples=100,
    fit_kwargs=None,
):
    """Fit a Bezier curve to a scalar loss along a normalized direction.

    Returns ``(result, offsets, sampled_parameters)``. The last array contains
    the points at which ``loss`` was evaluated.
    """
    center = np.asarray(center, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if center.ndim != 1 or direction.shape != center.shape:
        raise ValueError("center and direction must be one-dimensional arrays of equal length")
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("direction must be non-zero")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    offsets = np.linspace(float(span[0]), float(span[1]), n_samples)
    parameters = center[None, :] + offsets[:, None] * direction[None, :] / norm
    values = np.asarray([loss(point) for point in parameters], dtype=float)
    if values.shape != (n_samples,):
        raise ValueError("loss must return one scalar value per parameter vector")
    data = np.column_stack((offsets, values))
    result = fit_bezier(data, **(fit_kwargs or {}))
    return result, offsets, parameters


def fit_loss_along_pca_directions(
    loss,
    center,
    samples,
    n_components=None,
    span=(-1.0, 1.0),
    n_samples=100,
    fit_kwargs=None,
):
    """Fit one loss slice for each PCA direction in ``samples``."""
    directions = principal_directions(samples, n_components=n_components)
    return [
        fit_loss_along_direction(
            loss,
            center,
            direction,
            span=span,
            n_samples=n_samples,
            fit_kwargs=fit_kwargs,
        )
        for direction in directions
    ]
