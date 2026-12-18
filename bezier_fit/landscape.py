"""Utilities for fitting one-dimensional Bezier slices of scalar landscapes."""

import numpy as np

from .fitter import BezierResult, fit_bezier
from .optimizers import LeastSquaresOptimizer
from .utils import initialize_control_points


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
    """Fit a Bezier surrogate curve to a scalar loss sampled along a 1D direction."""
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
    """Fit one 1D Bezier surrogate slice for each principal direction in samples."""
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


def fit_loss_barrier(
    loss,
    start_point,
    end_point,
    n_samples=100,
    n_control_points=7,
):
    """Fit a 1D Bezier surrogate along a linear segment and verify the peak on true loss."""
    start_point = np.asarray(start_point, dtype=float)
    end_point = np.asarray(end_point, dtype=float)
    if start_point.shape != end_point.shape:
        raise ValueError("start_point and end_point must have the same shape")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if n_control_points < 2:
        raise ValueError("n_control_points must be at least 2")

    path_diff = end_point - start_point
    path_length = float(np.linalg.norm(path_diff))
    if path_length < 1e-12:
        raise ValueError("start_point and end_point must be distinct")

    alphas = np.linspace(0.0, 1.0, n_samples)
    offsets = alphas * path_length
    parameters = start_point[None, :] + alphas[:, None] * path_diff[None, :]
    values = np.asarray([float(loss(point)) for point in parameters], dtype=float)

    # use exact linear path fraction alphas so x(t) stays monotonic without chord distortion
    data = np.column_stack((offsets, values))
    init_cps = initialize_control_points(data, n_control_points, pin_endpoints=True)
    opt_res = LeastSquaresOptimizer(solver="svd").optimize(
        init_cps, alphas, data, pin_endpoints=True
    )
    result = BezierResult(opt_res.x, alphas, opt_res.rmse, opt_res)

    stationary_t = result.find_stationary_points(target_dim=1)
    candidates_t = np.unique(np.concatenate(([0.0], stationary_t, [1.0])))
    eval_candidates = result.evaluate(candidates_t)
    loss_vals = eval_candidates[:, 1]
    peak_idx = int(np.argmax(loss_vals))
    peak_t = float(candidates_t[peak_idx])
    surrogate_peak_loss = float(loss_vals[peak_idx])

    peak_alpha = float(np.clip(peak_t, 0.0, 1.0))
    saddle_parameter = start_point + peak_alpha * path_diff

    # verify candidate extremum on the true loss function
    true_peak_loss = float(loss(saddle_parameter))
    surrogate_abs_error = abs(true_peak_loss - surrogate_peak_loss)
    sampled_max_loss = float(np.max(values))

    # measure barrier above linear interpolant baseline so monotone paths yield zero barrier
    linear_baseline_loss = (
        (1.0 - peak_alpha) * float(values[0]) + peak_alpha * float(values[-1])
    )
    max_endpoint_loss = max(float(values[0]), float(values[-1]))
    barrier_height = max(0.0, surrogate_peak_loss - linear_baseline_loss)
    true_barrier_height = max(0.0, true_peak_loss - linear_baseline_loss)
    barrier_integral = result.integrate(x_dim=0, y_dim=1)

    return {
        "result": result,
        "offsets": offsets,
        "parameters": parameters,
        "loss_values": values,
        "saddle_t": peak_t,
        "saddle_alpha": peak_alpha,
        "saddle_point": saddle_parameter,
        "peak_loss": true_peak_loss,
        "surrogate_peak_loss": surrogate_peak_loss,
        "true_peak_loss": true_peak_loss,
        "surrogate_abs_error": surrogate_abs_error,
        "sampled_max_loss": sampled_max_loss,
        "linear_baseline_loss": linear_baseline_loss,
        "max_endpoint_loss": max_endpoint_loss,
        "barrier_height": barrier_height,
        "true_barrier_height": true_barrier_height,
        "barrier_integral": barrier_integral,
    }
