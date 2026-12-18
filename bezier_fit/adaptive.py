import numpy as np
from .core import elevate_bezier_degree, evaluate_bezier
from .utils import chord_length_parameterize, initialize_control_points, compute_error


def _create_optimizer(method, optimizer_kwargs, bounds=None, optimize_parameters=False):
    from .optimizers import (
        AdamOptimizer,
        LeastSquaresOptimizer,
        ScipyOptimizer,
        VariableProjectionOptimizer,
    )

    method_lower = method.lower()
    if optimize_parameters:
        if bounds is not None:
            raise ValueError("simultaneous control-point bounds and optimize_parameters is not supported")
        solver = "qr" if method_lower == "qr" else "svd"
        return VariableProjectionOptimizer(solver=solver, **optimizer_kwargs)

    if method_lower in ("lstsq", "svd"):
        if bounds is not None:
            raise ValueError("control-point bounds require method='L-BFGS-B' or method='lsq_linear'")
        return LeastSquaresOptimizer(solver="svd", **optimizer_kwargs)
    if method_lower == "qr":
        if bounds is not None:
            raise ValueError("control-point bounds require method='L-BFGS-B' or method='lsq_linear'")
        return LeastSquaresOptimizer(solver="qr", **optimizer_kwargs)
    if method_lower in ("varpro", "variable_projection"):
        if bounds is not None:
            raise ValueError("simultaneous control-point bounds and variable projection is not supported")
        return VariableProjectionOptimizer(**optimizer_kwargs)
    if method_lower == "adam":
        if bounds is not None:
            raise ValueError("control-point bounds require method='L-BFGS-B' or method='lsq_linear'")
        return AdamOptimizer(**optimizer_kwargs)
    return ScipyOptimizer(method=method, bounds=bounds, **optimizer_kwargs)


def adaptive_fit(
    data,
    method="lstsq",
    tol=1e-3,
    n_min=3,
    n_max=50,
    pin_endpoints=True,
    bounds=None,
    optimize_parameters=False,
    optimizer_kwargs=None,
):
    """Adaptively select the smallest control-point count meeting the RMSE tolerance."""
    if optimizer_kwargs is None:
        optimizer_kwargs = {}
    if n_min > n_max:
        raise ValueError("n_min must be <= n_max")

    optimizer = _create_optimizer(
        method,
        optimizer_kwargs,
        bounds=bounds,
        optimize_parameters=optimize_parameters,
    )
    base_t_values = chord_length_parameterize(data)
    tested = {}

    def _eval_candidate(n_ctrl):
        if n_ctrl in tested:
            return tested[n_ctrl]

        warm_keys = [k for k in tested if k < n_ctrl]
        if warm_keys and not optimize_parameters:
            warm_cps = tested[max(warm_keys)][0]
            initial_cps = elevate_bezier_degree(warm_cps, n_ctrl)
            if pin_endpoints:
                initial_cps[0] = data[0]
                initial_cps[-1] = data[-1]
        else:
            initial_cps = initialize_control_points(data, n_ctrl, pin_endpoints=pin_endpoints)

        opt_result = optimizer.optimize(initial_cps, base_t_values, data, pin_endpoints=pin_endpoints)
        eval_t = opt_result.t_values if opt_result.t_values is not None else base_t_values
        fitted_points = evaluate_bezier(opt_result.x, eval_t)
        err = compute_error(fitted_points, data, metric="rmse")
        tested[n_ctrl] = (opt_result.x, err, opt_result, eval_t)
        return tested[n_ctrl]

    # phase 1: bracket [low_fail_n, high_pass_n] with geometric/stepped probing
    low_fail_n = None
    high_pass_n = None
    current_n = int(n_min)

    while current_n <= n_max:
        _, current_error, _, _ = _eval_candidate(current_n)
        if current_error <= tol:
            high_pass_n = current_n
            break
        low_fail_n = current_n
        if current_n == n_max:
            break
        step_n = (
            max(current_n + 1, int(current_n * 1.5))
            if current_error > tol * 10 and current_n < n_max / 2
            else current_n + 2
        )
        current_n = min(int(n_max), step_n)

    # phase 2: binary search inside bracket to guarantee minimal passing control-point count
    if high_pass_n is not None and low_fail_n is not None:
        while high_pass_n - low_fail_n > 1:
            mid_n = (low_fail_n + high_pass_n) // 2
            _, mid_err, _, _ = _eval_candidate(mid_n)
            if mid_err <= tol:
                high_pass_n = mid_n
            else:
                low_fail_n = mid_n

    best_n_ctrl = (
        high_pass_n
        if high_pass_n is not None
        else min(tested, key=lambda k: tested[k][1])
    )
    best_cps, best_error, best_opt_result, best_t_values = tested[best_n_ctrl]
    return best_cps, best_n_ctrl, best_error, best_opt_result, best_t_values
