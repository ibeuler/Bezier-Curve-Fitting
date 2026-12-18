from fractions import Fraction
import math
import numpy as np
from scipy.special import comb, gammaln


def _log_binom(n_val, k_val):
    return (
        gammaln(n_val + 1.0)
        - gammaln(k_val + 1.0)
        - gammaln(n_val - k_val + 1.0)
    )


def bernstein_basis_matrix(n, t_values):
    """Evaluate Bernstein collocation matrix B of shape (m_samples, n + 1)."""
    if n < 0:
        raise ValueError("degree n must be non-negative")
    t_arr = np.atleast_1d(np.asarray(t_values, dtype=np.float64)).ravel()
    m_samples = len(t_arr)
    if n == 0:
        return np.ones((m_samples, 1), dtype=np.float64)
    if m_samples == 0:
        return np.zeros((0, n + 1), dtype=np.float64)

    in_unit = bool(np.all((t_arr >= 0.0) & (t_arr <= 1.0)))
    if n > 55 and in_unit:
        # evaluate in log-space via gammaln to prevent float64 binomial overflow past n=1030
        b_mat = np.zeros((m_samples, n + 1), dtype=np.float64)
        zero_mask = t_arr == 0.0
        one_mask = t_arr == 1.0
        b_mat[zero_mask, 0] = 1.0
        b_mat[one_mask, n] = 1.0
        mid_mask = ~(zero_mask | one_mask)
        if np.any(mid_mask):
            t_mid = t_arr[mid_mask][:, None]
            i_vec = np.arange(n + 1, dtype=np.float64)[None, :]
            log_b = (
                _log_binom(float(n), i_vec)
                + i_vec * np.log(t_mid)
                + (n - i_vec) * np.log1p(-t_mid)
            )
            b_mat[mid_mask] = np.exp(log_b)
        return b_mat

    # single-loop vectorized pascal recurrence for n <= 55 or out-of-domain t
    b_mat = np.zeros((m_samples, n + 1), dtype=np.float64)
    b_mat[:, 0] = 1.0
    one_minus_t = 1.0 - t_arr
    for deg in range(1, n + 1):
        prev = b_mat[:, :deg].copy()
        b_mat[:, 0] = one_minus_t * prev[:, 0]
        if deg > 1:
            b_mat[:, 1:deg] = (
                one_minus_t[:, None] * prev[:, 1:]
                + t_arr[:, None] * prev[:, :-1]
            )
        b_mat[:, deg] = t_arr * prev[:, deg - 1]
    return b_mat


def bernstein_basis(n, i, t):
    """Evaluate the Bernstein basis polynomial B_{i,n}(t) for 0 <= i <= n."""
    scalar_input = np.ndim(t) == 0
    t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
    if i < 0 or i > n:
        zeros = np.zeros_like(t_arr, dtype=np.float64)
        return float(zeros.ravel()[0]) if scalar_input else zeros
    if n == 0:
        ones = np.ones_like(t_arr, dtype=np.float64)
        return 1.0 if scalar_input else ones

    in_unit = bool(np.all((t_arr >= 0.0) & (t_arr <= 1.0)))
    if n > 55 and in_unit:
        out = np.zeros_like(t_arr, dtype=np.float64)
        if i == 0:
            out[t_arr == 0.0] = 1.0
        if i == n:
            out[t_arr == 1.0] = 1.0
        mid_mask = (t_arr > 0.0) & (t_arr < 1.0)
        if np.any(mid_mask):
            t_mid = t_arr[mid_mask]
            log_val = (
                _log_binom(float(n), float(i))
                + float(i) * np.log(t_mid)
                + float(n - i) * np.log1p(-t_mid)
            )
            out[mid_mask] = np.exp(log_val)
        return float(out.ravel()[0]) if scalar_input else out

    if n > 55:
        out = bernstein_basis_matrix(n, t_arr.ravel())[:, i].reshape(t_arr.shape)
        return float(out.ravel()[0]) if scalar_input else out

    coeff = float(comb(n, i, exact=False))
    t_pow = np.ones_like(t_arr, dtype=np.float64) if i == 0 else (t_arr ** i)
    om_pow = (
        np.ones_like(t_arr, dtype=np.float64)
        if (n - i) == 0
        else ((1.0 - t_arr) ** (n - i))
    )
    out = coeff * t_pow * om_pow
    return float(out.ravel()[0]) if scalar_input else out


def evaluate_bezier(control_points, *parameters):
    """Evaluate a Bezier curve, surface, or tensor-product hypersurface."""
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim < 2:
        raise ValueError("control_points must have at least one parameter axis and one output axis")
    if len(parameters) != control_points.ndim - 1:
        raise ValueError("one parameter array is required for each Bezier parameter axis")
    return _evaluate_bezier_object(control_points, *parameters)


def evaluate_bezier_derivative(control_points, *parameters, order=1, axis=0, **kwargs):
    """Evaluate analytical partial derivatives of a 1D curve or k-axis tensor grid."""
    if not parameters and "t_values" in kwargs:
        parameters = (kwargs.pop("t_values"),)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"unexpected keyword arguments: {unknown}")

    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim < 2:
        raise ValueError("control_points must have at least one parameter axis and one output axis")
    n_axes = control_points.ndim - 1
    out_dim = control_points.shape[-1]
    if len(parameters) != n_axes:
        raise ValueError("one parameter array is required for each Bezier parameter axis")

    param_arrays = [np.atleast_1d(np.asarray(p, dtype=np.float64)) for p in parameters]
    if isinstance(order, (tuple, list, np.ndarray)):
        orders = tuple(int(r) for r in order)
        if len(orders) != n_axes:
            raise ValueError("order sequence length must match parameter axis count")
    else:
        if int(order) < 0:
            raise ValueError("order must be non-negative")
        if not 0 <= int(axis) < n_axes:
            raise ValueError("axis must be a valid parameter axis index")
        orders = tuple(int(order) if ax == int(axis) else 0 for ax in range(n_axes))

    if any(r < 0 for r in orders):
        raise ValueError("derivative orders must be non-negative")

    current_cps = control_points
    for ax, ord_ax in enumerate(orders):
        if ord_ax == 0:
            continue
        if ord_ax >= current_cps.shape[ax]:
            zero_shape = tuple(len(p) for p in param_arrays) + (out_dim,)
            return np.zeros(zero_shape, dtype=np.float64)
        for _ in range(ord_ax):
            degree = current_cps.shape[ax] - 1
            hi = np.take(current_cps, range(1, degree + 1), axis=ax)
            lo = np.take(current_cps, range(0, degree), axis=ax)
            current_cps = degree * (hi - lo)

    return evaluate_bezier(current_cps, *param_arrays)


def elevate_bezier_degree(control_points, target_n_points):
    """Elevate Bezier curve degree from n to target_n_points - 1."""
    cps = np.asarray(control_points, dtype=np.float64)
    if cps.ndim != 2:
        raise ValueError("control_points must have shape (n_points, dimension)")
    while cps.shape[0] < target_n_points:
        n = cps.shape[0] - 1
        elevated = np.zeros((n + 2, cps.shape[1]), dtype=np.float64)
        elevated[0] = cps[0]
        elevated[-1] = cps[-1]
        i_idx = np.arange(1, n + 1, dtype=np.float64)[:, None]
        alpha = i_idx / (n + 1.0)
        elevated[1:-1] = alpha * cps[:-1] + (1.0 - alpha) * cps[1:]
        cps = elevated
    return cps


def bernstein_roots(
    bernstein_coeffs,
    tolerance=1e-7,
    imag_tol=None,
    domain_tol=1e-9,
    residual_tol=1e-6,
    polish=True,
    return_details=False,
):
    """Compute numerical real roots in [0, 1] of a 1D Bernstein polynomial.

    Uses Mobius parameter scaling u = t / (1 - t) to form a companion-matrix
    eigenvalue problem without alternating-sign power-basis cancellation,
    followed by safeguarded Newton refinement and Bernstein residual filtering.
    """
    d_vals = np.asarray(bernstein_coeffs, dtype=np.float64).ravel()
    m = len(d_vals) - 1
    if imag_tol is None:
        imag_tol = tolerance

    scale = float(np.max(np.abs(d_vals))) if m >= 0 else 0.0
    if m < 1 or scale == 0.0:
        empty = np.array([], dtype=np.float64)
        if return_details:
            return {
                "roots": empty,
                "residuals": empty,
                "raw_eigenvalues_u": np.array([], dtype=np.complex128),
                "imag_tol": float(imag_tol),
                "domain_tol": float(domain_tol),
                "residual_tol": float(residual_tol),
            }
        return empty

    d_norm = d_vals / scale
    i_vec = np.arange(m + 1, dtype=np.float64)
    log_b = _log_binom(float(m), i_vec)
    binom_norm = np.exp(log_b - np.max(log_b))

    # screen from unscaled coefficients to prevent trailing-term truncation near t=1
    active_fwd = np.flatnonzero(np.abs(d_norm) > 1e-15)
    t_parts = []
    u_roots = np.array([], dtype=np.complex128)
    eff_imag_tol = max(float(imag_tol), 1e-4) if polish else float(imag_tol)

    if len(active_fwd) > 0:
        scaled_fwd = binom_norm * d_norm
        poly_desc = scaled_fwd[active_fwd[-1] :: -1]
        if len(poly_desc) > 1:
            u_roots = np.roots(poly_desc)
            imag_bound = eff_imag_tol * np.maximum(1.0, np.abs(np.real(u_roots)))
            real_u = np.real(u_roots[np.abs(np.imag(u_roots)) <= imag_bound])
            pos_u = np.clip(real_u[real_u >= -domain_tol], 0.0, None)
            t_parts.append(pos_u / (1.0 + pos_u))

    # reversed mobius map v = (1 - t) / t resolves roots near t -> 1 without u -> inf
    d_rev = d_norm[::-1]
    active_rev = np.flatnonzero(np.abs(d_rev) > 1e-15)
    if len(active_rev) > 0:
        scaled_rev = binom_norm * d_rev
        poly_rev = scaled_rev[active_rev[-1] :: -1]
        if len(poly_rev) > 1:
            v_roots = np.roots(poly_rev)
            imag_bound_v = eff_imag_tol * np.maximum(1.0, np.abs(np.real(v_roots)))
            real_v = np.real(v_roots[np.abs(np.imag(v_roots)) <= imag_bound_v])
            pos_v = np.clip(real_v[real_v >= -domain_tol], 0.0, None)
            t_rev = 1.0 / (1.0 + pos_v)
            t_parts.append(t_rev[t_rev >= 0.45])

    t_candidates = np.concatenate(t_parts) if t_parts else np.array([], dtype=np.float64)

    if abs(d_norm[0]) <= max(residual_tol, 1e-12):
        t_candidates = np.append(t_candidates, 0.0)
    if abs(d_norm[-1]) <= max(residual_tol, 1e-12):
        t_candidates = np.append(t_candidates, 1.0)

    in_dom = (t_candidates >= -domain_tol) & (t_candidates <= 1.0 + domain_tol)
    t_candidates = np.clip(t_candidates[in_dom], 0.0, 1.0)

    cps_1d = d_vals[:, None]

    def eval_p(t_arr):
        return evaluate_bezier(cps_1d, np.atleast_1d(t_arr))[:, 0]

    def eval_dp(t_arr):
        return evaluate_bezier_derivative(cps_1d, np.atleast_1d(t_arr), order=1)[:, 0]

    def eval_ddp(t_arr):
        return evaluate_bezier_derivative(cps_1d, np.atleast_1d(t_arr), order=2)[:, 0]

    if polish and len(t_candidates) > 0:
        polished = t_candidates.copy()
        for idx in range(len(polished)):
            t_cur = float(polished[idx])
            p_cur = float(eval_p(t_cur)[0])
            for _ in range(12):
                dp_cur = float(eval_dp(t_cur)[0])
                raw_step = None
                if abs(dp_cur) > 1e-14 * scale:
                    raw_step = -p_cur / dp_cur
                elif abs(p_cur) > 1e-12 * scale and m >= 2:
                    ddp_cur = float(eval_ddp(t_cur)[0])
                    if abs(ddp_cur) > 1e-14 * scale:
                        raw_step = -dp_cur / ddp_cur
                if raw_step is None or abs(raw_step) <= 1e-15:
                    break

                accepted = False
                alpha = 1.0
                for _ in range(8):
                    t_next = float(np.clip(t_cur + alpha * raw_step, 0.0, 1.0))
                    p_next = float(eval_p(t_next)[0])
                    if abs(p_next) <= abs(p_cur):
                        step_size = abs(t_next - t_cur)
                        t_cur = t_next
                        p_cur = p_next
                        accepted = step_size > 1e-15
                        break
                    alpha *= 0.5
                if not accepted:
                    break
            polished[idx] = t_cur
        t_candidates = polished

    if len(t_candidates) == 0:
        empty = np.array([], dtype=np.float64)
        if return_details:
            return {
                "roots": empty,
                "residuals": empty,
                "raw_eigenvalues_u": u_roots,
                "imag_tol": float(imag_tol),
                "domain_tol": float(domain_tol),
                "residual_tol": float(residual_tol),
            }
        return empty

    residuals_all = np.abs(eval_p(t_candidates))
    keep_mask = residuals_all <= residual_tol * scale
    t_kept = t_candidates[keep_mask]
    res_kept = residuals_all[keep_mask]

    if len(t_kept) == 0:
        empty = np.array([], dtype=np.float64)
        if return_details:
            return {
                "roots": empty,
                "residuals": empty,
                "raw_eigenvalues_u": u_roots,
                "imag_tol": float(imag_tol),
                "domain_tol": float(domain_tol),
                "residual_tol": float(residual_tol),
            }
        return empty

    order = np.argsort(t_kept)
    t_sorted = t_kept[order]
    res_sorted = res_kept[order]

    merged_roots = [float(t_sorted[0])]
    merged_res = [float(res_sorted[0])]
    merge_gap = 1e-7
    for t_val, r_val in zip(t_sorted[1:], res_sorted[1:]):
        if abs(float(t_val) - merged_roots[-1]) <= merge_gap:
            if float(r_val) < merged_res[-1]:
                merged_roots[-1] = float(t_val)
                merged_res[-1] = float(r_val)
        else:
            merged_roots.append(float(t_val))
            merged_res.append(float(r_val))

    roots_arr = np.asarray(merged_roots, dtype=np.float64)
    res_arr = np.asarray(merged_res, dtype=np.float64)

    if return_details:
        return {
            "roots": roots_arr,
            "residuals": res_arr,
            "raw_eigenvalues_u": u_roots,
            "imag_tol": float(imag_tol),
            "domain_tol": float(domain_tol),
            "residual_tol": float(residual_tol),
        }
    return roots_arr


def bezier_to_power_coefficients(control_points):
    """Convert Bezier control points to ascending power-basis coefficients."""
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim != 2:
        raise ValueError("control_points must have shape (n_points, dimension)")
    degree = control_points.shape[0] - 1
    coefficients = np.zeros_like(control_points)
    for power in range(degree + 1):
        for index in range(power + 1):
            coefficients[power] += (
                control_points[index]
                * comb(degree, index)
                * comb(degree - index, power - index)
                * ((-1) ** (power - index))
            )
    return coefficients


def bezier_to_polynomial_expression(control_points, variable="t", precision=8):
    """Return explicit ascending power-basis string expressions for coordinates."""
    if not isinstance(variable, str) or not variable.isidentifier():
        raise ValueError("variable must be a valid identifier")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a positive integer")

    coefficients = bezier_to_power_coefficients(control_points)
    expressions = []
    for dimension in range(coefficients.shape[1]):
        terms = []
        for power, coefficient in enumerate(coefficients[:, dimension]):
            if abs(coefficient) < 10 ** (-precision):
                continue
            magnitude = f"{abs(coefficient):.{precision}g}"
            if power == 0:
                term = magnitude
            elif power == 1:
                term = f"{magnitude}*{variable}"
            else:
                term = f"{magnitude}*{variable}^{power}"
            if not terms:
                terms.append(f"-{term}" if coefficient < 0 else term)
            else:
                terms.append(f"- {term}" if coefficient < 0 else f"+ {term}")
        expressions.append(" ".join(terms) if terms else "0")
    return tuple(expressions)


def integrate_bezier_area(control_points, x_dim=0, y_dim=1):
    """Evaluate the signed line integral int_0^1 y(t) x'(t) dt in Bernstein basis."""
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim != 2 or control_points.shape[1] <= max(x_dim, y_dim):
        raise ValueError("control_points must contain the requested x and y dimensions")
    if control_points.shape[0] < 2:
        return 0.0

    degree = control_points.shape[0] - 1
    x_differences = control_points[1:, x_dim] - control_points[:-1, x_dim]
    y_values = control_points[:, y_dim]

    j_idx = np.arange(degree + 1, dtype=np.float64)[:, None]
    k_idx = np.arange(degree, dtype=np.float64)[None, :]

    if degree <= 28:
        ratio_mat = (
            comb(degree, j_idx)
            * comb(degree - 1, k_idx)
            / comb(2 * degree - 1, j_idx + k_idx)
        )
    else:
        log_ratio = (
            _log_binom(float(degree), j_idx)
            + _log_binom(float(degree - 1), k_idx)
            - _log_binom(float(2 * degree - 1), j_idx + k_idx)
        )
        ratio_mat = np.exp(log_ratio)

    return float(0.5 * (y_values @ ratio_mat @ x_differences))


def integrate_bezier_area_exact(control_points, x_dim=0, y_dim=1):
    """Compute exact rational line integral int_0^1 y(t) x'(t) dt for float64 control points.

    Used in verification to separate floating-point formula rounding error from
    curve-fitting approximation error.
    """
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim != 2 or control_points.shape[1] <= max(x_dim, y_dim):
        raise ValueError("control_points must contain the requested x and y dimensions")
    if control_points.shape[0] < 2:
        return Fraction(0, 1)

    degree = control_points.shape[0] - 1
    x_frac = [Fraction.from_float(float(v)) for v in control_points[:, x_dim]]
    y_frac = [Fraction.from_float(float(v)) for v in control_points[:, y_dim]]
    dx_frac = [x_frac[k + 1] - x_frac[k] for k in range(degree)]

    total = Fraction(0, 1)
    for j_idx, y_val in enumerate(y_frac):
        c_nj = math.comb(degree, j_idx)
        for k_idx, dx_val in enumerate(dx_frac):
            num = c_nj * math.comb(degree - 1, k_idx)
            den = math.comb(2 * degree - 1, j_idx + k_idx)
            total += y_val * dx_val * Fraction(num, 2 * den)
    return total


def _evaluate_bezier_object(control_grid, *parameters):
    """Shared tensor-contraction evaluator across k parameter axes."""
    result = np.asarray(control_grid, dtype=np.float64)
    for axis in range(len(parameters) - 1, -1, -1):
        t_values = np.atleast_1d(np.asarray(parameters[axis], dtype=np.float64))
        n_points = result.shape[axis]
        degree = n_points - 1
        basis = bernstein_basis_matrix(degree, t_values)
        result = np.tensordot(basis, result, axes=(1, axis))
        result = np.moveaxis(result, 0, axis)
    return result


def bezier_to_sympy_expressions(control_grid, variables=None, variable=None):
    """Return SymPy expressions for every Bezier output coordinate."""
    try:
        import sympy as sp
    except ImportError as exc:
        raise ImportError(
            "bezier_to_sympy_expressions requires SymPy; "
            "install bezier-fit[symbolic]"
        ) from exc

    control_grid = np.asarray(control_grid, dtype=np.float64)
    if control_grid.ndim < 2:
        raise ValueError("control_grid must have at least one parameter axis and one output axis")
    n_parameters = control_grid.ndim - 1
    if variable is not None:
        if variables is not None:
            raise ValueError("use either variable or variables, not both")
        variables = variable
    if variables is None:
        variables = [sp.Symbol(f"u{i}", real=True) for i in range(n_parameters)]
    elif isinstance(variables, str):
        variables = [sp.Symbol(variables, real=True)]
    else:
        variables = list(variables)
    if len(variables) != n_parameters:
        raise ValueError("one variable is required for each parameter axis")
    variables = [
        sp.Symbol(var_item, real=True) if isinstance(var_item, str) else var_item
        for var_item in variables
    ]
    if not all(isinstance(var_item, sp.Symbol) for var_item in variables):
        raise TypeError("variables must be strings or SymPy Symbols")

    degrees = [size - 1 for size in control_grid.shape[:-1]]
    expressions = [0] * control_grid.shape[-1]
    for index in np.ndindex(*control_grid.shape[:-1]):
        basis = 1
        for axis, (degree, var_sym) in enumerate(zip(degrees, variables)):
            i = index[axis]
            basis *= sp.binomial(degree, i) * var_sym**i * (1 - var_sym) ** (degree - i)
        for dimension in range(control_grid.shape[-1]):
            expressions[dimension] += sp.Float(control_grid[index + (dimension,)]) * basis
    return tuple(sp.expand(expression) for expression in expressions)


def integrate_bezier(control_grid, output_dim=0):
    """Integrate one scalar Bezier coordinate over parametric cube [0, 1]^k."""
    control_grid = np.asarray(control_grid, dtype=np.float64)
    if control_grid.ndim < 2:
        raise ValueError("control_grid must have at least one parameter axis and one output axis")
    if not 0 <= output_dim < control_grid.shape[-1]:
        raise ValueError("output_dim must be a valid output coordinate")
    normalization = np.prod([size for size in control_grid.shape[:-1]], dtype=np.float64)
    return float(np.sum(control_grid[..., output_dim]) / normalization)


def find_bezier_minimum(control_grid, output_dim=0, method="shgo"):
    """Numerically search for a minimum of one scalar coordinate over [0, 1]^k.

    Uses box-constrained global search (shgo or differential_evolution) followed
    by bounded L-BFGS-B local refinement with analytical partial gradients.
    """
    from scipy.optimize import differential_evolution, minimize, shgo

    control_grid = np.asarray(control_grid, dtype=np.float64)
    if control_grid.ndim < 2:
        raise ValueError("control_grid must have at least one parameter axis and one output axis")
    if not 0 <= output_dim < control_grid.shape[-1]:
        raise ValueError("output_dim must be a valid output coordinate")
    n_axes = control_grid.ndim - 1
    out_dim = control_grid.shape[-1]
    bounds = [(0.0, 1.0)] * n_axes

    def objective(parameters):
        param_arrays = [np.array([parameter], dtype=np.float64) for parameter in parameters]
        values = evaluate_bezier(control_grid, *param_arrays)
        return float(values.reshape(-1, out_dim)[0, output_dim])

    def objective_and_grad(parameters):
        param_arrays = [np.array([parameter], dtype=np.float64) for parameter in parameters]
        values = evaluate_bezier(control_grid, *param_arrays)
        val = float(values.reshape(-1, out_dim)[0, output_dim])
        grad = np.empty(n_axes, dtype=np.float64)
        for ax in range(n_axes):
            deriv = evaluate_bezier_derivative(control_grid, *param_arrays, order=1, axis=ax)
            grad[ax] = float(deriv.reshape(-1, out_dim)[0, output_dim])
        return val, grad

    if method == "shgo":
        optimization = shgo(objective, bounds, sampling_method="simplicial")
    elif method == "differential_evolution":
        optimization = differential_evolution(objective, bounds, polish=True, seed=42)
    else:
        raise ValueError("method must be 'shgo' or 'differential_evolution'")

    polished = minimize(
        objective_and_grad,
        np.clip(np.asarray(optimization.x, dtype=np.float64), 0.0, 1.0),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
    )
    best_opt = polished if polished.fun <= optimization.fun else optimization

    return {
        "parameters": np.asarray(best_opt.x, dtype=np.float64),
        "value": float(best_opt.fun),
        "result": best_opt,
    }
