import numpy as np
from scipy.optimize import minimize
from .core import (
    bernstein_basis,
    bernstein_roots,
    evaluate_bezier,
    evaluate_bezier_derivative,
    find_bezier_minimum,
)
from .utils import chord_length_parameterize, initialize_control_points, compute_error
from .adaptive import adaptive_fit, _create_optimizer
from .optimizers import (
    AdamOptimizer,
    LeastSquaresOptimizer,
    OptimizeResult,
    ScipyOptimizer,
    VariableProjectionOptimizer,
    _build_basis_matrix,
    _format_scipy_bounds,
    _regularization_matrix,
    _solve_direct_linear_ls,
)


class BezierResult:
    def __init__(self, control_points, t_values, error, opt_result):
        self.control_points = control_points
        self.t_values = t_values
        self.error = float(error)
        self.opt_result = opt_result
        self.n_control_points = (
            len(control_points) if control_points.ndim == 2 else control_points.shape[:-1]
        )
        self.degree = (
            len(control_points) - 1
            if control_points.ndim == 2
            else tuple(size - 1 for size in control_points.shape[:-1])
        )
        self.dim = control_points.shape[-1]

    def evaluate(self, t, *additional_parameters):
        if self.control_points.ndim == 2:
            if additional_parameters:
                raise TypeError("curve evaluation accepts one parameter array")
            return evaluate_bezier(self.control_points, np.atleast_1d(t))
        if additional_parameters:
            parameters = (t, *additional_parameters)
        elif isinstance(t, (tuple, list)):
            parameters = tuple(t)
        else:
            parameters = (t,)
        if len(parameters) != self.control_points.ndim - 1:
            raise ValueError(
                f"expected {self.control_points.ndim - 1} parameter arrays, "
                f"got {len(parameters)}"
            )
        return evaluate_bezier(self.control_points, *parameters)

    def evaluate_derivative(self, t, *additional_parameters, order=1, axis=0):
        if self.control_points.ndim == 2:
            if additional_parameters:
                raise TypeError("curve evaluation accepts one parameter array")
            return evaluate_bezier_derivative(
                self.control_points, np.atleast_1d(t), order=order, axis=axis
            )
        if additional_parameters:
            parameters = (t, *additional_parameters)
        elif isinstance(t, (tuple, list)):
            parameters = tuple(t)
        else:
            parameters = (t,)
        if len(parameters) != self.control_points.ndim - 1:
            raise ValueError(
                f"expected {self.control_points.ndim - 1} parameter arrays, "
                f"got {len(parameters)}"
            )
        return evaluate_bezier_derivative(
            self.control_points, *parameters, order=order, axis=axis
        )

    def analytical_expression(self, variable="t"):
        from .core import bezier_to_sympy_expressions
        return bezier_to_sympy_expressions(self.control_points, variable=variable)

    def _resolve_target_dim(self, target_dim):
        if target_dim is None:
            if self.dim == 1:
                return 0
            if self.dim == 2:
                return 1
            raise ValueError(
                "target_dim must be specified explicitly for vector-valued curves with dim > 2"
            )
        if not 0 <= target_dim < self.dim:
            raise ValueError("target_dim must be a valid control-point coordinate index")
        return int(target_dim)

    def find_stationary_points(
        self,
        target_dim=None,
        tolerance=1e-8,
        residual_tol=1e-6,
        return_details=False,
    ):
        if self.control_points.ndim != 2:
            raise ValueError("stationary-point root finding is for 1D-parameter Bezier curves")
        resolved_dim = self._resolve_target_dim(target_dim)
        deg = self.n_control_points - 1
        derivative_controls = deg * (
            self.control_points[1:, resolved_dim] - self.control_points[:-1, resolved_dim]
        )
        return bernstein_roots(
            derivative_controls,
            tolerance=tolerance,
            residual_tol=residual_tol,
            return_details=return_details,
        )

    def find_minimum(self, target_dim=None, residual_tol=1e-6, method="shgo"):
        resolved_dim = self._resolve_target_dim(target_dim)
        if self.control_points.ndim != 2:
            grid_min = find_bezier_minimum(
                self.control_points, output_dim=resolved_dim, method=method
            )
            best_params = np.asarray(grid_min["parameters"], dtype=np.float64)
            min_point = self.evaluate(
                *[np.array([p], dtype=np.float64) for p in best_params]
            ).reshape(-1, self.dim)[0]
            return best_params, min_point

        stationary = self.find_stationary_points(
            target_dim=resolved_dim, residual_tol=residual_tol
        )
        # compare interior stationary points together with closed-interval endpoints 0 and 1
        candidates = np.unique(np.concatenate(([0.0], stationary, [1.0])))
        values = self.evaluate(candidates)[:, resolved_dim]
        best_t = float(candidates[int(np.argmin(values))])
        min_point = self.evaluate(best_t)[0]
        return best_t, min_point

    def integrate(self, x_dim=0, y_dim=1, output_dim=None):
        if self.control_points.ndim != 2:
            from .core import integrate_bezier
            dim_idx = 0 if output_dim is None else int(output_dim)
            return integrate_bezier(self.control_points, output_dim=dim_idx)
        from .core import integrate_bezier_area
        return integrate_bezier_area(self.control_points, x_dim=x_dim, y_dim=y_dim)

    def area(self, x_dim=0, y_dim=1, output_dim=None):
        return self.integrate(x_dim=x_dim, y_dim=y_dim, output_dim=output_dim)


def fit_bezier(
    data,
    method="lstsq",
    n_control_points=None,
    degree=None,
    degrees=None,
    tol=1e-3,
    adaptive=True,
    pin_endpoints=True,
    bounds=None,
    optimize_parameters=False,
    n_min=3,
    n_max=50,
    **optimizer_kwargs,
):
    """Fit a Bezier curve or tensor-product grid to discrete sample points."""
    data = np.asarray(data, dtype=np.float64)
    if data.ndim > 2:
        if optimize_parameters:
            raise ValueError("optimize_parameters is supported only for 1D-parameter curves")
        return _fit_bezier_grid(
            data,
            degrees=degrees,
            method=method,
            bounds=bounds,
            optimizer_kwargs=optimizer_kwargs,
        )

    if degree is not None:
        if degree < 1:
            raise ValueError("degree must be >= 1")
        if n_control_points is not None and n_control_points != degree + 1:
            raise ValueError("degree and n_control_points are inconsistent (expected n_control_points == degree + 1)")
        n_control_points = int(degree) + 1

    if adaptive and n_control_points is None:
        cps, _, err, opt_res, t_vals = adaptive_fit(
            data,
            method=method,
            tol=tol,
            n_min=n_min,
            n_max=n_max,
            pin_endpoints=pin_endpoints,
            bounds=bounds,
            optimize_parameters=optimize_parameters,
            optimizer_kwargs=optimizer_kwargs,
        )
        return BezierResult(cps, t_vals, err, opt_res)

    if n_control_points is None:
        n_control_points = max(3, len(data) // 10)

    t_values = chord_length_parameterize(data)
    initial_cps = initialize_control_points(data, n_control_points, pin_endpoints=pin_endpoints)

    optimizer = _create_optimizer(
        method,
        optimizer_kwargs,
        bounds=bounds,
        optimize_parameters=optimize_parameters,
    )
    opt_result = optimizer.optimize(initial_cps, t_values, data, pin_endpoints=pin_endpoints)
    eval_t = opt_result.t_values if opt_result.t_values is not None else t_values

    fitted_points = evaluate_bezier(opt_result.x, eval_t)
    err = compute_error(fitted_points, data, metric="rmse")

    return BezierResult(opt_result.x, eval_t, err, opt_result)


def bezier_integrate(
    func_or_data,
    a=None,
    b=None,
    degree=8,
    n_subdivisions=10,
    n_points_per_subdivision=25,
):
    """Composite Bezier numerical quadrature over [a, b] or ordered discrete data."""
    if callable(func_or_data):
        if a is None or b is None:
            raise ValueError("Bounds a and b must be provided for callable integrand")
        knots = np.linspace(a, b, n_subdivisions + 1)
        total_area = 0.0

        n_pts = max(degree + 1, n_points_per_subdivision)
        t_local = np.linspace(0.0, 1.0, n_pts)
        b_mat = _build_basis_matrix(degree, t_local)

        for k in range(n_subdivisions):
            x_left = knots[k]
            x_right = knots[k + 1]
            h = x_right - x_left
            x_eval = x_left + t_local * h
            y_eval = np.asarray(func_or_data(x_eval), dtype=np.float64)

            ctrl_y = _solve_direct_linear_ls(b_mat, y_eval, solver="svd")
            total_area += (h / (degree + 1.0)) * float(np.sum(ctrl_y))

        return float(total_area)

    data = np.asarray(func_or_data, dtype=np.float64)
    if data.ndim == 1:
        x_vals = np.linspace(0.0, 1.0, len(data))
        data = np.column_stack((x_vals, data))

    if data.shape[1] < 2:
        raise ValueError("data must have at least 2 dimensions (x, y)")

    sort_idx = np.argsort(data[:, 0])
    data = data[sort_idx]

    n_samples = len(data)
    chunk_size = max(degree + 1, n_samples // n_subdivisions)
    total_area = 0.0

    start_idx = 0
    while start_idx < n_samples - 1:
        end_idx = min(n_samples, start_idx + chunk_size)
        if end_idx - start_idx < 2:
            break
        sub_data = data[start_idx:end_idx]
        h = float(sub_data[-1, 0] - sub_data[0, 0])
        if abs(h) > 1e-12:
            res = fit_bezier(
                sub_data,
                method="lstsq",
                n_control_points=degree + 1,
                adaptive=False,
                pin_endpoints=True,
            )
            total_area += float(res.integrate(x_dim=0, y_dim=1))
        start_idx = end_idx - 1

    return float(total_area)


def _format_grid_bounds(bounds, full_ctrl_shape):
    if bounds is None:
        return None
    n_grid_pts = int(np.prod(full_ctrl_shape[:-1]))
    out_dim = int(full_ctrl_shape[-1])
    if isinstance(bounds, tuple) and len(bounds) == 2:
        low_arr = np.asarray(bounds[0], dtype=np.float64)
        high_arr = np.asarray(bounds[1], dtype=np.float64)
        if low_arr.shape == full_ctrl_shape and high_arr.shape == full_ctrl_shape:
            bounds = (
                low_arr.reshape(n_grid_pts, out_dim),
                high_arr.reshape(n_grid_pts, out_dim),
            )
    return _format_scipy_bounds(bounds, n_grid_pts, out_dim, pin_endpoints=False)


def _fit_bezier_grid(
    data,
    degrees=None,
    method="lstsq",
    parameter_axes=None,
    bounds=None,
    optimizer_kwargs=None,
):
    if data.ndim < 3 or data.shape[-1] < 1:
        raise ValueError("grid data must have shape (m1, ..., mk, output_dimension)")
    if optimizer_kwargs is None:
        optimizer_kwargs = {}

    data = np.asarray(data, dtype=np.float64)
    grid_shape = data.shape[:-1]
    out_dim = data.shape[-1]
    n_axes = len(grid_shape)
    l2_reg = float(optimizer_kwargs.get("l2_reg", 0.0))
    reg_order = int(optimizer_kwargs.get("reg_order", 2))

    if parameter_axes is None:
        parameter_axes = [np.linspace(0.0, 1.0, size) for size in grid_shape]
    else:
        if len(parameter_axes) != n_axes:
            raise ValueError("parameter_axes length must match the number of parameter dimensions")
        parameter_axes = [np.asarray(ax, dtype=np.float64) for ax in parameter_axes]

    if degrees is None:
        ctrl_shape = grid_shape
    else:
        if len(degrees) != n_axes:
            raise ValueError("degrees length must match the number of parameter dimensions")
        ctrl_shape = tuple(int(deg) + 1 for deg in degrees)
        for axis_idx, (n_ctrl, m_samp) in enumerate(zip(ctrl_shape, grid_shape)):
            if n_ctrl < 2:
                raise ValueError(f"degree along axis {axis_idx} must be >= 1")
            if n_ctrl > m_samp:
                raise ValueError(
                    f"control points ({n_ctrl}) along axis {axis_idx} cannot exceed sample count ({m_samp})"
                )

    basis_matrices = [
        _build_basis_matrix(n_ctrl - 1, ax)
        for n_ctrl, ax in zip(ctrl_shape, parameter_axes)
    ]

    method_lower = method.lower()
    if method_lower in ("lstsq", "svd", "qr"):
        if bounds is not None:
            raise ValueError("control-point bounds on tensor grids require method='L-BFGS-B'")
        if l2_reg > 0.0:
            raise ValueError("l2_reg regularization on tensor grids requires method='L-BFGS-B'")
        solver_name = "qr" if method_lower == "qr" else "svd"
        current = data
        # separable mode-wise linear least squares avoids explicit kronecker matrix
        for axis in range(n_axes - 1, -1, -1):
            moved = np.moveaxis(current, axis, 0)
            m_axis = moved.shape[0]
            rest_shape = moved.shape[1:]
            solved = _solve_direct_linear_ls(
                basis_matrices[axis],
                moved.reshape(m_axis, -1),
                solver=solver_name,
            )
            current = np.moveaxis(solved.reshape((ctrl_shape[axis],) + rest_shape), 0, axis)

        control_points = current
        fitted = evaluate_bezier(control_points, *parameter_axes)
        mse = float(np.mean((fitted - data) ** 2))
        error = float(np.sqrt(mse))
        opt_res = OptimizeResult(
            x=control_points,
            success=True,
            message=f"separable tensor-product least squares via {solver_name.upper()}",
            nfev=1,
            final_loss=mse,
            nit=1,
            mse=mse,
            t_values=parameter_axes,
        )
        return BezierResult(control_points, parameter_axes, error, opt_res)

    full_ctrl_shape = ctrl_shape + (out_dim,)
    n_elem = float(max(1, data.size))
    reg_mats = [
        _regularization_matrix(n_ctrl, reg_order) if l2_reg > 0.0 else None
        for n_ctrl in ctrl_shape
    ]
    scipy_bounds = _format_grid_bounds(bounds, full_ctrl_shape)

    # initialize control grid by uniform index subsampling
    init_grid = data
    for axis in range(n_axes):
        idx = np.linspace(0, grid_shape[axis] - 1, ctrl_shape[axis], dtype=int)
        init_grid = np.take(init_grid, idx, axis=axis)
    x0 = init_grid.ravel()
    if scipy_bounds is not None:
        lo_arr = np.array([-np.inf if b[0] is None else b[0] for b in scipy_bounds], dtype=np.float64)
        hi_arr = np.array([np.inf if b[1] is None else b[1] for b in scipy_bounds], dtype=np.float64)
        x0 = np.clip(x0, lo_arr, hi_arr)

    def loss_and_grad(flat):
        control = flat.reshape(full_ctrl_shape)
        fitted = control
        for axis in range(n_axes - 1, -1, -1):
            fitted = np.tensordot(basis_matrices[axis], fitted, axes=(1, axis))
            fitted = np.moveaxis(fitted, 0, axis)

        diff = fitted - data
        loss = float(np.sum(diff ** 2)) / n_elem

        # analytical gradient of normalized mse via transpose contractions
        grad = (2.0 / n_elem) * diff
        for axis in range(n_axes - 1, -1, -1):
            grad = np.tensordot(basis_matrices[axis].T, grad, axes=(1, axis))
            grad = np.moveaxis(grad, 0, axis)

        if l2_reg > 0.0:
            for axis in range(n_axes):
                l_ax = reg_mats[axis]
                l_ctrl = np.tensordot(l_ax, control, axes=(1, axis))
                l_ctrl = np.moveaxis(l_ctrl, 0, axis)
                loss += l2_reg * float(np.sum(l_ctrl ** 2))
                grad_reg = np.tensordot(l_ax.T, l_ctrl, axes=(1, axis))
                grad_reg = np.moveaxis(grad_reg, 0, axis)
                grad = grad + 2.0 * l2_reg * grad_reg

        return loss, grad.ravel()

    tol_opt = float(optimizer_kwargs.get("tol", 1e-10))
    optimization = minimize(
        loss_and_grad,
        x0,
        method=method,
        jac=True,
        bounds=scipy_bounds,
        options={
            "maxiter": int(optimizer_kwargs.get("max_iter", 1000)),
            "ftol": tol_opt,
            "gtol": tol_opt,
        },
    )
    control_points = optimization.x.reshape(full_ctrl_shape)
    fitted = evaluate_bezier(control_points, *parameter_axes)
    error = compute_error(fitted, data, metric="rmse")
    return BezierResult(control_points, parameter_axes, error, optimization)
