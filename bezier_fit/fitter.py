import numpy as np
from scipy.optimize import minimize
from .core import (
    bezier_to_power_coefficients,
    evaluate_bezier,
    evaluate_bezier_derivative,
)
from .utils import chord_length_parameterize, initialize_control_points, compute_error
from .adaptive import adaptive_fit
from .optimizers import ScipyOptimizer, AdamOptimizer

class BezierResult:
    def __init__(self, control_points, t_values, error, opt_result):
        self.control_points = control_points
        self.t_values = t_values
        self.error = error
        self.opt_result = opt_result
        self.n_control_points = (
            len(control_points) if control_points.ndim == 2 else control_points.shape[:-1]
        )
        self.dim = control_points.shape[-1]

    def evaluate(self, t, *additional_parameters):
        """
        Evaluate the fitted Bezier curve at parameter(s) t.
        
        Args:
            t (float or np.ndarray): Parameter value(s) in [0, 1].
            
        Returns:
            np.ndarray: Evaluated points.
        """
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

    def evaluate_derivative(self, t, order=1):
        """
        Evaluate the derivative of the fitted Bezier curve at parameter(s) t.
        
        Args:
            t (float or np.ndarray): Parameter value(s) in [0, 1].
            order (int): Order of derivative.
            
        Returns:
            np.ndarray: Evaluated derivative vectors.
        """
        t = np.atleast_1d(t)
        return evaluate_bezier_derivative(self.control_points, t, order=order)

    def analytical_expression(self, variable="t"):
        """Return SymPy expressions for all fitted Bezier coordinates."""
        from .core import bezier_to_sympy_expressions

        return bezier_to_sympy_expressions(self.control_points, variable=variable)

    def find_stationary_points(self, target_dim=None, tolerance=1e-8):
        """Return all real stationary parameters in the fitted interval.

        The selected Bezier coordinate is a polynomial in ``t``. Its
        derivative is converted to the power basis and solved analytically
        with ``numpy.roots``. Only real roots in ``[0, 1]`` are returned.
        """
        if self.control_points.ndim != 2:
            raise ValueError("stationary-point enumeration is currently for 1D Bezier curves; use find_bezier_minimum for grids")
        if target_dim is None:
            target_dim = self.dim - 1
        if not 0 <= target_dim < self.dim:
            raise ValueError("target_dim must be a valid control-point dimension")

        degree = self.n_control_points - 1
        derivative_controls = degree * (
            self.control_points[1:] - self.control_points[:-1]
        )
        power_coefficients = bezier_to_power_coefficients(derivative_controls)
        scalar_coefficients = power_coefficients[:, target_dim]
        nonzero = np.flatnonzero(np.abs(scalar_coefficients) > tolerance)
        if len(nonzero) == 0:
            return np.array([], dtype=np.float64)

        roots = np.roots(scalar_coefficients[nonzero[-1] :: -1])
        real_roots = np.real(roots[np.abs(np.imag(roots)) <= tolerance])
        return np.unique(
            np.round(real_roots[(real_roots >= -tolerance) & (real_roots <= 1 + tolerance)], 14)
            .clip(0.0, 1.0)
        )

    def find_minimum(self, target_dim=None):
        """
        Find the global minimum of a fitted Bezier coordinate on ``t in [0, 1]``.

        Every real stationary point of the analytical Bezier polynomial is
        evaluated together with both interval endpoints.
        If target_dim is None, it assumes the last dimension is the "loss" or "z" dimension.
        
        Args:
            target_dim (int): The dimension to minimize.
            
        Returns:
            tuple: (best_t, minimum_point).
        """
        if self.control_points.ndim != 2:
            raise ValueError("curve minimum search is currently for 1D Bezier curves; use find_bezier_minimum for grids")
        if target_dim is None:
            target_dim = self.dim - 1
        candidates = np.concatenate(
            ([0.0], self.find_stationary_points(target_dim=target_dim), [1.0])
        )
        values = self.evaluate(candidates)[:, target_dim]
        best_t = float(candidates[np.argmin(values)])
        min_point = self.evaluate(best_t)[0]
        return best_t, min_point

def fit_bezier(data, method="L-BFGS-B", n_control_points=None, 
               tol=1e-3, adaptive=True, pin_endpoints=True, 
               n_min=3, n_max=50, **optimizer_kwargs):
    """
    High-level API to fit a Bezier curve to data.
    
    Args:
        data (np.ndarray): Data points of shape (n_samples, dim).
        method (str): Optimizer method ("adam" or scipy methods like "L-BFGS-B").
        n_control_points (int): If provided and adaptive=False, uses this exact number of control points.
        tol (float): Tolerance for adaptive fitting.
        adaptive (bool): If True, automatically determines the number of control points.
        pin_endpoints (bool): If True, pins the first and last control points to the data endpoints.
        n_min, n_max (int): Range of control points for adaptive fitting.
        optimizer_kwargs: Additional arguments for the optimizer (e.g. lr, max_iter).
        
    Returns:
        BezierResult: An object containing the fitted curve properties and evaluation methods.
    """
    data = np.asarray(data)
    if data.ndim > 2:
        return _fit_bezier_grid(
            data,
            method=method,
            optimizer_kwargs=optimizer_kwargs,
        )
    
    if adaptive and n_control_points is None:
        cps, n_ctrl, err, opt_res, t_vals = adaptive_fit(
            data, 
            method=method, 
            tol=tol, 
            n_min=n_min, 
            n_max=n_max, 
            pin_endpoints=pin_endpoints,
            optimizer_kwargs=optimizer_kwargs
        )
        return BezierResult(cps, t_vals, err, opt_res)
        
    # Fixed control point count fitting
    if n_control_points is None:
        n_control_points = max(3, len(data) // 10)
        
    t_values = chord_length_parameterize(data)
    initial_cps = initialize_control_points(data, n_control_points, pin_endpoints=pin_endpoints)
    
    if method.lower() == "adam":
        optimizer = AdamOptimizer(**optimizer_kwargs)
    else:
        optimizer = ScipyOptimizer(method=method, **optimizer_kwargs)
        
    opt_result = optimizer.optimize(initial_cps, t_values, data, pin_endpoints=pin_endpoints)
    
    fitted_points = evaluate_bezier(opt_result.x, t_values)
    err = compute_error(fitted_points, data, metric="rmse")
    
    return BezierResult(opt_result.x, t_values, err, opt_result)


def _fit_bezier_grid(data, method="L-BFGS-B", optimizer_kwargs=None):
    """Fit sampled surface or hypersurface data on a regular parameter grid."""
    if data.ndim < 3 or data.shape[-1] < 1:
        raise ValueError("grid data must have shape (n1, ..., nk, output_dimension)")
    if optimizer_kwargs is None:
        optimizer_kwargs = {}
    if method.lower() == "adam":
        raise ValueError("grid fitting currently supports SciPy methods only")

    parameter_axes = [np.linspace(0.0, 1.0, size) for size in data.shape[:-1]]
    shape = data.shape

    def objective(flat):
        control = flat.reshape(shape)
        fitted = evaluate_bezier(control, *parameter_axes)
        return float(np.sum((fitted - data) ** 2))

    optimization = minimize(
        objective,
        data.ravel(),
        method=method,
        options={"maxiter": optimizer_kwargs.get("max_iter", 1000)},
    )
    control_points = optimization.x.reshape(shape)
    fitted = evaluate_bezier(control_points, *parameter_axes)
    error = compute_error(fitted, data, metric="rmse")
    return BezierResult(control_points, parameter_axes, error, optimization)
