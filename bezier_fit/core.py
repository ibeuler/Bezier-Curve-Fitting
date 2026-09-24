import numpy as np
from scipy.special import comb

def bernstein_basis(n, i, t):
    """
    Evaluate the Bernstein polynomial B_{i,n}(t).
    
    Args:
        n (int): Degree of the polynomial (number of control points - 1).
        i (int): Index of the control point (0 <= i <= n).
        t (np.ndarray or float): Parameter value(s) in [0, 1].
        
    Returns:
        np.ndarray: Evaluated basis functions, same shape as t.
    """
    return comb(n, i) * (t ** i) * ((1 - t) ** (n - i))

def evaluate_bezier(control_points, *parameters):
    """
    Evaluate a Bezier curve, surface, or hypersurface.
    
    Args:
        control_points (np.ndarray): One parameter axis per parameter,
            followed by the output dimension.
        parameters (np.ndarray): One parameter array per parameter axis.
        
    Returns:
        np.ndarray: Evaluated values with one evaluation axis per parameter.
    """
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim < 2:
        raise ValueError("control_points must have at least one parameter axis and one output axis")
    if len(parameters) != control_points.ndim - 1:
        raise ValueError("one parameter array is required for each Bezier parameter axis")
    return _evaluate_bezier_object(control_points, *parameters)

def evaluate_bezier_derivative(control_points, t_values, order=1):
    """
    Evaluate the analytical derivative of an N-dimensional Bezier curve.
    
    Args:
        control_points (np.ndarray): Control points of shape (n_points, dim).
        t_values (np.ndarray): Parameter values to evaluate at, shape (n_eval,).
        order (int): Derivative order (1 for first derivative, 2 for second, etc.).
        
    Returns:
        np.ndarray: Evaluated derivative vectors, shape (n_eval, dim).
    """
    control_points = np.asarray(control_points, dtype=np.float64)
    t_values = np.asarray(t_values, dtype=np.float64)
    
    n_points, dim = control_points.shape
    n = n_points - 1
    
    if order == 0:
        return evaluate_bezier(control_points, t_values)
    if order >= n_points:
        return np.zeros((len(t_values), dim))
        
    # The derivative of a Bezier curve is another Bezier curve with 
    # n-1 control points defined by n * (P_{i+1} - P_i)
    current_cps = control_points
    for _ in range(order):
        degree = current_cps.shape[0] - 1
        current_cps = degree * (current_cps[1:] - current_cps[:-1])
        
    return evaluate_bezier(current_cps, t_values)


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
    """Return explicit power-basis expressions for Bezier coordinates.

    The returned tuple contains one expression per coordinate, with terms in
    ascending powers of ``variable``. This is intended for inspection,
    reporting, and symbolic-style workflows. For high-degree curves, use
    Bernstein-basis evaluation and integration methods for numerical work.
    """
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
    """Integrate ``y dx`` along a parametric Bezier curve.

    The calculation stays in the Bernstein basis instead of converting a
    high-degree curve to the numerically ill-conditioned power basis.
    """
    control_points = np.asarray(control_points, dtype=np.float64)
    if control_points.ndim != 2 or control_points.shape[1] <= max(x_dim, y_dim):
        raise ValueError("control_points must contain the requested x and y dimensions")
    if control_points.shape[0] < 2:
        return 0.0

    degree = control_points.shape[0] - 1
    x_differences = control_points[1:, x_dim] - control_points[:-1, x_dim]
    y_values = control_points[:, y_dim]
    area = 0.0
    for y_index, y_value in enumerate(y_values):
        for derivative_index, x_difference in enumerate(x_differences):
            product_index = y_index + derivative_index
            product_ratio = (
                comb(degree, y_index)
                * comb(degree - 1, derivative_index)
                / comb(2 * degree - 1, product_index)
            )
            area += (
                degree
                * y_value
                * x_difference
                * product_ratio
                / (2 * degree)
            )
    return float(area)


def _evaluate_bezier_object(control_grid, *parameters):
    """Internal shared Bernstein contraction for all Bezier dimensions."""
    result = np.asarray(control_grid, dtype=np.float64)
    for axis in range(len(parameters) - 1, -1, -1):
        t_values = np.atleast_1d(np.asarray(parameters[axis], dtype=np.float64))
        n_points = result.shape[axis]
        degree = n_points - 1
        basis = np.column_stack(
            [bernstein_basis(degree, i, t_values) for i in range(n_points)]
        )
        result = np.tensordot(basis, result, axes=(1, axis))
        result = np.moveaxis(result, 0, axis)
    return result


def bezier_to_sympy_expressions(control_grid, variables=None, variable=None):
    """Return SymPy expressions for every Bezier output coordinate.

    A curve uses one variable; a surface or hypersurface uses one variable per
    parameter axis. SymPy remains optional.
    """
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
        sp.Symbol(variable, real=True) if isinstance(variable, str) else variable
        for variable in variables
    ]
    if not all(isinstance(variable, sp.Symbol) for variable in variables):
        raise TypeError("variables must be strings or SymPy Symbols")

    degrees = [size - 1 for size in control_grid.shape[:-1]]
    expressions = [0] * control_grid.shape[-1]
    for index in np.ndindex(*control_grid.shape[:-1]):
        basis = 1
        for axis, (degree, variable) in enumerate(zip(degrees, variables)):
            i = index[axis]
            basis *= sp.binomial(degree, i) * variable**i * (1 - variable) ** (degree - i)
        for dimension in range(control_grid.shape[-1]):
            expressions[dimension] += sp.Float(control_grid[index + (dimension,)]) * basis
    return tuple(sp.expand(expression) for expression in expressions)


def integrate_bezier(control_grid, output_dim=0):
    """Integrate one scalar Bezier coordinate over ``[0, 1]^n``.

    This is an analytical Bernstein-basis integral. It avoids sampling and
    avoids conversion to a potentially ill-conditioned power basis.
    """
    control_grid = np.asarray(control_grid, dtype=np.float64)
    if control_grid.ndim < 2:
        raise ValueError("control_grid must have at least one parameter axis and one output axis")
    if not 0 <= output_dim < control_grid.shape[-1]:
        raise ValueError("output_dim must be a valid output coordinate")
    normalization = np.prod([size for size in control_grid.shape[:-1]], dtype=np.float64)
    return float(np.sum(control_grid[..., output_dim]) / normalization)


def find_bezier_minimum(control_grid, output_dim=0, method="shgo"):
    """Find a numerical global minimum over a Bezier parameter cube.

    ``shgo`` enumerates the global-search candidates for the fitted
    polynomial region. The returned dictionary contains the parameter vector,
    minimum value, and optimizer result.
    """
    from scipy.optimize import differential_evolution, shgo

    control_grid = np.asarray(control_grid, dtype=np.float64)
    if control_grid.ndim < 2:
        raise ValueError("control_grid must have at least one parameter axis and one output axis")
    if not 0 <= output_dim < control_grid.shape[-1]:
        raise ValueError("output_dim must be a valid output coordinate")
    bounds = [(0.0, 1.0)] * (control_grid.ndim - 1)

    def objective(parameters):
        values = evaluate_bezier(
            control_grid, *[np.array([parameter]) for parameter in parameters]
        )
        return float(values.reshape(-1, control_grid.shape[-1])[0, output_dim])

    if method == "shgo":
        optimization = shgo(objective, bounds, sampling_method="simplicial")
    elif method == "differential_evolution":
        optimization = differential_evolution(objective, bounds, polish=True)
    else:
        raise ValueError("method must be 'shgo' or 'differential_evolution'")
    return {
        "parameters": np.asarray(optimization.x, dtype=np.float64),
        "value": float(optimization.fun),
        "result": optimization,
    }
