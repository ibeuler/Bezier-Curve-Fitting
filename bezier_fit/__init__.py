"""N-dimensional Bezier curve fitting."""

__version__ = "0.1.0"

from .core import (
    bernstein_basis,
    bezier_to_power_coefficients,
    bezier_to_polynomial_expression,
    bezier_to_sympy_expressions,
    evaluate_bezier,
    evaluate_bezier_derivative,
    integrate_bezier_area,
    integrate_bezier,
    find_bezier_minimum,
)
from .fitter import BezierResult, fit_bezier
from .landscape import (
    fit_loss_along_direction,
    fit_loss_along_pca_directions,
    principal_directions,
)
from .optimizers import AdamOptimizer, OptimizeResult, ScipyOptimizer

__all__ = [
    "AdamOptimizer",
    "BezierResult",
    "OptimizeResult",
    "ScipyOptimizer",
    "bernstein_basis",
    "bezier_to_power_coefficients",
    "bezier_to_polynomial_expression",
    "bezier_to_sympy_expressions",
    "evaluate_bezier",
    "evaluate_bezier_derivative",
    "fit_bezier",
    "fit_loss_along_direction",
    "fit_loss_along_pca_directions",
    "principal_directions",
    "integrate_bezier_area",
    "integrate_bezier",
    "find_bezier_minimum",
    "__version__",
]
