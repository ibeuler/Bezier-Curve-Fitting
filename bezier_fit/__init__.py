"""N-dimensional Bezier curve and tensor-product fitting."""

__version__ = "0.1.0"

from .core import (
    bernstein_basis,
    bernstein_basis_matrix,
    bernstein_roots,
    bezier_to_power_coefficients,
    bezier_to_polynomial_expression,
    bezier_to_sympy_expressions,
    elevate_bezier_degree,
    evaluate_bezier,
    evaluate_bezier_derivative,
    integrate_bezier_area,
    integrate_bezier_area_exact,
    integrate_bezier,
    find_bezier_minimum,
)
from .fitter import BezierResult, fit_bezier, bezier_integrate
from .continuity import (
    ContinuityReport,
    PiecewiseBezierResult,
    check_continuity,
    enforce_continuity,
    check_spline_continuity,
    fit_piecewise_bezier,
)
from .landscape import (
    fit_loss_along_direction,
    fit_loss_along_pca_directions,
    fit_loss_barrier,
    principal_directions,
)
from .optimizers import (
    AdamOptimizer,
    LeastSquaresOptimizer,
    OptimizeResult,
    ScipyOptimizer,
    VariableProjectionOptimizer,
    build_basis_matrix,
    residual_jacobian,
)

__all__ = [
    "AdamOptimizer",
    "BezierResult",
    "ContinuityReport",
    "LeastSquaresOptimizer",
    "OptimizeResult",
    "PiecewiseBezierResult",
    "ScipyOptimizer",
    "VariableProjectionOptimizer",
    "bernstein_basis",
    "bernstein_basis_matrix",
    "bernstein_roots",
    "bezier_integrate",
    "bezier_to_power_coefficients",
    "bezier_to_polynomial_expression",
    "bezier_to_sympy_expressions",
    "build_basis_matrix",
    "check_continuity",
    "check_spline_continuity",
    "elevate_bezier_degree",
    "enforce_continuity",
    "evaluate_bezier",
    "evaluate_bezier_derivative",
    "find_bezier_minimum",
    "fit_bezier",
    "fit_loss_along_direction",
    "fit_loss_along_pca_directions",
    "fit_loss_barrier",
    "fit_piecewise_bezier",
    "integrate_bezier",
    "integrate_bezier_area",
    "integrate_bezier_area_exact",
    "principal_directions",
    "residual_jacobian",
    "__version__",
]
