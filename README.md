# bezier-fit

[![CI](https://github.com/ibeuler/Bezier-Curve-Fitting/actions/workflows/ci.yml/badge.svg)](https://github.com/ibeuler/Bezier-Curve-Fitting/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/bezier-fitting.svg)](https://pypi.org/project/bezier-fitting/)
[![Python versions](https://img.shields.io/pypi/pyversions/bezier-fitting.svg)](https://pypi.org/project/bezier-fitting/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

N-dimensional Bezier fitting for scientific computing and loss-landscape
exploration. The package evaluates curves, surfaces, and hypersurfaces through
one generalized parameter-axis pipeline,
fits sampled data with SciPy or Adam, supports adaptive control-point selection,
and exposes analytical evaluation, derivatives, and global minimum finding on
the constructed Bezier region.

> **Status:** Beta. The core API is tested and ready for use; minor breaking changes may still
> occur before v1.0.0.

## Features

- N-dimensional Bezier curve, surface, and hypersurface evaluation.
- Chord-length parameterization for non-uniform samples.
- Direct SVD (`gelsd`) and column-pivoted Householder QR linear least squares without normal equations.
- Box-constrained `L-BFGS-B` and `lsq_linear`, plus simplex variable projection (`optimize_parameters=True`).
- Adam optimization with a dependency-free NumPy backend.
- Optional PyTorch Adam backend.
- Pinned or free endpoints.
- Adaptive control-point selection.
- Principal-direction and PCA slices for high-dimensional loss landscapes.
- Analytical derivatives and bounded minimum finding.
- Explicit polynomial expressions for fitted Bezier coordinates.

### Fitting grids

`fit_bezier` accepts both curve samples shaped `(n_samples, dimensions)` and
regular surface or hypersurface samples shaped
`(n_1, ..., n_axes, dimensions)`. Grid axes are normalized independently to
`[0, 1]`; the fitted control grid is returned in the same shape as the input.
The grid path uses separable direct SVD/QR solvers (or optional bounded SciPy
optimizers) and the shared `evaluate_bezier` engine:

```python
from bezier_fit import fit_bezier

result = fit_bezier(surface_samples, degrees=(5, 5), method="svd")
surface = result.evaluate((u_values, v_values))
```

For grids, `result.error` is the reconstruction RMSE on the supplied sample
grid. Grid fitting initializes its control grid from the samples;
`pin_endpoints` is curve-specific because a multi-axis object has
boundary faces rather than one first and last point. Curve-only helpers such as
stationary-root enumeration remain available
on one-dimensional fitted curves; use `find_bezier_minimum` for a fitted
surface or hypersurface.

## Installation

The PyPI distribution name is `bezier-fitting`, and the Python import package is `bezier_fit`:

```bash
python -m pip install bezier-fitting
```

For the current checkout:

```bash
python -m pip install -e .
```

Install notebook and plotting tools:

```bash
python -m pip install -e ".[dev]"
```

Enable the optional PyTorch backend:

```bash
python -m pip install "bezier-fitting[torch]"
```

The default Adam backend is NumPy and does not require PyTorch.

Install the optional SymPy helper for explicit analytical expressions:

```bash
python -m pip install "bezier-fitting[symbolic]"
```

## Quick start

```python
import numpy as np
from bezier_fit import fit_bezier

x = np.linspace(-2, 2, 100)
points = np.column_stack((x, np.sin(x)))

result = fit_bezier(
    points,
    method="svd",
    n_control_points=7,
    adaptive=False,
    pin_endpoints=True,
)

t = np.linspace(0, 1, 300)
curve = result.evaluate(t)
derivative = result.evaluate_derivative(t)
best_t, minimum_point = result.find_minimum(target_dim=1)

print(result.error)
print(minimum_point)
```

`find_minimum` enumerates every real root of the analytical derivative of the
selected Bezier coordinate in `t ∈ [0, 1]`, adds both interval endpoints, and
compares the coordinate value at every candidate. Therefore it returns the
global minimum of that fitted Bezier coordinate over the constructed region,
up to floating-point root-solving tolerance. Use
`result.find_stationary_points(target_dim=1)` to inspect the complete set of
interior stationary parameters. This guarantee applies to the fitted Bezier
approximation; it cannot guarantee the minimum of an unknown original
function between or outside sampled points.

`result.control_points` contains the optimized control polygon,
`result.t_values` contains the chord-length parameters used for the samples,
and `result.opt_result` contains optimizer status and evaluation information.

To obtain actual SymPy expressions for the fitted curve:

```python
x_expr, y_expr = result.analytical_expression(variable="t")
print("x(t) =", x_expr)
print("y(t) =", y_expr)
```

`result.analytical_expression()` returns actual SymPy expressions in the power
basis. They can be passed to `sympy.diff`, `sympy.integrate`, and `sympy.expand`.
The curve itself is still evaluated and integrated robustly in the Bernstein
basis. This distinction matters for high-degree fits: power-basis expressions
are useful for inspection and symbolic manipulation, but can be ill-conditioned
for direct floating-point evaluation or integration.

## Adaptive fitting

```python
result = fit_bezier(
    points,
    method="svd",
    adaptive=True,
    tol=1e-3,
    n_min=3,
    n_max=20,
    pin_endpoints=True,
)
```

The fitter increases the number of control points until the requested RMSE is
met or `n_max` is reached.

## Adam backends

```python
result = fit_bezier(
    points,
    method="adam",
    adaptive=False,
    n_control_points=7,
    backend="numpy",
    lr=0.03,
    max_iter=4000,
)
```

`backend="auto"` uses PyTorch when available and otherwise falls back to NumPy.
Use `backend="torch"` to require PyTorch explicitly.

## Loss-landscape slices

For large parameter spaces, one-dimensional slices are more practical than an
exponential-size multi-parameter surface:

```python
from bezier_fit import fit_loss_along_direction

loss = lambda weights: np.sum((weights - 0.25) ** 2)
center = np.zeros(5)
direction = np.array([1, 0, 0, 0, 0])

result, offsets, parameter_vectors = fit_loss_along_direction(
    loss,
    center,
    direction,
    span=(-2, 2),
    n_samples=100,
    fit_kwargs={"method": "svd", "adaptive": True},
)
```

Use `fit_loss_along_pca_directions` for slices along PCA directions estimated
from sampled parameter vectors.

## Divide-and-Conquer Composite Integration

For fast composite numerical integration using local degree-`n` panel SVD fits and exact Bernstein weights (`O(h^(n+1))` scaling on smooth integrands):

```python
from bezier_fit import bezier_integrate

# Callable integrand
val = bezier_integrate(lambda x: np.sin(x), a=0.0, b=np.pi, degree=8, n_subdivisions=10)
print("Integral:", val)

# Discrete noisy data (filters noise via L2 Bernstein projection)
val_data = bezier_integrate(noisy_xy_data, degree=8, n_subdivisions=10)
```

## Continuity Checks and Piecewise Bezier Splines

Ensure `C0` (position), `C1` (velocity/tangent), `C2` (acceleration/curvature), and `C3` (jerk) continuity across adjacent segments or fit a global composite spline:

```python
from bezier_fit import (
    check_continuity,
    enforce_continuity,
    fit_piecewise_bezier,
)

# Check continuity between two adjacent control polygons
report = check_continuity(cp1, cp2, order=2, h1=1.0, h2=1.0, tol=1e-5)
print("C2 Continuous:", report.is_continuous)
print("Errors:", report.errors)

# Enforce continuity (forward, backward, or symmetric)
cp1_smooth, cp2_smooth = enforce_continuity(cp1, cp2, order=2, mode="forward")

# Fit composite piecewise Bezier spline with exact linear C0-C3 constraints (nullspace QR/SVD)
spline = fit_piecewise_bezier(
    waypoints,
    n_segments=4,
    degree=5,
    continuity=2, # C2 acceleration-continuous
    pin_endpoints=True,
)
eval_pos = spline.evaluate(t_eval)
eval_acc = spline.evaluate_derivative(t_eval, order=2)
```

## 3D Regular Grid Surface Reconstruction

Fit compact, differentiable tensor-product Bezier surfaces to regular 3D surface grids `(n_u, n_v, 3)`:

```python
from bezier_fit import fit_bezier, evaluate_bezier

# cloud_data has shape (n_u, n_v, 3)
fit_surf = fit_bezier(cloud_data, degrees=(5, 5), method="svd")
print("Control Grid:", fit_surf.control_points.shape) # e.g. (6, 6, 3)

# Dense surface evaluation and analytical normals
u_dense = np.linspace(0, 1, 100)
v_dense = np.linspace(0, 1, 100)
surf_dense = evaluate_bezier(fit_surf.control_points, u_dense, v_dense)
```

## Unified Bezier objects

```python
from bezier_fit import evaluate_bezier

control_grid = np.zeros((4, 4, 3))
surface_points = evaluate_bezier(
    control_grid,
    np.linspace(0, 1, 50),
    np.linspace(0, 1, 50),
)
```

The control-grid shape is `(n_u, n_v, ..., output_dimension)`. A 1D curve is
the same representation with one parameter axis `(n_t, output_dimension)`.
`evaluate_bezier` automatically handles one or more parameter axes, so curves,
surfaces, and hypersurfaces follow exactly the same pipeline.

For higher-dimensional analytical workflows, the library provides:

```python
from bezier_fit import (
    bezier_to_sympy_expressions,
    integrate_bezier,
    find_bezier_minimum,
)

expressions = bezier_to_sympy_expressions(
    control_grid,
    variables=("u", "v"),
)
integral = integrate_bezier(control_grid, output_dim=2)
minimum = find_bezier_minimum(control_grid, output_dim=2)
```

These APIs work for curves, surfaces, and higher-dimensional Bezier objects.
Expressions are generated as SymPy objects, integration is an analytical
Bernstein-basis sum over `[0, 1]^n`, and minimum search uses SciPy SHGO over
the fitted parameter cube. Sampled numerical integration in the example is
only an independent baseline.

## Examples

All example notebooks live in the repository under
[`examples/`](https://github.com/ibeuler/Bezier-Curve-Fitting/tree/main/examples)
and save generated figures to `plots/examples/` (keeping report benchmark plots
in `plots/` intact):

- [`examples/bcf_analytical.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_analytical.ipynb):
  Direct SVD fitting, SymPy and power-basis expressions, analytical 1st/2nd
  derivatives vs. finite differences, residual-verified stationary points,
  closed-interval minima, and exact rational area comparison.
- [`examples/bcf_minima.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_minima.ipynb):
  Adaptive interior minimum search, closed-interval `{0, 1}` endpoint checks,
  and `fit_loss_barrier` verification of surrogate peaks on the true loss.
- [`examples/bcf_integrate.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_integrate.ipynb):
  Comparison of `trapezoid`, `simpson`, single-curve Bezier, and composite
  `bezier_integrate`, explicitly separating model approximation error from
  floating-point formula error via `integrate_bezier_area_exact`.
- [`examples/bcf_DandC_integrate.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_DandC_integrate.ipynb):
  Composite `bezier_integrate` benchmark across 10 test integrals and a
  subdivision convergence sweep against SciPy `quad`.
- [`examples/bcf_higher_dimention.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_higher_dimention.ipynb):
  Separable SVD tensor-product fitting for quadratic and wave surfaces
  (analytical surface normals, integrals, and minima) plus a 3-axis scalar
  field.
- [`examples/bcf_continuity_and_pointcloud.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/bcf_continuity_and_pointcloud.ipynb):
  Nullspace QR/SVD piecewise `C2`/`C3` trajectory splines (also plotting speed,
  acceleration, and jerk) and low-degree `(5, 5)` denoising of a noisy `25 x 25`
  elevation scan (saves `plots/bcf_continuity_and_pointcloud.png`).
- [`examples/compare_reference_and_library.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/compare_reference_and_library.ipynb):
  Complete 1D walkthrough covering direct `svd`/`qr`, box-constrained
  `lsq_linear` (`y >= 0`), simplex variable projection
  (`optimize_parameters=True`), and binary-search adaptive fitting (saves
  `plots/01_input_data.png` through `plots/05_adaptive_fit.png`).
- [`examples/integrate_fitted_bezier_curve.ipynb`](https://github.com/ibeuler/Bezier-Curve-Fitting/blob/main/examples/integrate_fitted_bezier_curve.ipynb):
  End-to-end engineering showcase (closed 2D profile area, 3D helix tangents,
  and 2D thermal response surface) with an API quick-reference table.

The reported RMSE summarizes the average pointwise error in the same units as
the input coordinates. Fitted minima and integrals apply to the constructed
Bezier approximation; evaluate candidate extrema back on the original function
when an analytical or callable objective is available.

## Development and release

Build the source distribution and wheel:

```bash
python -m pip install -e ".[dev]"
python -m build
```

Check the generated artifacts:

```bash
python -m twine check dist/*
```

Upload to TestPyPI first:

```bash
python -m twine upload --repository testpypi dist/*
```

After verification, upload to PyPI:

```bash
python -m twine upload dist/*
```

Before each release, increment `version` in `pyproject.toml`, build fresh
artifacts, and verify the package in a clean virtual environment.
