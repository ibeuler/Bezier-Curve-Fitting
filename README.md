# bezier-fit

N-dimensional Bezier fitting for scientific computing and loss-landscape
exploration. The package evaluates curves, surfaces, and hypersurfaces through
one generalized parameter-axis pipeline,
fits sampled data with SciPy or Adam, supports adaptive control-point selection,
and exposes analytical evaluation, derivatives, and global minimum finding on
the constructed Bezier region.

> **Status:** Alpha. The public API is usable, but breaking changes may still
> occur before the first stable release.

## Features

- N-dimensional Bezier curve, surface, and hypersurface evaluation.
- Chord-length parameterization for non-uniform samples.
- SciPy optimization, including L-BFGS-B.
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
The grid path uses SciPy optimizers and the shared `evaluate_bezier` engine:

```python
from bezier_fit import fit_bezier

result = fit_bezier(surface_samples, method="L-BFGS-B")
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

```bash
python -m pip install bezier-fit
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
python -m pip install "bezier-fit[torch]"
```

The default Adam backend is NumPy and does not require PyTorch.

Install the optional SymPy helper for explicit analytical expressions:

```bash
python -m pip install "bezier-fit[symbolic]"
```

## Quick start

```python
import numpy as np
from bezier_fit import fit_bezier

x = np.linspace(-2, 2, 100)
points = np.column_stack((x, np.sin(x)))

result = fit_bezier(
    points,
    method="L-BFGS-B",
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
    method="L-BFGS-B",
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
    fit_kwargs={"method": "L-BFGS-B", "adaptive": True},
)
```

Use `fit_loss_along_pca_directions` for slices along PCA directions estimated
from sampled parameter vectors.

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

Open [`examples/bcf_minima.ipynb`](examples/bcf_minima.ipynb) for a compact
minima workflow showing sampled data, the optimized control polygon, the
fitted Bezier curve, all stationary points, and the global fitted minimum.

Open [`examples/bcf_integrate.ipynb`](examples/bcf_integrate.ipynb) for a
complete sampled-function integration workflow. It defines an objective,
fits its samples, compares callable quadrature with trapezoidal and Simpson
integration of the samples, integrates the fitted Bezier curve analytically,
and visualizes the areas and stationary points.

Open [`examples/bcf_analytical.ipynb`](examples/bcf_analytical.ipynb) to see
how a fitted curve can be represented as explicit parametric polynomials
`x(t)` and `y(t)`. The example displays the coefficients, differentiates the
fitted expression, enumerates stationary points, finds the global fitted
minimum, and computes the signed parametric area. This is useful when the
fitted curve must be evaluated, differentiated, integrated, or inspected as a
continuous analytical model rather than as sampled data.

Open [`examples/bcf_higher_dimention.ipynb`](examples/bcf_higher_dimention.ipynb)
for complementary surface and hypersurface workflows. It uses the same
generalized evaluator as the curve pipeline, compares analytical
Bernstein-basis integrals with sampled trapezoidal baselines, visualizes a
surface, finds fitted-region minima, and prints explicit low-degree
multi-parameter expressions.

The integration example reports three conventional baselines:

- `quad` integrates the original callable directly and serves as the numerical
  reference when the callable is available.
- The trapezoidal rule integrates the sampled points using straight line
  segments.
- Simpson integration uses piecewise quadratic interpolation of the samples.

It then computes the Bezier area from the analytical parametric representation:
`integral y dx = integral y(t) x'(t) dt`. The notebook constructs the SymPy
expressions returned by `result.analytical_expression()`, differentiates
`x(t)`, and integrates the resulting symbolic expression. It also compares
that value with `integrate_bezier_area`, which performs the same mathematical
integral directly in the Bernstein basis and is more numerically stable for
high-degree adaptive curves. Finally, it checks the result with quadrature over
the Bezier parameter. The curve, surface, and hypersurface examples all use
the same generalized Bernstein basis-contraction pipeline.
Differences between the Bezier area and `quad(original)` measure approximation
error from sampling and curve fitting; differences between the sampled rules
measure discretization error.

[`examples/bcf_DandC_integrate.ipynb`](examples/bcf_DandC_integrate.ipynb) is a
placeholder for a future divide-and-conquer example using the new library
methods.

When the notebook is run, it creates a `plots/` directory in the project root
and saves these PNG files:

- The `bcf_integrate.ipynb` integration example saves
  `bcf_integrate_samples.png`, `bcf_integrate_fit.png`, and
  `bcf_integrate_area_comparison.png`.
- The `bcf_analytical.ipynb` example saves
  `bcf_analytical_fit.png` and `bcf_analytical_stationary_points.png`.
- The `bcf_higher_dimention.ipynb` example saves
  `bcf_higher_dimension_surface.png`.
- `01_input_data.png` shows the sampled points and their connected path.
- `02_fitted_bezier_and_control_points.png` shows the optimized control
  polygon, fitted curve, data points, and pinned endpoints.
- `03_fitting_residuals.png` shows pointwise residual size and its
  distribution. Smaller residuals indicate a closer fit.
- `04_derivative_and_minimum.png` shows the fitted minimum and analytical
  derivatives with respect to the curve parameter.
- `05_adaptive_fit.png` shows the result of selecting the control-point count
  automatically.

For the sample curve in the notebook, a good fit is indicated by a smooth
Bezier curve following the data, a control polygon that spans the curve
without excessive oscillation, and residuals concentrated close to zero.
The reported RMSE summarizes the average pointwise error; it is expressed in
the same units as the input coordinates. The fitted minimum is a minimum of
the selected output coordinate of the analytical curve, not a guarantee about
an unsampled region of the original function. Adaptive fitting increases the
number of control points until the requested RMSE tolerance is reached or the
configured maximum is met.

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
#   B e z i e r - C u r v e - F i t t i n g  
 