import numpy as np
import pytest
from bezier_fit import (
    bernstein_basis,
    bernstein_roots,
    elevate_bezier_degree,
    evaluate_bezier,
    evaluate_bezier_derivative,
    fit_bezier,
    integrate_bezier_area,
    integrate_bezier,
)


def test_bernstein_partition_of_unity():
    t = np.linspace(0.0, 1.0, 50)
    for n in [1, 2, 5, 10]:
        basis_sum = np.sum([bernstein_basis(n, i, t) for i in range(n + 1)], axis=0)
        assert np.allclose(basis_sum, 1.0)


def test_fit_bezier_scipy_and_stationary():
    x = np.linspace(0.0, np.pi, 50)
    y = np.sin(x)
    data = np.column_stack((x, y))

    res = fit_bezier(data, n_control_points=7, pin_endpoints=True, adaptive=False)
    assert res.error < 1e-2

    # stationary point should be near pi / 2
    roots = res.find_stationary_points(target_dim=1)
    assert len(roots) >= 1
    t_mid = roots[np.argmin(np.abs(roots - 0.5))]
    assert abs(t_mid - 0.5) < 0.05


def test_fit_bezier_lstsq_and_adam():
    x = np.linspace(0.0, np.pi, 50)
    y = np.sin(x)
    data = np.column_stack((x, y))

    res_scipy = fit_bezier(data, method="L-BFGS-B", n_control_points=7, pin_endpoints=True, adaptive=False)
    res_lstsq = fit_bezier(data, method="lstsq", n_control_points=7, pin_endpoints=True, adaptive=False)
    assert res_lstsq.error < 1e-2
    assert np.isclose(res_lstsq.error, res_scipy.error, atol=1e-6)

    res_adam = fit_bezier(data, method="adam", n_control_points=7, pin_endpoints=True, adaptive=False, max_iter=800)
    assert res_adam.error < 2e-2


def test_degree_elevation_preserves_curve():
    cps = np.array([[0.0, 0.0], [0.3, 1.2], [0.7, -0.8], [1.0, 0.5]])
    t = np.linspace(0.0, 1.0, 40)
    orig_eval = evaluate_bezier(cps, t)
    elevated_cps = elevate_bezier_degree(cps, 8)
    elevated_eval = evaluate_bezier(elevated_cps, t)
    assert np.allclose(orig_eval, elevated_eval, atol=1e-12)


def test_bezier_surface_integration_and_grid_fit():
    # 2d unit surface with constant 1.0 has integral 1.0
    cps = np.ones((3, 3, 1))
    integral_val = integrate_bezier(cps, output_dim=0)
    assert np.isclose(integral_val, 1.0)

    u = np.linspace(0.0, 1.0, 5)
    v = np.linspace(0.0, 1.0, 5)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    grid_data = np.stack([uu, vv, uu**2 + vv**2], axis=-1)
    grid_res = fit_bezier(grid_data)
    assert grid_res.error < 1e-4

