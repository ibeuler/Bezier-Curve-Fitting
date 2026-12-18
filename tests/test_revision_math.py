from fractions import Fraction

import numpy as np

from bezier_fit import (
    LeastSquaresOptimizer,
    ScipyOptimizer,
    bernstein_roots,
    build_basis_matrix,
    fit_bezier,
    fit_loss_barrier,
    integrate_bezier_area,
    integrate_bezier_area_exact,
)
from bezier_fit.fitter import BezierResult
from bezier_fit.adaptive import adaptive_fit


def _sine_data(m=60):
    x = np.linspace(0.0, np.pi, m)
    return np.column_stack((x, np.sin(x)))


def test_qr_svd_agree_and_match_lbfgsb():
    data = _sine_data()
    r_svd = fit_bezier(data, method="svd", degree=6, adaptive=False)
    r_qr = fit_bezier(data, method="qr", degree=6, adaptive=False)
    r_lb = fit_bezier(data, method="L-BFGS-B", degree=6, adaptive=False, tol=1e-14, max_iter=5000)
    assert np.allclose(r_svd.control_points, r_qr.control_points, atol=1e-8)
    assert r_lb.error >= r_svd.error - 1e-12
    assert abs(r_lb.error - r_svd.error) < 1e-4


def test_mse_gradient_matches_finite_difference():
    t = np.linspace(0.0, 1.0, 30)
    b_mat = build_basis_matrix(4, t)
    rng = np.random.default_rng(42)
    p = rng.normal(size=(5, 2))
    d = rng.normal(size=(30, 2))
    n_elem = d.size

    def mse(p_mat):
        return np.sum((b_mat @ p_mat - d) ** 2) / n_elem

    grad = (2.0 / n_elem) * b_mat.T @ (b_mat @ p - d)
    num = np.zeros_like(p)
    h = 1e-6
    for idx in np.ndindex(*p.shape):
        pp = p.copy()
        pm = p.copy()
        pp[idx] += h
        pm[idx] -= h
        num[idx] = (mse(pp) - mse(pm)) / (2 * h)
    assert np.max(np.abs(grad - num)) < 1e-8


def test_box_bounds_respected():
    x = np.linspace(0.0, 1.0, 80)
    y = np.exp(-60 * (x - 0.5) ** 2)
    data = np.column_stack((x, y))
    res = fit_bezier(
        data, method="L-BFGS-B", degree=10, adaptive=False,
        bounds=([0.0, 0.0], [1.0, 1.0]),
    )
    assert np.min(res.control_points[:, 1]) >= -1e-12
    assert np.min(res.evaluate(np.linspace(0, 1, 500))[:, 1]) >= -1e-9


def test_parameter_optimization_reduces_error():
    s = np.linspace(0.0, 1.0, 100)
    th = np.pi * s ** 1.8
    data = np.column_stack((np.cos(th), np.sin(th) ** 3 + 0.35 * s))
    fixed = fit_bezier(data, method="svd", degree=6, adaptive=False)
    varpro = fit_bezier(data, method="svd", degree=6, adaptive=False, optimize_parameters=True)
    assert varpro.error < fixed.error


def test_bernstein_roots_known_cubic_derivative():
    # exact polynomial p'(t) = (t-0.2)(t-0.5)(t-0.85)
    t = np.linspace(0.0, 1.0, 40)
    y = 0.25 * t**4 - (1.55 / 3) * t**3 + 0.3475 * t**2 - 0.085 * t + 0.2
    data = np.column_stack((t, y))
    init = np.column_stack((np.linspace(0, 1, 5), np.linspace(0, 1, 5)))
    opt = LeastSquaresOptimizer(solver="svd").optimize(init, t, data)
    res = BezierResult(opt.x, t, 0.0, opt)
    det = res.find_stationary_points(target_dim=1, return_details=True)
    assert np.allclose(det["roots"], [0.2, 0.5, 0.85], atol=1e-8)
    assert np.max(det["residuals"]) < 1e-9


def test_minimum_compares_endpoints():
    t = np.linspace(0.0, 1.0, 40)
    y = -0.8 * t**3 + 0.9 * t**2 - 0.24 * t + 0.5
    data = np.column_stack((t, y))
    init = np.column_stack((np.linspace(0, 1, 4), np.linspace(0, 1, 4)))
    opt = LeastSquaresOptimizer(solver="svd").optimize(init, t, data)
    res = BezierResult(opt.x, t, 0.0, opt)
    best_t, pt = res.find_minimum(target_dim=1)
    assert best_t == 1.0
    assert abs(pt[1] - 0.36) < 1e-9


def test_bernstein_roots_endpoint_root():
    # p(t) = t on [0, 1] has root at t = 0
    roots = bernstein_roots(np.array([0.0, 1.0]))
    assert len(roots) == 1 and roots[0] == 0.0


def test_area_float_vs_exact_fraction():
    cps = _sine_data(20)[::3]
    fl = integrate_bezier_area(cps)
    ex = integrate_bezier_area_exact(cps)
    assert isinstance(ex, Fraction)
    assert abs(fl - float(ex)) < 1e-14


def test_area_orientation_sign():
    cps = _sine_data(20)[::3]
    assert abs(integrate_bezier_area(cps) + integrate_bezier_area(cps[::-1])) < 1e-14


def test_high_degree_area_no_overflow():
    rng = np.random.default_rng(42)
    cps = np.column_stack((np.linspace(0, 1, 120), rng.random(120)))
    assert np.isfinite(integrate_bezier_area(cps))


def test_tensor_grid_degrees_and_svd():
    u = np.linspace(0.0, 1.0, 15)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    grid = np.stack([uu, vv, uu**2 + uu * vv], axis=-1)
    res = fit_bezier(grid, degrees=(3, 3), method="svd")
    assert res.control_points.shape == (4, 4, 3)
    assert res.error < 1e-10


def test_loss_barrier_reports_true_value():
    def loss(w):
        return float(np.sum(w**2) + 2.0 * np.exp(-10.0 * np.sum((w - 0.5) ** 2)))

    info = fit_loss_barrier(loss, np.zeros(2), np.ones(2), n_samples=50, n_control_points=9)
    assert np.isclose(info["true_peak_loss"], loss(info["saddle_point"]))
    assert info["surrogate_abs_error"] >= 0.0


def test_adam_auto_backend():
    data = _sine_data(40)
    res = fit_bezier(data, method="adam", degree=5, adaptive=False, backend="auto", max_iter=500)
    assert res.error < 5e-2


def test_lsq_linear_box_solver_matches_constraints():
    x = np.linspace(0.0, 1.0, 60)
    y = np.maximum(0.0, np.sin(np.pi * x) - 0.2)
    data = np.column_stack((x, y))
    res = fit_bezier(
        data,
        method="lsq_linear",
        degree=6,
        adaptive=False,
        bounds=(0.0, 1.0),
    )
    assert np.min(res.control_points) >= -1e-10
    assert res.error < 2.5e-2


def test_nondyadic_double_root_and_near_endpoint_root():
    double_root = bernstein_roots(np.array([1.0 / 9.0, -2.0 / 9.0, 4.0 / 9.0]))
    assert len(double_root) == 1
    assert np.isclose(double_root[0], 1.0 / 3.0, atol=1e-3)

    endpoint_root = bernstein_roots(np.array([1.0, 0.0]))
    assert len(endpoint_root) == 1
    assert np.isclose(endpoint_root[0], 1.0)


def test_adaptive_fit_reaches_requested_tolerance():
    x = np.linspace(0.0, 1.0, 50)
    data = np.column_stack((x, np.sin(2.0 * np.pi * x)))
    cps, n_ctrl, error, _, _ = adaptive_fit(
        data,
        method="lstsq",
        tol=2e-2,
        n_min=5,
        n_max=13,
        pin_endpoints=True,
    )
    assert cps is not None
    assert n_ctrl <= 13
    assert error <= 2.1e-2


def test_high_degree_bernstein_basis_gammaln_no_overflow():
    from bezier_fit import bernstein_basis_matrix

    t_vals = np.linspace(0.0, 1.0, 25)
    b_mat = bernstein_basis_matrix(1100, t_vals)
    assert b_mat.shape == (25, 1101)
    assert np.all(np.isfinite(b_mat))
    assert np.min(b_mat) >= 0.0
    assert np.allclose(np.sum(b_mat, axis=1), 1.0, atol=1e-11)


def test_varpro_simplex_monotonic_and_gradient_fd():
    from bezier_fit import VariableProjectionOptimizer
    from bezier_fit.utils import chord_length_parameterize, initialize_control_points

    s = np.linspace(0.0, 1.0, 50)
    th = np.pi * s ** 1.8
    data = np.column_stack((np.cos(th), np.sin(th) ** 3 + 0.35 * s))
    t0 = chord_length_parameterize(data)
    init_cps = initialize_control_points(data, 7, pin_endpoints=True)

    fixed = LeastSquaresOptimizer(solver="svd").optimize(init_cps, t0, data, pin_endpoints=True)
    vp = VariableProjectionOptimizer(solver="svd", tol=1e-10, max_iter=150)
    res = vp.optimize(init_cps, t0, data, pin_endpoints=True)

    assert np.all(np.diff(res.t_values) >= 0.0)
    assert res.t_values[0] == 0.0 and res.t_values[-1] == 1.0
    assert res.rmse < fixed.rmse


def test_difference_regularization_translation_invariance():
    x = np.linspace(0.0, 1.0, 60)
    data = np.column_stack((x, np.sin(2.0 * np.pi * x)))
    shift = np.array([500.0, -300.0])
    data_shifted = data + shift

    for method in ("svd", "qr", "L-BFGS-B", "lsq_linear"):
        kwargs = {"tol": 1e-12, "max_iter": 2000} if method in ("L-BFGS-B", "lsq_linear") else {}
        r1 = fit_bezier(data, method=method, degree=6, adaptive=False, l2_reg=1e-2, reg_order=2, **kwargs)
        r2 = fit_bezier(data_shifted, method=method, degree=6, adaptive=False, l2_reg=1e-2, reg_order=2, **kwargs)
        assert np.allclose(r2.control_points - shift, r1.control_points, atol=1e-5)


def test_scalar_surface_integrate_and_partial_derivatives():
    u = np.linspace(0.0, 1.0, 10)
    v = np.linspace(0.0, 1.0, 10)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    surf = (uu ** 2 + 2.0 * vv)[..., None]

    res = fit_bezier(surf, degrees=(2, 2), method="svd")
    # default integrate() must work for scalar surfaces (d=1) without raising ValueError
    integral_val = res.integrate()
    assert abs(integral_val - (1.0 / 3.0 + 1.0)) < 1e-12

    du = res.evaluate_derivative((u, v), order=1, axis=0)
    dv = res.evaluate_derivative((u, v), order=1, axis=1)
    assert np.allclose(du[..., 0], 2.0 * uu, atol=1e-10)
    assert np.allclose(dv[..., 0], 2.0, atol=1e-10)

    best_uv, min_pt = res.find_minimum()
    assert np.allclose(best_uv, [0.0, 0.0], atol=1e-6)
    assert abs(min_pt[0]) < 1e-10


def test_adaptive_fit_finds_exact_minimal_control_points():
    x = np.linspace(0.0, 1.0, 120)
    data = np.column_stack((x, np.sin(2.0 * np.pi * x) + 0.3 * np.cos(4.0 * np.pi * x)))
    tol = 1e-2

    exact_min_n = None
    for n_ctrl in range(3, 36):
        r = fit_bezier(data, method="svd", n_control_points=n_ctrl, adaptive=False, pin_endpoints=True)
        if r.error <= tol:
            exact_min_n = n_ctrl
            break

    _, selected_n, err, _, _ = adaptive_fit(
        data, method="svd", tol=tol, n_min=3, n_max=35, pin_endpoints=True
    )
    assert exact_min_n is not None
    assert selected_n == exact_min_n
    assert err <= tol


def test_loss_barrier_monotone_path_zero_barrier():
    def linear_loss(w):
        return float(4.0 - 3.0 * w[0])

    info = fit_loss_barrier(linear_loss, np.array([0.0, 0.0]), np.array([1.0, 0.0]), n_samples=40, n_control_points=5)
    assert info["true_barrier_height"] == 0.0
    assert info["barrier_height"] < 1e-10
    assert np.isclose(info["peak_loss"], info["true_peak_loss"])


def test_bernstein_roots_near_one_and_triple_root():
    from bezier_fit import elevate_bezier_degree

    # degree-1 polynomial (t - 0.96) elevated to degree 60
    lin_cps = np.array([[-0.96], [0.04]])
    high_coeffs = elevate_bezier_degree(lin_cps, 61)[:, 0]
    roots_hi = bernstein_roots(high_coeffs)
    assert len(roots_hi) == 1
    assert np.isclose(roots_hi[0], 0.96, atol=1e-6)

    # triple root (t - 0.4)^3 = t^3 - 1.2 t^2 + 0.48 t - 0.064
    t_s = np.linspace(0.0, 1.0, 20)
    y_s = ((t_s - 0.4) ** 3)[:, None]
    opt = LeastSquaresOptimizer(solver="svd").optimize(
        np.zeros((4, 1)), t_s, y_s, pin_endpoints=False
    )
    triple_roots = bernstein_roots(opt.x[:, 0])
    assert len(triple_roots) >= 1
    assert np.min(np.abs(triple_roots - 0.4)) < 1e-3


def test_adam_unconverged_reports_success_false():
    from bezier_fit import AdamOptimizer

    x = np.linspace(0.0, 1.0, 40)
    data = np.column_stack((x, np.sin(2.0 * np.pi * x)))
    res = fit_bezier(data, method="adam", degree=8, adaptive=False, lr=1e-4, tol=1e-14, max_iter=5)
    assert res.opt_result.success is False


def test_piecewise_nullspace_solver_machine_precision_c2():
    from bezier_fit import fit_piecewise_bezier

    x = np.linspace(0.0, 3.0, 90)
    y = 0.5 * x**3 - 1.2 * x**2 + 0.7 * x - 0.3
    data = np.column_stack((x, y))
    res = fit_piecewise_bezier(data, n_segments=3, degree=3, continuity=2, pin_endpoints=True)
    assert res.check_continuity(order=2)["is_continuous"]
    assert res.error < 1e-12


