import numpy as np
import pytest
from bezier_fit import (
    fit_bezier,
    bezier_integrate,
    fit_loss_barrier,
    integrate_bezier_area,
)


def test_bezier_polynomial_exactness_degree():
    # polynomial of degree 3 on [0, 2]: x^3 - 2x^2 + 5x - 1
    # exact analytical integral is 20/3 = 6.666666666666667
    exact_area = 20.0 / 3.0
    poly_func = lambda x: x**3 - 2.0 * x**2 + 5.0 * x - 1.0

    # single interval (n_subdivisions=1) with degree=3 achieves machine precision
    computed_area = bezier_integrate(poly_func, 0.0, 2.0, degree=3, n_subdivisions=1)
    assert abs(computed_area - exact_area) < 1e-14


def test_bezier_integrate_dandc_callable():
    # integral of exp(x) on [0, 1] is e - 1
    exact_val = np.e - 1.0
    val = bezier_integrate(np.exp, 0.0, 1.0, degree=6, n_subdivisions=5)
    assert abs(val - exact_val) < 1e-11


def test_bezier_integrate_dandc_discrete_data():
    x = np.linspace(0.0, np.pi, 200)
    y = np.sin(x)
    data = np.column_stack((x, y))

    # integral of sin(x) on [0, pi] is 2.0
    val = bezier_integrate(data, degree=4, n_subdivisions=8)
    assert abs(val - 2.0) < 1e-3


def test_fit_loss_barrier_with_bezier():
    # 2D quadratic valley with barrier peak
    def simple_loss(w):
        return float(np.sum(w**2) + 2.0 * np.exp(-10.0 * np.sum((w - 0.5)**2)))

    w_start = np.array([0.0, 0.0])
    w_end = np.array([1.0, 1.0])

    barrier_info = fit_loss_barrier(
        simple_loss,
        w_start,
        w_end,
        n_samples=50,
        n_control_points=9,
    )

    assert barrier_info["peak_loss"] > simple_loss(w_start)
    assert barrier_info["barrier_integral"] > 0.0
    assert len(barrier_info["result"].control_points) == 9

