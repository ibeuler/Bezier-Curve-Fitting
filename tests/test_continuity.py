import numpy as np
import pytest
from bezier_fit import (
    ContinuityReport,
    PiecewiseBezierResult,
    check_continuity,
    enforce_continuity,
    check_spline_continuity,
    fit_piecewise_bezier,
)


def test_c0_continuity_detection():
    cp1 = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])
    cp2 = np.array([[1.0, 0.0], [1.5, -1.0], [2.0, 0.0]])
    rep = check_continuity(cp1, cp2, order=0)
    assert rep.is_continuous
    assert rep.max_order == 0

    cp2_broken = np.array([[1.1, 0.0], [1.5, -1.0], [2.0, 0.0]])
    rep_broken = check_continuity(cp1, cp2_broken, order=0)
    assert not rep_broken.is_continuous


def test_c1_continuity_enforcement_modes():
    cp1 = np.array([[0.0, 0.0], [0.3, 0.8], [0.7, 1.2], [1.0, 0.5]])
    cp2 = np.array([[1.2, 0.3], [1.4, -0.5], [1.7, 0.2], [2.0, 0.0]])

    for mode in ("forward", "backward", "symmetric"):
        p_new, q_new = enforce_continuity(cp1, cp2, order=1, h1=1.0, h2=1.0, mode=mode)
        rep = check_continuity(p_new, q_new, order=1, h1=1.0, h2=1.0)
        assert rep.is_continuous
        assert rep.max_order == 1


def test_c2_continuity_enforcement_nonuniform_knots():
    cp1 = np.array([[0.0, 0.0], [0.2, 0.5], [0.6, 0.9], [1.0, 0.4]])
    cp2 = np.array([[1.0, 0.4], [1.3, 0.1], [1.7, -0.3], [2.5, 0.0]])

    for mode in ("forward", "backward", "symmetric"):
        p_new, q_new = enforce_continuity(cp1, cp2, order=2, h1=1.0, h2=1.5, mode=mode)
        rep = check_continuity(p_new, q_new, order=2, h1=1.0, h2=1.5)
        assert rep.is_continuous
        assert rep.max_order == 2


def test_c3_continuity_enforcement():
    cp1 = np.array([[0.0, 0.0], [0.2, 0.4], [0.5, 0.8], [0.8, 0.6], [1.0, 0.2]])
    cp2 = np.array([[1.0, 0.2], [1.2, -0.1], [1.5, -0.4], [1.8, 0.1], [2.0, 0.5]])

    p_new, q_new = enforce_continuity(cp1, cp2, order=3, h1=1.0, h2=1.0, mode="symmetric")
    rep = check_continuity(p_new, q_new, order=3, h1=1.0, h2=1.0)
    assert rep.is_continuous
    assert rep.max_order == 3


def test_check_spline_continuity_chain():
    s1 = np.array([[0.0, 0.0], [0.3, 0.5], [0.7, 0.5], [1.0, 0.0]])
    s2 = np.array([[1.0, 0.0], [1.3, -0.5], [1.7, -0.5], [2.0, 0.0]])
    s3 = np.array([[2.0, 0.0], [2.3, 0.5], [2.7, 0.5], [3.0, 0.0]])

    s1, s2 = enforce_continuity(s1, s2, order=2, mode="forward")
    s2, s3 = enforce_continuity(s2, s3, order=2, mode="forward")

    chain_rep = check_spline_continuity([s1, s2, s3], order=2)
    assert chain_rep["is_continuous"]
    assert len(chain_rep["junctions"]) == 2


def test_fit_piecewise_bezier_c1_and_c2():
    x = np.linspace(0.0, 2.0 * np.pi, 150)
    y = np.sin(x)
    data = np.column_stack((x, y))

    res_c1 = fit_piecewise_bezier(data, n_segments=4, degree=4, continuity=1)
    assert res_c1.check_continuity(order=1)["is_continuous"]
    assert res_c1.error < 1e-2

    res_c2 = fit_piecewise_bezier(data, n_segments=4, degree=4, continuity=2)
    assert res_c2.check_continuity(order=2)["is_continuous"]
    assert res_c2.error < 2e-2


def test_piecewise_bezier_integration_exactness():
    x = np.linspace(0.0, np.pi, 120)
    y = np.sin(x)
    data = np.column_stack((x, y))

    res = fit_piecewise_bezier(data, n_segments=4, degree=4, continuity=2)
    area = res.integrate(x_dim=0, y_dim=1)
    assert abs(area - 2.0) < 1e-3

