import csv
from fractions import Fraction
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import make_interp_spline, make_lsq_spline
from scipy.optimize import minimize_scalar
from scipy.special import comb

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bezier_fit import (
    AdamOptimizer,
    LeastSquaresOptimizer,
    ScipyOptimizer,
    bernstein_roots,
    build_basis_matrix,
    evaluate_bezier,
    fit_bezier,
    fit_loss_barrier,
    integrate_bezier_area,
    integrate_bezier_area_exact,
    __version__ as bezier_fit_version,
)
from bezier_fit.adaptive import adaptive_fit
from bezier_fit.fitter import BezierResult
from bezier_fit.utils import chord_length_parameterize, compute_error, initialize_control_points

RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"
PLOTS_DIR = ROOT_DIR / "plots"


def collect_environment_info():
    git_commit = "unknown"
    git_dirty = False
    try:
        git_commit = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT_DIR)
            .decode("ascii", errors="ignore")
            .strip()
        )
        status_out = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT_DIR)
            .decode("ascii", errors="ignore")
            .strip()
        )
        git_dirty = bool(status_out)
    except Exception:
        pass

    cpu_name = platform.processor()
    ram_gb = None
    if os.name == "nt":
        try:
            proc_out = (
                subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                    cwd=ROOT_DIR,
                )
                .decode("utf-8", errors="ignore")
                .strip()
            )
            if proc_out:
                cpu_name = proc_out
            mem_out = (
                subprocess.check_output(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                    ],
                    cwd=ROOT_DIR,
                )
                .decode("utf-8", errors="ignore")
                .strip()
            )
            if mem_out.isdigit():
                ram_gb = round(int(mem_out) / (1024 ** 3), 2)
        except Exception:
            pass

    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": matplotlib.__version__,
        "bezier_fit": bezier_fit_version,
    }
    gpu_info = {"cuda_available": False, "device_name": None}
    for opt_pkg in ("torch", "sympy", "pytest"):
        try:
            mod = __import__(opt_pkg)
            versions[opt_pkg] = getattr(mod, "__version__", "installed")
            if opt_pkg == "torch" and mod.cuda.is_available():
                gpu_info["cuda_available"] = True
                gpu_info["device_name"] = mod.cuda.get_device_name(0)
        except ImportError:
            versions[opt_pkg] = None

    return {
        "seed": 42,
        "git_commit": git_commit,
        "git_working_tree_modified": git_dirty,
        "os": platform.platform(),
        "cpu": cpu_name,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_info,
        "versions": versions,
    }


def _time_callable(fn, n_repeats=50, n_warmup=3):
    out = None
    for _ in range(n_warmup):
        out = fn()
    timings_ms = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return out, float(np.median(arr)), float(q75 - q25)


def run_exp1_optimizers():
    # fixed-t linear least-squares comparison across moderate (n=7) and ill-conditioned (n=14) degrees
    m_samples = 200
    x_vals = np.linspace(0.0, 1.0, m_samples)
    y_vals = np.sin(2.0 * np.pi * x_vals) + 0.3 * np.cos(4.0 * np.pi * x_vals)
    data = np.column_stack((x_vals, y_vals))
    t_vals = chord_length_parameterize(data)

    fixed_t_rows = []
    for degree in (7, 14):
        n_ctrl = degree + 1
        init_cps = initialize_control_points(data, n_ctrl, pin_endpoints=True)
        b_inner = build_basis_matrix(degree, t_vals)[:, 1:-1]
        cond_b_inner = float(np.linalg.cond(b_inner))

        solvers = [
            ("Direct QR", LeastSquaresOptimizer(solver="qr"), 50),
            ("Direct SVD", LeastSquaresOptimizer(solver="svd"), 50),
            ("L-BFGS-B (gtol=1e-12)", ScipyOptimizer(method="L-BFGS-B", tol=1e-12, max_iter=1000), 30),
            (
                "Adam (NumPy, lr=0.02)",
                AdamOptimizer(lr=0.02, tol=1e-9, max_iter=2000, backend="numpy"),
                15,
            ),
        ]
        try:
            import torch  # noqa: F401
            solvers.append(
                (
                    "Adam (PyTorch CPU, lr=0.02)",
                    AdamOptimizer(lr=0.02, tol=1e-9, max_iter=2000, backend="torch"),
                    10,
                )
            )
        except ImportError:
            pass

        svd_ref = LeastSquaresOptimizer(solver="svd").optimize(
            init_cps, t_vals, data, pin_endpoints=True
        )

        for label, opt_obj, n_rep in solvers:
            res, med_ms, iqr_ms = _time_callable(
                lambda o=opt_obj, ic=init_cps: o.optimize(ic, t_vals, data, pin_endpoints=True),
                n_repeats=n_rep,
            )
            fitted = evaluate_bezier(res.x, t_vals)
            rmse = float(compute_error(fitted, data, metric="rmse"))
            mse = float(compute_error(fitted, data, metric="mse"))
            cp_diff = float(np.linalg.norm(res.x - svd_ref.x))
            fixed_t_rows.append(
                {
                    "method": label,
                    "degree": degree,
                    "n_control_points": n_ctrl,
                    "cond_B_inner": cond_b_inner,
                    "m_samples": m_samples,
                    "median_ms": round(med_ms, 4),
                    "iqr_ms": round(iqr_ms, 4),
                    "nit": int(res.nit),
                    "nfev": int(res.nfev),
                    "mse": mse,
                    "rmse": rmse,
                    "cp_frobenius_diff_vs_svd": cp_diff,
                }
            )

    # variable projection (joint t and P optimization) on anisotropic curve
    s_grid = np.linspace(0.0, 1.0, 120)
    aniso_curve = np.column_stack(
        (np.cos(np.pi * s_grid ** 1.8), np.sin(np.pi * s_grid ** 1.8) ** 3 + 0.35 * s_grid)
    )
    deg_vp = 6
    res_fixed_svd, med_fixed_ms, iqr_fixed_ms = _time_callable(
        lambda: fit_bezier(
            aniso_curve,
            method="svd",
            degree=deg_vp,
            adaptive=False,
            pin_endpoints=True,
        ),
        n_repeats=30,
    )
    res_varpro, med_vp_ms, iqr_vp_ms = _time_callable(
        lambda: fit_bezier(
            aniso_curve,
            method="svd",
            degree=deg_vp,
            adaptive=False,
            pin_endpoints=True,
            optimize_parameters=True,
            tol=1e-10,
            max_iter=150,
        ),
        n_repeats=8,
    )

    # box-constrained control points enforcing nonnegativity via convex hull
    rng = np.random.default_rng(42)
    x_box = np.linspace(0.0, 1.0, 120)
    y_clean = np.maximum(0.0, np.sin(np.pi * x_box) - 0.55)
    y_noisy = np.maximum(0.0, y_clean + rng.normal(0.0, 0.015, size=len(x_box)))
    y_noisy[0] = 0.0
    y_noisy[-1] = 0.0
    box_data = np.column_stack((x_box, y_noisy))

    res_unconstrained = fit_bezier(
        box_data, method="svd", degree=10, adaptive=False, pin_endpoints=True
    )
    res_bounded, med_lb_box_ms, iqr_lb_box_ms = _time_callable(
        lambda: fit_bezier(
            box_data,
            method="L-BFGS-B",
            degree=10,
            adaptive=False,
            pin_endpoints=True,
            bounds=([0.0, 0.0], [1.0, 1.5]),
            tol=1e-12,
        ),
        n_repeats=20,
    )
    res_lsq_linear, med_lsqlin_ms, iqr_lsqlin_ms = _time_callable(
        lambda: fit_bezier(
            box_data,
            method="lsq_linear",
            degree=10,
            adaptive=False,
            pin_endpoints=True,
            bounds=([0.0, 0.0], [1.0, 1.5]),
            tol=1e-12,
        ),
        n_repeats=20,
    )
    dense_t = np.linspace(0.0, 1.0, 1000)
    eval_unc = res_unconstrained.evaluate(dense_t)
    eval_bnd = res_bounded.evaluate(dense_t)
    eval_lsqlin = res_lsq_linear.evaluate(dense_t)
    min_y_unconstrained = float(np.min(eval_unc[:, 1]))
    min_y_bounded = float(np.min(eval_bnd[:, 1]))
    min_y_lsqlin = float(np.min(eval_lsqlin[:, 1]))

    # adaptive degree selection exact minimality benchmark on Exp 1(A) function
    sweep_rmse = {
        n_ctrl: float(
            fit_bezier(
                data, method="svd", n_control_points=n_ctrl, adaptive=False, pin_endpoints=True
            ).error
        )
        for n_ctrl in range(3, 36)
    }
    adaptive_rows = []
    for target_tol in (5e-2, 1e-2, 1e-3, 1e-4):
        exact_min_n = next((nc for nc, err in sweep_rmse.items() if err <= target_tol), 35)
        adap_out, med_ad_ms, iqr_ad_ms = _time_callable(
            lambda t_lim=target_tol: adaptive_fit(
                data, method="svd", tol=t_lim, n_min=3, n_max=35, pin_endpoints=True
            ),
            n_repeats=15,
        )
        _, sel_n, sel_err, _, _ = adap_out
        adaptive_rows.append(
            {
                "tol": target_tol,
                "exact_min_n_ctrl": int(exact_min_n),
                "selected_n_ctrl": int(sel_n),
                "selected_degree": int(sel_n - 1),
                "achieved_rmse": float(sel_err),
                "median_ms": round(med_ad_ms, 4),
                "iqr_ms": round(iqr_ad_ms, 4),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180)
    eval_fixed = res_fixed_svd.evaluate(dense_t)
    eval_vp = res_varpro.evaluate(dense_t)
    axes[0].scatter(
        aniso_curve[::2, 0],
        aniso_curve[::2, 1],
        s=14,
        c="#666666",
        alpha=0.7,
        label="Örnek Noktalar ($M=120$)",
    )
    axes[0].plot(
        eval_fixed[:, 0],
        eval_fixed[:, 1],
        "--",
        color="#d95f02",
        lw=1.8,
        label=f"Sabit-t SVD (RMSE={res_fixed_svd.error:.2e})",
    )
    axes[0].plot(
        eval_vp[:, 0],
        eval_vp[:, 1],
        "-",
        color="#1b9e77",
        lw=2.0,
        label=f"Değişken-t + SVD (RMSE={res_varpro.error:.2e})",
    )
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].set_title("Parametre Optimizasyonu (n = 6, n + 1 = 7)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(
        box_data[::2, 0],
        box_data[::2, 1],
        s=14,
        c="#666666",
        alpha=0.7,
        label="Negatif Olmayan Veri ($y \\geq 0$)",
    )
    axes[1].plot(
        eval_unc[:, 0],
        eval_unc[:, 1],
        "--",
        color="#e7298a",
        lw=1.7,
        label=f"Kısıtsız SVD (min y={min_y_unconstrained:.2e})",
    )
    axes[1].plot(
        eval_bnd[:, 0],
        eval_bnd[:, 1],
        "-",
        color="#1f78b4",
        lw=1.9,
        label="Kutu Kısıtlı L-BFGS-B ($P_y \\geq 0$)",
    )
    axes[1].axhline(0.0, color="black", ls=":", lw=1.0)
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$y$")
    axes[1].set_title("Kutu Kısıtlı Kontrol Noktası Optimizasyonu (n = 10)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_analytical_fit.png")
    plt.close(fig)

    return {
        "fixed_t_comparison": fixed_t_rows,
        "variable_projection": {
            "degree": deg_vp,
            "n_control_points": deg_vp + 1,
            "m_samples": len(aniso_curve),
            "fixed_chord_svd_rmse": float(res_fixed_svd.error),
            "fixed_chord_svd_ms": round(med_fixed_ms, 4),
            "fixed_chord_svd_iqr_ms": round(iqr_fixed_ms, 4),
            "varpro_svd_lbfgsb_rmse": float(res_varpro.error),
            "varpro_svd_lbfgsb_ms": round(med_vp_ms, 4),
            "varpro_svd_lbfgsb_iqr_ms": round(iqr_vp_ms, 4),
            "varpro_nit": int(res_varpro.opt_result.nit),
            "rmse_reduction_factor": round(float(res_fixed_svd.error / res_varpro.error), 3),
        },
        "box_constrained": {
            "degree": 10,
            "n_control_points": 11,
            "m_samples": len(box_data),
            "unconstrained_svd_rmse": float(res_unconstrained.error),
            "unconstrained_min_cp_y": float(np.min(res_unconstrained.control_points[:, 1])),
            "unconstrained_min_curve_y": min_y_unconstrained,
            "bounded_lbfgsb_rmse": float(res_bounded.error),
            "bounded_lbfgsb_ms": round(med_lb_box_ms, 4),
            "bounded_lbfgsb_iqr_ms": round(iqr_lb_box_ms, 4),
            "bounded_min_cp_y": float(np.min(res_bounded.control_points[:, 1])),
            "bounded_min_curve_y": min_y_bounded,
            "bounded_lsq_linear_rmse": float(res_lsq_linear.error),
            "bounded_lsq_linear_ms": round(med_lsqlin_ms, 4),
            "bounded_lsq_linear_iqr_ms": round(iqr_lsqlin_ms, 4),
            "bounded_lsq_linear_min_cp_y": float(np.min(res_lsq_linear.control_points[:, 1])),
            "bounded_lsq_linear_min_curve_y": min_y_lsqlin,
        },
        "adaptive_selection": adaptive_rows,
    }


def _fit_graph_linear_x(x_vals, y_vals, degree):
    a_val = float(x_vals[0])
    b_val = float(x_vals[-1])
    t_lin = (x_vals - a_val) / (b_val - a_val)
    b_mat = build_basis_matrix(degree, t_lin)
    data = np.column_stack((x_vals, y_vals))
    init_cps = initialize_control_points(data, degree + 1, pin_endpoints=True)
    opt = LeastSquaresOptimizer(solver="svd").optimize(
        init_cps, t_lin, data, pin_endpoints=True
    )
    fitted = b_mat @ opt.x
    rmse = float(compute_error(fitted, data, metric="rmse"))
    return opt.x, rmse


def run_exp2_integration():
    # case a: degree-3 polynomial f1(x) = x^3 - 2 x^2 + 5 x - 1 on [0, 2], I_ref = 20/3
    x_poly = np.linspace(0.0, 2.0, 25)
    y_poly = x_poly ** 3 - 2.0 * (x_poly ** 2) + 5.0 * x_poly - 1.0
    i_ref_poly = Fraction(20, 3)
    i_ref_poly_f = float(i_ref_poly)

    cps_poly_lin, rmse_poly_lin = _fit_graph_linear_x(x_poly, y_poly, degree=3)
    fl_poly_lin = integrate_bezier_area(cps_poly_lin)
    ex_poly_lin = integrate_bezier_area_exact(cps_poly_lin)

    res_poly_chord = fit_bezier(
        np.column_stack((x_poly, y_poly)),
        method="svd",
        degree=3,
        adaptive=False,
        pin_endpoints=True,
    )
    fl_poly_chord = res_poly_chord.integrate()
    ex_poly_chord = integrate_bezier_area_exact(res_poly_chord.control_points)

    # case b: smooth non-polynomial f2(x) = sin(x) + 0.5 cos(2x) on [0, pi], I_ref = 2.0
    m_sin = 51
    x_sin = np.linspace(0.0, np.pi, m_sin)
    y_sin = np.sin(x_sin) + 0.5 * np.cos(2.0 * x_sin)
    data_sin = np.column_stack((x_sin, y_sin))
    i_ref_sin = 2.0

    trap_val = float(np.trapezoid(y_sin, x_sin))
    simp_val = float(simpson(y_sin, x=x_sin))
    bspl_obj = make_interp_spline(x_sin, y_sin, k=3)
    bspl_val = float(bspl_obj.integrate(0.0, float(np.pi)))
    internal_knots = np.linspace(0.0, float(np.pi), 7)[1:-1]
    lsq_knots = np.concatenate(([0.0] * 4, internal_knots, [float(np.pi)] * 4))
    bspl_lsq9 = float(make_lsq_spline(x_sin, y_sin, lsq_knots, k=3).integrate(0.0, float(np.pi)))

    quadrature_baselines = [
        {
            "method": "Trapezoid (numpy.trapezoid)",
            "m_samples": m_sin,
            "integral_value": trap_val,
            "total_abs_error_vs_source": abs(trap_val - i_ref_sin),
            "approx_error": abs(trap_val - i_ref_sin),
            "float_formula_error": None,
            "fit_rmse": None,
        },
        {
            "method": "Simpson (scipy.integrate.simpson)",
            "m_samples": m_sin,
            "integral_value": simp_val,
            "total_abs_error_vs_source": abs(simp_val - i_ref_sin),
            "approx_error": abs(simp_val - i_ref_sin),
            "float_formula_error": None,
            "fit_rmse": None,
        },
        {
            "method": "Cubic B-Spline Interp (BSpline.integrate)",
            "m_samples": m_sin,
            "integral_value": bspl_val,
            "total_abs_error_vs_source": abs(bspl_val - i_ref_sin),
            "approx_error": abs(bspl_val - i_ref_sin),
            "float_formula_error": None,
            "fit_rmse": 0.0,
        },
        {
            "method": "Cubic B-Spline LSQ-9 (make_lsq_spline)",
            "m_samples": m_sin,
            "integral_value": bspl_lsq9,
            "total_abs_error_vs_source": abs(bspl_lsq9 - i_ref_sin),
            "approx_error": abs(bspl_lsq9 - i_ref_sin),
            "float_formula_error": None,
            "fit_rmse": None,
        },
    ]

    bezier_sin_rows = []
    for deg in (4, 6, 8, 12, 16):
        res_b = fit_bezier(
            data_sin, method="svd", degree=deg, adaptive=False, pin_endpoints=True
        )
        i_fl = res_b.integrate()
        i_ex = integrate_bezier_area_exact(res_b.control_points)
        err_fl = abs(float(Fraction.from_float(i_fl) - i_ex))
        err_approx = abs(float(i_ex) - i_ref_sin)
        err_total = abs(i_fl - i_ref_sin)
        bezier_sin_rows.append(
            {
                "degree": deg,
                "n_control_points": deg + 1,
                "m_samples": m_sin,
                "parameterization": "chord-length",
                "fit_rmse": float(res_b.error),
                "integral_value": i_fl,
                "approx_error_vs_source": err_approx,
                "float_formula_error": err_fl,
                "total_abs_error_vs_source": err_total,
            }
        )

        cps_lin, rmse_lin = _fit_graph_linear_x(x_sin, y_sin, degree=deg)
        i_fl_lin = integrate_bezier_area(cps_lin)
        i_ex_lin = integrate_bezier_area_exact(cps_lin)
        err_fl_lin = abs(float(Fraction.from_float(i_fl_lin) - i_ex_lin))
        err_approx_lin = abs(float(i_ex_lin) - i_ref_sin)
        err_total_lin = abs(i_fl_lin - i_ref_sin)
        bezier_sin_rows.append(
            {
                "degree": deg,
                "n_control_points": deg + 1,
                "m_samples": m_sin,
                "parameterization": "linear-x",
                "fit_rmse": float(rmse_lin),
                "integral_value": i_fl_lin,
                "approx_error_vs_source": err_approx_lin,
                "float_formula_error": err_fl_lin,
                "total_abs_error_vs_source": err_total_lin,
            }
        )

    cps_fwd = fit_bezier(
        data_sin, method="svd", degree=10, adaptive=False, pin_endpoints=True
    ).control_points
    cps_rev = cps_fwd[::-1].copy()
    area_fwd = integrate_bezier_area(cps_fwd)
    area_rev = integrate_bezier_area(cps_rev)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180)
    x_dense = np.linspace(0.0, np.pi, 400)
    y_dense = np.sin(x_dense) + 0.5 * np.cos(2.0 * x_dense)
    res_deg6 = fit_bezier(data_sin, method="svd", degree=6, adaptive=False, pin_endpoints=True)
    res_deg12 = fit_bezier(data_sin, method="svd", degree=12, adaptive=False, pin_endpoints=True)
    eval_6 = res_deg6.evaluate(np.linspace(0.0, 1.0, 400))
    eval_12 = res_deg12.evaluate(np.linspace(0.0, 1.0, 400))

    axes[0].plot(x_dense, y_dense, "k-", lw=1.8, label="Kaynak $f_2(x)$")
    axes[0].scatter(x_sin, y_sin, s=12, c="#666666", alpha=0.7, label="Örneklem ($M=51$)")
    axes[0].plot(eval_6[:, 0], eval_6[:, 1], "--", color="#d95f02", lw=1.5, label="Bézier ($n=6, n+1=7$)")
    axes[0].plot(eval_12[:, 0], eval_12[:, 1], "-.", color="#1b9e77", lw=1.6, label="Bézier ($n=12, n+1=13$)")
    axes[0].fill_between(eval_12[:, 0], 0.0, eval_12[:, 1], color="#1b9e77", alpha=0.14)
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].set_title(r"$f_2(x) = \sin(x) + 0.5\cos(2x)$ Uydurma ve İntegral")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    chord_rows = [r for r in bezier_sin_rows if r["parameterization"] == "chord-length"]
    lin_rows = [r for r in bezier_sin_rows if r["parameterization"] == "linear-x"]
    degs = [r["degree"] for r in chord_rows]
    approx_chord = [max(r["approx_error_vs_source"], 1e-17) for r in chord_rows]
    approx_lin = [max(r["approx_error_vs_source"], 1e-17) for r in lin_rows]
    fl_errs = [max(r["float_formula_error"], 1e-17) for r in chord_rows]
    axes[1].semilogy(
        degs,
        approx_chord,
        "o-",
        color="#d95f02",
        lw=1.8,
        label=r"Yaklaşım $e_{\mathrm{approx}}$ (kiriş-$t$)",
    )
    axes[1].semilogy(
        degs,
        approx_lin,
        "D-",
        color="#1b9e77",
        lw=1.8,
        label=r"Yaklaşım $e_{\mathrm{approx}}$ (doğrusal-$x$)",
    )
    axes[1].semilogy(
        degs,
        fl_errs,
        "s--",
        color="#1f78b4",
        lw=1.6,
        label=r"Float64 formül $e_{\mathrm{fl}}$",
    )
    axes[1].axhline(abs(trap_val - i_ref_sin), color="#7570b3", ls=":", lw=1.3, label="Yamuk ($M=51$)")
    axes[1].axhline(abs(simp_val - i_ref_sin), color="#e7298a", ls="-.", lw=1.3, label="Simpson ($M=51$)")
    axes[1].set_xlabel("Polinom derecesi $n$")
    axes[1].set_ylabel("Mutlak hata (log ölçek)")
    axes[1].set_title("Yaklaşım Hatası ile Kayan Nokta Hatasının Ayrımı")
    axes[1].legend(fontsize=7.7)
    axes[1].grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_integrate_fit.png")
    fig.savefig(PLOTS_DIR / "bcf_integrate_area_comparison.png")
    plt.close(fig)

    return {
        "polynomial_cubic_test": {
            "function": "x^3 - 2*x^2 + 5*x - 1",
            "interval": [0.0, 2.0],
            "m_samples": 25,
            "degree": 3,
            "n_control_points": 4,
            "reference_integral": i_ref_poly_f,
            "linear_x_fit_rmse": rmse_poly_lin,
            "linear_x_approx_error": abs(float(ex_poly_lin - i_ref_poly)),
            "linear_x_float_formula_error": abs(float(Fraction.from_float(fl_poly_lin) - ex_poly_lin)),
            "linear_x_total_error": abs(fl_poly_lin - i_ref_poly_f),
            "chord_length_fit_rmse": float(res_poly_chord.error),
            "chord_length_approx_error": abs(float(ex_poly_chord) - i_ref_poly_f),
            "chord_length_float_formula_error": abs(float(Fraction.from_float(fl_poly_chord) - ex_poly_chord)),
            "chord_length_total_error": abs(fl_poly_chord - i_ref_poly_f),
        },
        "transcendental_sin_cos_test": {
            "function": "sin(x) + 0.5*cos(2*x)",
            "interval": [0.0, float(np.pi)],
            "m_samples": m_sin,
            "reference_integral": i_ref_sin,
            "quadrature_baselines": quadrature_baselines,
            "bezier_degrees": bezier_sin_rows,
        },
        "orientation_test": {
            "forward_integral": area_fwd,
            "reversed_integral": area_rev,
            "sum_cancellation": abs(area_fwd + area_rev),
        },
    }


def run_exp3_roots_and_minima():
    t_nodes = np.linspace(0.0, 1.0, 40)
    y_poly = (
        0.25 * (t_nodes ** 4)
        - (1.55 / 3.0) * (t_nodes ** 3)
        + 0.3475 * (t_nodes ** 2)
        - 0.085 * t_nodes
        + 0.2
    )
    poly_data = np.column_stack((t_nodes, y_poly))
    init_cps = initialize_control_points(poly_data, 5, pin_endpoints=True)
    opt_poly = LeastSquaresOptimizer(solver="svd").optimize(
        init_cps, t_nodes, poly_data, pin_endpoints=True
    )
    exact_poly_res = BezierResult(opt_poly.x, t_nodes, 0.0, opt_poly)
    details_simple = exact_poly_res.find_stationary_points(target_dim=1, return_details=True)
    exact_roots = np.array([0.2, 0.5, 0.85])
    root_errors = np.abs(details_simple["roots"] - exact_roots)

    y_end = -0.8 * (t_nodes ** 3) + 0.9 * (t_nodes ** 2) - 0.24 * t_nodes + 0.5
    end_data = np.column_stack((t_nodes, y_end))
    opt_end = LeastSquaresOptimizer(solver="svd").optimize(
        initialize_control_points(end_data, 4, pin_endpoints=True),
        t_nodes,
        end_data,
        pin_endpoints=True,
    )
    end_res = BezierResult(opt_end.x, t_nodes, 0.0, opt_end)
    stat_end = end_res.find_stationary_points(target_dim=1)
    best_t_end, min_pt_end = end_res.find_minimum(target_dim=1)
    interior_min_val = float(np.min(end_res.evaluate(stat_end)[:, 1]))

    double_details = bernstein_roots(
        np.array([0.25, -0.25, 0.25]), tolerance=1e-6, residual_tol=1e-6, return_details=True
    )

    x_osc = np.linspace(0.0, np.pi, 150)
    y_osc = np.sin(3.0 * x_osc) + 0.25 * x_osc
    osc_data = np.column_stack((x_osc, y_osc))
    res_osc = fit_bezier(osc_data, method="svd", degree=12, adaptive=False, pin_endpoints=True)
    osc_details = res_osc.find_stationary_points(target_dim=1, return_details=True)
    best_t_osc, min_pt_osc = res_osc.find_minimum(target_dim=1)
    ref_min = minimize_scalar(lambda xv: np.sin(3.0 * xv) + 0.25 * xv, bounds=(1.0, 2.2), method="bounded")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)
    t_dense = np.linspace(0.0, 1.0, 500)
    curve_osc = res_osc.evaluate(t_dense)
    stat_pts = res_osc.evaluate(osc_details["roots"])
    end_pts = res_osc.evaluate(np.array([0.0, 1.0]))

    axes[0].plot(x_osc, y_osc, "k-", lw=1.7, alpha=0.7, label=r"Kaynak $f(x) = \sin(3x) + 0.25x$")
    axes[0].plot(curve_osc[:, 0], curve_osc[:, 1], "--", color="#1f78b4", lw=2.0, label="Bézier ($n=12, n+1=13$)")
    axes[0].scatter(stat_pts[:, 0], stat_pts[:, 1], s=58, c="#d95f02", zorder=5, label="İç durağan noktalar")
    axes[0].scatter(end_pts[:, 0], end_pts[:, 1], s=48, c="#7570b3", marker="D", zorder=5, label=r"Uç noktalar $\{0, 1\}$")
    axes[0].scatter(
        [min_pt_osc[0]],
        [min_pt_osc[1]],
        s=125,
        facecolors="none",
        edgecolors="#e7298a",
        lw=2.3,
        zorder=6,
        label="$[0, 1]$ minimumu",
    )
    axes[0].set_xlim(-0.12, float(np.pi) + 0.12)
    axes[0].set_ylim(-0.95, 1.85)
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].set_title("Durağan Noktalar ve Kapalı Aralık Minimumu")
    axes[0].legend(fontsize=7.6, loc="upper right")
    axes[0].grid(True, alpha=0.25)

    curve_end = end_res.evaluate(t_dense)
    stat_end_pts = end_res.evaluate(stat_end)
    end_b_pts = end_res.evaluate(np.array([0.0, 1.0]))
    axes[1].plot(curve_end[:, 0], curve_end[:, 1], "-", color="#1b9e77", lw=1.9, label=r"Kübik Bézier $p_{\mathrm{end}}(t)$")
    axes[1].scatter(stat_end_pts[:, 0], stat_end_pts[:, 1], s=55, c="#d95f02", zorder=5, label="İç durağan noktalar")
    axes[1].scatter(end_b_pts[:, 0], end_b_pts[:, 1], s=50, c="#7570b3", marker="D", zorder=5, label=r"Uç noktalar $\{0, 1\}$")
    axes[1].scatter(
        [min_pt_end[0]],
        [min_pt_end[1]],
        s=115,
        facecolors="none",
        edgecolors="#e7298a",
        lw=2.2,
        zorder=6,
        label="Uç nokta minimumu ($t=1$)",
    )
    axes[1].set_xlabel("$t$")
    axes[1].set_ylabel("$y(t)$")
    axes[1].set_title("Sınır Noktasında Gerçekleşen Minimum Doğrulaması")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_analytical_stationary_points.png")
    plt.close(fig)

    return {
        "simple_polynomial_roots": {
            "exact_roots": exact_roots.tolist(),
            "computed_roots": details_simple["roots"].tolist(),
            "max_abs_root_error": float(np.max(root_errors)),
            "max_bernstein_residual": float(np.max(details_simple["residuals"])),
        },
        "endpoint_minimum_check": {
            "interior_stationary_t": stat_end.tolist(),
            "interior_min_value": interior_min_val,
            "selected_best_t": best_t_end,
            "selected_min_value": float(min_pt_end[1]),
        },
        "double_root_sensitivity": {
            "true_root": 0.5,
            "computed_roots": double_details["roots"].tolist(),
            "abs_root_error": float(abs(double_details["roots"][0] - 0.5)),
            "bernstein_residual": float(double_details["residuals"][0]),
        },
        "fitted_transcendental_curve": {
            "degree": 12,
            "n_control_points": 13,
            "m_samples": 150,
            "fit_rmse": float(res_osc.error),
            "stationary_t": osc_details["roots"].tolist(),
            "max_derivative_residual": float(np.max(osc_details["residuals"])),
            "fitted_min_x": float(min_pt_osc[0]),
            "fitted_min_y": float(min_pt_osc[1]),
            "source_true_min_x": float(ref_min.x),
            "source_true_min_y": float(ref_min.fun),
            "min_y_abs_discrepancy": float(abs(min_pt_osc[1] - ref_min.fun)),
        },
    }


def run_exp4_scaling_and_conditioning():
    scaling_rows = []

    for d_dim in (1, 2, 3, 10, 50):
        t_s = np.linspace(0.0, 1.0, 200)
        cols = [np.sin((j + 1) * np.pi * t_s) / (j + 1) for j in range(d_dim)]
        data_1d = np.column_stack(cols)
        res_1d, med_ms, iqr_ms = _time_callable(
            lambda dd=data_1d: fit_bezier(dd, method="svd", degree=8, adaptive=False, pin_endpoints=True),
            n_repeats=30,
        )
        scaling_rows.append(
            {
                "k_param_dim": 1,
                "d_ambient_dim": d_dim,
                "degrees": "8",
                "n_control_points_grid": 9,
                "total_scalar_params": 9 * d_dim,
                "sample_shape": "200",
                "m_total_samples": 200,
                "solver": "Direct SVD",
                "median_ms": round(med_ms, 4),
                "iqr_ms": round(iqr_ms, 4),
                "rmse": float(res_1d.error),
            }
        )

    u2 = np.linspace(0.0, 1.0, 20)
    v2 = np.linspace(0.0, 1.0, 20)
    uu, vv = np.meshgrid(u2, v2, indexing="ij")
    z2 = np.sin(np.pi * uu) * np.cos(np.pi * vv) + 0.5 * ((uu - 0.4) ** 2 + (vv - 0.6) ** 2)
    surf_d1 = z2[..., None]
    surf_d3 = np.stack([uu, vv, z2], axis=-1)

    for d_dim, arr in ((1, surf_d1), (3, surf_d3)):
        res_svd, ms_svd, iqr_svd = _time_callable(
            lambda a=arr: fit_bezier(a, degrees=(6, 6), method="svd"), n_repeats=25
        )
        res_lbfgs, ms_lb, iqr_lb = _time_callable(
            lambda a=arr: fit_bezier(a, degrees=(6, 6), method="L-BFGS-B", tol=1e-10),
            n_repeats=8,
        )
        scaling_rows.append(
            {
                "k_param_dim": 2,
                "d_ambient_dim": d_dim,
                "degrees": "(6, 6)",
                "n_control_points_grid": 49,
                "total_scalar_params": 49 * d_dim,
                "sample_shape": "20x20",
                "m_total_samples": 400,
                "solver": "Separable SVD",
                "median_ms": round(ms_svd, 4),
                "iqr_ms": round(iqr_svd, 4),
                "rmse": float(res_svd.error),
            }
        )
        scaling_rows.append(
            {
                "k_param_dim": 2,
                "d_ambient_dim": d_dim,
                "degrees": "(6, 6)",
                "n_control_points_grid": 49,
                "total_scalar_params": 49 * d_dim,
                "sample_shape": "20x20",
                "m_total_samples": 400,
                "solver": "L-BFGS-B",
                "median_ms": round(ms_lb, 4),
                "iqr_ms": round(iqr_lb, 4),
                "rmse": float(res_lbfgs.error),
            }
        )

    u3 = np.linspace(0.0, 1.0, 12)
    g1, g2, g3 = np.meshgrid(u3, u3, u3, indexing="ij")
    vol_val = np.sin(np.pi * g1) * np.cos(0.5 * np.pi * g2) + 0.3 * (g3 ** 2)
    vol_d1 = vol_val[..., None]
    for deg3 in (4, 6):
        res_v, ms_v, iqr_v = _time_callable(
            lambda dg=deg3: fit_bezier(vol_d1, degrees=(dg, dg, dg), method="svd"),
            n_repeats=15,
        )
        n_cp3 = (deg3 + 1) ** 3
        scaling_rows.append(
            {
                "k_param_dim": 3,
                "d_ambient_dim": 1,
                "degrees": f"({deg3}, {deg3}, {deg3})",
                "n_control_points_grid": n_cp3,
                "total_scalar_params": n_cp3,
                "sample_shape": "12x12x12",
                "m_total_samples": 1728,
                "solver": "Separable SVD",
                "median_ms": round(ms_v, 4),
                "iqr_ms": round(iqr_v, 4),
                "rmse": float(res_v.error),
            }
        )

    # fixed M_total = 1728 and degree 6 per axis to isolate k-dimension scaling cleanly
    t_1728 = np.linspace(0.0, 1.0, 1728)
    y_1728 = np.column_stack((t_1728, np.sin(np.pi * t_1728)))
    res_k1_1728, ms_k1_1728, iqr_k1_1728 = _time_callable(
        lambda: fit_bezier(y_1728, method="svd", degree=6, adaptive=False, pin_endpoints=False),
        n_repeats=25,
    )
    u2_36 = np.linspace(0.0, 1.0, 36)
    v2_48 = np.linspace(0.0, 1.0, 48)
    uu_m, vv_m = np.meshgrid(u2_36, v2_48, indexing="ij")
    grid_k2_1728 = (np.sin(np.pi * uu_m) * np.cos(0.5 * np.pi * vv_m) + 0.3 * (uu_m ** 2))[..., None]
    res_k2_1728, ms_k2_1728, iqr_k2_1728 = _time_callable(
        lambda: fit_bezier(grid_k2_1728, degrees=(6, 6), method="svd"),
        n_repeats=20,
    )
    scaling_rows.extend(
        [
            {
                "k_param_dim": 1,
                "d_ambient_dim": 2,
                "degrees": "6 (M=1728)",
                "n_control_points_grid": 7,
                "total_scalar_params": 14,
                "sample_shape": "1728",
                "m_total_samples": 1728,
                "solver": "Direct SVD (fixed-M)",
                "median_ms": round(ms_k1_1728, 4),
                "iqr_ms": round(iqr_k1_1728, 4),
                "rmse": float(res_k1_1728.error),
            },
            {
                "k_param_dim": 2,
                "d_ambient_dim": 1,
                "degrees": "(6, 6) (M=1728)",
                "n_control_points_grid": 49,
                "total_scalar_params": 49,
                "sample_shape": "36x48",
                "m_total_samples": 1728,
                "solver": "Separable SVD (fixed-M)",
                "median_ms": round(ms_k2_1728, 4),
                "iqr_ms": round(iqr_k2_1728, 4),
                "rmse": float(res_k2_1728.error),
            },
        ]
    )

    res_surf_plot = fit_bezier(surf_d3, degrees=(6, 6), method="svd")
    u_fine = np.linspace(0.0, 1.0, 45)
    eval_surf = res_surf_plot.evaluate(u_fine, u_fine)
    fig = plt.figure(figsize=(7.5, 5.0), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        eval_surf[:, :, 0],
        eval_surf[:, :, 1],
        eval_surf[:, :, 2],
        cmap="viridis",
        alpha=0.82,
        edgecolor="none",
    )
    cp_s = res_surf_plot.control_points
    ax.scatter(
        cp_s[:, :, 0].ravel(),
        cp_s[:, :, 1].ravel(),
        cp_s[:, :, 2].ravel(),
        color="#d95f02",
        s=18,
        label=r"Kontrol Ağı $(7 \times 7)$",
    )
    ax.set_xlabel("$u_1$")
    ax.set_ylabel("$u_2$")
    ax.set_zlabel("$S_z(u_1, u_2)$")
    ax.set_title("2B Tensör Çarpımı Bézier Yüzey Uydurması ($k=2, d=3, n_1=n_2=6$)")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_higher_dimension_surface.png")
    plt.close(fig)

    m_cond = 400
    t_cond = np.linspace(0.0, 1.0, m_cond)
    y_cond = np.exp(np.cos(2.0 * np.pi * t_cond))
    cond_data = np.column_stack((t_cond, y_cond))

    cond_rows = []
    for deg in (5, 10, 15, 20, 25, 30, 40, 56, 57, 70):
        exact_mid = math.comb(deg, deg // 2)
        with np.errstate(over="ignore"):
            fl_mid = float(comb(deg, deg // 2, exact=False))
        binom_rel_err = (
            abs(int(round(fl_mid)) - exact_mid) / exact_mid
            if math.isfinite(fl_mid)
            else float("inf")
        )

        b_mat = build_basis_matrix(deg, t_cond)
        cond_b = float(np.linalg.cond(b_mat))
        cond_btb = float(np.linalg.cond(b_mat.T @ b_mat))

        init_c = initialize_control_points(cond_data, deg + 1, pin_endpoints=False)
        res_svd = LeastSquaresOptimizer(solver="svd").optimize(
            init_c, t_cond, cond_data, pin_endpoints=False
        )
        res_qr = LeastSquaresOptimizer(solver="qr").optimize(
            init_c, t_cond, cond_data, pin_endpoints=False
        )
        ata = b_mat.T @ b_mat
        atb = b_mat.T @ cond_data
        cps_normal, _, _, _ = np.linalg.lstsq(ata, atb, rcond=None)
        rmse_normal = float(compute_error(b_mat @ cps_normal, cond_data, metric="rmse"))

        fl_area = integrate_bezier_area(res_svd.x)
        ex_area = integrate_bezier_area_exact(res_svd.x)
        area_fl_err = abs(float(Fraction.from_float(fl_area) - ex_area))

        cond_rows.append(
            {
                "degree": deg,
                "n_control_points": deg + 1,
                "central_binomial_float64": fl_mid,
                "binomial_rel_rounding_error": binom_rel_err,
                "cond_B": cond_b,
                "cond_BtB": cond_btb,
                "rmse_svd": float(res_svd.rmse),
                "rmse_qr": float(res_qr.rmse),
                "rmse_normal_equations": rmse_normal,
                "area_float64_formula_error": area_fl_err,
            }
        )

    overflow_degree = None
    with np.errstate(over="ignore"):
        for n_test in range(1000, 1050):
            if not np.isfinite(comb(n_test, n_test // 2, exact=False)):
                overflow_degree = n_test
                break

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)
    degs_c = [r["degree"] for r in cond_rows]
    axes[0].semilogy(
        degs_c,
        [r["cond_B"] for r in cond_rows],
        "o-",
        color="#1f78b4",
        lw=1.8,
        label=r"$\kappa_2(B)$ (Doğrudan SVD/QR)",
    )
    axes[0].semilogy(
        degs_c,
        [r["cond_BtB"] for r in cond_rows],
        "s--",
        color="#d95f02",
        lw=1.8,
        label=r"$\kappa_2(B^T B)$ (Normal Denklem)",
    )
    axes[0].axhline(
        1.0 / np.finfo(np.float64).eps,
        color="#666666",
        ls=":",
        lw=1.3,
        label=r"$\varepsilon_{\mathrm{mach}}^{-1} \approx 4.5 \times 10^{15}$",
    )
    axes[0].set_xlabel("Polinom derecesi $n$")
    axes[0].set_ylabel("2-norm koşul sayısı")
    axes[0].set_title("Tasarım Matrisi ve Normal Denklem Koşullanması")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.25)

    axes[1].semilogy(
        degs_c,
        [r["rmse_svd"] for r in cond_rows],
        "o-",
        color="#1b9e77",
        lw=1.8,
        label="Doğrudan SVD",
    )
    axes[1].semilogy(
        degs_c,
        [r["rmse_qr"] for r in cond_rows],
        "^--",
        color="#7570b3",
        lw=1.6,
        label="Pivotlu QR",
    )
    axes[1].semilogy(
        degs_c,
        [r["rmse_normal_equations"] for r in cond_rows],
        "s-.",
        color="#e7298a",
        lw=1.6,
        label=r"Normal Denklemler ($B^T B$)",
    )
    axes[1].set_xlabel("Polinom derecesi $n$")
    axes[1].set_ylabel("Uydurma RMSE (log ölçek)")
    axes[1].set_title("Yüksek Dereceli Uydurmada Sayısal Kararlılık ($M=400$)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_conditioning_analysis.png")
    plt.close(fig)

    return {
        "dimension_scaling": scaling_rows,
        "conditioning_by_degree": cond_rows,
        "float64_central_binomial_overflow_degree": overflow_degree,
        "float64_53bit_integer_precision_limit_degree": 57,
    }


def run_exp5_synthetic_loss_slice():
    center_bump = np.array([0.15, -0.1, 0.2, 0.0, -0.05], dtype=np.float64)

    def synthetic_loss(w_vec):
        w_arr = np.asarray(w_vec, dtype=np.float64)
        quartic = 0.25 * float(np.sum((w_arr ** 2 - 1.0) ** 2))
        bump = 1.8 * math.exp(-8.0 * float(np.sum((w_arr - center_bump) ** 2)))
        return quartic + bump

    w_start = -np.ones(5, dtype=np.float64)
    w_end = np.ones(5, dtype=np.float64)
    diff_w = w_end - w_start
    path_len = float(np.linalg.norm(diff_w))

    ref_opt = minimize_scalar(
        lambda alpha: -synthetic_loss(w_start + alpha * diff_w),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    true_global_max_alpha = float(ref_opt.x)
    true_global_max_loss = float(-ref_opt.fun)

    rows = []
    info_deg8 = None
    for deg in (4, 8, 12, 16):
        info = fit_loss_barrier(
            synthetic_loss,
            w_start,
            w_end,
            n_samples=60,
            n_control_points=deg + 1,
        )
        if deg == 8:
            info_deg8 = info
        rows.append(
            {
                "degree": deg,
                "n_control_points": deg + 1,
                "m_samples": 60,
                "fit_rmse": float(info["result"].error),
                "surrogate_peak_alpha": round(float(info["saddle_alpha"]), 6),
                "surrogate_peak_loss": float(info["surrogate_peak_loss"]),
                "true_loss_at_surrogate_peak": float(info["true_peak_loss"]),
                "surrogate_vs_true_at_candidate_err": float(info["surrogate_abs_error"]),
                "true_path_global_max_loss": true_global_max_loss,
                "error_vs_true_path_max": abs(float(info["true_peak_loss"]) - true_global_max_loss),
            }
        )

    alphas_dense = np.linspace(0.0, 1.0, 600)
    true_vals = [synthetic_loss(w_start + a * diff_w) for a in alphas_dense]
    surr_eval = info_deg8["result"].evaluate(np.linspace(0.0, 1.0, 600))

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=180)
    ax.plot(
        alphas_dense * path_len,
        true_vals,
        "k-",
        lw=1.9,
        label=r"Gerçek Kayıp $\mathcal{L}(w(\alpha))$",
    )
    ax.scatter(
        info_deg8["offsets"],
        info_deg8["loss_values"],
        s=13,
        c="#777777",
        alpha=0.7,
        label="Örneklenen Noktalar ($M=60$)",
    )
    ax.plot(
        surr_eval[:, 0],
        surr_eval[:, 1],
        "--",
        color="#1f78b4",
        lw=1.8,
        label="Yaklaşık Bézier Modeli ($n=8, n+1=9$)",
    )
    cand_s = info_deg8["saddle_alpha"] * path_len
    ax.scatter(
        [cand_s],
        [info_deg8["surrogate_peak_loss"]],
        s=65,
        c="#d95f02",
        zorder=5,
        label=f"Polinom Model Tepe ({info_deg8['surrogate_peak_loss']:.3f})",
    )
    ax.scatter(
        [cand_s],
        [info_deg8["true_peak_loss"]],
        s=120,
        marker="*",
        c="#1b9e77",
        zorder=6,
        label=f"Gerçek Kayıp Doğrulaması ({info_deg8['true_peak_loss']:.3f})",
    )
    ax.set_xlabel("Yol uzunluğu parametresi $s$")
    ax.set_ylabel("Kayıp değeri")
    ax.set_title("Sentetik 5B Kayıp Kesitinde Yaklaşık ve Gerçek Ekstremum")
    ax.legend(fontsize=7.8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "bcf_minima.png")
    plt.close(fig)

    return {
        "true_path_max_alpha": true_global_max_alpha,
        "true_path_max_loss": true_global_max_loss,
        "surrogate_degrees": rows,
    }


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    env = collect_environment_info()
    exp1 = run_exp1_optimizers()
    exp2 = run_exp2_integration()
    exp3 = run_exp3_roots_and_minima()
    exp4 = run_exp4_scaling_and_conditioning()
    exp5 = run_exp5_synthetic_loss_slice()

    bundle = {
        "environment": env,
        "exp1_optimizers": exp1,
        "exp2_integration": exp2,
        "exp3_roots_and_minima": exp3,
        "exp4_scaling_and_conditioning": exp4,
        "exp5_synthetic_loss_slice": exp5,
    }

    (RESULTS_DIR / "environment.json").write_text(
        json.dumps(env, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "all_benchmarks.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )
    _write_csv(RESULTS_DIR / "exp1_fixed_t_optimizers.csv", exp1["fixed_t_comparison"])
    _write_csv(RESULTS_DIR / "exp1_adaptive_fit.csv", exp1["adaptive_selection"])
    _write_csv(
        RESULTS_DIR / "exp2_bezier_integration_degrees.csv",
        exp2["transcendental_sin_cos_test"]["bezier_degrees"],
    )
    _write_csv(RESULTS_DIR / "exp4_dimension_scaling.csv", exp4["dimension_scaling"])
    _write_csv(RESULTS_DIR / "exp4_conditioning.csv", exp4["conditioning_by_degree"])
    _write_csv(RESULTS_DIR / "exp5_loss_slice.csv", exp5["surrogate_degrees"])

    print("Benchmark suite completed successfully.")
    print("Saved JSON and CSV artifacts in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
