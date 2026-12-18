import numpy as np
from scipy.linalg import qr as scipy_qr, solve_triangular
from scipy.special import comb
from .core import evaluate_bezier, evaluate_bezier_derivative, integrate_bezier_area
from .optimizers import _solve_direct_linear_ls

class ContinuityReport:
    """Report containing continuity validation metrics at a junction."""

    def __init__(self, is_continuous, max_order, errors, details):
        self.is_continuous = is_continuous
        self.max_order = max_order
        self.errors = errors
        self.details = details

    def __repr__(self):
        return (
            f"ContinuityReport(continuous={self.is_continuous}, "
            f"max_order={self.max_order}, errors={self.errors})"
        )


def check_continuity(cp1, cp2, order=1, h1=1.0, h2=1.0, tol=1e-5):
    """
    Check C0, C1, C2, and C3 continuity across two adjacent Bezier curves.
    """
    cp1 = np.asarray(cp1, dtype=np.float64)
    cp2 = np.asarray(cp2, dtype=np.float64)

    if cp1.shape[-1] != cp2.shape[-1]:
        raise ValueError("control points must share the same spatial dimension")
    if cp1.ndim != 2 or cp2.ndim != 2:
        raise ValueError("control points must have shape (n_points, dim)")
    if order not in (0, 1, 2, 3):
        raise ValueError("order must be 0, 1, 2, or 3")
    if h1 <= 0.0 or h2 <= 0.0:
        raise ValueError("knot intervals h1 and h2 must be strictly positive")

    n = cp1.shape[0] - 1
    m = cp2.shape[0] - 1
    errors = {}
    details = {}

    # c0 positional continuity
    diff_0 = cp2[0] - cp1[-1]
    err_0 = float(np.linalg.norm(diff_0))
    errors["c0"] = err_0
    details["c0"] = err_0 <= tol

    # c1 velocity continuity
    if order >= 1:
        if n < 1 or m < 1:
            err_1 = float("inf")
            details["c1"] = False
        else:
            v1 = (n / h1) * (cp1[-1] - cp1[-2])
            v2 = (m / h2) * (cp2[1] - cp2[0])
            err_1 = float(np.linalg.norm(v2 - v1))
            details["c1"] = (err_1 <= tol) and details["c0"]
        errors["c1"] = err_1

        # g1 geometric continuity
        norm_v1 = float(np.linalg.norm(v1)) if n >= 1 else 0.0
        norm_v2 = float(np.linalg.norm(v2)) if m >= 1 else 0.0
        if norm_v1 > 1e-12 and norm_v2 > 1e-12:
            cos_theta = float(np.dot(v1, v2) / (norm_v1 * norm_v2))
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            errors["g1_angle_rad"] = float(np.arccos(cos_theta))
            details["g1"] = errors["g1_angle_rad"] <= tol
        else:
            errors["g1_angle_rad"] = 0.0
            details["g1"] = True

    # c2 acceleration continuity
    if order >= 2:
        if n < 2 or m < 2:
            err_2 = float("inf")
            details["c2"] = False
        else:
            a1 = (n * (n - 1) / (h1**2)) * (cp1[-1] - 2.0 * cp1[-2] + cp1[-3])
            a2 = (m * (m - 1) / (h2**2)) * (cp2[2] - 2.0 * cp2[1] + cp2[0])
            err_2 = float(np.linalg.norm(a2 - a1))
            details["c2"] = (err_2 <= tol) and details["c1"]
        errors["c2"] = err_2

    # c3 jerk continuity
    if order >= 3:
        if n < 3 or m < 3:
            err_3 = float("inf")
            details["c3"] = False
        else:
            j1 = (n * (n - 1) * (n - 2) / (h1**3)) * (
                cp1[-1] - 3.0 * cp1[-2] + 3.0 * cp1[-3] - cp1[-4]
            )
            j2 = (m * (m - 1) * (m - 2) / (h2**3)) * (
                cp2[3] - 3.0 * cp2[2] + 3.0 * cp2[1] - cp2[0]
            )
            err_3 = float(np.linalg.norm(j2 - j1))
            details["c3"] = (err_3 <= tol) and details["c2"]
        errors["c3"] = err_3

    max_order = -1
    for k in range(order + 1):
        if details.get(f"c{k}", False):
            max_order = k
        else:
            break

    is_continuous = details.get(f"c{order}", False)
    return ContinuityReport(is_continuous, max_order, errors, details)


def enforce_continuity(cp1, cp2, order=1, h1=1.0, h2=1.0, mode="forward"):
    """
    Enforce C0, C1, C2, or C3 continuity across two adjacent Bezier curves.
    """
    cp1_out = np.array(cp1, dtype=np.float64, copy=True)
    cp2_out = np.array(cp2, dtype=np.float64, copy=True)

    if order not in (0, 1, 2, 3):
        raise ValueError("order must be 0, 1, 2, or 3")
    if mode not in ("forward", "backward", "symmetric"):
        raise ValueError("mode must be forward, backward, or symmetric")

    n = cp1_out.shape[0] - 1
    m = cp2_out.shape[0] - 1

    if order > min(n, m):
        raise ValueError(
            f"order {order} exceeds degree of segments (deg1={n}, deg2={m})"
        )

    # enforce c0
    if mode == "forward":
        cp2_out[0] = cp1_out[-1]
    elif mode == "backward":
        cp1_out[-1] = cp2_out[0]
    else:
        midpoint = 0.5 * (cp1_out[-1] + cp2_out[0])
        cp1_out[-1] = midpoint
        cp2_out[0] = midpoint

    # enforce c1
    if order >= 1:
        if mode == "forward":
            delta_1 = (n * h2) / (m * h1) * (cp1_out[-1] - cp1_out[-2])
            cp2_out[1] = cp2_out[0] + delta_1
        elif mode == "backward":
            delta_1 = (m * h1) / (n * h2) * (cp2_out[1] - cp2_out[0])
            cp1_out[-2] = cp1_out[-1] - delta_1
        else:
            v_avg = 0.5 * (
                (n / h1) * (cp1_out[-1] - cp1_out[-2])
                + (m / h2) * (cp2_out[1] - cp2_out[0])
            )
            cp1_out[-2] = cp1_out[-1] - (h1 / n) * v_avg
            cp2_out[1] = cp2_out[0] + (h2 / m) * v_avg

    # enforce c2
    if order >= 2:
        scale_2 = (n * (n - 1) * (h2**2)) / (m * (m - 1) * (h1**2))
        d2_p = cp1_out[-1] - 2.0 * cp1_out[-2] + cp1_out[-3]
        d2_q = cp2_out[2] - 2.0 * cp2_out[1] + cp2_out[0]
        if mode == "forward":
            target_d2 = scale_2 * d2_p
            cp2_out[2] = target_d2 + 2.0 * cp2_out[1] - cp2_out[0]
        elif mode == "backward":
            target_d2 = (1.0 / scale_2) * d2_q
            cp1_out[-3] = target_d2 - cp1_out[-1] + 2.0 * cp1_out[-2]
        else:
            a_avg = 0.5 * (
                (n * (n - 1) / (h1**2)) * d2_p
                + (m * (m - 1) / (h2**2)) * d2_q
            )
            cp1_out[-3] = (
                (h1**2 / (n * (n - 1))) * a_avg - cp1_out[-1] + 2.0 * cp1_out[-2]
            )
            cp2_out[2] = (
                (h2**2 / (m * (m - 1))) * a_avg + 2.0 * cp2_out[1] - cp2_out[0]
            )

    # enforce c3
    if order >= 3:
        scale_3 = (n * (n - 1) * (n - 2) * (h2**3)) / (
            m * (m - 1) * (m - 2) * (h1**3)
        )
        d3_p = cp1_out[-1] - 3.0 * cp1_out[-2] + 3.0 * cp1_out[-3] - cp1_out[-4]
        d3_q = cp2_out[3] - 3.0 * cp2_out[2] + 3.0 * cp2_out[1] - cp2_out[0]
        if mode == "forward":
            target_d3 = scale_3 * d3_p
            cp2_out[3] = target_d3 + 3.0 * cp2_out[2] - 3.0 * cp2_out[1] + cp2_out[0]
        elif mode == "backward":
            target_d3 = (1.0 / scale_3) * d3_q
            cp1_out[-4] = (
                cp1_out[-1] - 3.0 * cp1_out[-2] + 3.0 * cp1_out[-3] - target_d3
            )
        else:
            j_avg = 0.5 * (
                (n * (n - 1) * (n - 2) / (h1**3)) * d3_p
                + (m * (m - 1) * (m - 2) / (h2**3)) * d3_q
            )
            scaled_j_p = (h1**3 / (n * (n - 1) * (n - 2))) * j_avg
            cp1_out[-4] = cp1_out[-1] - 3.0 * cp1_out[-2] + 3.0 * cp1_out[-3] - scaled_j_p
            scaled_j_q = (h2**3 / (m * (m - 1) * (m - 2))) * j_avg
            cp2_out[3] = scaled_j_q + 3.0 * cp2_out[2] - 3.0 * cp2_out[1] + cp2_out[0]

    return cp1_out, cp2_out


def check_spline_continuity(segments, knot_intervals=None, order=1, tol=1e-5):
    """
    Check continuity across an entire sequence of consecutive Bezier segments.
    """
    n_seg = len(segments)
    if n_seg < 2:
        return {"is_continuous": True, "junctions": []}

    if knot_intervals is None:
        knot_intervals = [1.0] * n_seg
    elif len(knot_intervals) != n_seg:
        raise ValueError("knot_intervals must match number of segments")

    junction_reports = []
    all_continuous = True

    for i in range(n_seg - 1):
        rep = check_continuity(
            segments[i],
            segments[i + 1],
            order=order,
            h1=knot_intervals[i],
            h2=knot_intervals[i + 1],
            tol=tol,
        )
        junction_reports.append(rep)
        if not rep.is_continuous:
            all_continuous = False

    return {
        "is_continuous": all_continuous,
        "junctions": junction_reports,
    }


class PiecewiseBezierResult:
    """Composite piecewise Bezier curve with guaranteed continuity."""

    def __init__(self, segments, knots, continuity, error=0.0):
        self.segments = [np.asarray(s, dtype=np.float64) for s in segments]
        self.knots = np.asarray(knots, dtype=np.float64)
        self.continuity = continuity
        self.error = error
        self.n_segments = len(self.segments)
        self.degree = self.segments[0].shape[0] - 1
        self.dim = self.segments[0].shape[-1]

    def _locate_segment(self, t):
        """Locate segment index and normalized local parameter for scalar t."""
        t_clamped = np.clip(t, self.knots[0], self.knots[-1])
        if t_clamped >= self.knots[-1]:
            return self.n_segments - 1, 1.0
        if t_clamped <= self.knots[0]:
            return 0, 0.0

        idx = int(np.searchsorted(self.knots, t_clamped, side="right") - 1)
        idx = min(max(0, idx), self.n_segments - 1)
        t_left = self.knots[idx]
        t_right = self.knots[idx + 1]
        h = t_right - t_left
        u = (t_clamped - t_left) / h if h > 1e-14 else 0.0
        return idx, float(u)

    def evaluate(self, t_values):
        """Evaluate composite curve at array of parameter values."""
        t_arr = np.atleast_1d(t_values)
        res = np.zeros((len(t_arr), self.dim), dtype=np.float64)

        for i, t in enumerate(t_arr):
            seg_idx, u = self._locate_segment(t)
            res[i] = evaluate_bezier(self.segments[seg_idx], np.array([u]))[0]

        return res if np.ndim(t_values) > 0 else res[0]

    def evaluate_derivative(self, t_values, order=1):
        """Evaluate analytical derivative vector of specified order."""
        t_arr = np.atleast_1d(t_values)
        res = np.zeros((len(t_arr), self.dim), dtype=np.float64)

        for i, t in enumerate(t_arr):
            seg_idx, u = self._locate_segment(t)
            h = self.knots[seg_idx + 1] - self.knots[seg_idx]
            d_u = evaluate_bezier_derivative(
                self.segments[seg_idx], np.array([u]), order=order
            )[0]
            res[i] = d_u / (h**order)

        return res if np.ndim(t_values) > 0 else res[0]

    def check_continuity(self, order=None, tol=1e-5):
        """Verify continuity conditions across all interior junctions."""
        if order is None:
            order = self.continuity
        intervals = np.diff(self.knots)
        return check_spline_continuity(
            self.segments, knot_intervals=intervals, order=order, tol=tol
        )

    def integrate(self, x_dim=0, y_dim=1):
        """Analytical closed-form area integration over entire piecewise curve."""
        total_area = 0.0
        for seg in self.segments:
            total_area += integrate_bezier_area(seg, x_dim=x_dim, y_dim=y_dim)
        return float(total_area)


def fit_piecewise_bezier(
    data,
    n_segments=3,
    degree=3,
    continuity=1,
    pin_endpoints=True,
):
    """
    Fit a composite piecewise Bezier spline with exact linear C0-C3 constraints.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        x_vals = np.linspace(0.0, 1.0, len(data))
        data = np.column_stack((x_vals, data))

    n_samples, dim = data.shape
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")
    if degree < 1:
        raise ValueError("degree must be >= 1")
    if continuity not in (0, 1, 2, 3):
        raise ValueError("continuity must be 0, 1, 2, or 3")
    if continuity > degree:
        raise ValueError(f"continuity {continuity} cannot exceed polynomial degree {degree}")

    # parameterize data points across segments
    t_global = np.linspace(0.0, 1.0, n_samples)
    knots = np.linspace(0.0, 1.0, n_segments + 1)
    intervals = np.diff(knots)

    # precompute bernstein basis matrix per segment
    n_cp_per_seg = degree + 1
    total_cps = n_segments * n_cp_per_seg

    # build block design matrix A
    a_blocks = []
    y_blocks = []

    for seg_idx in range(n_segments):
        t_left = knots[seg_idx]
        t_right = knots[seg_idx + 1]
        h = intervals[seg_idx]

        if seg_idx == n_segments - 1:
            mask = (t_global >= t_left) & (t_global <= t_right)
        else:
            mask = (t_global >= t_left) & (t_global < t_right)

        if not np.any(mask):
            u_seg = np.linspace(0.0, 1.0, n_cp_per_seg)
            y_seg = np.zeros((n_cp_per_seg, dim))
        else:
            u_seg = (t_global[mask] - t_left) / h
            y_seg = data[mask]

        b_seg = np.column_stack(
            [
                comb(degree, i) * (u_seg**i) * ((1.0 - u_seg) ** (degree - i))
                for i in range(n_cp_per_seg)
            ]
        )
        a_blocks.append((seg_idx, b_seg, y_seg))

    # assemble full least-squares block matrix A and target vector Y
    n_total_rows = sum(b.shape[0] for _, b, _ in a_blocks)
    a_mat = np.zeros((n_total_rows, total_cps), dtype=np.float64)
    y_mat = np.zeros((n_total_rows, dim), dtype=np.float64)

    row_offset = 0
    for seg_idx, b_seg, y_seg in a_blocks:
        k_rows = b_seg.shape[0]
        col_offset = seg_idx * n_cp_per_seg
        a_mat[row_offset : row_offset + k_rows, col_offset : col_offset + n_cp_per_seg] = b_seg
        y_mat[row_offset : row_offset + k_rows, :] = y_seg
        row_offset += k_rows

    # build linear equality constraints C_eq @ P = D_eq
    c_eq_rows = []
    d_eq_rows = []

    # interior continuity constraints
    for k in range(n_segments - 1):
        h1 = intervals[k]
        h2 = intervals[k + 1]
        idx1 = k * n_cp_per_seg
        idx2 = (k + 1) * n_cp_per_seg

        # c0 continuity: Q_0 - P_n = 0
        row_c0 = np.zeros(total_cps, dtype=np.float64)
        row_c0[idx1 + degree] = -1.0
        row_c0[idx2] = 1.0
        c_eq_rows.append(row_c0)
        d_eq_rows.append(np.zeros(dim, dtype=np.float64))

        # c1 continuity: (degree/h2) * (Q_1 - Q_0) - (degree/h1) * (P_n - P_{n-1}) = 0
        if continuity >= 1:
            row_c1 = np.zeros(total_cps, dtype=np.float64)
            row_c1[idx1 + degree - 1] = degree / h1
            row_c1[idx1 + degree] = -degree / h1
            row_c1[idx2] = -degree / h2
            row_c1[idx2 + 1] = degree / h2
            c_eq_rows.append(row_c1)
            d_eq_rows.append(np.zeros(dim, dtype=np.float64))

        # c2 continuity
        if continuity >= 2:
            row_c2 = np.zeros(total_cps, dtype=np.float64)
            scale1 = degree * (degree - 1) / (h1**2)
            scale2 = degree * (degree - 1) / (h2**2)
            row_c2[idx1 + degree - 2] = scale1
            row_c2[idx1 + degree - 1] = -2.0 * scale1
            row_c2[idx1 + degree] = scale1
            row_c2[idx2] = -scale2
            row_c2[idx2 + 1] = 2.0 * scale2
            row_c2[idx2 + 2] = -scale2
            c_eq_rows.append(row_c2)
            d_eq_rows.append(np.zeros(dim, dtype=np.float64))

        # c3 continuity
        if continuity >= 3:
            row_c3 = np.zeros(total_cps, dtype=np.float64)
            scale1 = degree * (degree - 1) * (degree - 2) / (h1**3)
            scale2 = degree * (degree - 1) * (degree - 2) / (h2**3)
            row_c3[idx1 + degree - 3] = -scale1
            row_c3[idx1 + degree - 2] = 3.0 * scale1
            row_c3[idx1 + degree - 1] = -3.0 * scale1
            row_c3[idx1 + degree] = scale1
            row_c3[idx2] = scale2
            row_c3[idx2 + 1] = -3.0 * scale2
            row_c3[idx2 + 2] = 3.0 * scale2
            row_c3[idx2 + 3] = -scale2
            c_eq_rows.append(row_c3)
            d_eq_rows.append(np.zeros(dim, dtype=np.float64))

    # pin endpoints if requested
    if pin_endpoints:
        row_start = np.zeros(total_cps, dtype=np.float64)
        row_start[0] = 1.0
        c_eq_rows.append(row_start)
        d_eq_rows.append(data[0])

        row_end = np.zeros(total_cps, dtype=np.float64)
        row_end[-1] = 1.0
        c_eq_rows.append(row_end)
        d_eq_rows.append(data[-1])

    # solve equality-constrained linear least squares via nullspace qr/svd without normal equations
    if len(c_eq_rows) > 0:
        c_eq = np.asarray(c_eq_rows, dtype=np.float64)
        d_eq = np.asarray(d_eq_rows, dtype=np.float64)
        q_mat, r_mat, piv = scipy_qr(c_eq.T, mode="full", pivoting=True)
        diag_r = np.abs(np.diag(r_mat))
        tol_c = max(c_eq.shape) * np.finfo(np.float64).eps * (diag_r[0] if len(diag_r) > 0 else 1.0)
        rank_c = int(np.sum(diag_r > tol_c))
        if rank_c == 0:
            fitted_cps_all = _solve_direct_linear_ls(a_mat, y_mat, solver="svd")
        else:
            u_part = solve_triangular(
                r_mat[:rank_c, :rank_c], d_eq[piv[:rank_c]], lower=False, trans="T"
            )
            x_part = q_mat[:, :rank_c] @ u_part
            z_null = q_mat[:, rank_c:]
            if z_null.shape[1] > 0:
                residual_rhs = y_mat - a_mat @ x_part
                w_opt = _solve_direct_linear_ls(a_mat @ z_null, residual_rhs, solver="svd")
                fitted_cps_all = x_part + z_null @ w_opt
            else:
                fitted_cps_all = x_part
    else:
        fitted_cps_all = _solve_direct_linear_ls(a_mat, y_mat, solver="svd")

    segments = []
    for k in range(n_segments):
        start = k * n_cp_per_seg
        end = start + n_cp_per_seg
        segments.append(fitted_cps_all[start:end, :])

    piecewise_res = PiecewiseBezierResult(
        segments=segments,
        knots=knots,
        continuity=continuity,
    )
    fitted_vals = piecewise_res.evaluate(t_global)
    err = float(np.sqrt(np.mean((fitted_vals - data) ** 2)))
    piecewise_res.error = err

    return piecewise_res

