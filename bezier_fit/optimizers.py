import numpy as np
from scipy.linalg import block_diag, lstsq as scipy_lstsq, qr as scipy_qr, solve_triangular
from scipy.optimize import lsq_linear, minimize
from .core import bernstein_basis_matrix, evaluate_bezier_derivative


class OptimizeResult:
    def __init__(
        self,
        x,
        success,
        message,
        nfev,
        final_loss,
        nit=0,
        mse=None,
        rmse=None,
        t_values=None,
    ):
        self.x = x
        self.success = success
        self.message = message
        self.nfev = nfev
        self.final_loss = final_loss
        self.nit = nit
        self.mse = final_loss if mse is None else mse
        self.rmse = float(np.sqrt(max(0.0, self.mse))) if rmse is None else rmse
        self.t_values = t_values


def build_basis_matrix(n, t_values):
    # evaluate bernstein collocation matrix B of shape (m_samples, n + 1)
    return bernstein_basis_matrix(n, t_values)


_build_basis_matrix = build_basis_matrix


def residual_jacobian(n, t_values, dim=1, pin_endpoints=False):
    """Return exact Jacobian J_r = I_d kron B of residual vector vec(B @ P - D)."""
    b_mat = build_basis_matrix(n, t_values)
    if pin_endpoints and (n + 1) > 2:
        b_mat = b_mat[:, 1:-1]
    elif pin_endpoints and (n + 1) <= 2:
        return np.zeros((len(t_values) * dim, 0), dtype=np.float64)
    return np.kron(np.eye(dim, dtype=np.float64), b_mat)


def _regularization_matrix(n_points, reg_order=2):
    # forward-difference operator L gives translation-invariant ||L @ P||_F^2 for reg_order >= 1
    order = int(reg_order)
    if order < 0:
        raise ValueError("reg_order must be non-negative")
    if order == 0 or n_points <= 1:
        return np.eye(n_points, dtype=np.float64)
    eff_order = min(order, n_points - 1)
    return np.diff(np.eye(n_points, dtype=np.float64), n=eff_order, axis=0)


def _validate_pinned_endpoints_against_bounds(bounds, start_pt, end_pt, n_points, dim):
    if bounds is None:
        return

    def _check_pair(pt, low_vec, high_vec, label):
        for ax in range(dim):
            lo = -np.inf if low_vec[ax] is None else float(low_vec[ax])
            hi = np.inf if high_vec[ax] is None else float(high_vec[ax])
            if pt[ax] < lo - 1e-12 or pt[ax] > hi + 1e-12:
                raise ValueError(
                    f"pinned {label} endpoint violates supplied control-point bounds; "
                    "widen bounds or set pin_endpoints=False"
                )

    if isinstance(bounds, tuple) and len(bounds) == 2:
        low, high = bounds
        if np.ndim(low) == 0 and np.ndim(high) == 0:
            low_v = [low] * dim
            high_v = [high] * dim
            _check_pair(start_pt, low_v, high_v, "start")
            _check_pair(end_pt, low_v, high_v, "end")
            return
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        if low_arr.shape == (dim,) and high_arr.shape == (dim,):
            _check_pair(start_pt, low_arr, high_arr, "start")
            _check_pair(end_pt, low_arr, high_arr, "end")
            return
        if low_arr.shape == (n_points, dim) and high_arr.shape == (n_points, dim):
            _check_pair(start_pt, low_arr[0], high_arr[0], "start")
            _check_pair(end_pt, low_arr[-1], high_arr[-1], "end")
            return

    bounds_list = list(bounds)
    if len(bounds_list) == dim:
        low_v = [b[0] for b in bounds_list]
        high_v = [b[1] for b in bounds_list]
        _check_pair(start_pt, low_v, high_v, "start")
        _check_pair(end_pt, low_v, high_v, "end")
    elif len(bounds_list) == n_points * dim:
        low_s = [b[0] for b in bounds_list[:dim]]
        high_s = [b[1] for b in bounds_list[:dim]]
        low_e = [b[0] for b in bounds_list[-dim:]]
        high_e = [b[1] for b in bounds_list[-dim:]]
        _check_pair(start_pt, low_s, high_s, "start")
        _check_pair(end_pt, low_e, high_e, "end")


def _format_scipy_bounds(bounds, n_points, dim, pin_endpoints):
    if bounds is None:
        return None

    free_points = (n_points - 2) if (pin_endpoints and n_points > 2) else n_points
    n_vars = free_points * dim

    if isinstance(bounds, tuple) and len(bounds) == 2:
        low, high = bounds
        if np.ndim(low) == 0 and np.ndim(high) == 0:
            low_v = None if low is None else float(low)
            high_v = None if high is None else float(high)
            return [(low_v, high_v)] * n_vars

        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        if low_arr.shape == (dim,) and high_arr.shape == (dim,):
            low_grid = np.tile(low_arr, (free_points, 1)).ravel()
            high_grid = np.tile(high_arr, (free_points, 1)).ravel()
            return list(zip(low_grid.tolist(), high_grid.tolist()))
        if low_arr.shape == (n_points, dim) and high_arr.shape == (n_points, dim):
            if pin_endpoints and n_points > 2:
                low_arr = low_arr[1:-1]
                high_arr = high_arr[1:-1]
            return list(zip(low_arr.ravel().tolist(), high_arr.ravel().tolist()))

    bounds_list = list(bounds)
    if len(bounds_list) == n_vars:
        return bounds_list
    if len(bounds_list) == n_points * dim and pin_endpoints and n_points > 2:
        return bounds_list[dim:-dim]
    if len(bounds_list) == dim:
        return bounds_list * free_points
    raise ValueError("bounds shape is incompatible with control point dimensions")


def _solve_direct_linear_ls(a_mat, rhs_mat, solver="svd", rcond=None):
    rhs_arr = np.asarray(rhs_mat, dtype=np.float64)
    is_1d = rhs_arr.ndim == 1
    rhs_2d = rhs_arr[:, None] if is_1d else rhs_arr

    if solver == "qr":
        q_mat, r_mat, piv = scipy_qr(a_mat, mode="economic", pivoting=True)
        diag_r = np.abs(np.diag(r_mat))
        if len(diag_r) == 0 or diag_r[0] == 0.0:
            sol = np.zeros((a_mat.shape[1], rhs_2d.shape[1]), dtype=np.float64)
        else:
            tol_rank = (
                max(a_mat.shape) * np.finfo(np.float64).eps * diag_r[0]
                if rcond is None
                else rcond * diag_r[0]
            )
            rank = int(np.sum(diag_r > tol_rank))
            if rank < a_mat.shape[1]:
                sol, _, _, _ = scipy_lstsq(
                    a_mat, rhs_2d, cond=rcond, lapack_driver="gelsd"
                )
            else:
                qt_rhs = q_mat.T @ rhs_2d
                sol_piv = np.zeros((a_mat.shape[1], rhs_2d.shape[1]), dtype=np.float64)
                if rank > 0:
                    sol_piv[:rank] = solve_triangular(
                        r_mat[:rank, :rank], qt_rhs[:rank], lower=False
                    )
                sol = np.zeros_like(sol_piv)
                sol[piv] = sol_piv
    else:
        sol, _, _, _ = scipy_lstsq(a_mat, rhs_2d, cond=rcond, lapack_driver="gelsd")

    return sol[:, 0] if is_1d else sol


class LeastSquaresOptimizer:
    def __init__(self, solver="svd", l2_reg=0.0, rcond=None, reg_order=2):
        solver_norm = solver.lower()
        if solver_norm not in ("svd", "qr"):
            raise ValueError("solver must be 'svd' or 'qr'")
        self.solver = solver_norm
        self.l2_reg = float(l2_reg)
        self.rcond = rcond
        self.reg_order = int(reg_order)

    def _solve_linear(self, a_mat, rhs_mat):
        return _solve_direct_linear_ls(a_mat, rhs_mat, solver=self.solver, rcond=self.rcond)

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        cps = np.array(initial_control_points, dtype=np.float64, copy=True)
        target = np.asarray(target_points, dtype=np.float64)
        n_points, dim = cps.shape
        m_samples = len(target)
        n_elem = max(1, m_samples * dim)
        n = n_points - 1
        b_mat = build_basis_matrix(n, t_values)
        l_mat = _regularization_matrix(n_points, self.reg_order)

        if pin_endpoints:
            cps[0] = target[0]
            cps[-1] = target[-1]

        if pin_endpoints and n_points <= 2:
            b_free = None
            rhs = None
        elif pin_endpoints:
            b_free = b_mat[:, 1:-1]
            rhs = (
                target
                - np.outer(b_mat[:, 0], cps[0])
                - np.outer(b_mat[:, -1], cps[-1])
            )
        else:
            b_free = b_mat
            rhs = target

        if b_free is not None and b_free.shape[1] > 0:
            # solve directly on B (or stacked difference-penalty system) without forming B.T @ B
            if self.l2_reg > 0.0:
                reg_scale = np.sqrt(self.l2_reg * n_elem)
                if pin_endpoints:
                    l_free = l_mat[:, 1:-1]
                    l_rhs = -(np.outer(l_mat[:, 0], cps[0]) + np.outer(l_mat[:, -1], cps[-1]))
                else:
                    l_free = l_mat
                    l_rhs = np.zeros((l_mat.shape[0], dim), dtype=np.float64)
                b_aug = np.vstack([b_free, reg_scale * l_free])
                rhs_aug = np.vstack([rhs, reg_scale * l_rhs])
            else:
                b_aug = b_free
                rhs_aug = rhs

            sol = self._solve_linear(b_aug, rhs_aug)
            if pin_endpoints:
                cps[1:-1] = sol
            else:
                cps = sol

        diff = b_mat @ cps - target
        mse = float(np.sum(diff ** 2) / n_elem)
        reg_val = self.l2_reg * float(np.sum((l_mat @ cps) ** 2)) if self.l2_reg > 0.0 else 0.0
        loss = float(mse + reg_val)
        return OptimizeResult(
            x=cps,
            success=True,
            message=f"direct {self.solver.upper()} linear least squares solved",
            nfev=1,
            final_loss=loss,
            nit=1,
            mse=mse,
            rmse=float(np.sqrt(mse)),
            t_values=np.asarray(t_values, dtype=np.float64),
        )


class ScipyOptimizer:
    def __init__(self, method="L-BFGS-B", tol=1e-9, max_iter=1000, l2_reg=0.0, bounds=None, reg_order=2):
        self.method = method
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.l2_reg = float(l2_reg)
        self.bounds = bounds
        self.reg_order = int(reg_order)

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        init_cps = np.array(initial_control_points, dtype=np.float64, copy=True)
        target = np.asarray(target_points, dtype=np.float64)
        n_points, dim = init_cps.shape
        m_samples = len(target)
        n_elem = max(1, m_samples * dim)
        n = n_points - 1
        b_mat = build_basis_matrix(n, t_values)
        l_mat = _regularization_matrix(n_points, self.reg_order)

        if pin_endpoints:
            _validate_pinned_endpoints_against_bounds(
                self.bounds, target[0], target[-1], n_points, dim
            )
            init_cps[0] = target[0]
            init_cps[-1] = target[-1]

        if self.method.lower().replace("-", "_") == "lsq_linear":
            if pin_endpoints and n_points <= 2:
                diff = b_mat @ init_cps - target
                mse = float(np.sum(diff ** 2) / n_elem)
                reg_val = (
                    self.l2_reg * float(np.sum((l_mat @ init_cps) ** 2))
                    if self.l2_reg > 0.0
                    else 0.0
                )
                return OptimizeResult(
                    x=init_cps,
                    success=True,
                    message="all control points pinned to endpoints",
                    nfev=1,
                    final_loss=float(mse + reg_val),
                    nit=0,
                    mse=mse,
                    rmse=float(np.sqrt(mse)),
                    t_values=np.asarray(t_values, dtype=np.float64),
                )

            free = np.arange(1, n_points - 1) if pin_endpoints and n_points > 2 else np.arange(n_points)
            a_free = b_mat[:, free]
            rhs_mat = target
            if pin_endpoints and n_points > 2:
                rhs_mat = rhs_mat - np.outer(b_mat[:, 0], init_cps[0]) - np.outer(b_mat[:, -1], init_cps[-1])
            a_mat = block_diag(*([a_free] * dim))
            rhs_vec = rhs_mat.ravel(order="F")
            if self.l2_reg > 0.0:
                reg_scale = np.sqrt(self.l2_reg * n_elem)
                l_free = l_mat[:, free]
                if pin_endpoints and n_points > 2:
                    l_rhs = -(np.outer(l_mat[:, 0], init_cps[0]) + np.outer(l_mat[:, -1], init_cps[-1]))
                else:
                    l_rhs = np.zeros((l_mat.shape[0], dim), dtype=np.float64)
                a_reg = block_diag(*([reg_scale * l_free] * dim))
                a_mat = np.vstack([a_mat, a_reg])
                rhs_vec = np.concatenate([rhs_vec, (reg_scale * l_rhs).ravel(order="F")])

            scipy_bounds = _format_scipy_bounds(self.bounds, n_points, dim, pin_endpoints)
            if scipy_bounds is None:
                lower = np.full(len(free) * dim, -np.inf, dtype=np.float64)
                upper = np.full(len(free) * dim, np.inf, dtype=np.float64)
            else:
                lower = np.array(
                    [-np.inf if bound[0] is None else bound[0] for bound in scipy_bounds],
                    dtype=np.float64,
                )
                upper = np.array(
                    [np.inf if bound[1] is None else bound[1] for bound in scipy_bounds],
                    dtype=np.float64,
                )
                lower = lower.reshape(len(free), dim).ravel(order="F")
                upper = upper.reshape(len(free), dim).ravel(order="F")

            res = lsq_linear(
                a_mat,
                rhs_vec,
                bounds=(lower, upper),
                tol=self.tol,
                max_iter=self.max_iter,
            )
            final_cps = init_cps.copy()
            final_cps[free] = res.x.reshape(dim, len(free)).T
            diff = b_mat @ final_cps - target
            mse = float(np.sum(diff ** 2) / n_elem)
            reg_val = (
                self.l2_reg * float(np.sum((l_mat @ final_cps) ** 2))
                if self.l2_reg > 0.0
                else 0.0
            )
            loss = float(mse + reg_val)
            return OptimizeResult(
                x=final_cps,
                success=bool(res.success),
                message=str(res.message),
                nfev=int(getattr(res, "nfev", 1)),
                final_loss=loss,
                nit=int(getattr(res, "nit", 0)),
                mse=mse,
                rmse=float(np.sqrt(mse)),
                t_values=np.asarray(t_values, dtype=np.float64),
            )

        if pin_endpoints and n_points <= 2:
            diff = b_mat @ init_cps - target
            mse = float(np.sum(diff ** 2) / n_elem)
            reg_val = (
                self.l2_reg * float(np.sum((l_mat @ init_cps) ** 2))
                if self.l2_reg > 0.0
                else 0.0
            )
            loss = float(mse + reg_val)
            return OptimizeResult(
                x=init_cps,
                success=True,
                message="all control points pinned to endpoints",
                nfev=1,
                final_loss=loss,
                nit=0,
                mse=mse,
                rmse=float(np.sqrt(mse)),
                t_values=np.asarray(t_values, dtype=np.float64),
            )

        def pack(cps):
            if pin_endpoints and n_points > 2:
                return cps[1:-1].ravel()
            return cps.ravel()

        def unpack(x_vec):
            cps = init_cps.copy()
            if pin_endpoints and n_points > 2:
                cps[1:-1] = x_vec.reshape(-1, dim)
            else:
                cps = x_vec.reshape(n_points, dim)
            return cps

        lt_l = l_mat.T @ l_mat if self.l2_reg > 0.0 else None

        def loss_and_grad(x_vec):
            cps = unpack(x_vec)
            diff = b_mat @ cps - target
            mse = np.sum(diff ** 2) / n_elem
            loss = mse

            # analytical gradient of normalized MSE wrt control points
            grad = (2.0 / n_elem) * (b_mat.T @ diff)
            if self.l2_reg > 0.0:
                l_cps = l_mat @ cps
                loss = loss + self.l2_reg * np.sum(l_cps ** 2)
                grad = grad + 2.0 * self.l2_reg * (lt_l @ cps)

            if pin_endpoints and n_points > 2:
                grad_vec = grad[1:-1].ravel()
            else:
                grad_vec = grad.ravel()
            return float(loss), grad_vec

        x0 = pack(init_cps)
        scipy_bounds = _format_scipy_bounds(self.bounds, n_points, dim, pin_endpoints)
        options = {"maxiter": self.max_iter}
        if self.method.upper() == "L-BFGS-B":
            options["ftol"] = self.tol
            options["gtol"] = self.tol

        res = minimize(
            fun=loss_and_grad,
            x0=x0,
            method=self.method,
            jac=True,
            bounds=scipy_bounds,
            tol=self.tol,
            options=options,
        )

        final_cps = unpack(res.x)
        diff = b_mat @ final_cps - target
        mse = float(np.sum(diff ** 2) / n_elem)
        return OptimizeResult(
            x=final_cps,
            success=bool(res.success),
            message=str(res.message),
            nfev=int(getattr(res, "nfev", 0)),
            final_loss=float(res.fun),
            nit=int(getattr(res, "nit", 0)),
            mse=mse,
            rmse=float(np.sqrt(mse)),
            t_values=np.asarray(t_values, dtype=np.float64),
        )


class AdamOptimizer:
    def __init__(
        self,
        lr=0.05,
        betas=(0.9, 0.999),
        eps=1e-8,
        tol=1e-8,
        max_iter=1000,
        l2_reg=0.0,
        backend="numpy",
        reg_order=2,
    ):
        self.lr = float(lr)
        self.betas = betas
        self.eps = float(eps)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.l2_reg = float(l2_reg)
        self.backend = backend
        self.reg_order = int(reg_order)

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        cps = np.array(initial_control_points, dtype=np.float64, copy=True)
        target = np.asarray(target_points, dtype=np.float64)
        n_points, dim = cps.shape
        m_samples = len(target)
        n_elem = max(1, m_samples * dim)
        n = n_points - 1
        b_mat = build_basis_matrix(n, t_values)
        l_mat = _regularization_matrix(n_points, self.reg_order)

        if pin_endpoints and n_points >= 2:
            cps[0] = target[0]
            cps[-1] = target[-1]

        if self.backend in ("torch", "auto"):
            try:
                import torch
                return self._optimize_torch(
                    cps, b_mat, l_mat, target, pin_endpoints, n_elem, t_values, torch
                )
            except ImportError as exc:
                if self.backend == "torch":
                    raise ImportError(
                        "AdamOptimizer backend='torch' requires PyTorch; install bezier-fit[torch]"
                    ) from exc

        beta1, beta2 = self.betas
        m_vec = np.zeros_like(cps)
        v_vec = np.zeros_like(cps)
        lt_l = l_mat.T @ l_mat if self.l2_reg > 0.0 else None

        for step in range(1, self.max_iter + 1):
            diff = b_mat @ cps - target
            mse = float(np.sum(diff ** 2) / n_elem)
            reg_val = self.l2_reg * float(np.sum((l_mat @ cps) ** 2)) if self.l2_reg > 0.0 else 0.0
            loss = float(mse + reg_val)
            grad = (2.0 / n_elem) * (b_mat.T @ diff)
            if self.l2_reg > 0.0:
                grad = grad + 2.0 * self.l2_reg * (lt_l @ cps)
            if pin_endpoints and n_points >= 2:
                grad[0] = 0.0
                grad[-1] = 0.0

            if np.linalg.norm(grad) <= self.tol:
                return OptimizeResult(
                    cps,
                    True,
                    "adam converged within gradient tolerance",
                    step,
                    loss,
                    nit=step,
                    mse=mse,
                    rmse=float(np.sqrt(mse)),
                    t_values=np.asarray(t_values, dtype=np.float64),
                )

            m_vec = beta1 * m_vec + (1.0 - beta1) * grad
            v_vec = beta2 * v_vec + (1.0 - beta2) * (grad ** 2)
            m_hat = m_vec / (1.0 - beta1 ** step)
            v_hat = v_vec / (1.0 - beta2 ** step)
            cps -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        diff = b_mat @ cps - target
        mse = float(np.sum(diff ** 2) / n_elem)
        reg_val = self.l2_reg * float(np.sum((l_mat @ cps) ** 2)) if self.l2_reg > 0.0 else 0.0
        loss = float(mse + reg_val)
        grad = (2.0 / n_elem) * (b_mat.T @ diff)
        if self.l2_reg > 0.0:
            grad = grad + 2.0 * self.l2_reg * (lt_l @ cps)
        if pin_endpoints and n_points >= 2:
            grad[0] = 0.0
            grad[-1] = 0.0
        converged = bool(np.linalg.norm(grad) <= self.tol)
        msg = (
            "adam converged within gradient tolerance"
            if converged
            else "adam reached max_iter without meeting gradient tolerance"
        )
        return OptimizeResult(
            cps,
            converged,
            msg,
            self.max_iter,
            loss,
            nit=self.max_iter,
            mse=mse,
            rmse=float(np.sqrt(mse)),
            t_values=np.asarray(t_values, dtype=np.float64),
        )

    def _optimize_torch(self, cps, b_mat, l_mat, target, pin_endpoints, n_elem, t_values, torch):
        n_points = cps.shape[0]
        b_t = torch.as_tensor(b_mat, dtype=torch.float64)
        l_t = torch.as_tensor(l_mat, dtype=torch.float64)
        target_t = torch.as_tensor(target, dtype=torch.float64)
        cps_t = torch.tensor(cps, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([cps_t], lr=self.lr, betas=self.betas, eps=self.eps)

        for step in range(1, self.max_iter + 1):
            opt.zero_grad()
            diff = b_t @ cps_t - target_t
            mse_t = torch.sum(diff ** 2) / float(n_elem)
            if self.l2_reg > 0.0:
                loss_t = mse_t + self.l2_reg * torch.sum((l_t @ cps_t) ** 2)
            else:
                loss_t = mse_t
            loss_t.backward()
            if pin_endpoints and n_points >= 2:
                cps_t.grad[0].zero_()
                cps_t.grad[-1].zero_()
            if float(torch.linalg.norm(cps_t.grad)) <= self.tol:
                cps_np = cps_t.detach().cpu().numpy()
                mse_val = float(mse_t.detach().cpu().numpy())
                loss_val = float(loss_t.detach().cpu().numpy())
                return OptimizeResult(
                    cps_np,
                    True,
                    "torch adam converged within gradient tolerance",
                    step,
                    loss_val,
                    nit=step,
                    mse=mse_val,
                    rmse=float(np.sqrt(mse_val)),
                    t_values=np.asarray(t_values, dtype=np.float64),
                )
            opt.step()

        opt.zero_grad()
        diff = b_t @ cps_t - target_t
        mse_t = torch.sum(diff ** 2) / float(n_elem)
        loss_t = (
            mse_t + self.l2_reg * torch.sum((l_t @ cps_t) ** 2)
            if self.l2_reg > 0.0
            else mse_t
        )
        loss_t.backward()
        if pin_endpoints and n_points >= 2:
            cps_t.grad[0].zero_()
            cps_t.grad[-1].zero_()
        grad_norm = float(torch.linalg.norm(cps_t.grad))
        converged = grad_norm <= self.tol

        cps_np = cps_t.detach().cpu().numpy()
        mse_val = float(mse_t.detach().cpu().numpy())
        loss_val = float(loss_t.detach().cpu().numpy())
        msg = (
            "torch adam converged within gradient tolerance"
            if converged
            else "torch adam reached max_iter without meeting gradient tolerance"
        )
        return OptimizeResult(
            cps_np,
            converged,
            msg,
            self.max_iter,
            loss_val,
            nit=self.max_iter,
            mse=mse_val,
            rmse=float(np.sqrt(mse_val)),
            t_values=np.asarray(t_values, dtype=np.float64),
        )


def _z_to_t_and_weights(z_free):
    # map unconstrained log-ratios z_free to ordered nodes t_0 = 0 <= ... <= t_{M-1} = 1
    z_all = np.empty(len(z_free) + 1, dtype=np.float64)
    z_all[0] = 0.0
    z_all[1:] = z_free
    z_shift = z_all - np.max(z_all)
    exp_z = np.exp(z_shift)
    weights = exp_z / np.sum(exp_z)

    t_full = np.empty(len(z_free) + 2, dtype=np.float64)
    t_full[0] = 0.0
    t_full[1:-1] = np.cumsum(weights[:-1])
    t_full[-1] = 1.0
    return t_full, weights


class VariableProjectionOptimizer:
    """Jointly optimize ordered node parameters t in [0, 1] and control points P.

    Uses simplex log-increment parameterization for t so strict monotonicity
    holds at every iteration without post-hoc sorting. Inner P*(t) solves are
    computed via direct SVD/QR and outer z updates use bounded L-BFGS-B.
    """

    def __init__(self, solver="svd", tol=1e-9, max_iter=150, l2_reg=0.0, reg_order=2):
        self.inner_lsq = LeastSquaresOptimizer(solver=solver, l2_reg=l2_reg, reg_order=reg_order)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.l2_reg = float(l2_reg)
        self.reg_order = int(reg_order)

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        init_cps = np.array(initial_control_points, dtype=np.float64, copy=True)
        target = np.asarray(target_points, dtype=np.float64)
        t_init = np.asarray(t_values, dtype=np.float64).copy()
        m_samples, dim = target.shape
        n_elem = max(1, m_samples * dim)

        if m_samples <= 2:
            return self.inner_lsq.optimize(init_cps, t_init, target, pin_endpoints=pin_endpoints)

        t_mono = np.maximum.accumulate(np.clip(t_init, 0.0, 1.0))
        t_mono[0] = 0.0
        t_mono[-1] = 1.0
        dt_init = np.maximum(np.diff(t_mono), 1e-12)
        dt_init = dt_init / np.sum(dt_init)
        z0 = np.clip(np.log(dt_init[1:] / dt_init[0]), -30.0, 30.0)

        def reduced_obj_and_grad(z_free):
            t_full, weights = _z_to_t_and_weights(z_free)
            inner_res = self.inner_lsq.optimize(
                init_cps, t_full, target, pin_endpoints=pin_endpoints
            )
            cps_star = inner_res.x

            b_mat = build_basis_matrix(cps_star.shape[0] - 1, t_full)
            diff = b_mat @ cps_star - target
            c_prime = evaluate_bezier_derivative(cps_star, t_full[1:-1], order=1)
            grad_t = (2.0 / n_elem) * np.sum(diff[1:-1] * c_prime, axis=1)

            # softmax-cumsum jacobian transpose: dE/dz_j = w_j * (s_j - w^T s)
            s_vec = np.zeros(m_samples - 1, dtype=np.float64)
            s_vec[:-1] = np.cumsum(grad_t[::-1])[::-1]
            w_dot_s = float(np.dot(weights, s_vec))
            grad_z_all = weights * (s_vec - w_dot_s)
            return float(inner_res.final_loss), grad_z_all[1:]

        bounds_z = [(-30.0, 30.0)] * (m_samples - 2)
        res = minimize(
            fun=reduced_obj_and_grad,
            x0=z0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_z,
            tol=self.tol,
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": self.tol},
        )

        t_opt, _ = _z_to_t_and_weights(res.x)
        final_inner = self.inner_lsq.optimize(
            init_cps, t_opt, target, pin_endpoints=pin_endpoints
        )
        return OptimizeResult(
            x=final_inner.x,
            success=bool(res.success),
            message=f"variable projection ({self.inner_lsq.solver.upper()} + L-BFGS-B) completed: {res.message}",
            nfev=int(getattr(res, "nfev", 1)),
            final_loss=final_inner.final_loss,
            nit=int(getattr(res, "nit", 0)),
            mse=final_inner.mse,
            rmse=final_inner.rmse,
            t_values=t_opt,
        )
