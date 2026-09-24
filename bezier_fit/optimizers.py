import numpy as np
from scipy.optimize import minimize
from .core import bernstein_basis

class OptimizeResult:
    def __init__(self, x, success, message, nfev, final_loss):
        self.x = x
        self.success = success
        self.message = message
        self.nfev = nfev
        self.final_loss = final_loss

class ScipyOptimizer:
    def __init__(self, method='L-BFGS-B', tol=1e-6, max_iter=1000):
        self.method = method
        self.tol = tol
        self.max_iter = max_iter

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        """
        Optimize control points using SciPy.
        """
        n_points, dim = initial_control_points.shape
        n = n_points - 1
        n_eval = len(t_values)
        
        # Precompute B matrix
        B = np.zeros((n_eval, n_points))
        for i in range(n_points):
            B[:, i] = bernstein_basis(n, i, t_values)
            
        def pack(cps):
            if pin_endpoints and n_points > 2:
                return cps[1:-1].flatten()
            return cps.flatten()
            
        def unpack(x):
            cps = initial_control_points.copy()
            if pin_endpoints and n_points > 2:
                cps[1:-1] = x.reshape(-1, dim)
            else:
                cps = x.reshape(n_points, dim)
            return cps
            
        def objective(x):
            cps = unpack(x)
            fitted = B @ cps
            diff = fitted - target_points
            loss = np.sum(diff ** 2)
            return loss
            
        def jacobian(x):
            cps = unpack(x)
            fitted = B @ cps
            diff = fitted - target_points
            
            # gradient w.r.t control points is 2 * B^T @ diff
            grad_cps = 2 * (B.T @ diff)
            
            if pin_endpoints and n_points > 2:
                return grad_cps[1:-1].flatten()
            return grad_cps.flatten()

        x0 = pack(initial_control_points)
        res = minimize(
            objective, 
            x0, 
            method=self.method, 
            jac=jacobian,
            tol=self.tol,
            options={'maxiter': self.max_iter}
        )
        
        final_cps = unpack(res.x)
        return OptimizeResult(
            x=final_cps,
            success=res.success,
            message=res.message,
            nfev=res.nfev,
            final_loss=res.fun
        )


class AdamOptimizer:
    def __init__(
        self,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        max_iter=1000,
        tol=1e-6,
        patience=10,
        backend="auto",
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.max_iter = max_iter
        self.tol = tol
        self.patience = patience
        if backend not in {"auto", "numpy", "torch"}:
            raise ValueError("backend must be 'auto', 'numpy', or 'torch'")
        self.backend = backend

    def optimize(self, initial_control_points, t_values, target_points, pin_endpoints=True):
        """
        Optimize control points with Adam.

        The NumPy backend uses the analytical least-squares gradient and is
        always available. The optional PyTorch backend is useful when callers
        already depend on PyTorch; ``backend='auto'`` selects it when
        installed and otherwise falls back to NumPy.
        """
        if self.backend in {"auto", "torch"}:
            try:
                import torch
            except ImportError:
                if self.backend == "torch":
                    raise ImportError(
                        "PyTorch is required for backend='torch'. "
                        "Install it with `pip install torch` or use backend='numpy'."
                    ) from None
            else:
                return self._optimize_torch(
                    torch, initial_control_points, t_values, target_points, pin_endpoints
                )
        return self._optimize_numpy(
            initial_control_points, t_values, target_points, pin_endpoints
        )

    def _prepare_basis(self, initial_control_points, t_values):
        n_points, dim = initial_control_points.shape
        n = n_points - 1
        n_eval = len(t_values)
        B_np = np.zeros((n_eval, n_points))
        for i in range(n_points):
            B_np[:, i] = bernstein_basis(n, i, t_values)
        return n_points, dim, B_np

    def _optimize_numpy(self, initial_control_points, t_values, target_points, pin_endpoints):
        n_points, dim, B = self._prepare_basis(initial_control_points, t_values)
        if pin_endpoints and n_points > 2:
            params = initial_control_points[1:-1].astype(np.float64, copy=True)
            fixed = initial_control_points[[0, -1]].astype(np.float64, copy=True)
        else:
            params = initial_control_points.astype(np.float64, copy=True)
            fixed = None
        m1 = np.zeros_like(params)
        m2 = np.zeros_like(params)
        best_loss = float("inf")
        best_cps = None
        stale_steps = 0
        target_points = np.asarray(target_points, dtype=np.float64)

        for step in range(1, self.max_iter + 1):
            if fixed is None:
                current_cps = params
            else:
                current_cps = np.vstack((fixed[0], params, fixed[1]))
            diff = B @ current_cps - target_points
            loss = float(np.sum(diff ** 2))
            grad = 2.0 * (B.T @ diff)
            if fixed is not None:
                grad = grad[1:-1]
            m1 = self.beta1 * m1 + (1.0 - self.beta1) * grad
            m2 = self.beta2 * m2 + (1.0 - self.beta2) * (grad * grad)
            params -= self.lr * (m1 / (1.0 - self.beta1 ** step)) / (
                np.sqrt(m2 / (1.0 - self.beta2 ** step)) + self.eps
            )
            if loss < best_loss - self.tol:
                best_loss = loss
                best_cps = current_cps.copy()
                stale_steps = 0
            else:
                stale_steps += 1
            if stale_steps >= self.patience:
                break

        if best_cps is None:
            best_cps = current_cps.copy()
        stopped_early = stale_steps >= self.patience
        return OptimizeResult(
            x=best_cps,
            success=stopped_early or best_loss <= self.tol,
            message="Converged" if stopped_early else "Maximum iterations reached",
            nfev=step,
            final_loss=best_loss,
        )

    def _optimize_torch(
        self, torch, initial_control_points, t_values, target_points, pin_endpoints
    ):
        n_points, dim, B_np = self._prepare_basis(initial_control_points, t_values)
        B_tensor = torch.tensor(B_np, dtype=torch.float32)
        target_tensor = torch.tensor(target_points, dtype=torch.float32)
        if pin_endpoints and n_points > 2:
            inner_cps = torch.tensor(initial_control_points[1:-1], dtype=torch.float32, requires_grad=True)
            first_cp = torch.tensor(initial_control_points[0:1], dtype=torch.float32)
            last_cp = torch.tensor(initial_control_points[-1:], dtype=torch.float32)
            params = [inner_cps]
        else:
            cps = torch.tensor(initial_control_points, dtype=torch.float32, requires_grad=True)
            params = [cps]
        optimizer = torch.optim.Adam(
            params,
            lr=self.lr,
            betas=(self.beta1, self.beta2),
            eps=self.eps,
        )
        best_loss = float('inf')
        best_cps = None
        patience_counter = 0
        for step in range(1, self.max_iter + 1):
            optimizer.zero_grad()
            if pin_endpoints and n_points > 2:
                current_cps = torch.cat([first_cp, inner_cps, last_cp], dim=0)
            else:
                current_cps = cps
            fitted = torch.matmul(B_tensor, current_cps)
            loss = torch.sum((fitted - target_tensor) ** 2)
            loss.backward()
            optimizer.step()
            current_loss = loss.item()
            if current_loss < best_loss - self.tol:
                best_loss = current_loss
                best_cps = current_cps.detach().cpu().numpy().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= self.patience:
                break
        if best_cps is None:
            if pin_endpoints and n_points > 2:
                best_cps = torch.cat([first_cp, inner_cps, last_cp], dim=0).detach().cpu().numpy()
            else:
                best_cps = cps.detach().cpu().numpy()
        return OptimizeResult(
            x=best_cps,
            success=(patience_counter >= self.patience),
            message="Converged" if patience_counter >= self.patience else "Maximum iterations reached",
            nfev=step,
            final_loss=best_loss
        )
