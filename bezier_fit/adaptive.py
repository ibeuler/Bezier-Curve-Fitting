import numpy as np
from .utils import chord_length_parameterize, initialize_control_points, compute_error

def adaptive_fit(data, method="L-BFGS-B", tol=1e-3, n_min=3, n_max=50, pin_endpoints=True, optimizer_kwargs=None):
    """
    Adaptively fit a Bezier curve to data, finding the minimum number of 
    control points that satisfies the given error tolerance.
    
    Args:
        data (np.ndarray): Data points of shape (n_samples, dim).
        method (str): "adam" or a scipy minimize method (e.g. "L-BFGS-B").
        tol (float): Target RMSE error tolerance.
        n_min (int): Minimum number of control points to start with.
        n_max (int): Maximum number of control points to attempt.
        pin_endpoints (bool): If True, pins the first and last control points.
        optimizer_kwargs (dict): Extra arguments for the optimizer.
        
    Returns:
        tuple: (best_control_points, best_n_ctrl, best_error, opt_result, t_values)
    """
    from .optimizers import ScipyOptimizer, AdamOptimizer
    
    if optimizer_kwargs is None:
        optimizer_kwargs = {}
        
    if method.lower() == "adam":
        optimizer = AdamOptimizer(**optimizer_kwargs)
    else:
        optimizer = ScipyOptimizer(method=method, **optimizer_kwargs)
        
    t_values = chord_length_parameterize(data)
    
    best_error = float('inf')
    best_cps = None
    best_n_ctrl = n_min
    best_opt_result = None
    
    # We step up the control point count until tolerance is met
    # For speed, we increase by larger steps if error is very high
    current_n = n_min
    
    while current_n <= n_max:
        initial_cps = initialize_control_points(data, current_n, pin_endpoints=pin_endpoints)
        
        opt_result = optimizer.optimize(initial_cps, t_values, data, pin_endpoints=pin_endpoints)
        
        # Calculate RMSE
        from .core import evaluate_bezier
        fitted_points = evaluate_bezier(opt_result.x, t_values)
        current_error = compute_error(fitted_points, data, metric="rmse")
        
        if current_error < best_error:
            best_error = current_error
            best_cps = opt_result.x
            best_n_ctrl = current_n
            best_opt_result = opt_result
            
        if current_error <= tol:
            break
            
        # Determine next n_ctrl
        if current_error > tol * 10 and current_n < n_max / 2:
            current_n = int(current_n * 1.5)
        else:
            current_n += 2
            
    return best_cps, best_n_ctrl, best_error, best_opt_result, t_values
