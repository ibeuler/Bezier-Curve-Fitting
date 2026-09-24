import numpy as np

def chord_length_parameterize(data):
    """
    Parameterize data points based on cumulative chord length.
    
    Args:
        data (np.ndarray): Data points of shape (n_samples, dim).
        
    Returns:
        np.ndarray: Parameter values in [0, 1] of shape (n_samples,).
    """
    data = np.asarray(data)
    if len(data) <= 1:
        return np.zeros(len(data))
        
    diffs = np.diff(data, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    
    cum_dists = np.zeros(len(data))
    cum_dists[1:] = np.cumsum(dists)
    
    total_len = cum_dists[-1]
    if total_len == 0:
        return np.linspace(0, 1, len(data))
        
    return cum_dists / total_len

def initialize_control_points(data, n_ctrl, pin_endpoints=True):
    """
    Initialize control points by sampling uniformly spaced points from the data.
    
    Args:
        data (np.ndarray): Data points of shape (n_samples, dim).
        n_ctrl (int): Number of control points to initialize.
        pin_endpoints (bool): If True, the first and last control points are 
                              pinned to the first and last data points.
                              
    Returns:
        np.ndarray: Initial control points of shape (n_ctrl, dim).
    """
    data = np.asarray(data)
    n_samples = len(data)
    
    if n_ctrl >= n_samples:
        # If we ask for more control points than data points, just return the data points
        # padded or interpolated. Here we simply interpolate.
        t_data = np.linspace(0, 1, n_samples)
        t_ctrl = np.linspace(0, 1, n_ctrl)
        ctrl_points = np.zeros((n_ctrl, data.shape[1]))
        for d in range(data.shape[1]):
            ctrl_points[:, d] = np.interp(t_ctrl, t_data, data[:, d])
        return ctrl_points
        
    # Sample points from the data
    indices = np.linspace(0, n_samples - 1, n_ctrl, dtype=int)
    ctrl_points = data[indices].copy()
    
    if pin_endpoints:
        ctrl_points[0] = data[0]
        ctrl_points[-1] = data[-1]
        
    return ctrl_points

def compute_error(fitted, target, metric="rmse"):
    """
    Compute error between fitted points and target points.
    
    Args:
        fitted (np.ndarray): Fitted points, shape (N, dim).
        target (np.ndarray): Target points, shape (N, dim).
        metric (str): "rmse" or "mse" or "mae".
        
    Returns:
        float: Computed error.
    """
    diff = fitted - target
    if metric == "mse":
        return np.mean(diff ** 2)
    elif metric == "rmse":
        return np.sqrt(np.mean(diff ** 2))
    elif metric == "mae":
        return np.mean(np.abs(diff))
    else:
        raise ValueError(f"Unknown metric {metric}")
