import numpy as np
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error


def compute_rmse(real, pred):
    return np.sqrt(mean_squared_error(real, pred))


def compute_curvature(x, y):
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    curvature = np.abs(ddx * dy - dx * ddy) / (dx**2 + dy**2) ** 1.5
    return curvature.mean()


def compute_slope(series):
    return linregress(np.arange(len(series)), series)[
        0
    ]  # [0] because we only want the slope
