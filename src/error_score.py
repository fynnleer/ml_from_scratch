import numpy as np


def mean_squared_error(y: np.ndarray, y_prediction: np.ndarray) -> float:
    return (1 / y.size) * np.sum((y - y_prediction) ** 2)


def root_mean_squared_error(y: np.ndarray, y_prediction: np.ndarray) -> float:
    return np.sqrt(mean_squared_error(y, y_prediction))
