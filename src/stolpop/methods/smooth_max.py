import numpy as np


def smooth_max(x: np.ndarray, ks_rho: float, axis: int = -1) -> np.ndarray:
    """
    Kreisselmeier-Steinhauser (KS) smooth maximum along one axis

        KS(x) = max(x) + (1/rho) * ln( sum( exp(rho * (x - max(x))) ) )
    """

    x_max = np.max(np.real(x), axis=axis, keepdims=True)
    ks = x_max + np.log(np.sum(np.exp(ks_rho * (x - x_max)), axis=axis, keepdims=True)) / ks_rho

    return np.squeeze(ks, axis=axis)
