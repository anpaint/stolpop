"""
Small helper functions shared by the NeuralFoil-based subsystems
(StallMargin.py and DragBuildup.py).

NeuralFoil is written with plain NumPy (through aerosandbox.numpy), so it can
NOT be traced by JAX. The components that use it are ordinary OpenMDAO
ExplicitComponents and compute their own finite-difference partials.
"""

import numpy as np
import neuralfoil as nf
import aerosandbox as asb


# Kulfan (CST) fits of deflected airfoils are cached, because the same
# (airfoil, deflection, hinge) is requested many times per optimizer iteration.
_KULFAN_CACHE = {}
_KULFAN_CACHE_MAX = 64


def kulfan_with_control(airfoil: asb.Airfoil, deflection: float, hinge_x: float) -> dict:
    """
    Kulfan parameters of an airfoil with a trailing-edge control surface.

    Args:
        airfoil:    AeroSandbox airfoil (undeflected)
        deflection: control surface deflection [deg], trailing-edge down positive
                    (same sign convention as AVL control surfaces with gain +1)
        hinge_x:    hinge location as a fraction of chord [-]

    Returns:
        Kulfan parameter dictionary that NeuralFoil accepts
    """
    key = (airfoil.name, float(deflection), float(hinge_x))
    if key in _KULFAN_CACHE:
        return _KULFAN_CACHE[key]

    # Always go through add_control_surface (even at 0 deg): it repanels the
    # airfoil, so skipping it at 0 deg would make a small jump between
    # 0 deg and a tiny deflection.
    # NOTE: to_kulfan_airfoil() normalizes the deflected airfoil, so NeuralFoil's
    # chord line runs from the LE to the deflected TE (rotated from the
    # undeflected chord). This does not change cl_max, which is all the
    # stall margin needs, and the drag polar is read at a cl, not an alpha.
    deflected = airfoil.add_control_surface(deflection=float(deflection), hinge_point_x=float(hinge_x))
    kulfan = deflected.to_kulfan_airfoil().kulfan_parameters

    # Keep the cache from growing forever during a long optimization
    if len(_KULFAN_CACHE) >= _KULFAN_CACHE_MAX:
        _KULFAN_CACHE.clear()
    _KULFAN_CACHE[key] = kulfan

    return kulfan


def run_neuralfoil(kulfan: dict, alpha, Re, nf_options: dict) -> dict:
    """
    Thin wrapper around NeuralFoil so every component calls it the same way.

    Args:
        kulfan:     Kulfan parameters of the airfoil
        alpha:      angle(s) of attack [deg]
        Re:         Reynolds number(s), broadcast against alpha
        nf_options: {"model_size": str, "n_crit": float}

    Returns:
        NeuralFoil output dictionary ("CL", "CD", "CM", ...)
    """
    return nf.get_aero_from_kulfan_parameters(
        kulfan_parameters=kulfan,
        alpha=alpha,
        Re=Re,
        model_size=nf_options["model_size"],
        n_crit=nf_options["n_crit"],
    )


def smooth_max(x: np.ndarray, ks_rho: float, axis: int = -1) -> np.ndarray:
    """
    Kreisselmeier-Steinhauser (KS) smooth maximum along one axis.

        KS(x) = max(x) + (1/rho) * ln( sum( exp(rho * (x - max(x))) ) )

    Subtracting max(x) inside the exponential keeps it from overflowing.
    KS(x) >= max(x), and the overestimate is at most ln(N)/rho; in practice
    it is much smaller because only the points near the peak contribute.
    A larger rho is closer to the true max but less smooth.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    ks = x_max + np.log(np.sum(np.exp(ks_rho * (x - x_max)), axis=axis, keepdims=True)) / ks_rho
    return np.squeeze(ks, axis=axis)
