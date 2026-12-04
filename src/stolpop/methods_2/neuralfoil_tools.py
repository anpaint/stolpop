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


def airfoil_with_control(airfoil: asb.Airfoil, deflection: float, hinge_x: float) -> asb.Airfoil:
    """
    Airfoil with a deflected trailing-edge control surface.

    Args:
        airfoil:    AeroSandbox airfoil (undeflected)
        deflection: control surface deflection [deg], trailing-edge down positive
                    (same sign convention as AVL control surfaces with gain +1)
        hinge_x:    hinge location as a fraction of chord [-]

    Returns:
        The deflected AeroSandbox airfoil

    Always goes through add_control_surface (even at 0 deg): it repanels the
    airfoil, so skipping it at 0 deg would make a small jump between 0 deg and
    a tiny deflection.
    """
    return airfoil.add_control_surface(deflection=float(deflection), hinge_point_x=float(hinge_x))


def run_neuralfoil(airfoil: asb.Airfoil, alpha, Re, nf_options: dict) -> dict:
    """
    NeuralFoil analysis of an AeroSandbox airfoil, so every component calls it the same way.

    nf.get_aero_from_airfoil takes care of a deflected airfoil: the deflected
    trailing edge rotates the chord line, and NeuralFoil adds that rotation back
    so alpha stays measured from the ORIGINAL (undeflected) chord, the same
    reference AVL uses. Re is rescaled to the original chord the same way.

    (The airfoil method Airfoil.get_aero_from_neuralfoil() is not used on
    purpose: it blends in a 360-degree post-stall model by default, which would
    change the lift curve near cl_max.)

    Args:
        airfoil:    AeroSandbox airfoil (deflected or not)
        alpha:      angle(s) of attack [deg]
        Re:         Reynolds number(s), broadcast against alpha
        nf_options: {"model_size": str, "n_crit": float}

    Returns:
        NeuralFoil output dictionary ("CL", "CD", "CM", ...)
    """
    return nf.get_aero_from_airfoil(
        airfoil=airfoil,
        alpha=alpha,
        Re=Re,
        model_size=nf_options["model_size"],
        n_crit=nf_options["n_crit"],
    )


def first_stall_indices(cl_curve: np.ndarray, alpha_grid: np.ndarray, drop_tol: float = 0.02) -> tuple[int, int]:
    """
    Grid indices of the FIRST negative and positive stall of one lift curve.

    Starting at alpha = 0 (attached flow), walk up the alpha grid keeping
    track of the highest cl so far. The positive stall is that highest point,
    and the walk stops as soon as cl falls more than drop_tol below it, so a
    second bump of the lift curve after stall (NeuralFoil sometimes predicts
    one) is never picked. The negative stall is found the same way walking
    down in alpha.

    drop_tol keeps small NeuralFoil wiggles on the linear part of the curve
    from being taken as a stall.

    Args:
        cl_curve:   cl at each alpha of the grid
        alpha_grid: angles of attack [deg], increasing
        drop_tol:   cl drop that marks the end of the attached branch

    Returns:
        i_neg, i_pos: indices of the negative stall (min cl) and positive stall (max cl)
    """
    i_start = int(np.argmin(np.abs(alpha_grid)))  # grid point closest to alpha = 0

    # Positive stall: walk up
    i_pos = i_start
    for i in range(i_start, len(cl_curve)):
        if cl_curve[i] > cl_curve[i_pos]:
            i_pos = i
        elif cl_curve[i] < cl_curve[i_pos] - drop_tol:
            break

    # Negative stall: walk down
    i_neg = i_start
    for i in range(i_start, -1, -1):
        if cl_curve[i] < cl_curve[i_neg]:
            i_neg = i
        elif cl_curve[i] > cl_curve[i_neg] + drop_tol:
            break

    return i_neg, i_pos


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
