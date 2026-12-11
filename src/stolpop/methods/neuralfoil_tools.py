"""
NeuralFoil helpers shared by StallMargin and SurfaceProfileDrag.

Complex step: NeuralFoil itself accepts a complex Reynolds number, and the helpers
below make every comparison (stall detection, KS shift) on the REAL part only, so a
complex step never changes which branch is taken. The airfoil geometry
(airfoil_with_control) is the exception, see there.
"""

import numpy as np
import neuralfoil as nf
import aerosandbox as asb


def airfoil_with_control(airfoil: asb.Airfoil, deflection: float, hinge_x: float) -> asb.Airfoil:
    """
    Deflected the airfoil with specified control surface

    Not complex-step safe (AeroSandbox's geometry and NeuralFoil's Kulfan fit are not),
    so derivatives with respect to deflection and hinge_x are finite differences.
    """
    return airfoil.add_control_surface(deflection=float(deflection), hinge_point_x=float(hinge_x))


def run_neuralfoil(airfoil: asb.Airfoil, alpha, Re, nf_options: dict) -> dict:
    """
    NeuralFoil analysis of an AeroSandbox airfoil, so every component calls it the same way.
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

    Positive stall is first Cl after a drop of drop_tol
    """
    cl_curve = np.real(cl_curve)  # decide on the real part (complex step)

    i_start = int(np.argmin(np.abs(alpha_grid)))  # grid point closest to alpha = 0

    # Positive stall
    i_pos = i_start
    for i in range(i_start, len(cl_curve)):
        if cl_curve[i] > cl_curve[i_pos]:
            i_pos = i
        elif cl_curve[i] < cl_curve[i_pos] - drop_tol:
            break

    # Negative stall
    i_neg = i_start
    for i in range(i_start, -1, -1):
        if cl_curve[i] < cl_curve[i_neg]:
            i_neg = i
        elif cl_curve[i] > cl_curve[i_neg] + drop_tol:
            break

    return i_neg, i_pos


def smooth_max(x: np.ndarray, ks_rho: float, axis: int = -1) -> np.ndarray:
    """
    Kreisselmeier-Steinhauser (KS) smooth maximum along one axis

        KS(x) = max(x) + (1/rho) * ln( sum( exp(rho * (x - max(x))) ) )

    The shift max(x) only keeps exp() from overflowing; any constant gives the same
    KS value, so it is taken from the real part (complex step).
    """

    x_max = np.max(np.real(x), axis=axis, keepdims=True)
    ks = x_max + np.log(np.sum(np.exp(ks_rho * (x - x_max)), axis=axis, keepdims=True)) / ks_rho

    return np.squeeze(ks, axis=axis)
