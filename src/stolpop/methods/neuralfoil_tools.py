import numpy as np
import neuralfoil as nf
import aerosandbox as asb


def airfoil_with_control(airfoil: asb.Airfoil, deflection: float, hinge_x: float) -> asb.Airfoil:
    """
    Deflected the airfoil with specified control surface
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
    Kreisselmeier-Steinhauser (KS) smooth maximum along one axis.

        KS(x) = max(x) + (1/rho) * ln( sum( exp(rho * (x - max(x))) ) )
    """

    x_max = np.max(x, axis=axis, keepdims=True)
    ks = x_max + np.log(np.sum(np.exp(ks_rho * (x - x_max)), axis=axis, keepdims=True)) / ks_rho
    
    return np.squeeze(ks, axis=axis)
