import numpy as np
import neuralfoil as nf
import aerosandbox as asb

def section_clmax(coords, chords, Re_l, alpha_grid, neuralfoil_options):
    """
    Batched Clmax of one airfoil shape at many chords. Returns array len(chords).
    """
    if chords.size == 0:
        return np.array([0.0])
    chords = np.asarray(chords, dtype=float)
    alpha_cases = np.tile(alpha_grid, len(chords))
    Re_cases = np.repeat(Re_l * chords, len(alpha_grid))
    aero = nf.get_aero_from_coordinates(
        coordinates=coords, alpha=alpha_cases, Re=Re_cases,
        model_size=neuralfoil_options["model_size"], n_crit=neuralfoil_options["n_crit"],
    )
    cl = np.asarray(aero["CL"]).reshape(len(chords), len(alpha_grid))

    return cl.max(axis=1)