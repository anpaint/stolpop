import numpy as np
import openmdao.api as om
from scipy.interpolate import PchipInterpolator

from .first_stall_indices import first_stall_indices


def polar_cd_at_cl(cl_polar, cd_polar, cl_target, alpha_grid):
    """
    cd at a target cl, from one strip's NeuralFoil polar.
    """
    # Pre-stall
    i_neg, i_pos = first_stall_indices(cl_polar, alpha_grid)
    cl_branch = cl_polar[i_neg:i_pos + 1]
    cd_branch = cd_polar[i_neg:i_pos + 1]

    # The interpolant needs strictly increasing cl
    min_dcl = 1e-3
    keep = []
    for k in range(len(cl_branch)):
        if not keep or cl_branch[k] > cl_branch[keep[-1]] + min_dcl:
            keep.append(k)
    cl_branch = cl_branch[keep]
    cd_branch = cd_branch[keep]

    # The interpolant needs at least 2 points
    if len(cl_branch) < 2 or not np.all(np.isfinite(cd_branch)) or not np.isfinite(cl_target):
        raise om.AnalysisError(f"No usable attached-flow branch in the NeuralFoil polar "
                               f"(cl target = {cl_target}); the section/deflection is unphysical")

    # Piecewise cubic Hermite to avoid overshoot
    interp = PchipInterpolator(cl_branch, cd_branch)

    # Do not take values past stall
    if cl_target >= cl_branch[-1]:
        return cd_branch[-1]
    if cl_target <= cl_branch[0]:
        return cd_branch[0]

    return float(interp(cl_target))
