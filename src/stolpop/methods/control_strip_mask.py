import numpy as np
from optvl import OVLSolver


def control_strip_mask(ovl: OVLSolver, surf_name: str, control_name: str) -> np.ndarray:
    """
    Boolean mask of the strips (one half of a surface) that carry a control surface
    """
    control_index = ovl.get_control_names().index(control_name) + 1  # AVL uses 1-based indices

    # Spanwise location of every section that lists this control
    yles = np.asarray(ovl.get_surface_param(surf_name, "yles"), dtype=float)
    has_control = [
        control_index in np.atleast_1d(ovl.get_con_surf_param(surf_name, i, "icontd"))
        for i in range(len(yles))
    ]
    y_with_control = yles[has_control]

    # Spanwise location of every strip
    with np.errstate(divide="ignore", invalid="ignore"):
        y_strip = ovl.get_strip_forces()[surf_name]["Y LE"]

    if y_with_control.size < 2:
        return np.zeros(len(y_strip), dtype=bool)

    return (y_strip >= y_with_control.min()) & (y_strip <= y_with_control.max())
