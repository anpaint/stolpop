import numpy as np
import neuralfoil as nf
from optvl import OVLSolver


def find_CLmax(x, xmap, flapped, optvl_options, neuralfoil_options) -> float:
    """
    Finds trimmed CLmax using method of critical sections

    INPUTS
    -------
    x: np.array  - 
    xmap: list - 
    flapped: bool - 
    optvl_options: dict - 
    nerualfoil_options: dict -

    OUTPUTS
    -------
    CLmax: float - Trimmed CLmax
    """

    # Initialize solver
    if ovl is None:
        ovl = OVLSolver(geo_file=configuration_file, mass_file=mass_file, debug=False)

    # Set Mach number
    ovl.set_parameter("Mach", 0.1)

    # Trim if specified
    if trim:
        ovl.set_constraint("elevator", "Cm", 0.00)

    # Set flap detent angle
    ovl.set_control_deflection("flap", flap_detent)




    return CLmax
