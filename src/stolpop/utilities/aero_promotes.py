from stolpop.methods.AeroCondition import GEOMETRY_INPUTS

# Inputs of AeroCondition that get a different name at the model level
AERO_ALIASES = {"wing_aincs": "aincs", "Sref": "area"}


def aero_promotes(extra):
    """Promoted inputs of an AeroCondition group: geometry (with aliases) plus condition inputs."""
    geometry = [(name, AERO_ALIASES[name]) if name in AERO_ALIASES else name for name in GEOMETRY_INPUTS]
    return geometry + extra
