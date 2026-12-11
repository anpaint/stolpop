import aerosandbox as asb


def airfoil_with_control(airfoil: asb.Airfoil, deflection: float, hinge_x: float) -> asb.Airfoil:
    """
    Deflected the airfoil with specified control surface

    Not complex-step safe (AeroSandbox's geometry and NeuralFoil's Kulfan fit are not),
    so derivatives with respect to deflection and hinge_x are finite differences.
    """
    return airfoil.add_control_surface(deflection=float(deflection), hinge_point_x=float(hinge_x))
