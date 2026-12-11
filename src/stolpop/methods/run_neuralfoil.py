import neuralfoil as nf
import aerosandbox as asb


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
