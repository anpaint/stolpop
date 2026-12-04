import numpy as np
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import neuralfoil as nf
import openmdao.api as om
from openmdao.components.jax_explicit_comp import JaxExplicitComponent
from pathlib import Path
from aerosandbox.geometry.airfoil.airfoil_families import get_coordinates_from_raw_dat


class NeuralFoilStallMargin(om.JaxExplicitComponent):
    """
    NeuralFoil subsystem class for sectional Clmax estimations
    JAX-ified for derivatives
    """

    def initialize(self):
        """
        Initialize NeuralFoil settings for optimization
        """

        self.options.declare("airfoil_coordinates", types=np.ndarray, desc="Airfoil coordinates from .dat")
        self.options.declare("n_sections", types=int, desc="Number of wing sections")
        self.options.declare("n_alpha", types=int, default=100)
        self.options.declare("alpha_min", types=float, default=0.0)
        self.options.declare("alpha_max", types=float, default=25.0)
        self.options.declare("smooth_beta", types=float, default=20.0, desc="Smooth maximum parameter")
        self.options.declare("n_crit", types=float, default=9.0)
        self.options.declare("model_size", types=str, default="xlarge")
        self.options.declare("rho_lowspeed", types=float, default=1.225, desc="Air density at lowspeed condition")
        self.options.declare("mu_lowspeed", types=float, default=1.789e-5, desc="Dynamic viscosity at lowspeed condition")

        return


    def setup(self):
        """
        Setup the function for optimization
        """

        # Number of sections
        n = self.options["n_sections"]

        # Load airfoil
        self._airfoil = self.options['airfoil_coordinates']

        # Fixed alpha evaluation grid
        self._alpha_grid = tuple(
            np.linspace(
                self.options["alpha_min"],
                self.options["alpha_max"],
                self.options["n_alpha"]
            ).tolist()
        )

        # Inputs
        self.add_input("chords", shape=n, units="m", lower=1e-4)
        self.add_input("cls_lowspeed", shape=n, units="", lower=-2.0)
        self.add_input("v_lowspeed", val=10.0, units="m/s", lower=0.1)

        # Outputs
        self.add_output("cl_max", shape=n, desc="Sectional maximum lift coefficients")
        # self.add_output("Re", shape=n, desc="Sectional Reynolds numbers")

        return


    def get_self_statics(self):
        """
        Define fixed quantities
        """

        return (
            self._airfoil,
            self._alpha_grid,

            self.options["model_size"],
            self.options["n_crit"],
            self.options["xtr_upper"],
            self.options["xtr_lower"],
            self.options["smooth_beta"],

            self.options["rho_lowspeed"],
            self.options["mu_lowspeed"],
        )

    def compute_primal(self, chords, cls_lowspeed, v_lowspeed):
        """
        Compute actual Clmax's
        """

        # Compute Reynolds number
        rho = self.options["rho_lowspeed"]
        mu = self.options["mu_lowspeed"]
        Re = rho*v_lowspeed*chords/mu

        # NeuralFoil polar
        alpha = (jnp.asarray(self._alpha_grid))
        alpha_cases = jnp.tile(alpha, len(chords))
        Re_cases = jnp.repeat(Re, len(alpha))
        aero = nf.get_aero_from_coordinates(coordinates=self._airfoil, 
                                            alpha=alpha_cases, Re=Re_cases,
                                            model_size=self.options["model_size"], n_crit=self.options["n_crit"])
        cl = aero["CL"].reshape(len(chords), len(alpha))

        # Smooth max
        beta = self.options["smooth_beta"]
        cl_max = (logsumexp(beta*cl, axis=1) / beta)

        # Stall margin
        cl_margin = cl_max - cls_lowspeed

        return cl_margin
    