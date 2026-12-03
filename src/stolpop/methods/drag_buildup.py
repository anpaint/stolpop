import numpy as np
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import neuralfoil as nf
import openmdao.api as om
from openmdao.components.jax_explicit_comp import JaxExplicitComponent
from pathlib import Path


class DragBuildUp(om.JaxExplicitComponent):
    """
    Drag build-up subsystem block to calculate the total aircraft CD
    
    INPUTS
    -------
    aincs: np.array - From OptVL
    chords: np.array - From OptVL
    CDi: float - from OptVL
    v: float - design variable
    h: float - design variable

    OUTPUTS
    -------
    CDtot: float - Total aircraft CD



    NEEDED SETTINGS
    ---------------
    l_fus: float - fuselage length [m]
    A_max: float - fuselage maximum cross-sectional area [m^2]
    S_wetf: float - fuselage wetted area [m^2]


    """

    def initialize(self):
        """
        Initialize NeuralFoil settings
        """

        return


    def setup(self):
        """
        Setup the function for optimization
        """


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

    
    def compute_primal(self, alphas, chords, CDi, v, h):
        """
        Compute CD
        """

        # Settings
        R = 287 # Gas constant [J/kgK]
        gamma = 1.4 # Ratio of specific heats [-]
        rho = self.options["rho_lowspeed"]
        mu = self.options["mu_lowspeed"]

        # -- Fuselage CDp --

        # Compute Reynolds number
        Re_fus = rho*v*chords/mu

        # Compute Mach number
        Mach = np.sqrt(R*gamma*T)


        # Compute CDp
        fineness_f = l_fus/(np.sqrt((4*np.pi)*Amax)) # Fineness ratio
        Cff = 0.455/((jnp.log10(Re_fus)**2.58)*((1+0.144*Mach)**0.65)) # Flat plate skin-friction coefficient for fuselage
        FFf = 0.9 + 5/(fineness_f**1.5) + fineness_f/400 # Form factor for fuselage
        Qf = 1.0 # Interference factor for fuselage
        CDp_fus = (1/Sref)*(Cf*FFf*Qf*Swetf)


        # -- Wing CDp --

        # Compute Reynolds number
        Re_wing = rho*v*chords/mu

        # NeuralFoil 
        aero = nf.get_aero_from_coordinates(
            coordinates=airfoil_wing,
            alpha=alphas,
            Re=Re_wing,
            model_size=self.options["model_size"],
            n_crit=self.options["n_crit"],
        )
        cd_sec = np.asarray(aero["CD"])

        # Compute section drags
        wing_area_sum = np.sum(cd_sec * chords * dy)
        CDp_wing = wing_area_sum / Sref


        # -- Tail CDp --

        # Compute Reynolds number
        Re_tail = rho*v*chords/mu

        # NeuralFoil 
        aero = nf.get_aero_from_coordinates(
            coordinates=airfoil_tail,
            alpha=alphas,
            Re=Re_tail,
            model_size=self.options["model_size"],
            n_crit=self.options["n_crit"],
        )
        cd_sec = np.asarray(aero["CD"])

        # Compute section drags
        tail_area_sum = np.sum(cd_sec * chords * dy)
        CDp_tail = tail_area_sum / Sref
  
        # -- Total CD --
        CDptot = CDp_wing + CDp_tail + CDp_fus # Total parasitic drag
        CD_lp = CDptot*0.10 # 10% Leak and protuberance drag
        CDp_tot = CDptot + CD_lp # Total parasitic drag
        CDtot = CDi + CDp_tot

        return CDtot
