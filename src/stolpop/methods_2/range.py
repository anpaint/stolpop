import numpy as np
import openmdao.api as om
import jax
import jax.numpy as jnp

# NOTE:
# Bro Is saying that there doesn't need to be special handling with the global versus local variables, I am assuming that this will come when the model is connected together so I am just going to add in the functions before debugging later

class Range(om.JaxExplicitComponent):
    """
    Range calculation class
    """

    def initialize(self):
        # Assumed Givens 
        # NOTE: Cannot be List, Dict, of np.array

        self.options.declare("prop_eff", default = 0.75, desc = "Propeller Efficiency")
        self.options.declare("sfc", default = 0.32 * 1.689659e-7, desc="Fuel use per unit power [kg/(W*s)]")
        self.options.declare("fuel_frac", default = 0.104, desc = "Fuel Weight / Gross Weight")


    def setup(self):
        self.add_input("CL", val = 0.5)
        self.add_input("CD", val = 0.05) 
        self.add_input("weight", units = "N", desc = "Empty Weight Structure" )
        self.add_output("range", units = "m")
        self.add_output("LD", desc = "Lift to Drag Ratio")

    def get_self_statics(self): 
        return (
            self.options["prop_eff"],
            self.options["sfc"],
            self.options["fuel_frac"],
        )

    def compute_primal(self, CL, CD, weight ):
    
        eta = self.options["prop_eff"]
        ff  = self.options["fuel_frac"]
        sfc = self.options["sfc"]
        g = 9.81

        # Assume L/D Estimation of CL/CD
        LD = CL/CD
        W0 = weight/(1.0-ff)
        W1 = weight

        cp = sfc*g
        # Returned names must match the output names for OpenMDAO's JAX components
        range = (eta/cp)*LD*jnp.log(W0/W1)
        return range, LD
      