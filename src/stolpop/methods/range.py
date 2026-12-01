import numpy as np
import openmdao.api as om

class Range(om.ExplicitComponent):
    """
    Range calculation class
    """

    def initialize(self):
        # Assumed Givens 
        self.options.declare("prop_eff", default = 0.75, desc = "Propeller Efficiency")
        self.options.declare("sfc", default = 0.32 * 1.689659e-7, desc="Fuel use per unit power [kg/(W*s)]")
        self.options.declare("fuel_frac", default = 0.104, desc = "Fuel Weight / Gross Weight")



    def setup(self):
        self.add_input("CL", val = 0.5)
        self.add_input("CD", val = 0.05) 
        self.add_input("weight", units = "N", desc = "Empty Weight Structure" )
        self.add_output("range", units = "m")
        self.add_output("LD", desc = "Lift to Drag Ratio")

        self.declare_partials("*", "*", method = "cs")

    def compute(self, inputs, outputs):
        cl = inputs["CL"]
        cd = inputs["CD"]
        We = inputs["weight"]

        eta = self.options["prop_eff"]
        ff  = self.options["fuel_fraction"]
        sfc = self.options["sfc"]
        g = 9.81

        # Assume L/D Estimation of CL/CD
        LD = cl/cd  
        W0 = We/(1.0-ff)
        W1 = We

        cp = sfc*g
        rng = (eta/cp)*LD*np.log(W0/W1)
        outputs["range"] = rng
        outputs["LD"] = LD