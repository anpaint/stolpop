import numpy as np
import openmdao.api as om

# NOTE:
# Bro Is saying that there doesn't need to be special handling with the global versus local variables, I am assuming that this will come when the model is connected together so I am just going to add in the functions before debugging later

class Range(om.ExplicitComponent):
    """
    Range calculation class (Breguet, propeller)

    Derivatives: complex step.
    """

    def initialize(self):
        # Assumed Givens
        self.options.declare("prop_eff", default = 0.75, desc = "Propeller Efficiency")
        self.options.declare("sfc", default = 0.1, desc="Fuel use per unit power [kg/(W*s)]")
        self.options.declare("fuel_mass", default = 73.5, desc = "Fuel Mass [kg]")


    def setup(self):
        self.add_input("CL", val = 0.5)
        self.add_input("CD", val = 0.05)
        self.add_input("weight", units = "N", desc = "Structural Weight" )
        self.add_output("range", units = "m")
        self.add_output("LD", desc = "Lift to Drag Ratio")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        CL = inputs["CL"]
        CD = inputs["CD"]
        weight = inputs["weight"]

        eta = self.options["prop_eff"]

        g = 9.81
        sfc = self.options["sfc"]
        fuel_weight  = self.options["fuel_mass"] * g
        # Assume L/D Estimation of CL/CD and Calculate Fuel Fraction


        ff = fuel_weight/weight
        LD = CL/CD

        W1 = weight                 # end of cruise
        W0 = weight + fuel_weight   # start of cruise

        cp = sfc*g

        outputs["range"] = (eta/cp)*LD*np.log(W0/W1)
        outputs["LD"] = LD
