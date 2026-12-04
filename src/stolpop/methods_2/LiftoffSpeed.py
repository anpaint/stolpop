"""
LiftoffSpeed: ties the low speed velocity to the low speed CL.

The low speed CL (trimmed, flaps down, limited by the stall constraint) sets
the stall speed. Liftoff/touchdown happens at a fixed factor above it:

    V_stall = sqrt( 2 W / (rho Sref CL) )
    V_low   = k * V_stall

Without this link the low speed velocity would be free and the optimizer
would simply drive it to its lower bound.
"""

import numpy as np
import openmdao.api as om


class LiftoffSpeed(om.ExplicitComponent):

    def initialize(self):
        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("k_stall", types=float, default=1.1, desc="V_low / V_stall")

    def setup(self):
        self.add_input("CL", val=1.0, desc="Low speed lift coefficient")
        self.add_input("weight", val=1000.0, units="N", desc="Aircraft weight")
        self.add_input("Sref", val=1.0, units="m**2", desc="Wing area")

        self.add_output("V_stall", val=20.0, units="m/s")
        self.add_output("V", val=20.0, units="m/s", desc="Low speed (liftoff/touchdown) velocity")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        rho = self.options["rho"]

        # A stall speed only exists for positive lift
        # (.real: inputs are complex while OpenMDAO complex-steps the partials)
        CL = np.real(inputs["CL"][0])
        if not CL > 0.0:
            raise om.AnalysisError(f"Low speed CL = {CL:.4f} <= 0: no stall speed "
                                   "(alpha_low or delta_flap too low)")

        V_stall = np.sqrt(2.0 * inputs["weight"] / (rho * inputs["Sref"] * inputs["CL"]))

        outputs["V_stall"] = V_stall
        outputs["V"] = self.options["k_stall"] * V_stall
