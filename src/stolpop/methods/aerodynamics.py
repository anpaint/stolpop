import numpy as np
from optvl import OVLMeshReader, OVLSolver, OVLGroup, Differencer
import neuralfoil as nf
import openmdao.api as om

class aero(om.ExplicitComponent):
    """
    Aerodynamics evaluation subsystem.
    Calculates CLmax and cruise performance
    """

    def initialize(self):
        """
        Declare options
        """
        self.options.declare("", types=float, default=1.0, desc ="")

    
    def setup(self):
        """
        Setup inputs and outputs
        """

        # Inputs

        # Outputs


        return

    def compute(self, inputs, outputs):
        """
        Aerodynamics computation routine:
        1. Calculate cruise condition performance
        2. Calculate CLmax
        """


        # Calculate cruise CL, CD

        # Find CLmax given velocity

        # return cruise CL, CD and CLmax




