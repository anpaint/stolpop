import numpy as np
import neuralfoil as nf
import openmdao.api as om
from optvl import OVLSolver


class Aerodynamics(om.ExplicitComponent):
    """
    Aerodynamics solver
    """

    def initialize(self):
        """
        Initialize stuff
        """

        self.options.declare("density", types =float, default = 1.0, desc = "volume density of material (kg/m**3)")
        self.options.declare("tail_mass", default = 5.5, desc = "Tail Structure mass [kg]")
        self.options.declare("tail_x", default = 4.0, desc = "Tail CG x Position [m]")

        # Dictionary Geometry Input
        self.options.declare("input_dict", types = dict)
        self.options.declare("surface", types= str, default = "Wing")


        

    def setup(self):
        """
        Setup inputs and intialize OptVL solver for the entire optimization
        """

        ovl = OVLSolver(input_dict=geom_dict, mass_file=mass_file, debug=False)



    def compute(self, inputs, outputs):
        """
        Compute CLmax and Cruise CL/CD 
        """

        


        # Compute CLmax
        
        


    

        return outputs
