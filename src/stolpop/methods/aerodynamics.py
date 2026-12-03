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

        
        # -- Lowspeed Analysis -- #

        # Compute CLmax
        CLmax, Res, areas, downwash = stall(
            ovl=ovl,                  # OptVL solver isntance to use
            Re_l=Re_l,                # Reynolds Number / length 
            Mach=Mach,                # Mach number
            airfoil=airfoil,          # Airfoil AeroSandbox object
            hinge_x=hinge_x,          # Flap hinge x/c location [-]
            flap_detent=flap_detent,  # flap deployment angle [deg]
            etas_flap=eta_flap,       # eta (y/(b/2)) locations of flapped sections [-]
            trim=True,                # Trim with elevator toggle
            CL_range=np.array([0.5, 1.8]),         # CL range to check for CLmax
            dCL=0.005,                             # CL increment
            alpha_range=np.array([0,30]),          # alpha range to check for clmax [deg]
            dalpha=0.1,                            # alpha increment [deg]
            neuralfoil_options=neuralfoil_options, # NeuralFoil run options
            verbose=False,                         # Verbose output toggle
            )

        # Drag buildup
        
        
        


    

        return outputs
