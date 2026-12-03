import numpy as np
import neuralfoil as nf
import openmdao.api as om
from optvl import OVLSolver

from methods.dragbuildup import dragbuildup
from methods.stall import stall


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
        Compute stall CLmax/CDmax and Cruise CL/CD 
        """

        
        # -- Lowspeed Analysis -- #

        # Compute Reynolds number
        low_Re_l = low_rho*V_low/mu_low

        # Compute Mach number
        low_Mach = V_low/np.sqrt(gamma*R*T_low)

        # Compute CLmax
        low_total_forces, low_strip_wing, low_strip_tail, low_delta_elevator = stall(
            ovl=ovl,                  # OptVL solver isntance to use
            Re_l=low_Re_l,                # Reynolds Number / length 
            Mach=low_Mach,                # Mach number
            airfoil=airfoil_wing,          # Airfoil AeroSandbox object
            hinge_x=flaphinge_x,          # Flap hinge x/c location [-]
            flap_detent=delta_flap,  # flap deployment angle [deg]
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
        CDtot = dragbuildup(
            Re_l=low_Re_l,
            Mach=low_Mach,
            Sref=Sref,
            strip_wing=low_strip_wing,
            airfoil_wing=airfoil_wing,     # Airfoil AeroSandbox object
            delta_flap=delta_flap,
            etas_flap=etas_flap,
            flaphinge_x=flaphinge_x, 
            strip_tail=low_strip_tail,
            delta_elevator=low_delta_elevator, 
            elevatorhinge_x=elevatorhinge_x,
            airfoil_tail=airfoil_tail,     # Airfoil AeroSandbox object
            CDi=total_forces['CDi'],
            Amax_fus=Amax_fus,
            l_fus=l_fus,
            S_wetfus=S_wetfus,
            neuralfoil_option=neuralfoil_options,
            alpha_range=(-30, 30), dalpha=0.25, 
            )

        
        # -- Cruise Analysis -- #
        
        # Cruise cruise Reynolds number
        cruise_Re_l = cruise_rho*V_cruise/mu_cruise

        # Compute cruise Mach number
        cruise_Mach = V_cruise/np.sqrt(gamma*R*T_cruise)

        # Compute cruise CL
        cruise_CL = Wairplane/(q_cruise*Sref)

        # Cruise OptVL assessment
        ovl.set_parameter("Mach", cruise_Mach)
        ovl.set_trim_condition("CL", cruise_CL)
        ovl.set_control_deflection("flap", 0.00)
        ovl.set_constraint("elevator", "Cm", 0.00)
        ovl.exectute_run()

        cruie_strip = ovl.get_strip_forces()
        cruise_total_forces = ovl.get_total_forces()
        cruise_strip_wing = cruie_strip['wing']
        cruise_strip_tail = cruie_strip['tail']
        cruise_delta_elevator = (ovl.get_control_deflections())['elevator']

        # Drag buildup
        CDtot = dragbuildup(
            Re_l=cruise_Re_l,
            Mach=cruise_Mach,
            Sref=Sref,
            strip_wing=cruise_strip_wing,
            airfoil_wing=airfoil_wing,     # Airfoil AeroSandbox object
            delta_flap=0.00,
            etas_flap=etas_flap,
            flaphinge_x=flaphinge_x, 
            strip_tail=low_strip_tail,
            delta_elevator=cruise_delta_elevator, 
            elevatorhinge_x=elevatorhinge_x,
            airfoil_tail=airfoil_tail,     # Airfoil AeroSandbox object
            CDi=total_forces['CDi'],
            Amax_fus=Amax_fus,
            l_fus=l_fus,
            S_wetfus=S_wetfus,
            neuralfoil_option=neuralfoil_options,
            alpha_range=(-30, 30), dalpha=0.25, 
            )
        

        return outputs
