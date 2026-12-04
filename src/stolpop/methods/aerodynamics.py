import numpy as np
import neuralfoil as nf
import openmdao.api as om
from optvl import OVLSolver

from methods.dragbuildup import dragbuildup
from methods.stall import stall



def _scalar(x):
    """OpenMDAO hands out shape-(1,) arrays; OptVL setters need plain floats"""
    return float(np.asarray(x).item())


class Aerodynamics(om.ExplicitComponent):
    """
    Aerodynamics solver

    NEEDED INPUTS:
    - geom_dictionary?
    - mass_file?
    - low_h
    - V_low
    - gamma
    - R
    - airfoil_wing
    - flaphinge_x
    - delta_flap
    - etas_flap
    - Sref
    - airfoil_tail
    - elevatorhinge_x
    - Amax_fus
    - l_fus
    - neuralfoil_options
    - cruise_h
    - V_cruise
    - Wairplane


    """

    def initialize(self):
        """
        Initialize stuff
        """
        

        # Dictionary Inputs and OVL Instances
        self.options.declare("geom_dictionary", types = dict, default = None, recordable = False)
        self.options.declare("neuralfoil_options", types = dict, default = None, recordable = False)
        self.options.declare("ovl_low", types = OVLSolver, recordable = False) # Need to Pass In Geometry Dict and Mass File in from Outside
        self.options.declare("ovl_cruise", types = OVLSolver, recordable = False)

        # Surface and control names, exactly as written in the .avl file
        self.options.declare("wing_name", types=str, default="Wing")
        self.options.declare("tail_name", types=str, default="Tail")

        # Low Speed Flight Conditions
        self.options.declare("mu_low", types =float, default = 1.0, desc = "Dynamic Viscosity at Takeoff")
        self.options.declare("rho_low", types =float, default = 1.0, desc = "Air Density at Takeoff", units = "kg/(m**3)")
        self.options.declare("T_low", types =float, default =291.15, desc = "Air Density at Takeoff", units = "K")

        # Cruise Flight Conditions
        self.options.declare("h_cruise", types =float, default = 1.0, desc = "Height of Cruise", units = "m")
        self.options.declare("mu_cruise", types =float, default = 1.0, desc = "Dynamic Viscosity at Cruise")
        self.options.declare("rho_cruise", types =float, default = 1.0, desc = "Air Density at Cruise", units = "kg/(m**3)")
        self.options.declare("T_cruise", types =float, default =291.15, desc = "Air Density at Cruise", units = "K")
        

        # Fixed Geometry Inputs
        self.options.declare("airfoil_wing",recordable = False, desc = "Aerosandbox Airfoil" ) 
        self.options.declare("airfoil_tail",recordable = False, desc = 'Aerosandbox Airfoil' ) 
        self.options.declare("eta_flap_start", types=float, default=0.0, desc="Inboard end of flap, fraction of semispan")
        self.options.declare("Amax_fus", types = float, default= 1.0, desc = "Max Cross-section Area of Fuselage", units = "m**2")
        self.options.declare("l_fus", types = float, default= 1.0, desc = "Max Cross-section Area of Fuselage", units = "m**2") # Is allowed to be changed by the optimizer?
        self.options.declare("Swet_fus", types = float, default= 1.0, desc = "Wet Area of Fuselage", units = "m**2")            # Is allowed to be changed by the optimizer?

        # Universals
        self.options.declare("gamma", types =float, default = 1.4, desc = "Specific Heats Ratio")
        self.options.declare("R", types =float, default = 287.0, desc = "Specific Gas Constant")


        

    def setup(self):
        """
        Setup inputs and initialize OptVL solver for the entire optimization
        """
        # Wing Params
        for name in ("xles", "yles", "zles", "chords"):
            self.add_input(name, shape_by_conn=True, units="m")

        self.add_input("aincs", shape_by_conn = True, desc = "Section Incidence [deg]")
        self.add_input("Sref"   , desc="planform area", units="m**2")
        self.add_input("span", units="m")
        self.add_input("x_cg", units = "m", desc = "Center of Gravity Location")

        self.add_input("delta_flap", desc = "Flap Angle")
        self.add_input("flaphinge_x", desc = "X Location of Flap Hinge on Wing")
        self.add_input("eta_flap", desc = "Eta for Flaps")
        self.add_input("elevatorhinge_x", desc = "Hinge Location for Elevator")
    
        # Flight Conditions
        self.add_input("weight", desc = "Airplane Weight", units = "N")
        self.add_input("V_low", desc="Low speed Velocity", units = "m/s")
        self.add_input("V_cruise", desc="Cruise Velocity", units = "m/s")

        #- Outputs -#         
        
        self.add_output("CLmax", desc = "Low Speed CLMax")
        self.add_output("CDtot_low", desc = "Total CD of Low Speed Case")
        self.add_output("alpha_low", units="deg")
        self.add_output("e_low", desc = "Oswald Efficiency Parameter at Low Speed")

        # NOTE: May need to Add a Thing Here for CL at Low Speed
        self.add_output("CL_cruise",    desc = "CL of Cruise Case")
        self.add_output("CDtot_cruise", desc = "Total CD of Cruise Case")

        self.declare_partials(of="*", wrt="*", method="fd", form="central",
                      step=1e-3, step_calc="rel_avg")


    # Need to Set Params in OVl imports
    def _update_ovl(self,ovl, inputs):
        wing = self.options["wing_name"]
        ovl.set_surface_params({wing: {k: np.array(inputs[k], dtype=float)
                                       for k in ("xles", "yles", "zles", "chords", "aincs")}})
        Sref = _scalar(inputs["Sref"])

        xyz = np.array(ovl.get_reference_data()["XYZref"], dtype=float)
        xyz[0] = _scalar(inputs["x_cg"])
        ovl.set_reference_data({"Sref": Sref,
                                "Bref": _scalar(inputs["span"]),
                                "Cref": Sref / _scalar(inputs["span"]),
                                "XYZref": xyz})
        
    def _set_hinge(self, ovl, surf, x_hinge):
        """Move the hinge line of every control section on a surface"""
        nsec = len(ovl.get_surface_param(surf, "chords"))
        for i in range(nsec):
            old = np.atleast_1d(ovl.get_con_surf_param(surf, i, "xhinged"))
            if old.size:
                ovl.set_con_surf_param(surf, i, "xhinged", np.full(old.shape, x_hinge))

    def compute(self, inputs, outputs):
        """
        Compute stall CLmax/CDmax and Cruise CL/CD 
        """

        # Call Inputs to Variable Definition
        wing, tail = self.options["wing_name"], self.options["tail_name"]

        # Lowspeed
        V_low   = inputs["V_low"]
        rho_low = self.options["rho_low"]
        mu_low  = self.options["mu_low"]
        T_low   = self.options["T_low"]

        # Cruise
        V_cruise   = inputs["V_cruise"]
        rho_cruise = self.options["rho_cruise"]
        mu_cruise  = self.options["mu_cruise"]
        T_cruise   = self.options["T_cruise"]        
        
        # Geometry
        airfoil_wing = self.options["airfoil_wing"]
        airfoil_tail = self.options["airfoil_tail"]
        Amax_fus     = self.options["Amax_fus"]
        l_fus        = self.options["l_fus"]
        Swet_fus     = self.options["Swet_fus"]

        Sref            = _scalar(inputs["Sref"])
        delta_flap      = _scalar(inputs["delta_flap"])
        flaphinge_x     = _scalar(inputs["flaphinge_x"])
        elevatorhinge_x = _scalar(inputs["elevatorhinge_x"])
        etas_flap       = (self.options["eta_flap_start"],_scalar(inputs['eta_flap']))
        semispan = 0.5 * _scalar(inputs["span"])


        # Universals
        gamma     = self.options["gamma"]
        R         = self.options["R"]
        Wairplane = inputs["weight"]


        # Options and Solvers
        neuralfoil_options = self.options["neuralfoil_options"]
        ovl_low            = self.options["ovl_low"]
        ovl_cruise         = self.options["ovl_cruise"]


        # -- Lowspeed Analysis -- #

        # Compute Reynolds number
        low_Re_l = rho_low*V_low/mu_low

        # Compute Mach number
        low_Mach = V_low/np.sqrt(gamma*R*T_low)

        # Compute CLmax
        low_total_forces, low_strip_wing, low_strip_tail, low_delta_elevator = stall(
            ovl=ovl_low,                  # OptVL solver instance to use
            Re_l=low_Re_l,                # Reynolds Number / length 
            Mach=low_Mach,                # Mach number
            airfoil=airfoil_wing,          # Airfoil AeroSandbox object
            hinge_x=flaphinge_x,          # Flap hinge x/c location [-]
            flap_detent=delta_flap,  # flap deployment angle [deg]
            etas_flap=etas_flap,       # eta (y/(b/2)) locations of flapped sections [-]
            trim=True,                # Trim with elevator toggle
            CL_range=np.array([0.5, 1.8]),         # CL range to check for CLmax
            dCL=0.005,                             # CL increment
            alpha_range=np.array([0,30]),          # alpha range to check for clmax [deg]
            dalpha=0.1,                            # alpha increment [deg]
            neuralfoil_options=neuralfoil_options, # NeuralFoil run options
            verbose=False,                         # Verbose output toggle
            ) # TODO: What is the output CLMax here? 

        e_low = low_total_forces["e"]
        CLmax = low_total_forces["CL"]

        # Drag buildup
        CDtot_low = dragbuildup(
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
            CDi=low_total_forces['CDi'],   # NOTE: Make sure with andrew this is what I think it is
            Amax_fus=Amax_fus,
            l_fus=l_fus,
            S_wetfus = Swet_fus,
            neuralfoil_option=neuralfoil_options,
            alpha_range=(-30, 30), dalpha=0.25, 
            )

        
        # -- Cruise Analysis -- #
        
        # Cruise cruise Reynolds number
        cruise_Re_l = rho_cruise*V_cruise/mu_cruise

        # Compute cruise Mach number
        cruise_Mach = V_cruise/np.sqrt(gamma*R*T_cruise)

        # Compute cruise CL
        q_cruise = 0.5 * rho_cruise*V_cruise**2
        cruise_CL = Wairplane/(q_cruise*Sref)

        # Cruise OptVL assessment
        ovl_cruise.set_parameter("Mach", cruise_Mach)
        ovl_cruise.set_trim_condition("CL", cruise_CL)
        ovl_cruise.set_control_deflection("flap", 0.00)
        ovl_cruise.set_constraint("elevator", "Cm", 0.00)
        ovl_cruise.execute_run()

        cruise_strip           = ovl_cruise.get_strip_forces()
        cruise_total_forces   = ovl_cruise.get_total_forces()
        cruise_strip_wing     = cruise_strip['wing']
        cruise_strip_tail     = cruise_strip['tail']
        cruise_delta_elevator = (ovl_cruise.get_control_deflections())['elevator']
        
        # Drag buildup
        CDtot_cruise = dragbuildup(
            Re_l=cruise_Re_l,
            Mach=cruise_Mach,
            Sref=Sref,
            strip_wing=cruise_strip_wing,
            airfoil_wing=airfoil_wing,     # Airfoil AeroSandbox object
            delta_flap=0.00,
            etas_flap=etas_flap,
            flaphinge_x=flaphinge_x, 
            strip_tail=cruise_strip_tail,
            delta_elevator=cruise_delta_elevator, 
            elevatorhinge_x=elevatorhinge_x,
            airfoil_tail=airfoil_tail,     # Airfoil AeroSandbox object
            CDi=cruise_total_forces['CDi'], # NOTE: Make sure with Andrew this is what I think it is
            Amax_fus=Amax_fus,
            l_fus=l_fus,
            S_wetfus = Swet_fus,
            neuralfoil_option=neuralfoil_options,
            alpha_range=(-30, 30), dalpha=0.25, 
            )
        # Extract Outputs
        outputs["CLmax"]    = CLmax
        outputs["CDtot_low"]    = CDtot_low
        outputs["e_low"]        = e_low

        outputs["CDtot_cruise"] = CDtot_cruise
        outputs["CL_cruise"]    = cruise_CL
