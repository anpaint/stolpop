import numpy as np
import openmdao.api as om
import os
import copy
from optvl import OVLMeshReader, OVLGroup, OVLSolver

# Import Classes From Method Files
from methods.mass import MassProperties
from methods.drag_buildup import DragBuildUp
from methods.stall_margin import NeuralFoilStallMargin
from methods.field_performance import FieldPerformance
from methods.geometry import GeometryParametrizationComp
from methods.range import Range
from methods.geom_dict import dict_from_avl
from methods.aerodynamics import Aerodynamics


class stolProblem():
    """
    Class that defines the STOL optimization problem and model
    """

    def __init__(self, 
                 stol_options:   object, # STOL airplane configuration and problem options class object 
                 solver_options: object, # OptVL and NeuralFoil options class object
                 ):
        """
        Builds the model
        """

        # Make model
        model = om.Group()


        ####### Subsystems  #######
      
        # Geometry
        model.add_subsystem(
            "geom_param",
            GeometryParametrizationComp(), 
            promotes_inputs = ["yles_in","root_chord", ("c/4_sweep","c_4_sweep"), "taper_ratio", "dihedral", "b", "eta_flap" ],
            promotes_outputs = ["xles_out", "yles_out", "zles_out", "chords_out", "span"], # b and span here as the in and out might need to get changed
        )

        # Mass
        dens_cons = 100.0 # CHANGE LATER
        model.add_subsystem(
            "mass_prop",
            MassProperties(density = dens_cons), 
            promotes_inputs = [("xles", "xles_out"),("yles", "yles_out"), ("chords", "chords_out" ), "x_cg_offset"],
            promotes_outputs = ["x_cg", "weight", "area"], # b and span here as the in and out might need to get changed
        )
        # Range

        # Given params
        eta_p = 0.75
        C = 0.32 * 1.689659e-7 # [kg/(W*s)]
        Wf_W0 = 0.104 # Fuel Weight / Gross Weight

        model.add_subsystem(
            "range_calc",
            Range(prop_eff = eta_p, sfc = C, fuel_frac = Wf_W0), 
            promotes_inputs = [("CL", "CL_cruise"),("CD", "CD_cruise"), "weight"],
            promotes_outputs = ["range", "LD"], # b and span here as the in and out might need to get changed
        )

        # Field Performance
        # Given Params
        T_max = 3558 # [N] Estimate From Continental Titan X340 with good enough prop
        mu_TO  = 0.05 # Rolling Resistance No Brakes (Hard Turf)
        mu_L   = 0.4 # Rolling Resistance With Brakes (Hard Turf)
        h      = 1.73 #[m] Estimated Wing Height Above Ground

        model.add_subsystem(
            "field_perf",
            FieldPerformance(thrust = T_max, mu_roll = mu_TO, mu_brake = mu_L, wing_height = h), 
            promotes_inputs = ["weight",("CL_Max", "CLmax"), ("CL", "CL_low"),("CD", "CDtot_low"), ("e", "e_low"),("Sref", "area"),("alpha", "alpha_low"),"span"], # Format is (Name in Function, Connected Name)
            promotes_outputs = ["total_distance"], # b and span here as the in and out might need to get changed
        )  


    

        # Mesh Reader
        inputDict = dict_from_avl(stol_options.geo_file)
        model.add_subsystem("mesh", OVLMeshReader(input_dict = copy.deepcopy(inputDict)))
        
        # Aerodynamics
        # Low Speed at SLS
        rho_low = 1.225
        mu_low = 0.0000181206
        T_low = 288.150

        # Cruise at 2500 FT AGL
        rho_cruise = 1.13786
        mu_cruise = 0.0000178723
        T_cruise = 283.197

        #NOTE:  Placeholders
        af_wing = 0.0 
        geom_dict = {}
        mass_file = {}
        nf_opts = {}


       
        model.add_subsystem(
            "aero",
            Aerodynamics(ovl_low= OVLSolver(geo_file = stol_options.geo_file), 
                         ovl_cruise= OVLSolver(geo_file = stol_options.geo_file),
                         geom_dictionary=geom_dict, 
                         neuralfoil_options=nf_opts,
                         rho_low= rho_low, 
                         mu_low=mu_low, 
                         T_low=T_low, 
                         rho_cruise=rho_cruise, 
                         mu_cruise=mu_cruise, 
                         T_cruise=T_cruise,
                         airfoil_wing= af_wing, # TODO: Add Airfoil Files
                         airfoil_tail= af_wing,
            ),
            promotes_inputs=[("xles", "xles_out"), ("yles", "yles_out"), ("zles", "zles_out"),("chords", "chords_out"), "aincs", ("Sref", "area"), "span", "x_cg", "delta_flap", "flaphinge_x", "eta_flap", "elevatorhinge_x", "weight", "V_low", "V_cruise" ],
            promotes_outputs = ["CLmax", "CDtot_low", "alpha_low", "e_low", "CL_cruise", "CDtot_cruise" ]
        )

        ######## Connections ########

        # Mesh Read to Geometry
        model.connect("mesh.Wing:yles", ["geom_param.yles_in"])

        # Geometry to Weight
        model.connect("geom_param.xles_out", ["mass_prop.xles"])
        model.connect("geom_param.xles_out", ["mass_prop.yles"])
        model.connect("geom_param.xles_out", ["mass_prop.chords"])

        # Mass to Objective 
        model.connect("mass_prop.weight", ["field_perf.weight"])
        model.connect("mass_prop.area",   ["dist.Sref"])


        # Low speed to Objective
        model.connect("lowspeed_eval.CL", ["dist.CL"])
        # TODO: Add e here to connectivity

        # Low Speed and Cruise to Respective Drag Buildups
        model.connect("lowspeed_eval.CD", ["drag_build_lowspeed.CD"])
        model.connect("cruise_eval.CD",   ["drag_build_cruise.CD"])
        

        

        # Design Variables
        model.add_design_var("geom_param.c/4_sweep"  , lower=0.0, upper=1.0)
        model.add_design_var("geom_param.taper_ratio", lower=0.1, upper=1.0)
        model.add_design_var("geom_param.root_chord" , lower=0.5, upper=4.0)
        model.add_design_var("geom_dvs.aincs",         lower=-15, upper=15)
        model.add_design_var("aero_dvs.alpha_lowspeed",lower=-15, upper=25)
        model.add_design_var("aero_dvs.v_lowspeed",    lower=0.1, upper=100)


        # Constraints
        model.add_constraint("range.range")
        model.add_constraint("stall.section_margin", upper=0.0)


        # Objective
        model.add_objective("dist.total_distance", scaler=-1e-2)


        # Define model as problem class attribute
        self.model = model

        return


    def optimize(self,
                 optimizer: str,   # Optimization algorithm to use
                 tolerance: float, # Optimization routine tolerance 
                 debug_print: list[str] = ["desvars", "ln_cons", "nl_cons", "objs"], # Optimization values to print
                 verbose: bool = True,   # Verbosity of the debug output
                 recorder_file: str = "opt_history.sql", # File name of recorder output
                 record_objectives: bool = True,
                 record_constraints: bool = True,
                 record_design_variables: bool = True,
                 recorder_includes: list[str] = ["*"]
                 ):
        """
        Runs the optimization driver
        """

        # Initialize problem
        prob = om.Problem(self.model)

        # Set driver options
        prob.driver = om.ScipyOptimizeDriver()
        prob.driver.options['optimizer'] = optimizer
        prob.driver.options["debug_print"] = debug_print
        prob.driver.options["tol"] = tolerance
        prob.driver.options["disp"] = verbose

        # Set recorder options
        prob.driver.add_recorder(om.SqliteRecorder(recorder_file))
        prob.driver.recording_options["includes"] = recorder_includes
        prob.driver.recording_options["record_objectives"] = record_objectives
        prob.driver.recording_options["record_constraints"] = record_constraints
        prob.driver.recording_options["record_desvars"] = record_design_variables

        # Setup the problem
        prob.setup(mode="rev")

        # Run the optimization
        prob.run_driver()

        self.prob = prob

        returncj

