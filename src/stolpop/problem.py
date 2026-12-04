import numpy as np
import openmdao.api as om
import os
import copy
from optvl import OVLMeshReader, OVLGroup, OVLSolver, Differencer
import aerosandbox as asb

# Import Classes From Method Files
from .methods.mass import MassProperties
from .methods.field_performance import FieldPerformance
from .methods.geometry import GeometryParametrizationComp
from .methods.range import Range
from .methods.aerodynamics import Aerodynamics


class STOLProblem():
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
            promotes_inputs = [("wing_yles_in", "yles_in"), 
                               ("wing_root_chord", "root_chord") , 
                               ("wing_c/4_sweep","c_4_sweep"), 
                               ("wing_taper_ratio", "taper_ratio"), 
                               ("wing_dihedral", 
                                "dihedral"), 
                                "b", 
                                "tail_yles_in", 
                                "tail_root_chord", 
                                ("tail_c/4_sweep", "tail_c_4_sweep"), 
                                "tail_taper_ratio", 
                                "tail_dihedral", 
                                "tail_b", 
                                "tail_x_root", 
                                "tail_z_root"  ],

            promotes_outputs = [("wing_xles_out"  ,"xles_out"   ), 
                                ("wing_yles_out"  ,"yles_out"   ), 
                                ("wing_zles_out"  ,"zles_out"   ), 
                                ("wing_chords_out","chords_out" ), 
                                "span",  
                                "tail_xles_out", 
                                "tail_yles_out", 
                                "tail_zles_out", 
                                "tail_chords_out"], # b and span here as the in and out might need to get changed
        )    
        # Mass
        dens_cons = 100.0 # CHANGE LATER
        tail_dens = 20
        model.add_subsystem(
            "mass_prop",
            MassProperties(density = dens_cons, tail_density = tail_dens), 
            promotes_inputs = [("xles", "xles_out"),
                               ("yles", "yles_out"), 
                               ("chords", "chords_out" ), 
                               ("tail_xles", "tail_xles_out"),
                               ("tail_yles", "tail_yles_out"),
                               ("tail_chords", "tail_chords_out"),
                                "x_cg_offset"],

            promotes_outputs = ["x_cg", 
                                "weight", 
                                "area",
                                "tail_area",
                                "tail_mass",
                                "tail_x_cg"], # b and span here as the in and out might need to get changed
        )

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
        af_wing = asb.Airfoil("naca4412")
        af_tail = asb.Airfoil("naca0012")

        nf_opts = {
            'model_size': 'large',
            'n_crit': 9
        }


       
        model.add_subsystem(
            "aero",
            Aerodynamics(ovl_low= OVLSolver(geo_file = stol_options.geo_file), 
                         ovl_cruise= OVLSolver(geo_file = stol_options.geo_file),
                         neuralfoil_options=nf_opts,
                         rho_low= rho_low, 
                         mu_low=mu_low, 
                         T_low=T_low, 
                         rho_cruise=rho_cruise, 
                         mu_cruise=mu_cruise, 
                         T_cruise=T_cruise,
                         airfoil_wing= af_wing,
                         airfoil_tail= af_tail,
            ),
            promotes_inputs=[("xles", "xles_out"), 
                             ("yles", "yles_out"), 
                             ("zles", "zles_out"),
                             ("chords", "chords_out"), 
                             "aincs", 
                             ("Sref", "area"), 
                             "span", 
                             "x_cg", 
                             "delta_flap", 
                             "flaphinge_x", 
                             ("tail_xles",   "tail_xles_out"), 
                             ("tail_yles",   "tail_yles_out"), 
                             ("tail_zles",   "tail_zles_out"),
                             ("tail_chords", "tail_chords_out"),
                             "elevatorhinge_x", 
                             "weight", 
                             "V_low", 
                             "V_cruise" ],
            promotes_outputs = ["CLmax", "CDtot_low", "e_low", "CL_cruise", "CDtot_cruise" ]
        )

        # Range
        # Given params
        eta_p = 0.75
        C = 0.32 * 1.689659e-7 # [kg/(W*s)]
        Wf_W0 = 0.104 # Fuel Weight / Gross Weight

        model.add_subsystem(
            "range_calc",
            Range(prop_eff = eta_p, sfc = C, fuel_frac = Wf_W0), 
            promotes_inputs = [("CL", "CL_cruise"),
                               ("CD", "CDtot_cruise"), "weight"],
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
            promotes_inputs = ["weight",
                               ("CL", "CLmax"),
                               ("CD", "CDtot_low"), 
                               ("e", "e_low"),
                               ("Sref", "area"),
                               "span",
                               ("v_lowspeed", "V_low")
                               ], # Format is (Name in Function, Connected Name)

            promotes_outputs = ["total_distance"], # b and span here as the in and out might need to get changed
        )  

        # Aincs Differencer
        model.add_subsystem("differ_aincs", 
                            Differencer(),
                            promotes_inputs = [("input_vec", "aincs")],
                            promotes_outputs = ["diff_vec"]
                            )
        


        ##### Starting Values #####
        # Init a basic Ovl Solver to Get Baseline Geometry
        ovl = OVLSolver(geo_file = stol_options.geo_file)
        geom = ovl.get_surface_params()

        wing = geom["Wing"]
        tail = geom["Tail"]

        # Main Wing
        model.set_input_defaults("yles_in", val = wing["yles"])
        model.set_input_defaults("root_chord", val = wing["chords"][0])
        model.set_input_defaults("taper_ratio", val = wing["chords"][-1] / wing["chords"][0])
        model.set_input_defaults(
            "c_4_sweep",
                val=(wing["xles"][-1] + 0.25 * wing["chords"][-1]) - (wing["xles"][0] + 0.25 * wing["chords"][0])
        )
        model.set_input_defaults("dihedral", val=wing["zles"][-1] - wing["zles"][0])
        model.set_input_defaults("b", val=2.0 * np.ptp(wing["yles"]), units="m")
        model.set_input_defaults("aincs", val=wing["aincs"], units="deg")


        # Tail
        model.set_input_defaults("tail_yles_in", val=tail["yles"])
        model.set_input_defaults("tail_root_chord", val=tail["chords"][0])
        model.set_input_defaults("tail_taper_ratio", val=tail["chords"][-1] / tail["chords"][0])
        model.set_input_defaults(
            "tail_c_4_sweep",
            val=(tail["xles"][-1] + 0.25 * tail["chords"][-1])
              - (tail["xles"][0] + 0.25 * tail["chords"][0])
        )

        model.set_input_defaults("tail_dihedral", val=tail["zles"][-1] - tail["zles"][0])
        model.set_input_defaults("tail_b", val=2.0 * np.ptp(tail["yles"]), units="m")
        model.set_input_defaults("tail_x_root", val=tail["xles"][0])
        model.set_input_defaults("tail_z_root", val=tail["zles"][0])

        # Flight Conditions
        model.set_input_defaults("V_low", val=25.0, units="m/s")
        model.set_input_defaults("V_cruise", val=60.0, units="m/s")

        # Control Surfaces
        model.set_input_defaults("delta_flap", val=30.0, units="deg")
        model.set_input_defaults("flaphinge_x", val=0.75)
        model.set_input_defaults("elevatorhinge_x", val=0.60)

        # Design Variables
        # Conditions
        model.add_design_var("V_low",   lower= 5.0, upper = 50.0)
        model.add_design_var("V_cruise", lower= 20.0, upper=80.0)

        # Main Wing
        model.add_design_var("c_4_sweep",   lower=0.0, upper=30.0)
        model.add_design_var("taper_ratio", lower=0.3, upper=1.0)
        model.add_design_var("root_chord",  lower=0.5, upper=4.0)
        model.add_design_var("b",           lower=6.0, upper=14.0) 
        model.add_design_var("aincs",       lower=-5.0, upper=8.0)
        # Not Adding Dihedral

        
        # Flap
        model.add_design_var("delta_flap",         lower = 10.0, upper = 40.0)
        model.add_design_var("flaphinge_x",        lower = 0.65, upper = 0.85)
        model.add_design_var("elevatorhinge_x",    lower = 0.55, upper = 0.80)
        
        # Tail    
        model.add_design_var("tail_c_4_sweep",   lower=0.0, upper=30.0)
        model.add_design_var("tail_taper_ratio", lower=0.3, upper=1.0)
        model.add_design_var("tail_root_chord",  lower=0.2, upper= 2.0)
        model.add_design_var("tail_b",           lower=1.5, upper=5.0) 

        # Constraints
        
        model.add_constraint("range", lower = 740e3, ref = 740e3)
        # model.add_constraint("stall.section_margin", upper=0.0)
        model.add_constraint("diff_vec", upper = 0.0, linear = True) # Twist Can Only Decrease


        # Objective
        model.add_objective("total_distance", ref = 100)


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
        prob.setup(mode="fwd")

        prob.final_setup()
        # prob.check_config()
        # om.view_connections(prob)
        # om.n2(prob)

        prob.run_model()
        # Run the optimization
        prob.run_driver()

        self.prob = prob

        return prob

