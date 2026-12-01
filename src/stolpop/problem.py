import numpy as np
import openmdao.api as om
import os
from optvl import OVLMeshReader, OVLGroup, Differencer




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
        model = om.group()


        # Subsystems
        geom_dvs = model.add_subsystem("geometry_dvs", om.IndepVarComp())
        aero_dvs = model.add_subsystem("aero_dvs", om.IndepVarComp())
        model.add_subsystem("mesh",              OVLMeshReader(geom_file=stol_options.geo_file))
        model.add_subsystem("geom_param",        GeometryParametrizationComp())
        model.add_subsystem("mass_props",        MassProperties(stol_options.mass_properties))
        model.add_subsystem("cruise_eval",
                            OVLGroup(
                                geom_file=stol_options.geo_file,
                                output_stability_derivs=True, write_grid=True,
                                input_param_vals=True, input_ref_vals=True,
                                output_dir=solver_options.output_directory,
                                ),
                            )
        model.add_subsystem("lowspeed_eval",
                            OVLGroup(
                                geom_file=stol_options.geo_file,
                                output_stability_derivs=True, write_grid=True,
                                input_param_vals=True, input_ref_vals=True,
                                output_dir=solver_options.output_directory,
                                ),
                            )
        model.add_subsystem("stall_margin",      NeuralFoilStallMargin())
        model.add_subsystem("field_performance", FieldPerformance())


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

        return

