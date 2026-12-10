"""
STOL optimization problem built from the methods_2 subsystems.

Model layout (execution order):

    baseline   : section y-locations from the .avl file (fixed)
    geom_param : planform design variables -> section LE coordinates and chords
    mass_prop  : weight, x_cg and planform areas
    cruise     : OptVL trimmed to CL = W/qS + NeuralFoil drag build-up
    lowspeed   : OptVL at alpha_low with flaps + liftoff speed + stall margins + drag build-up
    range_calc : Breguet range from the cruise L/D       -> constraint
    field_perf : takeoff ground roll + landing roll        -> objective
    differ_aincs : twist differences                      -> linear constraint (washout)

The low speed CL (and so the stall speed) is set by the design variable
alpha_low. The stall-margin constraint (method of critical sections) stops
alpha_low at the point where the first section reaches its cl_max, so at the
optimum the low speed CL is the trimmed CLmax.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import openmdao.api as om
import aerosandbox as asb
from optvl import OVLSolver, Differencer

from stolpop.methods.geometry import GeometryParametrizationComp
from stolpop.methods.tail_sizing import TailSizing
from stolpop.methods.mass_raymer import MassProperties
from stolpop.methods.AeroCondition import AeroCondition, GEOMETRY_INPUTS
from stolpop.methods.range import Range
from stolpop.methods.field_performance import FieldPerformance
from stolpop.utilities.avl_airfoils import geo_file_with_airfoils
from stolpop.utilities.plotting import plot_planforms, plot_geometry_3d, plot_sectional_cl, plot_cg, plot_incidence, plot_convergence


import matplotlib.pyplot as plt


# Default results folder (repo/scripts/results): the .avl copy with the chosen airfoils goes here
RESULTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "results"

# Inputs of AeroCondition that get a different name at the model level
AERO_ALIASES = {"wing_aincs": "aincs", "Sref": "area"}


def aero_promotes(extra):
    """Promoted inputs of an AeroCondition group: geometry (with aliases) plus condition inputs."""
    geometry = [(name, AERO_ALIASES[name]) if name in AERO_ALIASES else name for name in GEOMETRY_INPUTS]
    return geometry + extra


class stolProblem():
    """
    Class that defines the STOL optimization problem and model
    """

    def __init__(self,
                 problem_options: object,  # Options to set for making edits to the problem
                 stol_options: object,    # STOL configuration options (needs .geo_file)
                 solver_options: object,  # NeuralFoil options (optional .nf_options)
                 ):
        """
        Builds the model
        """

        # Initialize model
        model = om.Group()


        # ------------------------------------------------------------------ #
        # Fixed parameters
        # ------------------------------------------------------------------ #

        # Low speed at sea level
        rho_low = problem_options.rho_low
        mu_low = problem_options.mu_low
        T_low = problem_options.T_low

        # Cruise at 2500 ft
        rho_cruise = problem_options.rho_cruise
        mu_cruise = problem_options.mu_cruise
        T_cruise = problem_options.T_cruise

        # Airfoils
        af_wing = stol_options.airfoil_wing
        af_tail = stol_options.airfoil_tail

        # NeuralFoil options
        nf_options = getattr(solver_options, "nf_options", {"model_size": "large", "n_crit": 9.0})

        # Fuselage options
        fuselage = {
            "l_fus":    stol_options.l_fuselage, 
            "Amax_fus": stol_options.Amax_fuselage,
            "Swet_fus": stol_options.Swet_fuselage
            }

        # Masses
        airplane_mass = stol_options.airplane_mass  # [kg]
        airplane_x_cg = stol_options.x_cg           # [m]

        # Horizontal tail volume coefficient
        c_HT = stol_options.c_HT

        # .avl file with the chosen airfoils: OptVL only knows the airfoils written in
        # the geometry file, so a temporary copy uses af_wing / af_tail on every
        # section, to match the airfoils NeuralFoil analyzes. Written to scripts/results
        # (save_results also copies it to its output folder)
        geo_file = geo_file_with_airfoils(stol_options.geo_file, {"Wing": af_wing, "Tail": af_tail},
                                          out_dir=RESULTS_DIR)
        self.geo_file = geo_file

        # Baseline geometry from the .avl file
        baseline_ovl = OVLSolver(geo_file=geo_file)
        geom = baseline_ovl.get_surface_params()
        self.baseline_ovl = baseline_ovl  # kept for the baseline-vs-final plots
        self.airplane_x_cg = airplane_x_cg  # kept for the CG plot
        wing = geom["Wing"]
        tail = geom["Tail"]


        # ------------------------------------------------------------------ #
        # Subsystems
        # ------------------------------------------------------------------ #

        # Section y-locations of the baseline
        baseline = model.add_subsystem("baseline", om.IndepVarComp())
        baseline.add_output("yles_in", val=wing["yles"], units="m")
        baseline.add_output("tail_yles_in", val=tail["yles"], units="m")

        # Tail sizing
        model.add_subsystem(
            "tail_sizing",
            TailSizing(c_HT=c_HT),
            promotes_inputs=["root_chord", "taper_ratio", "b", "c_4_sweep", "wing_x_root",
                             "tail_taper_ratio", "tail_b", "tail_c_4_sweep", "tail_x_root"],
            promotes_outputs=["tail_root_chord", "tail_arm", "wing_mac"],
        )

        # Geometry
        model.add_subsystem(
            "geom_param",
            GeometryParametrizationComp(),
            promotes_inputs=[("wing_root_chord", "root_chord"),
                             ("wing_c/4_sweep", "c_4_sweep"),
                             ("wing_taper_ratio", "taper_ratio"),
                             ("wing_dihedral", "dihedral"),
                             "b",
                             "flaphinge_x",
                             "wing_x_root",
                             "tail_root_chord",
                             ("tail_c/4_sweep", "tail_c_4_sweep"),
                             "tail_taper_ratio",
                             "tail_dihedral",
                             "tail_b",
                             "tail_x_root",
                             "tail_z_root",
                             "elevatorhinge_x"],
            promotes_outputs=[("wing_xles_out", "wing_xles"),
                              ("wing_yles_out", "wing_yles"),
                              ("wing_zles_out", "wing_zles"),
                              ("wing_chords_out", "wing_chords"),
                              "span",
                              ("tail_xles_out", "tail_xles"),
                              ("tail_yles_out", "tail_yles"),
                              ("tail_zles_out", "tail_zles"),
                              ("tail_chords_out", "tail_chords")],
        )
        model.connect("baseline.yles_in", "geom_param.wing_yles_in")
        model.connect("baseline.tail_yles_in", "geom_param.tail_yles_in")

        # Mass
        model.add_subsystem(
            "mass_prop",
            MassProperties(airplane_x_cg=airplane_x_cg,
                           N_z  = stol_options.Nz,
                           m_fw = stol_options.m_fw,
                           m_dg = stol_options.m_dg,
                           m_en = stol_options.m_en,
                           S_f  = stol_options.Swet_fuselage, 
                           D = np.sqrt(4*stol_options.Amax_fuselage), # Assume circular fuselage
                           L = stol_options.l_fuselage,
                           t_c = stol_options.t_c,
                           rho_cruise = rho_cruise,
                           ),
            promotes_inputs=[("v_cruise", "V_cruise"),
                             ("xles", "wing_xles"),
                             ("yles", "wing_yles"),
                             ("chords", "wing_chords"),
                             "taper_ratio",
                             "c_4_sweep",
                             "span",
                             "tail_xles",
                             "tail_yles",
                             "tail_chords",
                             "tail_taper_ratio",
                             "tail_c_4_sweep",
                             "x_cg_offset"],

            promotes_outputs=["x_cg",
                             "weight",
                             "area",
                             "tail_area",
                             "tail_mass",
                             "tail_x_cg",
                             "wing_mass",
                             "wing_x_cg"],
                            )

        # Cruise aerodynamics
        model.add_subsystem(
            "cruise",
            AeroCondition(ovl=OVLSolver(geo_file=geo_file), condition="cruise",
                          elevator_mode="input", alpha_mode="input",
                          airfoil_wing=af_wing, airfoil_tail=af_tail, nf_options=nf_options,
                          rho=rho_cruise, mu=mu_cruise, T=T_cruise, fuselage=fuselage, CD_fudge = stol_options.CD_fudge, S_fudge = stol_options.S_fudge),
            promotes_inputs=aero_promotes([("V", "V_cruise"), ("alpha", "alpha_cruise"),
                                           ("elevator", "elevator_cruise")]),
        )

        # L = W in cruise
        model.add_subsystem("cruise_lift",
                            om.ExecComp(f"lift_ratio = 0.5*{rho_cruise}*V_cruise**2*area*CL / weight",
                                        V_cruise={"units": "m/s"}, area={"units": "m**2"},
                                        weight={"units": "N"}),
                            promotes_inputs=["V_cruise", "area", "weight"],
                            promotes_outputs=["lift_ratio"])
        model.connect("cruise.CL", "cruise_lift.CL")

        # Low speed aerodynamics
        model.add_subsystem(
            "lowspeed",
            AeroCondition(ovl=OVLSolver(geo_file=geo_file), condition="lowspeed",
                          elevator_mode="input",
                          airfoil_wing=af_wing, airfoil_tail=af_tail, nf_options=nf_options,
                          rho=rho_low, mu=mu_low, T=T_low, fuselage=fuselage, k_stall=1.1, CD_fudge = stol_options.CD_fudge, S_fudge = stol_options.S_fudge),
            promotes_inputs=aero_promotes([("alpha", "alpha_low"), "delta_flap", "weight",
                                           ("elevator", "elevator_low")]),
        )

        # Range
        model.add_subsystem(
            "range_calc",
            Range(prop_eff=stol_options.propeller_efficiency, sfc=stol_options.sfc, fuel_mass=stol_options.m_fw),
            promotes_inputs=["weight"],
            promotes_outputs=["range", "LD"],
        )
        model.connect("cruise.CL", "range_calc.CL")
        model.connect("cruise.CD", "range_calc.CD")

        # Short-field performance
        model.add_subsystem(
            "field_perf",
            FieldPerformance(thrust=stol_options.thrust, mu_roll=stol_options.mu_roll, mu_brake=stol_options.mu_brake, wing_height=stol_options.wing_height, density=rho_low),
            promotes_inputs=["weight", ("Sref", "area"), "span"],
            promotes_outputs=["total_distance"],
        )
        model.connect("lowspeed.CL", "field_perf.CL")
        model.connect("lowspeed.CD0", "field_perf.CD")
        model.connect("lowspeed.e", "field_perf.e")
        model.connect("lowspeed.V", "field_perf.v_lowspeed")

        # Twist differences
        model.add_subsystem("differ_aincs", Differencer(),
                            promotes_inputs=[("input_vec", "aincs")],
                            promotes_outputs=["diff_vec"])

        # Tail behind wing
        model.add_subsystem("wing_tail_gap",
                            om.ExecComp("gap = tail_x_root - wing_x_root - root_chord",
                                        gap={"units": "m"}, tail_x_root={"units": "m"},
                                        wing_x_root={"units": "m"}, root_chord={"units": "m"}),
                            promotes_inputs=["tail_x_root", "wing_x_root", "root_chord"],
                            promotes_outputs=[("gap", "wing_tail_gap")])

        # Bounding box
        model.add_subsystem("overall_length",
                            om.ExecComp(["length_root_te = tail_x_root + tail_root_chord - wing_x_root",
                                         "length_tip_te = tail_x_root + 0.25*tail_root_chord"
                                         " + tan(tail_c_4_sweep)*tail_b/2"
                                         " + 0.75*tail_taper_ratio*tail_root_chord - wing_x_root"],
                                        length_root_te={"units": "m"}, length_tip_te={"units": "m"},
                                        tail_x_root={"units": "m"}, wing_x_root={"units": "m"},
                                        tail_root_chord={"units": "m"}, tail_b={"units": "m"},
                                        tail_c_4_sweep={"units": "rad"}),
                            promotes_inputs=["tail_x_root", "wing_x_root", "tail_root_chord",
                                             "tail_b", "tail_c_4_sweep", "tail_taper_ratio"],
                            promotes_outputs=["length_root_te", "length_tip_te"])

        # Wing loading constraint
        # model.add_subsystem("wing_loading_comp",
        #             om.ExecComp("wing_loading = (weight / 9.81) / area",
        #                         wing_loading={"units": "N/m**2"},
        #                         weight={"units": "N"},
        #                         area={"units": "m**2"}),
        #             promotes_inputs=["weight", "area"],
        #             promotes_outputs=["wing_loading"])

    # Aspect Ratio Constraint
        model.add_subsystem("ar_comp",
                    om.ExecComp("AR = ((span)**2/ area)",
                                span={"units": "m"},
                                area={"units": "m**2"}),
                     promotes_inputs=["span", "area"],
                    promotes_outputs=["AR"])
        
        model.add_subsystem("ar_comp_tail",
                            om.ExecComp("AR_tail = ((tail_b)**2/ tail_area)",
                                        tail_b={"units": "m"},
                                        tail_area={"units": "m**2"}),
                             promotes_inputs=["tail_b", "tail_area"],
                            promotes_outputs=["AR_tail"])

        # ------------------------------------------------------------------ #
        # Starting values (from the .avl file)
        # ------------------------------------------------------------------ #

        # Main wing
        dy_wing = wing["yles"][-1] - wing["yles"][0]
        dx_c4_wing = (wing["xles"][-1] + 0.25 * wing["chords"][-1]) - (wing["xles"][0] + 0.25 * wing["chords"][0])
        model.set_input_defaults("root_chord", val=wing["chords"][0], units="m")
        model.set_input_defaults("taper_ratio", val=wing["chords"][-1] / wing["chords"][0])
        model.set_input_defaults("c_4_sweep", val=np.degrees(np.arctan2(dx_c4_wing, dy_wing)), units="deg")
        model.set_input_defaults("dihedral", val=wing["zles"][-1] - wing["zles"][0], units="m")
        model.set_input_defaults("b", val=2.0 * dy_wing, units="m")
        model.set_input_defaults("aincs", val=wing["aincs"], units="deg")
        model.set_input_defaults("wing_x_root", val=wing["xles"][0], units="m")

        # Tail
        dy_tail = tail["yles"][-1] - tail["yles"][0]
        dx_c4_tail = (tail["xles"][-1] + 0.25 * tail["chords"][-1]) - (tail["xles"][0] + 0.25 * tail["chords"][0])
        model.set_input_defaults("tail_taper_ratio", val=tail["chords"][-1] / tail["chords"][0])
        model.set_input_defaults("tail_c_4_sweep", val=np.degrees(np.arctan2(dx_c4_tail, dy_tail)), units="deg")
        model.set_input_defaults("tail_dihedral", val=tail["zles"][-1] - tail["zles"][0], units="m")
        model.set_input_defaults("tail_b", val=2.0 * dy_tail, units="m")
        model.set_input_defaults("tail_x_root", val=tail["xles"][0], units="m")
        model.set_input_defaults("tail_z_root", val=tail["zles"][0], units="m")

        # Flight conditions and controls
        model.set_input_defaults("V_cruise", val=problem_options.V_cruise, units="m/s")  # setting, not a design variable
        model.set_input_defaults("alpha_cruise", val=-1.0, units="deg")  # baseline is level at ~-1.2 deg at 60 m/s
        model.set_input_defaults("alpha_low", val=5.0, units="deg")
        model.set_input_defaults("delta_flap", val=30.0, units="deg")
        model.set_input_defaults("flaphinge_x", val=0.75)
        model.set_input_defaults("elevatorhinge_x", val=0.60)
        model.set_input_defaults("elevator_cruise", val=0.0, units="deg")
        model.set_input_defaults("elevator_low", val=-11.0, units="deg")


        # ------------------------------------------------------------------ #
        # Design variables
        # ------------------------------------------------------------------ #

        # Flight conditions
        model.add_design_var("alpha_cruise", lower=problem_options.alpha_cruise[0], upper=problem_options.alpha_cruise[1], units="deg", ref=10.0)
        model.add_design_var("alpha_low", lower=problem_options.alpha_low[0], upper=problem_options.alpha_low[1], units="deg", ref=10.0)

        # Wing
        model.add_design_var("c_4_sweep", lower=problem_options.c_4_sweep[0], upper=problem_options.c_4_sweep[1], units="deg", ref=10.0)
        model.add_design_var("taper_ratio", lower=problem_options.taper_ratio[0], upper=problem_options.taper_ratio[1], ref=1.0)
        model.add_design_var("root_chord", lower=problem_options.root_chord[0], upper=problem_options.root_chord[1], units="m", ref=1.0)
        model.add_design_var("b", lower=problem_options.b[0], upper=problem_options.b[1], units="m", ref=10.0)
        model.add_design_var("aincs", lower=problem_options.aincs[0], upper=problem_options.aincs[1], units="deg", ref=5.0)

        # Wing and tail root leading-edge positions 
        model.add_design_var("wing_x_root", lower=problem_options.wing_x_root[0], upper=problem_options.wing_x_root[1], units="m", ref=1.0)
        model.add_design_var("tail_x_root", lower=problem_options.tail_x_root[0], upper=problem_options.tail_x_root[1], units="m", ref=5.0)

        # Flap and elevator
        model.add_design_var("delta_flap", lower=problem_options.delta_flap[0], upper=problem_options.delta_flap[1], units="deg", ref=30.0)
        model.add_design_var("flaphinge_x", lower=problem_options.flaphinge_x[0], upper=problem_options.flaphinge_x[1], ref=1.0)
        model.add_design_var("elevatorhinge_x", lower=problem_options.elevatorhinge_x[0], upper=problem_options.elevatorhinge_x[1], ref=1.0)

        # Elevator deflection of each condition
        model.add_design_var("elevator_cruise", lower=problem_options.elevator_cruise[0], upper=problem_options.elevator_cruise[1], units="deg", ref=10.0)
        model.add_design_var("elevator_low", lower=problem_options.elevator_low[0], upper=problem_options.elevator_low[1], units="deg", ref=10.0)

        # Tail
        model.add_design_var("tail_c_4_sweep", lower=problem_options.tail_c_4_sweep[0], upper=problem_options.tail_c_4_sweep[1], units="deg", ref=10.0)
        model.add_design_var("tail_taper_ratio", lower=problem_options.tail_taper_ratio[0], upper=problem_options.tail_taper_ratio[1], ref=1.0)
        model.add_design_var("tail_b", lower=problem_options.tail_b[0], upper=problem_options.tail_b[1], units="m", ref=5.0)


        

        # ------------------------------------------------------------------ #
        # Constraints
        # ------------------------------------------------------------------ #

        # Mission
        model.add_constraint("range", lower=problem_options.min_range, scaler = 1e-5)
        # model.add_constraint("wing_loading", lower = problem_options.min_wing_loading, ref = 50)
        model.add_constraint("AR", upper = problem_options.max_AR, ref = 6)
        model.add_constraint("AR_tail", upper = problem_options.max_AR_tail, ref = 6)


        # Mass 
        model.add_constraint("weight", upper = problem_options.max_lsa_weight, ref = 500)

        # Level flight in cruise: L = W (alpha_cruise is the design variable that trims it)
        model.add_constraint("lift_ratio", equals=1.0)
        
        # Stall at the low speed condition (method of critical sections)
        model.add_constraint("lowspeed.stall_wing.margin_max", upper=0.0)
        model.add_constraint("lowspeed.stall_tail.margin_max", upper=0.0)
        model.add_constraint("lowspeed.stall_tail.margin_min", upper=0.0)

        # Trim
        model.add_constraint("cruise.Cm", equals=0.0)
        model.add_constraint("lowspeed.Cm", equals=0.0)

        # Statically stable
        model.add_constraint("cruise.static_margin", lower=problem_options.min_cruise_static_margin)
        model.add_constraint("lowspeed.static_margin", lower=problem_options.min_lowspeed_static_margin)

        # Twist can only decrease outboard
        model.add_constraint("diff_vec", upper=0.0, linear=True)

        # Tail behind the wing
        model.add_constraint("wing_tail_gap", lower=0.0, linear=True)

        #Bounding box constraint
        model.add_constraint("length_root_te", upper=problem_options.max_length, units="m")
        model.add_constraint("length_tip_te", upper=problem_options.max_length, units="m")


        # ------------------------------------------------------------------ #
        # Objective
        # ------------------------------------------------------------------ #
        model.add_objective("total_distance", ref=100.0)

        # Give model as attribute
        self.model = model


    # ---------------------------------------------------------------------- #
    def setup(self):
        """
        Create and set up the OpenMDAO problem
        """
        prob = om.Problem(self.model)
        prob.setup(mode="fwd")
        self.prob = prob
        return prob


    def analyze(self):
        """
        Run the model once and print a summary
        """
        prob = self.setup()
        prob.run_model()
        self.print_summary()
        return prob


    def optimize(self,
                 optimizer: str,   # Optimization algorithm to use
                 tolerance: float, # Optimization routine tolerance
                 maxiter: int = 200,
                 debug_print: list[str] = ["desvars", "nl_cons", "objs"],
                 verbose: bool = True,
                 recorder_file: str = "opt_history.sql",
                 out_dir: str = "results_2",
                 tecplot_dir: str | None = None,
                 ):
        """
        Runs the optimization driver, then saves the final design and plots to out_dir

        tecplot_dir: if given, both OptVL cases write a numbered Tecplot file
                     (cruise_0000.dat, ..., lowspeed_0000.dat, ...) for every design
                     the optimizer evaluates, for making a ParaView movie of the
                     optimization
        """
        prob = om.Problem(self.model)

        # Driver
        prob.driver = om.ScipyOptimizeDriver()
        prob.driver.options["optimizer"] = optimizer
        prob.driver.options["tol"] = tolerance
        prob.driver.options["maxiter"] = maxiter
        prob.driver.options["debug_print"] = debug_print
        prob.driver.options["disp"] = verbose

        # Recorder
        prob.driver.add_recorder(om.SqliteRecorder(recorder_file))
        prob.driver.recording_options["includes"] = ["*"]
        prob.driver.recording_options["record_objectives"] = True
        prob.driver.recording_options["record_constraints"] = True
        prob.driver.recording_options["record_desvars"] = True
        # Gradients mark the major iterations for the convergence plot
        prob.driver.recording_options["record_derivatives"] = True

        prob.setup(mode="fwd")
        self.prob = prob
        # OpenMDAO writes the recorder file into the problem's output folder
        self.recorder_file = Path(prob.get_outputs_dir()) / recorder_file

        # Turn on the Tecplot snapshots of both conditions (options are read at run time).
        # Files are prefixed with the condition name, so they can share one folder.
        if tecplot_dir is not None:
            prob.model.cruise.ovl.options["tecplot_dir"] = str(tecplot_dir)
            prob.model.lowspeed.ovl.options["tecplot_dir"] = str(tecplot_dir)
            print(f"Writing cruise and low speed Tecplot files to {Path(tecplot_dir).resolve()}")

        try:
            prob.run_driver()
        except om.AnalysisError as err:
            print(f"\n*** Driver stopped by an analysis failure:\n    {err}")

        return prob


    def load_design(self, recorder_file: str = "opt_history.sql"):
        """
        Set up the problem at the last design recorded by the driver (no re-optimization)
        """

        reader = om.CaseReader(recorder_file)
        driver_cases = reader.list_cases("driver", recurse=False, out_stream=None)
        last_case = reader.get_case(driver_cases[-1])

        prob = self.setup()
        # final_setup BEFORE set_val: otherwise final_setup puts some inputs
        # (e.g. the aincs vector) back to their default values
        prob.final_setup()
        for name, value in last_case.get_design_vars(scaled=False).items():
            prob.set_val(name, value)
        prob.run_model()

        return prob
    


    def save_results(self, output_directory: str = "results"):
        """
        Save the current design (self.prob must have been run):

            design.json         design variables and main outputs
            final_cruise.avl    final geometry written by OptVL (cruise case: flap up,
                                moment reference at the CG)
            planform.png        top and front views, baseline vs final
            geometry_3d.png     3D view of the final geometry
            sectional_cl.png    spanwise strip cl, cruise and low speed, with cl_max
            cg.png              top view with the CG, neutral point and component CGs
            convergence.png     objective and constraint violation vs major iteration
                                (only after optimize(), which writes the recorder file)
        """

        p = self.prob
        out = Path(output_directory)
        out.mkdir(parents=True, exist_ok=True)



        # --- Design variables and main outputs --- #
        design_vars = {name: np.atleast_1d(p.get_val(name)).tolist()
                       for name in p.model.get_design_vars(use_prom_ivc=True)}
        outputs = {name: np.atleast_1d(p.get_val(name)).tolist()
                   for name in ["total_distance", "range", "LD", "weight", "area", "span", "x_cg",
                                "wing_mass", "wing_x_cg", "tail_mass", "tail_x_cg", "wing_tail_gap",
                                "length_root_te", "length_tip_te",
                                "tail_root_chord", "tail_arm", "wing_mac", "tail_area",
                                "V_cruise", "lift_ratio", "cruise.CL", "cruise.CD", "cruise.alpha_trim", "cruise.elevator", "cruise.Cm",
                                "cruise.static_margin", "lowspeed.CL", "lowspeed.CD",
                                "lowspeed.alpha_trim", "lowspeed.elevator", "lowspeed.Cm", "lowspeed.static_margin", "lowspeed.V",
                                "lowspeed.V_stall", "lowspeed.stall_wing.margin_max"]}
        with open(out / "design.json", "w") as fid:
            json.dump({"design_vars": design_vars, "outputs": outputs}, fid, indent=2)

        # --- Final geometry (the cruise OptVL object holds the current design) --- #
        final_ovl = p.model.cruise.ovl.options["ovl"]
        final_ovl.write_geom_file(str(out / "final_cruise.avl"))
        # .avl file OptVL loaded (baseline planform with the chosen airfoils): OptVL's
        # write_geom_file does not write airfoils, this file has them
        if Path(self.geo_file).resolve().parent != out.resolve():
            shutil.copy(self.geo_file, out)

        # --- Plots --- #
        x_cg = p.get_val("x_cg")[0]
        Cref = p.get_val("area")[0] / p.get_val("span")[0]
        x_np = x_cg + p.get_val("cruise.static_margin")[0] * Cref

        plot_planforms([self.baseline_ovl, final_ovl], x_cg, x_np, labels=["baseline", "final"],
                       colors=["tab:gray", "tab:blue"], filename=out / "planform.png",
                       control_file=out / "final_cruise.avl")
        plot_geometry_3d(final_ovl, filename=out / "geometry_3d.png")

        # Twist
        plot_incidence([self.baseline_ovl, final_ovl], labels=["baseline", "final"],
                       colors=["tab:gray", "tab:blue"], filename=out / "incidence.png")

        # Sectional cl
        cruise_strips = p.model.cruise.ovl.options["ovl"].get_strip_forces()
        low_strips = p.model.lowspeed.ovl.options["ovl"].get_strip_forces()
        surfaces = []
        for surf, surf_name in (("wing", "Wing"), ("tail", "Tail")):
            surfaces.append({
                "name": surf_name,
                "y_cruise": cruise_strips[surf_name]["Y LE"],
                "cl_cruise": p.get_val(f"cruise.ovl.{surf}_cl"),
                "y_low": low_strips[surf_name]["Y LE"],
                "cl_low": p.get_val(f"lowspeed.ovl.{surf}_cl"),
                "cl_max": p.get_val(f"lowspeed.stall_{surf}.cl_max"),
                # Negative stall only matters for the tail (it carries a download)
                "cl_min": p.get_val(f"lowspeed.stall_{surf}.cl_min") if surf == "tail" else None,
            })
        plot_sectional_cl(surfaces, filename=out / "sectional_cl.png")

        # # CG and neutral point
        # x_cg = p.get_val("x_cg")[0]
        # Cref = p.get_val("area")[0] / p.get_val("span")[0]
        # x_np = x_cg + p.get_val("cruise.static_margin")[0] * Cref
        # plot_cg(final_ovl,
        #         x_cg=x_cg, x_np=x_np,
        #         components={"wing": (p.get_val("wing_x_cg")[0], p.get_val("wing_mass")[0]),
        #                     "tail": (p.get_val("tail_x_cg")[0], p.get_val("tail_mass")[0]),
        #                     "fuselage + engine": (self.airplane_x_cg, None)},
        #         filename=out / "cg.png")

        # Convergence history (needs the recorder file of optimize())
        recorder_file = getattr(self, "recorder_file", None)
        if recorder_file is not None and Path(recorder_file).exists():
            plot_convergence(recorder_file, filename=out / "convergence.png")

        print(f"Saved design.json, final_cruise.avl and the plots to {out.resolve()}")


    def print_summary(self):
        """
        Print the main results of the current point
        """

        p = self.prob

        def val(name):
            return np.atleast_1d(p.get_val(name))

        print("\n" + "=" * 70)
        print(f"  Objective  total_distance   = {val('total_distance')[0]:10.2f} m")
        print(f"  Range                       = {val('range')[0] / 1e3:10.1f} km  (L/D = {val('LD')[0]:.2f})")
        print(f"  Weight                      = {val('weight')[0]:10.1f} N")
        print(f"  Wing area / span            = {val('area')[0]:10.3f} m^2 / {val('span')[0]:.3f} m")
        print(f"  Wing / tail root LE x       = {val('wing_x_root')[0]:10.3f} m / {val('tail_x_root')[0]:.3f} m"
              f"   x_cg = {val('x_cg')[0]:.3f} m")
        print(f"  Tail (c_HT sized)           = {val('tail_area')[0]:10.3f} m^2, root chord {val('tail_root_chord')[0]:.3f} m,"
              f" arm {val('tail_arm')[0]:.3f} m")
        print("-" * 70)
        print("  Cruise:   V = {:6.2f} m/s  CL = {:.4f}  CD = {:.5f}  alpha = {:6.2f} deg  elev = {:6.2f} deg  SM = {:.3f}".format(
            val("V_cruise")[0], val("cruise.CL")[0], val("cruise.CD")[0],
            val("cruise.alpha_trim")[0], val("cruise.elevator")[0], val("cruise.static_margin")[0]))
        print("  Lowspeed: V = {:6.2f} m/s  CL = {:.4f}  CD = {:.5f}  alpha = {:6.2f} deg  elev = {:6.2f} deg  flap = {:5.1f} deg  SM = {:.3f}".format(
            val("lowspeed.V")[0], val("lowspeed.CL")[0], val("lowspeed.CD")[0],
            val("lowspeed.alpha_trim")[0], val("lowspeed.elevator")[0], val("delta_flap")[0],
            val("lowspeed.static_margin")[0]))
        print("  Cm about the CG: cruise = {:+.2e}   low speed = {:+.2e}".format(
            val("cruise.Cm")[0], val("lowspeed.Cm")[0]))
        print("  Max wing stall margin (cl - cl_max) = {:+.4f}".format(val("lowspeed.stall_wing.margin_max").max()))
        print("  Max tail stall margin               = {:+.4f} / {:+.4f}".format(
            val("lowspeed.stall_tail.margin_max").max(), val("lowspeed.stall_tail.margin_min").max()))
        print("=" * 70 + "\n")
