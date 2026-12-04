import numpy as np
import openmdao.api as om
from optvl import OVLSolver

from utilities.mean_aero_chord import mean_aero_chord


class SolveOVL(om.ExplicitComponent):
    """
    One OptVL (AVL) solve of the aircraft, wrapped as an OpenMDAO component.
    Create one instance per flight condition.

    mode = "alpha"  (low speed)
        alpha is an INPUT ("alpha_lowspeed"). The elevator trims Cm = 0.
        The resulting CL is the CL_max of the design; stall is enforced
        downstream by StallMargin, not by this component.
    mode = "CL"     (cruise)
        CL is an INPUT ("CL_target"). alpha is solved by AVL and the
        elevator trims Cm = 0.

    Only the wing geometry is a design input. The tail comes from the .avl
    file unchanged.

    Strip outputs (cl, chord, area, y) are returned for the half of the
    surface that AVL reports, i.e. NOT doubled for the mirrored half. The
    drag build-up applies the symmetry factor.

    Partials are finite-differenced (cheap, one AVL solve per input).

    Inputs
    ------
    xles, yles, zles, chords : wing section geometry [m]  (from GeometryParametrizationComp)
    aincs                    : wing section incidence [deg]
    Sref                     : reference area [m**2]
    x_cg                     : cg x position, used as the moment reference [m]
    alpha_lowspeed           : [deg]   (mode "alpha" only)
    CL_target                : [-]     (mode "CL" only)

    Outputs
    -------
    wing_cl, wing_chord, wing_area, wing_y : per-strip arrays, wing
    tail_cl, tail_chord, tail_area         : per-strip arrays, tail
    CL, CDi, Cm, alpha [deg], delta_elev [deg]
    static_margin                          : only if compute_static_margin=True
    """

    def initialize(self):
        self.options.declare("geom_file", types=str, desc="Path to the .avl file")
        self.options.declare("mode", values=["alpha", "CL"], desc="alpha = low speed, CL = cruise")
        self.options.declare("mach", types=(int, float), default=0.05, desc="Mach number for this condition")
        self.options.declare("delta_flap", types=(int, float), default=0.0, desc="Flap deflection [deg]")

        # These must match the names in the .avl file exactly (case-sensitive)
        self.options.declare("wing_name", types=str, default="Wing")
        self.options.declare("tail_name", types=str, default="Tail")
        self.options.declare("flap_name", types=str, default="flap")
        self.options.declare("elevator_name", types=str, default="elevator")

        self.options.declare("compute_static_margin", types=bool, default=False)
        self.options.declare("fd_step", types=float, default=1e-3,
                             desc="Absolute finite-difference step; large enough to sit above AVL convergence noise")

    def setup(self):
        opts = self.options
        wing = opts["wing_name"]
        tail = opts["tail_name"]

        # One persistent solver per component instance, so the two flight
        # conditions never share state (Mach, flaps, constraints).
        self._ovl = OVLSolver(geo_file=opts["geom_file"], debug=False)

        # Read the number of wing sections and the number of strips from the
        # baseline file. Both stay fixed for the whole optimization.
        n_sec = len(self._ovl.get_surface_params()[wing]["xles"])
        self._ovl.execute_run()
        strips = self._ovl.get_strip_forces()
        self._n_wing = len(strips[wing]["chord"])
        self._n_tail = len(strips[tail]["chord"])

        n_w = self._n_wing
        n_t = self._n_tail

        # -- Inputs --
        self.add_input("xles", shape=n_sec, units="m")
        self.add_input("yles", shape=n_sec, units="m")
        self.add_input("zles", shape=n_sec, units="m")
        self.add_input("chords", shape=n_sec, units="m")
        self.add_input("aincs", shape=n_sec, units="deg")
        self.add_input("Sref", val=1.0, units="m**2")
        self.add_input("x_cg", val=0.0, units="m")

        if opts["mode"] == "alpha":
            self.add_input("alpha_lowspeed", val=5.0, units="deg")
        else:
            self.add_input("CL_target", val=0.5)

        # -- Outputs --
        self.add_output("wing_cl", shape=n_w)
        self.add_output("wing_chord", shape=n_w, units="m")
        self.add_output("wing_area", shape=n_w, units="m**2")
        self.add_output("wing_y", shape=n_w, units="m")
        self.add_output("tail_cl", shape=n_t)
        self.add_output("tail_chord", shape=n_t, units="m")
        self.add_output("tail_area", shape=n_t, units="m**2")
        self.add_output("CL")
        self.add_output("CDi")
        self.add_output("Cm")
        self.add_output("alpha", units="deg")
        self.add_output("delta_elev", units="deg")
        if opts["compute_static_margin"]:
            self.add_output("static_margin")

        self.declare_partials("*", "*", method="fd", step=opts["fd_step"])

    # ------------------------------------------------------------------ #
    # Helpers that talk to OptVL. All of the OptVL calls that change the
    # model state are kept here so they are easy to check against the
    # installed OptVL version.
    # ------------------------------------------------------------------ #

    def _set_geometry(self, inputs):
        """Push the current wing section geometry into OptVL."""
        self._ovl.set_surface_params({
            self.options["wing_name"]: {
                "xles": np.array(inputs["xles"]),
                "yles": np.array(inputs["yles"]),
                "zles": np.array(inputs["zles"]),
                "chords": np.array(inputs["chords"]),
                "aincs": np.array(inputs["aincs"]),
            }
        })

    def _set_reference_data(self, inputs):
        """
        Refresh the reference values every solve. Otherwise OptVL keeps the
        values from the .avl file after the geometry changes.
        """
        y = np.asarray(inputs["yles"])
        c = np.asarray(inputs["chords"])

        S_ref = float(inputs["Sref"][0])
        C_ref = float(mean_aero_chord(y, c))         # mean aerodynamic chord
        B_ref = float(2.0 * (y[-1] - y[0]))          # full span (same definition as the geometry component)
        x_cg = float(inputs["x_cg"][0])

        # "X cg" is the moment reference point, so trim uses the real cg
        self._ovl.set_reference_data({"Sref": S_ref, "Cref": C_ref, "Bref": B_ref, "X cg": x_cg})

    def _static_margin(self):
        """Static margin as a fraction of Cref: SM = -Cm_alpha / CL_alpha."""
        stab = self._ovl.get_stab_derivs()
        return -stab["dCm/dalpha"] / stab["dCL/dalpha"]

    # ------------------------------------------------------------------ #

    def compute(self, inputs, outputs):
        opts = self.options
        ovl = self._ovl
        wing = opts["wing_name"]
        tail = opts["tail_name"]
        elevator = opts["elevator_name"]

        # Geometry and reference values
        self._set_geometry(inputs)
        self._set_reference_data(inputs)

        # Flight condition
        ovl.set_parameter("Mach", opts["mach"])
        ovl.set_control_deflection(opts["flap_name"], float(opts["delta_flap"]))

        # The elevator always trims the pitching moment to zero
        ovl.set_constraint(elevator, "Cm", 0.00)

        if opts["mode"] == "alpha":
            ovl.set_constraint("alpha", "alpha", float(inputs["alpha_lowspeed"][0]))
        else:
            ovl.set_trim_condition("CL", float(inputs["CL_target"][0]))

        ovl.execute_run()

        # Read results
        forces = ovl.get_total_forces()
        strips = ovl.get_strip_forces()
        wing_strips = strips[wing]
        tail_strips = strips[tail]

        # The strip count must stay fixed or OpenMDAO's output shapes break
        if len(wing_strips["chord"]) != self._n_wing or len(tail_strips["chord"]) != self._n_tail:
            raise RuntimeError("OptVL strip count changed between solves.")

        outputs["wing_cl"] = np.asarray(wing_strips["CL strip"])
        outputs["wing_chord"] = np.asarray(wing_strips["chord"])
        outputs["wing_area"] = np.asarray(wing_strips["area"])
        outputs["wing_y"] = np.asarray(wing_strips["Y LE"])
        outputs["tail_cl"] = np.asarray(tail_strips["CL strip"])
        outputs["tail_chord"] = np.asarray(tail_strips["chord"])
        outputs["tail_area"] = np.asarray(tail_strips["area"])

        outputs["CL"] = forces["CL"]
        outputs["CDi"] = forces["CDi"]
        outputs["Cm"] = forces["Cm"]
        outputs["alpha"] = ovl.get_parameter("alpha")
        outputs["delta_elev"] = ovl.get_control_deflections()[elevator]

        if opts["compute_static_margin"]:
            outputs["static_margin"] = self._static_margin()