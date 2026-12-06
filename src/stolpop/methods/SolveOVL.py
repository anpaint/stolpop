"""
SolveOVL: runs one trimmed OptVL (AVL) analysis for one flight condition.

Two flight conditions are supported (option "condition"):

    "cruise"   : flap is retracted (0 deg), V is an input (sets q and Mach) and
                 alpha comes from option "alpha_mode":
                   "CL"    : AVL solves alpha so that CL = W / (q * Sref) (level flight)
                   "input" : alpha is an input (a design variable); level flight
                             L = W is then a constraint on the optimizer

    "lowspeed" : alpha is a design variable (input "alpha")
                 flap is deployed to the input "delta_flap"

The elevator is handled in one of two ways (option "elevator_mode"):

    "trim"  : AVL solves the elevator deflection so that Cm = 0 (output "elevator").
              If no deflection can trim the airplane AVL fails, and the
              optimizer gets no information on how far from trimmable it is.

    "input" : the elevator deflection is an input (a design variable) and AVL
              does not trim in pitch. The pitching moment about the CG is the
              output "Cm", and the optimizer constrains Cm = 0. The optimizer
              then sees how far each design is from trim (and the elevator
              limits are simply the bounds of the design variable).

Besides the total coefficients, the component outputs strip (spanwise) data
for one half of the wing and tail. The strip data is what the NeuralFoil
stall-margin and profile-drag subsystems use.

Derivatives
-----------
OptVL's adjoint only covers total forces and stability derivatives, not strip
data, so this component uses OpenMDAO finite differences. The trim
tolerance is set very tight so solver noise is far below the FD step.
"""

import os

import numpy as np
import openmdao.api as om
from optvl import OVLSolver


def control_strip_mask(ovl: OVLSolver, surf_name: str, control_name: str) -> np.ndarray:
    """
    Boolean mask of the strips (one half of a surface) that carry a control surface.

    In AVL a control surface spans between consecutive sections that both list
    it. Because the planform parametrization scales the sections but never adds
    or removes strips, this mask only depends on the strip index and can be
    computed once at setup.
    """
    control_index = ovl.get_control_names().index(control_name) + 1  # AVL uses 1-based indices

    # Spanwise location of every section that lists this control
    yles = np.asarray(ovl.get_surface_param(surf_name, "yles"), dtype=float)
    has_control = [
        control_index in np.atleast_1d(ovl.get_con_surf_param(surf_name, i, "icontd"))
        for i in range(len(yles))
    ]
    y_with_control = yles[has_control]

    # Spanwise location of every strip
    with np.errstate(divide="ignore", invalid="ignore"):
        y_strip = ovl.get_strip_forces()[surf_name]["Y LE"]

    if y_with_control.size < 2:
        return np.zeros(len(y_strip), dtype=bool)

    return (y_strip >= y_with_control.min()) & (y_strip <= y_with_control.max())


class SolveOVL(om.ExplicitComponent):
    """
    Trimmed OptVL analysis of one flight condition (see module docstring).
    """

    def initialize(self):
        # Solver instance (each condition needs its own OVLSolver)
        self.options.declare("ovl", types=OVLSolver, recordable=False)
        self.options.declare("condition", values=["cruise", "lowspeed"])
        self.options.declare("elevator_mode", values=["trim", "input"], default="trim",
                             desc="trim: AVL solves the elevator for Cm = 0; input: elevator is an input")
        self.options.declare("alpha_mode", values=["CL", "input"], default="CL",
                             desc="Cruise only. CL: AVL solves alpha for CL = W/qS; input: alpha is an input")

        # Names exactly as written in the .avl file
        self.options.declare("wing_name", types=str, default="Wing")
        self.options.declare("tail_name", types=str, default="Tail")
        self.options.declare("flap_name", types=str, default="flap")
        self.options.declare("elevator_name", types=str, default="elevator")

        # Atmosphere for this condition
        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("T", types=float, default=288.15, desc="Air temperature [K]")
        self.options.declare("gamma", types=float, default=1.4, desc="Ratio of specific heats")
        self.options.declare("R", types=float, default=287.0, desc="Gas constant [J/(kg K)]")

        # Low speed Mach is fixed: the low speed velocity is computed *after* this
        # component (from CL), and Mach ~0.07 barely changes the VLM result.
        self.options.declare("mach_lowspeed", types=float, default=0.07)

        # Numerical settings
        self.options.declare("trim_tol", types=float, default=1e-12, desc="AVL trim Newton tolerance")
        self.options.declare("trim_check_tol", types=float, default=1e-6,
                             desc="Largest allowed Cm / CL / alpha residual after the trim")
        self.options.declare("max_elevator", types=float, default=60.0,
                             desc="Elevator angle [deg] beyond which the trim is treated as failed")
        # Each AVL solve is the expensive part (~0.5 s for the baseline mesh), so
        # forward differences are used: half the cost of central, and with the
        # tight trim tolerance they match central differences to ~1e-5.
        self.options.declare("fd_step", types=float, default=1e-6, desc="Finite-difference step")
        self.options.declare("fd_form", values=["forward", "central"], default="forward")

        # Optional Tecplot output (e.g. for a ParaView movie of the optimization).
        # When set, every evaluation that is NOT a finite-difference perturbation
        # writes <tecplot_dir>/<condition>_0000.dat, _0001.dat, ... (surfaces + Cp).
        self.options.declare("tecplot_dir", types=(str, type(None)), default=None,
                             desc="Folder for numbered Tecplot files, None = off")

    def setup(self):
        ovl = self.options["ovl"]
        wing = self.options["wing_name"]
        tail = self.options["tail_name"]
        condition = self.options["condition"]

        # Counter used to number the Tecplot files
        self._tecplot_count = 0

        # Run once so the strip arrays exist and their sizes are known
        ovl.execute_run()
        with np.errstate(divide="ignore", invalid="ignore"):
            strips = ovl.get_strip_forces()
        n_wing_sec = ovl.get_num_sections(wing)
        n_tail_sec = ovl.get_num_sections(tail)
        n_wing_strip = len(strips[wing]["Y LE"])
        n_tail_strip = len(strips[tail]["Y LE"])

        # --- Inputs: geometry (from the geometry parametrization) --- #
        for name in ("xles", "yles", "zles", "chords"):
            self.add_input(f"wing_{name}", shape=n_wing_sec, units="m")
            self.add_input(f"tail_{name}", shape=n_tail_sec, units="m")
        self.add_input("wing_aincs", shape=n_wing_sec, units="deg", desc="Wing section incidence")

        self.add_input("Sref", val=1.0, units="m**2", desc="Wing planform area")
        self.add_input("span", val=1.0, units="m", desc="Wing span")
        self.add_input("x_cg", val=0.0, units="m", desc="CG location (moment reference)")
        self.add_input("flaphinge_x", val=0.75, desc="Flap hinge x/c")
        self.add_input("elevatorhinge_x", val=0.6, desc="Elevator hinge x/c")

        # --- Inputs: flight condition --- #
        if condition == "cruise":
            self.add_input("V", val=50.0, units="m/s", desc="Cruise velocity")
            if self.options["alpha_mode"] == "CL":
                self.add_input("weight", val=1000.0, units="N", desc="Aircraft weight")
            else:
                self.add_input("alpha", val=2.0, units="deg", desc="Cruise angle of attack")
        else:
            self.add_input("alpha", val=5.0, units="deg", desc="Low speed angle of attack")
            self.add_input("delta_flap", val=0.0, units="deg", desc="Flap deflection")
        if self.options["elevator_mode"] == "input":
            self.add_input("elevator", val=0.0, units="deg", desc="Elevator deflection")

        # --- Outputs: totals --- #
        self.add_output("CL", desc="Trimmed lift coefficient")
        self.add_output("CDi", desc="Induced drag coefficient")
        self.add_output("e", desc="Span efficiency")
        self.add_output("alpha_trim", units="deg", desc="Angle of attack of the solution")
        if self.options["elevator_mode"] == "trim":
            self.add_output("elevator", units="deg", desc="Trimming elevator deflection")
        self.add_output("Cm", desc="Pitching moment coefficient about the CG (0 when trimmed)")
        self.add_output("static_margin", desc="Static margin (x_np - x_cg)/Cref")

        # --- Outputs: strip data (one half of each surface) --- #
        for surf, n in (("wing", n_wing_strip), ("tail", n_tail_strip)):
            self.add_output(f"{surf}_cl", shape=n, desc="Strip lift coefficient (strip chord based)")
            self.add_output(f"{surf}_chord", shape=n, units="m", desc="Strip chord")
            self.add_output(f"{surf}_area", shape=n, units="m**2", desc="Strip planform area")

        # --- Partials: finite difference (see module docstring) --- #
        self.declare_partials("*", "*", method="fd",
                              form=self.options["fd_form"], step=self.options["fd_step"])

    # ------------------------------------------------------------------ #
    # Helpers that push the current design into OptVL
    # ------------------------------------------------------------------ #
    def _set_hinge(self, surf_name, control_name, hinge_x):
        """Move the hinge of one control surface (only that control) on every section."""
        ovl = self.options["ovl"]
        control_index = ovl.get_control_names().index(control_name) + 1

        for i in range(ovl.get_num_sections(surf_name)):
            controls = np.atleast_1d(ovl.get_con_surf_param(surf_name, i, "icontd"))
            if control_index not in controls:
                continue
            xhinge = np.array(ovl.get_con_surf_param(surf_name, i, "xhinged"), dtype=float)
            xhinge[controls == control_index] = hinge_x
            ovl.set_con_surf_param(surf_name, i, "xhinged", xhinge, update_geom=False)

    def _set_geometry(self, inputs):
        """Planform, incidence, hinges and reference quantities."""
        ovl = self.options["ovl"]
        wing = self.options["wing_name"]
        tail = self.options["tail_name"]

        # Hinges first: set_surface_params() rebuilds the geometry at the end
        self._set_hinge(wing, self.options["flap_name"], float(inputs["flaphinge_x"][0]))
        self._set_hinge(tail, self.options["elevator_name"], float(inputs["elevatorhinge_x"][0]))

        ovl.set_surface_params({
            wing: {
                "xles": np.array(inputs["wing_xles"], dtype=float),
                "yles": np.array(inputs["wing_yles"], dtype=float),
                "zles": np.array(inputs["wing_zles"], dtype=float),
                "chords": np.array(inputs["wing_chords"], dtype=float),
                "aincs": np.array(inputs["wing_aincs"], dtype=float),
            },
            tail: {
                "xles": np.array(inputs["tail_xles"], dtype=float),
                "yles": np.array(inputs["tail_yles"], dtype=float),
                "zles": np.array(inputs["tail_zles"], dtype=float),
                "chords": np.array(inputs["tail_chords"], dtype=float),
            },
        })

        # Reference values follow the current wing. Moments are taken about the
        # CG so that the Cm = 0 trim is a trim about the CG.
        Sref = float(inputs["Sref"][0])
        span = float(inputs["span"][0])
        ovl.set_reference_data({
            "Sref": Sref,
            "Bref": span,
            "Cref": Sref / span,  # mean geometric chord
            "XYZref": np.array([float(inputs["x_cg"][0]), 0.0, 0.0]),
        })

    def _set_condition(self, inputs):
        """Flight condition, trim constraints and control settings."""
        ovl = self.options["ovl"]
        opt = self.options

        if opt["condition"] == "cruise":
            V = float(inputs["V"][0])
            mach = V / np.sqrt(opt["gamma"] * opt["R"] * opt["T"])
            ovl.set_parameter("Mach", mach)

            if opt["alpha_mode"] == "CL":
                weight = float(inputs["weight"][0])
                Sref = float(inputs["Sref"][0])
                CL_required = weight / (0.5 * opt["rho"] * V**2 * Sref)
                self._target = ("CL", CL_required)                  # checked after the run
                ovl.set_constraint("alpha", "CL", CL_required)       # alpha -> level flight
            else:
                alpha = float(inputs["alpha"][0])
                self._target = ("alpha", alpha)                      # checked after the run
                ovl.set_constraint("alpha", "alpha", alpha)          # alpha fixed (L = W is a constraint)
            ovl.set_control_deflection(opt["flap_name"], 0.0)        # flap retracted
        else:
            self._target = ("alpha", float(inputs["alpha"][0]))  # checked after the run
            ovl.set_parameter("Mach", opt["mach_lowspeed"])
            ovl.set_constraint("alpha", "alpha", float(inputs["alpha"][0]))           # alpha fixed
            ovl.set_control_deflection(opt["flap_name"], float(inputs["delta_flap"][0]))

        if opt["elevator_mode"] == "trim":
            # Elevator trims the pitching moment about the CG
            ovl.set_constraint(opt["elevator_name"], "Cm", 0.0)
        else:
            # Elevator held at the input deflection (no pitch trim)
            ovl.set_constraint(opt["elevator_name"], opt["elevator_name"], float(inputs["elevator"][0]))

    # ------------------------------------------------------------------ #
    def compute(self, inputs, outputs):
        ovl = self.options["ovl"]
        wing = self.options["wing_name"]
        tail = self.options["tail_name"]

        self._set_geometry(inputs)
        self._set_condition(inputs)
        ovl.execute_run(tol=self.options["trim_tol"])

        # --- Totals --- #
        totals = ovl.get_total_forces()
        alpha = ovl.get_parameter("alpha")  # [deg]
        elevator = ovl.get_control_deflection(self.options["elevator_name"])

        # AVL only prints "Trim convergence failed" and returns whatever it has,
        # so check the trim here and stop with a clear error instead of passing
        # garbage (and later NaNs) to the rest of the model and the optimizer.
        self._check_trim(inputs, totals, alpha, elevator)

        outputs["CL"] = totals["CL"]
        outputs["CDi"] = totals["CDi"]
        outputs["e"] = totals["e"]
        outputs["alpha_trim"] = alpha
        outputs["Cm"] = totals["Cm"]
        if self.options["elevator_mode"] == "trim":
            outputs["elevator"] = elevator
        outputs["static_margin"] = ovl.get_stab_derivs()["static margin"]

        # --- Strips --- #
        # OptVL divides by the strip CL for a center-of-pressure value we do not
        # use; a strip with CL = 0 makes it warn, so that warning is silenced.
        with np.errstate(divide="ignore", invalid="ignore"):
            strips = ovl.get_strip_forces()
        for surf, surf_name in (("wing", wing), ("tail", tail)):
            s = strips[surf_name]
            outputs[f"{surf}_cl"] = s["CL strip"]
            outputs[f"{surf}_chord"] = s["chord"]
            outputs[f"{surf}_area"] = s["area"]


        # Tecplot snapshot of this design (skipped during finite differences,
        # so there is one file per point the optimizer actually evaluates)
        if self.options["tecplot_dir"] is not None and not self.under_approx:
            self._write_tecplot()

    def _check_trim(self, inputs, totals, alpha, elevator):
        """
        Raise an AnalysisError if the AVL solution is not usable.

        Always checked: finite results and the alpha / CL target. Only when AVL
        trims the elevator: Cm = 0 and a physical elevator angle. (With the
        elevator as an input, Cm is an output for the optimizer to constrain.)
        """
        tol = self.options["trim_check_tol"]
        trims_elevator = self.options["elevator_mode"] == "trim"
        target_name, target_value = self._target
        achieved = totals["CL"] if target_name == "CL" else alpha

        problems = []
        if not np.all(np.isfinite([totals["CL"], totals["Cm"], alpha, elevator])):
            problems.append("non-finite result")
        if trims_elevator and abs(totals["Cm"]) > tol:
            problems.append(f"Cm = {totals['Cm']:.3e} (should be 0)")
        if abs(achieved - target_value) > tol:
            problems.append(f"{target_name} = {achieved:.6f} (should be {target_value:.6f})")
        if trims_elevator and abs(elevator) > self.options["max_elevator"]:
            problems.append(f"elevator = {elevator:.1f} deg (unphysical)")

        if problems:
            raise om.AnalysisError(
                f"OptVL {self.options['condition']} trim failed: " + ", ".join(problems)
                + f" | alpha = {alpha:.2f} deg, Sref = {inputs['Sref'][0]:.3f} m^2,"
                + f" span = {inputs['span'][0]:.3f} m, x_cg = {inputs['x_cg'][0]:.3f} m"
            )

    def _write_tecplot(self):
        """Write <tecplot_dir>/<condition>_NNNN.dat for the current solution."""
        tecplot_dir = self.options["tecplot_dir"]
        os.makedirs(tecplot_dir, exist_ok=True)

        # OptVL adds the ".dat" extension. No solution_time: OptVL notes it breaks
        # ParaView, which instead groups the numbered files into a time series.
        name = os.path.join(tecplot_dir, f"{self.options['condition']}_{self._tecplot_count:04d}")
        self.options["ovl"].write_tecplot(name)
        self._tecplot_count += 1
