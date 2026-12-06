"""
AeroCondition: all the aerodynamics of one flight condition in one group.

    cruise:    SolveOVL (alpha_mode="CL": alpha solved for CL = W/qS;
               alpha_mode="input": alpha given, L = W left to the optimizer)
               -> profile drag (wing, tail) -> drag build-up

    lowspeed:  SolveOVL (alpha given, flap down) -> LiftoffSpeed (V from CL)
               -> stall margins (wing, tail) -> profile drag (wing, tail) -> drag build-up

Promoted names inside the group
-------------------------------
Inputs : wing_xles, wing_yles, wing_zles, wing_chords, wing_aincs,
         tail_xles, tail_yles, tail_zles, tail_chords,
         Sref, span, x_cg, weight, flaphinge_x, elevatorhinge_x,
         V (cruise only), alpha (lowspeed, or cruise with alpha_mode="input"),
         delta_flap (lowspeed only); weight is not used by cruise with alpha_mode="input"
         elevator (only with elevator_mode="input")
Outputs: CL, CDi, e, alpha_trim, Cm, static_margin, CD0, CD,
         elevator (only with elevator_mode="trim"),
         V (lowspeed only, from LiftoffSpeed),
         and the strip data / stall margins under the subsystem names
         (e.g. "stall_wing.margin_max").
"""

import numpy as np
import openmdao.api as om
import aerosandbox as asb
from optvl import OVLSolver

from .SolveOVL import SolveOVL, control_strip_mask
from .StallMargin import StallMargin
from .dragbuildup import SurfaceProfileDrag, DragBuildup
from .LiftoffSpeed import LiftoffSpeed


GEOMETRY_INPUTS = ["wing_xles", "wing_yles", "wing_zles", "wing_chords", "wing_aincs",
                   "tail_xles", "tail_yles", "tail_zles", "tail_chords",
                   "Sref", "span", "x_cg", "flaphinge_x", "elevatorhinge_x"]


class AeroCondition(om.Group):

    def initialize(self):
        self.options.declare("ovl", types=OVLSolver, recordable=False, desc="OptVL solver for this condition")
        self.options.declare("condition", values=["cruise", "lowspeed"])
        self.options.declare("elevator_mode", values=["trim", "input"], default="trim",
                             desc="trim: AVL trims Cm = 0 with the elevator; input: elevator is a group input")
        self.options.declare("alpha_mode", values=["CL", "input"], default="CL",
                             desc="Cruise only. CL: AVL solves alpha for CL = W/qS; input: alpha is a group input")
        
        self.options.declare("CD_fudge", types=float, default = 0.0, desc = "CD Fudge Factor for Extra Drag Sources")
        self.options.declare("S_fudge", types=float, default = 0.0, desc = "Wing Area Fudge Factor for Extra Drag Sources")

        self.options.declare("airfoil_wing", types=asb.Airfoil, recordable=False)
        self.options.declare("airfoil_tail", types=asb.Airfoil, recordable=False)
        self.options.declare("nf_options", types=dict, default={"model_size": "large", "n_crit": 9.0})

        # Atmosphere
        self.options.declare("rho", types=float, default=1.225)
        self.options.declare("mu", types=float, default=1.81206e-5)
        self.options.declare("T", types=float, default=288.15)

        # Fuselage drag inputs and low speed settings
        self.options.declare("fuselage", types=dict, default={}, desc="l_fus, Amax_fus, Swet_fus (DragBuildup options)")
        self.options.declare("k_stall", types=float, default=1.1, desc="V_low / V_stall")

        # Names in the .avl file
        self.options.declare("wing_name", types=str, default="Wing")
        self.options.declare("tail_name", types=str, default="Tail")
        self.options.declare("flap_name", types=str, default="flap")
        self.options.declare("elevator_name", types=str, default="elevator")

    def setup(self):
        opt = self.options
        ovl = opt["ovl"]
        lowspeed = opt["condition"] == "lowspeed"
        atmosphere = {"rho": opt["rho"], "mu": opt["mu"]}

        # ---------------- OptVL ---------------- #
        if lowspeed:
            condition_inputs = ["alpha", "delta_flap"]
        else:
            condition_inputs = ["V", "weight" if opt["alpha_mode"] == "CL" else "alpha"]

        # The elevator deflection is either an OptVL output (trim) or an input of
        # the group (design variable). Either way it is called "elevator" in the
        # group, and the tail NeuralFoil components below use it as "deflection".
        elevator_is_input = opt["elevator_mode"] == "input"
        ovl_outputs = ["CL", "CDi", "e", "alpha_trim", "Cm", "static_margin"]
        if elevator_is_input:
            condition_inputs = condition_inputs + ["elevator"]
        else:
            ovl_outputs = ovl_outputs + ["elevator"]

        self.add_subsystem(
            "ovl",
            SolveOVL(ovl=ovl, condition=opt["condition"], elevator_mode=opt["elevator_mode"],
                     alpha_mode=opt["alpha_mode"],
                     rho=opt["rho"], T=opt["T"],
                     wing_name=opt["wing_name"], tail_name=opt["tail_name"],
                     flap_name=opt["flap_name"], elevator_name=opt["elevator_name"]),
            promotes_inputs=GEOMETRY_INPUTS + condition_inputs,
            promotes_outputs=ovl_outputs,
        )
        # Tail components: "deflection" <- the elevator (promoted input, or connected output)
        tail_deflection = [("deflection", "elevator")] if elevator_is_input else []

        # Which strips carry the flap / the elevator (fixed by strip index)
        flap_strips = control_strip_mask(ovl, opt["wing_name"], opt["flap_name"])
        elevator_strips = control_strip_mask(ovl, opt["tail_name"], opt["elevator_name"])

        # ---------------- Low speed velocity from CL ---------------- #
        if lowspeed:
            self.add_subsystem(
                "liftoff_speed",
                LiftoffSpeed(rho=opt["rho"], k_stall=opt["k_stall"]),
                promotes_inputs=["CL", "weight", "Sref"],
                promotes_outputs=["V", "V_stall"],
            )

        # ---------------- Stall margins (critical sections) ---------------- #
        if lowspeed:
            self.add_subsystem(
                "stall_wing",
                StallMargin(airfoil=opt["airfoil_wing"], deflected=flap_strips,
                            nf_options=opt["nf_options"], **atmosphere),
                promotes_inputs=["V", ("deflection", "delta_flap"), ("hinge_x", "flaphinge_x")],
            )
            self.connect("ovl.wing_cl", "stall_wing.cl")
            self.connect("ovl.wing_chord", "stall_wing.chord")

            self.add_subsystem(
                "stall_tail",
                StallMargin(airfoil=opt["airfoil_tail"], deflected=elevator_strips,
                            nf_options=opt["nf_options"], **atmosphere),
                promotes_inputs=["V", ("hinge_x", "elevatorhinge_x")] + tail_deflection,
            )
            if not elevator_is_input:
                self.connect("elevator", "stall_tail.deflection")
            self.connect("ovl.tail_cl", "stall_tail.cl")
            self.connect("ovl.tail_chord", "stall_tail.chord")

        # ---------------- Profile drag of each surface ---------------- #
        # Flap is retracted in cruise: leave "deflection" unconnected (default 0)
        wing_promotes = ["V", "Sref", ("hinge_x", "flaphinge_x")]
        if lowspeed:
            wing_promotes.append(("deflection", "delta_flap"))

        self.add_subsystem(
            "drag_wing",
            SurfaceProfileDrag(airfoil=opt["airfoil_wing"], deflected=flap_strips,
                               nf_options=opt["nf_options"], **atmosphere),
            promotes_inputs=wing_promotes,
        )
        self.add_subsystem(
            "drag_tail",
            SurfaceProfileDrag(airfoil=opt["airfoil_tail"], deflected=elevator_strips,
                               nf_options=opt["nf_options"], **atmosphere),
            promotes_inputs=["V", "Sref", ("hinge_x", "elevatorhinge_x")] + tail_deflection,
        )
        if not elevator_is_input:
            self.connect("elevator", "drag_tail.deflection")
        for surf in ("wing", "tail"):
            self.connect(f"ovl.{surf}_cl", f"drag_{surf}.cl")
            self.connect(f"ovl.{surf}_chord", f"drag_{surf}.chord")
            self.connect(f"ovl.{surf}_area", f"drag_{surf}.area")

        # ---------------- Drag build-up ---------------- #
        CD_fudge = self.options["CD_fudge"]
        S_fudge = self.options["S_fudge"]

        self.add_subsystem(
            "drag_buildup",
            DragBuildup(rho=opt["rho"], mu=opt["mu"], T=opt["T"], **opt["fuselage"], CD_fudge = CD_fudge, S_fudge = S_fudge),
            promotes_inputs=["CDi", "V", "Sref"],
            promotes_outputs=["CD0", "CD"],
        )
        self.connect("drag_wing.CDp", "drag_buildup.CDp_wing")
        self.connect("drag_tail.CDp", "drag_buildup.CDp_tail")
