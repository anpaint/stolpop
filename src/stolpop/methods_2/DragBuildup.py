import numpy as np
import neuralfoil as nf
import aerosandbox as asb
import openmdao.api as om

from methods.section_cd import section_cd


class SectionCD(om.ExplicitComponent):
    """
    Profile drag coefficient of every wing and tail strip, from NeuralFoil.

    Each strip is evaluated at its own cl (from OptVL) and its own Reynolds
    number. Wing strips inside the flap span use the flapped airfoil; the tail
    uses the airfoil with the elevator deflected by the trimmed angle.

    Inputs
    ------
    wing_cl, wing_chord, wing_y : per-strip wing values from SolveOVL
    tail_cl, tail_chord         : per-strip tail values from SolveOVL
    delta_elev                  : trimmed elevator deflection [deg]
    V                           : flight speed [m/s]

    Outputs
    -------
    wing_cd, tail_cd : section profile drag coefficients (each on its own chord)

    Partials: finite difference (NeuralFoil is not traced by JAX here).
    """

    def initialize(self):
        self.options.declare("n_wing", types=int, desc="Number of wing strips (SolveOVL._n_wing)")
        self.options.declare("n_tail", types=int, desc="Number of tail strips (SolveOVL._n_tail)")
        self.options.declare("airfoil_wing", desc="asb.Airfoil of the wing")
        self.options.declare("airfoil_tail", desc="asb.Airfoil of the tail")
        self.options.declare("delta_flap", types=(int, float), default=0.0, desc="Flap deflection [deg]")
        self.options.declare("flaphinge_x", types=(int, float), default=0.75, desc="Flap hinge x/c")
        self.options.declare("elevatorhinge_x", types=(int, float), default=0.75, desc="Elevator hinge x/c")
        self.options.declare("etas_flap", default=(0.0, 1.0), desc="Flapped span range, eta = y/(b/2)")
        self.options.declare("rho", types=(int, float), default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=(int, float), default=1.789e-5, desc="Dynamic viscosity [Pa s]")
        self.options.declare("neuralfoil_options", types=dict, default={"model_size": "large", "n_crit": 9})
        # The cl lookup runs from alpha_min up to the stall peak. Keep alpha_min
        # below the lowest cl the strips will see, but above negative stall, so
        # cl rises monotonically with alpha over the lookup.
        self.options.declare("alpha_range", default=(-10.0, 30.0))
        self.options.declare("dalpha", types=(int, float), default=0.25)

    def setup(self):
        opts = self.options
        n_w = opts["n_wing"]
        n_t = opts["n_tail"]

        self.add_input("wing_cl", shape=n_w)
        self.add_input("wing_chord", shape=n_w, units="m")
        self.add_input("wing_y", shape=n_w, units="m")
        self.add_input("tail_cl", shape=n_t)
        self.add_input("tail_chord", shape=n_t, units="m")
        self.add_input("delta_elev", val=0.0, units="deg")
        self.add_input("V", val=10.0, units="m/s")

        self.add_output("wing_cd", val=0.01, shape=n_w)
        self.add_output("tail_cd", val=0.01, shape=n_t)

        # Fixed quantities, built once
        a0, a1 = opts["alpha_range"]
        self._alpha_grid = np.arange(a0, a1, opts["dalpha"])
        self._airfoil_flap = opts["airfoil_wing"].add_control_surface(
            deflection=float(opts["delta_flap"]), hinge_point_x=opts["flaphinge_x"]
        )

        self.declare_partials("*", "*", method="fd", step=1e-4)

    def compute(self, inputs, outputs):
        opts = self.options

        Re_l = opts["rho"] * float(inputs["V"][0]) / opts["mu"]  # Reynolds number per metre of chord

        # -- Wing --
        chords_wing = np.asarray(inputs["wing_chord"])
        y = np.asarray(inputs["wing_y"])
        eta = np.abs(y) / np.max(np.abs(y))                      # fraction of the half span
        e0, e1 = opts["etas_flap"]
        flapped = (eta >= e0) & (eta <= e1) & (float(opts["delta_flap"]) != 0.0)

        outputs["wing_cd"] = section_cd(
            shapes=[(opts["airfoil_wing"], ~flapped), (self._airfoil_flap, flapped)],
            Re_l=Re_l,
            chords=chords_wing,
            cls=np.asarray(inputs["wing_cl"]),
            alpha_grid=self._alpha_grid,
            neuralfoil_options=opts["neuralfoil_options"],
        )

        # -- Tail (elevator deflection changes the shape, so rebuild it) --
        chords_tail = np.asarray(inputs["tail_chord"])
        airfoil_elevator = opts["airfoil_tail"].add_control_surface(
            deflection=float(inputs["delta_elev"][0]), hinge_point_x=opts["elevatorhinge_x"]
        )

        outputs["tail_cd"] = section_cd(
            shapes=[(airfoil_elevator, np.ones(len(chords_tail), dtype=bool))],
            Re_l=Re_l,
            chords=chords_tail,
            cls=np.asarray(inputs["tail_cl"]),
            alpha_grid=self._alpha_grid,
            neuralfoil_options=opts["neuralfoil_options"],
        )


class ParasiticDrag(om.ExplicitComponent):
    """
    Total aircraft drag coefficient:
        CD = CDi + (1 + leak) * (CDp_wing + CDp_tail + CDp_fuselage)

    Wing and tail profile drag are area-weighted sums of the strip values.
    The fuselage uses a flat-plate skin-friction estimate with a form factor.

    Inputs
    ------
    wing_cd, wing_area, tail_cd, tail_area : per-strip values
    Sref : reference area [m**2]
    V    : flight speed [m/s]
    CDi  : induced drag coefficient from SolveOVL

    Outputs
    -------
    CD : total drag coefficient
    CDp_wing, CDp_tail, CDp_fus : parasitic breakdown (for inspection)

    Partials: complex step (plain NumPy, cheap).
    """

    def initialize(self):
        self.options.declare("n_wing", types=int)
        self.options.declare("n_tail", types=int)
        self.options.declare("mach", types=(int, float), default=0.05)
        self.options.declare("rho", types=(int, float), default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=(int, float), default=1.789e-5, desc="Dynamic viscosity [Pa s]")
        self.options.declare("l_fus", types=(int, float), desc="Fuselage length [m]")
        self.options.declare("Amax_fus", types=(int, float), desc="Fuselage max cross-section area [m^2]")
        self.options.declare("S_wetfus", types=(int, float), desc="Fuselage wetted area [m^2]")
        self.options.declare("Q_fus", types=(int, float), default=1.0, desc="Fuselage interference factor")
        self.options.declare("leak_factor", types=(int, float), default=0.10,
                             desc="Leak and protuberance drag as a fraction of parasitic drag")
        # OptVL reports strips on one half of each surface only
        self.options.declare("symmetry_factor", types=(int, float), default=2.0,
                             desc="Multiplier for the mirrored half of the wing and tail strips")

    def setup(self):
        n_w = self.options["n_wing"]
        n_t = self.options["n_tail"]

        self.add_input("wing_cd", val=0.01, shape=n_w)
        self.add_input("wing_area", val=1.0, shape=n_w, units="m**2")
        self.add_input("tail_cd", val=0.01, shape=n_t)
        self.add_input("tail_area", val=1.0, shape=n_t, units="m**2")
        self.add_input("Sref", val=10.0, units="m**2")
        self.add_input("V", val=10.0, units="m/s")
        self.add_input("CDi", val=0.0)

        self.add_output("CD")
        self.add_output("CDp_wing")
        self.add_output("CDp_tail")
        self.add_output("CDp_fus")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        opts = self.options
        Sref = inputs["Sref"][0]
        V = inputs["V"][0]
        sym = opts["symmetry_factor"]

        # -- Fuselage --
        l_fus = opts["l_fus"]
        Re_fus = opts["rho"] * V * l_fus / opts["mu"]
        fineness = l_fus / np.sqrt(4.0 * opts["Amax_fus"] / np.pi)                      # length / equivalent diameter
        Cff = 0.455 / (np.log10(Re_fus) ** 2.58 * (1.0 + 0.144 * opts["mach"] ** 2) ** 0.65)  # flat-plate skin friction
        FFf = 0.9 + 5.0 / fineness**1.5 + fineness / 400.0                              # form factor
        CDp_fus = Cff * FFf * opts["Q_fus"] * opts["S_wetfus"] / Sref

        # -- Wing and tail: sum of (section cd * strip area), both halves --
        CDp_wing = sym * np.sum(inputs["wing_cd"] * inputs["wing_area"]) / Sref
        CDp_tail = sym * np.sum(inputs["tail_cd"] * inputs["tail_area"]) / Sref

        # -- Total --
        CDp = CDp_wing + CDp_tail + CDp_fus
        CDp_total = CDp * (1.0 + opts["leak_factor"])

        outputs["CDp_wing"] = CDp_wing
        outputs["CDp_tail"] = CDp_tail
        outputs["CDp_fus"] = CDp_fus
        outputs["CD"] = inputs["CDi"][0] + CDp_total


class DragBuildup(om.Group):
    """
    Full drag build-up for one flight condition: SectionCD -> ParasiticDrag.
    Create one instance for low speed and one for cruise; they differ only in
    their options (flap angle, Mach, ...) and in what is connected to them.

    All inputs and outputs are promoted, so they are connected by name:
    e.g. model.connect("lowspeed_eval.wing_cl", "drag_low.wing_cl").
    """

    def initialize(self):
        self.options.declare("n_wing", types=int)
        self.options.declare("n_tail", types=int)
        self.options.declare("airfoil_wing", desc="asb.Airfoil of the wing")
        self.options.declare("airfoil_tail", desc="asb.Airfoil of the tail")
        self.options.declare("delta_flap", types=(int, float), default=0.0)
        self.options.declare("flaphinge_x", types=(int, float), default=0.75)
        self.options.declare("elevatorhinge_x", types=(int, float), default=0.75)
        self.options.declare("etas_flap", default=(0.0, 1.0))
        self.options.declare("mach", types=(int, float), default=0.05)
        self.options.declare("rho", types=(int, float), default=1.225)
        self.options.declare("mu", types=(int, float), default=1.789e-5)
        self.options.declare("l_fus", types=(int, float))
        self.options.declare("Amax_fus", types=(int, float))
        self.options.declare("S_wetfus", types=(int, float))
        self.options.declare("neuralfoil_options", types=dict, default={"model_size": "large", "n_crit": 9})
        self.options.declare("alpha_range", default=(-10.0, 30.0))
        self.options.declare("dalpha", types=(int, float), default=0.25)

    def setup(self):
        opts = self.options

        self.add_subsystem(
            "section_cd",
            SectionCD(
                n_wing=opts["n_wing"], n_tail=opts["n_tail"],
                airfoil_wing=opts["airfoil_wing"], airfoil_tail=opts["airfoil_tail"],
                delta_flap=opts["delta_flap"], flaphinge_x=opts["flaphinge_x"],
                elevatorhinge_x=opts["elevatorhinge_x"], etas_flap=opts["etas_flap"],
                rho=opts["rho"], mu=opts["mu"],
                neuralfoil_options=opts["neuralfoil_options"],
                alpha_range=opts["alpha_range"], dalpha=opts["dalpha"],
            ),
            promotes=["*"],
        )

        self.add_subsystem(
            "parasitic",
            ParasiticDrag(
                n_wing=opts["n_wing"], n_tail=opts["n_tail"],
                mach=opts["mach"], rho=opts["rho"], mu=opts["mu"],
                l_fus=opts["l_fus"], Amax_fus=opts["Amax_fus"], S_wetfus=opts["S_wetfus"],
            ),
            promotes=["*"],
        )