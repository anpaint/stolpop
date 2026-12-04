import numpy as np
import neuralfoil as nf
import openmdao.api as om

from utilities.peak_refine import refined_peak


class StallMargin(om.ExplicitComponent):
    """
    Stall constraint by the critical-section method.

    For every wing strip at the low-speed condition:
        margin = cl_strip - clmax_strip
    The optimizer is given the constraint  margin <= 0  for every strip, which
    means no strip is beyond its own section maximum lift. This replaces the
    CL sweep that searched for the first stalled strip.

    clmax_strip comes from a NeuralFoil alpha sweep at the strip's own Reynolds
    number (Re = rho * V_low * chord / mu), using the flapped airfoil for strips
    inside the flap span. The peak is refined with a parabola so it varies
    smoothly with chord and V_low.

    Inputs
    ------
    wing_cl, wing_chord, wing_y : per-strip values from the low-speed SolveOVL
    V_low                       : low-speed flight speed [m/s]

    Outputs
    -------
    margin : cl_strip - clmax_strip, one value per strip

    Partials: finite difference (NeuralFoil is not traced by JAX here).
    """

    def initialize(self):
        self.options.declare("n_wing", types=int, desc="Number of wing strips")
        self.options.declare("airfoil_wing", desc="asb.Airfoil of the wing")
        self.options.declare("delta_flap", types=(int, float), default=0.0, desc="Flap deflection [deg]")
        self.options.declare("flaphinge_x", types=(int, float), default=0.75, desc="Flap hinge x/c")
        self.options.declare("etas_flap", default=(0.0, 1.0), desc="Flapped span range, eta = y/(b/2)")
        self.options.declare("rho", types=(int, float), default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=(int, float), default=1.789e-5, desc="Dynamic viscosity [Pa s]")
        self.options.declare("neuralfoil_options", types=dict, default={"model_size": "large", "n_crit": 9})
        # Must reach past the stall peak of every strip (flapped strips stall earlier)
        self.options.declare("alpha_range", default=(0.0, 30.0))
        self.options.declare("dalpha", types=(int, float), default=0.1)

    def setup(self):
        n = self.options["n_wing"]

        self.add_input("wing_cl", shape=n)
        self.add_input("wing_chord", shape=n, units="m")
        self.add_input("wing_y", shape=n, units="m")
        self.add_input("V_low", val=10.0, units="m/s")

        self.add_output("margin", val=-0.1, shape=n)

        # Fixed quantities, built once
        a0, a1 = self.options["alpha_range"]
        self._alpha_grid = np.arange(a0, a1, self.options["dalpha"])
        self._coords_clean = self.options["airfoil_wing"].coordinates
        airfoil_flap = self.options["airfoil_wing"].add_control_surface(
            deflection=float(self.options["delta_flap"]), hinge_point_x=self.options["flaphinge_x"]
        )
        self._coords_flap = airfoil_flap.coordinates

        self.declare_partials("*", "*", method="fd", step=1e-4)

    def _clmax(self, coords, chords, Re_l):
        """
        Section clmax of one airfoil shape at each given chord.
        One batched NeuralFoil call covers every (chord, alpha) pair.
        """

        n_alpha = len(self._alpha_grid)
        opts = self.options["neuralfoil_options"]

        aero = nf.get_aero_from_coordinates(
            coordinates=coords,
            alpha=np.tile(self._alpha_grid, len(chords)),
            Re=np.repeat(Re_l * chords, n_alpha),
            model_size=opts["model_size"],
            n_crit=opts["n_crit"],
        )
        cl = np.asarray(aero["CL"]).reshape(len(chords), n_alpha)

        return refined_peak(cl)

    def compute(self, inputs, outputs):
        opts = self.options

        Re_l = opts["rho"] * float(inputs["V_low"][0]) / opts["mu"]   # Reynolds number per metre of chord

        chords = np.asarray(inputs["wing_chord"])
        y = np.asarray(inputs["wing_y"])
        eta = np.abs(y) / np.max(np.abs(y))                           # fraction of the half span

        e0, e1 = opts["etas_flap"]
        flapped = (eta >= e0) & (eta <= e1) & (float(opts["delta_flap"]) != 0.0)

        # Sectional clmax: flapped strips use the flapped shape, the rest the clean one.
        # An empty group is skipped, since NeuralFoil cannot take an empty array.
        clmax = np.full(len(chords), np.nan)
        if (~flapped).any():
            clmax[~flapped] = self._clmax(self._coords_clean, chords[~flapped], Re_l)
        if flapped.any():
            clmax[flapped] = self._clmax(self._coords_flap, chords[flapped], Re_l)

        outputs["margin"] = np.asarray(inputs["wing_cl"]) - clmax