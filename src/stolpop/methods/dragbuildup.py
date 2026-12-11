import numpy as np
import openmdao.api as om
import aerosandbox as asb
from scipy.interpolate import PchipInterpolator

from .neuralfoil_tools import airfoil_with_control, run_neuralfoil, first_stall_indices


def polar_cd_at_cl(cl_polar, cd_polar, cl_target, alpha_grid):
    """
    cd at a target cl, from one strip's NeuralFoil polar.
    """
    # Pre-stall
    i_neg, i_pos = first_stall_indices(cl_polar, alpha_grid)
    cl_branch = cl_polar[i_neg:i_pos + 1]
    cd_branch = cd_polar[i_neg:i_pos + 1]

    # The interpolant needs strictly increasing cl
    min_dcl = 1e-3
    keep = []
    for k in range(len(cl_branch)):
        if not keep or cl_branch[k] > cl_branch[keep[-1]] + min_dcl:
            keep.append(k)
    cl_branch = cl_branch[keep]
    cd_branch = cd_branch[keep]

    # The interpolant needs at least 2 points
    if len(cl_branch) < 2 or not np.all(np.isfinite(cd_branch)) or not np.isfinite(cl_target):
        raise om.AnalysisError(f"No usable attached-flow branch in the NeuralFoil polar "
                               f"(cl target = {cl_target}); the section/deflection is unphysical")

    # Piecewise cubic Hermite to avoid overshoot
    interp = PchipInterpolator(cl_branch, cd_branch)

    # Do not take values past stall
    if cl_target >= cl_branch[-1]:
        return cd_branch[-1]
    if cl_target <= cl_branch[0]:
        return cd_branch[0]

    return float(interp(cl_target))


class SectionProfileDrag(om.ExplicitComponent):
    """
    Section profile drag cd of every strip of one lifting surface, from NeuralFoil
    polars read at the strip's cl (scipy PCHIP through the attached branch).

    Derivatives: finite differences. The cd(cl) lookup goes through scipy's
    PchipInterpolator and the flap geometry through AeroSandbox, neither of which
    takes complex numbers. Every strip only depends on its own cl and chord, so
    ONE extra evaluation with all strips perturbed at once gives the whole diagonal.
    """

    def initialize(self):
        self.options.declare("airfoil", types=asb.Airfoil, recordable=False, desc="Undeflected airfoil")
        self.options.declare("deflected", types=np.ndarray, desc="Bool mask: strips with the control surface")
        self.options.declare("nf_options", types=dict, default={"model_size": "large", "n_crit": 9.0})

        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")

        # Alpha grid the polar is sampled on (same as StallMargin by default)
        self.options.declare("alpha_grid", types=np.ndarray, default=np.arange(-20.0, 22.0 + 1e-9, 0.5))

        # FD steps: absolute in cl, relative in chord and V, absolute in deflection [deg] and hinge [x/c]
        self.options.declare("fd_cl", types=float, default=1e-6)
        self.options.declare("fd_rel", types=float, default=1e-4)
        self.options.declare("fd_deflection", types=float, default=1e-3)
        self.options.declare("fd_hinge", types=float, default=1e-4)

    def setup(self):
        n = len(self.options["deflected"])

        self.add_input("cl", shape=n, desc="Strip lift coefficient from OptVL")
        self.add_input("chord", shape=n, units="m", desc="Strip chord")
        self.add_input("V", val=20.0, units="m/s", desc="Flight speed")
        self.add_input("deflection", val=0.0, units="deg", desc="Control surface deflection")
        self.add_input("hinge_x", val=0.75, desc="Control surface hinge x/c")

        self.add_output("cd", shape=n, desc="Section profile drag of each strip")

        diag = np.arange(n)
        self.declare_partials("cd", ["cl", "chord"], rows=diag, cols=diag)
        self.declare_partials("cd", ["V", "deflection", "hinge_x"])

    def _section_cd(self, cl, chord, V, deflection, hinge_x):
        """
        Section cd of every strip at its own cl and Reynolds number.
        """
        airfoil = self.options["airfoil"]
        deflected = self.options["deflected"]
        alpha_grid = self.options["alpha_grid"]
        n_alpha = len(alpha_grid)

        Re = self.options["rho"] * V * chord / self.options["mu"]
        cd = np.zeros(len(Re))

        # One batched NeuralFoil call per airfoil shape (clean / deflected)
        groups = [(~deflected, airfoil_with_control(airfoil, 0.0, hinge_x)),
                  (deflected, airfoil_with_control(airfoil, deflection, hinge_x))]
        for mask, section_airfoil in groups:
            if not mask.any():
                continue
            n_strip = int(mask.sum())

            # Every strip at every alpha of the grid: (n_strip * n_alpha) cases
            aero = run_neuralfoil(
                section_airfoil,
                alpha=np.tile(alpha_grid, n_strip),
                Re=np.repeat(Re[mask], n_alpha),
                nf_options=self.options["nf_options"],
            )
            cl_polars = np.asarray(aero["CL"]).reshape(n_strip, n_alpha)
            cd_polars = np.asarray(aero["CD"]).reshape(n_strip, n_alpha)

            # Read each strip's polar at its own cl
            strip_index = np.flatnonzero(mask)
            for k, i in enumerate(strip_index):
                cd[i] = polar_cd_at_cl(cl_polars[k], cd_polars[k], cl[i], alpha_grid)

        return cd

    @staticmethod
    def _values(inputs):
        return {"cl": inputs["cl"], "chord": inputs["chord"], "V": inputs["V"][0],
                "deflection": inputs["deflection"][0], "hinge_x": inputs["hinge_x"][0]}

    def compute(self, inputs, outputs):
        outputs["cd"] = self._section_cd(**self._values(inputs))

    def compute_partials(self, inputs, partials):
        opt = self.options
        x = self._values(inputs)
        base = self._section_cd(**x)

        # Forward differences. cl and chord: all strips perturbed at once (independent)
        steps = {"cl": opt["fd_cl"],
                 "chord": opt["fd_rel"] * x["chord"],
                 "V": opt["fd_rel"] * x["V"],
                 "deflection": opt["fd_deflection"],
                 "hinge_x": opt["fd_hinge"]}
        for name, step in steps.items():
            perturbed = self._section_cd(**{**x, name: x[name] + step})
            partials["cd", name] = (perturbed - base) / step


class SurfaceProfileDrag(om.Group):
    """
    Profile drag coefficient of one lifting surface from NeuralFoil polars:

        sections : SectionProfileDrag, cd of every strip (finite differences)
        total    : CDp = 2 * sum(cd * area) / Sref, both halves (complex step)

    Inputs : cl, chord, area, V, deflection, hinge_x, Sref
    Outputs: cd, CDp
    """

    def initialize(self):
        self.options.declare("airfoil", types=asb.Airfoil, recordable=False, desc="Undeflected airfoil")
        self.options.declare("deflected", types=np.ndarray, desc="Bool mask: strips with the control surface")
        self.options.declare("nf_options", types=dict, default={"model_size": "large", "n_crit": 9.0})
        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")

    def setup(self):
        opt = self.options
        n = len(opt["deflected"])

        self.add_subsystem(
            "sections",
            SectionProfileDrag(airfoil=opt["airfoil"], deflected=opt["deflected"],
                               nf_options=opt["nf_options"], rho=opt["rho"], mu=opt["mu"]),
            promotes=["*"],
        )
        self.add_subsystem(
            "total",
            om.ExecComp("CDp = 2.0 * sum(cd * area) / Sref",
                        CDp={"desc": "Profile drag coefficient of the surface (both halves)"},
                        cd={"shape": n},
                        area={"shape": n, "units": "m**2"},
                        Sref={"val": 1.0, "units": "m**2"},
                        has_diag_partials=False),
            promotes=["*"],
        )


class DragBuildup(om.ExplicitComponent):
    """
    Total drag coefficient: surfaces + fuselage + leakage/protuberances + induced.
    """

    def initialize(self):
        """
        Initialize variables for the subsystem
        """

        # Atmospheric conditions
        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")
        self.options.declare("T", types=float, default=288.15, desc="Air temperature [K]")
        self.options.declare("gamma", types=float, default=1.4, desc="Ratio of specific heats")
        self.options.declare("R", types=float, default=287.0, desc="Gas constant [J/(kg K)]")

        # Fuselage
        self.options.declare("l_fus", types=float, default=1.0, desc="Fuselage length [m]")
        self.options.declare("Amax_fus", types=float, default=1.0, desc="Fuselage max cross-section area [m^2]")
        self.options.declare("Swet_fus", types=float, default=1.0, desc="Fuselage wetted area [m^2]")
        self.options.declare("Q_fus", types=float, default=1.0, desc="Fuselage interference factor")
        self.options.declare("leak_frac", types=float, default=0.10, desc="Leakage and protuberance fraction")
        self.options.declare("CD_fudge", types=float, default=0.00, desc="Fudge drag number")
        self.options.declare("S_fudge", types=float, default=0.00, desc="Area Fudge drag number")

    def setup(self):
        """
        Setup the subsystem for the model
        """

        # Define inputs
        self.add_input("CDi", desc="Induced drag coefficient (OptVL)")
        self.add_input("CDp_wing", desc="Wing profile drag coefficient")
        self.add_input("CDp_tail", desc="Tail profile drag coefficient")
        self.add_input("V", val=20.0, units="m/s", desc="Flight speed")
        self.add_input("Sref", val=1.0, units="m**2", desc="Reference area")

        self.add_output("CDp_fus", desc="Fuselage drag coefficient")
        self.add_output("CD0", desc="Total parasite (zero-lift) drag coefficient")
        self.add_output("CD", desc="Total drag coefficient")

        # Complex step partials
        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        """
        Compute drag build-up
        """

        opt = self.options
        V = inputs["V"][0]
        Sref = inputs["Sref"][0]

        # Fuselage
        Re_fus = opt["rho"] * V * opt["l_fus"] / opt["mu"]
        mach = V / np.sqrt(opt["gamma"] * opt["R"] * opt["T"])

        d_equiv = np.sqrt(4.0 * opt["Amax_fus"] / np.pi)   # diameter of a circle with area Amax
        fineness = opt["l_fus"] / d_equiv
        Cf = 0.455 / (np.log10(Re_fus)**2.58 * (1.0 + 0.144 * mach**2)**0.65)  # turbulent flat plate
        FF = 0.9 + 5.0 / fineness**1.5 + fineness / 400.0                    # form factor
        CDp_fus = Cf * FF * opt["Q_fus"] * opt["Swet_fus"] / Sref

        # Fudge factor
        CD_fudge = self.options["CD_fudge"]*self.options["S_fudge"]/Sref

        # Totals
        CD0 = (1.0 + opt["leak_frac"]) * (inputs["CDp_wing"] + inputs["CDp_tail"] + CDp_fus)

        outputs["CDp_fus"] = CDp_fus
        outputs["CD0"] = CD0 + CD_fudge
        outputs["CD"] = CD0 + inputs["CDi"] + CD_fudge
