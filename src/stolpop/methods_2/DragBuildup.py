"""
Drag build-up subsystems.

SurfaceProfileDrag
    Profile drag of one lifting surface (both halves). Each strip's section
    cd is read from its NeuralFoil drag polar at the strip cl from OptVL:

      1. NeuralFoil polar (cl, cd) over a fixed alpha grid at the strip's Re
      2. keep the attached-flow branch, from the first negative stall to
         the first positive stall (walking out from alpha = 0), where cl
         increases with alpha
      3. PCHIP interpolant cd(cl) through that branch, evaluated at the OptVL cl

        CDp_surface = 2 * sum( cd_i * area_i ) / Sref

    The factor 2 accounts for the mirrored (YDUPLICATE) half of the surface.
    PCHIP does not overshoot between polar points (so cd stays positive) and
    is continuously differentiable in cl, so dcd/dcl comes analytically from
    the interpolant. If a strip's cl is past
    stall (the stall constraint is violated during the optimization), it is
    clamped to the end of the branch.

DragBuildup
    Adds the fuselage (Raymer flat-plate skin friction with a form factor),
    a leakage and protuberance fraction, and the induced drag from OptVL:

        CD0 = (1 + leak_frac) * (CDp_wing + CDp_tail + CDp_fus)
        CD  = CD0 + CDi
"""

import numpy as np
import openmdao.api as om
import aerosandbox as asb
from scipy.interpolate import PchipInterpolator

from .neuralfoil_tools import airfoil_with_control, run_neuralfoil, first_stall_indices


def polar_cd_at_cl(cl_polar, cd_polar, cl_target, alpha_grid):
    """
    cd and dcd/dcl at a target cl, from one strip's NeuralFoil polar.

    Args:
        cl_polar:   cl over the alpha grid (increasing alpha)
        cd_polar:   cd over the alpha grid
        cl_target:  cl to evaluate at (from OptVL)
        alpha_grid: angles of attack of the polar [deg]

    Returns:
        cd, dcd_dcl
    """
    # Attached-flow branch: between the FIRST negative and positive stall
    # (same stall points as the StallMargin constraint)
    i_neg, i_pos = first_stall_indices(cl_polar, alpha_grid)
    cl_branch = cl_polar[i_neg:i_pos + 1]
    cd_branch = cd_polar[i_neg:i_pos + 1]

    # The interpolant needs strictly increasing cl. Keep a point only if it
    # rises at least min_dcl above the last kept point. This drops small
    # NeuralFoil wiggles AND the points bunched up at the top of the lift
    # curve near stall, where cl hardly changes but cd still climbs (they
    # would give an almost vertical cd(cl) segment and a huge dcd/dcl).
    min_dcl = 1e-3
    keep = []
    for k in range(len(cl_branch)):
        if not keep or cl_branch[k] > cl_branch[keep[-1]] + min_dcl:
            keep.append(k)
    cl_branch = cl_branch[keep]
    cd_branch = cd_branch[keep]

    # The interpolant needs at least 2 points. The branch is empty or too short
    # when the polar is unphysical (max cl before min cl, NaN, absurd deflection)
    if len(cl_branch) < 2 or not np.all(np.isfinite(cd_branch)) or not np.isfinite(cl_target):
        raise om.AnalysisError(f"No usable attached-flow branch in the NeuralFoil polar "
                               f"(cl target = {cl_target}); the section/deflection is unphysical")

    # PCHIP (piecewise cubic Hermite) instead of a plain cubic spline: it never
    # overshoots, so cd always stays between its two neighbouring polar points
    # (a cubic spline through closely spaced points near stall swung to cd < -1).
    # It has a continuous first derivative, which is all SLSQP needs.
    interp = PchipInterpolator(cl_branch, cd_branch)

    # Past stall: clamp to the end of the branch (zero slope there)
    if cl_target >= cl_branch[-1]:
        return cd_branch[-1], 0.0
    if cl_target <= cl_branch[0]:
        return cd_branch[0], 0.0

    return float(interp(cl_target)), float(interp(cl_target, 1))


class SurfaceProfileDrag(om.ExplicitComponent):
    """
    Profile drag coefficient of one lifting surface from NeuralFoil polars.
    """

    def initialize(self):
        self.options.declare("airfoil", types=asb.Airfoil, recordable=False, desc="Undeflected airfoil")
        self.options.declare("deflected", types=np.ndarray, desc="Bool mask: strips with the control surface")
        self.options.declare("nf_options", types=dict, default={"model_size": "large", "n_crit": 9.0})

        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")

        # Alpha grid the polar is sampled on (same as StallMargin by default)
        self.options.declare("alpha_grid", types=np.ndarray, default=np.arange(-20.0, 22.0 + 1e-9, 0.5))

        # FD steps: relative in Re, absolute in deflection [deg] and hinge [x/c]
        self.options.declare("fd_rel_Re", types=float, default=1e-4)
        self.options.declare("fd_deflection", types=float, default=1e-3)
        self.options.declare("fd_hinge", types=float, default=1e-4)

    def setup(self):
        n = len(self.options["deflected"])

        self.add_input("cl", shape=n, desc="Strip lift coefficient from OptVL")
        self.add_input("chord", shape=n, units="m", desc="Strip chord")
        self.add_input("area", shape=n, units="m**2", desc="Strip area")
        self.add_input("V", val=20.0, units="m/s", desc="Flight speed")
        self.add_input("deflection", val=0.0, units="deg", desc="Control surface deflection")
        self.add_input("hinge_x", val=0.75, desc="Control surface hinge x/c")
        self.add_input("Sref", val=1.0, units="m**2", desc="Reference area")

        self.add_output("cd", shape=n, desc="Section profile drag of each strip")
        self.add_output("CDp", desc="Profile drag coefficient of the surface (both halves)")

        diag = np.arange(n)
        self.declare_partials("cd", ["cl", "chord"], rows=diag, cols=diag)
        self.declare_partials("cd", ["V", "deflection", "hinge_x"])
        self.declare_partials("CDp", "*")

    # ------------------------------------------------------------------ #
    def _section_cd(self, cl, Re, deflection, hinge_x):
        """
        Section cd (and dcd/dcl) of every strip at its own cl and Re.
        """
        airfoil = self.options["airfoil"]
        deflected = self.options["deflected"]
        alpha_grid = self.options["alpha_grid"]
        n_alpha = len(alpha_grid)

        cd = np.zeros(len(Re))
        dcd_dcl = np.zeros(len(Re))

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
                cd[i], dcd_dcl[i] = polar_cd_at_cl(cl_polars[k], cd_polars[k], cl[i], alpha_grid)

        return cd, dcd_dcl

    def _reynolds(self, inputs):
        return self.options["rho"] * inputs["V"][0] * inputs["chord"] / self.options["mu"]

    # ------------------------------------------------------------------ #
    def compute(self, inputs, outputs):
        Re = self._reynolds(inputs)
        cd, _ = self._section_cd(inputs["cl"], Re, inputs["deflection"][0], inputs["hinge_x"][0])

        outputs["cd"] = cd
        outputs["CDp"] = 2.0 * np.sum(cd * inputs["area"]) / inputs["Sref"][0]

    def compute_partials(self, inputs, partials):
        opt = self.options
        cl = inputs["cl"]
        chord = inputs["chord"]
        area = inputs["area"]
        V = inputs["V"][0]
        deflection = inputs["deflection"][0]
        hinge_x = inputs["hinge_x"][0]
        Sref = inputs["Sref"][0]

        Re = self._reynolds(inputs)

        # dcd/dcl comes from the PCHIP interpolant itself
        cd, dcd_dcl = self._section_cd(cl, Re, deflection, hinge_x)

        # The polar's dependence on Re, deflection and hinge: finite differences
        # (strips are independent -> all strips perturbed at once)
        dRe = opt["fd_rel_Re"] * Re
        dcd_dRe = (self._section_cd(cl, Re + dRe, deflection, hinge_x)[0] - cd) / dRe
        dcd_dchord = dcd_dRe * Re / chord   # Re = rho V c / mu
        dcd_dV = dcd_dRe * Re / V

        h = opt["fd_deflection"]
        dcd_ddefl = (self._section_cd(cl, Re, deflection + h, hinge_x)[0] - cd) / h

        h = opt["fd_hinge"]
        dcd_dhinge = (self._section_cd(cl, Re, deflection, hinge_x + h)[0] - cd) / h

        partials["cd", "cl"] = dcd_dcl
        partials["cd", "chord"] = dcd_dchord
        partials["cd", "V"] = dcd_dV
        partials["cd", "deflection"] = dcd_ddefl
        partials["cd", "hinge_x"] = dcd_dhinge

        # --- CDp = 2 * sum(cd * area) / Sref  (chain rule) --- #
        k = 2.0 / Sref
        partials["CDp", "cl"] = k * area * dcd_dcl
        partials["CDp", "chord"] = k * area * dcd_dchord
        partials["CDp", "area"] = k * cd
        partials["CDp", "V"] = k * np.sum(area * dcd_dV)
        partials["CDp", "deflection"] = k * np.sum(area * dcd_ddefl)
        partials["CDp", "hinge_x"] = k * np.sum(area * dcd_dhinge)
        partials["CDp", "Sref"] = -2.0 * np.sum(cd * area) / Sref**2


class DragBuildup(om.ExplicitComponent):
    """
    Total drag coefficient: surfaces + fuselage + leakage/protuberances + induced.
    """

    def initialize(self):
        # Atmosphere for this condition
        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")
        self.options.declare("T", types=float, default=288.15, desc="Air temperature [K]")
        self.options.declare("gamma", types=float, default=1.4, desc="Ratio of specific heats")
        self.options.declare("R", types=float, default=287.0, desc="Gas constant [J/(kg K)]")

        # Fuselage (fixed geometry)
        self.options.declare("l_fus", types=float, default=1.0, desc="Fuselage length [m]")
        self.options.declare("Amax_fus", types=float, default=1.0, desc="Fuselage max cross-section area [m^2]")
        self.options.declare("Swet_fus", types=float, default=1.0, desc="Fuselage wetted area [m^2]")
        self.options.declare("Q_fus", types=float, default=1.0, desc="Fuselage interference factor")

        self.options.declare("leak_frac", types=float, default=0.10, desc="Leakage and protuberance fraction")

    def setup(self):
        self.add_input("CDi", desc="Induced drag coefficient (OptVL)")
        self.add_input("CDp_wing", desc="Wing profile drag coefficient")
        self.add_input("CDp_tail", desc="Tail profile drag coefficient")
        self.add_input("V", val=20.0, units="m/s", desc="Flight speed")
        self.add_input("Sref", val=1.0, units="m**2", desc="Reference area")

        self.add_output("CDp_fus", desc="Fuselage drag coefficient")
        self.add_output("CD0", desc="Total parasite (zero-lift) drag coefficient")
        self.add_output("CD", desc="Total drag coefficient")

        # Simple closed-form math: complex step is exact and easy
        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        opt = self.options
        V = inputs["V"][0]
        Sref = inputs["Sref"][0]

        # --- Fuselage (Raymer) --- #
        Re_fus = opt["rho"] * V * opt["l_fus"] / opt["mu"]
        mach = V / np.sqrt(opt["gamma"] * opt["R"] * opt["T"])

        d_equiv = np.sqrt(4.0 * opt["Amax_fus"] / np.pi)   # diameter of a circle with area Amax
        fineness = opt["l_fus"] / d_equiv
        Cf = 0.455 / (np.log10(Re_fus)**2.58 * (1.0 + 0.144 * mach**2)**0.65)  # turbulent flat plate
        FF = 0.9 + 5.0 / fineness**1.5 + fineness / 400.0                    # form factor
        CDp_fus = Cf * FF * opt["Q_fus"] * opt["Swet_fus"] / Sref

        # --- Totals --- #
        CD0 = (1.0 + opt["leak_frac"]) * (inputs["CDp_wing"] + inputs["CDp_tail"] + CDp_fus)

        outputs["CDp_fus"] = CDp_fus
        outputs["CD0"] = CD0
        outputs["CD"] = CD0 + inputs["CDi"]
