"""
StallMargin: method of critical sections as a constraint.

For each strip of one lifting surface (one half), NeuralFoil gives the
section lift curve at the strip's Reynolds number. Its smooth maximum
and minimum (KS function over a fixed alpha grid, limited to the attached
branch between the FIRST negative and positive stall, see
first_stall_indices) are the section cl_max and cl_min. The margins

    margin_max = cl - cl_max    (<= 0 : no positive stall)
    margin_min = cl_min - cl    (<= 0 : no negative stall, used for the tail)

are constrained by the optimizer instead of sweeping CL until a strip stalls.

Strips flagged in the "deflected" mask use the airfoil with its trailing-edge
control surface deflected (input "deflection", hinge at "hinge_x"); the other
strips use the clean airfoil.

Derivatives
-----------
NeuralFoil is plain NumPy, so the partials are finite differences done by hand.
Every strip only depends on its own Reynolds number, so ONE extra NeuralFoil
call (all strips perturbed at once) gives the whole diagonal d(cl_max)/dRe.
Two more calls give the derivatives with respect to the deflection and hinge.
"""

import numpy as np
import openmdao.api as om
import aerosandbox as asb

from .neuralfoil_tools import airfoil_with_control, run_neuralfoil, smooth_max, first_stall_indices


class StallMargin(om.ExplicitComponent):
    """
    Section stall margins of one lifting surface (one half of it).
    """

    def initialize(self):
        self.options.declare("airfoil", types=asb.Airfoil, recordable=False, desc="Undeflected airfoil")
        self.options.declare("deflected", types=np.ndarray, desc="Bool mask: strips with the control surface")
        self.options.declare("nf_options", types=dict, default={"model_size": "large", "n_crit": 9.0})

        self.options.declare("rho", types=float, default=1.225, desc="Air density [kg/m^3]")
        self.options.declare("mu", types=float, default=1.81206e-5, desc="Dynamic viscosity [Pa s]")

        # Alpha grid the lift curve is sampled on, and KS sharpness.
        # A 0.5 deg spacing with ks_rho = 100 keeps the KS overestimate of
        # cl_max to about 0.01-0.02 while staying smooth.
        self.options.declare("alpha_grid", types=np.ndarray, default=np.arange(-20.0, 22.0 + 1e-9, 0.5))
        self.options.declare("ks_rho", types=float, default=100.0)

        # Relative FD step in Re, absolute FD steps in deflection [deg] and hinge [x/c]
        self.options.declare("fd_rel_Re", types=float, default=1e-4)
        self.options.declare("fd_deflection", types=float, default=1e-3)
        self.options.declare("fd_hinge", types=float, default=1e-4)

    def setup(self):
        n = len(self.options["deflected"])

        # Inputs
        self.add_input("cl", shape=n, desc="Strip lift coefficient from OptVL")
        self.add_input("chord", shape=n, units="m", desc="Strip chord")
        self.add_input("V", val=20.0, units="m/s", desc="Flight speed")
        self.add_input("deflection", val=0.0, units="deg", desc="Control surface deflection")
        self.add_input("hinge_x", val=0.75, desc="Control surface hinge x/c")

        # Outputs
        self.add_output("cl_max", shape=n, desc="Section maximum lift coefficient")
        self.add_output("cl_min", shape=n, desc="Section minimum lift coefficient")
        self.add_output("margin_max", shape=n, desc="cl - cl_max (constrain <= 0)")
        self.add_output("margin_min", shape=n, desc="cl_min - cl (constrain <= 0)")

        # Partials. Diagonal blocks: each strip depends only on its own cl and chord.
        diag = np.arange(n)
        self.declare_partials("margin_max", "cl", rows=diag, cols=diag, val=1.0)   # constant
        self.declare_partials("margin_min", "cl", rows=diag, cols=diag, val=-1.0)  # constant
        for out in ("cl_max", "cl_min", "margin_max", "margin_min"):
            self.declare_partials(out, "chord", rows=diag, cols=diag)
            self.declare_partials(out, ["V", "deflection", "hinge_x"])

    # ------------------------------------------------------------------ #
    def _section_limits(self, Re, deflection, hinge_x):
        """
        Smooth cl_max and cl_min of every strip.

        Args:
            Re:         Reynolds number of each strip
            deflection: control deflection [deg] for the strips in the "deflected" mask
            hinge_x:    hinge x/c

        Returns:
            cl_max, cl_min (arrays, one value per strip)
        """
        airfoil = self.options["airfoil"]
        deflected = self.options["deflected"]
        alpha_grid = self.options["alpha_grid"]
        ks_rho = self.options["ks_rho"]
        n_alpha = len(alpha_grid)

        cl_max = np.zeros(len(Re))
        cl_min = np.zeros(len(Re))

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
            cl_curve = np.asarray(aero["CL"]).reshape(n_strip, n_alpha)

            # Smooth max/min over the attached branch only (first negative to
            # first positive stall), so a post-stall bump of the lift curve
            # cannot set cl_max
            cl_max_group = np.zeros(n_strip)
            cl_min_group = np.zeros(n_strip)
            for k in range(n_strip):
                i_neg, i_pos = first_stall_indices(cl_curve[k], alpha_grid)
                branch = cl_curve[k, i_neg:i_pos + 1]
                cl_max_group[k] = smooth_max(branch, ks_rho)
                cl_min_group[k] = -smooth_max(-branch, ks_rho)

            cl_max[mask] = cl_max_group
            cl_min[mask] = cl_min_group

        return cl_max, cl_min

    def _reynolds(self, inputs):
        return self.options["rho"] * inputs["V"][0] * inputs["chord"] / self.options["mu"]

    # ------------------------------------------------------------------ #
    def compute(self, inputs, outputs):
        Re = self._reynolds(inputs)
        cl_max, cl_min = self._section_limits(Re, inputs["deflection"][0], inputs["hinge_x"][0])

        outputs["cl_max"] = cl_max
        outputs["cl_min"] = cl_min
        outputs["margin_max"] = inputs["cl"] - cl_max
        outputs["margin_min"] = cl_min - inputs["cl"]

    def compute_partials(self, inputs, partials):
        opt = self.options
        chord = inputs["chord"]
        V = inputs["V"][0]
        deflection = inputs["deflection"][0]
        hinge_x = inputs["hinge_x"][0]

        Re = self._reynolds(inputs)
        base_max, base_min = self._section_limits(Re, deflection, hinge_x)

        # --- Reynolds number: all strips perturbed together (they are independent) --- #
        dRe = opt["fd_rel_Re"] * Re
        pert_max, pert_min = self._section_limits(Re + dRe, deflection, hinge_x)
        dmax_dRe = (pert_max - base_max) / dRe
        dmin_dRe = (pert_min - base_min) / dRe

        # Re = rho * V * c / mu  ->  dRe/dc = Re/c,  dRe/dV = Re/V
        dmax_dchord = dmax_dRe * Re / chord
        dmin_dchord = dmin_dRe * Re / chord
        dmax_dV = dmax_dRe * Re / V
        dmin_dV = dmin_dRe * Re / V

        # --- Deflection and hinge: one scalar each --- #
        h = opt["fd_deflection"]
        pert_max, pert_min = self._section_limits(Re, deflection + h, hinge_x)
        dmax_ddefl = (pert_max - base_max) / h
        dmin_ddefl = (pert_min - base_min) / h

        h = opt["fd_hinge"]
        pert_max, pert_min = self._section_limits(Re, deflection, hinge_x + h)
        dmax_dhinge = (pert_max - base_max) / h
        dmin_dhinge = (pert_min - base_min) / h

        # --- Fill the Jacobian --- #
        # cl_max and cl_min
        partials["cl_max", "chord"] = dmax_dchord
        partials["cl_min", "chord"] = dmin_dchord
        partials["cl_max", "V"] = dmax_dV
        partials["cl_min", "V"] = dmin_dV
        partials["cl_max", "deflection"] = dmax_ddefl
        partials["cl_min", "deflection"] = dmin_ddefl
        partials["cl_max", "hinge_x"] = dmax_dhinge
        partials["cl_min", "hinge_x"] = dmin_dhinge

        # margin_max = cl - cl_max   and   margin_min = cl_min - cl
        partials["margin_max", "chord"] = -dmax_dchord
        partials["margin_min", "chord"] = dmin_dchord
        partials["margin_max", "V"] = -dmax_dV
        partials["margin_min", "V"] = dmin_dV
        partials["margin_max", "deflection"] = -dmax_ddefl
        partials["margin_min", "deflection"] = dmin_ddefl
        partials["margin_max", "hinge_x"] = -dmax_dhinge
        partials["margin_min", "hinge_x"] = dmin_dhinge
