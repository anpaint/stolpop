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
Complex step for cl, chord and V: NeuralFoil is plain NumPy and takes a complex
Reynolds number. Every strip only depends on its own cl and chord, so ONE complex
evaluation with all strips perturbed at once gives the whole diagonal.

Finite differences for deflection and hinge_x: they change the airfoil shape, and
AeroSandbox's flap geometry / NeuralFoil's shape fit do not accept complex numbers.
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

        # Complex step size, and FD steps in deflection [deg] and hinge [x/c]
        self.options.declare("cs_step", types=float, default=1e-30)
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
        for out in ("margin_max", "margin_min"):
            self.declare_partials(out, "cl", rows=diag, cols=diag)
        for out in self.OUTPUTS:
            self.declare_partials(out, "chord", rows=diag, cols=diag)
            self.declare_partials(out, ["V", "deflection", "hinge_x"])

    OUTPUTS = ("cl_max", "cl_min", "margin_max", "margin_min")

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

        # complex when Re carries a complex step
        cl_max = np.zeros(len(Re), dtype=Re.dtype)
        cl_min = np.zeros(len(Re), dtype=Re.dtype)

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
            cl_max_group = np.zeros(n_strip, dtype=cl_curve.dtype)
            cl_min_group = np.zeros(n_strip, dtype=cl_curve.dtype)
            for k in range(n_strip):
                i_neg, i_pos = first_stall_indices(cl_curve[k], alpha_grid)
                branch = cl_curve[k, i_neg:i_pos + 1]
                cl_max_group[k] = smooth_max(branch, ks_rho)
                cl_min_group[k] = -smooth_max(-branch, ks_rho)

            cl_max[mask] = cl_max_group
            cl_min[mask] = cl_min_group

        return cl_max, cl_min

    def _evaluate(self, cl, chord, V, deflection, hinge_x):
        """All outputs as a dict. cl, chord and V may be complex (complex step)."""
        Re = self.options["rho"] * V * chord / self.options["mu"]
        cl_max, cl_min = self._section_limits(Re, deflection, hinge_x)
        return {"cl_max": cl_max, "cl_min": cl_min,
                "margin_max": cl - cl_max, "margin_min": cl_min - cl}

    @staticmethod
    def _values(inputs):
        return {"cl": inputs["cl"], "chord": inputs["chord"], "V": inputs["V"][0],
                "deflection": inputs["deflection"][0], "hinge_x": inputs["hinge_x"][0]}

    # ------------------------------------------------------------------ #
    def compute(self, inputs, outputs):
        for name, value in self._evaluate(**self._values(inputs)).items():
            outputs[name] = value

    def compute_partials(self, inputs, partials):
        opt = self.options
        x = self._values(inputs)

        # --- Complex step: cl, chord (all strips at once, they are independent) and V --- #
        h = opt["cs_step"]
        for name, outs in (("cl", ("margin_max", "margin_min")),
                           ("chord", self.OUTPUTS),
                           ("V", self.OUTPUTS)):
            result = self._evaluate(**{**x, name: x[name] + 1j * h})
            for out in outs:
                partials[out, name] = np.imag(result[out]) / h

        # --- Finite differences: deflection and hinge (they change the airfoil shape) --- #
        base = self._evaluate(**x)
        for name, step in (("deflection", opt["fd_deflection"]), ("hinge_x", opt["fd_hinge"])):
            result = self._evaluate(**{**x, name: x[name] + step})
            for out in self.OUTPUTS:
                partials[out, name] = (result[out] - base[out]) / step
