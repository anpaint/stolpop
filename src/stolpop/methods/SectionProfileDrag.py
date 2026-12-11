import numpy as np
import openmdao.api as om
import aerosandbox as asb

from .airfoil_with_control import airfoil_with_control
from .run_neuralfoil import run_neuralfoil
from .polar_cd_at_cl import polar_cd_at_cl


class SectionProfileDrag(om.ExplicitComponent):
    """
    Sectional profile drag of each strip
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
