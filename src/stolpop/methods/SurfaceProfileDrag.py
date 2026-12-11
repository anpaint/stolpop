import numpy as np
import openmdao.api as om
import aerosandbox as asb

from .SectionProfileDrag import SectionProfileDrag


class SurfaceProfileDrag(om.Group):
    """
    Profile drag coefficient of one lifting surface from NeuralFoil polars:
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
