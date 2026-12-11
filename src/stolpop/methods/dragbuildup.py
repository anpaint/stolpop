import numpy as np
import openmdao.api as om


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
