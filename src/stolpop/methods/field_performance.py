import numpy as np
import openmdao.api as om

class FieldPerformance(om.ExplicitComponent):
    """
    Total takeoff and landing distance class
    """
    
    def initialize(self):
        self.options.declare("thrust", default = 1000.0, desc = "Static Thrust [N]")
        self.options.declare("mu_roll", default = 0.05, desc = "Rolling Resistance No Brakes (Hard Turf)")
        self.options.declare("mu_brake", default = 0.4, desc = "Rolling Resistance w/ Brakes (Hard Turf)")
        self.options.declare("alpha_ground", default=0.0, desc="Wing AoA on the ground [deg]")
        self.options.declare("sym_factor", default=2.0,  desc="2 if the mesh is a half-wing with symmetry, else 1")


    def setup(self):
        
        # Structure and Environmental Inputs
        self.add_input("weight", desc="weight of the aircraft", units="N")
        self.add_input("density_air", val=1.225, desc="density of air you are gliding in", units="kg/m**3")

        # Aerodynamic Inputs
        self.add_input("CL_Max", val = 1.4, desc="Maximum lift coefficient of the aircraft")
        self.add_input("CL", desc=" Lift coefficient of the aircraft")
        self.add_input("CD", desc="drag coefficient")
        self.add_input("Sref", desc="planform area", units="m**2")
        self.add_input("span", desc="Wing Span", units="m")
        self.add_input("e", val = 0.9, desc = "Initial Spanwise Efficiency Coeff.")
        self.add_input("CL_alpha", val=5.0, desc="dCL/dalpha from AVL [1/rad]")
        self.add_input("alpha", val=0.0, units = "deg", desc="AoA of the AVL run")


        self.add_output("total_distance", desc="Combined Distance of Landing and Takeoff Rolls", units = "m")
        self.add_output("CD0", desc = "Zero Lift Drag Coefficient")
        self.add_output("CL_ground", desc = "Ground Lift Coefficient During Roll")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        cl_max = inputs["CL_Max"] # This needs to be clmax
        cl_alpha = inputs["CL_alpha"]
        alpha_avl = inputs["alpha"]
        cl = inputs["CL"]
        cd = inputs["CD"]
        e = inputs["e"]
        b = inputs["span"]
        rho = inputs["density_air"]
        weight = inputs["weight"]
        Sref = inputs["Sref"]

        # Given Parameters
        T = self.options["thrust"]
        mu = self.options["mu_roll"]
        mu_b = self.options["mu_brake"]
        g = 9.81
        sym = self.options["sym_factor"]
        alpha_g = self.options["alpha_ground"]

        # Calculate Stall speed and Set VTO as 1.1*Vstall

        Vstall = np.sqrt((2*weight) / (rho*Sref*cl_max))
        VTO  = 1.1*Vstall

        # Calculate K and Cl at Ground
        clg = cl+cl_alpha * (alpha_g-alpha_avl) * np.pi / 180.0 # Check this
        AR = (sym*b) **2 / (sym* Sref)
        K = 1.0 / (np.pi * e * AR)

        # Calculate 
        CD0 = cd - K*cl**2 # Backed Out from AVL Run

        KT = T / weight  - mu
        KA = rho / (2*(weight/Sref)) * (mu*clg - CD0 - K*clg**2)

        # Calculate Ground Roll - Vi = 0
        Sg = (1/(2*g*KA)) * np.log((KT+KA*VTO**2) / KT)


        # Calculate Takeoff Distance --> Function of Stall Speed and rolling coefficient 
        # NOTE : Might Want to Change this to a margin above stall

        G = 0 # Zero Gradient --> Assume Flat Field
        Sb = Vstall**2 / (2*g*(mu_b+G))


        outputs["total_distance"] = Sg + Sb
        outputs["CL_ground"] = clg

        # I don't know what this is doing so just leaving TODO for now 
        # if not self.under_approx:
        #     print("L/D", cl / cd, "glide_angle", np.rad2deg(theta), "duration", duration)
