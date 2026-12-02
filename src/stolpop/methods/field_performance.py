import numpy as np
import openmdao.api as om


# NOTE: This will needed to be messed around with to see where the inputs are coming from in the entire structure, mainly e and alpha ground.

# Currently values are seeded right now such that the objective would run on the first iter (preventing NaN in np.log(), however these might need to be removed so that the optvl inputs are the ones actually being used



class FieldPerformance(om.ExplicitComponent):
    """
    Total takeoff and landing distance class
    """
    
    def initialize(self):
        # Set Parameters
        self.options.declare("thrust", default = 1000.0, desc = "Static Thrust [N]")
        self.options.declare("mu_roll", default = 0.05, desc = "Rolling Resistance No Brakes (Hard Turf)")
        self.options.declare("mu_brake", default = 0.4, desc = "Rolling Resistance w/ Brakes (Hard Turf)")
        self.options.declare("alpha_ground", default=0.0, desc="Wing AoA on the ground [deg]")
        self.options.declare("e", default=0.85, desc="Span efficiency (fixed)")
        self.options.declare("wing_height", default = 1.72, desc = "Height of Wing Above Ground")



    def setup(self):

        # Structure and Environmental Inputs
        self.add_input("weight", desc="weight of the aircraft", units="N")
        self.add_input("density_air", val=1.225, desc="density of air you are gliding in", units="kg/m**3")

        # Aerodynamic Inputs
        self.add_input("CL_Max", val = 1.4, desc="Maximum lift coefficient of the aircraft")
        self.add_input("CL", desc=" Lift coefficient of the aircraft")
        self.add_input("CD", desc="drag coefficient")
        self.add_input("Sref", desc="planform area", units="m**2")
        self.add_input("alpha", val=0.0, units = "deg", desc="AoA of the AVL run")
        self.add_input("span", units = "m", desc = "Wing Span" )

        self.add_output("total_distance", desc="Combined Distance of Landing and Takeoff Rolls", units = "m")
        self.add_output("CD0", desc = "Zero Lift Drag Coefficient")
        self.add_output("CL_ground", desc = "Ground Lift Coefficient During Roll")

    def get_self_statics(self): 
        return (
            self.options["thrust"],
            self.options["mu_roll"],
            self.options["mu_brake"],
            self.options["alpha_ground"],
            self.options["e"],
            self.options["wing_height"],
        )

    def compute_primal(self, weight, rho, cl_max, cl, cd, Sref, alpha_avl, b):
        
       
        e = self.options["e"] # NOTE: SUSPECT >:-/

        # Given Parameters
        T = self.options["thrust"]
        mu = self.options["mu_roll"]
        mu_b = self.options["mu_brake"]
        g = 9.81
        alpha_g = self.options["alpha_ground"]
        h = self.options["wing_height"]
        # Calculate Stall speed and Set VTO as 1.1*Vstall

        Vstall = np.sqrt((2*weight) / (rho*Sref*cl_max))
        VTO  = 1.1*Vstall  # NOTE: SUSPECT >:-/

        # Assuming Fixed e --> NOTE: Compare Optimized Results to this
        
        AR = b**2 / Sref
        cl_alpha = 2*np.pi*AR / (2 + np.sqrt(4 + AR**2))   # Helmbold, per rad NOTE: SUSPECT >:-/
        
        
        # Calculate K and Cl at Ground
        clg = cl+cl_alpha * (alpha_g-alpha_avl) * np.pi / 180.0 # Check this

        # Ground Effect Model from VT Archive
        phi = 1 - 2*e / np.pi * np.log(1 + ((np.pi*b) / (8*h))**2 )
        K = 1.0 / (np.pi * e * AR)

        Kg = phi*K
        # Calculate 
        CD0 = cd - K*cl**2 # Backed Out from AVL Run

        KT = T / weight  - mu
        KA = rho / (2*(weight/Sref)) * (mu*clg - CD0 - Kg*clg**2)

        # Calculate Ground Roll - Vi = 0
        Sg = (1/(2*g*KA)) * np.log((KT+KA*VTO**2) / KT)


        # Calculate Takeoff Distance --> Function of Stall Speed and rolling coefficient 
        # NOTE : Might Want to Change this to a margin above stall

        G = 0 # Zero Gradient --> Assume Flat Field
        Sb = Vstall**2 / (2*g*(mu_b+G))
        total_distance = Sg+Sb
        
        return total_distance, clg
        