import numpy as np
import openmdao.api as om
import jax.numpy as jnp

# NOTE: This will needed to be messed around with to see where the inputs are coming from in the entire structure, mainly e and alpha ground.

# Currently values are seeded right now such that the objective would run on the first iter (preventing NaN in np.log(), however these might need to be removed so that the optvl inputs are the ones actually being used



class FieldPerformance(om.JaxExplicitComponent):
    """
    Total takeoff and landing distance class
    """
    
    def initialize(self):
        # Set Parameters
        self.options.declare("thrust", default = 1000.0, desc = "Static Thrust [N]")
        self.options.declare("mu_roll", default = 0.05, desc = "Rolling Resistance No Brakes (Hard Turf)")
        self.options.declare("mu_brake", default = 0.4, desc = "Rolling Resistance w/ Brakes (Hard Turf)")
        self.options.declare("wing_height", default = 1.72, desc = "Height of Wing Above Ground")
        self.options.declare("density", default = 1.225, desc = "Air Density")


    def setup(self):

        # Structure and Environmental Inputs
        self.add_input("weight"     , desc="weight of the aircraft", units="N")

        # Aerodynamic Inputs
        self.add_input("CL"    , desc=" Lift coefficient of the aircraft")
        self.add_input("CD"    , desc="drag coefficient")
        self.add_input("e"     , desc="Span efficiency (fixed)")
        self.add_input("Sref"  , desc="planform area", units="m**2")
        self.add_input("span"  , units = "m", desc = "Wing Span" )
        self.add_input("v_lowspeed", units = "m/s", desc = "Speed at Lowspeed Takeoff")
        self.add_output("total_distance", desc="Combined Distance of Landing and Takeoff Rolls", units = "m")
      
    def get_self_statics(self): 
        return (
            self.options["thrust"],
            self.options["mu_roll"],
            self.options["mu_brake"],
            self.options["wing_height"],
            self.options["density"]
        )

    def compute_primal(self, weight, CL, CD, e, Sref, span, v_lowspeed):
        
        # Given Parameters
        T = self.options["thrust"]
        mu = self.options["mu_roll"]
        mu_b = self.options["mu_brake"]
        g = 9.81
        h = self.options["wing_height"]
        rho = self.options["density"]


        # Ground Effect Model from VT Archive - McCormicks Approx
        AR = span**2 / Sref
        phi = (16*h/span)**2 / (1+(16*h/span)**2)

        K = 1.0 / (np.pi * e * AR)

        Kg = phi*K

        # Calculate K Terms
        KT = T / weight  - mu
        KA = rho / (2*(weight/Sref)) * (mu*CL - CD - Kg*CL**2)

        # Calculate Ground Roll - Vi = 0
        Sg = (1/(2*g*KA)) * jnp.log((KT+KA*v_lowspeed**2) / KT)


        # Calculate Takeoff Distance --> Function of Stall Speed and rolling coefficient 
        # NOTE : Might Want to Change this to a margin above stall

        G = 0 # Zero Gradient --> Assume Flat Field
        Sb = v_lowspeed**2 / (2*g*(mu_b+G))
        total_distance = Sg+Sb
        
        return total_distance
        