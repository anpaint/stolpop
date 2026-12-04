import numpy as np
import openmdao.api as om
import jax.numpy as jnp

# TODO: Need to add the Airfoil Properties as Inputs
# Doing this last

class MassProperties(om.JaxExplicitComponent):
    """
    Mass properties class
    """

    def initialize(self):
        self.options.declare("density", types =float, default = 1.0, desc = "volume density of material (kg/m**3)")
        self.options.declare("tail_density", default = 5.5, desc = "Tail Structure density[kg/m**3]") 
        self.options.declare("airplane_mass", default = 400.0, desc = "Airplane mass without wing and tail (fuselage, engine, etc.) [kg]")
        self.options.declare("airplane_x_cg", default = 0.0, desc = "x CG of airplane_mass, same axes as xles [m]")
        self.options.declare("wing_x_offset", types=float, default=0.0, desc="x TRANSLATE of wing surface in the .avl file [m]")
        self.options.declare("tail_x_offset", types=float, default=0.0, desc="x TRANSLATE of tail surface in the .avl file [m]")


    def setup(self):
        # Wing Inputs
        self.add_input("xles",  shape_by_conn = True, desc = "Baseline X LE Coords", units = "m")
        self.add_input("yles",  shape_by_conn = True, desc = "Baseline Y LE Coords", units = "m")
        self.add_input("chords",shape_by_conn = True, desc = "Chord Distribution", units = "m")
        # Tail Inputs
        self.add_input("tail_xles",  shape_by_conn = True, desc = "Tail X LE Coords", units = "m")
        self.add_input("tail_yles",  shape_by_conn = True, desc = "Tail Y LE Coords", units = "m")
        self.add_input("tail_chords",shape_by_conn = True, desc = "Tail Chord Distribution", units = "m")

        # Cg Offset
        self.add_input("x_cg_offset", val=0.0, units="m", desc="CG offset for SM Constraint")


        self.add_output("x_cg"  ,desc = "xposition of cg in axis of xles coords", units = "m")
        self.add_output("weight",desc = "estimated weight of airplane", units = "N")
        self.add_output("area"  ,desc ="Planform Area", units = "m**2")
        self.add_output("tail_area", desc ="Tail Planform Area", units = "m**2")
        self.add_output("tail_mass", desc ="Tail Mass", units = "kg")
        self.add_output("tail_x_cg", desc ="Tail Cg Location", units = "m")

    def get_self_statics(self): 
            return (
            self.options["density"],
            self.options["tail_density"],
            self.options["wing_x_offset"],
            self.options["tail_x_offset"],
            self.options["airplane_mass"],
            self.options["airplane_x_cg"],
            )

    def _surface(self, xles, yles, chords, density):
        """
        Mass, x CG and planform area of both halves of a symmetric surface,
        assuming uniform density and straight taper between sections
        """
        # Airfoil Properties
        k = 0.680883333333  # area of a NACA 4 digit airfoil
        t = 0.12            # Thickness
        f = 0.4             # approximate centroid, x/c
        # section area is t*c*k*c

        x1, c1 = xles[:-1], chords[:-1]
        dy = yles[1:] - yles[:-1]
        s = (chords[1:] - c1) / dy   # change in chord per span
        m = (xles[1:] - x1) / dy     # change in xles per span
        A = m + f*s                  # centroid x slope
        B = x1 + f*c1                # centroid x at inboard section

        # Integral of c(y)^2 over each segment
        vol = s**2 * dy**3/3 + s*c1*dy**2 + c1**2 * dy
        # Integral of (B + A*y) * c(y)^2 over each segment
        moment = (A*(s**2 * dy**4/4 + 2*s*c1*dy**3/3 + c1**2 * dy**2/2)
                  + B*vol)

        half_mass = density*k*t*jnp.sum(vol)
        x_cg = jnp.sum(moment) / jnp.sum(vol)
        area = 2.0*jnp.sum(0.5*(chords[1:] + c1)*dy)

        return 2.0*half_mass, x_cg, area
    
    def compute_primal(self, xles, yles, chords, tail_xles, tail_yles, tail_chords, x_cg_offset):
        g = 9.81

        wing_mass, wing_x, wing_area = self._surface(xles, yles, chords, self.options["density"])
        t_mass, t_x, t_area = self._surface(tail_xles, tail_yles, tail_chords, self.options["tail_density"])

        wing_x = wing_x + self.options["wing_x_offset"]
        t_x = t_x + self.options["tail_x_offset"]

        # Fixed mass (fuselage, engine, etc.): an option, not an input, so it is
        # read from self.options (it is listed in get_self_statics for JAX)
        fus_mass = self.options["airplane_mass"]
        fus_x = self.options["airplane_x_cg"]

        total = wing_mass + t_mass + fus_mass

        x_cg = jnp.atleast_1d((wing_mass*wing_x + t_mass*t_x + fus_mass*fus_x) / total) + x_cg_offset
        weight = jnp.atleast_1d(total*g)
        area = jnp.atleast_1d(wing_area)
        tail_area = jnp.atleast_1d(t_area)
        tail_mass = jnp.atleast_1d(t_mass)
        tail_x_cg = jnp.atleast_1d(t_x)

        return x_cg, weight, area, tail_area, tail_mass, tail_x_cg
