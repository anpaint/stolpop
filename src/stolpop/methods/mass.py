import numpy as np
import openmdao.api as om

# TODO: Need to add the Airfoil Properties as Inputs
# Doing this last

class MassProperties(om.JaxExplicitComponent):
    """
    Mass properties class
    """

    def initialize(self):
        self.options.declare("density", types =float, default = 1.0, desc = "volume density of material (kg/m**3)")
        self.options.declare("tail_mass", default = 5.5, desc = "Tail Structure mass [kg]") # TODO: Come back to this and get a better Value
        self.options.declare("tail_x", default = 4.0, desc = "Tail CG x Position [m]") # Again may need to get a better value


    def setup(self):
        # Inputs
        self.add_input("xles",  shape_by_conn = True, desc = "Baseline X LE Coords", units = "m")
        self.add_input("yles",  shape_by_conn = True, desc = "Baseline Y LE Coords", units = "m")
        self.add_input("chords",shape_by_conn = True, desc = "Chord Distribution", units = "m")
        self.add_input("x_cg_offset", val = 0.0, units = "m", desc = "CG offset for SM Constraint")

        self.add_output("x_cg"  ,desc = "xposition of cg in axis of xles coords", units = "m")
        self.add_output("weight",desc = "estimated weight of airplane", units = "N")
        self.add_output("area"  ,desc ="Planform Area", units = "m**2")

    def get_self_statics(self): 
            return (
               self.options["density"],
               self.options["tail_mass"],
               self.options["tail_x"],
            )
    def compute_primal(self, xles, yles, chords, x_cg_offset):

#    NOTE: Going to keep this the same for now but this is for unit chord naca 4 digit airfoil divided by thickness, will need to be changed for airfoil opt runs 
    
        density = self.options["density"]
       
        g = 9.81

        # Airfoil Properties
        # TODO: Add these In As Inputs
        k = 0.680883333333  # area of a NACA 4 digit airfoil
        t = 0.12 # Thickness
        f = 0.4 # approximate centroid
         # area is  t*c = k*(0.12*c)*c

        # Finding mass and cm for assumed uniform density
        x_cg = 0
        mass = 0
        xcg_numerator = 0
        planform_area = 0 
        for idx in range(len(xles) - 1):
            x1 = xles[idx]
            y1 = yles[idx]
            c1 = chords[idx]

            x2 = xles[idx+1]
            y2 = yles[idx+1]
            c2 = chords[idx+1]
            dy = y2-y1

            planform_area += 0.5 * (c1+c2)*dy # Area of Trapezoid

            s = (c2-c1) / dy # change in chord per span

            mass+= density * k * t * (s**2 * dy**3/3 + s * c1 *dy**2 + c1**2 *dy)

            m = (x2-x1)/dy # change in xles per span
            A = m+f*s
            B = x1+f*c1
            # NOTE: Remove this Later - Idk where the fuck this comes from but probably fine for now
            xcg_numerator += (
                density
                * t
                * k
                * (
                    A / 4 * s**2 * dy**4
                    + 2 * A / 3 * s * c1 * dy**3
                    + A / 2 * c1**2 * dy**2
                    + B / 3 * s**2 * dy**3
                    + 2 * B / 2 * s * c1 * dy**2
                    + B * c1**2 * dy
                )
            )
        x_cg = xcg_numerator / mass

        wing_mass = 2.0 * mass
        m_tail = self.options["tail_mass"]
        total = wing_mass+m_tail

        weight = total*g
        x_cg = (wing_mass * x_cg + m_tail * self.options["tail_x"]) / total + x_cg_offset # Now Accounting for tail
        area = 2.0*planform_area

        return x_cg, weight, area
