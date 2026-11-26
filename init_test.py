import numpy as np
from optvl import OVLSolver, OVLGroup
import openmdao.api as om

#---------------------------------------------
# NOTE: Using Class Paramtetrization given in Planform Example, Probably can just leave sweep at 0
class GeometryParametrizationComp(om.ExplicitComponent):
    def setup(self):
        # Input Variables
        self.add_input("yles_in", shape_by_conn = True, desc = "Baseline y leading edge coords")
        self.add_input("root_chord", val = 1.0, desc = "Baseline Root Chord")
        self.add_input("c/4_sweep", val = 0.0, desc = "Shear Sweep")
        self.add_input("taper_ratio", val = 1.0, desc = "Wing Taper Ratio")
        self.add_input("dihedral", val = 0.0, desc = "Wing Dihedral")

        # Output Variables
        self.add_output("xles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("zles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("chords_out", copy_shape = "yles_in", desc = "Transformed Chord Array")

        # Finite Difference Partials ??????????
        self.declare_partials("*", "*", method = "cs")
                                                # ^ Pretty sure complex step
    def compute(self, inputs, outputs):
        # Extract inputs
        yles = inputs["yles_in"]
        span = yles[-1]
        relative_span = yles/span
        chord_root = inputs["root_chord"]

        # Apply Taper
        tr = inputs["taper_ratio"]
        chords = ((tr-1) * relative_span +1) * chord_root

        zles = inputs["dihedral"] * relative_span

        # Get c/4 sweep
        outputs["xles_out"] = inputs["c/4_sweep"] * relative_span + (chord_root - chords)/4
        # Define Rest of Outputs
        outputs["zles_out"] = zles
        outputs["chords_out"] = chords
#---------------------------------------------
# Mass Property Class
class MassProperties(om.ExplicitComponent):

    def initialize(self):
        self.options.declare("density", types =float, default = 1.0, desc = "volume density of material (kg/m**3)")
    def setup(self):
        # Inputs
        self.add_input("xles",  shape_by_conn = True, desc = "Baseline X LE Coords", units = "m")
        self.add_input("yles",  shape_by_conn = True, desc = "Baseline Y LE Coords", units = "m")
        self.add_input("chords",shape_by_conn = True, desc = "Chord Distribution", units = "m")

        self.add_output("x_cg"  ,desc = "xposition of cg in axis of xles coords", units = "m")
        self.add_output("weight",desc = "estimated weight of airplane", units = "N")
        self.add_output("area"  ,desc ="Planform Area", units = "m**2")

        # Finite Difference Partials >:(
        self.declare_partials("*","*", method = "cs")

    def compute(self, inputs, outputs):
# NOTE: Going to keep this the same for now but this is for unit chord naca 4 digit airfoil divided by thickness, will need to be changed for airfoil opt runs 
        xles = inputs["xles"]
        yles = inputs["yles"]
        chords = inputs["chords"]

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
            B = x1+f*x1
            # Idk where the fuck this comes from but probably fine for now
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
            if not self.under_approx:
                print("Weight ", mass * g, "x_cg", x_cg)

            outputs["weight"] = mass * g
            outputs["x_cg"] = x_cg
            outputs["area"] = planform_area

# TODO: Add Takeoff and Landing Constraint Here


geometry = "Project/geom_files/aircraft.avl"



# Add Optvl to MDAO Group
# NOTE: Need to Add in Gradients from Neuralfoil here


model = om.Group()
model.add_subsystem("ovlsolver", OVLGroup(geom_file = geometry)) # Can Add Mass File Here 

model.add_subsystem("ovlsolver", OVLGroup(geom_file = geometry, input_param_vals = True, input_ref_vals = True))

# NOTE: Add Stability Derivatives Here if Wanted

# model.add_subsystem("ovlsolver", OVLGroup(geom_file="aircraft.avl", output_stability_derivs=True, output_con_surf_derivs=True))

