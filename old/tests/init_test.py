import numpy as np
from optvl import OVLMeshReader, OVLGroup, Differencer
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
            B = x1+f*c1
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

# Going to Code Gliding Example Right Now, Change into Landing and Takeoff Class

class TotalDistance(om.ExplicitComponent):
    def initialize(self):
        self.options.declare("thrust", default = 1000.0, desc = "Static Thrust [N]")
        self.options.declare("mu_roll", default = 0.05, desc = "Rolling Resistance No Brakes (Hard Turf)")
        self.options.declare("mu_brake", default = 0.4, desc = "Rolling Resistance w/ Brakes (Hard Turf)")

    def setup(self):
        self.add_input("weight", desc="weight of the aircraft", units="N")
        self.add_input("CL_Max", desc="Maximum lift coefficient of the aircraft")
        self.add_input("CD", desc="drag coefficient")
        self.add_input("Sref", desc="planform area", units="m**2")

        # TODO: Add AR and K into this equation, calculate them in the Geometry Parametrization Class Above
        self.add_input("K", val=1.225, desc="Efficiency Factor")

        # self.add_input("height", val=100, desc="height of the glider from the ground", units="m")

        self.add_input("density_air", val=1.225, desc="density of air you are gliding in", units="kg/m**3")

        self.add_output("total_distance", desc="Combined Distance of Landing and Takeoff Rolls")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        cl_max = inputs["CL_Max"] # This needs to be clmax
        cd = inputs["CD"]
        K = inputs["K"]
        rho = inputs["density_air"]
        weight = inputs["weight"]
        Sref = inputs["Sref"]

        # Given Parameters
        T = self.options["thrust"]
        mu = self.options["mu_roll"]
        mu_b = self.options["mu_brake"]
        g = 9.81

        # Calculate Stall speed and Set VTO as 1.1*Vstall
        Vstall = np.sqrt((2*weight) / (rho*Sref*cl_max))
        VTO  = 1.1*Vstall

        # Calculate KT and KA coefficients
        # TODO: 
        KT = T / weight  - mu
        KA = rho / (2*(weight/Sref)) * (mu*cl_max - cd - K*cl_max**2)

        # Calculate Ground Roll - Vi = 0
        Sg = (1/(2*g*KA)) * np.log((KT+KA*VTO**2) / KT)


        # Calculate Takeoff Distance --> Function of Stall Speed and rolling coefficient 
        # NOTE : Might Want to Change this to a margin above stall
        G = 0 # Zero Gradient --> Assume Flat Field
        Sb = Vstall**2 / (2*g*(mu_b+G))



        outputs["total_distance"] = Sg + Sb


        # I don't know what this is doing so just leaving TODO for now 
        # if not self.under_approx:
        #     print("L/D", cl / cd, "glide_angle", np.rad2deg(theta), "duration", duration)


# glide-end




# NOTE: Add Stability Derivatives Here if Wanted

# model.add_subsystem("ovlsolver", OVLGroup(geom_file="aircraft.avl", output_stability_derivs=True, output_con_surf_derivs=True))
# geo_in = "geom_files/rectangle.avl" 
geo_in = r"C:\Users\apain\Desktop\AEROSP 588\project\stolpop\geom_files\rectangle.avl"


model = om.Group()
geom_dvs = model.add_subsystem("geom_dvs", om.IndepVarComp())
geom_dvs.add_output("aincs", shape_by_conn = True)
model.connect("geom_dvs.aincs", "ovlsolver.Wing:aincs")


model.add_subsystem("mesh", OVLMeshReader(geom_file = geo_in))
model.add_subsystem("geom_param", GeometryParametrizationComp())
model.connect("mesh.Wing:yles", ["geom_param.yles_in"])

# Need to Set Constant Density
dens_const = 20.8
model.add_subsystem("mass_props", MassProperties(density = dens_const))
model.connect("geom_param.xles_out", ["mass_props.xles"])
model.connect("mesh.Wing:yles", ["mass_props.yles"])
model.connect("geom_param.chords_out", ["mass_props.chords"])


model.add_subsystem(
    "ovlsolver",
    OVLGroup(
        geom_file= geo_in,
        output_stability_derivs=True,
        write_grid=True,
        input_param_vals=True,
        input_ref_vals=True,
        output_dir="opt_output_sweep",
    ),
)

model.connect("geom_param.xles_out", ["ovlsolver.Wing:xles"])
model.connect("geom_param.zles_out", ["ovlsolver.Wing:zles"])
model.connect("geom_param.chords_out", ["ovlsolver.Wing:chords"])
model.connect("mass_props.x_cg", ["ovlsolver.X cg"]) # May Error Here
model.connect("mass_props.area", ["ovlsolver.Sref"])

# TODO: Change this when changing glide to TO/L
model.add_subsystem("dist", TotalDistance(thrust = 10))
model.connect("mass_props.weight",["dist.weight"])
model.connect("mass_props.area"  ,["dist.Sref"])
model.connect("ovlsolver.CL", ["dist.CL"])
model.connect("ovlsolver.CD", ["dist.CD"])

model.add_subsystem("differ_aincs", Differencer())
model.connect("geom_dvs.aincs", "differ_aincs.input_vec")

# Design Variables to Modify Planform And Twist
model.add_design_var("geom_param.c/4_sweep"  , lower = 0.0, upper = 3.0 )
model.add_design_var("geom_param.taper_ratio", lower = 0.1, upper = 1.0 )
model.add_design_var("geom_param.root_chord" , lower = 0.5, upper = 4.0 )
model.add_design_var("geom_dvs.aincs",   lower = -15, upper = 15)

# Constraints
model.add_constraint("ovlsolver.Cm", equals = 0.0, scaler = 1e2)
model.add_constraint("ovlsolver.static margin", upper = 0.3, lower = 0.1, scaler = 1e1)
model.add_constraint("ovlsolver.CL", lower = 0.1, scaler = 1)
model.add_constraint("differ_aincs.diff_vec", upper = 0.0, linear = True) # Twist Can Only Decrease

# this spiral parameter makes the problem harder to solve but more realistic
# model.add_constraint("ovlsolver.spiral parameter", lower=1.0, scaler=1e0)

model.add_objective("dist.total_distance", scaler = -1e-2)

prob = om.Problem(model)

prob.driver = om.ScipyOptimizeDriver()
prob.driver.options["optimizer"] = "SLSQP"
prob.driver.options["debug_print"] = ["desvars", "ln_cons", "nl_cons", "objs"]
prob.driver.options["tol"] = 1e-6
prob.driver.options["disp"] = True

prob.driver.add_recorder(om.SqliteRecorder("opt_history.sql"))


prob.driver.recording_options["includes"] = ["*"]
prob.driver.recording_options["record_objectives"] = True
prob.driver.recording_options["record_constraints"] = True
prob.driver.recording_options["record_desvars"] = True


prob.setup(mode="rev")
prob.run_driver()
om.n2(prob, show_browser=False, outfile="vlm_opt.html")

prob.run_model()
prob.check_totals()