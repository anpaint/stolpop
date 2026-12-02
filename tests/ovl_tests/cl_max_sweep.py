import numpy as np
from optvl import OVLMeshReader, OVLGroup, Differencer
import openmdao.api as om
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import glob
import os
import shutil

#---------------------------------------------
def planform_xy(r):
    """Closed outline of the full wing (mirrors the half-wing across y = 0)."""
    y, xle, c = r["yles"], r["xles"], r["chords"]
    xte = xle + c
    # right side: LE root->tip, TE tip->root; left side mirrored
    ys = np.concatenate([y, y[::-1], -y, (-y)[::-1], [y[0]]])
    xs = np.concatenate([xle, xte[::-1], xle, xte[::-1], [xle[0]]])
    return ys, xs

#---------------------------------------------
# NOTE: Using Class Paramtetrization given in Planform Example, Probably can just leave sweep at 0
class GeometryParametrizationComp(om.ExplicitComponent):
    def setup(self):
        # Input Variables
        self.add_input("yles_in", shape_by_conn = True, desc = "Baseline y leading edge coords")
        self.add_input("root_chord", val = 1.410, desc = "Baseline Root Chord")
        self.add_input("c/4_sweep", val = 0.0, units = "deg", desc = "C/4 Sweep Angle")
        self.add_input("taper_ratio", val = 1.0, desc = "Wing Taper Ratio")
        self.add_input("dihedral", val = 0.0, desc = "Wing Dihedral")
        # NOTE: Adding in Span for Ground Effect K Term
        self.add_input("b", val = 10, units = "m", desc = "Wing Span")

        # Output Variables
        self.add_output("xles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("zles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("yles_out", copy_shape = "yles_in", units = "m", desc = "Scaled Y Leading Edge Coords")
        self.add_output("chords_out", copy_shape = "yles_in", desc = "Transformed Chord Array")
        self.add_output("span", units = "m", desc = "Wing Span")
        self.declare_partials("*", "*", method = "cs")
                                                # ^ Pretty sure complex step
    def compute(self, inputs, outputs):
        # Extract inputs
        yles_in = inputs["yles_in"]
        y0 = yles_in[0]
        relative_span = (yles_in - y0) / (yles_in[-1]-y0)

        # Cut to Half Span to Match b
        yles = y0 + relative_span*inputs["b"]/2.0

        chord_root = inputs["root_chord"]

        # Apply Taper
        tr = inputs["taper_ratio"]
        chords = ((tr-1) * relative_span +1) * chord_root

        zles = inputs["dihedral"] * relative_span

        # Get c/4 sweep
        sweep_rad = inputs["c/4_sweep"] * np.pi / 180.0
        outputs["yles_out"] = yles
        outputs["xles_out"] = np.tan(sweep_rad) * (yles - yles[0]) + (chord_root - chords) / 4        # Define Rest of Outputs
        outputs["zles_out"] = zles
        outputs["chords_out"] = chords
        outputs["span"] = 2*(yles[-1] - yles[0]) # Output Full span
        
#---------------------------------------------
# Mass Property Class
class MassProperties(om.ExplicitComponent):

    def initialize(self):
        self.options.declare("density", types =float, default = 1.0, desc = "volume density of material (kg/m**3)")
        self.options.declare("tail_mass", default = 5.5, desc = "Tail Structur mass [kg]") # TODO: Come back to this and get a better Value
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
        # if not self.under_approx:
        #     print("Weight ", mass * g, "x_cg", x_cg)
        wing_mass = 2.0 * mass
        m_tail = self.options["tail_mass"]
        total = wing_mass+m_tail
        outputs["weight"] = total*g
        outputs["x_cg"] = (wing_mass * x_cg + m_tail * self.options["tail_x"]) / total + inputs["x_cg_offset"] # Now Accounting for tail
        outputs["area"] = 2.0*planform_area


#----------------------------------------------------------

class TotalDistance(om.ExplicitComponent):
    def initialize(self):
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
        # self.add_input("e", val = 0.9, desc = "Initial Spanwise Efficiency Coeff.")
        # self.add_input("CL_alpha", val=5.0, desc="dCL/dalpha from AVL [1/rad]")
        self.add_input("alpha", val=0.0, units = "deg", desc="AoA of the AVL run")
        self.add_input("span", units = "m", desc = "Wing Span" )

        self.add_output("total_distance", desc="Combined Distance of Landing and Takeoff Rolls", units = "m")
        self.add_output("CD0", desc = "Zero Lift Drag Coefficient")
        self.add_output("CL_ground", desc = "Ground Lift Coefficient During Roll")

        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs, outputs):
        cl_max = inputs["CL_Max"] # This needs to be clmax
        # cl_alpha = inputs["CL_alpha"]
        alpha_avl = inputs["alpha"]
        cl = inputs["CL"]
        cd = inputs["CD"]
        e = self.options["e"]
        b = inputs["span"]
        rho = inputs["density_air"]
        weight = inputs["weight"]
        Sref = inputs["Sref"]

        # Given Parameters
        T = self.options["thrust"]
        mu = self.options["mu_roll"]
        mu_b = self.options["mu_brake"]
        g = 9.81
        alpha_g = self.options["alpha_ground"]
        h = self.options["wing_height"]
        # Calculate Stall speed and Set VTO as 1.1*Vstall

        Vstall = np.sqrt((2*weight) / (rho*Sref*cl_max))
        VTO  = 1.1*Vstall

        # Assuming Fixed e --> NOTE: Compare Optimized Results to this
        AR = b**2 / Sref
        cl_alpha = 2*np.pi*AR / (2 + np.sqrt(4 + AR**2))   # Helmbold, per rad
        
        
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


        outputs["total_distance"] = Sg + Sb
        outputs["CL_ground"] = clg

        # I don't know what this is doing so just leaving TODO for now 
        # if not self.under_approx:
        #     print("L/D", cl / cd, "glide_angle", np.rad2deg(theta), "duration", duration)


#-----------------------------------------------------------
class Range(om.ExplicitComponent):
    def initialize(self):
        # Assumed Givens 
        self.options.declare("prop_eff", default = 0.75, desc = "Propeller Efficiency")
        self.options.declare("sfc", default = 0.32 * 1.689659e-7, desc="Fuel use per unit power [kg/(W*s)]")
        self.options.declare("fuel_frac", default = 0.104, desc = "Fuel Weight / Gross Weight")



    def setup(self):
        self.add_input("CL", val = 0.5)
        self.add_input("CD", val = 0.05) 
        self.add_input("weight", units = "N", desc = "Empty Weight Structure" )
        self.add_output("range", units = "m")
        self.add_output("LD", desc = "Lift to Drag Ratio")

        self.declare_partials("*", "*", method = "cs")

    def compute(self, inputs, outputs):
        cl = inputs["CL"]
        cd = inputs["CD"]
        We = inputs["weight"]

        eta = self.options["prop_eff"]
        ff  = self.options["fuel_frac"]
        sfc = self.options["sfc"]
        g = 9.81

        # Assume L/D Estimation of CL/CD
        LD = cl/cd  
        W0 = We/(1.0-ff)
        W1 = We

        cp = sfc*g
        rng = (eta/cp)*LD*np.log(W0/W1)
        outputs["range"] = rng
        outputs["LD"] = LD


# NOTE: Add Stability Derivatives Here if Wanted

# model.add_subsystem("ovlsolver", OVLGroup(geom_file="aircraft.avl", output_stability_derivs=True, output_con_surf_derivs=True))
geo_in = "../../geom_files/kf_sti.avl" 


model = om.Group()
geom_dvs = model.add_subsystem("geom_dvs", om.IndepVarComp())
geom_dvs.add_output("aincs", shape_by_conn = True)
model.connect("geom_dvs.aincs", "ovlsolver.Wing:aincs")


model.add_subsystem("mesh", OVLMeshReader(geom_file = geo_in))
model.add_subsystem("geom_param", GeometryParametrizationComp())
model.connect("mesh.Wing:yles", ["geom_param.yles_in"])


# Need to Set Constant Density
dens_const = 100.0 # Al is 2700 kg/m**2 but playing around to match mass
model.add_subsystem("mass_props", MassProperties(density = dens_const))
model.connect("geom_param.xles_out",   ["mass_props.xles"])
model.connect("geom_param.yles_out",   ["mass_props.yles"])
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
model.connect("geom_param.yles_out",   ["ovlsolver.Wing:yles"])
model.connect("geom_param.zles_out", ["ovlsolver.Wing:zles"])
model.connect("geom_param.chords_out", ["ovlsolver.Wing:chords"])
model.connect("mass_props.x_cg", ["ovlsolver.X cg"]) # May Error Here
model.connect("mass_props.area", ["ovlsolver.Sref"])

# Connect OptVL to Objective
model.add_subsystem("dist", TotalDistance(thrust = 3558)) # 3558
model.connect("mass_props.weight",["dist.weight"])
model.connect("mass_props.area"  ,["dist.Sref"])
model.connect("ovlsolver.CL", ["dist.CL"])
model.connect("ovlsolver.CD", ["dist.CD"])
# model.connect("ovlsolver.dCL/dalpha", "dist.CL_alpha")

model.connect("ovlsolver.alpha", "dist.alpha")
model.connect("geom_param.span", "dist.span")

# model.connect("ovlsolver.e", "dist.e")

# Connect Geometry
model.add_subsystem("differ_aincs", Differencer())
model.connect("geom_dvs.aincs", "differ_aincs.input_vec")

# Connect Range Constraint
model.add_subsystem("range_con", Range())
model.connect("ovlsolver.CL", "range_con.CL")
model.connect("ovlsolver.CD", "range_con.CD")
model.connect("mass_props.weight", "range_con.weight")


# Design Variables to Modify Planform And Twist
model.add_design_var("geom_param.c/4_sweep"  , lower = 0.0,   upper = 20 )
model.add_design_var("geom_param.taper_ratio", lower = 0.1,   upper = 1.0 )
model.add_design_var("geom_param.root_chord" , lower = 0.8,   upper = 4.0)
model.add_design_var("ovlsolver.alpha",        lower = -5.0,  upper = 15.0)
# model.add_design_var("ovlsolver.Htail.aincs",  lower = -10.0, upper = 10.0)
model.add_design_var("geom_dvs.aincs",         lower = -15,   upper = 15)
model.add_design_var("mass_props.x_cg_offset", lower= -0.8, upper = 0.4)
model.add_design_var("geom_param.b", lower = 6.0, upper = 14.0)


# Constraints
# model.add_constraint("ovlsolver.Cm", equals = 0.0, scaler = 1e2)
model.add_constraint("ovlsolver.static margin", upper = 0.3, lower = 0.1, scaler = 1e1)
model.add_constraint("ovlsolver.CL", lower = 0.1, scaler = 1)
model.add_constraint("differ_aincs.diff_vec", upper = 0.0, linear = True) # Twist Can Only Decrease
model.add_constraint("mass_props.area", lower = 13.75)
model.add_constraint("range_con.range", lower = 740e3, scaler = 1e-6) # At least 400 nautical Miles = 740 km

# Objective
model.add_objective("dist.total_distance", scaler =5e-2)

prob = om.Problem(model)

prob.driver = om.ScipyOptimizeDriver()
prob.driver.options["optimizer"] = "SLSQP"
prob.driver.options["debug_print"] = ["desvars", "ln_cons", "nl_cons", "objs"]
prob.driver.options["tol"] = 1e-6
prob.driver.options["disp"] = True
prob.driver.options["maxiter"] = 50        # cap each run

prob.driver.add_recorder(om.SqliteRecorder("opt_history.sql"))


prob.driver.recording_options["includes"] = ["*"]
prob.driver.recording_options["record_objectives"] = True
prob.driver.recording_options["record_constraints"] = True
prob.driver.recording_options["record_desvars"] = True


prob.setup(mode="rev")
# Quiet the per-iteration printing, otherwise the sweep is unreadable
prob.driver.options["debug_print"] = []
prob.driver.options["disp"] = False

cl_max_values = np.linspace(1.0, 1.8, 9) #[1.4] 
results = []

prob.set_val("geom_param.root_chord", 1.410)
prob.run_model()   # one AVL solve at the initial design variable values

yb = prob.get_val("mesh.Wing:yles")
b0 = 2 * (yb[-1] - yb[0])
prob.set_val("geom_param.b", b0)
prob.run_model()

print("range [km]:", prob.get_val("range_con.range")/1e3, " L/D:", prob.get_val("range_con.LD"))
print("Cm:", prob.get_val("ovlsolver.Cm"), " SM:", prob.get_val("ovlsolver.static margin"), " CL:", prob.get_val("ovlsolver.CL"))

prob.check_totals(
    of=["dist.total_distance", "range_con.range", "ovlsolver.Cm",
        "ovlsolver.static margin", "ovlsolver.CL"],
    wrt=["geom_param.taper_ratio", "geom_param.root_chord", "geom_dvs.aincs"],
    method="fd", form="central", step=1e-4, compact_print=True,
)

#------------------------------------------
baseline = {
    "yles":   prob.get_val("geom_param.yles_out").copy(),
    "xles":   prob.get_val("geom_param.xles_out").copy(),
    "chords": prob.get_val("geom_param.chords_out").copy(),
    "x_cg":   prob.get_val("mass_props.x_cg").item()
}
os.makedirs("sweep_avl", exist_ok=True)

for clm in cl_max_values:
    prob.set_val("dist.CL_Max", clm)
    prob.run_driver()   # starts from the previous optimum (warm start)
    files = glob.glob(os.path.join("opt_output_sweep", "*.avl"))
    latest = max(files, key=os.path.getmtime)
    shutil.copy(latest, f"sweep_avl/clmax_{clm:.2f}.avl")
    print("SM:", prob.get_val("ovlsolver.static margin"), " Cm:", prob.get_val("ovlsolver.Cm"),
      " CL:", prob.get_val("ovlsolver.CL"), " x_cg:", prob.get_val("mass_props.x_cg"),
      " AR:", prob.get_val("geom_param.span")**2 / prob.get_val("mass_props.area"))
    
    results.append({
        "CL_max": clm,
        "distance": prob.get_val("dist.total_distance").item(),
        "weight": prob.get_val("mass_props.weight").item(),
        "area": prob.get_val("mass_props.area").item(),
        "CL": prob.get_val("ovlsolver.CL").item(),
        "CD": prob.get_val("ovlsolver.CD").item(),
        "sweep": prob.get_val("geom_param.c/4_sweep").item(),
        "taper": prob.get_val("geom_param.taper_ratio").item(),
        "root_chord": prob.get_val("geom_param.root_chord").item(),
        "yles": prob.get_val("geom_param.yles_out").copy(),
        "xles": prob.get_val("geom_param.xles_out").copy(),
        "chords": prob.get_val("geom_param.chords_out").copy(),
        "aincs": prob.get_val("geom_dvs.aincs").copy(),
        "span": prob.get_val("geom_param.span").item(),
        "x_cg": prob.get_val("mass_props.x_cg").item(),
    })

    print(f"CL_max={clm:.2f}  distance={results[-1]['distance']:.1f} m")

colors = cm.viridis(np.linspace(0, 1, len(results)))


plt.plot([r["CL_max"] for r in results], [r["distance"] for r in results], "o-")
plt.xlabel("CL_max")
plt.ylabel("Total ground distance [m]")
plt.grid(True)
plt.savefig("clmax_sweep.png", dpi=150)



# --- (a) all planforms overlaid, colored by CL_max ---

fig, ax = plt.subplots(figsize=(8, 5))
for r, col in zip(results, colors):
    ys, xs = planform_xy(r)
    ax.plot(ys, xs, color=col, label=f"CL_max={r['CL_max']:.2f}")
    ax.plot(0, r["x_cg"], marker="*", ms=10, color=col, mec="k", ls="none")

ys_b, xs_b = planform_xy(baseline)
ax.plot(ys_b, xs_b, "k--", lw=2, label="Baseline")
ax.set_xlabel("y [m]")
ax.set_ylabel("x [m]")
ax.invert_yaxis()            # leading edge at the top
ax.set_aspect("equal")
ax.legend(fontsize=7, ncol=2)
ax.set_title("Optimized planform for each CL_max")
fig.savefig("planforms_overlay.png", dpi=150, bbox_inches="tight")

# --- (b) one panel per CL_max, with key numbers ---
n = len(results)
ncols = 3
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
for ax, r in zip(axes.flat, results):
    ys, xs = planform_xy(r)
    ax.fill(ys, xs, alpha=0.3)
    ax.plot(ys, xs, color="k", lw=1)
    ax.plot(0, r["x_cg"], marker="*", ms=10, color="r", mec="k", ls="none")

    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(
        f"CL_max={r['CL_max']:.2f}  d={r['distance']:.1f} m\n"
        f"sweep={r['sweep']:.2f}  taper={r['taper']:.2f}  c_root={r['root_chord']:.2f}",
        fontsize=8,
    )
for ax in axes.flat[n:]:
    ax.axis("off")
fig.tight_layout()
fig.savefig("planforms_grid.png", dpi=150)

# --- (c) twist distribution for each run ---
fig, ax = plt.subplots(figsize=(7, 4))
for r, col in zip(results, colors):
    ax.plot(r["yles"], r["aincs"], "o-", color=col, label=f"CL_max={r['CL_max']:.2f}")
ax.set_xlabel("y [m]")
ax.set_ylabel("Section incidence [deg]")
ax.grid(True)
ax.legend(fontsize=7, ncol=2)
fig.savefig("twist_sweep.png", dpi=150, bbox_inches="tight")

plt.show()