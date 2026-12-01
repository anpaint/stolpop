import numpy as np
import openmdao.api as om
import os
from optvl import OVLMeshReader, OVLGroup, Differencer

geo_in = "../../geom_files/kf_sti.avl" 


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

# Connect Geom and OptVL to Objective
model.add_subsystem("dist", TotalDistance(thrust = 3558))
model.connect("mass_props.weight",["dist.weight"])
model.connect("mass_props.area"  ,["dist.Sref"])
model.connect("ovlsolver.CL", ["dist.CL"])
model.connect("ovlsolver.CD", ["dist.CD"])
model.connect("ovlsolver.dCL/dalpha", "dist.CL_alpha")
model.connect("ovlsolver.alpha", "dist.alpha")
model.connect("geom_param.span", "dist.span")
model.connect("ovlsolver.e", "dist.e")
model.add_subsystem("differ_aincs", Differencer())
model.connect("geom_dvs.aincs", "differ_aincs.input_vec")
# Connect Range Constraint
model.add_subsystem("range_con", Range())
model.connect("ovlsolver.CL", "range_con.CL")
model.connect("ovlsolver.CD", "range_con.CD")
model.connect("mass_props.weight", "range_calc.weight")


# Design Variables to Modify Planform And Twist
model.add_design_var("geom_param.c/4_sweep"  , lower = 0.0, upper = 1.0 )
model.add_design_var("geom_param.taper_ratio", lower = 0.1, upper = 1.0 )
model.add_design_var("geom_param.root_chord" , lower = 0.5, upper = 4.0 )
model.add_design_var("geom_dvs.aincs",   lower = -15, upper = 15)

# Constraints
model.add_constraint("ovlsolver.Cm", equals = 0.0, scaler = 1e2)
model.add_constraint("ovlsolver.static margin", upper = 0.3, lower = 0.1, scaler = 1e1)

model.add_constraint("ovlsolver.CL", lower = 0.1, scaler = 1)
model.add_constraint("differ_aincs.diff_vec", upper = 0.0, linear = True) # Twist Can Only Decrease
model.add_constraint("range.range")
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
# Quiet the per-iteration printing, otherwise the sweep is unreadable
prob.driver.options["debug_print"] = []
prob.driver.options["disp"] = False

cl_max_values = np.linspace(1.0, 1.8, 9)
results = []

prob.run_model()   # one AVL solve at the initial design variable values

baseline = {
    "yles":   prob.get_val("mesh.Wing:yles").copy(),
    "xles":   prob.get_val("geom_param.xles_out").copy(),
    "chords": prob.get_val("geom_param.chords_out").copy(),
}
os.makedirs("sweep_avl", exist_ok=True)

prob.set_val("dist.CL_Max", clm)
prob.run_driver()   # starts from the previous optimum (warm start)