import numpy as np
from optvl import OVLSolver
import neuralfoil as nf

def stall(ovl,
          v, mu, rho, flap_detent, etas_flap,
          CL_range=[0.5, 1.8], dCL=0.005, trim=True,
          verbose=False
          ):


    # Set Mach number
    ovl.set_parameter("Mach", 0.1)

    # Trim if specified
    if trim:
        ovl.set_constraint("elevator", "Cm", 0.00)

    # Set flap detent angle
    ovl.set_control_deflection("flap", flap_detent)

    # Initialize values at stall
    eta_stall = np.nan
    CLmax = np.nan
    alpha_max = np.nan
    CM_atmax = np.nan
    CDi_atmax = np.nan
    CDv_atmax = np.nan
    elevator_deflection_atmax = np.nan

    clmax_strips = None
    half = None 

    for cl_target in np.arange(CL_range[0], CL_range[1], dCL):
        ovl.set_trim_condition("CL", cl_target)
        ovl.execute_run()

        run_data = ovl.get_total_forces()
        strip = ovl.get_strip_forces()["wing"]
        control_data = ovl.get_control_deflections()
        alpha = ovl.get_parameter("alpha")

        if clmax_strips is None:
            clmax_strips = strip_clmax(strip, coords_clean, coords_flap, etas_flap,
                                       b, v, rho, mu, alpha_grid, model_size, n_crit)
            y = np.asarray(strip["Y LE"])
            half = (y >= max(etas_look[0] * b / 2, 0.0)) & (y <= etas_look[1] * b / 2)

        CLmax = run_data["CL"]
        CM_atmax = run_data["Cm"]
        CDi_atmax = run_data["CDi"]
        CDv_atmax = run_data["CDv"]
        elevator_deflection_atmax = control_data["elevator"]
        alpha_max = alpha

        cl_strip = np.asarray(strip["CL strip"])
        stalled = half & (cl_strip > clmax_strips)
        if stalled.any():
            # first stalled strip, same as your original break order
            i = np.argmax(stalled)
            y_i = strip["Y LE"][i]
            eta_stall = y_i / (b / 2)
            print(f"Stall at alpha={alpha:.2f}, eta={eta_stall:.4f}, "
                  f"CL={cl_strip[i]:.4f} > Clmax={clmax_strips[i]:.4f}")
            break

    return  CLmax, alpha_max, eta_stall, CM_atmax, CDi_atmax, CDv_atmax, elevator_deflection_atmax