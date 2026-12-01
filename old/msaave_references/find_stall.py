import numpy as np
from optvl import OVLSolver

def find_stall(configuration_file, mass_file, 
               clmax_function, etas_look, etas_flap, b, cf_c,
               v, mu, rho,
               CL_range=[0.5, 1.8], dCL=0.005,trim=True, flap_detent=0.0,
               ovl=None):


    # Initialize solver
    if ovl is None:
        ovl = OVLSolver(geo_file=configuration_file, mass_file=mass_file, debug=False)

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
    stall_flag = False

    # Perform CL sweep
    print("----------------- CL sweep ----------------")
    print("   Alpha        CL           CD          CDff          CDv          CM")
    for cl in np.arange(CL_range[0], CL_range[1], dCL):

        # Set trim condition
        ovl.set_trim_condition("CL", cl)

        # Exectue
        ovl.execute_run()

        # Get data
        run_data = ovl.get_total_forces()
        strip_data = ovl.get_strip_forces()
        control_data = ovl.get_control_deflections()
        alpha = ovl.get_parameter("alpha")
        print(f' {alpha:10.5f}   {run_data["CL"]:10.5f}   {run_data["CD"]:10.5f}   {run_data["CDi"]:10.5f}   {run_data["CDv"]:10.5f}   {run_data["Cm"]:10.5f}')

        # Set values
        CLmax = run_data['CL']
        CM_atmax = run_data['Cm']
        CDi_atmax = run_data['CDi']
        CDv_atmax = run_data['CDv']
        elevator_deflection_atmax = control_data['elevator']
        alpha_max = alpha

        # Search planform for stalled section
        for i in range(len(strip_data["wing"]["Y LE"])):

            # Obtain section values
            y  = strip_data["wing"]["Y LE"][i]
            cl = strip_data["wing"]["CL strip"][i]
            chord = strip_data["wing"]["chord"][i]

            # Only search y > 0
            if y < 0:
                continue

            flap_deploy_angle = 0.0
            # Find clmax of section
            if (y > etas_flap[0]*(b/2)) and (y < etas_flap[1]*(b/2)):
                flap_deploy_angle = flap_detent
            else:
                flap_deploy_angle = 0.0

            clmax = clmax_function(chord=chord,v=v,rho=rho,mu=mu,cfc=cf_c,flap_detent=flap_deploy_angle)

            # Check cl at section for clmax
            if (y >= etas_look[0]*(b/2)) and (y <= etas_look[1]*(b/2))  and cl > clmax:
                print(f"Stall triggered at alpha={alpha:.2f}, strip y={y:.4f}, eta={y/(b/2):.4f}, flap detent={flap_deploy_angle:.1f} CL={cl:.4f} > Clmax={clmax:.4f}")
                eta_stall = y/(b/2)
                stall_flag = True
                break

        if stall_flag:
            break

    del ovl

    return  CLmax, alpha_max, eta_stall, CM_atmax, CDi_atmax, CDv_atmax, elevator_deflection_atmax