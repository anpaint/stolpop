import numpy as np
import aerosandbox as asb
import neuralfoil as nf
from optvl import OVLSolver


def stall(
        ovl: OVLSolver,           # OptVL solver isntance to use
        Re_l: float,              # Reynolds Number / length 
        Mach: float,              # Mach number
        airfoil: asb.Airfoil,     # Airfoil AeroSandbox object
        hinge_x: float,           # Flap hinge x/c location [-]
        flap_detent: float = 0,   # flap deployment angle [deg]
        etas_flap: list | tuple | np.array =[0, 1],     # eta (y/(b/2)) locations of flapped sections [-]
        trim: bool = True,        # Trim with elevator toggle
        CL_range: list | tuple | np.array =[0.5, 1.8],  # CL range to check for CLmax
        dCL: float = 0.005,       # CL increment
        alpha_range: list | tuple| np.array = [0,30],   # alpha range to check for clmax [deg]
        dalpha: float =0.1,       # alpha increment [deg]
        neuralfoil_options: dict = None, # NeuralFoil run options
        verbose: bool = False,    # Verbose output toggle
        ):
    """
    Stall detection function using method of critical sections.
    Sweeps total CLs until a sectional cl > clmax.
    """

    if not neuralfoil_options:
        neuralfoil_options = {'model_size':'large', 'n_crit': 9}

    # Printout formatting
    RULE = "#" + "-" * 110
    COLUMNS = [
        ("Step",  "",        5,  "d"),
        ("Alpha", "[deg]",   9,  ".4f"),
        ("CL",    "",        9,  ".5f"),
        ("CD",    "",        10, ".6f"),
        ("CDi",   "",        10, ".6f"),
        ("CDv",   "",        10, ".6f"),
        ("Cm",    "",        10, ".5f"),
        ("Elev",  "[deg]",   9,  ".3f"),
        ("Max CL/Clmax", "(strip)", 14, ".3f"),
    ]
    def _header():
        l1 = "# " + " | ".join(f"{c[0]:^{c[2]}}" for c in COLUMNS) + " |"
        l2 = "# " + " | ".join(f"{c[1]:^{c[2]}}" for c in COLUMNS) + " |"
        return "\n".join([RULE, l1, l2, RULE])
    def _row(values):
        cells = []
        for (_, _, w, fmt), v in zip(COLUMNS, values):
            cells.append(f"{v:>{w}{fmt}}" if np.isfinite(v) else f"{'----':>{w}}")
        return "  " + "   ".join(cells)

    # Sectional clmax function
    def _section_clmax(coords, chords, Re_l, alpha_grid, nf_opts):
        """
        Batched Clmax of one airfoil shape at many chords. Returns array len(chords).
        """

        chords = np.asarray(chords, dtype=float)
        alpha_cases = np.tile(alpha_grid, len(chords))
        Re_cases = np.repeat(Re_l * chords, len(alpha_grid))
        aero = nf.get_aero_from_coordinates(
            coordinates=coords, alpha=alpha_cases, Re=Re_cases,
            model_size=nf_opts["model_size"], n_crit=nf_opts["n_crit"],
        )
        cl = np.asarray(aero["CL"]).reshape(len(chords), len(alpha_grid))

        return cl.max(axis=1)

    # Set Mach number
    ovl.set_parameter("Mach", Mach)

    # Trim if specified
    if trim:
        ovl.set_constraint("elevator", "Cm", 0.00)

    # Set flap detent angle
    ovl.set_control_deflection("flap", flap_detent)

    # Initialize values at stall
    CLmax = np.nan
    clmax_strips = None

    # One initial run just to get the strip geometry
    ovl.set_trim_condition("CL", CL_range[0])
    ovl.execute_run()
    strip0 = ovl.get_strip_forces()["wing"]
    y = np.asarray(strip0["Y LE"])
    b = np.max(y)*2
    eta = np.abs(y) / (b/2)
    chords = strip0["chord"]

    # Get flapped sections
    flapped = (eta >= etas_flap[0]) & (eta <= etas_flap[1]) & (flap_detent != 0.0)

    # Clean and flapped section shapes
    coords_clean = airfoil.coordinates
    airfoil_flap = airfoil.add_control_surface(deflection=flap_detent, hinge_point_x=hinge_x)
    coords_flap = airfoil_flap.coordinates
    
    # Sectional Clmax
    alpha_grid = np.arange(alpha_range[0], alpha_range[1], dalpha)
    clmax_strips = np.full(len(y), np.nan)
    clmax_strips[~flapped] = _section_clmax(coords_clean, chords[~flapped], Re_l, alpha_grid, neuralfoil_options)
    clmax_strips[flapped] = _section_clmax(coords_flap, chords[flapped], Re_l, alpha_grid, neuralfoil_options)

    # Only look at one half of the wing
    look_mask = (y >= 0) & (y <= b/2)

    # Initialize nan's
    CL = 0.0
    alpha = 0.0

    # Increment CL target to find CLmax
    if verbose:
        print(_header())
    for step, cl_target in enumerate(np.arange(CL_range[0], CL_range[1], dCL), start=1):
        
        # Trim and run
        ovl.set_trim_condition("CL", cl_target)
        ovl.execute_run()

        # Get sectional cl's
        cl_strip = np.asarray(ovl.get_strip_forces()["wing"]["CL strip"])
        ratio = np.max(np.where(look_mask, cl_strip / clmax_strips, -np.inf))

        # Check for stalled sections
        stalled = look_mask & (cl_strip > clmax_strips)
        if stalled.any():
            i = np.argmax(stalled)
            eta_stall = y[i] / (b/2)
            alpha_max = alpha 
            CLmax = CL

            if verbose:
                print(RULE)
                print(f"Stall at alpha={alpha_max:.2f}, CL={CLmax:.4f}, eta={eta_stall:.4f}, " f"Cl={cl_strip[i]:.4f} > Clmax={clmax_strips[i]:.4f}")
                print(RULE)
            break

        # Save non-stalled results
        total_forces = ovl.get_total_forces()
        control_data = ovl.get_control_deflections()
        alpha = ovl.get_parameter("alpha")
        delta_e = control_data["elevator"]
        CL = total_forces["CL"]
        CD = total_forces["CD"]
        CDi = total_forces["CDi"]
        CDv = total_forces["CDv"]
        CM =  total_forces["Cm"]
        if verbose:
            print(_row([step, alpha, CL, CD, CDi, CDv, CM, delta_e, ratio]))


    return  CLmax