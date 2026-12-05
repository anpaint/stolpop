import numpy as np
import neuralfoil as nf
import aerosandbox as asb
from stolpop.old.old_manual_code.methods.section_cd import section_cd


def dragbuildup(
        Re_l: float,
        Mach: float,
        Sref: float,
        strip_wing: dict,
        airfoil_wing: asb.Airfoil,     # Airfoil AeroSandbox object
        delta_flap: float,
        flaphinge_x: float, 
        strip_tail: dict,
        delta_elevator: float, 
        elevatorhinge_x: float,
        airfoil_tail: asb.Airfoil,     # Airfoil AeroSandbox object
        CDi: float,
        Amax_fus: float,
        l_fus: float,
        S_wetfus: float,
        neuralfoil_options: dict,
        alpha_range=(-30, 30), dalpha=0.25, 
        etas_flap: np.ndarray | list | tuple=[0,1],
        ):
    """
    Drag build-up function
    """

    # Initialize NeuralFoil options if not provided
    if not neuralfoil_options:
        neuralfoil_options = {'model_size':'large', 'n_crit': 9}
    alpha_grid = np.arange(alpha_range[0], alpha_range[1], dalpha)

    # -- Fuselage CDp -- #

    # Compute Re
    Re_fus = Re_l*l_fus

    # Compute CDp
    fineness_f = l_fus/(np.sqrt((4*np.pi)*Amax_fus)) # Fineness ratio
    Cff = 0.455/((np.log10(Re_fus)**2.58)*((1+0.144*Mach)**0.65)) # Flat plate skin-friction coefficient for fuselage
    FFf = 0.9 + 5/(fineness_f**1.5) + fineness_f/400 # Form factor for fuselage
    Qf = 1.0 # Interference factor for fuselage
    CDp_fus = (1/Sref)*(Cff*FFf*Qf*S_wetfus)


    # -- Wing CDp -- #

    # Compute Reynolds number
    chords_wing = np.asarray(strip_wing['chord'])
    Re_wing = Re_l*chords_wing

    # Get flapped sections
    y = np.asarray(strip_wing["Y LE"])
    eta = np.abs(y)/y.max()
    flapped = (eta >= etas_flap[0]) & (eta <= etas_flap[1]) & (delta_flap != 0.0)

    # Clean and flapped section shapes
    airfoil_flap = airfoil_wing.add_control_surface(deflection=delta_flap, hinge_point_x=flaphinge_x)

    # Wing Cls
    cls_wing = strip_wing['CL strip']

    # NeuralFoil 
    cds_wing = section_cd(shapes=[(airfoil_wing, ~flapped), (airfoil_flap, flapped)], Re_l=Re_l, chords=chords_wing, cls=cls_wing, 
                        alpha_grid=alpha_grid, neuralfoil_options=neuralfoil_options)

    # Compute section drags
    areas_wing = np.asarray(strip_wing['area'])
    wing_area_sum = np.sum(cds_wing*areas_wing)
    CDp_wing = wing_area_sum/Sref


    # -- Tail CDp -- #

    # Compute Reynolds number
    chords_tail = np.asarray(strip_tail['chord'])
    Re_tail = Re_l*chords_tail

    # Clean and flapped section shapes
    airfoil_elevator = airfoil_tail.add_control_surface(deflection=delta_elevator, hinge_point_x=elevatorhinge_x)

    # Tail Cls
    cls_tail = strip_tail['CL strip']

    # NeuralFoil 
    cds_tail = section_cd(shapes=[(airfoil_elevator, np.ones(len(chords_tail), dtype=bool))], Re_l=Re_l, chords=chords_tail, cls=cls_tail, 
                        alpha_grid=alpha_grid, neuralfoil_options=neuralfoil_options)

    # Compute section drags
    areas_tail = np.asarray(strip_tail['area'])
    tail_area_sum = np.sum(cds_tail*areas_tail)
    CDp_tail = tail_area_sum/Sref

    # -- Total CD -- #
    CDptot = CDp_wing + CDp_tail + CDp_fus # Total parasitic drag
    CD_lp = CDptot*0.10 # 10% Leak and protuberance drag
    CDp_tot = CDptot + CD_lp # Total parasitic drag
    CDtot = CDi + CDp_tot


    return CDtot