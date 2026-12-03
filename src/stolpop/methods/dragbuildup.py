import numpy as np
import neuralfoil as nf
import aerosandbox as asb
from methods.section_cd import section_cd


def dragbuildup(
        Re_l: float,
        Mach: float,
        Sref: float,
        b: float,
        strip_wing: dict,
        airfoil_wing: asb.Airfoil,     # Airfoil AeroSandbox object
        flap_detent: float,
        etas_flap: np.array | list | tuple,
        flaphinge_x: float, 
        strip_tail: dict,
        elevatorhinge_x: float,
        airfoil_tail: asb.Airfoil,     # Airfoil AeroSandbox object
        CDi: float,
        Amax_fus: float,
        l_fus: float,
        S_wetfus: float,
        neuralfoil_options: dict,
        alpha_range=(-30, 30), dalpha=0.25, 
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
    eta = b/2
    flapped = (eta >= etas_flap[0]) & (eta <= etas_flap[1]) & (flap_detent != 0.0)

    # Clean and flapped section shapes
    coords_clean = airfoil_wing.coordinates
    airfoil_flap = airfoil_wing.add_control_surface(deflection=flap_detent, hinge_point_x=flaphinge_x)
    coords_flap = airfoil_flap.coordinates

    # NeuralFoil 


    # Compute section drags
    areas_wing = np.asarray(strip_wing['area'])
    wing_area_sum = np.sum(cd_sec*areas_wing)
    CDp_wing = wing_area_sum/Sref


    # -- Tail CDp -- #

    # Compute Reynolds number
    chords_tail = np.asarray(strip_tail['chord'])
    Re_tail = Re_l*chords_tail

    # NeuralFoil 


    # Compute section drags
    areas_tail = np.asarray(strip_tail['area'])
    tail_area_sum = np.sum(cd_sec*areas_tail)
    CDp_tail = tail_area_sum/Sref

    # -- Total CD --
    CDptot = CDp_wing + CDp_tail + CDp_fus # Total parasitic drag
    CD_lp = CDptot*0.10 # 10% Leak and protuberance drag
    CDp_tot = CDptot + CD_lp # Total parasitic drag
    CDtot = CDi + CDp_tot


    return CDtot