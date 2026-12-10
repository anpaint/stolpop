import sys
from pathlib import Path
from types import SimpleNamespace
import aerosandbox as asb
import numpy as np

# Import stolpop
ROOT = Path(__file__).resolve().parents[1]  # repo root (one level above scripts/)
sys.path.insert(0, str(ROOT / "src"))

from stolpop.problem import stolProblem
from stolpop.utilities.plotting import plot_convergence

# NOTE: Going to try NACA 4412, 4415 and 2412 AF's to See Differences
# STOL airplane options
wing_af_str     = "naca2412" 
elevator_af_str = "naca0012"

stol_options = SimpleNamespace(
    # Geometry file
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),

    # Airfoils
    airfoil_wing=asb.Airfoil(wing_af_str),
    airfoil_tail=asb.Airfoil(elevator_af_str),
    t_c = float("0." + wing_af_str[-2:] ), # Read the last 2 digits from airfoil to get t_c

    # Drag at cruise fudge-factor
    CD_fudge=0.05,
    S_fudge=13.75,

    # Fuselage (Kitfox Series 7 STi specs)
    l_fuselage=6.0,    # [m]
    Amax_fuselage=((1.0922/2)**2)*np.pi, # [m^2]
    Swet_fuselage=np.pi*(1.0922/2)*((1.0922/2)+np.sqrt(6.0**2 + (1.0922/2)**2)), # assume like a cone [m^2]
    wing_height=1.73,  # [m]

    # Mass
    airplane_mass = 530.0, # [kg],
    x_cg=0.0,            # [m]
    Nz=5.7, # Ultimate load factor
    m_fw=73.5, # Mass of fuel in wing [kg]
    m_dg=600.0, # Flight design gross mass [kg] Max Light Sport Aircraft is 600 kg
    m_en=117.5, # Engine mass [kg]
        
    # Horizontal stabilizer volume coefficient
    c_HT=0.7,

    # Engine
    thrust = 2800,# [N] 3558.0 is an estimated max thrust value from continental
    propeller_efficiency=0.75,
    sfc=0.4 * 1.689659e-7, # NOTE: Keep 1e-7 value for sfc

    # Ground
    mu_roll=0.05,
    mu_brake=0.4,

    )




# NOTE : USE OPTIONS BELOW FOR CONSTRAINED STEP 2 CASE
problem_options = SimpleNamespace(
    # Flight conditions
    rho_low=1.225,        # [kg/m**3]
    mu_low=1.81206e-05,   # []
    T_low=288.15,         # [K]
    rho_cruise=1.13786,   # [kg/m**3]
    mu_cruise=1.78723e-5, # []
    T_cruise=283.197,     # [K]

    # Modifiable constraints
    V_cruise = 47.0,         # [m/s] cruise speed (setting)
    min_range = 700e3,      # [m]
    min_cruise_static_margin=0.05,
    min_lowspeed_static_margin=0.05,
    min_wing_loading = 47, # kg/m**2
    max_AR = 10,     
    max_AR_tail = 8, 
    max_lsa_weight = 5870, #[N]


    max_length=6.0,       # [m] wing root LE to tail TE

    # Design variable bounds
    alpha_cruise=(-10.0, 15.0), # [deg]
    alpha_low=(-60.0, 60.0),
    c_4_sweep=(0,60),
    taper_ratio=(0.1,1.0),
    root_chord=(0.1, 2.0),
    b=(1.0, 100),
    aincs=(-10.0,10.0),
    wing_x_root=(-6.0,6.0),
    tail_x_root=(-6.0,6.0),
    delta_flap=(-10.0,40.0),
    flaphinge_x=(0.6,0.75),

    elevatorhinge_x=(0.6,0.75),
    elevator_cruise=(-25.0,25.0),
    elevator_low=(-25.0,25.0),
    tail_c_4_sweep=(0,45.0),
    tail_taper_ratio=(0.3,1.0),
    tail_b=(0.3,100),
)


# Solver options
solver_options = SimpleNamespace(
    nf_options={"model_size": "large", "n_crit": 9.0},
    )


# Initialize problem
problem = stolProblem(problem_options, stol_options, solver_options)

# Optimize
# problem.analyze()


problem.optimize(optimizer="SLSQP", tolerance=1e-4, tecplot_dir=ROOT / "scripts" / "run_results" / "run_tecplot_iterations")

# Save results
problem.save_results(output_directory=ROOT / "scripts" / "run_results")

# Print
problem.print_summary()

# Plot convergence history
plot_convergence("run_out/opt_history.sql", "convergence.pdf")

