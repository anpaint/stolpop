"""
Sectional lift coefficient c_l and lift distribution c_l*c over the full span (eta = y/(b/2) of each surface) of
the wing (solid) and horizontal tail (dashed), cruise and lowspeed on the same
axes. Top subplot: c_l; bottom subplot: c_l*c. The half-span strips from OptVL
are mirrored about the plane of symmetry.

The design is read from <results folder>/design.json (written by save_results)
and the model is run once at it, with the options below (copied from run.py).

Usage:
    python scripts/plot_lift_distribution.py                  (scripts/run_results)
    python scripts/plot_lift_distribution.py path/to/results  (another results folder)

Writes <results folder>/lift_distribution.png
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import aerosandbox as asb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repo root (one level above scripts/)
sys.path.insert(0, str(ROOT / "src"))

from stolpop.problem import stolProblem


# ---------------------------------------------------------------------- #
# Options (same as run.py)
# ---------------------------------------------------------------------- #
wing_af_str     = "naca2412"
elevator_af_str = "naca0012"

stol_options = SimpleNamespace(
    # Geometry file
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),

    # Airfoils
    airfoil_wing=asb.Airfoil(wing_af_str),
    airfoil_tail=asb.Airfoil(elevator_af_str),
    t_c=float("0." + wing_af_str[-2:]),  # last 2 digits of the airfoil name

    # Drag at cruise fudge-factor
    CD_fudge=0.05,
    S_fudge=13.75,

    # Fuselage (Kitfox Series 7 STi specs)
    l_fuselage=6.0,    # [m]
    Amax_fuselage=((1.0922/2)**2)*np.pi,  # [m^2]
    Swet_fuselage=np.pi*(1.0922/2)*((1.0922/2)+np.sqrt(6.0**2 + (1.0922/2)**2)),  # cone [m^2]
    wing_height=1.73,  # [m]

    # Mass
    airplane_mass=530.0,  # [kg]
    x_cg=0.0,             # [m]
    Nz=5.7,               # ultimate load factor
    m_fw=73.5,            # fuel mass in wing [kg]
    m_dg=600.0,           # flight design gross mass [kg]
    m_en=117.5,           # engine mass [kg]

    # Horizontal stabilizer volume coefficient
    c_HT=0.7,

    # Engine
    thrust=2800,          # [N]
    propeller_efficiency=0.75,
    sfc=0.4 * 1.689659e-7,

    # Ground
    mu_roll=0.05,
    mu_brake=0.4,
)

problem_options = SimpleNamespace(
    # Flight conditions
    rho_low=1.225,        # [kg/m**3]
    mu_low=1.81206e-05,
    T_low=288.15,         # [K]
    rho_cruise=1.13786,   # [kg/m**3]
    mu_cruise=1.78723e-5,
    T_cruise=283.197,     # [K]

    # Modifiable constraints
    V_cruise=47.0,        # [m/s] cruise speed (setting)
    min_range=700e3,      # [m]
    min_cruise_static_margin=0.05,
    min_lowspeed_static_margin=0.05,
    min_wing_loading=47,  # kg/m**2
    max_AR=10,
    max_AR_tail=8,
    max_lsa_weight=5870,  # [N]
    max_length=6.0,       # [m] wing root LE to tail TE

    # Design variable bounds
    alpha_cruise=(-10.0, 15.0),  # [deg]
    alpha_low=(-60.0, 60.0),
    c_4_sweep=(0, 60),
    taper_ratio=(0.1, 1.0),
    root_chord=(0.1, 2.0),
    b=(1.0, 100),
    aincs=(-10.0, 10.0),
    wing_x_root=(-6.0, 6.0),
    tail_x_root=(-6.0, 6.0),
    delta_flap=(-10.0, 40.0),
    flaphinge_x=(0.6, 0.75),

    elevatorhinge_x=(0.6, 0.75),
    elevator_cruise=(-25.0, 25.0),
    elevator_low=(-25.0, 25.0),
    tail_c_4_sweep=(0, 45.0),
    tail_taper_ratio=(0.3, 1.0),
    tail_b=(0.3, 100),
)

solver_options = SimpleNamespace(
    nf_options={"model_size": "large", "n_crit": 9.0},
)


# ---------------------------------------------------------------------- #
# Run the model at the saved design
# ---------------------------------------------------------------------- #
def run_saved_design(results_dir, problem_opts=None, stol_opts=None, solver_opts=None):
    """Run the model once at results_dir/design.json. The options default to the ones above
    (run.py); other scripts (e.g. run_airfoil_sweep.py) pass their own."""
    with open(Path(results_dir) / "design.json") as fid:
        design = json.load(fid)["design_vars"]

    problem = stolProblem(problem_opts or problem_options, stol_opts or stol_options,
                          solver_opts or solver_options)
    prob = problem.setup()
    # final_setup BEFORE set_val, otherwise some inputs are put back to their defaults
    prob.final_setup()
    model_dvs = prob.model.get_design_vars(use_prom_ivc=True)
    for name, value in design.items():
        if name in model_dvs:
            prob.set_val(name, np.array(value))
        else:
            print(f"  (skipping {name}: not a design variable of the current model)")
    prob.run_model()
    problem.print_summary()
    return prob


def full_span(prob, condition, surf_name, surf, span_name):
    """Strip eta = y/(b/2), c_l and c_l*c of one surface, mirrored to the full span (sorted by eta)."""
    strips = getattr(prob.model, condition).ovl.options["ovl"].get_strip_forces()
    semi_span = 0.5 * float(np.ravel(prob.get_val(span_name, units="m"))[0])
    y = np.ravel(strips[surf_name]["Y LE"]) / semi_span
    cl = np.ravel(prob.get_val(f"{condition}.ovl.{surf}_cl"))
    chord = np.ravel(prob.get_val(f"{condition}.ovl.{surf}_chord"))

    order = np.argsort(y)
    y, cl, chord = y[order], cl[order], chord[order]
    y_full = np.concatenate([-y[::-1], y])
    cl_full = np.concatenate([cl[::-1], cl])
    clc_full = np.concatenate([(cl * chord)[::-1], cl * chord])
    return y_full, cl_full, clc_full


# ---------------------------------------------------------------------- #
# Plot
# ---------------------------------------------------------------------- #
def plot_lift_distribution(prob, filename, title=None):
    conditions = (("cruise", "Cruise", "cornflowerblue"),
                  ("lowspeed", "Lowspeed", "coral"))
    surfaces = (("Wing", "wing", "span", "-", "Wing"),
                ("Tail", "tail", "tail_b", "--", "Horizontal Stabilizer"))

    # Columns: conditions; rows: c_l (top), c_l*c (bottom)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col, (condition, cond_label, color) in enumerate(conditions):
        ax_cl, ax_clc = axes[0, col], axes[1, col]
        for surf_name, surf, span_name, style, surf_label in surfaces:
            eta, cl, clc = full_span(prob, condition, surf_name, surf, span_name)
            ax_cl.plot(eta, cl, style, color=color, label=surf_label)
            ax_clc.plot(eta, clc, style, color=color, label=surf_label)

            # Elliptic loading with the same lift: c_l*c = 2 L' / (pi b/2) sqrt(1 - eta^2),
            # L' = integral of c_l*c dy = (b/2) * integral of c_l*c d(eta)
            semi_span = 0.5 * float(np.ravel(prob.get_val(span_name, units="m"))[0])
            lift = semi_span * np.trapezoid(clc, eta)
            eta_e = np.linspace(-1.0, 1.0, 201)
            ax_clc.plot(eta_e, 2.0 * lift / (np.pi * semi_span) * np.sqrt(1.0 - eta_e**2), ":",
                        color="0.5", lw=1.2, label="Elliptic" if surf == "tail" else None)

        ax_cl.set_title(f"{cond_label}: Sectional Lift Coefficient")
        ax_clc.set_title(f"{cond_label}: Lift Distribution")
        ax_clc.set_xlabel(r"$\eta$")
        ax_cl.legend()
        ax_clc.legend()

    for ax in axes.flat:
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_xlim(-1.0, 1.0)
    axes[0, 0].set_ylabel(r"$c_l$")
    axes[1, 0].set_ylabel(r"$c_l \, c$ [m]")
    if title:
        fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    print(f"Saved {filename}")


if __name__ == "__main__":
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "scripts" / "run_results"
    prob = run_saved_design(results_dir)
    plot_lift_distribution(prob, results_dir / "lift_distribution.png")
