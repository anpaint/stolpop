"""Optimize the STOL aircraft for several wing airfoils and compare the results.

Usage:
    python scripts/run_airfoil_sweep.py
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stolpop.problem import stolProblem

WING_AIRFOILS = ["naca4412", "naca4415", "naca2410", "naca2412" ]
TAIL_AIRFOIL = "naca0012"
OUT_DIR = ROOT / "scripts" / "results" / "airfoil_sweep"


def extract_results(problem):
    """Pull wing geometry, incidence and sectional cl from an optimized stolProblem."""
    p = problem.prob

    def val(name):
        return np.array(p.get_val(name), dtype=float).ravel()

    result = {
        "y": val("wing_yles"),
        "x_le": val("wing_xles"),
        "chord": val("wing_chords"),
        "ainc": val("aincs"),
    }
    for case in ("cruise", "lowspeed"):
        strips = getattr(p.model, case).ovl.options["ovl"].get_strip_forces()
        result[f"y_{case}"] = np.array(strips["Wing"]["Y LE"], dtype=float).ravel()
        result[f"cl_{case}"] = val(f"{case}.ovl.wing_cl")
    result["cl_max"] = val("lowspeed.stall_wing.cl_max")
    return result


stol_base = SimpleNamespace(
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),
    # Fuselage (Kitfox Series 7 STi specs)
    l_fuselage=6.0,
    Amax_fuselage=(1.0922**2) * np.pi,
    Swet_fuselage=np.pi * 1.0922 * (1.0922 + np.sqrt(6.0**2 + 1.0922**2)),
    wing_height=1.73,
    # Mass
    airplane_mass=530.0, 
    x_cg=-0.25, 
    Nz=5.7, 
    m_fw=73.5, 
    m_dg=600.0, 
    m_en=117.5,
    # Tail volume, engine, ground
    c_HT=0.7,

    thrust=3558, 
    propeller_efficiency=0.75, 
    sfc=0.32,

    mu_roll=0.05,
    mu_brake=0.4,
)

problem_options = SimpleNamespace(
    rho_low=1.225, 
    mu_low=1.81206e-05, 
    T_low=288.15,

    rho_cruise=1.13786, 
    mu_cruise=1.78723e-5, 
    T_cruise=283.197,
    min_range=740e3, 
    min_cruise_static_margin=0.05,
    V_cruise=(30, 200), 

    alpha_low=(-30, 30), 
    c_4_sweep=(-60, 60),
    taper_ratio=(0.1, 1.0), 
    root_chord=(0.1, 2.0),
    b=(0.1, 100),
    aincs=(-10.0, 10.0), 
    wing_x_root=(-6.0, 6.0), 
    tail_x_root=(-6.0, 6.0),
    delta_flap=(-10.0, 45.0), 
    flaphinge_x=(0.40, 0.95),

    elevatorhinge_x=(0.1, 0.75),
    elevator_cruise=(-25.0, 25.0), 
    elevator_low=(-25.0, 25.0),
    tail_c_4_sweep=(-45.0, 45.0), 
    tail_taper_ratio=(0.1, 1.0), 
    tail_b=(0.1, 10.0),
)

solver_options = SimpleNamespace(nf_options={"model_size": "large", "n_crit": 9.0})


def run_case(wing_af):
    print(f"\n===== {wing_af.upper()} =====")
    # Set Options for Wing
    options = copy.deepcopy(stol_base)

    # Set From Current Airfoil
    options.airfoil_wing = asb.Airfoil(wing_af)
    options.airfoil_tail = asb.Airfoil(TAIL_AIRFOIL)
    options.t_c = int(wing_af[-2:]) / 100

    case_dir = OUT_DIR / wing_af
    case_dir.mkdir(parents=True, exist_ok=True)

    problem = stolProblem(copy.deepcopy(problem_options), options, copy.deepcopy(solver_options))
    problem.optimize(optimizer="SLSQP", tolerance=1e-4, tecplot_dir=case_dir / "tecplot_iterations",
                     recorder_file=str(case_dir / "opt_history.sql"))
    problem.save_results(output_directory=case_dir)
    problem.print_summary()
    return problem


def plot_comparison(results):
    fig, (ax_geo, ax_cr, ax_low, ax_inc) = plt.subplots(4, 1, figsize=(10, 16))

    for i, (name, r) in enumerate(results.items()):
        color = f"C{i}"
        y, x_le, chord = (np.asarray(r[k]) for k in ("y", "x_le", "chord"))

        # Closed planform outline, mirrored about the centerline
        y_full = np.concatenate([-y[::-1], y])
        le = np.concatenate([x_le[::-1], x_le])
        te = np.concatenate([(x_le + chord)[::-1], x_le + chord])
        ax_geo.plot(np.append(y_full, [*y_full[::-1], y_full[0]]),
                    np.append(le, [*te[::-1], le[0]]),
                    color=color, label=name.upper())

        ax_cr.plot(r["y_cruise"], r["cl_cruise"], color=color, marker=".", label=name.upper())
        ax_low.plot(r["y_lowspeed"], r["cl_lowspeed"], color=color, marker=".", label=name.upper())
        ax_low.plot(r["y_lowspeed"], r["cl_max"], color=color, linestyle="--",
                    label=f"{name.upper()} $c_{{l,max}}$")
        ax_inc.plot(y, r["ainc"], color=color, marker="o", label=name.upper())

    ax_geo.set(title="Wing planform", ylabel="x [m]")
    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.invert_yaxis()
    ax_cr.set(title="Sectional lift coefficient, cruise", ylabel="$c_l$")
    ax_low.set(title="Sectional lift coefficient, low speed", ylabel="$c_l$")
    ax_inc.set(title="Incidence angle", ylabel="incidence [deg]")
    for ax in (ax_geo, ax_cr, ax_low, ax_inc):
        ax.set_xlabel("y [m]")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "airfoil_comparison.png", dpi=200)
    plt.show()


def main():
    results, failures = {}, {}
    for wing_af in WING_AIRFOILS:
        try:
            results[wing_af] = extract_results(run_case(wing_af))
        except Exception as error:  # keep sweeping if one case fails
            failures[wing_af] = repr(error)
            print(f"{wing_af} failed: {error!r}")

    if results:
        plot_comparison(results)
    if failures:
        print("Failed cases:", failures)


if __name__ == "__main__":
    main()