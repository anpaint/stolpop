"""
Sweep the minimum-range constraint and plot the optimized objective (takeoff +
landing distance) against the required range.

Every case is an independent SLSQP optimization from the baseline geometry, with
the options below (copied from run.py) and only problem_options.min_range changed.
Each case is saved to scripts/results/range_sweep/range_<km>km/ (design.json, the
usual plots, obj_cons.json), and a summary of all cases to
scripts/results/range_sweep/range_sweep.json, which is rewritten after every case,
so a sweep stopped part way still keeps the finished cases.

The plot marks each optimum as
    filled circle : converged and feasible (max constraint violation < FEAS_TOL)
    open circle   : the driver did not report success, or a constraint is violated
and also shows the range actually achieved (equal to the requirement where the
range constraint is active).

Usage:
    python scripts/run_range_sweep.py                       (default ranges below)
    python scripts/run_range_sweep.py 300 500 700 900       (ranges in km)
    python scripts/run_range_sweep.py --plot                (only re-plot range_sweep.json)
"""

import copy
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

OUT_DIR = ROOT / "scripts" / "results" / "range_sweep"
SUMMARY_FILE = OUT_DIR / "range_sweep.json"
# DEFAULT_RANGES_KM = [300, 400, 500, 600, 700, 800, 900, 1000]
DEFAULT_RANGES_KM = [650, 700, 740]

FEAS_TOL = 1e-3  # max scaled constraint violation counted as feasible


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

    # Modifiable constraints (min_range is overwritten by the sweep)
    V_cruise=47.0,        # [m/s] cruise speed (setting)
    min_range=500e3,      # [m]
    min_cruise_static_margin=0.05,
    min_lowspeed_static_margin=0.05,
    max_length=6.0,       # [m] wing root LE to tail TE
    max_AR = 10,     
    max_AR_tail = 8, 
    max_lsa_weight = 5870, #[N]

    # Design variable bounds
    alpha_cruise=(-10.0, 15.0),  # [deg]
    alpha_low=(-30, 30),
    c_4_sweep=(0, 60),
    taper_ratio=(0.1, 1.0),
    root_chord=(0.1, 3.0),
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
    tail_b=(0.3, 100.0),
)

solver_options = SimpleNamespace(
    nf_options={"model_size": "large", "n_crit": 9.0},
)


# ---------------------------------------------------------------------- #
# One optimization
# ---------------------------------------------------------------------- #
def max_constraint_violation(prob):
    """Largest violation of any constraint, in the driver's scaled units."""
    info = prob.list_driver_vars(driver_scaling=True, out_stream=None,
                                 cons_opts=["lower", "upper", "equals"])
    worst = 0.0
    for _, meta in info["constraints"]:
        val = np.ravel(meta["val"])
        if meta.get("equals") is not None:
            worst = max(worst, np.max(np.abs(val - np.ravel(meta["equals"]))))
            continue
        lower, upper = meta.get("lower"), meta.get("upper")
        if lower is not None and np.all(np.abs(lower) < 1e29):
            worst = max(worst, np.max(np.ravel(lower) - val))
        if upper is not None and np.all(np.abs(upper) < 1e29):
            worst = max(worst, np.max(val - np.ravel(upper)))
    return float(worst)


def run_case(min_range_km):
    print(f"\n{'=' * 70}\n  min_range = {min_range_km:g} km\n{'=' * 70}")
    case_dir = OUT_DIR / f"range_{min_range_km:g}km"
    case_dir.mkdir(parents=True, exist_ok=True)

    options = copy.deepcopy(problem_options)
    options.min_range = min_range_km * 1e3

    problem = stolProblem(options, copy.deepcopy(stol_options), copy.deepcopy(solver_options))
    prob = problem.optimize(optimizer="SLSQP", tolerance=1e-4,
                            recorder_file=str(case_dir / "opt_history.sql"))

    # optimize() catches an AnalysisError; then the driver has no scipy result
    scipy_result = getattr(prob.driver, "_scipy_optimize_result", None)
    success = bool(getattr(scipy_result, "success", False))
    message = str(getattr(scipy_result, "message", "analysis failure / no result"))

    val = lambda name: float(np.atleast_1d(prob.get_val(name))[0])
    result = {
        "min_range_km": min_range_km,
        "total_distance": val("total_distance"),
        "range_km": val("range") / 1e3,
        "LD": val("LD"),
        "weight": val("weight"),
        "area": val("area"),
        "span": val("span"),
        "success": success,
        "message": message,
        "max_violation": max_constraint_violation(prob),
    }
    result["feasible"] = bool(np.isfinite(result["total_distance"]) and result["max_violation"] < FEAS_TOL)

    try:
        problem.save_results(output_directory=case_dir)
    except Exception as err:  # plots of a broken design should not stop the sweep
        print(f"  (save_results failed: {err!r})")
    problem.print_summary()
    print(f"  success = {success} ({message}), max violation = {result['max_violation']:.2e}")
    return result


# ---------------------------------------------------------------------- #
# Plot
# ---------------------------------------------------------------------- #
def plot_sweep(results):
    results = sorted(results, key=lambda r: r["min_range_km"])
    req = np.array([r["min_range_km"] for r in results])
    obj = np.array([r["total_distance"] for r in results])
    achieved = np.array([r["range_km"] for r in results])
    good = np.array([r["success"] and r["feasible"] for r in results])

    fig, (ax_obj, ax_rng) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    # fig.suptitle(f"Range sweep: V_cruise = {problem_options.V_cruise:g} m/s, "
    #              f"CD_fudge*S_fudge = {stol_options.CD_fudge * stol_options.S_fudge:.3g} m$^2$")

    ax_obj.plot(req[good], obj[good], "-", color="cornflowerblue", lw=1.5)
    ax_obj.plot(req[good], obj[good], "o", color="cornflowerblue", ms=7, label="converged, feasible")
    ax_obj.plot(req[~good], obj[~good], "o", mfc="none", mec="coral", ms=7,
                label="not converged or infeasible")
    ax_obj.set(ylabel="$s_{Takeoff} + s_{Landing}$ [m]",
               title="Optimized Objective vs Minimum Range Constraint")
    ax_obj.legend(fontsize=9)

    lim = [min(req.min(), np.nanmin(achieved)), max(req.max(), np.nanmax(achieved))]
    ax_rng.plot(lim, lim, "k--", lw=0.8, label="achieved = required (constraint active)")
    ax_rng.plot(req[good], achieved[good], "o", color="tab:blue", ms=7)
    ax_rng.plot(req[~good], achieved[~good], "o", mfc="none", mec="tab:red", ms=7)
    ax_rng.set(xlabel="Minimum Range Constraint [km]", ylabel="Achieved Range [km]",
               title="Range of the Optimized Design")
    ax_rng.legend(fontsize=9)

    fig.tight_layout()
    png = OUT_DIR / "objective_vs_range.pdf"
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print(f"Saved {png}")


def print_table(results):
    print(f"\n{'min_range [km]':>15} {'range [km]':>11} {'total dist [m]':>15} {'L/D':>7} "
          f"{'S [m2]':>8} {'b [m]':>7} {'max viol':>9}  success")
    for r in sorted(results, key=lambda r: r["min_range_km"]):
        print(f"{r['min_range_km']:15g} {r['range_km']:11.1f} {r['total_distance']:15.2f} {r['LD']:7.2f} "
              f"{r['area']:8.3f} {r['span']:7.3f} {r['max_violation']:9.1e}  {r['success']}")


# ---------------------------------------------------------------------- #
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]

    if args == ["--plot"]:
        with open(SUMMARY_FILE) as fid:
            results = json.load(fid)
        print_table(results)
        plot_sweep(results)
        return

    ranges_km = [float(a) for a in args] if args else DEFAULT_RANGES_KM
    results = []
    for min_range_km in ranges_km:
        try:
            results.append(run_case(min_range_km))
        except Exception as err:  # keep sweeping if one case breaks
            print(f"  min_range = {min_range_km:g} km failed: {err!r}")
            continue
        with open(SUMMARY_FILE, "w") as fid:
            json.dump(results, fid, indent=2)

    if results:
        print_table(results)
        plot_sweep(results)
    else:
        print("No case finished.")


if __name__ == "__main__":
    main()
