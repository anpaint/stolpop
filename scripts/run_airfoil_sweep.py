"""Optimize the STOL aircraft for several wing airfoils and compare the results.

Usage:
    python scripts/run_airfoil_sweep.py
"""
import copy
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stolpop.problem import stolProblem

WING_AIRFOILS = ["naca4412", "naca4410"]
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
        "tail_y": val("tail_yles"),
        "tail_x_le": val("tail_xles"),
        "tail_chord": val("tail_chords"),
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
    Amax_fuselage=((1.0922/2)**2) * np.pi,
    Swet_fuselage=np.pi * 1.0922/2 * (1.0922 + np.sqrt(6.0**2 + (1.0922/2)**2)),
    wing_height=1.73,

    # Drag Adjustment Factors
    CD_fudge=0.05,
    S_fudge=13.75,
    
    # Mass
    airplane_mass=530.0, 
    x_cg=0.0, 
    Nz=5.7, 
    m_fw=73.5, 
    m_dg=600.0, 
    m_en=117.5,
    # Tail volume, engine, ground
    c_HT=0.7,

    thrust=3558, 
    propeller_efficiency=0.75, 
    sfc= 0.32 * 1.689659e-7, # [kg/(W-s)]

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
    V_cruise=60.0,         # [m/s] cruise speed (setting)
    min_range=740e3, 
    min_cruise_static_margin=0.05,
    min_lowspeed_static_margin=0.05,
    min_wing_loading = 48, # kg/m**2
    max_length=6.0,       # [m] wing root LE to tail TE

    alpha_cruise=(-10.0, 15.0), # [deg]
    alpha_low=(-30, 30), 
    c_4_sweep=(0.0, 60),
    taper_ratio=(0.1, 1.0), 
    root_chord=(0.3, 2.0),
    b=(3.0, 100.0),
    aincs=(-10.0, 10.0), 
    wing_x_root=(-6.0, 6.0), 
    tail_x_root=(-6.0, 6.0),
    delta_flap=(-10.0, 45.0), 
    flaphinge_x=(0.6, 0.75),

    elevatorhinge_x=(0.1, 0.75),
    elevator_cruise=(-25.0, 25.0), 
    elevator_low=(-25.0, 25.0),
    tail_c_4_sweep=(0.0, 45.0), 
    tail_taper_ratio=(0.2, 1.0), 
    tail_b=(0.2, 5.0),
)

solver_options = SimpleNamespace(nf_options={"model_size": "large", "n_crit": 9.0})


def save_objective_and_constraints(prob, path):
    """Save the unscaled objective and constraint values, with their bounds, to a JSON file."""
    info = prob.list_driver_vars(driver_scaling=False, out_stream=None,
                                 cons_opts=["lower", "upper", "equals"])
    data = {}
    for group in ("objectives", "constraints"):
        data[group] = {}
        for name, meta in info[group]:
            entry = {"value": np.ravel(meta["val"]).tolist()}
            for bound in ("lower", "upper", "equals"):
                limit = meta.get(bound)
                # OpenMDAO marks a missing bound with a huge number
                if limit is not None and np.all(np.abs(limit) < 1e29):
                    entry[bound] = np.ravel(limit).tolist()
            data[group][name] = entry
    with open(path, "w") as fid:
        json.dump(data, fid, indent=2)


def print_objective_and_constraints(path):
    with open(path) as fid:
        data = json.load(fid)

    def fmt(values):
        return ", ".join(f"{v:.5g}" for v in values)

    for group, entries in data.items():
        print(f"\n{group.upper()}")
        for name, entry in entries.items():
            bounds = "  ".join(f"{k}=[{fmt(entry[k])}]" for k in ("lower", "upper", "equals") if k in entry)
            print(f"  {name:<35} [{fmt(entry['value'])}]  {bounds}")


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
    save_objective_and_constraints(problem.prob, case_dir / "obj_cons.json")
    print_objective_and_constraints(case_dir / "obj_cons.json")
    return problem


def planform_outline(y, x_le, chord):
    """Closed (y, x) outline of a symmetric surface, mirrored about the centerline."""
    y_full = np.concatenate([-y[::-1], y])
    le = np.concatenate([x_le[::-1], x_le])
    te = le + np.concatenate([chord[::-1], chord])
    return (np.concatenate([y_full, y_full[::-1], y_full[:1]]),
            np.concatenate([le, te[::-1], le[:1]]))


def make_table(names):
    """Print every design variable and output from each run and save them as a CSV."""
    columns = {}
    for name in names:
        with open(OUT_DIR / name / "design.json") as fid:
            data = json.load(fid)
        column = {}
        for group in ("design_vars", "outputs"):
            for key, values in data[group].items():
                for i, value in enumerate(values):
                    label = key if len(values) == 1 else f"{key}[{i}]"
                    column[label] = value
        with open(OUT_DIR / name / "obj_cons.json") as fid:
            data = json.load(fid)
        for group, prefix in (("objectives", "obj"), ("constraints", "con")):
            for key, entry in data[group].items():
                values = entry["value"]
                for i, value in enumerate(values):
                    label = f"{prefix}: {key}" if len(values) == 1 else f"{prefix}: {key}[{i}]"
                    column[label] = value
        columns[name] = column

    labels = list(dict.fromkeys(label for column in columns.values() for label in column))
    rows = [["quantity"] + [name.upper() for name in columns]]
    rows += [[label] + [columns[name].get(label, "") for name in columns] for label in labels]

    with open(OUT_DIR / "comparison_table.csv", "w", newline="") as fid:
        csv.writer(fid).writerows(rows)

    width = max(len(row[0]) for row in rows) + 2
    print()
    for row in rows:
        cells = [f"{v:>14.5g}" if isinstance(v, float) else f"{v:>14}" for v in row[1:]]
        print(f"{row[0]:<{width}}" + "".join(cells))
    print(f"\nSaved table to {OUT_DIR / 'comparison_table.csv'}")


def plot_comparison(results):
    fig, (ax_geo, ax_cr, ax_low, ax_inc) = plt.subplots(4, 1, figsize=(10, 16))

    for i, (name, r) in enumerate(results.items()):
        color = f"C{i}"
        y = r["y"]
        ax_geo.plot(*planform_outline(y, r["x_le"], r["chord"]), color=color, label=name.upper())
        ax_geo.plot(*planform_outline(r["tail_y"], r["tail_x_le"], r["tail_chord"]), color=color)

        ax_cr.plot(r["y_cruise"], r["cl_cruise"], color=color, marker=".", label=name.upper())
        ax_low.plot(r["y_lowspeed"], r["cl_lowspeed"], color=color, marker=".", label=name.upper())
        ax_low.plot(r["y_lowspeed"], r["cl_max"], color=color, linestyle="--",
                    label=f"{name.upper()} $c_{{l,max}}$")
        ax_inc.plot(y, r["ainc"], color=color, marker="o", label=name.upper())

    ax_geo.set(title="Wing and tail planforms", ylabel="x [m]")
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
        make_table(results)
        for name in results:
            print(f"\n===== {name.upper()} =====", end="")
            print_objective_and_constraints(OUT_DIR / name / "obj_cons.json")
    if failures:
        print("Failed cases:", failures)


if __name__ == "__main__":
    main()