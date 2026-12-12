"""Optimize the STOL aircraft for several wing airfoils and compare the results.

Usage:
    python scripts/run_airfoil_sweep.py
    python scripts/run_airfoil_sweep.py --lift [naca2412 ...]   (only the lift distribution
                                                                plots of the saved cases)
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
from stolpop.utilities.plotting import convergence_history

WING_AIRFOILS = ["naca2412","naca4410", "naca4412"]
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
    # Geometry file
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),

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
    max_length=6.0,       # [m] wing root LE to tail TE
    max_AR = 10,     
    max_AR_tail = 8, 
    max_lsa_weight = 5870, #[N]

    # Design variable bounds
    alpha_cruise=(-10.0, 15.0), # [deg]
    alpha_low=(-30, 30),
    c_4_sweep=(0,60),
    taper_ratio=(0.1,1.0),
    root_chord=(0.1, 3.0),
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
    tail_b=(0.3,100.0),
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


def case_stol_options(wing_af):
    """stol_base with the airfoils (and t/c) of one case."""
    options = copy.deepcopy(stol_base)
    options.airfoil_wing = asb.Airfoil(wing_af)
    options.airfoil_tail = asb.Airfoil(TAIL_AIRFOIL)
    options.t_c = int(wing_af[-2:]) / 100
    return options


def run_case(wing_af):
    print(f"\n===== {wing_af.upper()} =====")
    options = case_stol_options(wing_af)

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


def _finish(fig, ax, title, ylabel, filename):
    """Apply common labels, then save and close one figure."""
    ax.set(title=title, xlabel="y [m]", ylabel=ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=300)
    plt.close(fig)


def plot_comparison(results):
    fig_geo, ax_geo = plt.subplots(figsize=(10, 6))
    fig_cr, ax_cr = plt.subplots(figsize=(10, 5))
    fig_low, ax_low = plt.subplots(figsize=(10, 5))
    fig_inc, ax_inc = plt.subplots(figsize=(10, 5))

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

    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.invert_yaxis()  # nose up

    _finish(fig_geo, ax_geo, "Wing and tail planforms", "x [m]", "planforms.png")
    _finish(fig_cr, ax_cr, "Sectional lift coefficient, cruise", "$c_l$", "cl_cruise.png")
    _finish(fig_low, ax_low, "Sectional lift coefficient, low speed", "$c_l$", "cl_lowspeed.png")
    _finish(fig_inc, ax_inc, "Incidence angle", "incidence [deg]", "incidence.png")

def plot_convergence_comparison(names):
    """Objective vs major iteration for each airfoil, read from each case's recorder file."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for i, name in enumerate(names):
        h = convergence_history(OUT_DIR / name / "opt_history.sql")
        values = next(iter(h["objective"].values()))  # first (only) objective
        it = np.arange(len(values))
        ax.semilogy(it, values, "o-", color=f"C{i}", ms=4, label=name.upper())
        ax.annotate(f"{values[-1]:.4g}", (it[-1], values[-1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=9, color=f"C{i}")

    xlabel = "Major iteration" if h["major"] else "Function evaluation"
    ax.set(title="Optimization convergence history", xlabel=xlabel, ylabel="Objective [m]")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "convergence_comparison.png", dpi=300)
    plt.close(fig)

LIFT_CONDITIONS = (("cruise", "Cruise"), ("lowspeed", "Lowspeed"))
LIFT_SURFACES = (("Wing", "wing", "span", "-"), ("Tail", "tail", "tail_b", "--"))


def lift_distribution_case(name):
    """
    One case: run the model at <case>/design.json with the sweep's options, save the
    2x2 figure of plot_lift_distribution.py (with elliptic) to <case>/lift_distribution.png
    and the curves to <case>/lift_distribution.npz for the comparison plot.
    """
    from plotting.plot_lift_distribution import run_saved_design, plot_lift_distribution, full_span

    prob = run_saved_design(OUT_DIR / name, copy.deepcopy(problem_options),
                            case_stol_options(name), copy.deepcopy(solver_options))
    plot_lift_distribution(prob, OUT_DIR / name / "lift_distribution.png", title=name.upper())

    data = {}
    for condition, _ in LIFT_CONDITIONS:
        for surf_name, surf, span_name, _ in LIFT_SURFACES:
            eta, cl, clc = full_span(prob, condition, surf_name, surf, span_name)
            data.update({f"{condition}_{surf}_eta": eta, f"{condition}_{surf}_cl": cl,
                         f"{condition}_{surf}_clc": clc})
    np.savez(OUT_DIR / name / "lift_distribution.npz", **data)


def plot_lift_distributions(names):
    """
    c_l and c_l*c over the span (wing solid, tail dashed) for each case:
        <case>/lift_distribution.png       2x2 figure per case (with elliptic)
        lift_distribution_comparison.png   all cases overlaid, one color per airfoil
    Each case runs in its own Python process: every case loads new copies of the OptVL
    library, which otherwise pile up in one process and can run out of memory.
    """
    import subprocess

    for name in names:
        subprocess.run([sys.executable, __file__, "--lift-case", name], check=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for i, name in enumerate(names):
        data = np.load(OUT_DIR / name / "lift_distribution.npz")
        for col, (condition, _) in enumerate(LIFT_CONDITIONS):
            for _, surf, _, style in LIFT_SURFACES:
                eta = data[f"{condition}_{surf}_eta"]
                label = name.upper() if surf == "wing" else None
                axes[0, col].plot(eta, data[f"{condition}_{surf}_cl"], style, color=f"C{i}", label=label)
                axes[1, col].plot(eta, data[f"{condition}_{surf}_clc"], style, color=f"C{i}", label=label)

    conditions = LIFT_CONDITIONS

    for col, (_, cond_label) in enumerate(conditions):
        axes[0, col].set_title(f"{cond_label}: Sectional Lift Coefficient")
        axes[1, col].set_title(f"{cond_label}: Lift Distribution")
        axes[1, col].set_xlabel(r"$\eta$")
    for ax in axes.flat:
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_xlim(-1.0, 1.0)
    axes[0, 0].set_ylabel(r"$c_l$")
    axes[1, 0].set_ylabel(r"$c_l \, c$ [m]")

    # Legend: airfoil colors + line style key
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color="k", ls="-"), plt.Line2D([], [], color="k", ls="--")]
    labels += ["Wing", "Horizontal Stabilizer"]
    axes[0, 0].legend(handles, labels, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "lift_distribution_comparison.png", dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_DIR / 'lift_distribution_comparison.png'}")


def main():
    # Only the lift distribution plots of saved cases (no optimization):
    #   python scripts/run_airfoil_sweep.py --lift [naca2412 naca4412 ...]
    if sys.argv[1:2] == ["--lift"]:
        plot_lift_distributions(sys.argv[2:] or WING_AIRFOILS)
        return
    if sys.argv[1:2] == ["--lift-case"]:  # one case, called by plot_lift_distributions
        lift_distribution_case(sys.argv[2])
        return

    results, failures = {}, {}
    for wing_af in WING_AIRFOILS:
        try:
            results[wing_af] = extract_results(run_case(wing_af))
        except Exception as error:  # keep sweeping if one case fails
            failures[wing_af] = repr(error)
            print(f"{wing_af} failed: {error!r}")

    if results:
        plot_comparison(results)
        plot_convergence_comparison(list(results))
        plot_lift_distributions(list(results))
        make_table(results)
        for name in results:
            print(f"\n===== {name.upper()} =====", end="")
            print_objective_and_constraints(OUT_DIR / name / "obj_cons.json")
    if failures:
        print("Failed cases:", failures)


if __name__ == "__main__":
    main()