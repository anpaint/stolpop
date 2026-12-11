import sys
from pathlib import Path

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent / "stolpop" / "src"))
from stolpop.methods.polar_cd_at_cl import polar_cd_at_cl
from stolpop.methods.first_stall_indices import first_stall_indices

# ---------------------------------------------------------------------- #
# Settings
# ---------------------------------------------------------------------- #

AIRFOIL = "naca2412"
RE = 3e5                          # Reynolds number
N_CRIT = 9.0                        # transition parameter (same as the model)
FLAP_DEFLECTION = 40.0              # [deg]
HINGE_X = 0.75                      # flap hinge at x/c
ALPHA = np.arange(-10.0, 20.0 + 1e-9, 0.5)  # [deg]


# ---------------------------------------------------------------------- #
# Analyses
# ---------------------------------------------------------------------- #

def run_neuralfoil(airfoil):
    aero = airfoil.get_aero_from_neuralfoil(alpha=ALPHA, Re=RE, n_crit=N_CRIT, model_size="xlarge")
    return {"alpha": ALPHA, "CL": aero["CL"], "CD": aero["CD"]}


def model_spline(neuralfoil):
    """cd(cl) from the model's spline, over the NeuralFoil attached-flow branch."""
    cl, cd = np.asarray(neuralfoil["CL"]), np.asarray(neuralfoil["CD"])
    i_neg, i_pos = first_stall_indices(cl, ALPHA)
    cl_fine = np.linspace(cl[i_neg], cl[i_pos], 200)
    cd_fine = [polar_cd_at_cl(cl, cd, c, ALPHA) for c in cl_fine]
    return {"CL": cl_fine, "CD": np.array(cd_fine)}


def run_xfoil(airfoil):
    """Alpha sweep starting at 0 deg; points where XFoil does not converge are left out."""
    xfoil = asb.XFoil(airfoil=airfoil, Re=RE, n_crit=N_CRIT, max_iter=200, timeout=120,
                      xfoil_command=str(HERE / "xfoil.exe"))
    return xfoil.alpha(ALPHA)


clean = asb.Airfoil(AIRFOIL)
flapped = clean.add_control_surface(deflection=FLAP_DEFLECTION, hinge_point_x=HINGE_X)

cases = {
    "Clean": (clean, "cornflowerblue"),
    rf"Flap $\delta_f = {FLAP_DEFLECTION:g}^\circ$": (flapped, "coral"),
}

results = {}
for name, (airfoil, color) in cases.items():
    print(f"Running {name} ...")
    results[name] = {"NeuralFoil": run_neuralfoil(airfoil), "XFoil": run_xfoil(airfoil)}
    print(f"  XFoil converged at {len(results[name]['XFoil']['alpha'])} of {len(ALPHA)} angles")


# ---------------------------------------------------------------------- #
# Plot
# ---------------------------------------------------------------------- #

fig, (ax_polar, ax_lift) = plt.subplots(1, 2, figsize=(12, 5))

for name, (airfoil, color) in cases.items():
    for code, style in (("NeuralFoil", "-"), ("XFoil", "--")):
        r = results[name][code]
        label = f"{name} - {code}"
        ax_polar.plot(r["CD"], r["CL"], style, color=color, label=label)
        ax_lift.plot(r["alpha"], r["CL"], style, color=color, label=label)

    spline = model_spline(results[name]["NeuralFoil"])
    ax_polar.plot(spline["CD"], spline["CL"], ":", color="k", lw=1.5,
                  label="Cubic Spline" if color == "cornflowerblue" else None)

ax_polar.set(xlabel=r"$c_d$", ylabel=r"$c_l$")
ax_lift.set(xlabel=r"$\alpha$ [deg]", ylabel=r"$c_l$")
ax_polar.legend(loc="best")
ax_lift.legend()

re_exp = int(np.floor(np.log10(RE)))
# fig.suptitle(rf"NACA {AIRFOIL[-4:]}, $Re = {RE / 10**re_exp:g} \times 10^{{{re_exp}}}$, "
#              rf"$N_{{crit}} = {N_CRIT:g}$, hinge at $x/c = {HINGE_X:g}$")
fig.tight_layout()

out = HERE / "xfoil_vs_neuralfoil.pdf"
fig.savefig(out, dpi=300)
print(f"Saved {out}")
