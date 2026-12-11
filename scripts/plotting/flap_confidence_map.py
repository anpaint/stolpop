"""
NeuralFoil analysis-confidence map of a flapped NACA 2412: flap chord fraction
c_f/c vs flap deflection, with the 0.9 confidence contour highlighted.

The confidence is taken at the first-peak cl_max of each section's lift curve,
the point the model's stall constraint uses. Each section is built like the
model's flapped wing section (airfoil_with_control, hinge at x/c = 1 - c_f/c)
and run over the model's alpha grid with the model's NeuralFoil settings.

Usage (from this folder):
    python flap_confidence_map.py              (Re = 1e6)
    python flap_confidence_map.py 2e6          (another Reynolds number)
    python flap_confidence_map.py --replot     (only re-plot the saved .npz)

Writes flap_confidence_<airfoil>.png / .pdf and the data to flap_confidence_<airfoil>.npz
"""

import sys
from pathlib import Path

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

# The model's NeuralFoil tools, straight from the stolpop package
sys.path.insert(0, str(HERE.parent / "stolpop" / "src"))
from stolpop.methods.airfoil_with_control import airfoil_with_control
from stolpop.methods.run_neuralfoil import run_neuralfoil
from stolpop.methods.first_stall_indices import first_stall_indices

# ---------------------------------------------------------------------- #
# Settings
# ---------------------------------------------------------------------- #
AIRFOIL = "naca2412"
REPLOT = "--replot" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--replot"]
RE = float(ARGS[0]) if ARGS else 1.0e6

FLAP_FRACTIONS = np.round(np.arange(0.05, 0.50 + 1e-9, 0.025), 3)  # c_f / c
DEFLECTIONS = np.arange(-10.0, 45.0 + 1e-9, 2.5)                   # [deg]
ALPHA_GRID = np.arange(-20.0, 22.0 + 1e-9, 0.5)                    # same grid as the model
NF_OPTIONS = {"model_size": "large", "n_crit": 9.0}                # same as the model
THRESHOLD = 0.9

DATA_FILE = HERE / f"flap_confidence_{AIRFOIL}.npz"


# ---------------------------------------------------------------------- #
# Confidence at cl_max for every (deflection, flap fraction)
# ---------------------------------------------------------------------- #
def confidence_at_cl_max(airfoil, deflection, flap_fraction):
    section = airfoil_with_control(airfoil, deflection, 1.0 - flap_fraction)
    aero = run_neuralfoil(section, alpha=ALPHA_GRID, Re=np.full(len(ALPHA_GRID), RE), nf_options=NF_OPTIONS)
    cl = np.asarray(aero["CL"])
    _, i_max = first_stall_indices(cl, ALPHA_GRID)
    return np.asarray(aero["analysis_confidence"])[i_max], cl[i_max]


if REPLOT:
    data = np.load(DATA_FILE)
    FLAP_FRACTIONS, DEFLECTIONS, RE = data["flap_fractions"], data["deflections"], float(data["Re"])
    confidence, cl_max = data["confidence"], data["cl_max"]
    print(f"Re-plotting {DATA_FILE.name}")
else:
    airfoil = asb.Airfoil(AIRFOIL)
    confidence = np.zeros((len(DEFLECTIONS), len(FLAP_FRACTIONS)))
    cl_max = np.zeros_like(confidence)

    print(f"{AIRFOIL.upper()}, Re = {RE:.2e}: {len(DEFLECTIONS)} deflections x {len(FLAP_FRACTIONS)} flap fractions")
    for i, deflection in enumerate(DEFLECTIONS):
        for j, flap_fraction in enumerate(FLAP_FRACTIONS):
            confidence[i, j], cl_max[i, j] = confidence_at_cl_max(airfoil, deflection, flap_fraction)
        print(f"  deflection = {deflection:5.1f} deg done")

    np.savez(DATA_FILE, flap_fractions=FLAP_FRACTIONS, deflections=DEFLECTIONS,
             confidence=confidence, cl_max=cl_max, Re=RE)


# ---------------------------------------------------------------------- #
# Plot
# ---------------------------------------------------------------------- #
CF, DELTA = np.meshgrid(FLAP_FRACTIONS, DEFLECTIONS)
re_exp = int(np.floor(np.log10(RE)))

fig, ax = plt.subplots(figsize=(8.5, 6.5))

# Confidence (filled) and the 0.9 contour (bold black)
filled = ax.contourf(CF, DELTA, confidence, levels=np.linspace(0.0, 1.0, 21),
                     cmap="RdYlGn", vmin=0.0, vmax=1.0)
highlight = ax.contour(CF, DELTA, confidence, levels=[THRESHOLD], colors="k", linewidths=2.5)
ax.clabel(highlight, fmt={THRESHOLD: rf"${THRESHOLD:g}$"}, fontsize=11)

cbar = fig.colorbar(filled, ax=ax, ticks=np.linspace(0.0, 1.0, 6))
cbar.set_label(r"Analysis Confidence at $c_{l,\max}$")
cbar.ax.axhline(THRESHOLD, color="k", lw=2.5)

ax.set(
       xlabel=r"$c_f/c$",
       ylabel=r"$\delta_f$ [deg]")
ax.grid(alpha=0.3)
fig.tight_layout()

out = HERE / f"flap_confidence_{AIRFOIL}"
fig.savefig(out.with_suffix(".png"), dpi=300)
fig.savefig(out.with_suffix(".pdf"))
print(f"Saved {out.with_suffix('.png').name} and {out.with_suffix('.pdf').name}")
