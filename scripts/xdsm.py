"""
XDSM diagram of the STOL optimization (stolpop/problem.py) with pyXDSM.

Writes stol_xdsm.tex and, with pdflatex on the PATH, stol_xdsm.pdf to
scripts/results/xdsm/.

    python scripts/xdsm.py

The model has no coupling loops (every analysis only uses outputs of the ones
before it), so the diagram is the optimizer driving one feed-forward chain.
"""

import os
from pathlib import Path

from pyxdsm.XDSM import XDSM, OPT, FUNC, LEFT

OUT_DIR = Path(__file__).resolve().parent / "results" / "xdsm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

x = XDSM(use_sfmath=True)

# ---------------------------------------------------------------------- #
# Systems (diagonal), in execution order
# ---------------------------------------------------------------------- #
x.add_system("opt", OPT, [r"0, 9 \to 1:", r"\text{Optimizer (SLSQP)}"])
x.add_system("tail", FUNC, [r"1:", r"\text{Tail sizing}", r"(c_{HT}\ \text{volume coeff.})"])
x.add_system("geom", FUNC, [r"2:", r"\text{Geometry}", r"\text{parametrization}"])
x.add_system("mass", FUNC, [r"3:", r"\text{Mass properties}", r"\text{(Raymer)}"])
x.add_system("cruise", FUNC, [r"4:", r"\text{Cruise aero}", r"\text{OptVL + NeuralFoil drag}"])
x.add_system("low", FUNC, [r"5:", r"\text{Low-speed aero}", r"\text{OptVL + NeuralFoil}",
                           r"\text{stall, drag, } V_{LOF}"])
x.add_system("range", FUNC, [r"6:", r"\text{Range (Breguet)}"])
x.add_system("field", FUNC, [r"7:", r"\text{Field performance}", r"\text{takeoff + landing}"])
x.add_system("cons", FUNC, [r"8:", r"\text{Geometric and}", r"\text{level-flight constraints}"])

# ---------------------------------------------------------------------- #
# Design variables: optimizer -> analyses
# ---------------------------------------------------------------------- #
x.connect("opt", "tail", [r"b, c_r, \lambda, \Lambda,", r"b_t, \lambda_t, \Lambda_t, x_w, x_t"])
x.connect("opt", "geom", [r"b, c_r, \lambda, \Lambda, x_w,", r"b_t, \lambda_t, \Lambda_t, x_t,",
                          r"x_{h,flap}, x_{h,elev}"])
x.connect("opt", "mass", r"\lambda, \Lambda, \lambda_t, \Lambda_t")
x.connect("opt", "cruise", [r"\alpha_{cr}, \delta_{e,cr},", r"\theta_{inc}"])
x.connect("opt", "low", [r"\alpha_{low}, \delta_{flap}, \delta_{e,low},", r"\theta_{inc}"])
x.connect("opt", "cons", r"\theta_{inc}, x_w, x_t, \ldots")

# ---------------------------------------------------------------------- #
# Feed-forward data
# ---------------------------------------------------------------------- #
x.connect("tail", "geom", r"c_{r,t}")
x.connect("tail", "cons", r"c_{r,t}")
x.connect("geom", "mass", r"\text{planform}")
x.connect("geom", "cruise", r"\text{planform, span}")
x.connect("geom", "low", r"\text{planform, span}")
x.connect("mass", "cruise", r"S, x_{cg}")
x.connect("mass", "low", r"W, S, x_{cg}")
x.connect("mass", "range", r"W")
x.connect("mass", "field", r"W, S")
x.connect("mass", "cons", r"W, S")
x.connect("cruise", "range", r"C_{L}, C_{D}")
x.connect("cruise", "cons", r"C_{L}")
x.connect("low", "field", r"C_{L}, C_{D_0}, e, V_{LOF}")

# ---------------------------------------------------------------------- #
# Objective and constraints back to the optimizer
# ---------------------------------------------------------------------- #
x.connect("cruise", "opt", [r"C_{m,cr} = 0,", r"SM_{cr} \geq SM_{min}"])
x.connect("low", "opt", [r"C_{m,low} = 0,", r"SM_{low} \geq SM_{min},", r"\text{stall margins} \leq 0"])
x.connect("range", "opt", r"R \geq R_{min}")
x.connect("field", "opt", r"f = d_{TO} + d_{L}")
x.connect("cons", "opt", [r"L/W = 1,\ W/S \geq (W/S)_{min},", r"\text{gap} \geq 0,\ \text{length} \leq l_{max},",
                          r"\Delta\theta_{inc} \leq 0"])

# ---------------------------------------------------------------------- #
# Fixed inputs and the optimum
# ---------------------------------------------------------------------- #
x.add_input("opt", r"x^{(0)}")
x.add_input("mass", r"V_{cr}, N_z, m_{fuel}, \text{fuselage}")
x.add_input("cruise", r"V_{cr}, \rho_{cr}, \text{airfoils}")
x.add_input("low", r"\rho_{SL}, \text{airfoils}")
x.add_input("field", r"T, \mu_{roll}, \mu_{brake}")
x.add_output("opt", r"x^*", side=LEFT)

# Process (execution order)
x.add_process(["opt", "tail", "geom", "mass", "cruise", "low", "range", "field", "cons", "opt"], arrow=True)

# ---------------------------------------------------------------------- #
# Write (pdflatex runs in the output folder)
# ---------------------------------------------------------------------- #
os.chdir(OUT_DIR)
x.write("stol_xdsm", build=True, cleanup=True)
print(f"Wrote {OUT_DIR / 'stol_xdsm.tex'} and stol_xdsm.pdf")
