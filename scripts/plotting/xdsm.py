"""
XDSM diagram of the STOL optimization (stolpop/problem.py) with pyXDSM.

Block colors:
    blue  : optimizer
    green : analyses
    red   : calculations of the objective and constraints

Writes stol_xdsm.tex / .tikz and, with pdflatex on the PATH, stol_xdsm.pdf to
scripts/results/xdsm/.

    python scripts/plotting/xdsm.py

The model has no coupling loops (every analysis only uses outputs of the ones
before it), so the diagram is the optimizer driving one feed-forward chain.
"""

import os
import subprocess
from pathlib import Path

from pyxdsm.XDSM import XDSM, OPT, FUNC, LEFT

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "xdsm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME = "stol_xdsm"

# pyXDSM has no red explicit-function style, so one is added below: the same
# rectangle as the "Function" style, filled red
OBJCON = "ConstraintFunction"
OBJCON_STYLE = (r"\definecolor{objconred}{HTML}{FF9D9A}" "\n"
                rf"\tikzstyle{{{OBJCON}}} = [\compShape,draw,fill=objconred!\fillOpacity,"
                r"inner sep=6pt,minimum height=1cm,text badly centered]" "\n")

x = XDSM(use_sfmath=True)

# ---------------------------------------------------------------------- #
# Systems (diagonal), in execution order
# ---------------------------------------------------------------------- #
x.add_system("opt", OPT, [r"0, 10 \to 1:", r"\text{Optimizer (SLSQP)}"])
x.add_system("tail", FUNC, [r"1:", r"\text{Tail Sizing}", r"(c_{HT}\ \text{volume coeff.})"])
x.add_system("geom", FUNC, [r"2:", r"\text{Geometry}", r"\text{Parametrization}"])
x.add_system("mass", FUNC, [r"3:", r"\text{Mass Properties}", r"\text{(Raymer)}"])
x.add_system("cruise", FUNC, [r"4:", r"\text{Cruise Aero}", r"\text{OptVL + NeuralFoil drag}"])
x.add_system("lift", OBJCON, [r"5:", r"\text{Cruise Lift}"])
x.add_system("low", FUNC, [r"6:", r"\text{Lowspeed Aero}", r"\text{OptVL + NeuralFoil}",
                           r"\text{stall, drag, } V_{LOF}"])
x.add_system("range", OBJCON, [r"7:", r"\text{Range (Breguet)}"])
x.add_system("field", OBJCON, [r"8:", r"\text{Field Performance}", r"\text{takeoff + landing}"])
x.add_system("cons", OBJCON, [r"9:", r"\text{Geometric}", r"\text{Constraints}"])

# ---------------------------------------------------------------------- #
# Design variables: optimizer -> analyses
# ---------------------------------------------------------------------- #
x.connect("opt", "tail", [r"b, c_r, \lambda, \Lambda,", r"b_t, \lambda_t, \Lambda_t, x_w, x_t"])
x.connect("opt", "geom", [r"b, c_r, \lambda, \Lambda, x_w,", r"b_t, \lambda_t, \Lambda_t, x_t,",
                          r"c_f/c, c_e/c"])
x.connect("opt", "mass", r"\lambda, \Lambda, \lambda_t, \Lambda_t")
x.connect("opt", "cruise", [r"\alpha_{cr}, \delta_{e,cr},", r"\alpha_{inc}"])
x.connect("opt", "low", [r"\alpha_{low}, \delta_{flap}, \delta_{e,low},", r"\alpha_{inc}"])
x.connect("opt", "cons", [r"x_w, x_t, c_r,", r"b_t, \alpha_{inc}"])

# ---------------------------------------------------------------------- #
# Feed-forward data
# ---------------------------------------------------------------------- #
x.connect("tail", "geom", r"c_{r,t}")
x.connect("tail", "cons", r"c_{r,t}")
x.connect("geom", "mass", r"\text{planform}")
x.connect("geom", "cruise", r"\text{planform}")
x.connect("geom", "low", r"\text{planform}")
x.connect("geom", "field", r"b")
x.connect("geom", "cons", r"b")
x.connect("mass", "cruise", r"S, x_{cg}")
x.connect("mass", "lift", r"W, S")
x.connect("mass", "low", r"W, S, x_{cg}")
x.connect("mass", "range", r"W")
x.connect("mass", "field", r"W, S")
x.connect("mass", "cons", r"S, S_t")
x.connect("cruise", "lift", r"C_L")
x.connect("cruise", "range", r"C_L, C_D")
x.connect("low", "field", r"C_L, C_D, e, V_{LOF}")

# ---------------------------------------------------------------------- #
# Objective and constraints back to the optimizer
# ---------------------------------------------------------------------- #
x.connect("mass", "opt", r"W \leq W_{LSA}")
x.connect("cruise", "opt", [r"C_{m,cr} = 0,", r"SM_{cr} \geq SM_{min}"])
x.connect("lift", "opt", r"L - W = 0")
x.connect("low", "opt", [r"C_{m,low} = 0,", r"SM_{low} \geq SM_{min},", r"\text{stall margins} \leq 0"])
x.connect("range", "opt", r"R \geq R_{min}")
x.connect("field", "opt", r"f = S_T + S_L")
x.connect("cons", "opt", [r"\text{gap} \geq 0,\ \text{length} \leq l_{max},",
                          r"AR \leq AR_{max},\ AR_t \leq AR_{t,max},",
                          r"\Delta\alpha_{inc} \leq 0"])

# ---------------------------------------------------------------------- #
# Fixed inputs and the optimum
# ---------------------------------------------------------------------- #
x.add_input("opt", r"x^{(0)}")
x.add_input("mass", r"V_{cr}, N_z, m_{fuel}, \text{fuselage}")
x.add_input("cruise", r"V_{cr}, \rho_{cr}, \text{airfoils}")
x.add_input("lift", r"V_{cr}, \rho_{cr}")
x.add_input("low", r"\rho_{SL}, \text{airfoils}")
x.add_input("range", r"\eta_p, SFC, m_{fuel}")
x.add_input("field", r"T, \mu_{roll}, \mu_{brake}")
x.add_output("opt", r"x^*", side=LEFT)

# Process (execution order)
x.add_process(["opt", "tail", "geom", "mass", "cruise", "lift", "low", "range", "field", "cons", "opt"],
              arrow=True)

# ---------------------------------------------------------------------- #
# Write: add the red style to the .tikz, then build (pdflatex in the output folder)
# ---------------------------------------------------------------------- #
os.chdir(OUT_DIR)
x.write(NAME, build=False)

tikz = Path(f"{NAME}.tikz")
text = tikz.read_text()
start = text.index(r"\begin{tikzpicture}")
tikz.write_text(text[:start] + OBJCON_STYLE + text[start:])

subprocess.run(["pdflatex", "-interaction=batchmode", f"{NAME}.tex"], check=True)
for ext in (".aux", ".log"):
    Path(NAME + ext).unlink(missing_ok=True)
print(f"Wrote {OUT_DIR / NAME}.tex, .tikz and .pdf")
