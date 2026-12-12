"""
Small XDSM diagram of one AeroCondition group (stolpop/methods/AeroCondition.py)
with pyXDSM. Drawn for the lowspeed condition, which has every block; cruise has
no liftoff speed or stall margins (V is an input there) and the flap is retracted.

Writes aerocondition_xdsm.tex and, with pdflatex on the PATH, aerocondition_xdsm.pdf
to scripts/results/xdsm/.

    python scripts/plotting/xdsm_aerocondition.py
"""

import os
from pathlib import Path

from pyxdsm.XDSM import XDSM, FUNC, LEFT

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "xdsm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

x = XDSM(use_sfmath=False)

# ---------------------------------------------------------------------- #
# Systems (diagonal), in execution order
# ---------------------------------------------------------------------- #
x.add_system("ovl", FUNC, [r"1:", r"\text{OptVL}", r"\text{(VLM)}"])
x.add_system("vlof", FUNC, [r"2:", r"\text{Liftoff Speed}", r"\text{(cruise: } V \text{ given)}"])
x.add_system("stall", FUNC, [r"3:", r"\text{Stall Margins}", r"\text{(NeuralFoil)}"])
x.add_system("cdp", FUNC, [r"4:", r"\text{Profile Drag}", r"\text{(NeuralFoil)}"])
x.add_system("buildup", FUNC, [r"5:", r"\text{Drag Build-up}"])

# ---------------------------------------------------------------------- #
# Inputs from outside the group (top row)
# ---------------------------------------------------------------------- #
x.add_input("ovl", [r"\text{geometry}, x_{cg},", r"\alpha, \delta_{\text{flap}}"])
x.add_input("vlof", r"W, S")
x.add_input("stall", r"\delta_{\text{flap}}")
x.add_input("cdp", r"\delta_{\text{flap}}")
x.add_input("buildup", r"S")

# ---------------------------------------------------------------------- #
# Data inside the group
# ---------------------------------------------------------------------- #
x.connect("ovl", "vlof", r"C_L")
x.connect("ovl", "stall", r"c_l, c, \delta_e")
x.connect("ovl", "cdp", r"c_l, c, \delta_e")
x.connect("ovl", "buildup", r"C_{D_i}")
x.connect("vlof", "stall", r"V")
x.connect("vlof", "cdp", r"V")
x.connect("vlof", "buildup", r"V")
x.connect("cdp", "buildup", r"C_{D_p}")

# ---------------------------------------------------------------------- #
# Outputs of the group (left column)
# ---------------------------------------------------------------------- #
x.add_output("ovl", [r"C_L, e, C_m,", r"SM, \delta_e"], side=LEFT)
x.add_output("vlof", r"V", side=LEFT)
x.add_output("stall", r"\text{stall margins}", side=LEFT)
x.add_output("buildup", r"C_{D_0}, C_D", side=LEFT)

# Process (execution order)
x.add_process(["ovl", "vlof", "stall", "cdp", "buildup"], arrow=True)

# ---------------------------------------------------------------------- #
# Write (pdflatex runs in the output folder)
# ---------------------------------------------------------------------- #
os.chdir(OUT_DIR)
x.write("aerocondition_xdsm", build=True, cleanup=True)
print(f"Wrote {OUT_DIR / 'aerocondition_xdsm.tex'} and aerocondition_xdsm.pdf")
