"""
Run the methods_2 STOL problem.

    python run_2.py            -> single analysis of the baseline design
    python run_2.py optimize   -> optimization with SLSQP
"""

import sys
from pathlib import Path
from types import SimpleNamespace

# Make "stolpop" importable without installing the package
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# from src.stolpop.problem_2 import stolProblem
# Changing this to raymer to test
from src.stolpop.problem_2_raymer import stolProblem

stol_options = SimpleNamespace(
    # Root + tip wing sections with a full-span flap, 8 spanwise panels
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),
)

solver_options = SimpleNamespace(
    nf_options={"model_size": "large", "n_crit": 9.0},
)

problem = stolProblem(stol_options, solver_options)

# tecplot_dir: one cruise and one low speed Tecplot file per optimizer evaluation (ParaView movie)
# if len(sys.argv) > 1 and sys.argv[1] == "optimize":
problem.optimize(optimizer="SLSQP", tolerance=1e-4, tecplot_dir="tecplot_iterations")
# else:
#     problem.analyze()
