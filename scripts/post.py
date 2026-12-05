"""
Post-process a finished methods_2 optimization without re-running it.

Reads the last design from the recorder file, runs the model once at that
design, then prints the summary and saves design.json, the final .avl file
and the geometry plots.

    python post_2.py                                -> reads run_2_out/opt_history.sql
    python post_2.py path/to/other_history.sql      -> reads another recorder file

OpenMDAO writes the recorder file into a "<script name>_out" folder under the
folder you ran from, so run_2.py produces run_2_out/opt_history.sql.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

# Make "stolpop" importable without installing the package
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from stolpop.problem_2 import stolProblem


recorder_file = sys.argv[1] if len(sys.argv) > 1 else str(Path("run_2_out") / "opt_history.sql")

# Must be the same geometry file the optimization was run with
stol_options = SimpleNamespace(
    geo_file=str(ROOT / "data" / "geometry" / "stol_2sec_fullflap.avl"),
)
solver_options = SimpleNamespace(
    nf_options={"model_size": "large", "n_crit": 9.0},
)

problem = stolProblem(stol_options, solver_options)
problem.load_design(recorder_file)
problem.print_summary()
problem.save_results("results_2")
