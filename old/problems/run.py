from stolpop.old.problems import problem
from types import SimpleNamespace


stol_options = SimpleNamespace(
    geo_file="Project/stolpop/data/geometry/cfc025_etaf08.avl"
)

solver_options = SimpleNamespace()

# Build the problem
problem = problem(stol_options, solver_options)

# Run optimization
prob = problem.optimize(
    optimizer="SLSQP",
    tolerance=1e-4
)