from src.stolpop.problem import STOLProblem
from types import SimpleNamespace


stol_options = SimpleNamespace(
    geo_file="data/geometry/cfc025_etaf08.avl"
)

solver_options = SimpleNamespace()

# Build the problem
problem =STOLProblem(stol_options, solver_options)

# Run optimization
prob = problem.optimize(
    optimizer="SLSQP",
    tolerance=1e-4
)