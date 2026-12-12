+--------------------------------------------------------------------------+
| stolpop - STOL Plane OPtimization                                        |
| Written by Andrew Painter & Alex Comai with the help of LLM's            |
+--------------------------------------------------------------------------+

# To run a single optimization
File: stolpop/scripts/run.py
You can change constraints, design variable bounds, and assumptions in the SimpleNameSpace object (fancy dictionary).
Configuration plots and cl/lift distributions will plot once the optimization is done.

# To run a range constraint sweep
File: stolpop/scripts/run_range_constraint_sweep.py
File: stolpop/scripts/run_airfoil_sweep.py

# NeuralFoil comparison plots
File: stolpop/scripts/plotting/flap_confidence_map.py
File: stolpop/scripts/plotting/xfoil_vs_neuralfoil.py
Make sure xfoil.exe is in the folder to run. It is not included here since it is its own common model.

# Main class code
File: stolpop/src/stolpop/problem.py
This constructs the OpenMDAO model for optimization. This uses /methods and /utilities for groups, subsystems, and functions

