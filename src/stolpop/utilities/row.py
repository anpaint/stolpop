import numpy as np


def row(values, COLUMNS):
    """
    Prints a table row
    """

    cells = []
    for (_, _, w, fmt), v in zip(COLUMNS, values):
        cells.append(f"{v:>{w}{fmt}}" if np.isfinite(v) else f"{'----':>{w}}")

    return "  " + "   ".join(cells)
