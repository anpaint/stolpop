import numpy as np


def header(RULE, COLUMNS):
    """
    Prints a table header
    """

    l1 = "# " + " | ".join(f"{c[0]:^{c[2]}}" for c in COLUMNS) + " |"
    l2 = "# " + " | ".join(f"{c[1]:^{c[2]}}" for c in COLUMNS) + " |"

    return "\n".join([RULE, l1, l2, RULE])


def row(values, COLUMNS):
    """
    Prints a table row
    """

    cells = []
    for (_, _, w, fmt), v in zip(COLUMNS, values):
        cells.append(f"{v:>{w}{fmt}}" if np.isfinite(v) else f"{'----':>{w}}")

    return "  " + "   ".join(cells)