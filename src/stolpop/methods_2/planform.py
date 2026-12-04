import numpy as np


def planform(yles_in, root_chord, sweep_deg, taper, dihedral, b):
    """
    Shared wing/tail LE + chord math. 
    Returns xles, yles, zles, chords, span.
    """

    y0 = yles_in[0]
    rel = (yles_in - y0) / (yles_in[-1] - y0)
    yles = y0 + rel * b / 2.0
    chords = ((taper - 1.0) * rel + 1.0) * root_chord
    zles = dihedral * rel
    xles = np.tan(sweep_deg * np.pi / 180.0) * (yles - yles[0]) + (root_chord - chords) / 4.0
    span = 2.0 * (yles[-1] - yles[0])

    return xles, yles, zles, chords, span