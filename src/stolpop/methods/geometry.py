import numpy as np
import openmdao.api as om


class GeometryParametrizationComp(om.ExplicitComponent):
    """
    Geometry parametrization class
    """

    def setup(self):
        # Input Variables
        self.add_input("yles_in", shape_by_conn = True, desc = "Baseline y leading edge coords")
        self.add_input("root_chord", val = 1.0, desc = "Baseline Root Chord")
        self.add_input("c/4_sweep", val = 0.0, desc = "Shear Sweep")
        self.add_input("taper_ratio", val = 1.0, desc = "Wing Taper Ratio")
        self.add_input("dihedral", val = 0.0, desc = "Wing Dihedral")

        # Output Variables
        self.add_output("xles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("zles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("chords_out", copy_shape = "yles_in", desc = "Transformed Chord Array")
        self.add_output("span", units = "m", desc = "Wing Span")
        
        self.declare_partials("*", "*", method = "cs")
                                                # ^ Pretty sure complex step
    def compute(self, inputs, outputs):
        # Extract inputs
        yles = inputs["yles_in"]
        span = yles[-1]
        relative_span = yles/span
        chord_root = inputs["root_chord"]

        # Apply Taper
        tr = inputs["taper_ratio"]
        chords = ((tr-1) * relative_span +1) * chord_root

        zles = inputs["dihedral"] * relative_span

        # Get c/4 sweep
        outputs["xles_out"] = inputs["c/4_sweep"] * relative_span + (chord_root - chords)/4
        # Define Rest of Outputs
        outputs["zles_out"] = zles
        outputs["chords_out"] = chords
        outputs["span"] = yles[-1] - yles[0]