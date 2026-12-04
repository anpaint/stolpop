import numpy as np
import openmdao.api as om
import jax.numpy as jnp

# NOTE: Using My New Code where b is a design variable for the ground effect, this can be changed in terms of Mesh input but come back to if causing issues

class GeometryParametrizationComp(om.JaxExplicitComponent):
    """
    Geometry parametrization class
    """
    def initialize(self):
        self.options.declare("flap_section", types=int, default=1, desc="Index of the wing section at the flap's outboard end")

    def get_self_statics(self):
        return(self.options["flap_section"],)
    
    def setup(self):
        # Input Variables
        self.
        self.add_input("yles_in", shape_by_conn = True, desc = "Baseline y leading edge coords")
        self.add_input("root_chord", val = 1.410, desc = "Baseline Root Chord")
        self.add_input("c/4_sweep", val = 0.0, units = "deg", desc = "C/4 Sweep Angle")
        self.add_input("taper_ratio", val = 1.0, desc = "Wing Taper Ratio")
        self.add_input("dihedral", val = 0.0, desc = "Wing Dihedral")
        # NOTE: Adding in Span for Ground Effect K Term
        self.add_input("b", val = 10, units = "m",  desc = "Wing Span")
        self.add_input("eta_flap", val = 0.6, desc = "Outboard end of flap, fraction of semi-span")


       # Output Variables
        self.add_output("xles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("yles_out", copy_shape = "yles_in", units = "m", desc = "Scaled Y Leading Edge Coords")
        self.add_output("zles_out", copy_shape = "yles_in", desc = "Transformed xyz Leading Edge Coords")
        self.add_output("chords_out", copy_shape = "yles_in", desc = "Transformed Chord Array")
        self.add_output("span", units = "m", desc = "Wing Span")
        
    def compute_primal(self, yles_in, chord_root, c_4_sweep, taper, dihedral, b, eta_flap ):
        
        
        # Extract inputs
        y0 = yles_in[0]
        relative_span = (yles_in - y0) / (yles_in[-1]-y0)
        k = self.options["flap_section"]
        relative_span = jnp.interp(relative_span,
                                   jnp.array([0.0, relative_span[k], 1.0]),
                                   jnp.concatenate([jnp.zeros(1), jnp.atleast_1d(eta_flap), jnp.ones(1)])) # Come back to this if issues occur
        
        # Cut to Half Span to Match b
        yles = y0 + relative_span * b/2.0



        # Apply Taper
        chords = ((taper-1) * relative_span +1) * chord_root

        zles = dihedral * relative_span

        # Get c/4 sweep
        sweep_rad = c_4_sweep * jnp.pi / 180.0
        yles_out = yles
        xles_out = jnp.tan(sweep_rad) * (yles - yles[0]) + (chord_root - chords) / 4        # Define Rest of Outputs
        zles_out = zles
        chords_out = chords
        span = jnp.atleast_1d(2*(yles[-1] - yles[0])) # Output Full span

        return xles_out, yles_out, zles_out, chords_out, span
    