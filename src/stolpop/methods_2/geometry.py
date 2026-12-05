import numpy as np
import openmdao.api as om

from .planform import planform

class GeometryParametrizationComp(om.ExplicitComponent):

    def initialize(self):
        return


    def setup(self):

        # -- Inputs -- # 

        # Wing
        self.add_input("wing_yles_in", shape_by_conn=True, units="m")
        self.add_input("wing_root_chord", val=1.410, units="m")
        self.add_input("wing_c/4_sweep", val=0.0, units="deg")
        self.add_input("wing_taper_ratio", val=1.0)
        self.add_input("wing_dihedral", val=0.0, units="m")
        self.add_input("b", val=10.0, units="m")
        self.add_input("flaphinge_x", val=0.70)
        self.add_input("wing_x_root", val=0.0, units="m", desc="x of the wing root leading edge")

        # Tail
        self.add_input("tail_yles_in", shape_by_conn=True, units="m")
        self.add_input("tail_root_chord", val=0.8, units="m")
        self.add_input("tail_c/4_sweep", val=0.0, units="deg")
        self.add_input("tail_taper_ratio", val=1.0)
        self.add_input("tail_dihedral", val=0.0, units="m")
        self.add_input("tail_b", val=3.0, units="m")
        self.add_input("tail_x_root", val=4.0, units="m")
        self.add_input("tail_z_root", val=0.0, units="m")
        self.add_input("elevatorhinge_x", val=0.70)


        # -- Outputs -- # 

        for n in ["xles", "yles", "zles", "chords"]:
            self.add_output(f"wing_{n}_out", copy_shape="wing_yles_in", units="m")
            self.add_output(f"tail_{n}_out", copy_shape="tail_yles_in", units="m")
        self.add_output("span", units="m")
        self.add_output("flaphinge_x_out", val=0.70)
        self.add_output("elevatorhinge_x_out", val=0.70)


        # -- Derivatives -- # 

        self.declare_partials("*", "*", method="cs")

        return


    def compute(self, inputs, outputs):
        """
        Computes the geometry update
        """

        # -- Compute Outputs -- # 

        # Wing
        x, y, z, c, span = planform(
            inputs["wing_yles_in"], inputs["wing_root_chord"][0],
            inputs["wing_c/4_sweep"][0], inputs["wing_taper_ratio"][0],
            inputs["wing_dihedral"][0], inputs["b"][0],
        )
        outputs["wing_xles_out"] = inputs["wing_x_root"][0] + x
        outputs["wing_yles_out"] = y
        outputs["wing_zles_out"] = z
        outputs["wing_chords_out"] = c
        outputs["span"] = span
        outputs["flaphinge_x_out"] = inputs["flaphinge_x"]

        # Tail
        x, y, z, c, _ = planform(
            inputs["tail_yles_in"], inputs["tail_root_chord"][0],
            inputs["tail_c/4_sweep"][0], inputs["tail_taper_ratio"][0],
            inputs["tail_dihedral"][0], inputs["tail_b"][0],
        )
        outputs["tail_xles_out"] = inputs["tail_x_root"][0] + x
        outputs["tail_yles_out"] = y
        outputs["tail_zles_out"] = inputs["tail_z_root"][0] + z
        outputs["tail_chords_out"] = c
        outputs["elevatorhinge_x_out"] = inputs["elevatorhinge_x"]

        return