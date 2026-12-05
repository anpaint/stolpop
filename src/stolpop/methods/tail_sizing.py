"""
TailSizing: horizontal tail root chord from Raymer's tail volume coefficient.

    c_HT = S_ht * L_ht / (S_w * cbar_w)

    S_ht   horizontal tail area
    L_ht   tail arm: wing MAC quarter chord -> tail MAC quarter chord
    S_w    wing area
    cbar_w wing mean aerodynamic chord

The tail area is no longer a design variable: for a given wing, tail span,
taper, sweep and position, the tail root chord is the one that gives the
required c_HT. Moving the tail aft (longer arm) makes it smaller.

Planform conventions (same as planform.py): straight-tapered halves with a
straight quarter-chord line, so for a surface with root chord c_r, taper
ratio lam, span b, quarter-chord sweep L and root leading edge at x_root:

    area        S      = b c_r (1 + lam) / 2
    MAC         cbar   = (2/3) c_r (1 + lam + lam^2) / (1 + lam)
    MAC station y_mac  = (b/6) (1 + 2 lam) / (1 + lam)
    MAC c/4     x_mac  = x_root + c_r/4 + tan(L) y_mac

For the tail, both S_ht and the tail arm depend on the unknown root chord c
(the arm through its c/4 point), which gives a quadratic:

    S_ht  = k c,          k = b_t (1 + lam_t) / 2
    L_ht  = d + c/4,      d = x_root_t + tan(L_t) y_mac_t - x_mac_w
    k c (d + c/4) = c_HT S_w cbar_w = R

    ->  c = 2 ( -d + sqrt(d^2 + R/k) )      (the positive root)

This is explicit and smooth, so the partials are complex-stepped
(angles are converted with * pi/180: np.radians does not accept complex numbers).
"""

import numpy as np
import openmdao.api as om


class TailSizing(om.ExplicitComponent):

    def initialize(self):
        self.options.declare("c_HT", types=float, default=0.70,
                             desc="Horizontal tail volume coefficient (Raymer Table 6.4: 0.70 GA single engine)")

    def setup(self):
        # Wing planform and position
        self.add_input("root_chord", val=1.41, units="m", desc="Wing root chord")
        self.add_input("taper_ratio", val=1.0, desc="Wing taper ratio")
        self.add_input("b", val=10.0, units="m", desc="Wing span")
        self.add_input("c_4_sweep", val=0.0, units="deg", desc="Wing quarter-chord sweep")
        self.add_input("wing_x_root", val=0.0, units="m", desc="Wing root leading edge x")

        # Tail planform (except the root chord) and position
        self.add_input("tail_taper_ratio", val=1.0, desc="Tail taper ratio")
        self.add_input("tail_b", val=3.0, units="m", desc="Tail span")
        self.add_input("tail_c_4_sweep", val=0.0, units="deg", desc="Tail quarter-chord sweep")
        self.add_input("tail_x_root", val=4.0, units="m", desc="Tail root leading edge x")

        # Outputs
        self.add_output("tail_root_chord", val=0.8, units="m", desc="Tail root chord giving c_HT")
        self.add_output("tail_arm", val=4.0, units="m", desc="Wing MAC c/4 to tail MAC c/4")
        self.add_output("wing_mac", val=1.0, units="m", desc="Wing mean aerodynamic chord")
        self.add_output("tail_area_sized", val=1.0, units="m**2", desc="Tail area giving c_HT")

        self.declare_partials("*", "*", method="cs")

    @staticmethod
    def _mac(c_r, lam, b):
        """MAC and its spanwise station of a straight-tapered surface (both halves)."""
        mac = (2.0 / 3.0) * c_r * (1.0 + lam + lam**2) / (1.0 + lam)
        y_mac = (b / 6.0) * (1.0 + 2.0 * lam) / (1.0 + lam)
        return mac, y_mac

    def compute(self, inputs, outputs):
        # --- Wing: area, MAC and MAC quarter-chord x --- #
        c_r = inputs["root_chord"][0]
        lam = inputs["taper_ratio"][0]
        b = inputs["b"][0]
        S_w = b * c_r * (1.0 + lam) / 2.0
        mac_w, y_mac_w = self._mac(c_r, lam, b)
        x_mac_w = inputs["wing_x_root"][0] + 0.25 * c_r + np.tan(inputs["c_4_sweep"][0] * np.pi / 180.0) * y_mac_w

        # --- Tail: everything that does not depend on its root chord --- #
        lam_t = inputs["tail_taper_ratio"][0]
        b_t = inputs["tail_b"][0]
        _, y_mac_t = self._mac(1.0, lam_t, b_t)  # y_mac does not depend on the chord
        k = b_t * (1.0 + lam_t) / 2.0                                   # S_ht = k * c
        d = (inputs["tail_x_root"][0]
             + np.tan(inputs["tail_c_4_sweep"][0] * np.pi / 180.0) * y_mac_t
             - x_mac_w)                                                 # L_ht = d + c/4

        # --- Solve k c (d + c/4) = c_HT S_w mac_w for c (positive root) --- #
        R = self.options["c_HT"] * S_w * mac_w
        c_t = 2.0 * (-d + np.sqrt(d**2 + R / k))

        outputs["tail_root_chord"] = c_t
        outputs["tail_arm"] = d + 0.25 * c_t
        outputs["wing_mac"] = mac_w
        outputs["tail_area_sized"] = k * c_t
