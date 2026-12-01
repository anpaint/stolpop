import os, glob
import numpy as np
import matplotlib.pyplot as plt
from optvl import OVLSolver

files = sorted(glob.glob("sweep_avl/clmax_*.avl"))
colors = plt.cm.viridis(np.linspace(0, 1, len(files)))

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 7))

for f, col in zip(files, colors):
    clm = float(os.path.splitext(os.path.basename(f).split("_")[1])[0])
    ovl = OVLSolver(geo_file=f)
    ovl.execute_run()
    strips = ovl.get_strip_forces()

    for surf, s in strips.items():
        y = np.array(s["Y LE"])
        ld = np.array(s["lift dist"])
        chord = np.array(s["chord"])

        # use a direct cl key if one exists, otherwise assume lift dist = cl*c/cref
        cl = np.array(s["cl"]) if "cl" in s else ld * chord.max() / chord

        ax1.plot(y, ld, color=col, label=f"CL_max={clm:.2f}")
        ax2.plot(y, cl, color=col)

ax1.set_ylabel("Lift distribution ($c_l\\,c/c_{ref}$)")
ax2.set_ylabel("Sectional $c_l$")
ax2.set_xlabel("Span location y [m]")
for ax in (ax1, ax2):
    ax.grid(True)
ax1.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig("sectional_lift_sweep.png", dpi=150)
plt.show()