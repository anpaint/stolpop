"""
Plotting helpers for OptVL geometries.

These use OptVL's own mesh plotting (OVLSolver.add_mesh_plot and
OVLSolver.plot_geom_3d) but draw on axes we create, so several geometries
(e.g. baseline and optimized) can be overlaid and the figure saved to a file.
"""

import matplotlib
matplotlib.use("Agg")  # write files only, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_planforms(ovls, labels, colors, filename, show_mesh=False):
    """
    Top and front views of one or more OptVL geometries, overlaid.

    Args:
        ovls:      list of OVLSolver objects (each holds a geometry)
        labels:    legend label of each geometry
        colors:    line color of each geometry
        filename:  image file to write (e.g. "planform.png")
        show_mesh: also draw the interior vortex-lattice panels
    """
    fig, (ax_top, ax_front) = plt.subplots(2, 1, figsize=(10, 8),
                                           gridspec_kw={"height_ratios": [3, 1]})

    for ovl, color in zip(ovls, colors):
        # Top view: span (y) horizontal, x (streamwise) vertical
        ovl.add_mesh_plot(ax_top, xaxis="y", yaxis="x", color=color, show_mesh=show_mesh)
        # Front view: span (y) horizontal, z vertical
        ovl.add_mesh_plot(ax_front, xaxis="y", yaxis="z", color=color, show_mesh=show_mesh)

    ax_top.set_title("Top view")
    ax_top.set_xlabel("y [m]")
    ax_top.set_ylabel("x [m]")
    ax_top.set_aspect("equal")
    ax_top.invert_yaxis()  # nose up

    ax_front.set_title("Front view")
    ax_front.set_xlabel("y [m]")
    ax_front.set_ylabel("z [m]")
    ax_front.set_aspect("equal")

    # add_mesh_plot does not label its lines, so build the legend by hand
    handles = [Line2D([0], [0], color=c, label=l) for c, l in zip(colors, labels)]
    ax_top.legend(handles=handles, loc="lower right")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_sectional_cl(surfaces, filename):
    """
    Spanwise strip cl of the cruise and low speed conditions, one panel per surface.

    Args:
        surfaces: list of dicts, one per panel, with keys
                    "name"      : panel title (e.g. "Wing")
                    "y_cruise"  : strip y locations, cruise         [m]
                    "cl_cruise" : strip cl, cruise
                    "y_low"     : strip y locations, low speed      [m]
                    "cl_low"    : strip cl, low speed
                    "cl_max"    : section cl_max at low speed (optional)
                    "cl_min"    : section cl_min at low speed (optional)
        filename: image file to write
    """
    fig, axes = plt.subplots(len(surfaces), 1, figsize=(9, 4 * len(surfaces)), squeeze=False)

    for ax, s in zip(axes[:, 0], surfaces):
        ax.plot(s["y_cruise"], s["cl_cruise"], "o-", color="tab:blue", ms=4, label="cruise")
        ax.plot(s["y_low"], s["cl_low"], "o-", color="tab:red", ms=4, label="low speed")

        # Section limits from the stall-margin (critical sections) check
        if s.get("cl_max") is not None:
            ax.plot(s["y_low"], s["cl_max"], "--", color="black", label=r"$c_{l,max}$ (low speed)")
        if s.get("cl_min") is not None:
            ax.plot(s["y_low"], s["cl_min"], ":", color="black", label=r"$c_{l,min}$ (low speed)")

        ax.set_title(f"{s['name']}: sectional lift coefficient")
        ax.set_xlabel("y [m]")
        ax.set_ylabel(r"$c_l$")
        ax.set_xlim(left=0.0)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_cg(ovl, x_cg, x_np, components, filename):
    """
    Top view of one geometry with the airplane CG, the neutral point and the
    CG of each mass component.

    Args:
        ovl:        OVLSolver holding the geometry
        x_cg:       airplane CG [m]
        x_np:       neutral point [m]
        components: {name: (x_cg [m], mass [kg] or None)}, drawn on the centerline
        filename:   image file to write
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ovl.add_mesh_plot(ax, xaxis="y", yaxis="x", color="tab:gray", show_mesh=False)

    # Airplane CG and neutral point as lines across the span
    ax.axhline(x_cg, color="tab:red", lw=1.5, label=f"CG  x = {x_cg:.3f} m")
    ax.axhline(x_np, color="tab:green", lw=1.5, ls="--", label=f"neutral point  x = {x_np:.3f} m")

    # Component CGs on the centerline
    markers = ["s", "^", "D", "v", "P"]
    for (name, (x, mass)), marker in zip(components.items(), markers):
        text = f"{name}  x = {x:.3f} m" + (f", {mass:.1f} kg" if mass is not None else "")
        ax.plot(0.0, x, marker, ms=9, mec="black", label=text)

    ax.set_title(f"CG and neutral point (static margin = (x_np - x_cg) / Cref)")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.set_aspect("equal")
    ax.invert_yaxis()  # nose up
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_geometry_3d(ovl, filename):
    """
    3D view of one OptVL geometry (OptVL's plot_geom_3d on our own axis).
    """
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    ovl.plot_geom_3d(axes=ax)
    ax.set_aspect("equal")
    ax.set_axis_off()

    fig.savefig(filename, dpi=200)
    plt.close(fig)
