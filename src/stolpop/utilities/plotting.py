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
from matplotlib.patches import Polygon
import numpy as np



def read_avl(path):
    with open(path) as f:
        lines = [s for s in (l.split("!")[0].strip() for l in f) if s and s[0] != "#"]
    surfaces = []
    for i, line in enumerate(lines):
        key = line.upper()[:4]
        if key == "SURF":
            s = {"sec": [], "scale": np.ones(3), "shift": np.zeros(3), "mirror": None}
            surfaces.append(s)
        elif key == "SCAL":
            s["scale"] = np.array(lines[i + 1].split()[:3], float)
        elif key == "TRAN":
            s["shift"] = np.array(lines[i + 1].split()[:3], float)
        elif key == "YDUP":
            s["mirror"] = float(lines[i + 1].split()[0])
        elif key == "SECT":
            v = np.array(lines[i + 1].split()[:4], float)  # Xle Yle Zle Chord
            s["sec"].append({"le": v[:3], "c": v[3], "ctrl": {}})
        elif key == "CONT":
            t = lines[i + 1].split()  # name gain Xhinge ...
            s["sec"][-1]["ctrl"][t[0]] = float(t[2])
    return surfaces

# def plot_planforms(ovls, labels, colors, filename, show_mesh=False):
#     """
#     Top and front views of one or more OptVL geometries, overlaid.

#     Args:
#         ovls:      list of OVLSolver objects (each holds a geometry)
#         labels:    legend label of each geometry
#         colors:    line color of each geometry
#         filename:  image file to write (e.g. "planform.png")
#         show_mesh: also draw the interior vortex-lattice panels
#     """
#     fig, (ax_top, ax_front) = plt.subplots(2, 1, figsize=(10, 8),
#                                            gridspec_kw={"height_ratios": [3, 1]})

#     for ovl, color in zip(ovls, colors):
#         # Top view: span (y) horizontal, x (streamwise) vertical
#         ovl.add_mesh_plot(ax_top, xaxis="y", yaxis="x", color=color, show_mesh=show_mesh)
#         # Front view: span (y) horizontal, z vertical
#         ovl.add_mesh_plot(ax_front, xaxis="y", yaxis="z", color=color, show_mesh=show_mesh)

#     ax_top.set_title("Top view")
#     ax_top.set_xlabel("y [m]")
#     ax_top.set_ylabel("x [m]")
#     ax_top.set_aspect("equal")
#     ax_top.invert_yaxis()  # nose up

#     ax_front.set_title("Front view")
#     ax_front.set_xlabel("y [m]")
#     ax_front.set_ylabel("z [m]")
#     ax_front.set_aspect("equal")

#     # add_mesh_plot does not label its lines, so build the legend by hand
#     handles = [Line2D([0], [0], color=c, label=l) for c, l in zip(colors, labels)]
#     ax_top.legend(handles=handles, loc="lower right")

#     fig.tight_layout()
#     fig.savefig(filename, dpi=200)
#     plt.close(fig)




def plot_planforms(ovls, x_cg, x_np, labels, colors, filename, show_mesh=False, control_file=None):
    """
    Top and front views of one or more OptVL geometries, overlaid.

    Args:
        ovls:         list of OVLSolver objects (each holds a geometry)
        labels:       legend label of each geometry
        colors:       line color of each geometry
        filename:     image file to write (e.g. "planform.png")
        show_mesh:    also draw the interior vortex-lattice panels
        control_file: .avl file whose control surfaces and hinges are drawn
    """
    fig, (ax_top, ax_front) = plt.subplots(2, 1, figsize=(10, 8),
                                           gridspec_kw={"height_ratios": [3, 1]})

    for ovl, color in zip(ovls, colors):
        # Top view: span (y) horizontal, x (streamwise) vertical
        ovl.add_mesh_plot(ax_top, xaxis="y", yaxis="x", color=color, show_mesh=show_mesh)
        # Front view: span (y) horizontal, z vertical
        ovl.add_mesh_plot(ax_front, xaxis="y", yaxis="z", color=color, show_mesh=show_mesh)

    # add_mesh_plot does not label its lines, so build the legend by hand
    handles = [Line2D([0], [0], color=c, label=l) for c, l in zip(colors, labels)]

    # Control surfaces (shaded) and hinge lines (dashed)
    if control_file is not None:
        ctrl_colors = {}
        for s in read_avl(control_file):
            for a, b in zip(s["sec"][:-1], s["sec"][1:]):
                for name in a["ctrl"].keys() & b["ctrl"].keys():
                    if name not in ctrl_colors:
                        ctrl_colors[name] = f"C{len(ctrl_colors) + 1}"
                        handles.append(Polygon([[0, 0]], color=ctrl_colors[name],
                                               alpha=0.35, label=f"{name}"))
                    color = ctrl_colors[name]

                    hinge, edge = [], []
                    for sec in (a, b):
                        le = sec["le"] * s["scale"] + s["shift"]
                        c = sec["c"] * s["scale"][0]
                        xh = sec["ctrl"][name]
                        hinge.append([le[1], le[0] + abs(xh) * c])
                        # positive Xhinge: trailing-edge device; negative: leading-edge
                        edge.append([le[1], le[0] + (c if xh >= 0 else 0)])

                    sides = [(hinge, edge)]
                    if s["mirror"] is not None:
                        flip = lambda pts: [[2 * s["mirror"] - y, x] for y, x in pts]
                        sides.append((flip(hinge), flip(edge)))

                    for h, e in sides:
                        ax_top.add_patch(Polygon(h + e[::-1], color=color, alpha=0.35, zorder=5))
                        ax_top.plot([p[0] for p in h], [p[1] for p in h],
                                    "--", color=color, lw=1.8, zorder=6)
                        
    
    cg_color = "coral"
    np_color = "cornflowerblue"

    ax_top.scatter(0, x_cg, marker="o", s=140, color=cg_color, zorder=7)
    ax_top.scatter(0, x_np, marker="o", s=140, color=np_color, zorder=7)

    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=cg_color,
                          markeredgecolor=cg_color, markersize=12,
                          label=f"CG  $x={x_cg:.3f}$ m"))
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor=np_color,
                          markeredgecolor=np_color, markersize=12,
                          label=f"Neutral Point  $x={x_np:.3f}$ m"))   
    
    ax_top.set_title("Top view")
    ax_top.set_xlabel("$y$ [m]")
    ax_top.set_ylabel("$x$ [m]")
    ax_top.set_aspect("equal")
    ax_top.invert_yaxis()  # nose up

    ax_front.set_title("Front view")
    ax_front.set_xlabel("$y$ [m]")
    ax_front.set_ylabel("$z$ [m]")
    ax_front.set_aspect("equal")

    ax_top.legend(handles=handles, loc="lower right")

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)




def plot_sectional_cl(surfaces, filename):
    """
    Spanwise strip cl of the cruise and low speed conditions, one panel per surface.
    The half-span data is mirrored about the plane of symmetry to show the full span.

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

    def mirror(y, v):
        """Half-span data -> full span: eta = y / y_max, duplicated onto -eta."""
        y, v = np.ravel(y), np.ravel(v)
        order = np.argsort(y)
        eta, v = y[order] / max(y), v[order]
        return np.concatenate([-eta[::-1], eta]), np.concatenate([v[::-1], v])

    for ax, s in zip(axes[:, 0], surfaces):
        ax.plot(*mirror(s["y_cruise"], s["cl_cruise"]), color="cornflowerblue", ms=4, label="Cruise")
        ax.plot(*mirror(s["y_low"],    s["cl_low"]),    color="coral",          ms=4, label="Lowspeed")

        # Section limits from the stall-margin (critical sections) check
        if s.get("cl_max") is not None:
            ax.plot(*mirror(s["y_low"], s["cl_max"]), "--", color="black", label=r"$c_{l,max}$ (Lowspeed)")
        if s.get("cl_min") is not None:
            ax.plot(*mirror(s["y_low"], s["cl_min"]), ":", color="black", label=r"$c_{l,min}$ (Lowspeed)")
        ax.set_title(f"{s['name']} Sectional Lift Coefficient")
        ax.set_xlabel(r"$\eta$")
        ax.set_ylabel(r"$c_l$")
        ax.set_xlim(-1.0, 1.0)
        ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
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
    # ax.axhline(x_cg, color="coral", lw=1.5, label=f"CG  $x={x_cg:.3f}$ m")
    # ax.axhline(x_np, color="cornflowerblue", lw=1.5, ls="--", label=f"Neutral Point  $x={x_np:.3f}$ m")

    # Component CGs on the centerline
    markers = ["s", "^", "D", "v", "P"]
    for (name, (x, mass)), marker in zip(components.items(), markers):
        text = f"{name}  $x={x:.3f}$ m" + (f", {mass:.1f} kg" if mass is not None else "")
        ax.plot(0.0, x, marker, ms=9, label=text)

    ax.set_xlabel("$y$ [m]")
    ax.set_ylabel("$x$ [m]")
    ax.set_aspect("equal")
    ax.invert_yaxis()  # nose up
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




def plot_incidence(ovls, labels, colors, filename, surfaces=("Wing", "Tail")):
    """
    Spanwise section incidence of one or more OptVL geometries, one panel per surface.

    Args:
        ovls:     list of OVLSolver objects (each holds a geometry)
        labels:   legend label of each geometry
        colors:   line color of each geometry
        filename: image file to write (e.g. "incidence.png")
        surfaces: names of the surfaces to plot
    """
    fig, axes = plt.subplots(len(surfaces), 1, figsize=(9, 4 * len(surfaces)), squeeze=False)

    for ax, surf_name in zip(axes[:, 0], surfaces):
        for ovl, label, color in zip(ovls, labels, colors):
            y = np.atleast_1d(ovl.get_surface_param(surf_name, "yles"))
            ainc = np.atleast_1d(ovl.get_surface_param(surf_name, "aincs"))
            # Surface-wide incidence (ANGLE in the .avl file)
            angle = np.atleast_1d(ovl.get_surface_param(surf_name, "angle"))[0]

            ax.plot(y/max(y), ainc + angle, "o-", color=color, ms=4, label=label)

        ax.set_title(f"{surf_name}: section incidence")
        ax.set_xlabel("$\eta$")
        ax.set_ylabel("Incidence [deg]")
        ax.set_xlim(left=0.0)
        ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)




def convergence_history(recorder_file):
    """
    Objective and constraint violation of every major iteration, from the driver recorder.

    A major iteration is a point where the optimizer asked for gradients. The driver
    must record derivatives (recording_options["record_derivatives"] = True); OpenMDAO
    stores the gradient of the point of driver case k under case k+1, so the major
    iterates are the cases just before the ones that carry derivatives. The last
    driver case (the final design) is always included. Without recorded derivatives
    every function evaluation (line-search points included) is returned instead.

    Returns:
        dict with
            "major"     : True if these are major iterations, False if all evaluations
            "objective" : {name: array of unscaled objective values}
            "violation" : array, largest constraint violation (driver-scaled units, 0 = feasible)
            "f_all"     : unscaled objective of every function evaluation
    """
    import openmdao.api as om

    reader = om.CaseReader(str(recorder_file))
    case_ids = reader.list_cases("driver", recurse=False, out_stream=None)
    cases = [reader.get_case(cid) for cid in case_ids]

    # Major iterates: the case before every case that carries derivatives, plus the last
    has_derivs = [c.derivatives is not None for c in cases]
    major = any(has_derivs)
    if major:
        idx = sorted({k - 1 for k, d in enumerate(has_derivs) if d and k > 0} | {len(cases) - 1})
    else:
        idx = list(range(len(cases)))

    # Constraint bounds, stored in driver-scaled units and keyed by source name
    bounds = {}
    for meta in reader.problem_metadata["responses"].values():
        if meta["type"] == "con":
            bounds[meta["name"]] = (meta["lower"], meta["upper"], meta["equals"])

    def violation(case):
        worst = 0.0
        for name, value in case.get_constraints(scaled=True).items():
            lower, upper, equals = bounds.get(name, (None, None, None))
            value = np.atleast_1d(value)
            if equals is not None:
                worst = max(worst, np.max(np.abs(value - equals)))
            if lower is not None and lower > -1e29:
                worst = max(worst, np.max(lower - value))
            if upper is not None and upper < 1e29:
                worst = max(worst, np.max(value - upper))
        return worst

    obj_names = list(cases[0].get_objectives(scaled=False).keys())
    return {
        "major": major,
        "objective": {n: np.array([cases[i].get_objectives(scaled=False)[n][0] for i in idx])
                      for n in obj_names},
        "violation": np.array([violation(cases[i]) for i in idx]),
        "f_all": np.array([c.get_objectives(scaled=False)[obj_names[0]][0] for c in cases]),
    }


def plot_convergence(recorder_file, filename):
    """
    Convergence history: objective (top) and largest constraint violation (bottom)
    vs major iteration, read from the driver's SqliteRecorder file.

    Args:
        recorder_file: the driver's .sql file
        filename:      image file to write
    """
    h = convergence_history(recorder_file)
    xlabel = "Major Iteration" if h["major"] else "Function Evaluation"

    fig, ax_obj = plt.subplots(figsize=(8, 7))

    for name, values in h["objective"].items():
        it = np.arange(len(values))
        ax_obj.semilogy(it, values, "o-", color="cornflowerblue", ms=4, label=name)
        ax_obj.annotate(f"{values[-1]:.4g}", (it[-1], values[-1]), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax_obj.set_ylabel("Objective [m]")
    ax_obj.set_xlabel(xlabel)

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)
