import numpy as np
import neuralfoil as nf
import aerosandbox as asb    


def section_cd(shapes, Re_l, chords, cls, alpha_grid, neuralfoil_options):
    """
    shapes: list of (Airfoil, boolean strip mask). One batched NeuralFoil call per shape.
    Returns CD of each strip at its own cl, read from the pre-stall branch of the polar.
    """

    cd_out = np.full(len(chords), np.nan)
    for af, mask in shapes:
        if not mask.any():
            continue
        c = chords[mask]
        aero = nf.get_aero_from_coordinates(
            coordinates=af.coordinates,
            alpha=np.tile(alpha_grid, len(c)),
            Re=np.repeat(Re_l * c, len(alpha_grid)),
            model_size=neuralfoil_options["model_size"], n_crit=neuralfoil_options["n_crit"],
        )
        cl_p = np.asarray(aero["CL"]).reshape(len(c), len(alpha_grid))
        cd_p = np.asarray(aero["CD"]).reshape(len(c), len(alpha_grid))
        vals = []
        for cl_row, cd_row, cl_t in zip(cl_p, cd_p, cls[mask]):
            k = np.argmax(cl_row)  # keep the pre-stall branch so cl is single-valued
            vals.append(np.interp(cl_t, cl_row[: k + 1], cd_row[: k + 1]))
        cd_out[mask] = vals
        
    return cd_out