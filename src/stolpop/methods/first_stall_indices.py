import numpy as np


def first_stall_indices(cl_curve: np.ndarray, alpha_grid: np.ndarray, drop_tol: float = 0.02) -> tuple[int, int]:
    """
    Grid indices of the FIRST negative and positive stall of one lift curve.

    Positive stall is first Cl after a drop of drop_tol
    """
    cl_curve = np.real(cl_curve)  # decide on the real part (complex step)

    i_start = int(np.argmin(np.abs(alpha_grid)))  # grid point closest to alpha = 0

    # Positive stall
    i_pos = i_start
    for i in range(i_start, len(cl_curve)):
        if cl_curve[i] > cl_curve[i_pos]:
            i_pos = i
        elif cl_curve[i] < cl_curve[i_pos] - drop_tol:
            break

    # Negative stall
    i_neg = i_start
    for i in range(i_start, -1, -1):
        if cl_curve[i] < cl_curve[i_neg]:
            i_neg = i
        elif cl_curve[i] > cl_curve[i_neg] + drop_tol:
            break

    return i_neg, i_pos
