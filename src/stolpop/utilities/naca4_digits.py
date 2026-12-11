import re

import aerosandbox as asb


def _naca4_digits(airfoil: asb.Airfoil):
    """'2412' for a NACA 4-digit airfoil, otherwise None."""
    match = re.fullmatch(r"naca\s*(\d{4})", airfoil.name.strip().lower())
    return match.group(1) if match else None
