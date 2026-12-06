"""
Put the chosen airfoils into an AVL geometry file.

OptVL only knows the airfoils written in the .avl file (NACA / AFILE keywords);
the airfoils in stol_options otherwise only reach NeuralFoil. geo_file_with_airfoils()
writes a temporary copy of the .avl file in which every section of the named
surfaces uses the given airfoil, so the vortex lattice camber matches the airfoil
NeuralFoil analyzes. OptVL then loads that copy the normal way.

    NACA 4-digit airfoils (name "naca2412", "NACA 4412", ...)  -> NACA keyword
    any other asb.Airfoil (coordinates)                         -> AFILE keyword,
                                                                   coordinates written
                                                                   next to the copy
"""

import re
import tempfile
from pathlib import Path

import aerosandbox as asb

COMMENT = ("#", "!")
AIRFOIL_KEYWORDS = ("NACA", "AFIL", "AIRF")  # AVL matches keywords on their first 4 letters


def _naca4_digits(airfoil: asb.Airfoil):
    """'2412' for a NACA 4-digit airfoil, otherwise None."""
    match = re.fullmatch(r"naca\s*(\d{4})", airfoil.name.strip().lower())
    return match.group(1) if match else None


def _is_data(line):
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith(COMMENT)


def _keyword(line):
    return line.strip()[:4].upper()


def geo_file_with_airfoils(geo_file, airfoils: dict, out_dir=None) -> str:
    """
    Copy of geo_file with every section of each surface in airfoils using that airfoil.

    geo_file : path of the .avl file
    airfoils : {surface name in the .avl file: asb.Airfoil}, e.g. {"Wing": af_wing, "Tail": af_tail}
    out_dir  : folder for the copy (default: a new temporary folder)

    Returns the path of the copy (str). Raises ValueError if a surface is not in the
    file or one of its sections uses inline AIRFOIL coordinates (not handled).
    """
    geo_file = Path(geo_file)
    out_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="stolpop_avl_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # AVL lines for each surface's airfoil
    spec = {}
    for surf, airfoil in airfoils.items():
        digits = _naca4_digits(airfoil)
        if digits is not None:
            spec[surf] = ["NACA\n", f"{digits}\n"]
        else:
            # Coordinates only: OptVL's AFILE reader gives "File READ error" on a
            # file that starts with the airfoil name line (as asb's write_dat writes)
            dat = out_dir / f"{surf.lower()}_{airfoil.name.replace(' ', '_')}.dat"
            with open(dat, "w", newline="\n") as fid:
                fid.writelines(f"{x:.6f} {y:.6f}\n" for x, y in airfoil.coordinates)
            spec[surf] = ["AFILE\n", f"{dat.as_posix()}\n"]

    lines = geo_file.read_text().splitlines(keepends=True)
    out = []
    surface = None
    found = set()
    i = 0
    while i < len(lines):
        line = lines[i]
        key = _keyword(line) if _is_data(line) else None

        if key == "SURF":
            # The surface name is the next data line
            out.append(line)
            i += 1
            while not _is_data(lines[i]):
                out.append(lines[i])
                i += 1
            surface = lines[i].strip()
            out.append(lines[i])
            i += 1
            continue

        if key == "SECT" and surface in spec:
            # SECTION keyword + its data line, then this surface's airfoil
            out.append(line)
            i += 1
            while not _is_data(lines[i]):
                out.append(lines[i])
                i += 1
            out.append(lines[i])
            out.extend(spec[surface])
            found.add(surface)
            i += 1
            continue

        if key in AIRFOIL_KEYWORDS and surface in spec:
            if key == "AIRF":
                raise ValueError(f"{geo_file}: surface {surface} uses inline AIRFOIL coordinates; not handled")
            # Drop the old NACA / AFILE keyword and its data line
            i += 1
            while not _is_data(lines[i]):
                i += 1
            i += 1
            continue

        out.append(line)
        i += 1

    missing = set(spec) - found
    if missing:
        raise ValueError(f"{geo_file}: no sections found for surface(s) {sorted(missing)}")

    copy = out_dir / f"{geo_file.stem}_airfoils{geo_file.suffix}"
    copy.write_text("".join(out))
    return str(copy)
