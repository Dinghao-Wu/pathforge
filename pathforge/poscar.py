from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from .structure import Structure


def _is_float_triplet(text: str) -> bool:
    parts = text.split()
    if len(parts) < 3:
        return False
    try:
        [float(value) for value in parts[:3]]
    except ValueError:
        return False
    return True


def read_poscar(path: str | Path) -> Structure:
    """Read a VASP POSCAR/CONTCAR-style structure file into a Structure object."""
    lines = Path(path).read_text().splitlines()
    if len(lines) < 8:
        raise ValueError(f"POSCAR file is too short: {path}")

    comment = lines[0].strip() or "PathForge structure"
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(value) for value in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    lattice *= scale

    symbol_line = lines[5].split()
    count_line = lines[6].split()
    if not count_line or not count_line[0].isdigit():
        raise ValueError("POSCAR parser expects species names on line 6 and counts on line 7.")

    counts = [int(value) for value in count_line]
    species: List[str] = []
    for symbol, count in zip(symbol_line, counts):
        species.extend([symbol] * count)

    cursor = 7
    if lines[cursor].strip().lower().startswith("s"):
        cursor += 1

    coord_mode = lines[cursor].strip().lower()
    cursor += 1
    direct = coord_mode.startswith("d")
    if not direct and not coord_mode.startswith("c"):
        raise ValueError(f"Unsupported coordinate mode in POSCAR: {lines[cursor - 1]}")

    coords = []
    for line in lines[cursor : cursor + len(species)]:
        if not _is_float_triplet(line):
            raise ValueError("Failed to parse coordinates from POSCAR.")
        coords.append([float(value) for value in line.split()[:3]])

    coord_array = np.array(coords, dtype=float)
    if direct:
        frac_coords = coord_array
    else:
        frac_coords = coord_array @ np.linalg.inv(lattice)

    return Structure(lattice=lattice, species=species, frac_coords=frac_coords, comment=comment)


def write_poscar(structure: Structure, path: str | Path) -> None:
    """Write a Structure object to a POSCAR file using direct coordinates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped_symbols: List[str] = []
    grouped_counts: List[int] = []
    for symbol in structure.species:
        if grouped_symbols and grouped_symbols[-1] == symbol:
            grouped_counts[-1] += 1
        else:
            grouped_symbols.append(symbol)
            grouped_counts.append(1)

    lines = [structure.comment, "1.0"]
    for row in structure.lattice:
        lines.append("  " + "  ".join(f"{value: .10f}" for value in row))
    lines.append("  " + "  ".join(grouped_symbols))
    lines.append("  " + "  ".join(str(count) for count in grouped_counts))
    lines.append("Direct")
    for row in np.mod(structure.frac_coords, 1.0):
        lines.append("  " + "  ".join(f"{value: .10f}" for value in row))
    path.write_text("\n".join(lines) + "\n")
