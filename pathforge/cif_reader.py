from __future__ import annotations

from pathlib import Path

import numpy as np

from .structure import Structure


def _clean_value(text: str) -> str:
    value = text.strip().strip("'").strip('"')
    if "(" in value:
        value = value.split("(", 1)[0]
    return value


def _lattice_from_parameters(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    alpha_r = np.radians(alpha)
    beta_r = np.radians(beta)
    gamma_r = np.radians(gamma)
    cos_alpha = np.cos(alpha_r)
    cos_beta = np.cos(beta_r)
    cos_gamma = np.cos(gamma_r)
    sin_gamma = np.sin(gamma_r)

    lattice = np.zeros((3, 3), dtype=float)
    lattice[0] = [a, 0.0, 0.0]
    lattice[1] = [b * cos_gamma, b * sin_gamma, 0.0]
    cx = c * cos_beta
    cy = c * (cos_alpha - cos_beta * cos_gamma) / max(sin_gamma, 1.0e-12)
    cz_sq = max(c * c - cx * cx - cy * cy, 0.0)
    lattice[2] = [cx, cy, np.sqrt(cz_sq)]
    return lattice


def read_cif(path: str | Path) -> Structure:
    """Read a minimal CIF file with cell parameters and fractional atom coordinates."""
    lines = Path(path).read_text().splitlines()
    scalar_fields: dict[str, float] = {}
    comment = Path(path).stem

    atom_headers: list[str] = []
    atom_rows: list[list[str]] = []
    reading_atoms = False
    in_loop = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("data_"):
            comment = line[5:] or comment
            continue
        if line == "loop_":
            in_loop = True
            atom_headers = []
            atom_rows = []
            reading_atoms = False
            continue
        if line.startswith("_cell_"):
            key, value = line.split(None, 1)
            scalar_fields[key] = float(_clean_value(value))
            continue
        if in_loop and line.startswith("_"):
            atom_headers.append(line)
            if "_atom_site_fract_x" in atom_headers and "_atom_site_fract_y" in atom_headers and "_atom_site_fract_z" in atom_headers:
                reading_atoms = True
            continue
        if in_loop and reading_atoms:
            tokens = line.split()
            if len(tokens) >= len(atom_headers):
                atom_rows.append(tokens[: len(atom_headers)])

    required = [
        "_cell_length_a",
        "_cell_length_b",
        "_cell_length_c",
        "_cell_angle_alpha",
        "_cell_angle_beta",
        "_cell_angle_gamma",
    ]
    missing = [key for key in required if key not in scalar_fields]
    if missing:
        raise ValueError(f"CIF is missing required cell fields: {', '.join(missing)}")
    if not atom_headers or not atom_rows:
        raise ValueError("CIF does not contain a readable atom site loop.")

    header_map = {header: index for index, header in enumerate(atom_headers)}
    symbol_key = "_atom_site_type_symbol" if "_atom_site_type_symbol" in header_map else "_atom_site_label"
    if symbol_key not in header_map:
        raise ValueError("CIF atom loop must contain _atom_site_type_symbol or _atom_site_label.")

    lattice = _lattice_from_parameters(
        scalar_fields["_cell_length_a"],
        scalar_fields["_cell_length_b"],
        scalar_fields["_cell_length_c"],
        scalar_fields["_cell_angle_alpha"],
        scalar_fields["_cell_angle_beta"],
        scalar_fields["_cell_angle_gamma"],
    )

    species = []
    frac_coords = []
    for row in atom_rows:
        raw_symbol = _clean_value(row[header_map[symbol_key]])
        symbol = "".join(character for character in raw_symbol if character.isalpha()) or raw_symbol
        species.append(symbol)
        frac_coords.append(
            [
                float(_clean_value(row[header_map["_atom_site_fract_x"]])),
                float(_clean_value(row[header_map["_atom_site_fract_y"]])),
                float(_clean_value(row[header_map["_atom_site_fract_z"]])),
            ]
        )

    return Structure(
        lattice=lattice,
        species=species,
        frac_coords=np.array(frac_coords, dtype=float),
        comment=comment,
    )
