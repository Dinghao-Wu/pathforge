from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


def _as_array3x3(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3):
        raise ValueError(f"Expected a 3x3 lattice matrix, got shape {array.shape}.")
    return array


def _as_frac_coords(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"Expected an Nx3 coordinate matrix, got shape {array.shape}.")
    return array


@dataclass(frozen=True)
class Structure:
    """In-memory crystal structure with lattice, species list, and fractional coordinates."""
    lattice: np.ndarray
    species: List[str]
    frac_coords: np.ndarray
    comment: str = "PathForge structure"

    def __post_init__(self) -> None:
        lattice = _as_array3x3(self.lattice)
        frac_coords = _as_frac_coords(self.frac_coords)
        if len(self.species) != len(frac_coords):
            raise ValueError("Species and coordinate lengths do not match.")
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "frac_coords", frac_coords)

    @property
    def natoms(self) -> int:
        return len(self.species)

    @property
    def cart_coords(self) -> np.ndarray:
        return self.frac_coords @ self.lattice

    @property
    def composition(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for specie in self.species:
            counts[specie] = counts.get(specie, 0) + 1
        return counts

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    @property
    def formula(self) -> str:
        parts = []
        for specie, count in sorted(self.composition.items()):
            parts.append(f"{specie}{count}")
        return "".join(parts)

    def wrapped(self) -> "Structure":
        """Return a copy with fractional coordinates wrapped into the [0, 1) interval."""
        return Structure(
            lattice=self.lattice.copy(),
            species=list(self.species),
            frac_coords=np.mod(self.frac_coords, 1.0),
            comment=self.comment,
        )

    def reorder(self, indices: List[int]) -> "Structure":
        """Return a copy with atoms reordered according to the provided index list."""
        if len(indices) != self.natoms:
            raise ValueError("Reorder indices must cover every atom exactly once.")
        if sorted(indices) != list(range(self.natoms)):
            raise ValueError("Reorder indices must be a valid permutation of 0..N-1 (no duplicates).")
        return Structure(
            lattice=self.lattice.copy(),
            species=[self.species[index] for index in indices],
            frac_coords=self.frac_coords[indices].copy(),
            comment=self.comment,
        )

    def interpolate(self, other: "Structure", t: float) -> "Structure":
        """Linearly interpolate lattice and fractional coordinates against another structure."""
        if self.natoms != other.natoms:
            raise ValueError("Interpolation requires equal atom counts.")
        lattice = (1.0 - t) * self.lattice + t * other.lattice
        frac_coords = (1.0 - t) * self.frac_coords + t * other.frac_coords
        return Structure(
            lattice=lattice,
            species=list(self.species),
            frac_coords=frac_coords,
            comment=f"Interpolated image t={t:.3f}",
        )
