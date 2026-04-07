from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .structure import Structure


@dataclass
class LatticeCompatibility:
    """Summary of simple lattice similarity checks between two structures."""
    initial_params: dict[str, float]
    final_params: dict[str, float]
    volume_mismatch_percent: float
    parameter_differences: dict[str, float]
    strain_norm: float
    max_strain_percent: float
    warning: str | None


def lattice_parameters(lattice: np.ndarray) -> dict[str, float]:
    """Return cell lengths and angles for a 3x3 lattice matrix."""
    a_vec, b_vec, c_vec = lattice
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    c = float(np.linalg.norm(c_vec))

    def _angle(u: np.ndarray, v: np.ndarray) -> float:
        cosine = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        cosine = min(1.0, max(-1.0, cosine))
        return float(np.degrees(np.arccos(cosine)))

    return {
        "a": a,
        "b": b,
        "c": c,
        "alpha": _angle(b_vec, c_vec),
        "beta": _angle(a_vec, c_vec),
        "gamma": _angle(a_vec, b_vec),
    }


def analyze_lattice_compatibility(initial: Structure, final: Structure) -> LatticeCompatibility:
    """Compute volume mismatch, parameter deltas, and a simple strain estimate."""
    initial_params = lattice_parameters(initial.lattice)
    final_params = lattice_parameters(final.lattice)
    parameter_differences = {
        key: abs(final_params[key] - initial_params[key]) for key in initial_params.keys()
    }
    volume_mismatch_percent = abs(final.volume - initial.volume) / max(initial.volume, 1.0e-12) * 100.0
    deformation_gradient = final.lattice @ np.linalg.inv(initial.lattice)
    strain_tensor = deformation_gradient - np.eye(3)
    strain_norm = float(np.linalg.norm(strain_tensor))
    max_strain_percent = float(np.max(np.abs(strain_tensor)) * 100.0)
    warning = None
    if volume_mismatch_percent > 5.0:
        warning = f"Volume mismatch exceeds 5% ({volume_mismatch_percent:.2f}%)."
    return LatticeCompatibility(
        initial_params=initial_params,
        final_params=final_params,
        volume_mismatch_percent=volume_mismatch_percent,
        parameter_differences=parameter_differences,
        strain_norm=strain_norm,
        max_strain_percent=max_strain_percent,
        warning=warning,
    )


def ensure_compatible_atom_counts(initial: Structure, final: Structure) -> None:
    """Raise a clear error when a run is reaction-like rather than fixed-composition."""
    if initial.natoms != final.natoms:
        raise ValueError(
            f"Atom counts differ ({initial.natoms} vs {final.natoms}). "
            "This is a reaction-type transformation and requires --reaction mode (not yet implemented)."
        )
