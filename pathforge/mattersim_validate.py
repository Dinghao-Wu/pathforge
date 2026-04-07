from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .poscar import read_poscar, write_poscar
from .structure import Structure


class MatterSimUnavailableError(RuntimeError):
    """Raised when optional MatterSim validation dependencies are unavailable."""


@dataclass
class MatterSimValidationConfig:
    device: str = "cpu"
    checkpoint: str | None = None
    top_n: int = 2
    relax_steps: int = 200
    optimizer: str = "BFGS"
    cell_filter: str = "ExpCellFilter"
    constrain_symmetry: bool = False


@dataclass
class SinglePointResult:
    energy_ev: float
    energy_per_atom_ev: float
    max_force_ev_per_a: float
    stress_ev_per_a3: list[list[float]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelaxationResult:
    structure: Structure
    steps: int
    energy_ev: float
    energy_per_atom_ev: float
    max_force_ev_per_a: float
    rmsd_from_input: float
    max_displacement: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ValidationBackend(Protocol):
    def single_point(self, structure: Structure) -> SinglePointResult:
        ...

    def relax(self, structure: Structure, config: MatterSimValidationConfig) -> RelaxationResult:
        ...


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _cartesian_displacements(initial: Structure, final: Structure) -> np.ndarray:
    if initial.composition != final.composition or initial.natoms != final.natoms:
        raise ValueError("Relaxation displacement metrics require equal-composition structures.")
    delta = final.cart_coords - initial.cart_coords
    return delta


def _compute_relaxation_metrics(initial: Structure, final: Structure) -> tuple[float, float]:
    displacements = _cartesian_displacements(initial, final)
    norms = np.linalg.norm(displacements, axis=1)
    if norms.size == 0:
        return 0.0, 0.0
    return float(np.sqrt(np.mean(norms**2))), float(np.max(norms))


def _structure_to_ase_atoms(structure: Structure):
    try:
        from ase import Atoms
    except ImportError as exc:
        raise MatterSimUnavailableError(
            "MatterSim validation requires the optional ASE dependency. Install `ase` before running `validate-mattersim`."
        ) from exc

    return Atoms(
        symbols=structure.species,
        scaled_positions=np.mod(structure.frac_coords, 1.0),
        cell=structure.lattice,
        pbc=True,
    )


def _ase_atoms_to_structure(atoms, comment: str) -> Structure:
    return Structure(
        lattice=np.array(atoms.cell.array, dtype=float),
        species=list(atoms.get_chemical_symbols()),
        frac_coords=np.array(atoms.get_scaled_positions(wrap=False), dtype=float),
        comment=comment,
    )


def _extract_relaxed_atoms(result: Any, fallback_atoms) -> tuple[Any, int | None, dict[str, Any]]:
    metadata: dict[str, Any] = {}
    if isinstance(result, dict):
        metadata = {key: value for key, value in result.items() if key not in {"atoms", "relaxed_atoms", "final_atoms", "structure", "relaxed_structure"}}
        for key in ("atoms", "relaxed_atoms", "final_atoms", "structure", "relaxed_structure"):
            candidate = result.get(key)
            if candidate is not None and hasattr(candidate, "get_positions"):
                steps = result.get("steps") or result.get("nsteps")
                return candidate, int(steps) if steps is not None else None, metadata
    for attr in ("atoms", "relaxed_atoms", "final_atoms", "structure", "relaxed_structure"):
        candidate = getattr(result, attr, None)
        if candidate is not None and hasattr(candidate, "get_positions"):
            steps = getattr(result, "steps", None)
            if steps is None:
                steps = getattr(result, "nsteps", None)
            extra = {}
            if hasattr(result, "__dict__"):
                extra = {
                    key: value
                    for key, value in vars(result).items()
                    if key not in {attr, "atoms", "relaxed_atoms", "final_atoms", "structure", "relaxed_structure"}
                }
            return candidate, int(steps) if steps is not None else None, extra
    if hasattr(result, "get_positions"):
        return result, None, metadata
    return fallback_atoms, None, metadata


class _MatterSimBackend:
    def __init__(self, config: MatterSimValidationConfig):
        try:
            from mattersim.applications.relax import Relaxer
            from mattersim.forcefield.potential import MatterSimCalculator
        except ImportError as exc:
            raise MatterSimUnavailableError(
                "MatterSim validation requires the optional `mattersim` package. Install MatterSim before running `validate-mattersim`."
            ) from exc

        kwargs: dict[str, Any] = {"device": config.device}
        if config.checkpoint:
            kwargs["load_path"] = config.checkpoint
        self._calculator = MatterSimCalculator(**kwargs)
        self._relaxer = Relaxer(
            optimizer=config.optimizer,
            filter=config.cell_filter,
            constrain_symmetry=config.constrain_symmetry,
        )
        self._config = config

    def single_point(self, structure: Structure) -> SinglePointResult:
        atoms = _structure_to_ase_atoms(structure)
        atoms.calc = self._calculator
        energy = float(atoms.get_potential_energy())
        forces = np.array(atoms.get_forces(), dtype=float)
        max_force = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
        try:
            stress = np.array(atoms.get_stress(voigt=False), dtype=float)
            stress_payload: list[list[float]] | None = stress.tolist()
        except Exception:
            stress_payload = None
        return SinglePointResult(
            energy_ev=energy,
            energy_per_atom_ev=energy / max(structure.natoms, 1),
            max_force_ev_per_a=max_force,
            stress_ev_per_a3=stress_payload,
            metadata={"device": self._config.device, "checkpoint": self._config.checkpoint},
        )

    def relax(self, structure: Structure, config: MatterSimValidationConfig) -> RelaxationResult:
        atoms = _structure_to_ase_atoms(structure)
        atoms.calc = self._calculator
        result = self._relaxer.relax(atoms, steps=config.relax_steps)
        relaxed_atoms, steps, metadata = _extract_relaxed_atoms(result, atoms)
        relaxed_atoms.calc = self._calculator
        relaxed_structure = _ase_atoms_to_structure(relaxed_atoms, comment=f"{structure.comment} (MatterSim relaxed)")
        energy = float(relaxed_atoms.get_potential_energy())
        forces = np.array(relaxed_atoms.get_forces(), dtype=float)
        max_force = float(np.max(np.linalg.norm(forces, axis=1))) if len(forces) else 0.0
        rmsd, max_disp = _compute_relaxation_metrics(structure, relaxed_structure)
        return RelaxationResult(
            structure=relaxed_structure,
            steps=int(steps if steps is not None else config.relax_steps),
            energy_ev=energy,
            energy_per_atom_ev=energy / max(relaxed_structure.natoms, 1),
            max_force_ev_per_a=max_force,
            rmsd_from_input=rmsd,
            max_displacement=max_disp,
            metadata={"device": config.device, "checkpoint": config.checkpoint, **metadata},
        )


def load_mattersim_backend(config: MatterSimValidationConfig | None = None) -> ValidationBackend:
    """Load the optional MatterSim validation backend."""
    return _MatterSimBackend(config or MatterSimValidationConfig())


def evaluate_structure_single_point(structure: Structure, backend: ValidationBackend) -> SinglePointResult:
    """Evaluate a single structure with a validation backend."""
    return backend.single_point(structure)


def relax_structure_with_mattersim(
    structure: Structure,
    backend: ValidationBackend,
    config: MatterSimValidationConfig,
) -> RelaxationResult:
    """Relax a structure with the configured validation backend."""
    return backend.relax(structure, config)


def validate_segment_directory(
    segment_dir: str | Path,
    config: MatterSimValidationConfig,
    *,
    backend: ValidationBackend | None = None,
) -> dict[str, Any]:
    """Validate one exported reaction segment using MatterSim-style single-point and relaxation passes."""
    segment_dir = Path(segment_dir)
    manifest_path = segment_dir / "validation_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Validation manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    initial = read_poscar(segment_dir / "initial" / "POSCAR")
    final = read_poscar(segment_dir / "final" / "POSCAR")
    backend = backend or load_mattersim_backend(config)

    initial_single = evaluate_structure_single_point(initial, backend)
    final_single = evaluate_structure_single_point(final, backend)
    initial_relaxed = relax_structure_with_mattersim(initial, backend, config)
    final_relaxed = relax_structure_with_mattersim(final, backend, config)

    def _single_point_payload(result: SinglePointResult) -> dict[str, Any]:
        return {
            "energy_ev": result.energy_ev,
            "energy_per_atom_ev": result.energy_per_atom_ev,
            "max_force_ev_per_a": result.max_force_ev_per_a,
            "stress_ev_per_a3": result.stress_ev_per_a3,
            "metadata": result.metadata,
        }

    def _relax_payload(result: RelaxationResult) -> dict[str, Any]:
        return {
            "steps": result.steps,
            "energy_ev": result.energy_ev,
            "energy_per_atom_ev": result.energy_per_atom_ev,
            "max_force_ev_per_a": result.max_force_ev_per_a,
            "rmsd_from_input": result.rmsd_from_input,
            "max_displacement": result.max_displacement,
            "metadata": result.metadata,
        }

    mattersim_dir = segment_dir / "mattersim"
    (mattersim_dir / "initial_relaxed").mkdir(parents=True, exist_ok=True)
    (mattersim_dir / "final_relaxed").mkdir(parents=True, exist_ok=True)
    write_poscar(initial_relaxed.structure, mattersim_dir / "initial_relaxed" / "POSCAR")
    write_poscar(final_relaxed.structure, mattersim_dir / "final_relaxed" / "POSCAR")

    initial_payload = {
        "segment_id": manifest.get("segment_id"),
        "endpoint": "initial",
        "single_point": _to_jsonable(_single_point_payload(initial_single)),
        "relaxation": _to_jsonable(_relax_payload(initial_relaxed)),
    }
    final_payload = {
        "segment_id": manifest.get("segment_id"),
        "endpoint": "final",
        "single_point": _to_jsonable(_single_point_payload(final_single)),
        "relaxation": _to_jsonable(_relax_payload(final_relaxed)),
    }
    (mattersim_dir / "initial_single_point.json").write_text(json.dumps(initial_payload, indent=2, sort_keys=True) + "\n")
    (mattersim_dir / "final_single_point.json").write_text(json.dumps(final_payload, indent=2, sort_keys=True) + "\n")

    summary = {
        "segment_id": manifest.get("segment_id"),
        "neb_rank": manifest.get("neb_rank"),
        "suggested_checks": manifest.get("suggested_checks", []),
        "backend": "mattersim",
        "config": _to_jsonable(config.__dict__),
        "initial": _to_jsonable(initial_payload["single_point"]) | {
            "relax_steps": initial_relaxed.steps,
            "relax_rmsd_from_input": initial_relaxed.rmsd_from_input,
            "relax_max_displacement": initial_relaxed.max_displacement,
            "relaxed_energy_ev": initial_relaxed.energy_ev,
            "relaxed_energy_per_atom_ev": initial_relaxed.energy_per_atom_ev,
            "relaxed_max_force_ev_per_a": initial_relaxed.max_force_ev_per_a,
        },
        "final": _to_jsonable(final_payload["single_point"]) | {
            "relax_steps": final_relaxed.steps,
            "relax_rmsd_from_input": final_relaxed.rmsd_from_input,
            "relax_max_displacement": final_relaxed.max_displacement,
            "relaxed_energy_ev": final_relaxed.energy_ev,
            "relaxed_energy_per_atom_ev": final_relaxed.energy_per_atom_ev,
            "relaxed_max_force_ev_per_a": final_relaxed.max_force_ev_per_a,
        },
    }
    (mattersim_dir / "mattersim_validation.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def validate_recommended_segments(
    validation_root: str | Path,
    config: MatterSimValidationConfig | None = None,
    *,
    backend: ValidationBackend | None = None,
) -> list[dict[str, Any]]:
    """Validate the top-N recommended exported segments under a validation root directory."""
    validation_root = Path(validation_root)
    if not validation_root.exists():
        raise FileNotFoundError(f"Validation root not found: {validation_root}")
    config = config or MatterSimValidationConfig()
    manifests: list[tuple[int, Path]] = []
    for manifest_path in validation_root.glob("*/validation_manifest.json"):
        payload = json.loads(manifest_path.read_text())
        rank = int(payload.get("neb_rank") or 10**9)
        manifests.append((rank, manifest_path.parent))
    manifests.sort(key=lambda item: (item[0], item[1].name))
    selected = manifests[: max(config.top_n, 0)]
    shared_backend = backend or load_mattersim_backend(config)
    summaries = [
        validate_segment_directory(segment_dir, config, backend=shared_backend)
        for _, segment_dir in selected
    ]
    payload = {
        "validated_segment_count": len(summaries),
        "segments": summaries,
    }
    (validation_root / "mattersim_validation_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return summaries
