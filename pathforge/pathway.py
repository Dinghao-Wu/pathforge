from __future__ import annotations

import json
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from .lattice import LatticeCompatibility, analyze_lattice_compatibility, ensure_compatible_atom_counts
from .mapping import MappingResult, align_final_to_initial, find_atom_mappings, wrap_to_center
from .poscar import write_poscar
from .structure import Structure


@dataclass
class PathSummary:
    """Run-level summary for a candidate-path generation job."""
    images: int
    mapping_count: int
    best_mapping_score: float
    best_max_atomic_displacement: float
    best_rms_atomic_displacement: float
    lattice_strain_norm: float
    lattice_compatibility: LatticeCompatibility


@dataclass
class CandidatePath:
    """One candidate mapping together with generated images and quality metrics."""
    mapping_id: str
    mapping: MappingResult
    images: List[Structure]
    max_atomic_displacement: float
    rms_atomic_displacement: float
    metrics: dict[str, float | bool]


def _pairwise_distances(structure: Structure) -> np.ndarray:
    deltas = wrap_to_center(structure.frac_coords[:, None, :] - structure.frac_coords[None, :, :])
    cart = deltas @ structure.lattice
    distances = np.linalg.norm(cart, axis=2)
    return distances


def _bond_set(structure: Structure, cutoff: float) -> set[tuple[int, int]]:
    distances = _pairwise_distances(structure)
    bonds: set[tuple[int, int]] = set()
    natoms = structure.natoms
    for i in range(natoms):
        for j in range(i + 1, natoms):
            if distances[i, j] < cutoff:
                bonds.add((i, j))
    return bonds


def compute_path_metrics(
    initial: Structure,
    aligned_final: Structure,
    mapping: MappingResult,
    images: List[Structure],
    nn_cutoff: float = 3.0,
    collision_cutoff: float = 1.5,
) -> dict[str, float | bool]:
    """Compute simple geometric quality metrics for a candidate path."""
    norms = np.linalg.norm(mapping.cart_displacements, axis=1)
    initial_bonds = _bond_set(initial, cutoff=nn_cutoff)
    final_bonds = _bond_set(aligned_final.wrapped(), cutoff=nn_cutoff)
    nn_bond_changes = len(initial_bonds.symmetric_difference(final_bonds))

    has_collision = False
    for image in images:
        distances = _pairwise_distances(image)
        upper = distances[np.triu_indices_from(distances, k=1)]
        if np.any(upper < collision_cutoff):
            has_collision = True
            break

    return {
        "total_displacement": float(np.sum(norms)),
        "max_single_atom_displacement": float(np.max(norms)) if len(norms) else 0.0,
        "mean_displacement": float(np.mean(norms)) if len(norms) else 0.0,
        "nn_bond_changes": float(nn_bond_changes),
        "displacement_std": float(np.std(norms)) if len(norms) else 0.0,
        "has_collision": has_collision,
    }


def _generate_images(initial: Structure, aligned_final: Structure, images: int) -> List[Structure]:
    intermediates: List[Structure] = []
    for idx in range(images):
        t = idx / (images - 1)
        image = initial.interpolate(aligned_final, t).wrapped()
        image = Structure(
            lattice=image.lattice,
            species=image.species,
            frac_coords=image.frac_coords,
            comment=f"PathForge image {idx + 1}/{images}",
        )
        intermediates.append(image)
    return intermediates


def apply_repulsive_relaxation(
    target_images: List[Structure],
    iterations: int = 80,
    step_size: float = 0.01,
    spring_constant: float = 0.05,
) -> List[Structure]:
    """Apply a lightweight spring-and-repulsion relaxation to intermediate images to reduce collisions.

    Note: This is NOT a true IDPP (Image Dependent Pair Potential) implementation.
    It uses a simple pairwise repulsive force + spring-to-target heuristic,
    without constructing the IDPP objective distance functional or optimizing the full band.
    """
    if len(target_images) <= 2:
        return target_images

    relaxed = [target_images[0]]
    inv_lattices = [np.linalg.inv(image.lattice) for image in target_images]

    for image_index in range(1, len(target_images) - 1):
        target = target_images[image_index]
        coords = target.cart_coords.copy()
        # Break exact overlaps deterministically so the repulsive term has a direction.
        coords[:, 1] += np.linspace(-1.0e-3, 1.0e-3, target.natoms)

        for _ in range(iterations):
            forces = spring_constant * (target.cart_coords - coords)
            frac_coords = coords @ inv_lattices[image_index]
            deltas = wrap_to_center(frac_coords[:, None, :] - frac_coords[None, :, :])
            cart_deltas = deltas @ target.lattice
            distances = np.linalg.norm(cart_deltas, axis=2)

            for i in range(target.natoms):
                for j in range(i + 1, target.natoms):
                    distance = distances[i, j]
                    if distance < 1.0e-8:
                        direction = np.array([0.0, 1.0, 0.0])
                        magnitude = 10.0
                    else:
                        direction = cart_deltas[i, j] / distance
                        magnitude = min(10.0, 4.0 / max(distance, 1.0e-3) ** 5)
                    forces[i] += direction * magnitude
                    forces[j] -= direction * magnitude

            coords = coords + step_size * forces

        relaxed_frac = np.mod(coords @ inv_lattices[image_index], 1.0)
        relaxed.append(
            Structure(
                lattice=target.lattice.copy(),
                species=list(target.species),
                frac_coords=relaxed_frac,
                comment=target.comment + " [repulsive]",
            )
        )

    relaxed.append(target_images[-1])
    return relaxed


def generate_direct_path_candidates(
    initial: Structure,
    final: Structure,
    images: int,
    top_k: int = 5,
    interpolation: str = "linear",
    nn_cutoff: float = 3.0,
    collision_cutoff: float = 1.5,
) -> tuple[List[CandidatePath], PathSummary]:
    """Generate one or more candidate paths between fixed-composition endpoint structures."""
    if images < 2:
        raise ValueError("At least 2 images are required.")
    ensure_compatible_atom_counts(initial, final)

    lattice_compatibility = analyze_lattice_compatibility(initial, final)
    mappings = find_atom_mappings(initial, final, top_k=top_k)
    candidates: List[CandidatePath] = []
    best_score = None
    best_max_displacement = 0.0
    best_rms_displacement = 0.0

    for index, mapping in enumerate(mappings, start=1):
        aligned_final = align_final_to_initial(initial, final, mapping)
        intermediates = _generate_images(initial, aligned_final, images)
        if interpolation in ("idpp", "repulsive"):
            intermediates = apply_repulsive_relaxation(intermediates)
        norms = np.linalg.norm(mapping.cart_displacements, axis=1)
        max_displacement = float(np.max(norms)) if len(norms) else 0.0
        rms_displacement = float(np.sqrt(np.mean(norms**2))) if len(norms) else 0.0
        metrics = compute_path_metrics(
            initial,
            aligned_final,
            mapping,
            intermediates,
            nn_cutoff=nn_cutoff,
            collision_cutoff=collision_cutoff,
        )
        candidates.append(
            CandidatePath(
                mapping_id=f"mapping_{index:03d}",
                mapping=mapping,
                images=intermediates,
                max_atomic_displacement=max_displacement,
                rms_atomic_displacement=rms_displacement,
                metrics=metrics,
            )
        )
        if best_score is None or mapping.score < best_score:
            best_score = mapping.score
            best_max_displacement = max_displacement
            best_rms_displacement = rms_displacement

    lattice_delta = final.lattice - initial.lattice
    summary = PathSummary(
        images=images,
        mapping_count=len(candidates),
        best_mapping_score=float(best_score or 0.0),
        best_max_atomic_displacement=best_max_displacement,
        best_rms_atomic_displacement=best_rms_displacement,
        lattice_strain_norm=float(np.linalg.norm(lattice_delta)),
        lattice_compatibility=lattice_compatibility,
    )
    return candidates, summary


def generate_direct_path(initial: Structure, final: Structure, images: int) -> tuple[List[Structure], MappingResult, PathSummary]:
    """Return the best single candidate path for compatibility with the v0.1 API."""
    candidates, summary = generate_direct_path_candidates(initial, final, images=images, top_k=1)
    candidate = candidates[0]
    return candidate.images, candidate.mapping, summary


def export_neb_images(images: List[Structure], output_dir: str | Path) -> None:
    """Export a list of images as NEB-style numbered directories containing POSCAR files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, structure in enumerate(images):
        image_dir = output_dir / f"{index:02d}"
        write_poscar(structure, image_dir / "POSCAR")


def export_candidate_paths(candidates: List[CandidatePath], output_dir: str | Path) -> None:
    """Write all candidate paths and per-mapping metrics to the output directory."""
    output_dir = Path(output_dir)
    base_dir = output_dir / "candidate_paths"
    base_dir.mkdir(parents=True, exist_ok=True)
    for candidate in candidates:
        candidate_dir = base_dir / candidate.mapping_id
        export_neb_images(candidate.images, candidate_dir)
        (candidate_dir / "metrics.json").write_text(json.dumps(candidate.metrics, indent=2, sort_keys=True) + "\n")


def _format_lattice_params(params: dict[str, float]) -> str:
    return (
        f"a={params['a']:.3f}, b={params['b']:.3f}, c={params['c']:.3f} A; "
        f"alpha={params['alpha']:.2f}, beta={params['beta']:.2f}, gamma={params['gamma']:.2f} deg"
    )


def _summary_text(
    initial: Structure,
    final: Structure,
    summary: PathSummary,
    rankings: list[dict[str, object]],
    recommended: dict[str, object],
    candidates: List[CandidatePath],
) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "PathForge Run Summary",
        "=====================",
        f"Date: {timestamp}",
        f"Initial: {initial.formula}, {initial.natoms} atoms, {_format_lattice_params(summary.lattice_compatibility.initial_params)}",
        f"Final:   {final.formula}, {final.natoms} atoms, {_format_lattice_params(summary.lattice_compatibility.final_params)}",
        "",
        "Lattice Compatibility",
        f"  Volume mismatch: {summary.lattice_compatibility.volume_mismatch_percent:.2f}%",
        f"  Max strain: {summary.lattice_compatibility.max_strain_percent:.2f}%",
    ]
    if summary.lattice_compatibility.warning:
        lines.append(f"  Warning: {summary.lattice_compatibility.warning}")
    lines.extend(
        [
            "",
            f"Candidate Mappings (K={summary.mapping_count})",
        ]
    )
    for index, entry in enumerate(rankings, start=1):
        metrics = entry["metrics"]
        lines.append(
            f"  #{index} {entry['mapping_id']}  score={float(entry['score']):.2f}  "
            f"max_disp={float(metrics['max_single_atom_displacement']):.2f} A  "
            f"collisions={1 if bool(metrics['has_collision']) else 0}"
        )
    reason = "lowest score with no collisions" if not bool(recommended["metrics"]["has_collision"]) else "lowest composite score"
    lines.extend(
        [
            "",
            f"Recommended: {recommended['mapping_id']}",
            f"Reason: {reason}",
            "",
            "Output Files",
        ]
    )
    for candidate in candidates:
        image_paths = [f"candidate_paths/{candidate.mapping_id}/{idx:02d}/POSCAR" for idx in range(len(candidate.images))]
        lines.append(f"  {candidate.mapping_id}: {' ... '.join([image_paths[0], image_paths[-1]])}")
        lines.append(f"  {candidate.mapping_id} metrics: candidate_paths/{candidate.mapping_id}/metrics.json")
    lines.append("  reports/path_rankings.json")
    return "\n".join(lines) + "\n"


def _summary_html(text: str) -> str:
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        "<html><head><meta charset=\"utf-8\">"
        "<style>body{font-family:Menlo,Consolas,monospace;background:#f7f7f7;color:#222;padding:24px;}"
        "pre{background:#fff;border:1px solid #ddd;padding:20px;line-height:1.45;white-space:pre-wrap;}"
        "</style></head><body><pre>"
        f"{escaped}"
        "</pre></body></html>\n"
    )


def write_summary(
    initial: Structure,
    final: Structure,
    summary: PathSummary,
    rankings: list[dict[str, object]],
    recommended: dict[str, object],
    candidates: List[CandidatePath],
    output_dir: str | Path,
) -> None:
    """Write human-readable text and HTML summaries for a completed PathForge run."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = _summary_text(initial, final, summary, rankings, recommended, candidates)
    (output_dir / "summary.txt").write_text(text)
    (output_dir / "summary.html").write_text(_summary_html(text))
