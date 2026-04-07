from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mapping import (
    PartialMatchResult,
    build_cost_matrix,
    partial_match_structures,
    solve_assignment,
    wrap_to_center,
)
from .pathway import CandidatePath, PathSummary, generate_direct_path_candidates
from .reaction_balance import ReactionBalance
from .reaction_sites import CandidateSite, score_site_local_env
from .scoring import rank_candidates, recommend_mapping
from .structure import Structure


@dataclass
class WorkingPair:
    """Equal-chemistry working structures derived from the input endpoint cells."""
    initial: Structure
    target: Structure
    initial_copies: int
    target_copies: int
    initial_grid: tuple[int, int, int]
    target_grid: tuple[int, int, int]
    scale_multiplier: int
    working_reservoir_delta: dict[str, int]
    anchor_species: tuple[str, ...] = ()
    alignment_policy: str = "none"
    scope: str = "full"
    alignment_metrics: dict[str, float | bool | str | list[float]] = field(default_factory=dict)
    raw_target: Structure | None = None
    alignment_id: str = "alignment_000"
    notes: list[str] = field(default_factory=list)


@dataclass
class InsertionSetCandidate:
    """A full-size closure candidate that preserves equal-composition handoff potential."""
    candidate_id: str
    alignment_id: str
    target: Structure
    partial_match: PartialMatchResult
    selected_sites: list[CandidateSite]
    required_insertions_by_species: dict[str, int]
    assigned_target_indices: dict[str, list[int]] = field(default_factory=dict)
    matched_pairs: list[tuple[int, int]] = field(default_factory=list)
    closure_proxy_metrics: dict[str, float | bool | str] = field(default_factory=dict)
    initial_override: Structure | None = None
    precheck_host_override: Structure | None = None
    repair_metadata: dict[str, object] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class AugmentedState:
    """Initial working structure after reservoir-driven insertions are materialized."""
    structure: Structure | None
    inserted_counts: dict[str, int]
    inserted_site_tokens: tuple[str, ...]
    supported: bool
    candidate_id: str = ""
    alignment_id: str = ""
    closure_metrics: dict[str, float | bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class FixedSegmentCandidate:
    """One fixed-composition handoff generated from a reaction closure state."""
    segment_id: str
    initial_state_id: str
    target_state_id: str
    initial: Structure
    target: Structure
    candidates: list[CandidatePath]
    summary: PathSummary
    rankings: list[dict[str, object]]
    recommended: dict[str, object]
    alignment_id: str | None = None
    closure_candidate_id: str | None = None
    closure_proxy_metrics: dict[str, float | bool | str] = field(default_factory=dict)
    quality_metrics: dict[str, float | bool | str] = field(default_factory=dict)
    accepted: bool = True
    reject_reason: str | None = None
    best_mapping_id: str | None = None
    best_mapping_gap: float = 0.0
    recommended_path_id: str | None = None
    repair_provenance: dict[str, object] = field(default_factory=dict)
    neb_rank: int | None = None
    neb_recommended: bool = False
    export_dir: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class ReservoirAwareMatchResult:
    """Anchor-constrained assignment of existing atoms and reservoir insertions onto target sites."""
    matched_pairs: list[tuple[int, int]]
    inserted_target_indices: list[int]
    unmatched_initial: list[int]
    cost: float
    cost_breakdown: dict[str, float] = field(default_factory=dict)
    predicted_overlap_metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class GeometryPrecheckReport:
    """Pre-handoff geometry gate for catastrophic closure candidates."""
    passed: bool
    reject_reason: str | None
    hard_overlap_site_count: float
    total_hard_overlap_count: float
    total_host_hard_overlaps: float
    total_insert_hard_overlaps: float
    min_insert_clearance: float
    mean_insert_clearance: float


@dataclass
class ActiveRegionCandidate:
    """A local target patch selected from an aligned working pair."""
    region_id: str
    alignment_id: str
    anchor_target_indices: list[int]
    target_region_indices: list[int]
    matched_initial_indices: list[int]
    unmatched_target_indices: list[int]
    estimated_insertions_by_species: dict[str, int]
    metrics: dict[str, float | bool | str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class LocalClosureProblem:
    """A local equal-composition closure problem with frozen-shell context."""
    problem_id: str
    alignment_id: str
    region: ActiveRegionCandidate
    working_pair: WorkingPair
    context_shell: Structure
    host_structure: Structure
    pairwise_cutoffs: dict[tuple[str, str], float]
    local_reservoir_delta: dict[str, int]
    partial_match: PartialMatchResult
    notes: list[str] = field(default_factory=list)


@dataclass
class ResidualOverlapCluster:
    """A tiny conflict cluster extracted from a near-feasible local closure candidate."""
    cluster_id: str
    alignment_id: str
    candidate_id: str
    overlap_type: str
    conflicting_insert_indices: list[int]
    blocking_host_indices: list[int]
    shell_host_indices: list[int]
    neighbor_insert_indices: list[int]
    anchor_host_indices: list[int]
    metrics: dict[str, float | bool | str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class SoftContextMicroproblem:
    """A bounded local microproblem for resolving one residual overlap cluster."""
    problem_id: str
    alignment_id: str
    candidate_id: str
    local_problem: LocalClosureProblem
    candidate: InsertionSetCandidate
    cluster: ResidualOverlapCluster
    movable_insert_indices: list[int]
    movable_host_indices: list[int]
    frozen_anchor_indices: list[int]
    notes: list[str] = field(default_factory=list)


@dataclass
class MicrorepairResult:
    """Outcome of a bounded residual-overlap repair attempt."""
    success: bool
    repaired_candidate: InsertionSetCandidate | None
    before_metrics: dict[str, float | bool | str]
    after_metrics: dict[str, float | bool | str]
    moved_insert_indices: list[int] = field(default_factory=list)
    moved_host_indices: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _pairwise_distances(structure: Structure) -> np.ndarray:
    deltas = wrap_to_center(structure.frac_coords[:, None, :] - structure.frac_coords[None, :, :])
    return np.linalg.norm(deltas @ structure.lattice, axis=2)


def _factor_triplet(copies: int) -> tuple[int, int, int]:
    if copies < 1:
        raise ValueError("copies must be at least 1")
    best = (copies, 1, 1)
    best_score = max(best) - min(best)
    for nx in range(1, copies + 1):
        if copies % nx != 0:
            continue
        rest = copies // nx
        for ny in range(1, rest + 1):
            if rest % ny != 0:
                continue
            nz = rest // ny
            dims = tuple(sorted((nx, ny, nz)))
            score = max(dims) - min(dims)
            if score < best_score:
                best = dims
                best_score = score
    return best


def repeat_structure(structure: Structure, copies: int) -> tuple[Structure, tuple[int, int, int]]:
    """Repeat a structure into a simple supercell with a compact grid shape."""
    if copies == 1:
        return structure, (1, 1, 1)

    nx, ny, nz = _factor_triplet(copies)
    repeated_species: list[str] = []
    repeated_coords: list[np.ndarray] = []

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix, iy, iz], dtype=float)
                for species, frac_coords in zip(structure.species, structure.frac_coords):
                    repeated_species.append(species)
                    repeated_coords.append((frac_coords + shift) / np.array([nx, ny, nz], dtype=float))

    lattice = structure.lattice.copy()
    lattice[0] *= nx
    lattice[1] *= ny
    lattice[2] *= nz
    repeated = Structure(
        lattice=lattice,
        species=repeated_species,
        frac_coords=np.array(repeated_coords, dtype=float),
        comment=f"{structure.comment} [{copies}x supercell]",
    )
    return repeated, (nx, ny, nz)


def _subset_structure_by_species(structure: Structure, allowed_species: tuple[str, ...]) -> Structure:
    indices = [index for index, specie in enumerate(structure.species) if specie in allowed_species]
    return Structure(
        lattice=structure.lattice.copy(),
        species=[structure.species[index] for index in indices],
        frac_coords=structure.frac_coords[indices].copy(),
        comment=f"{structure.comment} [subset]",
    )


def _subset_structure_by_indices(structure: Structure, indices: list[int], *, comment_suffix: str = "[subset]") -> Structure:
    ordered = sorted(dict.fromkeys(indices))
    return Structure(
        lattice=structure.lattice.copy(),
        species=[structure.species[index] for index in ordered],
        frac_coords=structure.frac_coords[ordered].copy() if ordered else np.zeros((0, 3)),
        comment=f"{structure.comment} {comment_suffix}",
    )


def _combine_structures(*structures: Structure, comment: str) -> Structure:
    if not structures:
        raise ValueError("At least one structure is required.")
    lattice = structures[0].lattice.copy()
    species: list[str] = []
    coords: list[np.ndarray] = []
    for structure in structures:
        species.extend(structure.species)
        if structure.natoms:
            coords.extend(structure.frac_coords)
    frac_coords = np.array(coords, dtype=float) if coords else np.zeros((0, 3))
    return Structure(
        lattice=lattice,
        species=species,
        frac_coords=frac_coords,
        comment=comment,
    )


def _indices_within_radius(
    structure: Structure,
    center_indices: list[int],
    radius: float,
) -> list[int]:
    if not center_indices:
        return []
    selected: set[int] = set(center_indices)
    centers = structure.frac_coords[np.array(center_indices, dtype=int)]
    for index, frac_coords in enumerate(structure.frac_coords):
        deltas = wrap_to_center(centers - frac_coords[None, :])
        distances = np.linalg.norm(deltas @ structure.lattice, axis=1)
        if np.min(distances) <= radius:
            selected.add(index)
    return sorted(selected)


def _region_radius_variants(region_radius: float) -> list[float]:
    base = max(region_radius, 1.5)
    variants = {
        round(max(1.8, base * 0.4), 6),
        round(max(2.2, base * 0.55), 6),
        round(max(2.8, base * 0.7), 6),
        round(max(3.4, base * 0.85), 6),
        round(base, 6),
    }
    return sorted(value for value in variants if value > 0.0)


def _estimate_active_region_metrics(
    working_initial_structure: Structure,
    aligned_working_target_structure: Structure,
    matched_initial_indices: list[int],
    unmatched_target_indices: list[int],
    *,
    context_shell_radius: float,
) -> dict[str, float]:
    if not unmatched_target_indices:
        return {
            "proxy_min_insert_clearance": 0.0,
            "proxy_mean_insert_clearance": 0.0,
            "proxy_host_hard_overlap_site_count": 0.0,
            "proxy_total_host_hard_overlaps": 0.0,
            "context_shell_atom_count": 0.0,
        }

    local_initial = _subset_structure_by_indices(
        working_initial_structure,
        matched_initial_indices,
        comment_suffix="[region proxy initial]",
    )
    context_indices = [
        index
        for index in _indices_within_radius(
            working_initial_structure,
            matched_initial_indices,
            context_shell_radius,
        )
        if index not in set(matched_initial_indices)
    ]
    context_shell = _subset_structure_by_indices(
        working_initial_structure,
        context_indices,
        comment_suffix="[region proxy context]",
    )
    host_structure = _combine_structures(
        local_initial,
        context_shell,
        comment=f"{local_initial.comment} [region proxy host]",
    )
    target_sites = _build_target_candidate_sites(
        host_structure,
        aligned_working_target_structure,
        unmatched_target_indices,
    )
    pairwise_cutoffs = derive_pairwise_clearance_cutoffs(
        host_structure,
        aligned_working_target_structure,
    )
    scored_sites = score_projected_insertion_sites(
        host_structure,
        target_sites,
        pairwise_cutoffs,
    )
    summary = summarize_insertion_set(
        host_structure,
        scored_sites,
        pairwise_cutoffs,
        expected_inserted_atom_count=len(unmatched_target_indices),
    )
    return {
        "proxy_min_insert_clearance": float(summary.get("min_insert_clearance", 0.0)),
        "proxy_mean_insert_clearance": float(summary.get("mean_insert_clearance", 0.0)),
        "proxy_host_hard_overlap_site_count": float(summary.get("host_hard_overlap_site_count", 0.0)),
        "proxy_total_host_hard_overlaps": float(summary.get("total_host_hard_overlaps", 0.0)),
        "context_shell_atom_count": float(context_shell.natoms),
    }


def _unique_shift_candidates(
    initial_anchor: Structure,
    raw_target_anchor: Structure,
    max_candidates: int,
    dummy_cost: float,
) -> list[np.ndarray]:
    avg_lattice = 0.5 * (initial_anchor.lattice + raw_target_anchor.lattice)
    candidates: list[np.ndarray] = [np.zeros(3)]
    if initial_anchor.natoms and raw_target_anchor.natoms:
        baseline = partial_match_structures(initial_anchor, raw_target_anchor, dummy_cost=dummy_cost)
        candidates.append(baseline.translation)
        for left in initial_anchor.frac_coords:
            for right in raw_target_anchor.frac_coords:
                candidates.append(wrap_to_center(left - right))

    unique: list[np.ndarray] = []
    for candidate in candidates:
        if not any(np.allclose(candidate, saved, atol=1.0e-8) for saved in unique):
            unique.append(candidate)
    unique.sort(key=lambda item: float(np.linalg.norm(item @ avg_lattice)))
    return unique[: max(max_candidates * 3, max_candidates)]


def align_working_pair_target(
    initial: Structure,
    target: Structure,
    *,
    anchor_species: tuple[str, ...] = (),
    alignment_policy: str = "anchor_translation",
    dummy_cost: float = 5.0,
) -> tuple[Structure, dict[str, float | bool | str | list[float]]]:
    """Apply a lightweight translation alignment to the working target."""
    metrics: dict[str, float | bool | str | list[float]] = {
        "policy": alignment_policy,
        "used_alignment": False,
        "anchor_species_count": float(len(anchor_species)),
        "anchor_atom_count": 0.0,
        "translation_norm": 0.0,
        "translation_vector": [0.0, 0.0, 0.0],
        "anchor_match_size": 0.0,
        "anchor_rmsd": 0.0,
        "anchor_max_displacement": 0.0,
    }
    if alignment_policy == "none":
        return target, metrics

    if anchor_species:
        initial_anchor = _subset_structure_by_species(initial, anchor_species)
        target_anchor = _subset_structure_by_species(target, anchor_species)
        metrics["anchor_atom_count"] = float(initial_anchor.natoms)
        if initial_anchor.natoms and target_anchor.natoms:
            match = partial_match_structures(initial_anchor, target_anchor, dummy_cost=dummy_cost)
            aligned = Structure(
                lattice=target.lattice.copy(),
                species=list(target.species),
                frac_coords=np.mod(target.frac_coords + match.translation, 1.0),
                comment=f"{target.comment} [aligned]",
            )
            if len(match.matched_cart_displacements):
                norms = np.linalg.norm(match.matched_cart_displacements, axis=1)
                anchor_rmsd = float(np.sqrt(np.mean(np.sum(match.matched_cart_displacements**2, axis=1))))
                anchor_max = float(np.max(norms))
            else:
                anchor_rmsd = 0.0
                anchor_max = 0.0
            avg_lattice = 0.5 * (initial.lattice + target.lattice)
            metrics.update(
                {
                    "used_alignment": True,
                    "translation_norm": float(np.linalg.norm(match.translation @ avg_lattice)),
                    "translation_vector": [float(value) for value in match.translation],
                    "anchor_match_size": float(len(match.matched_pairs)),
                    "anchor_rmsd": anchor_rmsd,
                    "anchor_max_displacement": anchor_max,
                }
            )
            return aligned, metrics

    return target, metrics


def choose_working_pair(
    initial: Structure,
    final: Structure,
    balance: ReactionBalance,
    *,
    alignment_policy: str = "anchor_translation",
    dummy_cost: float = 5.0,
) -> WorkingPair:
    """Scale the input endpoint cells into the smallest working pair compatible with the chemical balance."""
    if balance.basis == "reduced_formula":
        scale_multiplier = max(balance.working_scale_hint, 1)
        initial_units = scale_multiplier * balance.lhs_scale
        final_units = scale_multiplier * balance.rhs_scale
        if initial_units % max(balance.initial_cell_formula_multiple, 1) != 0:
            raise ValueError("Initial working units are not divisible by the input-cell formula multiple.")
        if final_units % max(balance.final_cell_formula_multiple, 1) != 0:
            raise ValueError("Final working units are not divisible by the input-cell formula multiple.")
        initial_copies = initial_units // max(balance.initial_cell_formula_multiple, 1)
        target_copies = final_units // max(balance.final_cell_formula_multiple, 1)
    else:
        scale_multiplier = 1
        initial_copies = balance.lhs_scale
        target_copies = balance.rhs_scale

    initial_working, initial_grid = repeat_structure(initial, initial_copies)
    target_working_raw, target_grid = repeat_structure(final, target_copies)
    anchor_species = tuple(balance.conserved_species)
    target_working, alignment_metrics = align_working_pair_target(
        initial_working,
        target_working_raw,
        anchor_species=anchor_species,
        alignment_policy=alignment_policy,
        dummy_cost=dummy_cost,
    )
    working_delta: dict[str, int] = {}
    for species in sorted(set(initial_working.composition).union(target_working.composition)):
        count = target_working.composition.get(species, 0) - initial_working.composition.get(species, 0)
        if count != 0:
            working_delta[species] = count

    notes = [
        f"Working pair derived with basis={balance.basis}.",
        f"Initial copies={initial_copies}, target copies={target_copies}.",
    ]
    if bool(alignment_metrics.get("used_alignment")):
        notes.append(f"Aligned target working pair with policy={alignment_policy}.")
    return WorkingPair(
        initial=initial_working,
        target=target_working,
        initial_copies=initial_copies,
        target_copies=target_copies,
        initial_grid=initial_grid,
        target_grid=target_grid,
        scale_multiplier=scale_multiplier,
        working_reservoir_delta=working_delta,
        anchor_species=anchor_species,
        alignment_policy=alignment_policy,
        alignment_metrics=alignment_metrics,
        raw_target=target_working_raw,
        alignment_id="alignment_000",
        notes=notes,
    )


def enumerate_lightweight_target_alignments(
    working_pair: WorkingPair,
    *,
    anchor_species: str | None = None,
    max_candidates: int = 4,
    dummy_cost: float = 5.0,
) -> list[WorkingPair]:
    """Enumerate a tiny deterministic set of target alignments within an already chosen working pair."""
    raw_target = working_pair.raw_target or working_pair.target
    selected_anchor_species = working_pair.anchor_species
    if anchor_species is not None:
        selected_anchor_species = tuple([anchor_species])
    if max_candidates <= 1 or not selected_anchor_species:
        baseline_target, alignment_metrics = align_working_pair_target(
            working_pair.initial,
            raw_target,
            anchor_species=selected_anchor_species,
            alignment_policy=working_pair.alignment_policy,
            dummy_cost=dummy_cost,
        )
        return [
            WorkingPair(
                initial=working_pair.initial,
                target=baseline_target,
                initial_copies=working_pair.initial_copies,
                target_copies=working_pair.target_copies,
                initial_grid=working_pair.initial_grid,
                target_grid=working_pair.target_grid,
                scale_multiplier=working_pair.scale_multiplier,
                working_reservoir_delta=dict(working_pair.working_reservoir_delta),
                anchor_species=selected_anchor_species,
                alignment_policy=working_pair.alignment_policy,
                alignment_metrics=alignment_metrics,
                raw_target=raw_target,
                alignment_id="alignment_000",
                notes=list(working_pair.notes),
            )
        ]

    initial_anchor = _subset_structure_by_species(working_pair.initial, selected_anchor_species)
    raw_target_anchor = _subset_structure_by_species(raw_target, selected_anchor_species)
    seed_shifts = _unique_shift_candidates(initial_anchor, raw_target_anchor, max_candidates=max_candidates, dummy_cost=dummy_cost)

    candidates: list[WorkingPair] = []
    seen_translations: list[np.ndarray] = []
    for seed_shift in seed_shifts:
        seeded_target = Structure(
            lattice=raw_target.lattice.copy(),
            species=list(raw_target.species),
            frac_coords=np.mod(raw_target.frac_coords + seed_shift, 1.0),
            comment=f"{raw_target.comment} [seeded]",
        )
        aligned_target, alignment_metrics = align_working_pair_target(
            working_pair.initial,
            seeded_target,
            anchor_species=selected_anchor_species,
            alignment_policy="anchor_translation",
            dummy_cost=dummy_cost,
        )
        residual_shift = np.array(alignment_metrics.get("translation_vector", [0.0, 0.0, 0.0]), dtype=float)
        total_shift = wrap_to_center(seed_shift + residual_shift)
        if any(np.allclose(total_shift, saved, atol=1.0e-6) for saved in seen_translations):
            continue
        seen_translations.append(total_shift)

        metrics = dict(alignment_metrics)
        metrics["seed_shift_norm"] = float(np.linalg.norm(seed_shift @ working_pair.initial.lattice))
        metrics["combined_translation_vector"] = [float(value) for value in total_shift]
        metrics["combined_translation_norm"] = float(np.linalg.norm(total_shift @ working_pair.initial.lattice))
        notes = list(working_pair.notes)
        notes.append(f"Alignment candidate from seed shift {len(candidates) + 1}.")
        candidates.append(
            WorkingPair(
                initial=working_pair.initial,
                target=aligned_target,
                initial_copies=working_pair.initial_copies,
                target_copies=working_pair.target_copies,
                initial_grid=working_pair.initial_grid,
                target_grid=working_pair.target_grid,
                scale_multiplier=working_pair.scale_multiplier,
                working_reservoir_delta=dict(working_pair.working_reservoir_delta),
                anchor_species=selected_anchor_species,
                alignment_policy="anchor_translation",
                alignment_metrics=metrics,
                raw_target=raw_target,
                alignment_id=f"alignment_{len(candidates):03d}",
                notes=notes,
            )
        )
        if len(candidates) >= max_candidates:
            break

    candidates.sort(
        key=lambda item: (
            float(item.alignment_metrics.get("anchor_rmsd", 0.0)),
            float(item.alignment_metrics.get("combined_translation_norm", item.alignment_metrics.get("translation_norm", 0.0))),
            item.alignment_id,
        )
    )
    return candidates or [working_pair]


def select_active_product_regions(
    working_initial_structure: Structure,
    aligned_working_target_structure: Structure,
    partial_match_result: PartialMatchResult,
    *,
    alignment_id: str,
    anchor_species: tuple[str, ...],
    max_regions: int = 4,
    region_radius: float = 4.5,
    max_insertions_per_region: int = 12,
) -> list[ActiveRegionCandidate]:
    """Select a small set of local target patches around conserved anchor species."""
    target_to_initial = {target: initial for initial, target in partial_match_result.matched_pairs}
    anchor_target_indices = [
        index for index, specie in enumerate(aligned_working_target_structure.species) if specie in anchor_species
    ]
    if not anchor_target_indices:
        return []

    candidates: list[ActiveRegionCandidate] = []
    seen_regions: set[tuple[int, ...]] = set()
    radius_variants = _region_radius_variants(region_radius)
    for ordinal, anchor_index in enumerate(anchor_target_indices):
        for radius_index, candidate_radius in enumerate(radius_variants):
            region_target_indices = _indices_within_radius(
                aligned_working_target_structure,
                [anchor_index],
                candidate_radius,
            )
            region_key = tuple(region_target_indices)
            if region_key in seen_regions:
                continue
            seen_regions.add(region_key)

            matched_initial_indices = sorted(
                target_to_initial[target_index]
                for target_index in region_target_indices
                if target_index in target_to_initial
            )
            unmatched_target_indices = sorted(
                target_index for target_index in region_target_indices if target_index not in target_to_initial
            )
            estimated_insertions_by_species: dict[str, int] = {}
            for target_index in unmatched_target_indices:
                specie = aligned_working_target_structure.species[target_index]
                estimated_insertions_by_species[specie] = estimated_insertions_by_species.get(specie, 0) + 1
            total_insertions = sum(estimated_insertions_by_species.values())
            if total_insertions == 0 or total_insertions > max_insertions_per_region:
                continue

            proxy_metrics = _estimate_active_region_metrics(
                working_initial_structure,
                aligned_working_target_structure,
                matched_initial_indices,
                unmatched_target_indices,
                context_shell_radius=max(3.0, min(candidate_radius, region_radius)),
            )

            candidates.append(
                ActiveRegionCandidate(
                    region_id=f"{alignment_id}_region_{ordinal:03d}_{radius_index:02d}",
                    alignment_id=alignment_id,
                    anchor_target_indices=[anchor_index],
                    target_region_indices=region_target_indices,
                    matched_initial_indices=matched_initial_indices,
                    unmatched_target_indices=unmatched_target_indices,
                    estimated_insertions_by_species=estimated_insertions_by_species,
                    metrics={
                        "target_region_size": float(len(region_target_indices)),
                        "matched_initial_count": float(len(matched_initial_indices)),
                        "unmatched_target_count": float(len(unmatched_target_indices)),
                        "inserted_atom_count": float(total_insertions),
                        "region_radius": float(candidate_radius),
                        **proxy_metrics,
                    },
                    notes=[
                        f"Local region extracted around anchor target index {anchor_index}.",
                        f"Estimated insertions: {total_insertions}.",
                        f"Region radius: {candidate_radius:.2f} A.",
                    ],
                )
            )

    candidates.sort(
        key=lambda item: (
            float(item.metrics.get("proxy_total_host_hard_overlaps", float("inf"))),
            float(item.metrics.get("proxy_host_hard_overlap_site_count", float("inf"))),
            float(item.metrics.get("inserted_atom_count", float("inf"))),
            float(item.metrics.get("target_region_size", float("inf"))),
            -float(item.metrics.get("proxy_min_insert_clearance", 0.0)),
            item.region_id,
        )
    )
    return candidates[:max_regions]


def extract_local_closure_problem(
    working_initial_structure: Structure,
    aligned_working_target_structure: Structure,
    active_region_candidate: ActiveRegionCandidate,
    partial_match_result: PartialMatchResult,
    *,
    anchor_species: tuple[str, ...],
    context_shell_radius: float = 3.5,
) -> LocalClosureProblem:
    """Build a local closure problem and frozen context shell from an active region."""
    local_initial = _subset_structure_by_indices(
        working_initial_structure,
        active_region_candidate.matched_initial_indices,
        comment_suffix="[local initial]",
    )
    local_target = _subset_structure_by_indices(
        aligned_working_target_structure,
        active_region_candidate.target_region_indices,
        comment_suffix="[local target]",
    )
    context_indices = [
        index
        for index in _indices_within_radius(
            working_initial_structure,
            active_region_candidate.matched_initial_indices,
            context_shell_radius,
        )
        if index not in set(active_region_candidate.matched_initial_indices)
    ]
    context_shell = _subset_structure_by_indices(
        working_initial_structure,
        context_indices,
        comment_suffix="[context shell]",
    )
    host_structure = _combine_structures(
        local_initial,
        context_shell,
        comment=f"{local_initial.comment} [host+context]",
    )
    local_delta: dict[str, int] = {}
    for specie in sorted(set(local_initial.composition).union(local_target.composition)):
        count = local_target.composition.get(specie, 0) - local_initial.composition.get(specie, 0)
        if count != 0:
            local_delta[specie] = count
    local_pairwise_cutoffs = derive_pairwise_clearance_cutoffs(host_structure, local_target)
    local_partial_match = partial_match_structures(local_initial, local_target)
    local_working_pair = WorkingPair(
        initial=local_initial,
        target=local_target,
        initial_copies=1,
        target_copies=1,
        initial_grid=(1, 1, 1),
        target_grid=(1, 1, 1),
        scale_multiplier=1,
        working_reservoir_delta=local_delta,
        anchor_species=tuple(specie for specie in anchor_species if specie in local_target.composition),
        alignment_policy="local_region",
        scope="local",
        alignment_metrics={
            "region_id": active_region_candidate.region_id,
            "context_shell_atom_count": float(context_shell.natoms),
        },
        raw_target=local_target,
        alignment_id=active_region_candidate.region_id,
        notes=list(active_region_candidate.notes)
        + [f"Extracted local closure problem with context shell radius {context_shell_radius:.2f} A."],
    )
    return LocalClosureProblem(
        problem_id=active_region_candidate.region_id,
        alignment_id=active_region_candidate.alignment_id,
        region=active_region_candidate,
        working_pair=local_working_pair,
        context_shell=context_shell,
        host_structure=host_structure,
        pairwise_cutoffs=local_pairwise_cutoffs,
        local_reservoir_delta=local_delta,
        partial_match=local_partial_match,
        notes=list(local_working_pair.notes),
    )


def derive_pairwise_clearance_cutoffs(
    initial_structure: Structure,
    target_structure: Structure,
    safety_factor: float = 0.75,
) -> dict[tuple[str, str], float]:
    """Derive symmetric hard-overlap cutoffs from endpoint nearest-neighbor distances."""
    if safety_factor <= 0.0:
        raise ValueError("safety_factor must be positive.")

    def collect_pair_mins(structure: Structure) -> dict[tuple[str, str], float]:
        distances = _pairwise_distances(structure)
        pair_mins: dict[tuple[str, str], float] = {}
        for i in range(structure.natoms):
            for j in range(i + 1, structure.natoms):
                distance = float(distances[i, j])
                if distance <= 1.0e-8:
                    continue
                key = tuple(sorted((structure.species[i], structure.species[j])))
                current = pair_mins.get(key)
                if current is None or distance < current:
                    pair_mins[key] = distance
        return pair_mins

    initial_mins = collect_pair_mins(initial_structure)
    target_mins = collect_pair_mins(target_structure)
    all_mins = list(initial_mins.values()) + list(target_mins.values())
    global_min = min(all_mins) if all_mins else 1.0
    species = sorted(set(initial_structure.species).union(target_structure.species))
    cutoffs: dict[tuple[str, str], float] = {}

    for left in species:
        for right in species:
            key = tuple(sorted((left, right)))
            observed = []
            if key in initial_mins:
                observed.append(initial_mins[key])
            if key in target_mins:
                observed.append(target_mins[key])
            cutoff = min(observed) * safety_factor if observed else global_min * safety_factor
            cutoffs[(left, right)] = float(cutoff)
    return cutoffs


def _copy_candidate_site(site: CandidateSite) -> CandidateSite:
    return CandidateSite(
        token=site.token,
        species=site.species,
        frac_coords=site.frac_coords.copy(),
        source=site.source,
        local_env_score=site.local_env_score,
        metadata=dict(site.metadata),
    )


def _candidate_site_signature(site: CandidateSite) -> tuple[str, tuple[float, float, float]]:
    return site.token, tuple(float(value) for value in np.round(site.frac_coords, 6))


def _closure_candidate_id(alignment_id: str, ordinal: int) -> str:
    return f"closure_{alignment_id}_{ordinal:03d}"


def _copy_insertion_set_candidate(candidate: InsertionSetCandidate) -> InsertionSetCandidate:
    return InsertionSetCandidate(
        candidate_id=candidate.candidate_id,
        alignment_id=candidate.alignment_id,
        target=candidate.target,
        partial_match=candidate.partial_match,
        selected_sites=[_copy_candidate_site(site) for site in candidate.selected_sites],
        required_insertions_by_species=dict(candidate.required_insertions_by_species),
        assigned_target_indices={key: list(value) for key, value in candidate.assigned_target_indices.items()},
        matched_pairs=list(candidate.matched_pairs),
        closure_proxy_metrics=dict(candidate.closure_proxy_metrics),
        initial_override=candidate.initial_override,
        precheck_host_override=candidate.precheck_host_override,
        repair_metadata=dict(candidate.repair_metadata),
        notes=list(candidate.notes),
    )


def _structure_from_coords(base: Structure, frac_coords: np.ndarray, *, comment_suffix: str) -> Structure:
    return Structure(
        lattice=base.lattice.copy(),
        species=list(base.species),
        frac_coords=np.mod(frac_coords, 1.0),
        comment=f"{base.comment} {comment_suffix}",
    )


def _remove_structure_indices(base: Structure, indices: list[int], *, comment_suffix: str) -> Structure:
    if not indices:
        return base
    mask = np.ones(base.natoms, dtype=bool)
    mask[np.array(sorted(set(indices)), dtype=int)] = False
    return Structure(
        lattice=base.lattice.copy(),
        species=[species for index, species in enumerate(base.species) if mask[index]],
        frac_coords=np.mod(base.frac_coords[mask], 1.0),
        comment=f"{base.comment} {comment_suffix}",
    )


def _host_structure_for_candidate(
    local_problem: LocalClosureProblem,
    candidate: InsertionSetCandidate,
) -> Structure:
    return candidate.precheck_host_override or local_problem.host_structure


def _candidate_metrics_against_host(
    host_structure: Structure,
    candidate: InsertionSetCandidate,
    pairwise_cutoffs: dict[tuple[str, str], float],
) -> dict[str, float | bool | str]:
    metrics = summarize_insertion_set(
        host_structure,
        candidate.selected_sites,
        pairwise_cutoffs,
        expected_inserted_atom_count=sum(candidate.required_insertions_by_species.values()),
    )
    metrics["precheck_passed"] = False
    metrics["precheck_reason"] = "pending"
    metrics["target_site_recovery_fraction"] = float(
        len(candidate.selected_sites) / max(sum(candidate.required_insertions_by_species.values()), 1)
    )
    return metrics


def _residual_metric_key(metrics: dict[str, float | bool | str]) -> tuple[float, float, float, float, float]:
    return (
        float(metrics.get("total_host_hard_overlaps", float("inf"))),
        float(metrics.get("host_hard_overlap_site_count", float("inf"))),
        float(metrics.get("total_insert_hard_overlaps", float("inf"))),
        float(metrics.get("total_hard_overlap_count", float("inf"))),
        -float(metrics.get("min_insert_clearance", 0.0)),
    )


def _candidate_repair_provenance(candidate: InsertionSetCandidate) -> dict[str, object]:
    attempts = list(candidate.repair_metadata.get("residual_overlap_resolution", []))
    matched_swap = dict(candidate.repair_metadata.get("matched_assignment_swap", {}))
    promoted_blocking_host_index = candidate.repair_metadata.get("promoted_blocking_host_index")
    promoted_blocking_host_species = candidate.repair_metadata.get("promoted_blocking_host_species")
    repair_sequence = [str(entry.get("stage", "")) for entry in attempts if entry.get("stage")]

    repair_kind = "none"
    if matched_swap:
        repair_kind = "matched_assignment_swap"
    elif promoted_blocking_host_index is not None:
        repair_kind = "blocking_host_promotion"
    elif repair_sequence:
        repair_kind = repair_sequence[-1]

    return {
        "used_repair": bool(repair_sequence or matched_swap or promoted_blocking_host_index is not None),
        "repair_kind": repair_kind,
        "repair_attempt_count": len(attempts),
        "repair_sequence": repair_sequence,
        "matched_assignment_swap": matched_swap,
        "promoted_blocking_host_index": promoted_blocking_host_index,
        "promoted_blocking_host_species": promoted_blocking_host_species,
    }


def _build_target_candidate_sites(
    initial_working_structure: Structure,
    target_structure: Structure,
    target_indices: list[int],
) -> list[CandidateSite]:
    sites: list[CandidateSite] = []
    for index in sorted(target_indices):
        frac_coords = np.mod(target_structure.frac_coords[index], 1.0)
        specie = target_structure.species[index]
        sites.append(
            CandidateSite(
                token=f"target_site_{index:03d}",
                species=specie,
                frac_coords=frac_coords,
                source="reservoir_assignment",
                local_env_score=score_site_local_env(initial_working_structure, frac_coords, specie),
                metadata={
                    "final_index": index,
                    "projection_mode": "aligned_target",
                    "target_frac_coords": frac_coords.tolist(),
                },
            )
        )
    return sites


def _local_search_directions(
    repulsion_frac: np.ndarray,
    nearest_frac: np.ndarray,
    lattice: np.ndarray,
) -> list[np.ndarray]:
    """Return a deterministic set of fractional directions for local insert sampling."""
    base_vectors = [
        repulsion_frac,
        nearest_frac,
        repulsion_frac + nearest_frac,
        repulsion_frac - nearest_frac,
        -repulsion_frac,
        -nearest_frac,
        np.array([1.0, 0.0, 0.0], dtype=float),
        np.array([-1.0, 0.0, 0.0], dtype=float),
        np.array([0.0, 1.0, 0.0], dtype=float),
        np.array([0.0, -1.0, 0.0], dtype=float),
        np.array([0.0, 0.0, 1.0], dtype=float),
        np.array([0.0, 0.0, -1.0], dtype=float),
        np.array([1.0, 1.0, 0.0], dtype=float),
        np.array([1.0, -1.0, 0.0], dtype=float),
        np.array([1.0, 0.0, 1.0], dtype=float),
        np.array([1.0, 0.0, -1.0], dtype=float),
        np.array([0.0, 1.0, 1.0], dtype=float),
        np.array([0.0, 1.0, -1.0], dtype=float),
        np.array([1.0, 1.0, 1.0], dtype=float),
        np.array([1.0, 1.0, -1.0], dtype=float),
        np.array([1.0, -1.0, 1.0], dtype=float),
        np.array([-1.0, 1.0, 1.0], dtype=float),
    ]
    unique: list[np.ndarray] = []
    seen: set[tuple[float, float, float]] = set()
    for vector_frac in base_vectors:
        cart = vector_frac @ lattice
        norm = float(np.linalg.norm(cart))
        if norm <= 1.0e-8:
            continue
        normalized_cart = cart / norm
        key = tuple(float(value) for value in np.round(normalized_cart, 6))
        neg_key = tuple(float(value) for value in np.round(-normalized_cart, 6))
        if key in seen or neg_key in seen:
            continue
        seen.add(key)
        unique.append(vector_frac)
    return unique


def score_projected_insertion_sites(
    initial_working_structure: Structure,
    projected_sites: list[CandidateSite],
    pairwise_cutoffs: dict[tuple[str, str], float],
) -> list[CandidateSite]:
    """Score endpoint-projected insertion sites before materialization."""
    scored: list[CandidateSite] = []
    inverse_lattice = np.linalg.inv(initial_working_structure.lattice)
    for site in projected_sites:
        metadata = dict(site.metadata)
        if initial_working_structure.natoms:
            deltas = wrap_to_center(initial_working_structure.frac_coords - site.frac_coords[None, :])
            cart_deltas = deltas @ initial_working_structure.lattice
            distances = np.linalg.norm(cart_deltas, axis=1)
            nearest_index = int(np.argmin(distances))
            nearest_species = initial_working_structure.species[nearest_index]
            min_clearance = float(distances[nearest_index])
            hard_overlap_count = 0
            repulsion_cart = np.zeros(3)
            for atom_species, delta_cart, distance in zip(initial_working_structure.species, cart_deltas, distances):
                cutoff = pairwise_cutoffs.get((site.species, atom_species), 0.0)
                if distance < cutoff:
                    hard_overlap_count += 1
                influence_radius = max(cutoff * 1.25, 1.0e-6)
                if distance <= influence_radius:
                    away_cart = -delta_cart
                    scale = 1.0 / max(distance, cutoff * 0.25, 1.0e-6)
                    repulsion_cart += away_cart * scale
            nearest_clearance_vector_frac = (-deltas[nearest_index]).tolist()
            repulsion_vector_frac = (repulsion_cart @ inverse_lattice).tolist()
        else:
            nearest_species = None
            min_clearance = 0.0
            hard_overlap_count = 0
            nearest_clearance_vector_frac = [0.0, 0.0, 0.0]
            repulsion_vector_frac = [0.0, 0.0, 0.0]

        metadata.update(
            {
                "min_clearance": min_clearance,
                "hard_overlap_count": float(hard_overlap_count),
                "nearest_conflict_species": nearest_species,
                "nearest_conflict_index": nearest_index if initial_working_structure.natoms else None,
                "nearest_clearance_vector_frac": nearest_clearance_vector_frac,
                "repulsion_vector_frac": repulsion_vector_frac,
                "distance_to_projected_target": 0.0,
                "host_clearance_gap": float(
                    max(
                        pairwise_cutoffs.get((site.species, nearest_species), 0.0) - min_clearance,
                        0.0,
                    )
                ),
                "hard_violation": bool(hard_overlap_count > 0),
                "site_score": float(hard_overlap_count * 100.0 - min_clearance - site.local_env_score * 0.1),
            }
        )
        scored.append(
            CandidateSite(
                token=site.token,
                species=site.species,
                frac_coords=site.frac_coords.copy(),
                source=site.source,
                local_env_score=site.local_env_score,
                metadata=metadata,
            )
        )

    scored.sort(
        key=lambda site: (
            int(site.metadata.get("hard_overlap_count", 0)),
            -float(site.metadata.get("min_clearance", 0.0)),
            -site.local_env_score,
            site.token,
        )
    )
    return scored


def summarize_insertion_set(
    initial_working_structure: Structure,
    selected_sites: list[CandidateSite],
    pairwise_cutoffs: dict[tuple[str, str], float],
    *,
    expected_inserted_atom_count: int | None = None,
) -> dict[str, float]:
    """Summarize hard-overlap and clearance metrics for a full insertion-set candidate."""
    if not selected_sites:
        return {
            "inserted_atom_count": float(expected_inserted_atom_count or 0),
            "selected_site_count": 0.0,
            "hard_overlap_site_count": 0.0,
            "total_hard_overlap_count": 0.0,
            "min_insert_clearance": 0.0,
            "mean_insert_clearance": 0.0,
            "target_site_recovery_fraction": 1.0 if (expected_inserted_atom_count or 0) == 0 else 0.0,
        }

    site_min_clearances = [float("inf")] * len(selected_sites)
    host_hard_counts = [0] * len(selected_sites)
    insert_hard_counts = [0] * len(selected_sites)
    lattice = initial_working_structure.lattice

    for index, site in enumerate(selected_sites):
        if initial_working_structure.natoms:
            deltas = wrap_to_center(initial_working_structure.frac_coords - site.frac_coords[None, :])
            distances = np.linalg.norm(deltas @ lattice, axis=1)
            if len(distances):
                site_min_clearances[index] = min(site_min_clearances[index], float(np.min(distances)))
            for atom_species, distance in zip(initial_working_structure.species, distances):
                if distance < pairwise_cutoffs.get((site.species, atom_species), 0.0):
                    host_hard_counts[index] += 1

    for left in range(len(selected_sites)):
        for right in range(left + 1, len(selected_sites)):
            delta = wrap_to_center(selected_sites[left].frac_coords - selected_sites[right].frac_coords)
            distance = float(np.linalg.norm(delta @ lattice))
            site_min_clearances[left] = min(site_min_clearances[left], distance)
            site_min_clearances[right] = min(site_min_clearances[right], distance)
            cutoff = pairwise_cutoffs.get((selected_sites[left].species, selected_sites[right].species), 0.0)
            if distance < cutoff:
                insert_hard_counts[left] += 1
                insert_hard_counts[right] += 1

    finite_clearances = [value if np.isfinite(value) else 0.0 for value in site_min_clearances]
    expected = expected_inserted_atom_count if expected_inserted_atom_count is not None else len(selected_sites)
    site_hard_counts = [host + insert for host, insert in zip(host_hard_counts, insert_hard_counts)]
    return {
        "inserted_atom_count": float(expected),
        "selected_site_count": float(len(selected_sites)),
        "hard_overlap_site_count": float(sum(1 for count in site_hard_counts if count > 0)),
        "total_hard_overlap_count": float(sum(site_hard_counts)),
        "host_hard_overlap_site_count": float(sum(1 for count in host_hard_counts if count > 0)),
        "total_host_hard_overlaps": float(sum(host_hard_counts)),
        "insert_hard_overlap_site_count": float(sum(1 for count in insert_hard_counts if count > 0)),
        "total_insert_hard_overlaps": float(sum(insert_hard_counts)),
        "min_insert_clearance": float(min(finite_clearances) if finite_clearances else 0.0),
        "mean_insert_clearance": float(np.mean(finite_clearances) if finite_clearances else 0.0),
        "target_site_recovery_fraction": float(len(selected_sites) / max(expected, 1)),
    }


def solve_anchor_constrained_partial_match(
    initial_working_structure: Structure,
    aligned_target_structure: Structure,
    *,
    anchor_species: tuple[str, ...] = (),
    reservoir_species: set[str] | None = None,
    pairwise_cutoffs: dict[tuple[str, str], float],
    host_structure: Structure | None = None,
    dummy_cost: float = 5.0,
    displacement_weight: float = 1.0,
    insertion_weight: float = 1.0,
    hard_overlap_penalty: float = 100.0,
) -> ReservoirAwareMatchResult:
    """Assign existing atoms and reservoir insertions onto target sites with anchor constraints."""
    reservoir_species = reservoir_species or set()
    host_for_scoring = host_structure or initial_working_structure
    avg_lattice = 0.5 * (initial_working_structure.lattice + aligned_target_structure.lattice)
    species_order = sorted(set(initial_working_structure.species).union(aligned_target_structure.species))
    initial_groups: dict[str, list[int]] = {}
    target_groups: dict[str, list[int]] = {}
    for index, specie in enumerate(initial_working_structure.species):
        initial_groups.setdefault(specie, []).append(index)
    for index, specie in enumerate(aligned_target_structure.species):
        target_groups.setdefault(specie, []).append(index)

    matched_pairs: list[tuple[int, int]] = []
    inserted_target_indices: list[int] = []
    unmatched_initial: list[int] = []
    total_cost = 0.0
    displacement_cost = 0.0
    insertion_cost = 0.0
    notes: list[str] = []
    predicted_sites: list[CandidateSite] = []

    for specie in species_order:
        initial_indices = initial_groups.get(specie, [])
        target_indices = target_groups.get(specie, [])
        if not target_indices:
            unmatched_initial.extend(initial_indices)
            continue
        if not initial_indices and specie not in reservoir_species:
            notes.append(f"Species {specie} has target sites but no initial atoms and is not reservoir-backed.")
            continue

        if specie in anchor_species and len(initial_indices) != len(target_indices):
            notes.append(f"Anchor species {specie} count mismatch prevents exact closure.")
            continue

        if specie in reservoir_species:
            if len(initial_indices) > len(target_indices):
                unmatched_initial.extend(initial_indices[len(target_indices) :])
                initial_indices = initial_indices[: len(target_indices)]
            insertion_count = max(len(target_indices) - len(initial_indices), 0)
            target_sites = _build_target_candidate_sites(host_for_scoring, aligned_target_structure, target_indices)
            scored_target_sites = score_projected_insertion_sites(
                host_for_scoring,
                target_sites,
                pairwise_cutoffs,
            )
            site_score_by_index = {
                int(site.metadata["final_index"]): site
                for site in scored_target_sites
            }
            cost_matrix = np.zeros((len(initial_indices) + insertion_count, len(target_indices)), dtype=float)
            if initial_indices:
                cost_matrix[: len(initial_indices), :] = displacement_weight * build_cost_matrix(
                    initial_working_structure.frac_coords[initial_indices],
                    aligned_target_structure.frac_coords[target_indices],
                    np.zeros(3),
                    avg_lattice,
                )
            for column, target_index in enumerate(target_indices):
                scored_site = site_score_by_index[target_index]
                min_clearance = float(scored_site.metadata.get("min_clearance", 0.0))
                hard_overlap_count = float(scored_site.metadata.get("hard_overlap_count", 0.0))
                cutoff = pairwise_cutoffs.get((specie, scored_site.metadata.get("nearest_conflict_species")), 0.0)
                clearance_gap = max(cutoff - min_clearance, 0.0)
                insert_cost = insertion_weight * (
                    hard_overlap_penalty * hard_overlap_count + clearance_gap * 25.0 - min_clearance
                )
                if insertion_count:
                    cost_matrix[len(initial_indices) :, column] = insert_cost
                site_score_by_index[target_index].metadata["reservoir_insert_cost"] = float(insert_cost)

            row_ind, col_ind = solve_assignment(cost_matrix)
            for row, col in zip(row_ind.tolist(), col_ind.tolist()):
                target_index = target_indices[col]
                if row < len(initial_indices):
                    left_index = initial_indices[row]
                    matched_pairs.append((left_index, target_index))
                    displacement_cost += float(cost_matrix[row, col])
                else:
                    inserted_target_indices.append(target_index)
                    predicted_sites.append(site_score_by_index[target_index])
                    insertion_cost += float(cost_matrix[row, col])
            total_cost += float(cost_matrix[row_ind, col_ind].sum())
            continue

        if len(initial_indices) != len(target_indices):
            notes.append(f"Non-reservoir species {specie} count mismatch prevents exact closure.")
            continue
        if not initial_indices:
            continue
        cost = displacement_weight * build_cost_matrix(
            initial_working_structure.frac_coords[initial_indices],
            aligned_target_structure.frac_coords[target_indices],
            np.zeros(3),
            avg_lattice,
        )
        row_ind, col_ind = solve_assignment(cost)
        for row, col in zip(row_ind.tolist(), col_ind.tolist()):
            matched_pairs.append((initial_indices[row], target_indices[col]))
            displacement_cost += float(cost[row, col])
        total_cost += float(cost[row_ind, col_ind].sum())

    matched_pairs.sort()
    inserted_target_indices.sort()
    unmatched_initial.sort()
    predicted_overlap_metrics = summarize_insertion_set(
        host_for_scoring,
        predicted_sites,
        pairwise_cutoffs,
        expected_inserted_atom_count=len(inserted_target_indices),
    )
    return ReservoirAwareMatchResult(
        matched_pairs=matched_pairs,
        inserted_target_indices=inserted_target_indices,
        unmatched_initial=unmatched_initial,
        cost=float(total_cost),
        cost_breakdown={
            "displacement_cost": float(displacement_cost),
            "insertion_cost": float(insertion_cost),
        },
        predicted_overlap_metrics=predicted_overlap_metrics,
        notes=notes,
    )


def generate_open_insert_positions_near_targets(
    host_structure: Structure,
    target_insert_sites: list[CandidateSite],
    pairwise_cutoffs: dict[tuple[str, str], float],
    *,
    local_search_radius: float = 0.75,
    max_local_candidates: int = 6,
) -> dict[str, list[CandidateSite]]:
    """Generate a small deterministic set of locally open positions near each target insert site."""
    inverse_lattice = np.linalg.inv(host_structure.lattice)
    local_positions: dict[str, list[CandidateSite]] = {}
    for target_site in target_insert_sites:
        scored_target = score_projected_insertion_sites(host_structure, [target_site], pairwise_cutoffs)[0]
        candidate_sites: list[CandidateSite] = [scored_target]
        repulsion_frac = np.array(scored_target.metadata.get("repulsion_vector_frac", [0.0, 0.0, 0.0]), dtype=float)
        nearest_frac = np.array(
            scored_target.metadata.get("nearest_clearance_vector_frac", [0.0, 0.0, 0.0]),
            dtype=float,
        )
        shift_vectors = _local_search_directions(repulsion_frac, nearest_frac, host_structure.lattice)
        min_clearance = float(scored_target.metadata.get("min_clearance", 0.0))
        nearest_species = scored_target.metadata.get("nearest_conflict_species")
        target_clearance = pairwise_cutoffs.get((target_site.species, nearest_species), 0.0)
        base_shift_distance = max(0.15, target_clearance - min_clearance + 0.15)
        trial_radii = sorted(
            {
                round(value, 6)
                for value in (
                    0.0,
                    min(local_search_radius, base_shift_distance * 0.5),
                    min(local_search_radius, base_shift_distance),
                    min(local_search_radius, max(base_shift_distance * 1.5, 0.35)),
                    local_search_radius,
                )
            }
        )

        variant_index = 1
        for radius in trial_radii:
            if radius <= 1.0e-8:
                continue
            for vector_frac in shift_vectors:
                vector_cart = vector_frac @ host_structure.lattice
                norm = float(np.linalg.norm(vector_cart))
                if norm <= 1.0e-8:
                    continue
                shift_cart = vector_cart / norm * radius
                shift_frac = shift_cart @ inverse_lattice
                shifted = CandidateSite(
                    token=f"{target_site.token}_local_{variant_index:02d}",
                    species=target_site.species,
                    frac_coords=np.mod(target_site.frac_coords + shift_frac, 1.0),
                    source="local_insert",
                    local_env_score=target_site.local_env_score,
                    metadata=dict(target_site.metadata),
                )
                shifted.metadata["target_frac_coords"] = target_site.frac_coords.tolist()
                shifted.metadata["distance_to_projected_target"] = float(np.linalg.norm(shift_cart))
                shifted.metadata["local_variant_index"] = float(variant_index)
                shifted.metadata["sample_radius"] = float(radius)
                candidate_sites.append(score_projected_insertion_sites(host_structure, [shifted], pairwise_cutoffs)[0])
                variant_index += 1

        seen: set[tuple[str, tuple[float, float, float]]] = set()
        deduped: list[CandidateSite] = []
        for candidate in candidate_sites:
            key = _candidate_site_signature(candidate)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)
        deduped.sort(
            key=lambda site: (
                int(site.metadata.get("hard_overlap_count", 0)),
                -float(site.metadata.get("min_clearance", 0.0)),
                float(site.metadata.get("host_clearance_gap", 0.0)),
                float(site.metadata.get("distance_to_projected_target", 0.0)),
                site.token,
            )
        )
        local_positions[target_site.token] = deduped[:max_local_candidates]
    return local_positions


def build_insert_option_conflict_matrix(
    host_structure: Structure,
    local_position_map: dict[str, list[CandidateSite]],
    pairwise_cutoffs: dict[tuple[str, str], float],
) -> dict[str, dict[object, dict[str, float | bool]]]:
    """Build host and insert-insert conflict metrics for local insert options."""
    option_metrics: dict[str, dict[str, float | bool]] = {}
    pair_metrics: dict[tuple[str, str], dict[str, float | bool]] = {}
    lattice = host_structure.lattice

    for options in local_position_map.values():
        for option in options:
            min_clearance = float(option.metadata.get("min_clearance", 0.0))
            host_hard_overlap_count = float(option.metadata.get("hard_overlap_count", 0.0))
            nearest_species = option.metadata.get("nearest_conflict_species")
            cutoff = pairwise_cutoffs.get((option.species, nearest_species), 0.0)
            clearance_gap = max(cutoff - min_clearance, 0.0)
            distance_to_target = float(option.metadata.get("distance_to_projected_target", 0.0))
            option_metrics[option.token] = {
                "host_hard_overlap_count": host_hard_overlap_count,
                "host_min_clearance": min_clearance,
                "host_clearance_gap": float(clearance_gap),
                "distance_to_target": distance_to_target,
                "host_cost": float(host_hard_overlap_count * 120.0 + clearance_gap * 30.0 + distance_to_target * 0.2),
            }

    grouped_tokens = sorted(local_position_map)
    for left_index, left_group in enumerate(grouped_tokens):
        for right_group in grouped_tokens[left_index + 1 :]:
            for left_option in local_position_map[left_group]:
                for right_option in local_position_map[right_group]:
                    delta = wrap_to_center(left_option.frac_coords - right_option.frac_coords)
                    pair_distance = float(np.linalg.norm(delta @ lattice))
                    cutoff = pairwise_cutoffs.get((left_option.species, right_option.species), 0.0)
                    clearance_gap = max(cutoff - pair_distance, 0.0)
                    hard_overlap = bool(pair_distance < cutoff)
                    pair_metrics[tuple(sorted((left_option.token, right_option.token)))] = {
                        "pair_distance": pair_distance,
                        "pair_cutoff": float(cutoff),
                        "pair_clearance_gap": float(clearance_gap),
                        "pair_hard_overlap": hard_overlap,
                        "pair_cost": float((150.0 if hard_overlap else 0.0) + clearance_gap * 35.0),
                    }

    return {
        "option_metrics": option_metrics,
        "pair_metrics": pair_metrics,
    }


def select_conflict_aware_insert_position_set(
    local_position_map: dict[str, list[CandidateSite]],
    conflict_matrix: dict[str, dict[object, dict[str, float | bool]]],
) -> list[CandidateSite]:
    """Select one insert position per target site while accounting for global option conflicts."""
    option_metrics = conflict_matrix["option_metrics"]
    pair_metrics = conflict_matrix["pair_metrics"]

    def pair_cost(left_token: str, right_token: str) -> float:
        if left_token == right_token:
            return 0.0
        key = tuple(sorted((left_token, right_token)))
        return float(pair_metrics.get(key, {}).get("pair_cost", 0.0))

    def pair_overlap_summary(candidate_token: str, selected_tokens: list[str]) -> tuple[float, float]:
        hard_count = 0.0
        gap_total = 0.0
        for selected_token in selected_tokens:
            key = tuple(sorted((candidate_token, selected_token)))
            pair_data = pair_metrics.get(key, {})
            hard_count += 1.0 if bool(pair_data.get("pair_hard_overlap", False)) else 0.0
            gap_total += float(pair_data.get("pair_clearance_gap", 0.0))
        return hard_count, gap_total

    target_tokens = sorted(
        local_position_map,
        key=lambda token: (
            sum(
                1
                for option in local_position_map[token]
                if float(option_metrics[option.token]["host_hard_overlap_count"]) <= 0.0
            ),
            min(float(option_metrics[option.token]["host_cost"]) for option in local_position_map[token]),
            token,
        ),
    )
    selected: dict[str, CandidateSite] = {}

    for target_token in target_tokens:
        best_option = min(
            local_position_map[target_token],
            key=lambda option: (
                float(option_metrics[option.token]["host_hard_overlap_count"]),
                float(option_metrics[option.token]["host_clearance_gap"]),
                pair_overlap_summary(option.token, [chosen.token for chosen in selected.values()])[0],
                pair_overlap_summary(option.token, [chosen.token for chosen in selected.values()])[1],
                float(option_metrics[option.token]["distance_to_target"]),
                float(option_metrics[option.token]["host_cost"])
                + sum(pair_cost(option.token, chosen.token) for chosen in selected.values()),
                option.token,
            ),
        )
        selected[target_token] = _copy_candidate_site(best_option)

    return [selected[token] for token in sorted(selected)]


def refine_insert_position_set_by_local_swaps(
    host_structure: Structure,
    current_sites: list[CandidateSite],
    local_position_map: dict[str, list[CandidateSite]],
    pairwise_cutoffs: dict[tuple[str, str], float],
    conflict_matrix: dict[str, dict[object, dict[str, float | bool]]],
    *,
    max_passes: int = 3,
) -> list[CandidateSite]:
    """Refine a selected insert-position set by deterministic local swaps."""
    option_metrics = conflict_matrix["option_metrics"]
    pair_metrics = conflict_matrix["pair_metrics"]
    current_by_target = {
        site.token.split("_local_")[0]: _copy_candidate_site(site)
        for site in current_sites
    }

    def total_cost(sites_by_target: dict[str, CandidateSite]) -> tuple[float, float, float, float, float, float]:
        sites = [sites_by_target[token] for token in sorted(sites_by_target)]
        metrics = summarize_insertion_set(
            host_structure,
            sites,
            pairwise_cutoffs,
            expected_inserted_atom_count=len(sites),
        )
        host_cost = sum(float(option_metrics[site.token]["host_cost"]) for site in sites)
        pair_cost_total = 0.0
        for left_index, left_site in enumerate(sites):
            for right_site in sites[left_index + 1 :]:
                key = tuple(sorted((left_site.token, right_site.token)))
                pair_cost_total += float(pair_metrics.get(key, {}).get("pair_cost", 0.0))
        objective = (
            metrics["total_host_hard_overlaps"] * 400.0
            + metrics["host_hard_overlap_site_count"] * 150.0
            + metrics["total_insert_hard_overlaps"] * 120.0
            + metrics["insert_hard_overlap_site_count"] * 50.0
            + host_cost
            + pair_cost_total
            - metrics["min_insert_clearance"]
        )
        return (
            float(metrics["total_host_hard_overlaps"]),
            float(metrics["host_hard_overlap_site_count"]),
            float(metrics["total_insert_hard_overlaps"]),
            float(metrics["insert_hard_overlap_site_count"]),
            -float(metrics["min_insert_clearance"]),
            float(objective),
        )

    best_cost = total_cost(current_by_target)
    for _ in range(max_passes):
        improved = False
        for target_token in sorted(current_by_target):
            current_option = current_by_target[target_token]
            for alternative in local_position_map[target_token]:
                if alternative.token == current_option.token:
                    continue
                trial = dict(current_by_target)
                trial[target_token] = _copy_candidate_site(alternative)
                trial_cost = total_cost(trial)
                if trial_cost < best_cost:
                    current_by_target = trial
                    best_cost = trial_cost
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    return [current_by_target[token] for token in sorted(current_by_target)]


def relax_inserted_atoms_on_frozen_host(
    host_structure: Structure,
    inserted_sites: list[CandidateSite],
    pairwise_cutoffs: dict[tuple[str, str], float],
    *,
    max_steps: int = 6,
    step_size: float = 0.18,
    target_attraction_weight: float = 0.2,
) -> tuple[list[CandidateSite], dict[str, float]]:
    """Apply a tiny deterministic repulsive relaxation to inserted atoms while keeping the host fixed."""
    if not inserted_sites:
        return [], {
            "hard_overlap_site_count": 0.0,
            "total_hard_overlap_count": 0.0,
            "min_insert_clearance": 0.0,
            "mean_insert_clearance": 0.0,
        }

    inverse_lattice = np.linalg.inv(host_structure.lattice)
    current_sites = [_copy_candidate_site(site) for site in inserted_sites]
    best_sites = [_copy_candidate_site(site) for site in current_sites]
    best_metrics = summarize_insertion_set(
        host_structure,
        best_sites,
        pairwise_cutoffs,
        expected_inserted_atom_count=len(best_sites),
    )
    best_key = (
        best_metrics["total_hard_overlap_count"],
        best_metrics["hard_overlap_site_count"],
        -best_metrics["min_insert_clearance"],
    )

    for _ in range(max_steps):
        updated_sites = [_copy_candidate_site(site) for site in current_sites]
        for index, site in enumerate(updated_sites):
            repulsion_cart = np.zeros(3)
            deltas = wrap_to_center(host_structure.frac_coords - site.frac_coords[None, :])
            host_cart_deltas = deltas @ host_structure.lattice
            host_distances = np.linalg.norm(host_cart_deltas, axis=1)
            for atom_species, delta_cart, distance in zip(host_structure.species, host_cart_deltas, host_distances):
                cutoff = pairwise_cutoffs.get((site.species, atom_species), 0.0)
                if distance <= max(cutoff * 1.2, 1.0e-6):
                    away_cart = -delta_cart
                    repulsion_cart += away_cart / max(distance, cutoff * 0.25, 1.0e-6)

            for other_index, other_site in enumerate(current_sites):
                if other_index == index:
                    continue
                delta = wrap_to_center(other_site.frac_coords - site.frac_coords)
                delta_cart = delta @ host_structure.lattice
                distance = float(np.linalg.norm(delta_cart))
                cutoff = pairwise_cutoffs.get((site.species, other_site.species), 0.0)
                if distance <= max(cutoff * 1.15, 1.0e-6):
                    repulsion_cart += (-delta_cart) / max(distance, cutoff * 0.25, 1.0e-6)

            target_frac = np.array(site.metadata.get("target_frac_coords", site.frac_coords.tolist()), dtype=float)
            target_delta = wrap_to_center(target_frac - site.frac_coords)
            target_cart = target_delta @ host_structure.lattice
            repulsion_cart += target_cart * target_attraction_weight
            norm = float(np.linalg.norm(repulsion_cart))
            if norm <= 1.0e-8:
                continue
            shift_cart = repulsion_cart / norm * step_size
            shift_frac = shift_cart @ inverse_lattice
            site.frac_coords = np.mod(site.frac_coords + shift_frac, 1.0)

        updated_metrics = summarize_insertion_set(
            host_structure,
            updated_sites,
            pairwise_cutoffs,
            expected_inserted_atom_count=len(updated_sites),
        )
        updated_key = (
            updated_metrics["total_hard_overlap_count"],
            updated_metrics["hard_overlap_site_count"],
            -updated_metrics["min_insert_clearance"],
        )
        if updated_key <= best_key:
            best_sites = [_copy_candidate_site(site) for site in updated_sites]
            best_metrics = updated_metrics
            best_key = updated_key
        current_sites = updated_sites

    for site in best_sites:
        site.metadata["relaxed"] = True
    return best_sites, best_metrics


def build_fullsize_closure_candidates_from_assignments(
    working_pair: WorkingPair,
    assignment: ReservoirAwareMatchResult,
    pairwise_cutoffs: dict[tuple[str, str], float],
    *,
    required_insertions_by_species: dict[str, int],
    host_structure: Structure | None = None,
    max_candidates_per_alignment: int = 2,
) -> list[InsertionSetCandidate]:
    """Build a small set of full-size closure candidates from reservoir-aware assignments."""
    host = host_structure or working_pair.initial
    target_insert_sites = _build_target_candidate_sites(
        host,
        working_pair.target,
        assignment.inserted_target_indices,
    )
    local_search_radius = 0.75
    max_local_candidates = 6
    if len(target_insert_sites) <= 12:
        local_search_radius = 1.15
        max_local_candidates = 10
    local_position_map = generate_open_insert_positions_near_targets(
        host,
        target_insert_sites,
        pairwise_cutoffs,
        local_search_radius=local_search_radius,
        max_local_candidates=max_local_candidates,
    )
    conflict_matrix = build_insert_option_conflict_matrix(
        host,
        local_position_map,
        pairwise_cutoffs,
    )
    baseline_sites = select_conflict_aware_insert_position_set(
        local_position_map,
        conflict_matrix,
    )
    partial_match = partial_match_structures(working_pair.initial, working_pair.target)
    expected_inserted_atom_count = sum(required_insertions_by_species.values())

    def build_metrics(selected_sites: list[CandidateSite]) -> dict[str, float | bool | str]:
        metrics = summarize_insertion_set(
            host,
            selected_sites,
            pairwise_cutoffs,
            expected_inserted_atom_count=expected_inserted_atom_count,
        )
        metrics["assignment_cost"] = float(assignment.cost)
        metrics["matched_existing_count"] = float(len(assignment.matched_pairs))
        metrics["precheck_passed"] = False
        metrics["precheck_reason"] = "pending"
        return metrics

    def improvement_key(metrics: dict[str, float | bool | str]) -> tuple[float, float, float, float, float]:
        return (
            float(metrics.get("total_host_hard_overlaps", float("inf"))),
            float(metrics.get("host_hard_overlap_site_count", float("inf"))),
            float(metrics.get("total_insert_hard_overlaps", float("inf"))),
            float(metrics.get("insert_hard_overlap_site_count", float("inf"))),
            -float(metrics.get("min_insert_clearance", 0.0)),
        )

    baseline_metrics = build_metrics(baseline_sites)

    notes = list(assignment.notes)
    if baseline_metrics["hard_overlap_site_count"]:
        notes.append(
            f"Closure candidate contains {int(baseline_metrics['hard_overlap_site_count'])} hard-overlap sites."
        )

    candidates: list[InsertionSetCandidate] = [
        InsertionSetCandidate(
            candidate_id=_closure_candidate_id(working_pair.alignment_id, 0),
            alignment_id=working_pair.alignment_id,
            target=working_pair.target,
            partial_match=partial_match,
            selected_sites=baseline_sites,
            required_insertions_by_species=dict(required_insertions_by_species),
            assigned_target_indices={
                "reservoir": list(assignment.inserted_target_indices),
            },
            matched_pairs=list(assignment.matched_pairs),
            closure_proxy_metrics=baseline_metrics,
            notes=notes,
        )
    ]
    if max_candidates_per_alignment <= 1 or not baseline_sites:
        return candidates

    refined_seed_sites = refine_insert_position_set_by_local_swaps(
        host,
        baseline_sites,
        local_position_map,
        pairwise_cutoffs,
        conflict_matrix,
    )
    refined_sites, refined_metrics = relax_inserted_atoms_on_frozen_host(
        host,
        refined_seed_sites,
        pairwise_cutoffs,
    )
    refined_metrics = build_metrics(refined_sites)
    refined_notes: list[str] = [
        "Applied conflict-aware local swaps across insert options.",
        "Applied frozen-host local relaxation to inserted atoms.",
    ]
    if float(refined_metrics.get("total_host_hard_overlaps", 0.0)) > 0.0:
        rescored_refined_sites = score_projected_insertion_sites(
            host,
            refined_sites,
            pairwise_cutoffs,
        )
        targeted_sites = _repair_candidate_sites(
            host,
            rescored_refined_sites,
            pairwise_cutoffs,
            max_sites_to_repair=max(2, int(refined_metrics.get("host_hard_overlap_site_count", 0.0))),
            shift_scale=1.35,
            max_shift=0.5,
        )
        targeted_sites, targeted_metrics = relax_inserted_atoms_on_frozen_host(
            host,
            targeted_sites,
            pairwise_cutoffs,
            max_steps=8,
            step_size=0.16,
            target_attraction_weight=0.15,
        )
        targeted_metrics = build_metrics(targeted_sites)
        if improvement_key(targeted_metrics) < improvement_key(refined_metrics):
            refined_sites = targeted_sites
            refined_metrics = targeted_metrics
            refined_notes.append("Applied targeted host-overlap repair to residual conflicting sites.")

    if any(
        _candidate_site_signature(left) != _candidate_site_signature(right)
        for left, right in zip(refined_sites, baseline_sites)
    ):
        candidates.append(
            InsertionSetCandidate(
                candidate_id=_closure_candidate_id(working_pair.alignment_id, 1),
                alignment_id=working_pair.alignment_id,
                target=working_pair.target,
                partial_match=partial_match,
                selected_sites=refined_sites,
                required_insertions_by_species=dict(required_insertions_by_species),
                assigned_target_indices={
                    "reservoir": list(assignment.inserted_target_indices),
                },
                matched_pairs=list(assignment.matched_pairs),
                closure_proxy_metrics=refined_metrics,
                notes=notes + refined_notes,
            )
        )
    return candidates[:max_candidates_per_alignment]


def precheck_augmented_state_geometry(
    augmented_state: AugmentedState,
    *,
    min_insert_clearance: float = 0.25,
    max_hard_overlap_sites: int = 0,
    max_total_hard_overlaps: int = 0,
) -> GeometryPrecheckReport:
    """Reject catastrophic closure states before sending them into the fixed core."""
    metrics = augmented_state.closure_metrics
    hard_overlap_site_count = float(metrics.get("hard_overlap_site_count", 0.0))
    total_hard_overlap_count = float(metrics.get("total_hard_overlap_count", 0.0))
    total_host_hard_overlaps = float(metrics.get("total_host_hard_overlaps", 0.0))
    total_insert_hard_overlaps = float(metrics.get("total_insert_hard_overlaps", 0.0))
    site_min_clearance = float(metrics.get("min_insert_clearance", 0.0))
    mean_insert_clearance = float(metrics.get("mean_insert_clearance", 0.0))
    reject_reason: str | None = None
    if hard_overlap_site_count > max_hard_overlap_sites or total_hard_overlap_count > max_total_hard_overlaps:
        if total_host_hard_overlaps > 0.0:
            reject_reason = "host_overlap"
        elif total_insert_hard_overlaps > 0.0:
            reject_reason = "insert_overlap"
        else:
            reject_reason = "hard_overlap"
    elif metrics.get("inserted_atom_count", 0.0) and site_min_clearance < min_insert_clearance:
        reject_reason = "min_clearance"
    return GeometryPrecheckReport(
        passed=reject_reason is None,
        reject_reason=reject_reason,
        hard_overlap_site_count=hard_overlap_site_count,
        total_hard_overlap_count=total_hard_overlap_count,
        total_host_hard_overlaps=total_host_hard_overlaps,
        total_insert_hard_overlaps=total_insert_hard_overlaps,
        min_insert_clearance=site_min_clearance,
        mean_insert_clearance=mean_insert_clearance,
    )


def _repair_candidate_sites(
    initial_working_structure: Structure,
    selected_sites: list[CandidateSite],
    pairwise_cutoffs: dict[tuple[str, str], float],
    *,
    max_sites_to_repair: int = 4,
    shift_scale: float = 1.0,
    max_shift: float = 0.35,
) -> list[CandidateSite]:
    """Create a deterministically repaired copy of a full insertion set."""
    inverse_lattice = np.linalg.inv(initial_working_structure.lattice)
    repaired: list[CandidateSite] = [
        CandidateSite(
            token=site.token,
            species=site.species,
            frac_coords=site.frac_coords.copy(),
            source=site.source,
            local_env_score=site.local_env_score,
            metadata=dict(site.metadata),
        )
        for site in selected_sites
    ]
    ranked_indices = sorted(
        range(len(repaired)),
        key=lambda index: (
            -int(repaired[index].metadata.get("hard_overlap_count", 0)),
            float(repaired[index].metadata.get("min_clearance", 0.0)),
            repaired[index].token,
        ),
    )

    repaired_count = 0
    for index in ranked_indices:
        site = repaired[index]
        hard_overlap_count = int(site.metadata.get("hard_overlap_count", 0))
        min_clearance = float(site.metadata.get("min_clearance", 0.0))
        if hard_overlap_count <= 0 and min_clearance >= 0.5:
            continue
        repulsion_frac = np.array(site.metadata.get("repulsion_vector_frac", [0.0, 0.0, 0.0]), dtype=float)
        if np.linalg.norm(repulsion_frac @ initial_working_structure.lattice) <= 1.0e-8:
            repulsion_frac = np.array(site.metadata.get("nearest_clearance_vector_frac", [0.0, 0.0, 0.0]), dtype=float)
        repulsion_cart = repulsion_frac @ initial_working_structure.lattice
        norm = float(np.linalg.norm(repulsion_cart))
        if norm <= 1.0e-8:
            fallback = np.array([1.0, 0.5, 0.25], dtype=float) * (index + 1)
            repulsion_cart = fallback
            norm = float(np.linalg.norm(repulsion_cart))
        nearest_species = site.metadata.get("nearest_conflict_species")
        target_clearance = pairwise_cutoffs.get((site.species, nearest_species), 0.0)
        shift_distance = min(max_shift, max(0.15, (target_clearance - min_clearance + 0.15) * shift_scale))
        shift_cart = repulsion_cart / norm * shift_distance
        shift_frac = shift_cart @ inverse_lattice
        site.frac_coords = np.mod(site.frac_coords + shift_frac, 1.0)
        site.metadata["repair_shift_scale"] = float(shift_scale)
        site.metadata["repair_shift_distance"] = float(shift_distance)
        site.metadata["repaired"] = True
        repaired_count += 1
        if repaired_count >= max_sites_to_repair:
            break
    return repaired


def build_full_insertion_set_candidates(
    working_pair: WorkingPair,
    candidate_sites: list[CandidateSite],
    required_insertions_by_species: dict[str, int],
    *,
    max_candidates_per_alignment: int = 1,
    host_structure: Structure | None = None,
    dummy_cost: float = 5.0,
) -> list[InsertionSetCandidate]:
    """Build one or a few full-size insertion-set candidates for a fixed working-pair alignment."""
    del candidate_sites
    host = host_structure or working_pair.initial
    pairwise_cutoffs = derive_pairwise_clearance_cutoffs(host, working_pair.target)
    assignment = solve_anchor_constrained_partial_match(
        working_pair.initial,
        working_pair.target,
        anchor_species=working_pair.anchor_species,
        reservoir_species=set(required_insertions_by_species),
        pairwise_cutoffs=pairwise_cutoffs,
        host_structure=host,
        dummy_cost=dummy_cost,
    )
    if assignment.unmatched_initial:
        return []
    return build_fullsize_closure_candidates_from_assignments(
        working_pair,
        assignment,
        pairwise_cutoffs,
        required_insertions_by_species=required_insertions_by_species,
        host_structure=host,
        max_candidates_per_alignment=max_candidates_per_alignment,
    )


def locate_residual_host_overlap_cluster(
    local_problem: LocalClosureProblem,
    insertion_set_candidate: InsertionSetCandidate,
    *,
    shell_radius: float = 3.0,
) -> ResidualOverlapCluster | None:
    """Locate the smallest dominant host-overlap cluster inside a near-feasible local candidate."""
    host_structure = _host_structure_for_candidate(local_problem, insertion_set_candidate)
    pairwise_cutoffs = local_problem.pairwise_cutoffs
    if not insertion_set_candidate.selected_sites:
        return None

    ranked_conflicts: list[tuple[int, float, list[int], list[int]]] = []
    for insert_index, site in enumerate(insertion_set_candidate.selected_sites):
        deltas = wrap_to_center(host_structure.frac_coords - site.frac_coords[None, :])
        distances = np.linalg.norm(deltas @ host_structure.lattice, axis=1)
        blocking_hosts = [
            host_index
            for host_index, (host_species, distance) in enumerate(zip(host_structure.species, distances))
            if distance < pairwise_cutoffs.get((site.species, host_species), 0.0)
        ]
        conflicting_inserts: list[int] = []
        for other_index, other_site in enumerate(insertion_set_candidate.selected_sites):
            if other_index == insert_index:
                continue
            delta = wrap_to_center(other_site.frac_coords - site.frac_coords)
            distance = float(np.linalg.norm(delta @ host_structure.lattice))
            cutoff = pairwise_cutoffs.get((site.species, other_site.species), 0.0)
            if distance < cutoff:
                conflicting_inserts.append(other_index)
        if not blocking_hosts and not conflicting_inserts:
            continue
        min_distance = float(np.min(distances[blocking_hosts])) if blocking_hosts else float("inf")
        ranked_conflicts.append((insert_index, min_distance, blocking_hosts, conflicting_inserts))

    if not ranked_conflicts:
        return None

    ranked_conflicts.sort(
        key=lambda item: (
            0 if item[2] else 1,
            -len(item[2]),
            -len(item[3]),
            item[1],
            insertion_set_candidate.selected_sites[item[0]].token,
        )
    )
    insert_index, min_distance, blocking_hosts, conflicting_inserts = ranked_conflicts[0]
    primary_site = insertion_set_candidate.selected_sites[insert_index]
    shell_host_indices = set(blocking_hosts)
    for host_index, host_frac in enumerate(host_structure.frac_coords):
        delta = wrap_to_center(host_frac - primary_site.frac_coords)
        distance = float(np.linalg.norm(delta @ host_structure.lattice))
        if distance <= shell_radius:
            shell_host_indices.add(host_index)
    neighbor_insert_indices = set(conflicting_inserts)
    for other_index, other_site in enumerate(insertion_set_candidate.selected_sites):
        if other_index == insert_index:
            continue
        delta = wrap_to_center(other_site.frac_coords - primary_site.frac_coords)
        distance = float(np.linalg.norm(delta @ host_structure.lattice))
        if distance <= shell_radius:
            neighbor_insert_indices.add(other_index)

    anchor_host_indices = [
        host_index
        for host_index in sorted(shell_host_indices)
        if host_structure.species[host_index] in local_problem.working_pair.anchor_species
    ]
    overlap_type = "insert-host" if blocking_hosts else "insert-insert"
    return ResidualOverlapCluster(
        cluster_id=f"{insertion_set_candidate.candidate_id}_cluster_000",
        alignment_id=insertion_set_candidate.alignment_id,
        candidate_id=insertion_set_candidate.candidate_id,
        overlap_type=overlap_type,
        conflicting_insert_indices=[insert_index],
        blocking_host_indices=sorted(blocking_hosts),
        shell_host_indices=sorted(shell_host_indices),
        neighbor_insert_indices=sorted(neighbor_insert_indices),
        anchor_host_indices=anchor_host_indices,
        metrics={
            "offending_pair_distance": 0.0 if not np.isfinite(min_distance) else float(min_distance),
            "blocking_host_count": float(len(blocking_hosts)),
            "neighbor_insert_count": float(len(neighbor_insert_indices)),
            "shell_host_count": float(len(shell_host_indices)),
            "blocking_host_species_count": float(len({host_structure.species[index] for index in blocking_hosts})),
            "blocking_host_indices": [int(index) for index in blocking_hosts],
            "blocking_host_species": [str(host_structure.species[index]) for index in blocking_hosts],
        },
        notes=[f"Located residual {overlap_type} cluster around {primary_site.token}."],
    )


def build_soft_context_microproblem(
    local_problem: LocalClosureProblem,
    overlap_cluster: ResidualOverlapCluster,
    insertion_set_candidate: InsertionSetCandidate,
    *,
    movable_host_species: tuple[str, ...] = ("Cu",),
    freeze_anchor_species: tuple[str, ...] = ("Sn",),
    max_movable_host_atoms: int = 4,
) -> SoftContextMicroproblem:
    """Build a tiny local microproblem around one residual overlap cluster."""
    host_structure = _host_structure_for_candidate(local_problem, insertion_set_candidate)
    conflicting_sites = [
        insertion_set_candidate.selected_sites[index]
        for index in overlap_cluster.conflicting_insert_indices
    ]
    candidate_host_indices = [
        host_index
        for host_index in overlap_cluster.shell_host_indices
        if host_structure.species[host_index] in movable_host_species
        and host_structure.species[host_index] not in freeze_anchor_species
    ]

    def host_distance(host_index: int) -> float:
        host_frac = host_structure.frac_coords[host_index]
        distances: list[float] = []
        for site in conflicting_sites:
            delta = wrap_to_center(host_frac - site.frac_coords)
            distances.append(float(np.linalg.norm(delta @ host_structure.lattice)))
        return min(distances) if distances else float("inf")

    movable_host_indices = sorted(candidate_host_indices, key=lambda index: (host_distance(index), index))[
        : max_movable_host_atoms
    ]
    movable_insert_indices = sorted(
        set(overlap_cluster.conflicting_insert_indices).union(overlap_cluster.neighbor_insert_indices)
    )
    return SoftContextMicroproblem(
        problem_id=f"{insertion_set_candidate.candidate_id}_micro_000",
        alignment_id=insertion_set_candidate.alignment_id,
        candidate_id=insertion_set_candidate.candidate_id,
        local_problem=local_problem,
        candidate=insertion_set_candidate,
        cluster=overlap_cluster,
        movable_insert_indices=movable_insert_indices,
        movable_host_indices=movable_host_indices,
        frozen_anchor_indices=list(overlap_cluster.anchor_host_indices),
        notes=list(overlap_cluster.notes)
        + [f"Built soft-context microproblem with {len(movable_insert_indices)} movable inserts and {len(movable_host_indices)} movable host atoms."],
    )


def _candidate_with_host_overrides(
    microproblem: SoftContextMicroproblem,
    selected_sites: list[CandidateSite],
    host_frac_coords: np.ndarray,
    metrics: dict[str, float | bool | str],
    *,
    note: str,
) -> InsertionSetCandidate:
    base_candidate = microproblem.candidate
    local_problem = microproblem.local_problem
    repaired_candidate = _copy_insertion_set_candidate(base_candidate)
    repaired_candidate.selected_sites = [_copy_candidate_site(site) for site in selected_sites]
    repaired_candidate.closure_proxy_metrics = dict(base_candidate.closure_proxy_metrics)
    repaired_candidate.closure_proxy_metrics.update(metrics)
    repaired_candidate.notes = list(base_candidate.notes) + [note]
    local_initial_natoms = local_problem.working_pair.initial.natoms
    if microproblem.movable_host_indices:
        repaired_candidate.precheck_host_override = _structure_from_coords(
            local_problem.host_structure,
            host_frac_coords,
            comment_suffix="[microrepair host]",
        )
        local_initial_coords = host_frac_coords[:local_initial_natoms].copy()
        if np.max(np.abs(wrap_to_center(local_initial_coords - local_problem.working_pair.initial.frac_coords))) > 1.0e-8:
            repaired_candidate.initial_override = _structure_from_coords(
                local_problem.working_pair.initial,
                local_initial_coords,
                comment_suffix="[microrepair initial]",
            )
    repaired_candidate.repair_metadata = dict(base_candidate.repair_metadata)
    return repaired_candidate


def relax_soft_context_microproblem(
    microproblem: SoftContextMicroproblem,
    *,
    max_steps: int = 8,
    step_size: float = 0.12,
    repulsion_weight: float = 1.0,
    target_attraction_weight: float = 0.18,
    host_displacement_penalty: float = 1.6,
    max_host_move: float = 0.18,
    max_insert_move: float = 0.55,
) -> MicrorepairResult:
    """Resolve a single residual overlap cluster with a bounded soft-context relaxation."""
    local_problem = microproblem.local_problem
    pairwise_cutoffs = local_problem.pairwise_cutoffs
    host_structure = _host_structure_for_candidate(local_problem, microproblem.candidate)
    current_sites = [_copy_candidate_site(site) for site in microproblem.candidate.selected_sites]
    current_host_coords = host_structure.frac_coords.copy()
    original_insert_coords = np.array([site.frac_coords for site in current_sites], dtype=float)
    original_host_coords = current_host_coords.copy()
    before_metrics = _candidate_metrics_against_host(host_structure, microproblem.candidate, pairwise_cutoffs)
    best_metrics = before_metrics
    best_sites = [_copy_candidate_site(site) for site in current_sites]
    best_host_coords = current_host_coords.copy()
    inverse_lattice = np.linalg.inv(host_structure.lattice)

    for _ in range(max_steps):
        updated_sites = [_copy_candidate_site(site) for site in current_sites]
        updated_host_coords = current_host_coords.copy()

        for insert_index in microproblem.movable_insert_indices:
            site = updated_sites[insert_index]
            repulsion_cart = np.zeros(3)
            for host_species, host_frac in zip(host_structure.species, updated_host_coords):
                delta = wrap_to_center(host_frac - site.frac_coords)
                delta_cart = delta @ host_structure.lattice
                distance = float(np.linalg.norm(delta_cart))
                cutoff = pairwise_cutoffs.get((site.species, host_species), 0.0)
                if distance <= max(cutoff * 1.35, 1.2):
                    repulsion_cart += (-delta_cart) / max(distance, cutoff * 0.25, 1.0e-6) * repulsion_weight
            for other_index, other_site in enumerate(updated_sites):
                if other_index == insert_index:
                    continue
                delta = wrap_to_center(other_site.frac_coords - site.frac_coords)
                delta_cart = delta @ host_structure.lattice
                distance = float(np.linalg.norm(delta_cart))
                cutoff = pairwise_cutoffs.get((site.species, other_site.species), 0.0)
                if distance <= max(cutoff * 1.2, 1.0):
                    repulsion_cart += (-delta_cart) / max(distance, cutoff * 0.25, 1.0e-6) * repulsion_weight
            target_frac = np.array(site.metadata.get("target_frac_coords", site.frac_coords.tolist()), dtype=float)
            target_delta_cart = wrap_to_center(target_frac - site.frac_coords) @ host_structure.lattice
            repulsion_cart += target_delta_cart * target_attraction_weight
            norm = float(np.linalg.norm(repulsion_cart))
            if norm <= 1.0e-8:
                continue
            shift_frac = (repulsion_cart / norm * step_size) @ inverse_lattice
            proposed = np.mod(site.frac_coords + shift_frac, 1.0)
            total_cart_shift = wrap_to_center(proposed - original_insert_coords[insert_index]) @ host_structure.lattice
            total_norm = float(np.linalg.norm(total_cart_shift))
            if total_norm > max_insert_move:
                limited_shift = total_cart_shift / max(total_norm, 1.0e-8) * max_insert_move
                proposed = np.mod(original_insert_coords[insert_index] + limited_shift @ inverse_lattice, 1.0)
            site.frac_coords = proposed

        for host_index in microproblem.movable_host_indices:
            repulsion_cart = np.zeros(3)
            host_frac = updated_host_coords[host_index]
            host_species = host_structure.species[host_index]
            for site in updated_sites:
                delta = wrap_to_center(site.frac_coords - host_frac)
                delta_cart = delta @ host_structure.lattice
                distance = float(np.linalg.norm(delta_cart))
                cutoff = pairwise_cutoffs.get((site.species, host_species), 0.0)
                if distance <= max(cutoff * 1.35, 1.2):
                    repulsion_cart += (-delta_cart) / max(distance, cutoff * 0.25, 1.0e-6) * repulsion_weight
            restore_cart = wrap_to_center(original_host_coords[host_index] - host_frac) @ host_structure.lattice
            repulsion_cart += restore_cart * host_displacement_penalty
            norm = float(np.linalg.norm(repulsion_cart))
            if norm <= 1.0e-8:
                continue
            shift_frac = (repulsion_cart / norm * step_size) @ inverse_lattice
            proposed = np.mod(host_frac + shift_frac, 1.0)
            total_cart_shift = wrap_to_center(proposed - original_host_coords[host_index]) @ host_structure.lattice
            total_norm = float(np.linalg.norm(total_cart_shift))
            if total_norm > max_host_move:
                limited_shift = total_cart_shift / max(total_norm, 1.0e-8) * max_host_move
                proposed = np.mod(original_host_coords[host_index] + limited_shift @ inverse_lattice, 1.0)
            updated_host_coords[host_index] = proposed

        updated_host_structure = _structure_from_coords(host_structure, updated_host_coords, comment_suffix="[microrepair host]")
        trial_candidate = _copy_insertion_set_candidate(microproblem.candidate)
        trial_candidate.selected_sites = [_copy_candidate_site(site) for site in updated_sites]
        trial_metrics = _candidate_metrics_against_host(updated_host_structure, trial_candidate, pairwise_cutoffs)
        if _residual_metric_key(trial_metrics) < _residual_metric_key(best_metrics):
            best_metrics = trial_metrics
            best_sites = [_copy_candidate_site(site) for site in updated_sites]
            best_host_coords = updated_host_coords.copy()
            if (
                float(trial_metrics.get("total_host_hard_overlaps", 0.0)) <= 0.0
                and float(trial_metrics.get("total_hard_overlap_count", 0.0)) <= 0.0
            ):
                break
        current_sites = updated_sites
        current_host_coords = updated_host_coords

    repaired_candidate = _candidate_with_host_overrides(
        microproblem,
        best_sites,
        best_host_coords,
        best_metrics,
        note="Applied soft-context residual overlap relaxation.",
    )
    success = (
        float(best_metrics.get("total_host_hard_overlaps", 0.0)) <= 0.0
        and float(best_metrics.get("total_hard_overlap_count", 0.0)) <= 0.0
    )
    return MicrorepairResult(
        success=success,
        repaired_candidate=repaired_candidate,
        before_metrics=before_metrics,
        after_metrics=best_metrics,
        moved_insert_indices=list(microproblem.movable_insert_indices),
        moved_host_indices=list(microproblem.movable_host_indices),
        notes=list(microproblem.notes)
        + ["Residual overlap resolved by soft-context relaxation." if success else "Soft-context relaxation reduced but did not eliminate the residual overlap."],
    )


def try_local_cu_reassignment_swap(
    microproblem: SoftContextMicroproblem,
    failed_result: MicrorepairResult,
    *,
    max_swap_trials: int = 3,
    swap_radius: float = 1.35,
    species: str = "Cu",
) -> list[InsertionSetCandidate]:
    """Try a tiny deterministic reassignment of the most problematic local Cu insert."""
    base_candidate = failed_result.repaired_candidate or microproblem.candidate
    local_problem = microproblem.local_problem
    overlap_cluster = locate_residual_host_overlap_cluster(local_problem, base_candidate)
    candidate_insert_indices = (
        sorted(set(overlap_cluster.conflicting_insert_indices).union(microproblem.movable_insert_indices))
        if overlap_cluster is not None
        else []
    )
    if overlap_cluster is None or not candidate_insert_indices:
        return []

    host_structure = _host_structure_for_candidate(local_problem, base_candidate)
    reassigned_candidates: list[InsertionSetCandidate] = []
    seen: set[tuple[str, tuple[float, float, float]]] = set()
    for insert_index in candidate_insert_indices:
        current_site = base_candidate.selected_sites[insert_index]
        if current_site.species != species:
            continue
        target_frac = np.array(current_site.metadata.get("target_frac_coords", current_site.frac_coords.tolist()), dtype=float)
        target_site = CandidateSite(
            token=current_site.token.split("_local_")[0],
            species=current_site.species,
            frac_coords=target_frac,
            source="residual_reassignment",
            local_env_score=current_site.local_env_score,
            metadata=dict(current_site.metadata),
        )
        option_map = generate_open_insert_positions_near_targets(
            host_structure,
            [target_site],
            local_problem.pairwise_cutoffs,
            local_search_radius=swap_radius,
            max_local_candidates=max_swap_trials + 4,
        )
        for alternative in option_map.get(target_site.token, []):
            if _candidate_site_signature(alternative) == _candidate_site_signature(current_site):
                continue
            key = (alternative.token, tuple(float(value) for value in np.round(alternative.frac_coords, 6)))
            if key in seen:
                continue
            seen.add(key)
            trial_candidate = _copy_insertion_set_candidate(base_candidate)
            trial_candidate.selected_sites[insert_index] = _copy_candidate_site(alternative)
            trial_cluster = locate_residual_host_overlap_cluster(local_problem, trial_candidate)
            if trial_cluster is None:
                trial_metrics = _candidate_metrics_against_host(
                    _host_structure_for_candidate(local_problem, trial_candidate),
                    trial_candidate,
                    local_problem.pairwise_cutoffs,
                )
                reassigned_candidates.append(
                    _candidate_with_host_overrides(
                        SoftContextMicroproblem(
                            problem_id=f"{trial_candidate.candidate_id}_micro_swap",
                            alignment_id=trial_candidate.alignment_id,
                            candidate_id=trial_candidate.candidate_id,
                            local_problem=local_problem,
                            candidate=trial_candidate,
                            cluster=overlap_cluster,
                            movable_insert_indices=[],
                            movable_host_indices=[],
                            frozen_anchor_indices=[],
                        ),
                        trial_candidate.selected_sites,
                        _host_structure_for_candidate(local_problem, trial_candidate).frac_coords.copy(),
                        trial_metrics,
                        note="Applied local Cu reassignment swap for the residual overlap.",
                    )
                )
                break
            trial_micro = build_soft_context_microproblem(local_problem, trial_cluster, trial_candidate)
            trial_result = relax_soft_context_microproblem(trial_micro)
            repaired_candidate = trial_result.repaired_candidate or trial_candidate
            repaired_candidate.notes.append("Applied local Cu reassignment swap for the residual overlap.")
            reassigned_candidates.append(repaired_candidate)
            if trial_result.success:
                return reassigned_candidates[:max_swap_trials]
            if len(reassigned_candidates) >= max_swap_trials:
                return reassigned_candidates[:max_swap_trials]
        if len(reassigned_candidates) >= max_swap_trials:
            break
    return reassigned_candidates[:max_swap_trials]


def try_local_matched_cu_assignment_swap(
    local_problem: LocalClosureProblem,
    overlap_cluster: ResidualOverlapCluster,
    insertion_set_candidate: InsertionSetCandidate,
    *,
    movable_species: tuple[str, ...] = ("Cu",),
    max_candidates: int = 2,
) -> list[InsertionSetCandidate]:
    """Swap one matched local Cu assignment with the residual inserted target site."""
    if overlap_cluster.overlap_type != "insert-host":
        return []

    base_initial = insertion_set_candidate.initial_override or local_problem.working_pair.initial
    host_structure = _host_structure_for_candidate(local_problem, insertion_set_candidate)
    swap_candidates: list[InsertionSetCandidate] = []
    seen: set[tuple[int, int, int]] = set()

    for blocking_host_index in overlap_cluster.blocking_host_indices:
        if blocking_host_index >= base_initial.natoms:
            continue
        blocking_species = base_initial.species[blocking_host_index]
        if blocking_species not in movable_species or blocking_species in local_problem.working_pair.anchor_species:
            continue
        matched_target_index = next(
            (target_index for initial_index, target_index in insertion_set_candidate.matched_pairs if initial_index == blocking_host_index),
            None,
        )
        if matched_target_index is None:
            continue
        for insert_index in overlap_cluster.conflicting_insert_indices:
            if insert_index >= len(insertion_set_candidate.selected_sites):
                continue
            selected_site = insertion_set_candidate.selected_sites[insert_index]
            inserted_target_index = int(selected_site.metadata.get("final_index", -1))
            if inserted_target_index < 0 or inserted_target_index == matched_target_index:
                continue
            if selected_site.species != blocking_species:
                continue
            key = (blocking_host_index, matched_target_index, inserted_target_index)
            if key in seen:
                continue
            seen.add(key)

            swapped_pairs = sorted(
                [
                    (initial_index, inserted_target_index if initial_index == blocking_host_index else target_index)
                    for initial_index, target_index in insertion_set_candidate.matched_pairs
                ]
            )
            inserted_target_indices = sorted(
                [
                    int(site.metadata["final_index"])
                    for ordinal, site in enumerate(insertion_set_candidate.selected_sites)
                    if ordinal != insert_index and "final_index" in site.metadata
                ]
                + [matched_target_index]
            )
            swapped_assignment = ReservoirAwareMatchResult(
                matched_pairs=swapped_pairs,
                inserted_target_indices=inserted_target_indices,
                unmatched_initial=[],
                cost=float(insertion_set_candidate.closure_proxy_metrics.get("assignment_cost", 0.0)),
                cost_breakdown={},
                predicted_overlap_metrics=dict(insertion_set_candidate.closure_proxy_metrics),
                notes=[
                    f"Swapped local {blocking_species} atom {blocking_host_index} from target {matched_target_index} "
                    f"to residual target {inserted_target_index}."
                ],
            )
            for candidate in build_fullsize_closure_candidates_from_assignments(
                local_problem.working_pair,
                swapped_assignment,
                local_problem.pairwise_cutoffs,
                required_insertions_by_species=dict(insertion_set_candidate.required_insertions_by_species),
                host_structure=host_structure,
                max_candidates_per_alignment=max_candidates,
            ):
                candidate.notes = list(candidate.notes) + [
                    f"Applied matched-{blocking_species} assignment swap to resolve the residual overlap.",
                ]
                candidate.repair_metadata = dict(candidate.repair_metadata)
                candidate.repair_metadata["matched_assignment_swap"] = {
                    "repair_kind": "matched_assignment_swap",
                    "blocking_host_index": int(blocking_host_index),
                    "blocking_host_species": str(blocking_species),
                    "swapped_matched_atom_index": int(blocking_host_index),
                    "swapped_matched_species": str(blocking_species),
                    "from_target_index": int(matched_target_index),
                    "to_target_index": int(inserted_target_index),
                    "old_target_site_token": f"target_site_{matched_target_index:03d}",
                    "new_target_site_token": f"target_site_{inserted_target_index:03d}",
                    "conflict_insert_site_token": str(selected_site.token),
                    "pre_swap_overlap_metrics": dict(insertion_set_candidate.closure_proxy_metrics),
                    "post_swap_overlap_metrics": dict(candidate.closure_proxy_metrics),
                }
                swap_candidates.append(candidate)
                if len(swap_candidates) >= max_candidates:
                    break
        if len(swap_candidates) >= max_candidates:
            break

    swap_candidates.sort(
        key=lambda candidate: (
            _residual_metric_key(candidate.closure_proxy_metrics),
            candidate.candidate_id,
        )
    )
    return swap_candidates[:max_candidates]


def try_promote_blocking_host_reassignment(
    local_problem: LocalClosureProblem,
    overlap_cluster: ResidualOverlapCluster,
    insertion_set_candidate: InsertionSetCandidate,
    *,
    movable_species: tuple[str, ...] = ("Cu",),
    max_candidates: int = 2,
) -> list[InsertionSetCandidate]:
    """Promote a blocking context-shell atom into the local initial state to resolve a residual overlap."""
    if overlap_cluster.overlap_type != "insert-host":
        return []

    base_initial = insertion_set_candidate.initial_override or local_problem.working_pair.initial
    host_structure = _host_structure_for_candidate(local_problem, insertion_set_candidate)
    promoted_candidates: list[InsertionSetCandidate] = []
    seen: set[tuple[int, int]] = set()
    local_initial_natoms = base_initial.natoms

    for blocking_host_index in overlap_cluster.blocking_host_indices:
        if blocking_host_index < local_initial_natoms:
            continue
        blocking_species = host_structure.species[blocking_host_index]
        if blocking_species not in movable_species or blocking_host_index in overlap_cluster.anchor_host_indices:
            continue
        for insert_index in overlap_cluster.conflicting_insert_indices:
            if insert_index >= len(insertion_set_candidate.selected_sites):
                continue
            selected_site = insertion_set_candidate.selected_sites[insert_index]
            if selected_site.species != blocking_species:
                continue
            key = (blocking_host_index, insert_index)
            if key in seen:
                continue
            seen.add(key)

            required_insertions = dict(insertion_set_candidate.required_insertions_by_species)
            if required_insertions.get(blocking_species, 0) <= 0:
                continue
            required_insertions[blocking_species] -= 1
            if required_insertions[blocking_species] <= 0:
                required_insertions.pop(blocking_species, None)

            promoted_initial = Structure(
                lattice=base_initial.lattice.copy(),
                species=list(base_initial.species) + [blocking_species],
                frac_coords=np.mod(
                    np.vstack([base_initial.frac_coords, host_structure.frac_coords[blocking_host_index][None, :]]),
                    1.0,
                ),
                comment=f"{base_initial.comment} [promoted context host]",
            )
            promoted_host = _remove_structure_indices(
                host_structure,
                [blocking_host_index],
                comment_suffix="[promoted host removed]",
            )

            promoted_candidate = _copy_insertion_set_candidate(insertion_set_candidate)
            promoted_candidate.initial_override = promoted_initial
            promoted_candidate.precheck_host_override = promoted_host
            promoted_candidate.selected_sites = [
                _copy_candidate_site(site)
                for ordinal, site in enumerate(insertion_set_candidate.selected_sites)
                if ordinal != insert_index
            ]
            promoted_candidate.required_insertions_by_species = required_insertions
            target_index = int(selected_site.metadata.get("final_index", -1))
            if target_index >= 0:
                promoted_candidate.matched_pairs = sorted(
                    list(promoted_candidate.matched_pairs) + [(promoted_initial.natoms - 1, target_index)]
                )
                for species_key, indices in promoted_candidate.assigned_target_indices.items():
                    promoted_candidate.assigned_target_indices[species_key] = [value for value in indices if value != target_index]
            promoted_candidate.closure_proxy_metrics = _candidate_metrics_against_host(
                promoted_host,
                promoted_candidate,
                local_problem.pairwise_cutoffs,
            )
            promoted_candidate.notes = list(promoted_candidate.notes) + [
                f"Promoted blocking {blocking_species} context atom {blocking_host_index} into the local initial state.",
                f"Reassigned {selected_site.token} from reservoir insertion to a promoted local {blocking_species}.",
            ]
            promoted_candidate.repair_metadata = dict(promoted_candidate.repair_metadata)
            promoted_candidate.repair_metadata["promoted_blocking_host_index"] = int(blocking_host_index)
            promoted_candidate.repair_metadata["promoted_blocking_host_species"] = str(blocking_species)
            promoted_candidates.append(promoted_candidate)
            if len(promoted_candidates) >= max_candidates:
                break
        if len(promoted_candidates) >= max_candidates:
            break

    promoted_candidates.sort(
        key=lambda candidate: (
            _residual_metric_key(candidate.closure_proxy_metrics),
            candidate.candidate_id,
        )
    )
    return promoted_candidates[:max_candidates]


def promote_repaired_local_candidate(
    local_problem: LocalClosureProblem,
    repaired_candidate: InsertionSetCandidate,
) -> tuple[AugmentedState, GeometryPrecheckReport]:
    """Materialize and precheck a repaired local candidate before fixed handoff."""
    augmented_state = materialize_augmented_state_from_candidate(
        local_problem.working_pair,
        repaired_candidate,
    )
    report = precheck_augmented_state_geometry(augmented_state)
    repaired_candidate.closure_proxy_metrics["precheck_passed"] = bool(report.passed)
    repaired_candidate.closure_proxy_metrics["precheck_reason"] = report.reject_reason or ""
    augmented_state.closure_metrics["precheck_passed"] = bool(report.passed)
    augmented_state.closure_metrics["precheck_reason"] = report.reject_reason or ""
    return augmented_state, report


def generate_local_closure_candidates(
    local_closure_problem: LocalClosureProblem,
    *,
    max_closure_candidates: int = 2,
    dummy_cost: float = 5.0,
) -> list[InsertionSetCandidate]:
    """Generate local full-size closure candidates inside a selected active region."""
    required_insertions = {
        species: count
        for species, count in local_closure_problem.local_reservoir_delta.items()
        if count > 0
    }
    if not required_insertions or any(count < 0 for count in local_closure_problem.local_reservoir_delta.values()):
        return []
    candidates = build_full_insertion_set_candidates(
        local_closure_problem.working_pair,
        candidate_sites=[],
        required_insertions_by_species=required_insertions,
        max_candidates_per_alignment=max_closure_candidates,
        host_structure=local_closure_problem.host_structure,
        dummy_cost=dummy_cost,
    )
    for candidate in candidates:
        candidate.notes.extend(
            note for note in local_closure_problem.notes if note not in candidate.notes
        )
    return candidates


def precheck_local_closure_with_context(
    local_closure_problem: LocalClosureProblem,
    insertion_set_candidate: InsertionSetCandidate,
) -> GeometryPrecheckReport:
    """Run the geometry gate for a local closure candidate against its frozen-shell context."""
    if not insertion_set_candidate.closure_proxy_metrics:
        host_structure = _host_structure_for_candidate(local_closure_problem, insertion_set_candidate)
        insertion_set_candidate.closure_proxy_metrics = _candidate_metrics_against_host(
            host_structure,
            insertion_set_candidate,
            local_closure_problem.pairwise_cutoffs,
        )
    augmented_state = materialize_augmented_state_from_candidate(local_closure_problem.working_pair, insertion_set_candidate)
    report = precheck_augmented_state_geometry(augmented_state)
    insertion_set_candidate.closure_proxy_metrics["precheck_passed"] = bool(report.passed)
    insertion_set_candidate.closure_proxy_metrics["precheck_reason"] = report.reject_reason or ""
    return report


def evaluate_local_fixed_handoff_batch(
    local_problems_by_alignment: dict[str, LocalClosureProblem],
    insertion_set_candidates: list[InsertionSetCandidate],
    augmented_states: list[AugmentedState],
    *,
    images: int,
    top_k: int,
    interpolation: str,
    nn_cutoff: float,
    collision_cutoff: float,
    weights: dict[str, float] | None,
) -> list[FixedSegmentCandidate]:
    """Run fixed-segment extraction over local closure candidates that pass context precheck."""
    segments: list[FixedSegmentCandidate] = []
    for index, insertion_set_candidate in enumerate(insertion_set_candidates, start=1):
        local_problem = local_problems_by_alignment[insertion_set_candidate.alignment_id]
        insertion_set_candidate.repair_metadata.setdefault("residual_overlap_resolution", [])
        precheck_report = precheck_local_closure_with_context(local_problem, insertion_set_candidate)
        augmented_state = materialize_augmented_state_from_candidate(local_problem.working_pair, insertion_set_candidate)
        if augmented_state is None or not augmented_state.supported or augmented_state.structure is None:
            continue
        augmented_state.closure_metrics["precheck_passed"] = bool(precheck_report.passed)
        augmented_state.closure_metrics["precheck_reason"] = precheck_report.reject_reason or ""
        if (
            not precheck_report.passed
            and precheck_report.reject_reason == "host_overlap"
            and float(precheck_report.total_host_hard_overlaps) <= 2.0
        ):
            overlap_cluster = locate_residual_host_overlap_cluster(local_problem, insertion_set_candidate)
            if overlap_cluster is not None:
                microproblem = build_soft_context_microproblem(local_problem, overlap_cluster, insertion_set_candidate)
                microrepair = relax_soft_context_microproblem(microproblem)
                insertion_set_candidate.repair_metadata["residual_overlap_resolution"].append(
                    {
                        "cluster_id": overlap_cluster.cluster_id,
                        "stage": "soft_context",
                        "before_metrics": dict(microrepair.before_metrics),
                        "after_metrics": dict(microrepair.after_metrics),
                        "success": bool(microrepair.success),
                    }
                )
                candidate_for_retry = microrepair.repaired_candidate or insertion_set_candidate
                if not microrepair.success:
                    alternatives = try_local_cu_reassignment_swap(microproblem, microrepair)
                    for alternative in alternatives:
                        retry_state, retry_report = promote_repaired_local_candidate(local_problem, alternative)
                        insertion_set_candidate.repair_metadata["residual_overlap_resolution"].append(
                            {
                                "cluster_id": overlap_cluster.cluster_id,
                                "stage": "local_reassignment",
                                "candidate_id": alternative.candidate_id,
                                "after_metrics": dict(alternative.closure_proxy_metrics),
                                "success": bool(retry_report.passed),
                            }
                        )
                        if retry_report.passed:
                            candidate_for_retry = alternative
                            augmented_state = retry_state
                            precheck_report = retry_report
                            break
                    else:
                        candidate_for_retry = microrepair.repaired_candidate or insertion_set_candidate
                    if not precheck_report.passed:
                        retry_cluster = locate_residual_host_overlap_cluster(local_problem, candidate_for_retry)
                        if retry_cluster is not None:
                            assignment_swaps = try_local_matched_cu_assignment_swap(
                                local_problem,
                                retry_cluster,
                                candidate_for_retry,
                            )
                            best_failed_swap: tuple[tuple[float, float, float, float, float], InsertionSetCandidate, AugmentedState, GeometryPrecheckReport] | None = None
                            for swapped_candidate in assignment_swaps:
                                retry_state, retry_report = promote_repaired_local_candidate(local_problem, swapped_candidate)
                                swap_metadata = dict(swapped_candidate.repair_metadata.get("matched_assignment_swap", {}))
                                insertion_set_candidate.repair_metadata["residual_overlap_resolution"].append(
                                    {
                                        "cluster_id": retry_cluster.cluster_id,
                                        "stage": "matched_assignment_swap",
                                        "candidate_id": swapped_candidate.candidate_id,
                                        "blocking_host_index": swap_metadata.get("blocking_host_index"),
                                        "blocking_host_species": swap_metadata.get("blocking_host_species"),
                                        "from_target_index": swap_metadata.get("from_target_index"),
                                        "to_target_index": swap_metadata.get("to_target_index"),
                                        "after_metrics": dict(swapped_candidate.closure_proxy_metrics),
                                        "success": bool(retry_report.passed),
                                    }
                                )
                                metric_key = _residual_metric_key(swapped_candidate.closure_proxy_metrics)
                                if best_failed_swap is None or metric_key < best_failed_swap[0]:
                                    best_failed_swap = (metric_key, swapped_candidate, retry_state, retry_report)
                                if retry_report.passed:
                                    candidate_for_retry = swapped_candidate
                                    augmented_state = retry_state
                                    precheck_report = retry_report
                                    break
                            else:
                                if best_failed_swap is not None:
                                    _, candidate_for_retry, augmented_state, precheck_report = best_failed_swap
                        if not precheck_report.passed:
                            retry_cluster = locate_residual_host_overlap_cluster(local_problem, candidate_for_retry)
                        else:
                            retry_cluster = None
                    if not precheck_report.passed and retry_cluster is not None:
                        promotion_candidates = try_promote_blocking_host_reassignment(
                            local_problem,
                            retry_cluster,
                            candidate_for_retry,
                        )
                        for promoted_candidate in promotion_candidates:
                            retry_state, retry_report = promote_repaired_local_candidate(local_problem, promoted_candidate)
                            insertion_set_candidate.repair_metadata["residual_overlap_resolution"].append(
                                {
                                    "cluster_id": retry_cluster.cluster_id,
                                    "stage": "blocking_host_promotion",
                                    "candidate_id": promoted_candidate.candidate_id,
                                    "blocking_host_index": promoted_candidate.repair_metadata.get("promoted_blocking_host_index"),
                                    "blocking_host_species": promoted_candidate.repair_metadata.get("promoted_blocking_host_species"),
                                    "after_metrics": dict(promoted_candidate.closure_proxy_metrics),
                                    "success": bool(retry_report.passed),
                                }
                            )
                            if retry_report.passed:
                                candidate_for_retry = promoted_candidate
                                augmented_state = retry_state
                                precheck_report = retry_report
                                break
                else:
                    augmented_state, precheck_report = promote_repaired_local_candidate(local_problem, candidate_for_retry)

                insertion_set_candidate.selected_sites = [_copy_candidate_site(site) for site in candidate_for_retry.selected_sites]
                insertion_set_candidate.closure_proxy_metrics = dict(candidate_for_retry.closure_proxy_metrics)
                insertion_set_candidate.initial_override = candidate_for_retry.initial_override
                insertion_set_candidate.precheck_host_override = candidate_for_retry.precheck_host_override
                insertion_set_candidate.notes = list(candidate_for_retry.notes)
                insertion_set_candidate.repair_metadata.update(candidate_for_retry.repair_metadata)
                augmented_state = materialize_augmented_state_from_candidate(local_problem.working_pair, insertion_set_candidate)
                insertion_set_candidate.closure_proxy_metrics["precheck_passed"] = bool(precheck_report.passed)
                insertion_set_candidate.closure_proxy_metrics["precheck_reason"] = precheck_report.reject_reason or ""
                augmented_state.closure_metrics["precheck_passed"] = bool(precheck_report.passed)
                augmented_state.closure_metrics["precheck_reason"] = precheck_report.reject_reason or ""

        if not precheck_report.passed:
            augmented_state.notes.append(
                f"Skipped local fixed handoff after context precheck: {precheck_report.reject_reason}."
            )
            continue
        segment = extract_fixed_segment(
            augmented_state,
            local_problem.working_pair.target,
            segment_id=f"LOCSEG_{index:03d}",
            initial_state_id="state_001" if augmented_state.inserted_counts else "state_000",
            target_state_id="state_002" if augmented_state.inserted_counts else "state_001",
            images=images,
            top_k=top_k,
            interpolation=interpolation,
            nn_cutoff=nn_cutoff,
            collision_cutoff=collision_cutoff,
            weights=weights,
        )
        segment.repair_provenance = _candidate_repair_provenance(insertion_set_candidate)
        segment.closure_proxy_metrics = dict(insertion_set_candidate.closure_proxy_metrics)
        segment.notes.extend(
            note for note in insertion_set_candidate.notes if note not in segment.notes
        )
        segment.notes.extend(
            note for note in local_problem.notes if note not in segment.notes
        )
        segments.append(segment)
    return segments


def materialize_augmented_state_from_candidate(
    working_pair: WorkingPair,
    insertion_set_candidate: InsertionSetCandidate,
) -> AugmentedState:
    """Materialize an augmented working structure from an explicit full-size insertion-set candidate."""
    selected_sites = insertion_set_candidate.selected_sites
    notes = list(insertion_set_candidate.notes)
    inserted_counts = dict(insertion_set_candidate.required_insertions_by_species)
    base_initial = insertion_set_candidate.initial_override or working_pair.initial

    if not selected_sites and inserted_counts:
        notes.append("Insertion-set candidate is empty despite required insertions.")
        return AugmentedState(
            structure=None,
            inserted_counts={},
            inserted_site_tokens=(),
            supported=False,
            candidate_id=insertion_set_candidate.candidate_id,
            alignment_id=insertion_set_candidate.alignment_id,
            closure_metrics={"target_site_recovery_fraction": 0.0},
            notes=notes,
        )

    if not inserted_counts:
        notes.append("No reservoir insertions were needed for the working pair.")
        return AugmentedState(
            structure=base_initial,
            inserted_counts={},
            inserted_site_tokens=(),
            supported=True,
            candidate_id=insertion_set_candidate.candidate_id,
            alignment_id=insertion_set_candidate.alignment_id,
            closure_metrics={
                "inserted_atom_count": 0.0,
                "target_site_recovery_fraction": 1.0,
                "min_insert_clearance": 0.0,
                "mean_insert_clearance": 0.0,
            },
            notes=notes,
        )

    species = list(base_initial.species) + [site.species for site in selected_sites]
    inserted_coords = np.array([site.frac_coords for site in selected_sites], dtype=float)
    structure = Structure(
        lattice=base_initial.lattice.copy(),
        species=species,
        frac_coords=np.mod(np.vstack([base_initial.frac_coords, inserted_coords]), 1.0),
        comment=f"{base_initial.comment} [augmented]",
    )
    notes.append(f"Materialized {sum(inserted_counts.values())} inserted atoms from closure candidate.")
    return AugmentedState(
        structure=structure,
        inserted_counts=inserted_counts,
        inserted_site_tokens=tuple(site.token for site in selected_sites),
        supported=True,
        candidate_id=insertion_set_candidate.candidate_id,
        alignment_id=insertion_set_candidate.alignment_id,
        closure_metrics=dict(insertion_set_candidate.closure_proxy_metrics),
        notes=notes,
    )


def materialize_augmented_state(
    working_pair: WorkingPair,
    partial_match: PartialMatchResult,
    candidate_sites: list[CandidateSite],
) -> AugmentedState:
    """Backward-compatible wrapper that materializes the first deterministic full-size closure candidate."""
    required_insertions = {
        species: count
        for species, count in working_pair.working_reservoir_delta.items()
        if count > 0
    }
    if partial_match.unmatched_initial:
        return AugmentedState(
            structure=None,
            inserted_counts={},
            inserted_site_tokens=(),
            supported=False,
            closure_metrics={"target_site_recovery_fraction": 0.0},
            notes=["Augmented-state closure currently supports insertion-only cases; unmatched initial atoms remain."],
        )
    if any(count < 0 for count in working_pair.working_reservoir_delta.values()):
        return AugmentedState(
            structure=None,
            inserted_counts={},
            inserted_site_tokens=(),
            supported=False,
            closure_metrics={"target_site_recovery_fraction": 0.0},
            notes=["Augmented-state closure currently does not support removal-driven working pairs."],
        )

    cutoffs = derive_pairwise_clearance_cutoffs(working_pair.initial, working_pair.target)
    scored_sites = score_projected_insertion_sites(working_pair.initial, candidate_sites, cutoffs)
    insertion_candidates = build_full_insertion_set_candidates(
        working_pair,
        scored_sites,
        required_insertions,
    )
    if not insertion_candidates:
        return AugmentedState(
            structure=None,
            inserted_counts={},
            inserted_site_tokens=(),
            supported=False,
            closure_metrics={"target_site_recovery_fraction": 0.0},
            notes=["No valid full-size insertion-set candidate could be built."],
        )
    return materialize_augmented_state_from_candidate(working_pair, insertion_candidates[0])


def extract_fixed_segment(
    augmented_state: AugmentedState,
    target: Structure,
    *,
    segment_id: str,
    initial_state_id: str,
    target_state_id: str,
    images: int,
    top_k: int,
    interpolation: str,
    nn_cutoff: float,
    collision_cutoff: float,
    weights: dict[str, float] | None,
) -> FixedSegmentCandidate:
    """Generate fixed-composition path candidates between an augmented state and the working target."""
    if augmented_state.structure is None:
        raise ValueError("Augmented state has no materialized structure.")
    if augmented_state.structure.natoms != target.natoms:
        raise ValueError("Fixed-segment extraction requires equal atom counts.")
    if augmented_state.structure.composition != target.composition:
        raise ValueError("Fixed-segment extraction requires equal composition.")

    candidates, summary = generate_direct_path_candidates(
        augmented_state.structure,
        target,
        images=images,
        top_k=top_k,
        interpolation=interpolation,
        nn_cutoff=nn_cutoff,
        collision_cutoff=collision_cutoff,
    )
    rankings = rank_candidates(candidates, weights=weights)
    recommended = recommend_mapping(rankings)
    return FixedSegmentCandidate(
        segment_id=segment_id,
        initial_state_id=initial_state_id,
        target_state_id=target_state_id,
        initial=augmented_state.structure,
        target=target,
        candidates=candidates,
        summary=summary,
        rankings=rankings,
        recommended=recommended,
        alignment_id=augmented_state.alignment_id,
        closure_candidate_id=augmented_state.candidate_id,
        best_mapping_id=str(rankings[0]["mapping_id"]) if rankings else None,
        best_mapping_gap=float(rankings[1]["score"] - rankings[0]["score"]) if len(rankings) > 1 else 0.0,
        recommended_path_id=str(recommended["mapping_id"]),
        notes=list(augmented_state.notes),
    )


def evaluate_fixed_handoff_batch(
    working_pairs_by_alignment: dict[str, WorkingPair],
    insertion_set_candidates: list[InsertionSetCandidate],
    augmented_states: list[AugmentedState],
    *,
    images: int,
    top_k: int,
    interpolation: str,
    nn_cutoff: float,
    collision_cutoff: float,
    weights: dict[str, float] | None,
) -> list[FixedSegmentCandidate]:
    """Run fixed-segment extraction over a batch of full-size closure baselines."""
    augmented_by_candidate = {state.candidate_id: state for state in augmented_states}
    segments: list[FixedSegmentCandidate] = []

    for index, insertion_set_candidate in enumerate(insertion_set_candidates, start=1):
        augmented_state = augmented_by_candidate.get(insertion_set_candidate.candidate_id)
        working_pair = working_pairs_by_alignment[insertion_set_candidate.alignment_id]
        if augmented_state is None or not augmented_state.supported or augmented_state.structure is None:
            continue
        if augmented_state.structure.natoms != working_pair.target.natoms:
            continue
        if augmented_state.structure.composition != working_pair.target.composition:
            continue
        precheck = precheck_augmented_state_geometry(augmented_state)
        insertion_set_candidate.closure_proxy_metrics["precheck_passed"] = bool(precheck.passed)
        insertion_set_candidate.closure_proxy_metrics["precheck_reason"] = precheck.reject_reason or ""
        augmented_state.closure_metrics["precheck_passed"] = bool(precheck.passed)
        augmented_state.closure_metrics["precheck_reason"] = precheck.reject_reason or ""
        if not precheck.passed:
            augmented_state.notes.append(f"Skipped fixed handoff after geometry precheck: {precheck.reject_reason}.")
            continue
        segment = extract_fixed_segment(
            augmented_state,
            working_pair.target,
            segment_id=f"SEG_{index:03d}",
            initial_state_id="state_001" if augmented_state.inserted_counts else "state_000",
            target_state_id="state_002" if augmented_state.inserted_counts else "state_001",
            images=images,
            top_k=top_k,
            interpolation=interpolation,
            nn_cutoff=nn_cutoff,
            collision_cutoff=collision_cutoff,
            weights=weights,
        )
        segment.repair_provenance = _candidate_repair_provenance(insertion_set_candidate)
        segment.closure_proxy_metrics = dict(insertion_set_candidate.closure_proxy_metrics)
        segment.notes.extend(note for note in insertion_set_candidate.notes if note not in segment.notes)
        segments.append(segment)
    return segments
