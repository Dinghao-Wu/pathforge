from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .mapping import PartialMatchResult, partial_match_structures
from .pathway import CandidatePath, PathSummary, generate_direct_path_candidates
from .reaction_balance import ReactionBalance, solve_balanced_relation
from .reaction_closure import (
    ActiveRegionCandidate,
    AugmentedState,
    FixedSegmentCandidate,
    InsertionSetCandidate,
    LocalClosureProblem,
    WorkingPair,
    build_full_insertion_set_candidates,
    choose_working_pair,
    derive_pairwise_clearance_cutoffs,
    enumerate_lightweight_target_alignments,
    evaluate_local_fixed_handoff_batch,
    evaluate_fixed_handoff_batch,
    extract_local_closure_problem,
    materialize_augmented_state_from_candidate,
    generate_local_closure_candidates,
    select_active_product_regions,
    score_projected_insertion_sites,
)
from .reaction_quality import (
    annotate_neb_recommendations,
    filter_fixed_segment_candidates,
    report_closure_quality,
    score_fixed_segment_candidate,
)
from .reaction_sites import CandidateSite, infer_endpoint_projected_sites
from .scoring import recommend_mapping, rank_candidates
from .structure import Structure


@dataclass
class ReservoirSpec:
    species: str
    role: str


@dataclass
class ReactionEdit:
    kind: str
    species: str | None
    site_token: str | None
    atom_index: int | None
    reservoir: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReactionState:
    state_id: str
    structure: Structure | None
    composition: dict[str, int]
    applied_edits: list[ReactionEdit] = field(default_factory=list)
    parent_state_id: str | None = None
    depth: int = 0
    inserted_site_tokens: tuple[str, ...] = ()
    removed_atom_indices: tuple[int, ...] = ()
    canonical_key: tuple[Any, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReactionStep:
    kind: str
    from_state_id: str
    to_state_id: str
    delta: dict[str, int]
    metrics: dict[str, float]
    neb_ready: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReactionPlan:
    states: list[ReactionState]
    steps: list[ReactionStep]
    total_score: float
    balance: ReactionBalance
    tags: list[str] = field(default_factory=list)


@dataclass
class ReactionConfig:
    reservoirs: dict[str, str] = field(default_factory=dict)
    max_scale: int = 8
    balance_basis: str = "reduced_formula"
    alignment_policy: str = "anchor_translation"
    max_alignment_candidates: int = 4
    max_candidate_sites: int = 16
    max_full_insertion_candidates_per_alignment: int = 2
    max_local_regions: int = 4
    max_local_insertions: int = 12
    local_region_radius: float = 4.5
    local_context_shell_radius: float = 3.5
    max_local_closure_candidates: int = 2
    dummy_cost: float = 5.0
    site_mode: str = "endpoint"
    images: int = 7
    top_k_fixed: int = 5
    interpolation: str = "linear"
    nn_cutoff: float = 3.0
    collision_cutoff: float = 1.5
    dry_run_balance: bool = False
    weights: dict[str, float] | None = None
    max_anchor_rmsd: float = 4.0
    require_collision_free_segments: bool = True
    top_neb_recommendations: int = 3

    @classmethod
    def cu_sn_production(cls) -> "ReactionConfig":
        """Return the scan-validated production preset for the Cu-Sn local reaction workflow."""
        return cls(
            reservoirs={"Cu": "source"},
            max_alignment_candidates=4,
            max_full_insertion_candidates_per_alignment=2,
            local_region_radius=4.5,
            local_context_shell_radius=3.5,
            images=5,
            top_k_fixed=3,
            top_neb_recommendations=3,
        )


@dataclass
class ReactionRunResult:
    mode: str
    balance: ReactionBalance
    summary: dict[str, Any]
    plans: list[ReactionPlan] = field(default_factory=list)
    partial_match: PartialMatchResult | None = None
    candidate_sites: list[CandidateSite] = field(default_factory=list)
    working_pair: WorkingPair | None = None
    working_pair_candidates: list[WorkingPair] = field(default_factory=list)
    active_regions: list[ActiveRegionCandidate] = field(default_factory=list)
    local_closure_problems: list[LocalClosureProblem] = field(default_factory=list)
    insertion_set_candidates: list[InsertionSetCandidate] = field(default_factory=list)
    augmented_state: AugmentedState | None = None
    augmented_states: list[AugmentedState] = field(default_factory=list)
    closure_quality_report: dict[str, Any] = field(default_factory=dict)
    fixed_segments: list[FixedSegmentCandidate] = field(default_factory=list)
    fixed_candidates: list[CandidatePath] = field(default_factory=list)
    fixed_summary: PathSummary | None = None
    rankings: list[dict[str, object]] = field(default_factory=list)
    recommended: dict[str, object] | None = None


def _same_composition(initial: Structure, final: Structure) -> bool:
    return initial.natoms == final.natoms and initial.composition == final.composition


def _count_by_species(items: list[int], species: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for index in items:
        specie = species[index]
        counts[specie] = counts.get(specie, 0) + 1
    return counts


def _canonical_key(structure: Structure | None) -> tuple[Any, ...] | None:
    if structure is None:
        return None
    composition = tuple(sorted(structure.composition.items()))
    lattice = tuple(np.round(structure.lattice.reshape(-1), 6))
    return composition + lattice


def _candidate_edit_directions(
    delta: dict[str, int],
    candidate_sites: list[CandidateSite],
) -> list[dict[str, Any]]:
    directions: list[dict[str, Any]] = []
    site_counts: dict[str, int] = {}
    for site in candidate_sites:
        site_counts[site.species] = site_counts.get(site.species, 0) + 1

    for species, count in sorted(delta.items()):
        if count > 0:
            directions.append(
                {
                    "kind": "insert_from_reservoir",
                    "species": species,
                    "count": count,
                    "reservoir": species,
                    "candidate_site_count": site_counts.get(species, 0),
                }
            )
        elif count < 0:
            directions.append(
                {
                    "kind": "remove_to_reservoir",
                    "species": species,
                    "count": abs(count),
                    "reservoir": species,
                    "candidate_site_count": 0,
                }
            )
    return directions


def _closure_candidate_rank_key(candidate: InsertionSetCandidate) -> tuple[float, float, float, float, str]:
    metrics = candidate.closure_proxy_metrics
    precheck_passed = bool(metrics.get("precheck_passed", False))
    return (
        0.0 if precheck_passed else 1.0,
        float(metrics.get("total_host_hard_overlaps", float("inf"))),
        float(metrics.get("host_hard_overlap_site_count", float("inf"))),
        float(metrics.get("total_insert_hard_overlaps", float("inf"))),
        float(metrics.get("total_hard_overlap_count", float("inf"))),
        -float(metrics.get("min_insert_clearance", 0.0)),
        candidate.candidate_id,
    )


def _build_reaction_plan(
    working_pair: WorkingPair,
    balance: ReactionBalance,
    augmented_state: AugmentedState | None,
    fixed_segment: FixedSegmentCandidate | None,
) -> list[ReactionPlan]:
    initial_state = ReactionState(
        state_id="state_000",
        structure=working_pair.initial,
        composition=working_pair.initial.composition,
        canonical_key=_canonical_key(working_pair.initial),
        metadata={"role": "working_initial"},
    )
    states = [initial_state]
    steps: list[ReactionStep] = []
    tags = ["phase1_5", "reaction_closure"]
    total_score = 0.0

    current_state = initial_state
    applied_edits: list[ReactionEdit] = []
    if augmented_state is not None and augmented_state.structure is not None:
        if augmented_state.inserted_counts:
            edit = ReactionEdit(
                kind="insert",
                species=None,
                site_token=augmented_state.inserted_site_tokens[0] if augmented_state.inserted_site_tokens else None,
                atom_index=None,
                reservoir="batch",
                metadata={
                    "inserted_counts": augmented_state.inserted_counts,
                    "inserted_site_tokens": list(augmented_state.inserted_site_tokens),
                },
            )
            applied_edits.append(edit)
        augmented = ReactionState(
            state_id="state_001",
            structure=augmented_state.structure,
            composition=augmented_state.structure.composition,
            applied_edits=list(applied_edits),
            parent_state_id=initial_state.state_id,
            depth=1,
            inserted_site_tokens=augmented_state.inserted_site_tokens,
            canonical_key=_canonical_key(augmented_state.structure),
            metadata={"role": "augmented_initial", "supported": augmented_state.supported},
        )
        states.append(augmented)
        current_state = augmented
        if augmented_state.inserted_counts:
            steps.append(
                ReactionStep(
                    kind="insert",
                    from_state_id=initial_state.state_id,
                    to_state_id=augmented.state_id,
                    delta=dict(augmented_state.inserted_counts),
                    metrics={
                        "inserted_atom_count": float(sum(augmented_state.inserted_counts.values())),
                        "site_count": float(len(augmented_state.inserted_site_tokens)),
                    },
                    neb_ready=False,
                )
            )

    target_state = ReactionState(
        state_id=f"state_{len(states):03d}",
        structure=working_pair.target,
        composition=working_pair.target.composition,
        applied_edits=list(applied_edits),
        parent_state_id=current_state.state_id,
        depth=current_state.depth + 1,
        canonical_key=_canonical_key(working_pair.target),
        metadata={"role": "working_target"},
    )
    states.append(target_state)

    if fixed_segment is not None:
        recommended_metrics = fixed_segment.recommended["metrics"]
        total_score = float(fixed_segment.quality_metrics.get("quality_score", fixed_segment.recommended["score"]))
        tags.append("fixed_handoff")
        if fixed_segment.accepted:
            tags.append("accepted_fixed_segment")
        else:
            tags.append("rejected_fixed_segment")
        steps.append(
            ReactionStep(
                kind="fixed_refine",
                from_state_id=current_state.state_id,
                to_state_id=target_state.state_id,
                delta={},
                metrics={
                    "recommended_score": float(fixed_segment.recommended["score"]),
                    "quality_score": float(fixed_segment.quality_metrics.get("quality_score", fixed_segment.recommended["score"])),
                    "max_single_atom_displacement": float(recommended_metrics["max_single_atom_displacement"]),
                    "anchor_species_rmsd": float(fixed_segment.quality_metrics.get("anchor_species_rmsd", 0.0)),
                    "collision_flag": float(1 if bool(recommended_metrics["has_collision"]) else 0),
                },
                neb_ready=bool(fixed_segment.accepted),
                metadata={
                    "segment_id": fixed_segment.segment_id,
                    "mapping_id": fixed_segment.recommended["mapping_id"],
                    "accepted": fixed_segment.accepted,
                    "reject_reason": fixed_segment.reject_reason,
                },
            )
        )
    else:
        total_score = float(sum(abs(value) for value in working_pair.working_reservoir_delta.values()))

    return [ReactionPlan(states=states, steps=steps, total_score=total_score, balance=balance, tags=tags)]


def _summary_payload(
    initial: Structure,
    final: Structure,
    balance: ReactionBalance,
    partial_match: PartialMatchResult | None,
    candidate_sites: list[CandidateSite],
    total_candidate_site_count: int,
    working_pair: WorkingPair | None,
    working_pair_candidates: list[WorkingPair],
    active_regions: list[ActiveRegionCandidate],
    insertion_set_candidates: list[InsertionSetCandidate],
    augmented_state: AugmentedState | None,
    closure_quality_report: dict[str, Any],
    fixed_segments: list[FixedSegmentCandidate],
    mode: str,
) -> dict[str, Any]:
    matched_core_size = len(partial_match.matched_pairs) if partial_match else initial.natoms
    unmatched_initial_counts = (
        _count_by_species(partial_match.unmatched_initial, working_pair.initial.species if working_pair else initial.species)
        if partial_match
        else {}
    )
    unmatched_target_counts = (
        _count_by_species(partial_match.unmatched_final, working_pair.target.species if working_pair else final.species)
        if partial_match
        else {}
    )
    working_delta = working_pair.working_reservoir_delta if working_pair else balance.reservoir_delta
    payload = {
        "mode": mode,
        "initial_formula": initial.formula,
        "final_formula": final.formula,
        "balance_relation": f"{balance.lhs_scale} * initial -> {balance.rhs_scale} * final",
        "lhs_scale": balance.lhs_scale,
        "rhs_scale": balance.rhs_scale,
        "balance_basis": balance.basis,
        "balance_basis_initial_counts": balance.initial_reduced_counts if balance.basis == "reduced_formula" else initial.composition,
        "balance_basis_final_counts": balance.final_reduced_counts if balance.basis == "reduced_formula" else final.composition,
        "initial_cell_formula_multiple": balance.initial_cell_formula_multiple,
        "final_cell_formula_multiple": balance.final_cell_formula_multiple,
        "working_scale_hint": balance.working_scale_hint,
        "conserved_species": list(balance.conserved_species),
        "reservoir_delta": balance.reservoir_delta,
        "working_reservoir_delta": working_delta,
        "supported": balance.supported,
        "notes": list(balance.notes),
        "matched_core_size": matched_core_size,
        "unmatched_initial_counts": unmatched_initial_counts,
        "unmatched_target_counts": unmatched_target_counts,
        "candidate_edit_directions": _candidate_edit_directions(working_delta, candidate_sites),
        "candidate_sites": candidate_sites,
        "candidate_site_count_total": total_candidate_site_count,
        "partial_match_score": partial_match.score if partial_match else 0.0,
        "translation": partial_match.translation if partial_match else np.zeros(3),
        "working_pair": None,
        "working_pair_candidate_count": len(working_pair_candidates),
        "active_region_count": len(active_regions),
        "closure_candidate_count": len(insertion_set_candidates),
        "augmented_state": None,
        "closure_quality": closure_quality_report,
        "fixed_segment_count": len(fixed_segments),
        "fixed_segments": [
            {
                "segment_id": segment.segment_id,
                "initial_state_id": segment.initial_state_id,
                "target_state_id": segment.target_state_id,
                "recommended_mapping_id": segment.recommended["mapping_id"],
                "recommended_score": float(segment.recommended["score"]),
                "recommended_metrics": segment.recommended["metrics"],
                "quality_metrics": segment.quality_metrics,
                "accepted": segment.accepted,
                "reject_reason": segment.reject_reason,
                "alignment_id": segment.alignment_id,
                "closure_candidate_id": segment.closure_candidate_id,
                "repair_provenance": segment.repair_provenance,
                "neb_rank": segment.neb_rank,
                "neb_recommended": segment.neb_recommended,
            }
            for segment in fixed_segments
        ],
        "recommended_fixed_segments": [
            {
                "segment_id": segment.segment_id,
                "alignment_id": segment.alignment_id,
                "closure_candidate_id": segment.closure_candidate_id,
                "neb_rank": segment.neb_rank,
                "quality_metrics": segment.quality_metrics,
                "repair_provenance": segment.repair_provenance,
            }
            for segment in fixed_segments
            if segment.accepted and segment.neb_recommended
        ],
    }
    if working_pair is not None:
        payload["working_pair"] = {
            "initial_formula": working_pair.initial.formula,
            "target_formula": working_pair.target.formula,
            "initial_atom_count": working_pair.initial.natoms,
            "target_atom_count": working_pair.target.natoms,
            "initial_copies": working_pair.initial_copies,
            "target_copies": working_pair.target_copies,
            "initial_grid": working_pair.initial_grid,
            "target_grid": working_pair.target_grid,
            "scale_multiplier": working_pair.scale_multiplier,
            "scope": working_pair.scope,
            "anchor_species": list(working_pair.anchor_species),
            "alignment_policy": working_pair.alignment_policy,
            "alignment_metrics": working_pair.alignment_metrics,
            "alignment_id": working_pair.alignment_id,
            "notes": list(working_pair.notes),
        }
    if augmented_state is not None:
        payload["augmented_state"] = {
            "supported": augmented_state.supported,
            "candidate_id": augmented_state.candidate_id,
            "alignment_id": augmented_state.alignment_id,
            "inserted_counts": dict(augmented_state.inserted_counts),
            "inserted_site_tokens": list(augmented_state.inserted_site_tokens),
            "closure_metrics": dict(augmented_state.closure_metrics),
            "atom_count": augmented_state.structure.natoms if augmented_state.structure is not None else None,
            "formula": augmented_state.structure.formula if augmented_state.structure is not None else None,
            "notes": list(augmented_state.notes),
        }
    return payload


def run_reaction_mode(initial: Structure, final: Structure, config: ReactionConfig) -> ReactionRunResult:
    """Run the reduced-basis reaction planner or delegate back to fixed mode."""
    balance = solve_balanced_relation(
        initial,
        final,
        config.reservoirs,
        max_scale=config.max_scale,
        basis=config.balance_basis,
    )

    if _same_composition(initial, final):
        fixed_candidates: list[CandidatePath] = []
        fixed_summary: PathSummary | None = None
        rankings: list[dict[str, object]] = []
        recommended: dict[str, object] | None = None
        if not config.dry_run_balance:
            fixed_candidates, fixed_summary = generate_direct_path_candidates(
                initial,
                final,
                images=config.images,
                top_k=config.top_k_fixed,
                interpolation=config.interpolation,
                nn_cutoff=config.nn_cutoff,
                collision_cutoff=config.collision_cutoff,
            )
            rankings = rank_candidates(fixed_candidates, weights=config.weights)
            recommended = recommend_mapping(rankings)
        summary = _summary_payload(
            initial,
            final,
            balance,
            partial_match=None,
            candidate_sites=[],
            total_candidate_site_count=0,
            working_pair=None,
            working_pair_candidates=[],
            active_regions=[],
            insertion_set_candidates=[],
            augmented_state=None,
            closure_quality_report={},
            fixed_segments=[],
            mode="fixed_fallback",
        )
        summary["notes"].append("Reaction mode fell back to the fixed-composition pipeline.")
        return ReactionRunResult(
            mode="fixed_fallback",
            balance=balance,
            summary=summary,
            closure_quality_report={},
            fixed_candidates=fixed_candidates,
            fixed_summary=fixed_summary,
            rankings=rankings,
            recommended=recommended,
        )

    if not balance.supported:
        partial_match = partial_match_structures(initial, final, dummy_cost=config.dummy_cost)
        summary = _summary_payload(
            initial,
            final,
            balance,
            partial_match=partial_match,
            candidate_sites=[],
            total_candidate_site_count=0,
            working_pair=None,
            working_pair_candidates=[],
            active_regions=[],
            insertion_set_candidates=[],
            augmented_state=None,
            closure_quality_report={},
            fixed_segments=[],
            mode="reaction",
        )
        summary["notes"].append("No reaction plan was generated because the reduced-basis balance is unsupported.")
        return ReactionRunResult(
            mode="reaction",
            balance=balance,
            summary=summary,
            partial_match=partial_match,
            closure_quality_report={},
        )

    base_working_pair = choose_working_pair(
        initial,
        final,
        balance,
        alignment_policy="none",
        dummy_cost=config.dummy_cost,
    )
    alignment_candidates = enumerate_lightweight_target_alignments(
        base_working_pair,
        max_candidates=config.max_alignment_candidates,
        dummy_cost=config.dummy_cost,
    )
    working_pairs_by_alignment = {candidate.alignment_id: candidate for candidate in alignment_candidates}
    required_insertions = {
        species: count
        for species, count in base_working_pair.working_reservoir_delta.items()
        if count > 0
    }
    partial_matches_by_alignment: dict[str, PartialMatchResult] = {}
    sites_by_alignment: dict[str, list[CandidateSite]] = {}
    insertion_set_candidates: list[InsertionSetCandidate] = []

    for working_pair_candidate in alignment_candidates:
        partial_match = partial_match_structures(
            working_pair_candidate.initial,
            working_pair_candidate.target,
            dummy_cost=config.dummy_cost,
        )
        partial_matches_by_alignment[working_pair_candidate.alignment_id] = partial_match
        candidate_sites = (
            infer_endpoint_projected_sites(
                working_pair_candidate.initial,
                working_pair_candidate.target,
                partial_match,
                max_sites=None,
                apply_match_translation=not bool(working_pair_candidate.alignment_metrics.get("used_alignment", False)),
            )
            if config.site_mode == "endpoint"
            else []
        )
        pairwise_cutoffs = derive_pairwise_clearance_cutoffs(
            working_pair_candidate.initial,
            working_pair_candidate.target,
        )
        scored_sites = score_projected_insertion_sites(
            working_pair_candidate.initial,
            candidate_sites,
            pairwise_cutoffs,
        )
        sites_by_alignment[working_pair_candidate.alignment_id] = scored_sites
        insertion_set_candidates.extend(
            build_full_insertion_set_candidates(
                working_pair_candidate,
                scored_sites,
                required_insertions,
                max_candidates_per_alignment=config.max_full_insertion_candidates_per_alignment,
                dummy_cost=config.dummy_cost,
            )
        )

    augmented_states: list[AugmentedState] = [
        materialize_augmented_state_from_candidate(
            working_pairs_by_alignment[candidate.alignment_id],
            candidate,
        )
        for candidate in insertion_set_candidates
    ]
    augmented_state_by_candidate = {state.candidate_id: state for state in augmented_states}

    fixed_segments: list[FixedSegmentCandidate] = []
    if not config.dry_run_balance:
        fixed_segments = evaluate_fixed_handoff_batch(
            working_pairs_by_alignment,
            insertion_set_candidates,
            augmented_states,
            images=config.images,
            top_k=config.top_k_fixed,
            interpolation=config.interpolation,
            nn_cutoff=config.nn_cutoff,
            collision_cutoff=config.collision_cutoff,
            weights=config.weights,
        )
        for fixed_segment in fixed_segments:
            anchor_species = working_pairs_by_alignment[fixed_segment.alignment_id or "alignment_000"].anchor_species
            fixed_segment.quality_metrics = score_fixed_segment_candidate(
                fixed_segment,
                anchor_species=anchor_species,
            )

    fixed_segments = filter_fixed_segment_candidates(
        fixed_segments,
        max_anchor_rmsd=config.max_anchor_rmsd,
        require_collision_free=config.require_collision_free_segments,
    )

    active_regions: list[ActiveRegionCandidate] = []
    local_closure_problems: list[LocalClosureProblem] = []
    local_stage_enabled = False
    if not any(segment.accepted for segment in fixed_segments) and not config.dry_run_balance:
        best_fullsize_candidate = (
            sorted(insertion_set_candidates, key=_closure_candidate_rank_key)[0]
            if insertion_set_candidates
            else None
        )
        if best_fullsize_candidate is not None and best_fullsize_candidate.closure_proxy_metrics.get("precheck_reason") == "host_overlap":
            all_active_regions: list[ActiveRegionCandidate] = []
            for working_pair_candidate in alignment_candidates:
                partial_match = partial_matches_by_alignment[working_pair_candidate.alignment_id]
                all_active_regions.extend(
                    select_active_product_regions(
                        working_pair_candidate.initial,
                        working_pair_candidate.target,
                        partial_match,
                        alignment_id=working_pair_candidate.alignment_id,
                        anchor_species=working_pair_candidate.anchor_species,
                        max_regions=config.max_local_regions,
                        region_radius=config.local_region_radius,
                        max_insertions_per_region=config.max_local_insertions,
                    )
                )

            active_regions = sorted(
                all_active_regions,
                key=lambda region: (
                    float(region.metrics.get("proxy_total_host_hard_overlaps", float("inf"))),
                    float(region.metrics.get("proxy_host_hard_overlap_site_count", float("inf"))),
                    float(region.metrics.get("inserted_atom_count", float("inf"))),
                    float(region.metrics.get("target_region_size", float("inf"))),
                    -float(region.metrics.get("proxy_min_insert_clearance", 0.0)),
                    region.region_id,
                ),
            )[: config.max_local_regions]

            local_working_pairs_by_alignment: dict[str, WorkingPair] = {}
            local_partial_matches_by_alignment: dict[str, PartialMatchResult] = {}
            local_sites_by_alignment: dict[str, list[CandidateSite]] = {}
            local_insertion_set_candidates: list[InsertionSetCandidate] = []
            for active_region in active_regions:
                source_working_pair = working_pairs_by_alignment[active_region.alignment_id]
                source_partial_match = partial_matches_by_alignment[active_region.alignment_id]
                local_problem = extract_local_closure_problem(
                    source_working_pair.initial,
                    source_working_pair.target,
                    active_region,
                    source_partial_match,
                    anchor_species=source_working_pair.anchor_species,
                    context_shell_radius=config.local_context_shell_radius,
                )
                if not any(count > 0 for count in local_problem.local_reservoir_delta.values()):
                    continue
                local_closure_problems.append(local_problem)
                local_working_pairs_by_alignment[local_problem.working_pair.alignment_id] = local_problem.working_pair
                local_partial_matches_by_alignment[local_problem.working_pair.alignment_id] = local_problem.partial_match
                local_sites_by_alignment[local_problem.working_pair.alignment_id] = []
                local_insertion_set_candidates.extend(
                    generate_local_closure_candidates(
                        local_problem,
                        max_closure_candidates=config.max_local_closure_candidates,
                        dummy_cost=config.dummy_cost,
                    )
                )

            if local_insertion_set_candidates:
                local_augmented_states = [
                    materialize_augmented_state_from_candidate(
                        local_working_pairs_by_alignment[candidate.alignment_id],
                        candidate,
                    )
                    for candidate in local_insertion_set_candidates
                ]
                local_fixed_segments = evaluate_local_fixed_handoff_batch(
                    {problem.working_pair.alignment_id: problem for problem in local_closure_problems},
                    local_insertion_set_candidates,
                    local_augmented_states,
                    images=config.images,
                    top_k=config.top_k_fixed,
                    interpolation=config.interpolation,
                    nn_cutoff=config.nn_cutoff,
                    collision_cutoff=config.collision_cutoff,
                    weights=config.weights,
                )
                for fixed_segment in local_fixed_segments:
                    anchor_species = local_working_pairs_by_alignment[fixed_segment.alignment_id or ""].anchor_species
                    fixed_segment.quality_metrics = score_fixed_segment_candidate(
                        fixed_segment,
                        anchor_species=anchor_species,
                    )
                local_fixed_segments = filter_fixed_segment_candidates(
                    local_fixed_segments,
                    max_anchor_rmsd=config.max_anchor_rmsd,
                    require_collision_free=config.require_collision_free_segments,
                )
                local_augmented_states = [
                    materialize_augmented_state_from_candidate(
                        local_working_pairs_by_alignment[candidate.alignment_id],
                        candidate,
                    )
                    for candidate in local_insertion_set_candidates
                ]
                insertion_set_candidates = local_insertion_set_candidates
                augmented_states = local_augmented_states
                augmented_state_by_candidate = {state.candidate_id: state for state in augmented_states}
                fixed_segments = local_fixed_segments
                working_pairs_by_alignment = local_working_pairs_by_alignment
                partial_matches_by_alignment = local_partial_matches_by_alignment
                sites_by_alignment = local_sites_by_alignment
                alignment_candidates = list(local_working_pairs_by_alignment.values())
                local_stage_enabled = True

    fixed_segments = annotate_neb_recommendations(
        fixed_segments,
        top_n=config.top_neb_recommendations,
    )

    selected_segment = next(
        (segment for segment in fixed_segments if segment.accepted and segment.neb_rank == 1),
        fixed_segments[0] if fixed_segments else None,
    )
    if selected_segment is not None and selected_segment.alignment_id is not None:
        working_pair = working_pairs_by_alignment[selected_segment.alignment_id]
        partial_match = partial_matches_by_alignment[selected_segment.alignment_id]
        all_candidate_sites = sites_by_alignment[selected_segment.alignment_id]
        augmented_state = augmented_state_by_candidate.get(selected_segment.closure_candidate_id or "")
    else:
        best_insertion_candidate = (
            sorted(insertion_set_candidates, key=_closure_candidate_rank_key)[0]
            if insertion_set_candidates
            else None
        )
        if best_insertion_candidate is not None:
            working_pair = working_pairs_by_alignment[best_insertion_candidate.alignment_id]
            partial_match = partial_matches_by_alignment[best_insertion_candidate.alignment_id]
            all_candidate_sites = sites_by_alignment.get(best_insertion_candidate.alignment_id, [])
            augmented_state = augmented_state_by_candidate.get(best_insertion_candidate.candidate_id)
        else:
            working_pair = alignment_candidates[0] if alignment_candidates else base_working_pair
            partial_match = partial_matches_by_alignment.get(
                working_pair.alignment_id,
                partial_match_structures(working_pair.initial, working_pair.target, dummy_cost=config.dummy_cost),
            )
            all_candidate_sites = sites_by_alignment.get(working_pair.alignment_id, [])
            augmented_state = augmented_states[0] if augmented_states else None

    closure_quality = report_closure_quality(
        working_pair=working_pair,
        augmented_state=augmented_state,
        fixed_segments=fixed_segments,
        alignment_candidates=alignment_candidates,
        active_regions=active_regions,
        local_closure_problems=local_closure_problems,
        insertion_set_candidates=insertion_set_candidates,
    )

    summary_sites = all_candidate_sites[: config.max_candidate_sites]
    summary = _summary_payload(
        initial,
        final,
        balance,
        partial_match=partial_match,
        candidate_sites=summary_sites,
        total_candidate_site_count=len(all_candidate_sites),
        working_pair=working_pair,
        working_pair_candidates=alignment_candidates,
        active_regions=active_regions,
        insertion_set_candidates=insertion_set_candidates,
        augmented_state=augmented_state,
        closure_quality_report=closure_quality,
        fixed_segments=fixed_segments,
        mode="reaction",
    )
    if augmented_state is not None and augmented_state.notes:
        summary["notes"].extend(note for note in augmented_state.notes if note not in summary["notes"])
    if local_stage_enabled:
        summary["notes"].append("Local active-region closure fallback was used after full-size host-overlap failure.")

    plans = _build_reaction_plan(
        working_pair=working_pair,
        balance=balance,
        augmented_state=augmented_state,
        fixed_segment=fixed_segments[0] if fixed_segments else None,
    )
    return ReactionRunResult(
        mode="reaction",
        balance=balance,
        summary=summary,
        plans=plans,
        partial_match=partial_match,
        candidate_sites=all_candidate_sites,
        working_pair=working_pair,
        working_pair_candidates=alignment_candidates,
        active_regions=active_regions,
        local_closure_problems=local_closure_problems,
        insertion_set_candidates=insertion_set_candidates,
        augmented_state=augmented_state,
        augmented_states=augmented_states,
        closure_quality_report=closure_quality,
        fixed_segments=fixed_segments,
    )
