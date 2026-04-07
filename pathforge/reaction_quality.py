from __future__ import annotations

from typing import Any

import numpy as np

from .reaction_closure import (
    ActiveRegionCandidate,
    AugmentedState,
    FixedSegmentCandidate,
    InsertionSetCandidate,
    LocalClosureProblem,
    WorkingPair,
)


def _recommended_candidate(segment: FixedSegmentCandidate):
    recommended_id = str(segment.recommended["mapping_id"])
    return next(candidate for candidate in segment.candidates if candidate.mapping_id == recommended_id)


def score_fixed_segment_candidate(
    segment: FixedSegmentCandidate,
    *,
    anchor_species: tuple[str, ...] = (),
) -> dict[str, float | bool | str]:
    """Compute quality metrics for a fixed-segment handoff."""
    candidate = _recommended_candidate(segment)
    best_score = float(segment.recommended["score"])
    gap = float(segment.best_mapping_gap)
    metrics = candidate.metrics

    anchor_indices = [index for index, specie in enumerate(segment.initial.species) if specie in anchor_species]
    if anchor_indices:
        displacements = candidate.mapping.cart_displacements[np.array(anchor_indices, dtype=int)]
        anchor_rmsd = float(np.sqrt(np.mean(np.sum(displacements**2, axis=1))))
        anchor_max = float(np.max(np.linalg.norm(displacements, axis=1)))
    else:
        anchor_rmsd = 0.0
        anchor_max = 0.0

    repair_kind = str(segment.repair_provenance.get("repair_kind", "none"))
    repair_attempt_count = float(segment.repair_provenance.get("repair_attempt_count", 0.0))
    repair_complexity = repair_attempt_count + (0.0 if repair_kind in ("", "none") else 1.0)
    quality_score = (
        best_score
        + anchor_rmsd * 2.0
        + (100.0 if bool(metrics["has_collision"]) else 0.0)
        - min(gap, 50.0) * 0.1
    )
    neb_readiness_score = (
        best_score
        + anchor_rmsd * 1.5
        + float(metrics["max_single_atom_displacement"]) * 0.3
        + float(metrics["nn_bond_changes"]) * 0.03
        + repair_complexity * 0.15
        - min(gap, 50.0) * 0.05
    )
    return {
        "quality_score": float(quality_score),
        "neb_readiness_score": float(neb_readiness_score),
        "best_mapping_score": best_score,
        "best_mapping_gap": gap,
        "max_single_atom_displacement": float(metrics["max_single_atom_displacement"]),
        "mean_displacement": float(metrics["mean_displacement"]),
        "displacement_std": float(metrics["displacement_std"]),
        "nn_bond_changes": float(metrics["nn_bond_changes"]),
        "has_collision": bool(metrics["has_collision"]),
        "anchor_species_rmsd": anchor_rmsd,
        "anchor_species_max_displacement": anchor_max,
        "anchor_species_count": float(len(anchor_indices)),
        "repair_attempt_count": repair_attempt_count,
        "repair_complexity": float(repair_complexity),
        "repair_kind": repair_kind,
    }


def filter_fixed_segment_candidates(
    segments: list[FixedSegmentCandidate],
    *,
    max_anchor_rmsd: float = 4.0,
    require_collision_free: bool = True,
) -> list[FixedSegmentCandidate]:
    """Annotate candidate segments with simple acceptance/rejection decisions."""
    for segment in segments:
        metrics = segment.quality_metrics
        accepted = True
        reject_reason = None
        if require_collision_free and bool(metrics.get("has_collision", False)):
            accepted = False
            reject_reason = "collision"
        elif float(metrics.get("anchor_species_rmsd", 0.0)) > max_anchor_rmsd:
            accepted = False
            reject_reason = "anchor_rmsd"
        segment.accepted = accepted
        segment.reject_reason = reject_reason
    segments.sort(
        key=lambda item: (
            0 if item.accepted else 1,
            float(item.quality_metrics.get("quality_score", float("inf"))),
            item.segment_id,
        )
    )
    return segments


def annotate_neb_recommendations(
    segments: list[FixedSegmentCandidate],
    *,
    top_n: int = 3,
) -> list[FixedSegmentCandidate]:
    """Annotate accepted fixed segments with a stable engineering-oriented NEB recommendation order."""
    for segment in segments:
        segment.neb_rank = None
        segment.neb_recommended = False

    accepted_segments = [segment for segment in segments if segment.accepted]
    accepted_segments.sort(
        key=lambda item: (
            float(item.quality_metrics.get("neb_readiness_score", float("inf"))),
            float(item.quality_metrics.get("quality_score", float("inf"))),
            -float(item.quality_metrics.get("best_mapping_gap", 0.0)),
            float(item.quality_metrics.get("anchor_species_rmsd", float("inf"))),
            item.segment_id,
        )
    )
    for rank, segment in enumerate(accepted_segments, start=1):
        segment.neb_rank = rank
        segment.neb_recommended = rank <= top_n
    return segments


def report_residual_overlap_resolution(
    insertion_set_candidates: list[InsertionSetCandidate] | None = None,
) -> dict[str, Any]:
    """Summarize residual-overlap repair attempts for local closure candidates."""
    insertion_set_candidates = insertion_set_candidates or []
    entries: list[dict[str, Any]] = []
    resolved_count = 0
    attempted_count = 0
    for candidate in insertion_set_candidates:
        attempts = list(candidate.repair_metadata.get("residual_overlap_resolution", []))
        if not attempts:
            continue
        attempted_count += 1
        resolved = any(bool(entry.get("success", False)) for entry in attempts)
        if resolved:
            resolved_count += 1
        entries.append(
            {
                "candidate_id": candidate.candidate_id,
                "alignment_id": candidate.alignment_id,
                "resolved": resolved,
                "attempts": attempts,
                "final_metrics": dict(candidate.closure_proxy_metrics),
            }
        )
    return {
        "attempted_candidate_count": attempted_count,
        "resolved_candidate_count": resolved_count,
        "entries": entries,
    }


def report_closure_quality(
    *,
    working_pair: WorkingPair | None,
    augmented_state: AugmentedState | None,
    fixed_segments: list[FixedSegmentCandidate],
    alignment_candidates: list[WorkingPair] | None = None,
    active_regions: list[ActiveRegionCandidate] | None = None,
    local_closure_problems: list[LocalClosureProblem] | None = None,
    insertion_set_candidates: list[InsertionSetCandidate] | None = None,
) -> dict[str, Any]:
    """Build a compact reaction-closure quality report."""
    accepted_segments = [segment for segment in fixed_segments if segment.accepted]
    alignment_candidates = alignment_candidates or []
    active_regions = active_regions or []
    local_closure_problems = local_closure_problems or []
    insertion_set_candidates = insertion_set_candidates or []
    residual_resolution = report_residual_overlap_resolution(insertion_set_candidates)
    neb_recommendations = [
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
    ]
    return {
        "working_pair_alignment": working_pair.alignment_metrics if working_pair is not None else {},
        "anchor_species": list(working_pair.anchor_species) if working_pair is not None else [],
        "working_pair_scope": working_pair.scope if working_pair is not None else "full",
        "augmented_state": augmented_state.closure_metrics if augmented_state is not None else {},
        "alignment_candidate_count": len(alignment_candidates),
        "alignment_candidates": [
            {
                "alignment_id": candidate.alignment_id,
                "alignment_metrics": candidate.alignment_metrics,
            }
            for candidate in alignment_candidates
        ],
        "active_region_count": len(active_regions),
        "active_regions": [
            {
                "region_id": region.region_id,
                "alignment_id": region.alignment_id,
                "estimated_insertions_by_species": region.estimated_insertions_by_species,
                "metrics": region.metrics,
            }
            for region in active_regions
        ],
        "local_problem_count": len(local_closure_problems),
        "insertion_candidate_count": len(insertion_set_candidates),
        "residual_overlap_resolution": residual_resolution,
        "neb_recommendations": neb_recommendations,
        "insertion_candidates": [
            {
                "candidate_id": candidate.candidate_id,
                "alignment_id": candidate.alignment_id,
                "closure_proxy_metrics": candidate.closure_proxy_metrics,
                "site_tokens": [site.token for site in candidate.selected_sites],
            }
            for candidate in insertion_set_candidates
        ],
        "fixed_segment_count": len(fixed_segments),
        "accepted_fixed_segment_count": len(accepted_segments),
        "fixed_segments": [
            {
                "segment_id": segment.segment_id,
                "accepted": segment.accepted,
                "reject_reason": segment.reject_reason,
                "best_mapping_id": segment.best_mapping_id,
                "recommended_path_id": segment.recommended_path_id,
                "alignment_id": segment.alignment_id,
                "closure_candidate_id": segment.closure_candidate_id,
                "closure_proxy_metrics": segment.closure_proxy_metrics,
                "quality_metrics": segment.quality_metrics,
                "repair_provenance": segment.repair_provenance,
                "neb_rank": segment.neb_rank,
                "neb_recommended": segment.neb_recommended,
            }
            for segment in fixed_segments
        ],
    }
