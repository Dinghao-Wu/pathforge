from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .pathway import CandidatePath


DEFAULT_WEIGHTS = {
    "w1": 1.0,
    "w2": 0.5,
    "w3": 0.3,
    "w4": 10.0,
}


def score_candidate(candidate: CandidatePath, weights: dict[str, float] | None = None) -> float:
    """Compute the composite path score used for candidate ranking."""
    weights = weights or DEFAULT_WEIGHTS
    metrics = candidate.metrics
    collision_penalty = 100.0 if bool(metrics["has_collision"]) else 0.0
    return (
        weights["w1"] * float(metrics["max_single_atom_displacement"])
        + weights["w2"] * float(metrics["nn_bond_changes"])
        + weights["w3"] * float(metrics["displacement_std"])
        + weights["w4"] * collision_penalty
    )


def rank_candidates(candidates: Iterable[CandidatePath], weights: dict[str, float] | None = None) -> list[dict[str, object]]:
    """Return candidate mappings sorted by composite score."""
    ranked = []
    for candidate in candidates:
        ranked.append(
            {
                "mapping_id": candidate.mapping_id,
                "score": score_candidate(candidate, weights=weights),
                "metrics": candidate.metrics,
            }
        )
    ranked.sort(key=lambda item: float(item["score"]))
    return ranked


def recommend_mapping(ranked: list[dict[str, object]]) -> dict[str, object]:
    """Choose the recommended mapping, preferring collision-free candidates."""
    for entry in ranked:
        metrics = entry["metrics"]
        if not bool(metrics["has_collision"]):
            return entry
    return ranked[0]


def write_rankings_report(
    candidates: Iterable[CandidatePath],
    output_dir: str | Path,
    weights: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Write JSON rankings for all candidates and return the sorted records."""
    output_dir = Path(output_dir)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ranked = rank_candidates(candidates, weights=weights)
    payload = {
        "weights": weights or DEFAULT_WEIGHTS,
        "rankings": ranked,
    }
    (reports_dir / "path_rankings.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return ranked
