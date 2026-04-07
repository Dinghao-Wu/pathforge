from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mapping import PartialMatchResult, wrap_to_center
from .structure import Structure


@dataclass
class CandidateSite:
    """Endpoint-informed candidate site for a reaction edit."""
    token: str
    species: str
    frac_coords: np.ndarray
    source: str
    local_env_score: float
    metadata: dict[str, object] = field(default_factory=dict)


def score_site_local_env(state: Structure, site: np.ndarray, species: str) -> float:
    """Score a site by its nearest-neighbor clearance within the current structure."""
    if state.natoms == 0:
        return 0.0
    deltas = wrap_to_center(state.frac_coords - site[None, :])
    distances = np.linalg.norm(deltas @ state.lattice, axis=1)
    return float(np.min(distances))


def dedupe_sites_by_distance(sites: list[CandidateSite], lattice: np.ndarray, tol: float = 1.0e-2) -> list[CandidateSite]:
    """Remove near-duplicate candidate sites."""
    deduped: list[CandidateSite] = []
    for site in sites:
        duplicate = False
        for saved in deduped:
            delta = wrap_to_center(site.frac_coords - saved.frac_coords)
            distance = float(np.linalg.norm(delta @ lattice))
            if distance < tol and site.species == saved.species:
                duplicate = True
                break
        if not duplicate:
            deduped.append(site)
    return deduped


def infer_endpoint_projected_sites(
    initial: Structure,
    final: Structure,
    partial_match: PartialMatchResult,
    max_sites: int | None = 20,
    apply_match_translation: bool = True,
) -> list[CandidateSite]:
    """Project unmatched target atoms back into the initial frame as candidate insertion sites."""
    candidates: list[CandidateSite] = []
    translation = partial_match.translation if apply_match_translation else np.zeros(3)
    for index in sorted(partial_match.unmatched_final):
        frac_coords = np.mod(final.frac_coords[index] + translation, 1.0)
        candidates.append(
            CandidateSite(
                token=f"target_site_{index:03d}",
                species=final.species[index],
                frac_coords=frac_coords,
                source="endpoint",
                local_env_score=score_site_local_env(initial, frac_coords, final.species[index]),
                metadata={
                    "final_index": index,
                    "projection_translation": translation.tolist(),
                    "projection_mode": "match_translation" if apply_match_translation else "aligned_target",
                },
            )
        )
    ranked = dedupe_sites_by_distance(candidates, lattice=initial.lattice)
    ranked.sort(key=lambda site: (-site.local_env_score, site.token))
    if max_sites is None:
        return ranked
    return ranked[:max_sites]
