from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .structure import Structure


def wrap_to_center(values: np.ndarray) -> np.ndarray:
    """Wrap fractional coordinate differences into the centered [-0.5, 0.5] interval."""
    return values - np.round(values)


@dataclass
class MappingResult:
    """One atom-to-atom correspondence candidate between two endpoint structures."""
    permutation: List[int]
    translation: np.ndarray
    score: float
    frac_displacements: np.ndarray
    cart_displacements: np.ndarray


@dataclass
class PartialMatchResult:
    """Best partial atom correspondence between unequal-composition endpoint structures."""
    permutation: List[int]
    translation: np.ndarray
    matched_pairs: List[Tuple[int, int]]
    unmatched_initial: List[int]
    unmatched_final: List[int]
    score: float
    matched_frac_displacements: np.ndarray
    matched_cart_displacements: np.ndarray


@dataclass
class AssignmentWithDummies:
    """Assignment result that allows unmatched rows/columns via dummy nodes."""
    matched_pairs: List[Tuple[int, int]]
    unmatched_rows: List[int]
    unmatched_cols: List[int]
    total_cost: float


def _species_groups(structure: Structure) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for index, specie in enumerate(structure.species):
        groups.setdefault(specie, []).append(index)
    return groups


def build_cost_matrix(
    frac_a: np.ndarray,
    frac_b: np.ndarray,
    shift: np.ndarray,
    metric_lattice: np.ndarray,
) -> np.ndarray:
    shifted = frac_b + shift
    deltas = wrap_to_center(frac_a[:, None, :] - shifted[None, :, :])
    cart = deltas @ metric_lattice
    return np.linalg.norm(cart, axis=2)


def solve_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve a standard linear assignment problem."""
    return linear_sum_assignment(cost_matrix)


def solve_assignment_with_dummies(cost_matrix: np.ndarray, dummy_cost: float) -> AssignmentWithDummies:
    """Solve a rectangular assignment while allowing unmatched rows/columns."""
    nrows, ncols = cost_matrix.shape
    total = nrows + ncols
    padded = np.full((total, total), np.inf, dtype=float)
    padded[:nrows, :ncols] = cost_matrix

    for row in range(nrows):
        padded[row, ncols + row] = dummy_cost
    for col in range(ncols):
        padded[nrows + col, col] = dummy_cost
    padded[nrows:, ncols:] = 0.0

    row_ind, col_ind = linear_sum_assignment(padded)
    matched_pairs: List[Tuple[int, int]] = []
    unmatched_rows: List[int] = []
    unmatched_cols: List[int] = []
    total_cost = 0.0

    for row, col in zip(row_ind, col_ind):
        total_cost += float(padded[row, col])
        if row < nrows and col < ncols:
            matched_pairs.append((row, col))
        elif row < nrows and col >= ncols:
            unmatched_rows.append(row)
        elif row >= nrows and col < ncols:
            unmatched_cols.append(col)

    matched_pairs.sort()
    unmatched_rows.sort()
    unmatched_cols.sort()
    return AssignmentWithDummies(
        matched_pairs=matched_pairs,
        unmatched_rows=unmatched_rows,
        unmatched_cols=unmatched_cols,
        total_cost=total_cost,
    )


def _evaluate_mapping(
    initial: Structure,
    final: Structure,
    permutation: List[int],
    shift: np.ndarray,
) -> MappingResult:
    reordered = final.reorder(permutation)
    shifted = reordered.frac_coords + shift
    frac_displacements = -wrap_to_center(initial.frac_coords - shifted)
    avg_lattice = 0.5 * (initial.lattice + final.lattice)
    cart_displacements = frac_displacements @ avg_lattice
    norms = np.linalg.norm(cart_displacements, axis=1)
    return MappingResult(
        permutation=permutation,
        translation=shift,
        score=float(norms.sum()),
        frac_displacements=frac_displacements,
        cart_displacements=cart_displacements,
    )


def _mapping_key(permutation: List[int], shift: np.ndarray) -> Tuple[Tuple[int, ...], Tuple[float, float, float]]:
    rounded_shift = tuple(float(f"{value:.8f}") for value in shift)
    return tuple(permutation), rounded_shift


def find_atom_mappings(
    initial: Structure,
    final: Structure,
    top_k: int = 5,
    max_shift_candidates: int = 32,
    perturbation_trials: int | None = None,
    noise_scale: float = 1.0e-4,
) -> List[MappingResult]:
    """Return up to top_k atom mappings ranked by total Cartesian displacement."""
    if initial.natoms != final.natoms:
        raise ValueError("Atom mapping requires equal atom counts.")
    if initial.composition != final.composition:
        raise ValueError("Atom mapping requires identical composition.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    avg_lattice = 0.5 * (initial.lattice + final.lattice)
    initial_groups = _species_groups(initial)
    final_groups = _species_groups(final)
    perturbation_trials = perturbation_trials or max(top_k * 8, 16)

    all_candidate_shifts: List[np.ndarray] = [np.zeros(3)]
    for specie, left_indices in initial_groups.items():
        right_indices = final_groups[specie]
        left = initial.frac_coords[left_indices]
        right = final.frac_coords[right_indices]
        candidates = []
        for i, j in product(range(len(left)), range(len(right))):
            candidates.append(wrap_to_center(left[i] - right[j]))
        candidates.sort(key=lambda item: float(np.linalg.norm(item @ avg_lattice)))
        all_candidate_shifts.extend(candidates[:max_shift_candidates])

    unique_shifts: List[np.ndarray] = []
    for candidate in all_candidate_shifts:
        if not any(np.allclose(candidate, saved, atol=1e-8) for saved in unique_shifts):
            unique_shifts.append(candidate)

    candidate_results: List[MappingResult] = []
    seen = set()

    for shift_index, shift in enumerate(unique_shifts):
        cached_costs: Dict[str, np.ndarray] = {}
        for specie, left_indices in initial_groups.items():
            right_indices = final_groups[specie]
            left = initial.frac_coords[left_indices]
            right = final.frac_coords[right_indices]
            cached_costs[specie] = build_cost_matrix(left, right, shift, avg_lattice)

        for trial in range(perturbation_trials):
            permutation = [-1] * initial.natoms
            rng = np.random.default_rng(seed=shift_index * 1000 + trial)
            for specie, left_indices in initial_groups.items():
                right_indices = final_groups[specie]
                cost = cached_costs[specie]
                if trial == 0:
                    perturbed = cost
                else:
                    perturbed = cost + rng.normal(0.0, noise_scale, size=cost.shape)
                row_ind, col_ind = solve_assignment(perturbed)
                for row, col in zip(row_ind, col_ind):
                    permutation[left_indices[row]] = right_indices[col]

            result = _evaluate_mapping(initial, final, permutation, shift)
            key = _mapping_key(result.permutation, result.translation)
            if key not in seen:
                seen.add(key)
                candidate_results.append(result)

    if not candidate_results:
        raise RuntimeError("Failed to determine an atom mapping.")
    candidate_results.sort(key=lambda item: item.score)
    return candidate_results[:top_k]


def find_atom_mapping(initial: Structure, final: Structure, max_shift_candidates: int = 32) -> MappingResult:
    """Return the single best atom mapping for backward compatibility."""
    return find_atom_mappings(initial, final, top_k=1, max_shift_candidates=max_shift_candidates)[0]


def align_final_to_initial(initial: Structure, final: Structure, mapping: MappingResult) -> Structure:
    """Reorder and unwrap the final structure so mapped atoms line up with the initial structure."""
    reordered = final.reorder(mapping.permutation)
    shifted = reordered.frac_coords + mapping.translation
    unwrapped = initial.frac_coords - wrap_to_center(initial.frac_coords - shifted)
    return Structure(
        lattice=reordered.lattice.copy(),
        species=list(reordered.species),
        frac_coords=unwrapped,
        comment=reordered.comment,
    )


def partial_match_structures(
    initial: Structure,
    final: Structure,
    dummy_cost: float = 5.0,
    max_shift_candidates: int = 32,
) -> PartialMatchResult:
    """Return a reservoir-aware partial match for unequal-composition structures."""
    avg_lattice = 0.5 * (initial.lattice + final.lattice)
    initial_groups = _species_groups(initial)
    final_groups = _species_groups(final)
    shared_species = sorted(set(initial_groups).intersection(final_groups))

    all_candidate_shifts: List[np.ndarray] = [np.zeros(3)]
    for specie in shared_species:
        left_indices = initial_groups[specie]
        right_indices = final_groups[specie]
        left = initial.frac_coords[left_indices]
        right = final.frac_coords[right_indices]
        candidates = []
        for i, j in product(range(len(left)), range(len(right))):
            candidates.append(wrap_to_center(left[i] - right[j]))
        candidates.sort(key=lambda item: float(np.linalg.norm(item @ avg_lattice)))
        all_candidate_shifts.extend(candidates[:max_shift_candidates])

    unique_shifts: List[np.ndarray] = []
    for candidate in all_candidate_shifts:
        if not any(np.allclose(candidate, saved, atol=1e-8) for saved in unique_shifts):
            unique_shifts.append(candidate)

    best_result: PartialMatchResult | None = None

    for shift in unique_shifts:
        permutation = [-1] * initial.natoms
        matched_pairs: List[Tuple[int, int]] = []
        unmatched_initial: List[int] = []
        unmatched_final: List[int] = []
        total_cost = 0.0

        for specie in sorted(set(initial_groups).union(final_groups)):
            left_indices = initial_groups.get(specie, [])
            right_indices = final_groups.get(specie, [])
            if not left_indices:
                unmatched_final.extend(right_indices)
                total_cost += dummy_cost * len(right_indices)
                continue
            if not right_indices:
                unmatched_initial.extend(left_indices)
                total_cost += dummy_cost * len(left_indices)
                continue

            cost = build_cost_matrix(
                initial.frac_coords[left_indices],
                final.frac_coords[right_indices],
                shift,
                avg_lattice,
            )
            assignment = solve_assignment_with_dummies(cost, dummy_cost=dummy_cost)
            total_cost += assignment.total_cost
            for left_local, right_local in assignment.matched_pairs:
                left_global = left_indices[left_local]
                right_global = right_indices[right_local]
                permutation[left_global] = right_global
                matched_pairs.append((left_global, right_global))
            unmatched_initial.extend(left_indices[index] for index in assignment.unmatched_rows)
            unmatched_final.extend(right_indices[index] for index in assignment.unmatched_cols)

        matched_pairs.sort()
        unmatched_initial.sort()
        unmatched_final.sort()
        if matched_pairs:
            initial_indices = np.array([pair[0] for pair in matched_pairs], dtype=int)
            final_indices = np.array([pair[1] for pair in matched_pairs], dtype=int)
            shifted = final.frac_coords[final_indices] + shift
            matched_frac_displacements = -wrap_to_center(initial.frac_coords[initial_indices] - shifted)
            matched_cart_displacements = matched_frac_displacements @ avg_lattice
        else:
            matched_frac_displacements = np.zeros((0, 3))
            matched_cart_displacements = np.zeros((0, 3))

        result = PartialMatchResult(
            permutation=permutation,
            translation=shift,
            matched_pairs=matched_pairs,
            unmatched_initial=unmatched_initial,
            unmatched_final=unmatched_final,
            score=float(total_cost),
            matched_frac_displacements=matched_frac_displacements,
            matched_cart_displacements=matched_cart_displacements,
        )

        if best_result is None:
            best_result = result
            continue

        tie_break = (
            -len(result.matched_pairs),
            result.score,
            tuple(result.unmatched_initial),
            tuple(result.unmatched_final),
        )
        best_tie_break = (
            -len(best_result.matched_pairs),
            best_result.score,
            tuple(best_result.unmatched_initial),
            tuple(best_result.unmatched_final),
        )
        if tie_break < best_tie_break:
            best_result = result

    if best_result is None:
        raise RuntimeError("Failed to determine a partial atom mapping.")
    return best_result
