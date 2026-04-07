from __future__ import annotations

from math import gcd
from dataclasses import dataclass, field
from typing import Iterable

from .structure import Structure


@dataclass
class ReactionBalance:
    """Balanced relation between endpoints plus any reservoir contribution."""
    lhs_scale: int
    rhs_scale: int
    reservoir_delta: dict[str, int]
    supported: bool
    notes: list[str] = field(default_factory=list)
    basis: str = "input_cell"
    initial_reduced_counts: dict[str, int] = field(default_factory=dict)
    final_reduced_counts: dict[str, int] = field(default_factory=dict)
    initial_cell_formula_multiple: int = 1
    final_cell_formula_multiple: int = 1
    conserved_species: list[str] = field(default_factory=list)
    working_scale_hint: int = 1


def composition_vector(structure: Structure | dict[str, int]) -> dict[str, int]:
    """Return an explicit composition dictionary."""
    if isinstance(structure, dict):
        return {species: int(count) for species, count in structure.items() if int(count) != 0}
    return structure.composition


def reduce_composition(counts: dict[str, int]) -> tuple[dict[str, int], int]:
    """Return the reduced formula counts and the multiplicity of the input cell."""
    if not counts:
        return {}, 1
    factor = 0
    for count in counts.values():
        factor = gcd(factor, abs(int(count)))
    factor = max(factor, 1)
    reduced = {species: int(count) // factor for species, count in counts.items() if int(count) != 0}
    return reduced, factor


def is_supported_delta(delta: dict[str, int], reservoirs: dict[str, str]) -> bool:
    """Check whether a reservoir delta is allowed by the configured reservoir roles."""
    for species, count in delta.items():
        if count == 0:
            continue
        role = reservoirs.get(species)
        if role is None:
            return False
        if count > 0 and role not in {"source", "both"}:
            return False
        if count < 0 and role not in {"sink", "both"}:
            return False
    return True


def _lcm(left: int, right: int) -> int:
    return abs(left * right) // gcd(left, right)


def _working_scale_hint(
    lhs_scale: int,
    rhs_scale: int,
    initial_multiple: int,
    final_multiple: int,
    basis: str,
) -> int:
    if basis != "reduced_formula":
        return 1
    need_initial = initial_multiple // gcd(initial_multiple, lhs_scale)
    need_final = final_multiple // gcd(final_multiple, rhs_scale)
    return _lcm(max(need_initial, 1), max(need_final, 1))


def enumerate_balanced_relations(
    initial_counts: Structure | dict[str, int],
    final_counts: Structure | dict[str, int],
    reservoirs: dict[str, str] | Iterable[tuple[str, str]],
    max_scale: int = 8,
    basis: str = "reduced_formula",
) -> list[ReactionBalance]:
    """Enumerate reservoir-supported integer relations between two compositions."""
    if max_scale < 1:
        raise ValueError("max_scale must be at least 1.")
    if basis not in {"input_cell", "reduced_formula"}:
        raise ValueError(f"Unsupported balance basis: {basis}")

    init_input = composition_vector(initial_counts)
    final_input = composition_vector(final_counts)
    initial_reduced_counts, initial_multiple = reduce_composition(init_input)
    final_reduced_counts, final_multiple = reduce_composition(final_input)
    if basis == "reduced_formula":
        init = initial_reduced_counts
        final = final_reduced_counts
    else:
        init = init_input
        final = final_input
    reservoir_map = dict(reservoirs)
    species = sorted(set(init).union(final))
    relations: list[ReactionBalance] = []

    for lhs_scale in range(1, max_scale + 1):
        for rhs_scale in range(1, max_scale + 1):
            delta = {
                specie: rhs_scale * final.get(specie, 0) - lhs_scale * init.get(specie, 0)
                for specie in species
            }
            delta = {specie: count for specie, count in delta.items() if count != 0}
            if not is_supported_delta(delta, reservoir_map):
                continue

            notes: list[str] = []
            if not delta:
                notes.append("Same-composition relation; fixed-composition mode is available.")
            else:
                notes.append("Reservoir-driven composition change detected.")
            if basis == "reduced_formula" and (initial_multiple > 1 or final_multiple > 1):
                notes.append("Balance solved on reduced formulas; input cell multiplicities are tracked separately.")
            conserved_species = [
                specie
                for specie in species
                if specie not in reservoir_map and lhs_scale * init.get(specie, 0) == rhs_scale * final.get(specie, 0)
            ]
            relations.append(
                ReactionBalance(
                    lhs_scale=lhs_scale,
                    rhs_scale=rhs_scale,
                    reservoir_delta=delta,
                    supported=True,
                    notes=notes,
                    basis=basis,
                    initial_reduced_counts=initial_reduced_counts,
                    final_reduced_counts=final_reduced_counts,
                    initial_cell_formula_multiple=initial_multiple,
                    final_cell_formula_multiple=final_multiple,
                    conserved_species=conserved_species,
                    working_scale_hint=_working_scale_hint(
                        lhs_scale,
                        rhs_scale,
                        initial_multiple,
                        final_multiple,
                        basis,
                    ),
                )
            )

    relations.sort(
        key=lambda item: (
            item.lhs_scale * sum(init.values()) + sum(abs(value) for value in item.reservoir_delta.values()),
            sum(abs(value) for value in item.reservoir_delta.values()),
            item.lhs_scale + item.rhs_scale,
            item.lhs_scale,
            item.rhs_scale,
            sorted(item.reservoir_delta.items()),
        )
    )
    return relations


def solve_balanced_relation(
    initial_counts: Structure | dict[str, int],
    final_counts: Structure | dict[str, int],
    reservoirs: dict[str, str] | Iterable[tuple[str, str]],
    max_scale: int = 8,
    basis: str = "reduced_formula",
) -> ReactionBalance:
    """Return the best supported integer relation, or an unsupported placeholder."""
    init_input = composition_vector(initial_counts)
    final_input = composition_vector(final_counts)
    initial_reduced_counts, initial_multiple = reduce_composition(init_input)
    final_reduced_counts, final_multiple = reduce_composition(final_input)
    relations = enumerate_balanced_relations(initial_counts, final_counts, reservoirs, max_scale=max_scale, basis=basis)
    if relations:
        return relations[0]
    return ReactionBalance(
        lhs_scale=1,
        rhs_scale=1,
        reservoir_delta={},
        supported=False,
        notes=["No balanced relation found within max_scale or reservoir constraints."],
        basis=basis,
        initial_reduced_counts=initial_reduced_counts,
        final_reduced_counts=final_reduced_counts,
        initial_cell_formula_multiple=initial_multiple,
        final_cell_formula_multiple=final_multiple,
        conserved_species=[],
        working_scale_hint=1,
    )
