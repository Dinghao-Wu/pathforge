from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path
from typing import Any

from .cif_reader import read_cif
from .examples import demo_endpoints
from .lattice import analyze_lattice_compatibility
from .mattersim_validate import (
    MatterSimUnavailableError,
    MatterSimValidationConfig,
    validate_recommended_segments,
)
from .pathway import export_candidate_paths, generate_direct_path_candidates, write_summary
from .poscar import read_poscar, write_poscar
from .reaction import ReactionConfig, run_reaction_mode
from .reaction_export import (
    export_fixed_segments_as_neb,
    export_validation_inputs,
    export_recommended_neb_segments,
    export_reaction_states,
    write_closure_quality_report,
    write_neb_recommendations_report,
    write_reaction_plans_json,
    write_reaction_summary,
)
from .scoring import recommend_mapping, write_rankings_report
from .visualize import plot_displacement_profile, plot_displacement_vectors


_REACTION_CLI_DEFAULTS = {
    "max_scale": 8,
    "balance_basis": "reduced_formula",
    "alignment_policy": "anchor_translation",
    "max_alignment_candidates": 4,
    "max_candidate_sites": 16,
    "max_closure_candidates_per_alignment": 2,
    "dummy_cost": 5.0,
    "site_mode": "endpoint",
    "images": 7,
    "top_k": 5,
    "top_neb_recommendations": 3,
    "max_anchor_rmsd": 4.0,
    "allow_segment_collisions": False,
    "dry_run_balance": False,
}


def read_structure(path: Path):
    """Read a structure file by extension and return a Structure object."""
    if not path.exists():
        raise FileNotFoundError(f"Structure file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".cif"}:
        return read_cif(path)
    if suffix in {".vasp", ".poscar", ""}:
        return read_poscar(path)
    raise ValueError(f"Unsupported structure format for file: {path}")


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def read_simple_yaml(path: Path) -> dict[str, Any]:
    """Read a small subset of YAML used for simple PathForge configuration files."""
    data: dict[str, Any] = {}
    current_key: str | None = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" ") and ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value:
                data[key] = _parse_scalar(value)
                current_key = None
            else:
                data[key] = {}
                current_key = key
            continue
        if current_key and line.startswith("  ") and ":" in line:
            subkey, value = line.strip().split(":", 1)
            data[current_key][subkey.strip()] = _parse_scalar(value.strip())
            continue
        raise ValueError(f"Unsupported config line: {raw_line}")
    return data


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(description="PathForge MVP CLI")
    parser.add_argument("--config", type=Path, help="Optional YAML config file.")
    parser.add_argument("--verbose", action="store_true", help="Print extra run details.")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-error stdout.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config", type=Path, help="Optional YAML config file.")
        subparser.add_argument("--verbose", action="store_true", help="Print extra run details.")
        subparser.add_argument("--quiet", action="store_true", help="Suppress non-error stdout.")

    demo_parser = subparsers.add_parser("demo", help="Run the built-in demo case.")
    add_common_flags(demo_parser)
    demo_parser.add_argument("--images", type=int, default=7, help="Number of images including endpoints.")
    demo_parser.add_argument("--output", type=Path, default=Path("demo_run"), help="Output directory.")

    generate_parser = subparsers.add_parser("generate", help="Generate a direct interpolated pathway.")
    add_common_flags(generate_parser)
    generate_parser.add_argument("initial", type=Path, help="Initial POSCAR path.")
    generate_parser.add_argument("final", type=Path, help="Final POSCAR path.")
    generate_parser.add_argument("--images", type=int, default=7, help="Number of images including endpoints.")
    generate_parser.add_argument("--top-k", type=int, default=5, help="Number of mapping candidates to generate.")
    generate_parser.add_argument(
        "--mode",
        choices=["fixed", "reaction"],
        default="fixed",
        help="Run the fixed-composition path generator or the reaction planner.",
    )
    generate_parser.add_argument(
        "--preset",
        choices=["cu-sn"],
        help="Named reaction preset. `cu-sn` enables the scan-validated local Cu-Sn production configuration.",
    )
    generate_parser.add_argument(
        "--interpolation",
        choices=["linear", "repulsive", "idpp"],
        default="linear",
        help="Interpolation strategy for intermediate images. 'repulsive' applies a lightweight collision-avoidance pass. 'idpp' is an alias kept for backwards compatibility.",
    )
    generate_parser.add_argument("--reaction-config", type=Path, help="Optional reaction YAML config file.")
    generate_parser.add_argument(
        "--reservoir",
        action="append",
        default=[],
        help="Reservoir specification as SPECIES:ROLE, for example Cu:source. Repeatable.",
    )
    generate_parser.add_argument(
        "--balance-basis",
        choices=["input_cell", "reduced_formula"],
        default="reduced_formula",
        help="Chemical balance basis for reaction mode.",
    )
    generate_parser.add_argument("--max-scale", type=int, default=8, help="Maximum bounded integer scale for balance search.")
    generate_parser.add_argument(
        "--alignment-policy",
        choices=["none", "anchor_translation"],
        default="anchor_translation",
        help="Working-pair target alignment policy for reaction mode.",
    )
    generate_parser.add_argument(
        "--max-alignment-candidates",
        type=int,
        default=4,
        help="Maximum number of lightweight working-target alignment candidates.",
    )
    generate_parser.add_argument("--max-candidate-sites", type=int, default=16, help="Maximum endpoint-projected sites to report.")
    generate_parser.add_argument(
        "--max-closure-candidates-per-alignment",
        type=int,
        default=2,
        help="Maximum number of full-size closure candidates to materialize per alignment.",
    )
    generate_parser.add_argument("--dummy-cost", type=float, default=5.0, help="Dummy-node assignment cost for partial matching.")
    generate_parser.add_argument(
        "--site-mode",
        choices=["endpoint", "existing"],
        default="endpoint",
        help="Candidate site generation mode for reaction planning.",
    )
    generate_parser.add_argument("--dry-run-balance", action="store_true", help="Only write reaction bookkeeping outputs.")
    generate_parser.add_argument(
        "--export-validation",
        action="store_true",
        help="Export self-contained validation endpoint directories for recommended NEB candidates.",
    )
    generate_parser.add_argument("--max-anchor-rmsd", type=float, default=4.0, help="Reject fixed segments with larger anchor-species RMSD.")
    generate_parser.add_argument(
        "--top-neb-recommendations",
        type=int,
        default=3,
        help="Number of accepted fixed segments to mark and export as NEB-ready recommendations.",
    )
    generate_parser.add_argument(
        "--allow-segment-collisions",
        action="store_true",
        help="Do not reject fixed segments that contain interpolated-image collisions.",
    )
    generate_parser.add_argument("--no-plots", action="store_true", help="Disable PNG plot generation.")
    generate_parser.add_argument("--output", type=Path, default=Path("pathforge_run"), help="Output directory.")

    sample_parser = subparsers.add_parser("write-demo", help="Write demo endpoint POSCARs.")
    add_common_flags(sample_parser)
    sample_parser.add_argument("--output", type=Path, default=Path("demo_inputs"), help="Output directory.")

    info_parser = subparsers.add_parser("info", help="Print structure information.")
    add_common_flags(info_parser)
    info_parser.add_argument("structure_file", type=Path, help="Structure file (.vasp, .poscar, .cif).")

    mattersim_parser = subparsers.add_parser(
        "validate-mattersim",
        help="Run optional MatterSim validation on exported validation segment directories.",
    )
    add_common_flags(mattersim_parser)
    mattersim_parser.add_argument("validation_root", type=Path, help="Path to a validation/ directory produced by reaction export.")
    mattersim_parser.add_argument("--top-n", type=int, default=2, help="Number of recommended validation segments to process.")
    mattersim_parser.add_argument("--device", default="cpu", help="MatterSim device, for example cpu or cuda.")
    mattersim_parser.add_argument("--checkpoint", type=str, help="Optional MatterSim checkpoint path.")
    mattersim_parser.add_argument("--relax-steps", type=int, default=200, help="Maximum relaxation steps per endpoint.")
    mattersim_parser.add_argument("--optimizer", default="BFGS", help="Relaxer optimizer name.")
    mattersim_parser.add_argument("--cell-filter", default="ExpCellFilter", help="Relaxer cell filter name.")
    mattersim_parser.add_argument(
        "--constrain-symmetry",
        action="store_true",
        help="Ask the MatterSim relaxer to constrain symmetry during relaxation.",
    )
    return parser


def _structure_info_text(structure, label: str = "Structure") -> str:
    compatibility = analyze_lattice_compatibility(structure, structure)
    params = compatibility.initial_params
    return (
        f"{label}\n"
        f"  Formula: {structure.formula}\n"
        f"  Atom count: {structure.natoms}\n"
        f"  Volume: {structure.volume:.3f} A^3\n"
        f"  Lattice: a={params['a']:.3f}, b={params['b']:.3f}, c={params['c']:.3f} A; "
        f"alpha={params['alpha']:.2f}, beta={params['beta']:.2f}, gamma={params['gamma']:.2f} deg"
    )


def _run(
    initial,
    final,
    images: int,
    output: Path,
    top_k: int,
    interpolation: str,
    no_plots: bool,
    weights: dict[str, float] | None,
    nn_cutoff: float,
    collision_cutoff: float,
    verbose: bool,
    quiet: bool,
) -> int:
    candidates, summary = generate_direct_path_candidates(
        initial,
        final,
        images=images,
        top_k=top_k,
        interpolation=interpolation,
        nn_cutoff=nn_cutoff,
        collision_cutoff=collision_cutoff,
    )
    export_candidate_paths(candidates, output)
    rankings = write_rankings_report(candidates, output, weights=weights)
    best = recommend_mapping(rankings)
    write_summary(initial, final, summary, rankings, best, candidates, output)
    if not no_plots:
        selected = next(candidate for candidate in candidates if candidate.mapping_id == best["mapping_id"])
        plot_displacement_vectors(initial, selected, output)
        plot_displacement_profile(selected, output)
    if verbose and not quiet:
        print(_structure_info_text(initial, label="Initial"))
        print(_structure_info_text(final, label="Final"))
        print(f"Interpolation: {interpolation}")
        print(f"Top-K mappings: {top_k}")
    if not quiet:
        print(f"Recommended mapping: {best['mapping_id']} (score={float(best['score']):.2f})")
    return 0


def _parse_reservoir_specs(values: list[str]) -> dict[str, str]:
    reservoirs: dict[str, str] = {}
    for value in values:
        species, separator, role = value.partition(":")
        if not separator or not species.strip() or not role.strip():
            raise ValueError(f"Invalid reservoir specification: {value!r}. Expected SPECIES:ROLE.")
        reservoirs[species.strip()] = role.strip()
    return reservoirs


def _merge_reaction_config(args, config: dict[str, Any], reaction_config: dict[str, Any]) -> ReactionConfig:
    base = ReactionConfig.cu_sn_production() if getattr(args, "preset", None) == "cu-sn" else ReactionConfig()

    def _overlay_scalar(
        current: Any,
        yaml_source: dict[str, Any],
        yaml_key: str,
        cli_value: Any,
        cli_default: Any,
        cast,
    ) -> Any:
        value = current
        if yaml_key in yaml_source:
            value = yaml_source[yaml_key]
        if cli_default is not None and cli_value != cli_default:
            value = cli_value
        return cast(value)

    reservoirs = dict(base.reservoirs)
    reservoirs.update(reaction_config.get("reservoirs", {}))
    reservoirs.update(_parse_reservoir_specs(args.reservoir))

    require_collision_free_segments = base.require_collision_free_segments
    if "allow_segment_collisions" in reaction_config:
        require_collision_free_segments = not bool(reaction_config["allow_segment_collisions"])
    if bool(args.allow_segment_collisions):
        require_collision_free_segments = False

    dry_run_balance = base.dry_run_balance
    if "dry_run_balance" in reaction_config:
        dry_run_balance = bool(reaction_config["dry_run_balance"])
    if bool(args.dry_run_balance):
        dry_run_balance = True

    weights = config.get("weights", base.weights)

    return ReactionConfig(
        reservoirs=reservoirs,
        max_scale=_overlay_scalar(base.max_scale, reaction_config, "max_scale", args.max_scale, _REACTION_CLI_DEFAULTS["max_scale"], int),
        balance_basis=_overlay_scalar(base.balance_basis, reaction_config, "balance_basis", args.balance_basis, _REACTION_CLI_DEFAULTS["balance_basis"], str),
        alignment_policy=_overlay_scalar(base.alignment_policy, reaction_config, "alignment_policy", args.alignment_policy, _REACTION_CLI_DEFAULTS["alignment_policy"], str),
        max_alignment_candidates=_overlay_scalar(base.max_alignment_candidates, reaction_config, "max_alignment_candidates", args.max_alignment_candidates, _REACTION_CLI_DEFAULTS["max_alignment_candidates"], int),
        max_candidate_sites=_overlay_scalar(base.max_candidate_sites, reaction_config, "max_candidate_sites", args.max_candidate_sites, _REACTION_CLI_DEFAULTS["max_candidate_sites"], int),
        max_full_insertion_candidates_per_alignment=_overlay_scalar(
            base.max_full_insertion_candidates_per_alignment,
            reaction_config,
            "max_closure_candidates_per_alignment",
            args.max_closure_candidates_per_alignment,
            _REACTION_CLI_DEFAULTS["max_closure_candidates_per_alignment"],
            int,
        ),
        max_local_regions=int(reaction_config.get("max_local_regions", base.max_local_regions)),
        max_local_insertions=int(reaction_config.get("max_local_insertions", base.max_local_insertions)),
        local_region_radius=float(reaction_config.get("local_region_radius", base.local_region_radius)),
        local_context_shell_radius=float(reaction_config.get("local_context_shell_radius", base.local_context_shell_radius)),
        max_local_closure_candidates=int(reaction_config.get("max_local_closure_candidates", base.max_local_closure_candidates)),
        dummy_cost=_overlay_scalar(base.dummy_cost, reaction_config, "dummy_cost", args.dummy_cost, _REACTION_CLI_DEFAULTS["dummy_cost"], float),
        site_mode=_overlay_scalar(base.site_mode, reaction_config, "site_mode", args.site_mode, _REACTION_CLI_DEFAULTS["site_mode"], str),
        images=_overlay_scalar(base.images, config, "images", args.images, _REACTION_CLI_DEFAULTS["images"], int),
        top_k_fixed=_overlay_scalar(base.top_k_fixed, config, "top_k", args.top_k, _REACTION_CLI_DEFAULTS["top_k"], int),
        interpolation=base.interpolation if args.interpolation == "linear" and base.interpolation != "linear" else args.interpolation,
        nn_cutoff=float(config.get("nn_cutoff", base.nn_cutoff)),
        collision_cutoff=float(config.get("collision_cutoff", base.collision_cutoff)),
        dry_run_balance=dry_run_balance,
        weights=weights,
        max_anchor_rmsd=_overlay_scalar(base.max_anchor_rmsd, reaction_config, "max_anchor_rmsd", args.max_anchor_rmsd, _REACTION_CLI_DEFAULTS["max_anchor_rmsd"], float),
        require_collision_free_segments=require_collision_free_segments,
        top_neb_recommendations=_overlay_scalar(
            base.top_neb_recommendations,
            reaction_config,
            "top_neb_recommendations",
            args.top_neb_recommendations,
            _REACTION_CLI_DEFAULTS["top_neb_recommendations"],
            int,
        ),
    )


def run_fixed_cli(args, config: dict[str, Any]) -> int:
    initial = read_structure(args.initial)
    final = read_structure(args.final)
    top_k = int(config.get("top_k", args.top_k))
    return _run(
        initial,
        final,
        args.images,
        args.output,
        top_k=top_k,
        interpolation=args.interpolation,
        no_plots=args.no_plots,
        weights=config.get("weights"),
        nn_cutoff=float(config.get("nn_cutoff", 3.0)),
        collision_cutoff=float(config.get("collision_cutoff", 1.5)),
        verbose=args.verbose,
        quiet=args.quiet,
    )


def run_reaction_cli(args, config: dict[str, Any], reaction_config: dict[str, Any]) -> int:
    initial = read_structure(args.initial)
    final = read_structure(args.final)
    reaction = run_reaction_mode(initial, final, _merge_reaction_config(args, config, reaction_config))
    write_reaction_summary(reaction.summary, args.output)

    if reaction.mode == "fixed_fallback" and reaction.fixed_summary is not None:
        export_candidate_paths(reaction.fixed_candidates, args.output)
        rankings = write_rankings_report(reaction.fixed_candidates, args.output, weights=config.get("weights"))
        recommended = reaction.recommended or recommend_mapping(rankings)
        write_summary(
            initial,
            final,
            reaction.fixed_summary,
            rankings,
            recommended,
            reaction.fixed_candidates,
            args.output,
        )
        if not args.no_plots:
            selected = next(candidate for candidate in reaction.fixed_candidates if candidate.mapping_id == recommended["mapping_id"])
            plot_displacement_vectors(initial, selected, args.output)
            plot_displacement_profile(selected, args.output)
        if not args.quiet:
            print("Reaction mode detected fixed-composition endpoints and delegated to fixed mode.")
        return 0

    write_reaction_plans_json(reaction.plans, args.output)
    write_closure_quality_report(reaction.closure_quality_report, args.output)
    export_reaction_states(reaction.plans, args.output)
    if reaction.fixed_segments:
        export_fixed_segments_as_neb(reaction.fixed_segments, args.output)
        export_recommended_neb_segments(reaction.fixed_segments, args.output)
        write_neb_recommendations_report(reaction.fixed_segments, args.output)
        if args.export_validation:
            export_validation_inputs(reaction.fixed_segments, args.output)
    else:
        write_neb_recommendations_report(reaction.fixed_segments, args.output)
    if not args.quiet:
        print(
            "Reaction summary written: "
            f"supported={reaction.balance.supported} relation={reaction.summary['balance_relation']} "
            f"fixed_segments={len(reaction.fixed_segments)}"
        )
    return 0


def run_mattersim_validation_cli(args) -> int:
    config = MatterSimValidationConfig(
        device=args.device,
        checkpoint=args.checkpoint,
        top_n=args.top_n,
        relax_steps=args.relax_steps,
        optimizer=args.optimizer,
        cell_filter=args.cell_filter,
        constrain_symmetry=bool(args.constrain_symmetry),
    )
    summaries = validate_recommended_segments(args.validation_root, config)
    if not args.quiet:
        print(
            "MatterSim validation completed: "
            f"validated_segments={len(summaries)} root={args.validation_root}"
        )
    return 0


def main() -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    config = read_simple_yaml(args.config) if args.config else {}
    reaction_config = read_simple_yaml(args.reaction_config) if getattr(args, "reaction_config", None) else {}

    try:
        if args.command == "demo":
            initial, final = demo_endpoints()
            return _run(
                initial,
                final,
                args.images,
                args.output,
                top_k=1,
                interpolation="linear",
                no_plots=False,
                weights=config.get("weights"),
                nn_cutoff=float(config.get("nn_cutoff", 3.0)),
                collision_cutoff=float(config.get("collision_cutoff", 1.5)),
                verbose=args.verbose,
                quiet=args.quiet,
            )

        if args.command == "generate":
            if getattr(args, "preset", None) == "cu-sn" and "--mode" not in sys.argv:
                args.mode = "reaction"
            if args.mode == "reaction":
                return run_reaction_cli(args, config, reaction_config)
            return run_fixed_cli(args, config)

        if args.command == "write-demo":
            output = args.output
            output.mkdir(parents=True, exist_ok=True)
            initial, final = demo_endpoints()
            write_poscar(initial, output / "initial.vasp")
            write_poscar(final, output / "final.vasp")
            return 0
        if args.command == "info":
            structure = read_structure(args.structure_file)
            if not args.quiet:
                print(_structure_info_text(structure))
            return 0
        if args.command == "validate-mattersim":
            return run_mattersim_validation_cli(args)
    except (ValueError, FileNotFoundError, MatterSimUnavailableError) as exc:
        parser.exit(2, f"Error: {exc}\n")

    parser.error(f"Unknown command: {args.command}")
    return 2
