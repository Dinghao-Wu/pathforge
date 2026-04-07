from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .pathway import export_neb_images
from .poscar import write_poscar


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _summary_text(summary: dict[str, Any]) -> str:
    lines = [
        "PathForge Reaction Summary",
        "=========================",
        f"Mode: {summary['mode']}",
        f"Initial formula: {summary['initial_formula']}",
        f"Final formula: {summary['final_formula']}",
        f"Balanced relation: {summary['balance_relation']}",
        f"Supported: {summary['supported']}",
        f"Matched core atoms: {summary['matched_core_size']}",
        f"Reservoir delta: {summary['reservoir_delta']}",
        f"Candidate edit directions: {len(summary['candidate_edit_directions'])}",
    ]
    if summary.get("notes"):
        lines.append("Notes:")
        lines.extend(f"  - {note}" for note in summary["notes"])
    return "\n".join(lines) + "\n"


def _summary_html(text: str) -> str:
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        "<html><head><meta charset=\"utf-8\">"
        "<style>body{font-family:Menlo,Consolas,monospace;background:#f7f7f7;color:#222;padding:24px;}"
        "pre{background:#fff;border:1px solid #ddd;padding:20px;line-height:1.45;white-space:pre-wrap;}"
        "</style></head><body><pre>"
        f"{escaped}"
        "</pre></body></html>\n"
    )


def _validation_readme(
    *,
    segment_id: str,
    neb_rank: int | None,
    initial_formula: str,
    final_formula: str,
) -> str:
    rank_text = f"Top-{neb_rank}" if neb_rank is not None else "Unranked"
    return (
        f"# Validation Package: {segment_id}\n\n"
        f"- Recommendation rank: {rank_text}\n"
        f"- Initial formula: `{initial_formula}`\n"
        f"- Final formula: `{final_formula}`\n\n"
        "This directory is a self-contained validation handoff for one PathForge reaction segment.\n\n"
        "Contents:\n\n"
        "- `initial/POSCAR`: augmented initial endpoint\n"
        "- `final/POSCAR`: target endpoint\n"
        "- `validation_manifest.json`: segment metadata, quality metrics, and repair provenance\n"
        "- `vasp/INCAR.single_point`: conservative static-energy template\n"
        "- `vasp/INCAR.relax`: conservative geometry-relax template\n"
        "- `vasp/KPOINTS`: placeholder Gamma-centered mesh template\n"
        "- `vasp/POTCAR_INSTRUCTIONS.txt`: species ordering reminder for POTCAR assembly\n\n"
        "Suggested validation order:\n\n"
        "1. Run a single-point energy check on `initial/POSCAR` and `final/POSCAR`.\n"
        "2. If those are reasonable, run a geometry optimization with the relax template.\n"
        "3. Only then promote the segment to a higher-fidelity NEB or DFT workflow.\n"
    )


def _vasp_single_point_incar() -> str:
    return (
        "SYSTEM = PathForge validation single-point\n"
        "ENCUT = 520\n"
        "PREC = Accurate\n"
        "EDIFF = 1E-6\n"
        "ISMEAR = 1\n"
        "SIGMA = 0.2\n"
        "ISPIN = 1\n"
        "IBRION = -1\n"
        "NSW = 0\n"
        "LREAL = Auto\n"
        "LWAVE = .FALSE.\n"
        "LCHARG = .FALSE.\n"
    )


def _vasp_relax_incar() -> str:
    return (
        "SYSTEM = PathForge validation relax\n"
        "ENCUT = 520\n"
        "PREC = Accurate\n"
        "EDIFF = 1E-6\n"
        "EDIFFG = -0.03\n"
        "ISMEAR = 1\n"
        "SIGMA = 0.2\n"
        "ISPIN = 1\n"
        "IBRION = 2\n"
        "ISIF = 2\n"
        "NSW = 120\n"
        "POTIM = 0.3\n"
        "LREAL = Auto\n"
        "LWAVE = .FALSE.\n"
        "LCHARG = .FALSE.\n"
    )


def _vasp_kpoints() -> str:
    return (
        "PathForge validation mesh\n"
        "0\n"
        "Gamma\n"
        "3 3 3\n"
        "0 0 0\n"
    )


def _potcar_instructions(species: list[str]) -> str:
    unique_species: list[str] = []
    for specie in species:
        if specie not in unique_species:
            unique_species.append(specie)
    return (
        "Assemble POTCAR in the same species order used by the POSCAR files.\n"
        f"Recommended order for this segment: {' '.join(unique_species)}\n"
        "Verify the chosen pseudopotentials and cutoffs against your DFT workflow before production use.\n"
    )


def write_reaction_summary(summary: dict[str, Any], outdir: str | Path) -> None:
    """Write the phase-1 reaction summary manifest plus text/HTML views."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    payload = _to_jsonable(summary)
    text = _summary_text(payload)
    (outdir / "reaction_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (outdir / "summary.txt").write_text(text)
    (outdir / "summary.html").write_text(_summary_html(text))


def write_reaction_plans_json(plans: list[Any], outdir: str | Path) -> None:
    """Write reaction plan skeletons for downstream tooling."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"plans": _to_jsonable(plans)}
    reports_dir = outdir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "reaction_plans.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_closure_quality_report(report: dict[str, Any], outdir: str | Path) -> None:
    """Write a dedicated quality report for reaction closure and fixed-segment handoff."""
    outdir = Path(outdir)
    reports_dir = outdir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "closure_quality.json").write_text(json.dumps(_to_jsonable(report), indent=2, sort_keys=True) + "\n")


def write_neb_recommendations_report(segments: list[Any], outdir: str | Path) -> None:
    """Write a compact report for NEB-ready recommended fixed segments."""
    outdir = Path(outdir)
    reports_dir = outdir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "recommended_segments": [
            {
                "segment_id": segment.segment_id,
                "alignment_id": segment.alignment_id,
                "closure_candidate_id": segment.closure_candidate_id,
                "neb_rank": segment.neb_rank,
                "neb_recommended": segment.neb_recommended,
                "quality_metrics": _to_jsonable(segment.quality_metrics),
                "repair_provenance": _to_jsonable(segment.repair_provenance),
                "export_dir": segment.export_dir,
            }
            for segment in segments
            if segment.accepted and segment.neb_recommended
        ]
    }
    (reports_dir / "neb_recommendations.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def export_reaction_states(plans: list[Any], outdir: str | Path) -> None:
    """Export reaction states that have materialized structures."""
    outdir = Path(outdir)
    states_dir = outdir / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        for state in getattr(plan, "states", []):
            structure = getattr(state, "structure", None)
            if structure is None:
                continue
            state_dir = states_dir / state.state_id.upper()
            write_poscar(structure, state_dir / "POSCAR")


def export_fixed_segments_as_neb(segments: list[Any], outdir: str | Path) -> None:
    """Export recommended fixed-segment NEB images and ranking metadata."""
    outdir = Path(outdir)
    segments_dir = outdir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    for segment in segments:
        segment_dir = segments_dir / segment.segment_id
        segment.export_dir = str(segment_dir)
        recommended_id = str(segment.recommended["mapping_id"])
        recommended_candidate = next(
            candidate for candidate in segment.candidates if candidate.mapping_id == recommended_id
        )
        export_neb_images(recommended_candidate.images, segment_dir)
        payload = {
            "segment_id": segment.segment_id,
            "initial_state_id": segment.initial_state_id,
            "target_state_id": segment.target_state_id,
            "recommended": _to_jsonable(segment.recommended),
            "quality_metrics": _to_jsonable(segment.quality_metrics),
            "accepted": segment.accepted,
            "reject_reason": segment.reject_reason,
            "repair_provenance": _to_jsonable(segment.repair_provenance),
            "neb_rank": segment.neb_rank,
            "neb_recommended": segment.neb_recommended,
            "rankings": _to_jsonable(segment.rankings),
            "notes": _to_jsonable(segment.notes),
        }
        (segment_dir / "segment.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def export_recommended_neb_segments(segments: list[Any], outdir: str | Path) -> None:
    """Export only the top-ranked NEB-ready recommended segments into a dedicated directory."""
    outdir = Path(outdir)
    recommended_dir = outdir / "recommended_neb"
    recommended_dir.mkdir(parents=True, exist_ok=True)
    for segment in segments:
        if not (segment.accepted and segment.neb_recommended and segment.neb_rank is not None):
            continue
        recommended_segment_dir = recommended_dir / f"TOP_{segment.neb_rank:02d}_{segment.segment_id}"
        recommended_id = str(segment.recommended["mapping_id"])
        recommended_candidate = next(
            candidate for candidate in segment.candidates if candidate.mapping_id == recommended_id
        )
        export_neb_images(recommended_candidate.images, recommended_segment_dir)
        payload = {
            "segment_id": segment.segment_id,
            "neb_rank": segment.neb_rank,
            "alignment_id": segment.alignment_id,
            "closure_candidate_id": segment.closure_candidate_id,
            "quality_metrics": _to_jsonable(segment.quality_metrics),
            "repair_provenance": _to_jsonable(segment.repair_provenance),
            "source_export_dir": segment.export_dir,
        }
        (recommended_segment_dir / "recommendation.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )


def export_validation_inputs(segments: list[Any], outdir: str | Path) -> None:
    """Export self-contained endpoint directories for high-fidelity validation of recommended segments."""
    outdir = Path(outdir)
    validation_dir = outdir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    for segment in segments:
        if not (segment.accepted and segment.neb_recommended):
            continue
        segment_dir = validation_dir / segment.segment_id
        initial_dir = segment_dir / "initial"
        final_dir = segment_dir / "final"
        write_poscar(segment.initial, initial_dir / "POSCAR")
        write_poscar(segment.target, final_dir / "POSCAR")
        payload = {
            "segment_id": segment.segment_id,
            "alignment_id": segment.alignment_id,
            "closure_candidate_id": segment.closure_candidate_id,
            "neb_rank": segment.neb_rank,
            "neb_recommended": segment.neb_recommended,
            "quality_metrics": _to_jsonable(segment.quality_metrics),
            "repair_provenance": _to_jsonable(segment.repair_provenance),
            "suggested_checks": ["single_point_energy", "geometry_optimization"],
            "notes": _to_jsonable(segment.notes),
        }
        (segment_dir / "validation_manifest.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        vasp_dir = segment_dir / "vasp"
        vasp_dir.mkdir(parents=True, exist_ok=True)
        (segment_dir / "README.md").write_text(
            _validation_readme(
                segment_id=segment.segment_id,
                neb_rank=segment.neb_rank,
                initial_formula=segment.initial.formula,
                final_formula=segment.target.formula,
            )
        )
        (vasp_dir / "INCAR.single_point").write_text(_vasp_single_point_incar())
        (vasp_dir / "INCAR.relax").write_text(_vasp_relax_incar())
        (vasp_dir / "KPOINTS").write_text(_vasp_kpoints())
        (vasp_dir / "POTCAR_INSTRUCTIONS.txt").write_text(_potcar_instructions(segment.initial.species))
