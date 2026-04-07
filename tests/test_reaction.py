import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from pathforge.mapping import partial_match_structures
from pathforge.poscar import read_poscar, write_poscar
from pathforge.reaction_closure import (
    ActiveRegionCandidate,
    InsertionSetCandidate,
    LocalClosureProblem,
    WorkingPair,
    _candidate_metrics_against_host,
    locate_residual_host_overlap_cluster,
    promote_repaired_local_candidate,
    try_local_matched_cu_assignment_swap,
    try_promote_blocking_host_reassignment,
)
from pathforge.reaction import ReactionConfig, run_reaction_mode
from pathforge.reaction_sites import CandidateSite
from pathforge.reaction_balance import solve_balanced_relation
from pathforge.reaction_export import (
    export_fixed_segments_as_neb,
    export_validation_inputs,
    export_reaction_states,
    write_reaction_plans_json,
    write_reaction_summary,
)
from pathforge.structure import Structure


ROOT = Path(__file__).resolve().parents[1]


def make_structure(species: list[str], frac_coords: list[list[float]], comment: str) -> Structure:
    return Structure(
        lattice=np.eye(3) * 4.0,
        species=species,
        frac_coords=np.array(frac_coords, dtype=float),
        comment=comment,
    )


class ReactionModeTest(unittest.TestCase):
    def tearDown(self) -> None:
        for name in ["test_reaction_summary_run", "test_reaction_cli_run", "test_validation_export_run"]:
            shutil.rmtree(ROOT / name, ignore_errors=True)

    def test_reaction_balance_cu6sn5_to_cu3sn(self) -> None:
        balance = solve_balanced_relation(
            {"Cu": 6, "Sn": 5},
            {"Cu": 3, "Sn": 1},
            {"Cu": "source"},
            max_scale=8,
        )
        self.assertTrue(balance.supported)
        self.assertEqual(balance.lhs_scale, 1)
        self.assertEqual(balance.rhs_scale, 5)
        self.assertEqual(balance.reservoir_delta, {"Cu": 9})
        self.assertEqual(balance.basis, "reduced_formula")

    def test_reaction_balance_reduced_basis_tracks_input_multiples(self) -> None:
        balance = solve_balanced_relation(
            {"Cu": 24, "Sn": 20},
            {"Cu": 6, "Sn": 2},
            {"Cu": "source"},
            max_scale=8,
        )
        self.assertTrue(balance.supported)
        self.assertEqual(balance.initial_reduced_counts, {"Cu": 6, "Sn": 5})
        self.assertEqual(balance.final_reduced_counts, {"Cu": 3, "Sn": 1})
        self.assertEqual(balance.initial_cell_formula_multiple, 4)
        self.assertEqual(balance.final_cell_formula_multiple, 2)
        self.assertEqual(balance.lhs_scale, 1)
        self.assertEqual(balance.rhs_scale, 5)
        self.assertEqual(balance.working_scale_hint, 4)

    def test_partial_match_returns_unmatched_sets(self) -> None:
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "partial initial",
        )
        final = make_structure(
            ["A", "A", "B"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "partial final",
        )
        match = partial_match_structures(initial, final, dummy_cost=5.0)
        self.assertEqual(len(match.matched_pairs), 2)
        self.assertEqual(match.unmatched_initial, [])
        self.assertEqual(match.unmatched_final, [1])
        self.assertEqual(match.permutation[0], 0)
        self.assertEqual(match.permutation[1], 2)

    def test_reaction_mode_same_composition_falls_back_to_fixed(self) -> None:
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "fallback initial",
        )
        final = make_structure(
            ["A", "B"],
            [[0.1, 0.0, 0.0], [0.5, 0.4, 0.5]],
            "fallback final",
        )
        result = run_reaction_mode(initial, final, ReactionConfig())
        self.assertEqual(result.mode, "fixed_fallback")
        self.assertIsNotNone(result.fixed_summary)
        self.assertTrue(result.fixed_candidates)
        self.assertIn("fixed-composition pipeline", " ".join(result.summary["notes"]))

    def test_reaction_mode_materializes_augmented_state_and_fixed_segment(self) -> None:
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "closure initial",
        )
        final = make_structure(
            ["A", "A", "B"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "closure final",
        )
        result = run_reaction_mode(initial, final, ReactionConfig(reservoirs={"A": "source"}, images=5, top_k_fixed=2))
        self.assertEqual(result.mode, "reaction")
        self.assertIsNotNone(result.working_pair)
        self.assertIsNotNone(result.augmented_state)
        self.assertTrue(result.augmented_state.supported)
        self.assertEqual(result.augmented_state.inserted_counts, {"A": 1})
        self.assertGreaterEqual(len(result.fixed_segments), 1)
        self.assertTrue(any(segment.accepted for segment in result.fixed_segments))
        for segment in result.fixed_segments:
            self.assertEqual(segment.initial.composition, segment.target.composition)
            self.assertIn("quality_score", segment.quality_metrics)
            self.assertIn("neb_readiness_score", segment.quality_metrics)
            self.assertIn("anchor_species_rmsd", segment.quality_metrics)
        step_kinds = [step.kind for step in result.plans[0].steps]
        self.assertEqual(step_kinds, ["insert", "fixed_refine"])
        self.assertGreaterEqual(result.summary["fixed_segment_count"], 1)
        self.assertIn("closure_quality", result.summary)
        self.assertIn("working_pair_alignment", result.closure_quality_report)
        self.assertIn("min_insert_clearance", result.augmented_state.closure_metrics)

    def test_reaction_mode_generates_repaired_closure_candidate_for_overlap_case(self) -> None:
        initial = make_structure(
            ["B"],
            [[0.5, 0.5, 0.5]],
            "repair initial",
        )
        final = make_structure(
            ["A", "B"],
            [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            "repair final",
        )
        result = run_reaction_mode(
            initial,
            final,
            ReactionConfig(
                reservoirs={"A": "source"},
                max_alignment_candidates=1,
                max_full_insertion_candidates_per_alignment=2,
            ),
        )
        self.assertEqual(result.mode, "reaction")
        self.assertGreaterEqual(len(result.insertion_set_candidates), 1)
        self.assertEqual(
            len({candidate.candidate_id for candidate in result.insertion_set_candidates}),
            len(result.insertion_set_candidates),
        )
        if len(result.insertion_set_candidates) >= 2:
            baseline_site = result.insertion_set_candidates[0].selected_sites[0]
            repaired_site = result.insertion_set_candidates[1].selected_sites[0]
            self.assertFalse(np.allclose(baseline_site.frac_coords, repaired_site.frac_coords))
        self.assertTrue(
            all(
                candidate.closure_proxy_metrics["min_insert_clearance"] > 0.0
                for candidate in result.insertion_set_candidates
            )
        )
        self.assertTrue(
            any(bool(candidate.closure_proxy_metrics.get("precheck_passed", False)) for candidate in result.insertion_set_candidates)
        )
        self.assertGreaterEqual(len(result.fixed_segments), 1)
        self.assertTrue(bool(result.augmented_state.closure_metrics.get("precheck_passed", False)))

    def test_promote_blocking_host_reassignment_can_clear_residual_host_overlap(self) -> None:
        local_initial = make_structure(
            ["Cu", "Sn"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "local initial",
        )
        local_target = make_structure(
            ["Cu", "Cu", "Sn"],
            [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "local target",
        )
        context_shell = make_structure(
            ["Cu"],
            [[0.20, 0.0, 0.0]],
            "context shell",
        )
        host_structure = Structure(
            lattice=local_initial.lattice.copy(),
            species=list(local_initial.species) + list(context_shell.species),
            frac_coords=np.vstack([local_initial.frac_coords, context_shell.frac_coords]),
            comment="host+context",
        )
        working_pair = WorkingPair(
            initial=local_initial,
            target=local_target,
            initial_copies=1,
            target_copies=1,
            initial_grid=(1, 1, 1),
            target_grid=(1, 1, 1),
            scale_multiplier=1,
            working_reservoir_delta={"Cu": 1},
            anchor_species=("Sn",),
            alignment_policy="local_region",
            scope="local",
            alignment_metrics={},
            raw_target=local_target,
            alignment_id="alignment_test",
            notes=[],
        )
        region = ActiveRegionCandidate(
            region_id="alignment_test_region_000_00",
            alignment_id="alignment_test",
            anchor_target_indices=[2],
            target_region_indices=[0, 1, 2],
            matched_initial_indices=[0, 1],
            unmatched_target_indices=[1],
            estimated_insertions_by_species={"Cu": 1},
        )
        local_problem = LocalClosureProblem(
            problem_id=region.region_id,
            alignment_id="alignment_test",
            region=region,
            working_pair=working_pair,
            context_shell=context_shell,
            host_structure=host_structure,
            pairwise_cutoffs={
                ("Cu", "Cu"): 1.0,
                ("Cu", "Sn"): 0.5,
                ("Sn", "Cu"): 0.5,
                ("Sn", "Sn"): 0.5,
            },
            local_reservoir_delta={"Cu": 1},
            partial_match=partial_match_structures(local_initial, local_target),
            notes=[],
        )
        insertion_candidate = InsertionSetCandidate(
            candidate_id="closure_test_000",
            alignment_id="alignment_test",
            target=local_target,
            partial_match=partial_match_structures(local_initial, local_target),
            selected_sites=[
                CandidateSite(
                    token="target_site_001_local_00",
                    species="Cu",
                    frac_coords=np.array([0.25, 0.0, 0.0], dtype=float),
                    source="unit_test",
                    local_env_score=0.0,
                    metadata={
                        "final_index": 1,
                        "target_frac_coords": [0.25, 0.0, 0.0],
                    },
                )
            ],
            required_insertions_by_species={"Cu": 1},
            assigned_target_indices={"Cu": [1]},
        )
        insertion_candidate.closure_proxy_metrics = _candidate_metrics_against_host(
            host_structure,
            insertion_candidate,
            local_problem.pairwise_cutoffs,
        )
        cluster = locate_residual_host_overlap_cluster(local_problem, insertion_candidate)
        self.assertIsNotNone(cluster)
        promoted_candidates = try_promote_blocking_host_reassignment(
            local_problem,
            cluster,
            insertion_candidate,
        )
        self.assertTrue(promoted_candidates)
        _, report = promote_repaired_local_candidate(local_problem, promoted_candidates[0])
        self.assertTrue(report.passed)
        self.assertEqual(promoted_candidates[0].required_insertions_by_species, {})
        self.assertEqual(promoted_candidates[0].initial_override.composition, {"Cu": 2, "Sn": 1})

    def test_local_matched_cu_assignment_swap_can_clear_residual_host_overlap(self) -> None:
        local_initial = make_structure(
            ["Cu", "Cu", "Sn"],
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "swap local initial",
        )
        local_target = make_structure(
            ["Cu", "Cu", "Cu", "Sn"],
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.75, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "swap local target",
        )
        host_structure = local_initial
        working_pair = WorkingPair(
            initial=local_initial,
            target=local_target,
            initial_copies=1,
            target_copies=1,
            initial_grid=(1, 1, 1),
            target_grid=(1, 1, 1),
            scale_multiplier=1,
            working_reservoir_delta={"Cu": 1},
            anchor_species=("Sn",),
            alignment_policy="local_region",
            scope="local",
            alignment_metrics={},
            raw_target=local_target,
            alignment_id="alignment_swap",
            notes=[],
        )
        region = ActiveRegionCandidate(
            region_id="alignment_swap_region_000_00",
            alignment_id="alignment_swap",
            anchor_target_indices=[3],
            target_region_indices=[0, 1, 2, 3],
            matched_initial_indices=[0, 1, 2],
            unmatched_target_indices=[1],
            estimated_insertions_by_species={"Cu": 1},
        )
        local_problem = LocalClosureProblem(
            problem_id=region.region_id,
            alignment_id="alignment_swap",
            region=region,
            working_pair=working_pair,
            context_shell=Structure(
                lattice=local_initial.lattice.copy(),
                species=[],
                frac_coords=np.zeros((0, 3), dtype=float),
                comment="empty context",
            ),
            host_structure=host_structure,
            pairwise_cutoffs={
                ("Cu", "Cu"): 1.0,
                ("Cu", "Sn"): 0.5,
                ("Sn", "Cu"): 0.5,
                ("Sn", "Sn"): 0.5,
            },
            local_reservoir_delta={"Cu": 1},
            partial_match=partial_match_structures(local_initial, local_target),
            notes=[],
        )
        insertion_candidate = InsertionSetCandidate(
            candidate_id="closure_swap_000",
            alignment_id="alignment_swap",
            target=local_target,
            partial_match=partial_match_structures(local_initial, local_target),
            selected_sites=[
                CandidateSite(
                    token="target_site_001_local_00",
                    species="Cu",
                    frac_coords=np.array([0.40, 0.0, 0.0], dtype=float),
                    source="unit_test",
                    local_env_score=0.0,
                    metadata={
                        "final_index": 1,
                        "target_frac_coords": [0.40, 0.0, 0.0],
                    },
                )
            ],
            required_insertions_by_species={"Cu": 1},
            assigned_target_indices={"Cu": [1]},
            matched_pairs=[(0, 0), (1, 2), (2, 3)],
        )
        insertion_candidate.closure_proxy_metrics = _candidate_metrics_against_host(
            host_structure,
            insertion_candidate,
            local_problem.pairwise_cutoffs,
        )
        cluster = locate_residual_host_overlap_cluster(local_problem, insertion_candidate)
        self.assertIsNotNone(cluster)
        swapped_candidates = try_local_matched_cu_assignment_swap(
            local_problem,
            cluster,
            insertion_candidate,
        )
        self.assertTrue(swapped_candidates)
        _, report = promote_repaired_local_candidate(local_problem, swapped_candidates[0])
        self.assertTrue(report.passed)
        self.assertEqual(swapped_candidates[0].required_insertions_by_species, {"Cu": 1})

    def test_reaction_summary_written(self) -> None:
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "summary initial",
        )
        final = make_structure(
            ["A", "A", "B"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "summary final",
        )
        result = run_reaction_mode(initial, final, ReactionConfig(reservoirs={"A": "source"}))
        outdir = ROOT / "test_reaction_summary_run"
        write_reaction_summary(result.summary, outdir)
        write_reaction_plans_json(result.plans, outdir)
        export_reaction_states(result.plans, outdir)
        export_fixed_segments_as_neb(result.fixed_segments, outdir)
        summary_payload = json.loads((outdir / "reaction_summary.json").read_text())
        plans_payload = json.loads((outdir / "reports" / "reaction_plans.json").read_text())
        quality_payload = json.loads((outdir / "reports" / "closure_quality.json").read_text()) if (outdir / "reports" / "closure_quality.json").exists() else None
        self.assertEqual(summary_payload["reservoir_delta"], {"A": 1})
        self.assertEqual(summary_payload["working_reservoir_delta"], {"A": 1})
        self.assertEqual(summary_payload["matched_core_size"], 2)
        self.assertEqual(summary_payload["balance_basis"], "reduced_formula")
        self.assertTrue(plans_payload["plans"])
        self.assertIsNone(quality_payload)
        self.assertTrue((outdir / "states" / "STATE_000" / "POSCAR").exists())
        self.assertTrue((outdir / "segments" / "SEG_001" / "00" / "POSCAR").exists())

    def test_reaction_cli_writes_summary_and_plans(self) -> None:
        run_dir = ROOT / "test_reaction_cli_run"
        run_dir.mkdir(parents=True, exist_ok=True)
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "cli initial",
        )
        final = make_structure(
            ["A", "A", "B"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "cli final",
        )
        initial_path = run_dir / "initial.vasp"
        final_path = run_dir / "final.vasp"
        write_poscar(initial, initial_path)
        write_poscar(final, final_path)

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pathforge",
                "generate",
                str(initial_path),
                str(final_path),
                "--mode",
                "reaction",
                "--reservoir",
                "A:source",
                "--output",
                str(run_dir),
            ],
            cwd=ROOT,
            check=True,
        )

        self.assertTrue((run_dir / "reaction_summary.json").exists())
        self.assertTrue((run_dir / "reports" / "reaction_plans.json").exists())
        self.assertTrue((run_dir / "reports" / "closure_quality.json").exists())
        self.assertTrue((run_dir / "reports" / "neb_recommendations.json").exists())
        self.assertTrue((run_dir / "states" / "STATE_000" / "POSCAR").exists())
        self.assertTrue((run_dir / "segments" / "SEG_001" / "00" / "POSCAR").exists())
        self.assertTrue((run_dir / "recommended_neb").exists())
        self.assertTrue(any((run_dir / "recommended_neb").iterdir()))
        quality_payload = json.loads((run_dir / "reports" / "closure_quality.json").read_text())
        self.assertGreaterEqual(quality_payload["accepted_fixed_segment_count"], 1)

    def test_real_cusn_local_reaction_regression(self) -> None:
        initial = read_poscar(ROOT / "260303" / "new-cu6sn5_L" / "POSCAR")
        final = read_poscar(ROOT / "260303" / "new-cu3sn" / "POSCAR")
        result = run_reaction_mode(
            initial,
            final,
            ReactionConfig(
                reservoirs={"Cu": "source"},
                max_alignment_candidates=4,
                max_full_insertion_candidates_per_alignment=2,
                images=5,
                top_k_fixed=3,
            ),
        )
        self.assertEqual(result.mode, "reaction")
        self.assertIsNotNone(result.working_pair)
        self.assertEqual(result.working_pair.scope, "local")
        self.assertIsNotNone(result.augmented_state)
        self.assertTrue(bool(result.augmented_state.closure_metrics.get("precheck_passed", False)))
        accepted_segments = [segment for segment in result.fixed_segments if segment.accepted]
        self.assertGreaterEqual(len(accepted_segments), 1)
        self.assertTrue(
            any(
                any(
                    attempt.get("stage") == "matched_assignment_swap" and bool(attempt.get("success", False))
                    for attempt in candidate.repair_metadata.get("residual_overlap_resolution", [])
                )
                for candidate in result.insertion_set_candidates
            )
        )
        self.assertTrue(
            any(segment.repair_provenance.get("repair_kind") == "matched_assignment_swap" for segment in accepted_segments)
        )
        self.assertTrue(any(bool(segment.neb_recommended) for segment in accepted_segments))
        self.assertTrue(any(int(segment.neb_rank or 0) == 1 for segment in accepted_segments))
        self.assertTrue(all("neb_readiness_score" in segment.quality_metrics for segment in accepted_segments))
        self.assertTrue(result.summary["recommended_fixed_segments"])

    def test_cusn_production_preset_matches_scan_stable_region(self) -> None:
        initial = read_poscar(ROOT / "260303" / "new-cu6sn5_L" / "POSCAR")
        final = read_poscar(ROOT / "260303" / "new-cu3sn" / "POSCAR")
        config = ReactionConfig.cu_sn_production()
        self.assertEqual(config.reservoirs, {"Cu": "source"})
        self.assertEqual(config.max_alignment_candidates, 4)
        self.assertEqual(config.max_full_insertion_candidates_per_alignment, 2)
        self.assertEqual(config.local_region_radius, 4.5)
        self.assertEqual(config.local_context_shell_radius, 3.5)
        self.assertEqual(config.images, 5)
        self.assertEqual(config.top_k_fixed, 3)
        self.assertEqual(config.top_neb_recommendations, 3)

        result = run_reaction_mode(initial, final, config)
        self.assertEqual(result.mode, "reaction")
        self.assertIsNotNone(result.working_pair)
        self.assertEqual(result.working_pair.scope, "local")
        self.assertIsNotNone(result.augmented_state)
        self.assertTrue(bool(result.augmented_state.closure_metrics.get("precheck_passed", False)))
        accepted_segments = [segment for segment in result.fixed_segments if segment.accepted]
        self.assertGreaterEqual(len(accepted_segments), 1)
        self.assertTrue(any(int(segment.neb_rank or 0) == 1 for segment in accepted_segments))
        self.assertTrue(any(bool(segment.neb_recommended) for segment in accepted_segments))
        self.assertTrue(all("neb_readiness_score" in segment.quality_metrics for segment in accepted_segments))

    def test_validation_export_produces_complete_directory(self) -> None:
        initial = make_structure(
            ["A", "B"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            "validation initial",
        )
        final = make_structure(
            ["A", "A", "B"],
            [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "validation final",
        )
        result = run_reaction_mode(initial, final, ReactionConfig(reservoirs={"A": "source"}, images=5, top_k_fixed=2))
        outdir = ROOT / "test_validation_export_run"
        export_validation_inputs(result.fixed_segments, outdir)

        validation_dir = outdir / "validation"
        self.assertTrue(validation_dir.exists())
        recommended_segments = [segment for segment in result.fixed_segments if segment.accepted and segment.neb_recommended]
        self.assertTrue(recommended_segments)

        for segment in recommended_segments:
            segment_dir = validation_dir / segment.segment_id
            manifest_path = segment_dir / "validation_manifest.json"
            initial_path = segment_dir / "initial" / "POSCAR"
            final_path = segment_dir / "final" / "POSCAR"
            readme_path = segment_dir / "README.md"
            vasp_dir = segment_dir / "vasp"
            self.assertTrue(manifest_path.exists())
            self.assertTrue(initial_path.exists())
            self.assertTrue(final_path.exists())
            self.assertTrue(readme_path.exists())
            self.assertTrue((vasp_dir / "INCAR.single_point").exists())
            self.assertTrue((vasp_dir / "INCAR.relax").exists())
            self.assertTrue((vasp_dir / "KPOINTS").exists())
            self.assertTrue((vasp_dir / "POTCAR_INSTRUCTIONS.txt").exists())

            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["segment_id"], segment.segment_id)
            self.assertIn("quality_metrics", manifest)
            self.assertIn("suggested_checks", manifest)
            self.assertEqual(manifest["suggested_checks"], ["single_point_energy", "geometry_optimization"])
            self.assertIn(segment.segment_id, readme_path.read_text())

            initial_structure = read_poscar(initial_path)
            final_structure = read_poscar(final_path)
            self.assertEqual(initial_structure.composition, segment.initial.composition)
            self.assertEqual(final_structure.composition, segment.target.composition)


if __name__ == "__main__":
    unittest.main()
