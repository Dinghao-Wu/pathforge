import imghdr
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from pathforge.cif_reader import read_cif
from pathforge.lattice import analyze_lattice_compatibility, ensure_compatible_atom_counts
from pathforge.mapping import find_atom_mappings
from pathforge.pathway import apply_repulsive_relaxation, compute_path_metrics, generate_direct_path_candidates
from pathforge.scoring import rank_candidates
from pathforge.structure import Structure


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


class PathForgeSmokeTest(unittest.TestCase):
    def tearDown(self) -> None:
        for name in ["test_demo_run", "test_demo_inputs", "test_generated_run", "test_cif_run", "test_config_run"]:
            shutil.rmtree(ROOT / name, ignore_errors=True)
        bogus = ROOT / "tests" / "fixtures" / "bogus.txt"
        if bogus.exists():
            bogus.unlink()

    def test_demo_command_generates_summary(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "pathforge", "demo", "--output", "test_demo_run"],
            cwd=ROOT,
            check=True,
        )
        summary = ROOT / "test_demo_run" / "summary.txt"
        self.assertTrue(summary.exists())
        summary_text = summary.read_text()
        self.assertIn("PathForge Run Summary", summary_text)
        self.assertIn("Lattice Compatibility", summary_text)
        self.assertIn("Candidate Mappings", summary_text)
        self.assertIn("Recommended:", summary_text)
        self.assertTrue((ROOT / "test_demo_run" / "candidate_paths" / "mapping_001" / "00" / "POSCAR").exists())
        metrics = ROOT / "test_demo_run" / "candidate_paths" / "mapping_001" / "metrics.json"
        self.assertTrue(metrics.exists())
        rankings = ROOT / "test_demo_run" / "reports" / "path_rankings.json"
        self.assertTrue(rankings.exists())
        self.assertTrue((ROOT / "test_demo_run" / "summary.html").exists())
        self.assertEqual(imghdr.what(ROOT / "test_demo_run" / "displacement_vectors.png"), "png")
        self.assertEqual(imghdr.what(ROOT / "test_demo_run" / "displacement_profile.png"), "png")

    def test_generate_from_written_demo_inputs(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "pathforge", "write-demo", "--output", "test_demo_inputs"],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pathforge",
                "generate",
                "test_demo_inputs/initial.vasp",
                "test_demo_inputs/final.vasp",
                "--top-k",
                "3",
                "--output",
                "test_generated_run",
            ],
            cwd=ROOT,
            check=True,
        )
        self.assertTrue((ROOT / "test_generated_run" / "candidate_paths" / "mapping_001" / "00" / "POSCAR").exists())
        self.assertTrue((ROOT / "test_generated_run" / "candidate_paths" / "mapping_001" / "06" / "POSCAR").exists())
        metrics = json.loads((ROOT / "test_generated_run" / "candidate_paths" / "mapping_001" / "metrics.json").read_text())
        self.assertIsInstance(metrics["total_displacement"], float)
        self.assertIsInstance(metrics["mean_displacement"], float)
        self.assertIn("has_collision", metrics)
        rankings = json.loads((ROOT / "test_generated_run" / "reports" / "path_rankings.json").read_text())
        scores = [entry["score"] for entry in rankings["rankings"]]
        self.assertLessEqual(scores[0], min(scores))

    def test_top_k_mappings_are_distinct_for_shift_degenerate_case(self) -> None:
        initial = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "A", "A", "A"],
            frac_coords=np.array(
                [
                    [0.00, 0.00, 0.00],
                    [0.25, 0.00, 0.00],
                    [0.50, 0.00, 0.00],
                    [0.75, 0.00, 0.00],
                ]
            ),
            comment="degenerate initial",
        )
        final = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "A", "A", "A"],
            frac_coords=np.array(
                [
                    [0.25, 0.00, 0.00],
                    [0.50, 0.00, 0.00],
                    [0.75, 0.00, 0.00],
                    [0.00, 0.00, 0.00],
                ]
            ),
            comment="degenerate final",
        )
        mappings = find_atom_mappings(initial, final, top_k=4)
        self.assertEqual(len(mappings), 4)
        unique = {tuple(mapping.permutation) for mapping in mappings}
        self.assertEqual(len(unique), 4)

    def test_collision_metric_detects_crossing_path(self) -> None:
        initial = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.10, 0.10, 0.00], [0.40, 0.40, 0.00]]),
            comment="collision initial",
        )
        middle = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.25, 0.25, 0.00], [0.25, 0.25, 0.00]]),
            comment="collision middle",
        )
        final = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.40, 0.40, 0.00], [0.10, 0.10, 0.00]]),
            comment="collision final",
        )
        dummy_mapping = type("DummyMapping", (), {"cart_displacements": np.zeros((2, 3))})()
        metrics = compute_path_metrics(initial, final, dummy_mapping, [initial, middle, final])  # type: ignore[arg-type]
        self.assertTrue(metrics["has_collision"])

    def test_repulsive_relaxation_avoids_linear_collision(self) -> None:
        initial = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.10, 0.10, 0.00], [0.40, 0.40, 0.00]]),
            comment="idpp initial",
        )
        middle = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.25, 0.25, 0.00], [0.25, 0.25, 0.00]]),
            comment="idpp middle",
        )
        final = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "B"],
            frac_coords=np.array([[0.40, 0.40, 0.00], [0.10, 0.10, 0.00]]),
            comment="idpp final",
        )
        relaxed = apply_repulsive_relaxation([initial, middle, final])
        dummy_mapping = type("DummyMapping", (), {"cart_displacements": np.zeros((2, 3))})()
        linear_metrics = compute_path_metrics(initial, final, dummy_mapping, [initial, middle, final])  # type: ignore[arg-type]
        relaxed_metrics = compute_path_metrics(initial, final, dummy_mapping, relaxed)  # type: ignore[arg-type]
        self.assertTrue(linear_metrics["has_collision"])
        self.assertFalse(relaxed_metrics["has_collision"])

    def test_candidate_ranking_is_sorted(self) -> None:
        initial = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "A", "A", "A"],
            frac_coords=np.array(
                [
                    [0.00, 0.00, 0.00],
                    [0.25, 0.00, 0.00],
                    [0.50, 0.00, 0.00],
                    [0.75, 0.00, 0.00],
                ]
            ),
            comment="rank initial",
        )
        final = Structure(
            lattice=np.eye(3) * 4.0,
            species=["A", "A", "A", "A"],
            frac_coords=np.array(
                [
                    [0.25, 0.00, 0.00],
                    [0.50, 0.00, 0.00],
                    [0.75, 0.00, 0.00],
                    [0.00, 0.00, 0.00],
                ]
            ),
            comment="rank final",
        )
        candidates, _ = generate_direct_path_candidates(initial, final, images=5, top_k=4)
        ranked = rank_candidates(candidates)
        scores = [float(entry["score"]) for entry in ranked]
        self.assertEqual(scores, sorted(scores))
        self.assertLessEqual(scores[0], min(scores))

    def test_lattice_compatibility_reports_warning_for_large_mismatch(self) -> None:
        initial = Structure(
            lattice=np.diag([4.0, 4.0, 4.0]),
            species=["A"],
            frac_coords=np.array([[0.0, 0.0, 0.0]]),
            comment="lat initial",
        )
        final = Structure(
            lattice=np.diag([4.6, 4.0, 4.0]),
            species=["A"],
            frac_coords=np.array([[0.0, 0.0, 0.0]]),
            comment="lat final",
        )
        compatibility = analyze_lattice_compatibility(initial, final)
        self.assertGreater(compatibility.volume_mismatch_percent, 5.0)
        self.assertIsNotNone(compatibility.warning)

    def test_atom_count_mismatch_has_reaction_error_message(self) -> None:
        initial = Structure(
            lattice=np.eye(3),
            species=["A"],
            frac_coords=np.array([[0.0, 0.0, 0.0]]),
            comment="count initial",
        )
        final = Structure(
            lattice=np.eye(3),
            species=["A", "A"],
            frac_coords=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
            comment="count final",
        )
        with self.assertRaisesRegex(ValueError, "reaction-type transformation"):
            ensure_compatible_atom_counts(initial, final)

    def test_cif_reader_parses_minimal_structure(self) -> None:
        structure = read_cif(FIXTURES / "minimal_structure.cif")
        self.assertEqual(structure.natoms, 2)
        self.assertEqual(structure.formula, "Cu1Sn1")
        self.assertAlmostEqual(structure.volume, 64.0, places=6)

    def test_generate_accepts_cif_input(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pathforge",
                "generate",
                "tests/fixtures/minimal_structure.cif",
                "tests/fixtures/minimal_structure.cif",
                "--output",
                "test_cif_run",
            ],
            cwd=ROOT,
            check=True,
        )
        self.assertTrue((ROOT / "test_cif_run" / "summary.txt").exists())

    def test_config_file_overrides_top_k(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "pathforge", "write-demo", "--output", "test_demo_inputs"],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pathforge",
                "--config",
                "tests/fixtures/test_config.yaml",
                "generate",
                "test_demo_inputs/initial.vasp",
                "test_demo_inputs/final.vasp",
                "--output",
                "test_config_run",
            ],
            cwd=ROOT,
            check=True,
        )
        self.assertTrue((ROOT / "test_config_run" / "candidate_paths" / "mapping_002").exists())

    def test_info_subcommand_prints_structure_summary(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "pathforge", "info", "tests/fixtures/minimal_structure.cif"],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertIn("Formula: Cu1Sn1", result.stdout)
        self.assertIn("Atom count: 2", result.stdout)

    def test_missing_file_error_is_clear(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "pathforge", "info", "tests/fixtures/does_not_exist.cif"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Structure file not found", result.stderr)

    def test_unsupported_format_error_is_clear(self) -> None:
        bogus = ROOT / "tests" / "fixtures" / "bogus.txt"
        bogus.write_text("not a structure\n")
        result = subprocess.run(
            [sys.executable, "-m", "pathforge", "info", "tests/fixtures/bogus.txt"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unsupported structure format", result.stderr)

    def test_atom_count_mismatch_error_is_clear_from_cli(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "pathforge", "write-demo", "--output", "test_demo_inputs"],
            cwd=ROOT,
            check=True,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pathforge",
                "generate",
                "tests/fixtures/minimal_structure.cif",
                "test_demo_inputs/initial.vasp",
                "--output",
                "test_config_run",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reaction-type transformation", result.stderr)


if __name__ == "__main__":
    unittest.main()
