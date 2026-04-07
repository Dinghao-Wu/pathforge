import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from pathforge.mattersim_validate import (
    MatterSimValidationConfig,
    RelaxationResult,
    SinglePointResult,
    validate_recommended_segments,
)
from pathforge.poscar import read_poscar
from pathforge.reaction import ReactionConfig, run_reaction_mode
from pathforge.reaction_export import export_validation_inputs
from pathforge.structure import Structure


ROOT = Path(__file__).resolve().parents[1]


def make_structure(species: list[str], frac_coords: list[list[float]], comment: str) -> Structure:
    return Structure(
        lattice=np.eye(3) * 4.0,
        species=species,
        frac_coords=np.array(frac_coords, dtype=float),
        comment=comment,
    )


class _FakeMatterSimBackend:
    def single_point(self, structure: Structure) -> SinglePointResult:
        energy = float(structure.natoms) * -1.25
        return SinglePointResult(
            energy_ev=energy,
            energy_per_atom_ev=energy / max(structure.natoms, 1),
            max_force_ev_per_a=0.15,
            stress_ev_per_a3=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            metadata={"backend": "fake"},
        )

    def relax(self, structure: Structure, config: MatterSimValidationConfig) -> RelaxationResult:
        delta = np.zeros_like(structure.frac_coords)
        if len(delta):
            delta[:, 0] = 0.002
        relaxed = Structure(
            lattice=structure.lattice.copy(),
            species=list(structure.species),
            frac_coords=np.mod(structure.frac_coords + delta, 1.0),
            comment=f"{structure.comment} (fake relaxed)",
        )
        return RelaxationResult(
            structure=relaxed,
            steps=min(config.relax_steps, 7),
            energy_ev=float(structure.natoms) * -1.30,
            energy_per_atom_ev=-1.30,
            max_force_ev_per_a=0.03,
            rmsd_from_input=0.008,
            max_displacement=0.008,
            metadata={"backend": "fake"},
        )


class MatterSimValidationTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(ROOT / "test_mattersim_validation_run", ignore_errors=True)

    def _prepare_validation_root(self) -> Path:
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
        outdir = ROOT / "test_mattersim_validation_run"
        export_validation_inputs(result.fixed_segments, outdir)
        return outdir / "validation"

    def test_validate_recommended_segments_writes_mattersim_artifacts(self) -> None:
        validation_root = self._prepare_validation_root()
        summaries = validate_recommended_segments(
            validation_root,
            MatterSimValidationConfig(top_n=2, relax_steps=12),
            backend=_FakeMatterSimBackend(),
        )
        self.assertGreaterEqual(len(summaries), 1)
        summary_path = validation_root / "mattersim_validation_summary.json"
        self.assertTrue(summary_path.exists())

        for summary in summaries:
            segment_dir = validation_root / summary["segment_id"] / "mattersim"
            self.assertTrue((segment_dir / "initial_single_point.json").exists())
            self.assertTrue((segment_dir / "final_single_point.json").exists())
            self.assertTrue((segment_dir / "mattersim_validation.json").exists())
            self.assertTrue((segment_dir / "initial_relaxed" / "POSCAR").exists())
            self.assertTrue((segment_dir / "final_relaxed" / "POSCAR").exists())
            initial_relaxed = read_poscar(segment_dir / "initial_relaxed" / "POSCAR")
            final_relaxed = read_poscar(segment_dir / "final_relaxed" / "POSCAR")
            self.assertGreaterEqual(initial_relaxed.natoms, 1)
            self.assertGreaterEqual(final_relaxed.natoms, 1)

        payload = json.loads(summary_path.read_text())
        self.assertEqual(payload["validated_segment_count"], len(summaries))

    def test_validate_recommended_segments_respects_top_n_ranking(self) -> None:
        validation_root = self._prepare_validation_root()
        summaries = validate_recommended_segments(
            validation_root,
            MatterSimValidationConfig(top_n=1, relax_steps=8),
            backend=_FakeMatterSimBackend(),
        )
        self.assertEqual(len(summaries), 1)
        validated_segment_id = summaries[0]["segment_id"]
        manifests = {
            path.parent.name: json.loads(path.read_text())
            for path in validation_root.glob("*/validation_manifest.json")
        }
        best_ranked = min(
            (
                (int(payload.get("neb_rank") or 10**9), segment_id)
                for segment_id, payload in manifests.items()
            ),
            key=lambda item: (item[0], item[1]),
        )[1]
        self.assertEqual(validated_segment_id, best_ranked)
