from __future__ import annotations

import numpy as np

from .structure import Structure


def demo_endpoints() -> tuple[Structure, Structure]:
    initial = Structure(
        lattice=np.array(
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.2, 0.0],
                [0.0, 0.0, 4.8],
            ]
        ),
        species=["A", "A", "B", "B"],
        frac_coords=np.array(
            [
                [0.00, 0.00, 0.00],
                [0.50, 0.50, 0.50],
                [0.25, 0.25, 0.25],
                [0.75, 0.75, 0.75],
            ]
        ),
        comment="PathForge demo initial",
    )
    final = Structure(
        lattice=np.array(
            [
                [3.2, 0.1, 0.0],
                [0.0, 3.0, 0.1],
                [0.0, 0.0, 5.0],
            ]
        ),
        species=["A", "A", "B", "B"],
        frac_coords=np.array(
            [
                [0.05, 0.02, 0.02],
                [0.55, 0.48, 0.56],
                [0.30, 0.22, 0.30],
                [0.80, 0.70, 0.78],
            ]
        ),
        comment="PathForge demo final",
    )
    return initial, final
