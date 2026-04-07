from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .pathway import CandidatePath
from .structure import Structure


def plot_displacement_vectors(initial: Structure, candidate: CandidatePath, output_dir: str | Path) -> None:
    """Save a 2D quiver plot of atom displacement vectors for one candidate path."""
    output_dir = Path(output_dir)
    coords = initial.cart_coords
    vectors = candidate.mapping.cart_displacements

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coords[:, 0], coords[:, 1], color="#1f77b4", s=30)
    ax.quiver(
        coords[:, 0],
        coords[:, 1],
        vectors[:, 0],
        vectors[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="#d62728",
        width=0.004,
    )
    ax.set_xlabel("x (A)")
    ax.set_ylabel("y (A)")
    ax.set_title(f"Displacement Vectors: {candidate.mapping_id}")
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(output_dir / "displacement_vectors.png", dpi=160)
    plt.close(fig)


def plot_displacement_profile(candidate: CandidatePath, output_dir: str | Path) -> None:
    """Save a per-image maximum-displacement profile for one candidate path."""
    output_dir = Path(output_dir)
    initial = candidate.images[0].cart_coords
    maxima = []
    indices = list(range(len(candidate.images)))
    for image in candidate.images:
        deltas = image.cart_coords - initial
        maxima.append(float(np.max(np.linalg.norm(deltas, axis=1))) if len(deltas) else 0.0)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(indices, maxima, marker="o", color="#2ca02c")
    ax.set_xlabel("Image Index")
    ax.set_ylabel("Max displacement from image 0 (A)")
    ax.set_title(f"Displacement Profile: {candidate.mapping_id}")
    fig.tight_layout()
    fig.savefig(output_dir / "displacement_profile.png", dpi=160)
    plt.close(fig)
