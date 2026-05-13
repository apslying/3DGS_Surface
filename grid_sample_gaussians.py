#!/usr/bin/env python3
"""Voxel-grid subsample of 3D Gaussian Splatting PLY: one random Gaussian per occupied cell."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def min_bounding_cube(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[float, float, float, float, float, float, float]:
    """Smallest axis-aligned cube (equal side lengths) containing all points.

    The cube is centered on the AABB center; side length is max(span_x, span_y, span_z).

    Returns (xmin, xmax, ymin, ymax, zmin, zmax, cube_edge).
    """
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    zmin, zmax = float(z.min()), float(z.max())
    ex, ey, ez = xmax - xmin, ymax - ymin, zmax - zmin
    cube_edge = max(ex, ey, ez)
    if cube_edge <= 0.0:
        cube_edge = float(np.finfo(np.float64).eps)

    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    cz = 0.5 * (zmin + zmax)
    h = 0.5 * cube_edge
    return cx - h, cx + h, cy - h, cy + h, cz - h, cz + h, cube_edge


def cell_indices(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    cell_extent: float,
    n_per_axis: int,
) -> np.ndarray:
    """Linear cell id in [0, n_per_axis**3)."""
    ix = np.floor((x - x0) / cell_extent).astype(np.int64)
    iy = np.floor((y - y0) / cell_extent).astype(np.int64)
    iz = np.floor((z - z0) / cell_extent).astype(np.int64)
    np.clip(ix, 0, n_per_axis - 1, out=ix)
    np.clip(iy, 0, n_per_axis - 1, out=iy)
    np.clip(iz, 0, n_per_axis - 1, out=iz)
    return ix + n_per_axis * (iy + n_per_axis * iz)


def sample_one_index_per_cell(
    cell_id: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """For each distinct cell_id, pick one row index uniformly at random."""
    n = cell_id.shape[0]
    order = np.argsort(cell_id, kind="mergesort")
    cid_sorted = cell_id[order]
    idx_sorted = np.arange(n, dtype=np.int64)[order]

    change = np.concatenate([[True], cid_sorted[1:] != cid_sorted[:-1]])
    starts = np.flatnonzero(change)
    ends = np.concatenate([starts[1:], np.array([n], dtype=np.int64)])
    counts = ends - starts
    offsets = rng.integers(0, high=counts)
    return idx_sorted[starts + offsets]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Subsample a 3DGS PLY to one random Gaussian per grid cell."
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "bonsai.ply",
        help="Input PLY path (default: bonsai.ply next to this script)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PLY path (default: <input_stem>_grid_sampled.ply)",
    )
    parser.add_argument(
        "--cell-size",
        type=float,
        default=None,
        help="Edge length of each cubic cell (default: cube_edge / 100)",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    args = parser.parse_args()

    input_ply = args.input_ply.resolve()
    out_path = args.output
    if out_path is None:
        out_path = input_ply.with_name(f"{input_ply.stem}_grid_sampled.ply")
    else:
        out_path = out_path.resolve()

    ply = PlyData.read(str(input_ply))
    vertex_el = ply["vertex"]
    data = vertex_el.data
    n_orig = len(data)
    if n_orig == 0:
        raise SystemExit("Input PLY has no vertices.")

    x = np.asarray(data["x"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    z = np.asarray(data["z"], dtype=np.float64)

    xmin, xmax, ymin, ymax, zmin, zmax, cube_edge = min_bounding_cube(x, y, z)
    cell_size = args.cell_size
    if cell_size is None:
        cell_size = cube_edge / 100.0
    if cell_size <= 0.0:
        raise SystemExit("--cell-size must be positive.")

    n_per_axis = max(1, int(np.ceil(cube_edge / cell_size)))
    cell_extent = cube_edge / n_per_axis
    total_cells = n_per_axis**3

    cell_id = cell_indices(x, y, z, xmin, ymin, zmin, cell_extent, n_per_axis)
    rng = np.random.default_rng(args.seed)
    picked = sample_one_index_per_cell(cell_id, rng)
    sampled_data = data[picked]
    n_sampled = len(sampled_data)

    occupied = len(np.unique(cell_id))
    empty_cells = total_cells - occupied
    avg_per_cell = n_orig / total_cells

    elem = PlyElement.describe(sampled_data, "vertex")
    PlyData([elem], text=False).write(str(out_path))

    print(f"Input:  {input_ply}")
    print(f"Output: {out_path}")
    print(f"Bounding cube edge length: {cube_edge:.6g}")
    print(f"Cube bounds x:[{xmin:.6g}, {xmax:.6g}] y:[{ymin:.6g}, {ymax:.6g}] z:[{zmin:.6g}, {zmax:.6g}]")
    print(f"Requested cell size: {cell_size:.6g}")
    print(f"Cells per axis: {n_per_axis} (cell extent along each axis: {cell_extent:.6g})")
    print(f"Total cells: {total_cells}")
    print(f"Original Gaussians: {n_orig}")
    print(f"Sampled Gaussians: {n_sampled}")
    print(f"Average Gaussians per cell (incl. empty): {avg_per_cell:.6g}")
    print(f"Cells with >=1 Gaussian: {occupied}")
    print(f"Cells with 0 Gaussians: {empty_cells}")


if __name__ == "__main__":
    main()
