#!/usr/bin/env python3
"""Extract surface gaussians from a 3D Delaunay triangulation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import Delaunay


def extract_surface_faces(tetrahedra: np.ndarray) -> np.ndarray:
    """Return boundary triangle faces from tetrahedra connectivity."""
    # 4 faces per tetrahedron, each as 3 vertex indices.
    local_faces = np.array(
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        dtype=np.int64,
    )
    faces = tetrahedra[:, local_faces].reshape(-1, 3)
    faces.sort(axis=1)

    unique_faces, counts = np.unique(faces, axis=0, return_counts=True)
    return unique_faces[counts == 1]


def write_surface_mesh_ply(
    xyz: np.ndarray,
    surface_faces: np.ndarray,
    output_path: Path,
) -> None:
    vertex_dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    vertex_data = np.empty(len(xyz), dtype=vertex_dtype)
    vertex_data["x"] = xyz[:, 0]
    vertex_data["y"] = xyz[:, 1]
    vertex_data["z"] = xyz[:, 2]

    face_data = np.empty(len(surface_faces), dtype=[("vertex_indices", "O")])
    face_data["vertex_indices"] = [face.tolist() for face in surface_faces]

    PlyData(
        [PlyElement.describe(vertex_data, "vertex"), PlyElement.describe(face_data, "face")],
        text=False,
    ).write(str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build 3D Delaunay triangulation from gaussians, keep surface triangles, "
            "and export only surface gaussians."
        )
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        nargs="?",
        default=Path("dudley/bonsai.ply"),
        help="Input gaussian PLY file",
    )
    parser.add_argument(
        "--surface-gaussian-output",
        type=Path,
        default=Path("dudley/bonsai_delaunay_surface_gaussians.ply"),
        help="Output PLY containing only surface gaussians",
    )
    parser.add_argument(
        "--surface-mesh-output",
        type=Path,
        default=Path("dudley/bonsai_delaunay_surface_triangles.ply"),
        help="Output PLY mesh containing only surface Delaunay triangles",
    )
    args = parser.parse_args()

    input_ply = args.input_ply.resolve()
    surface_gaussian_output = args.surface_gaussian_output.resolve()
    surface_mesh_output = args.surface_mesh_output.resolve()

    ply = PlyData.read(str(input_ply))
    vertices = ply["vertex"].data
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=-1).astype(
        np.float64,
        copy=False,
    )

    triangulation = Delaunay(xyz)
    surface_faces = extract_surface_faces(triangulation.simplices)
    surface_vertex_indices = np.unique(surface_faces.reshape(-1))

    surface_vertices = vertices[surface_vertex_indices]
    PlyData([PlyElement.describe(surface_vertices, "vertex")], text=False).write(
        str(surface_gaussian_output)
    )

    write_surface_mesh_ply(xyz, surface_faces, surface_mesh_output)

    print(f"Input: {input_ply}")
    print(f"Total gaussians: {len(vertices)}")
    print(f"Tetrahedra in Delaunay triangulation: {len(triangulation.simplices)}")
    print(f"Surface triangles: {len(surface_faces)}")
    print(
        f"Surface gaussian points: {len(surface_vertex_indices)} "
        f"({100.0 * len(surface_vertex_indices) / len(vertices):.2f}%)"
    )
    print(f"Surface triangles visualization PLY: {surface_mesh_output}")
    print(f"Surface gaussians PLY: {surface_gaussian_output}")


if __name__ == "__main__":
    main()
