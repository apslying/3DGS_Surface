from pathlib import Path

import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement


def remove_outliers_from_ply(
    input_path: str | Path,
    output_path: str | Path,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> None:
    """Remove outlier vertices while preserving all original PLY vertex fields."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    plydata = PlyData.read(str(input_path))
    vertices = plydata["vertex"]
    points = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=-1).astype(
        np.float64,
        copy=False,
    )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    _, inlier_indices = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    filtered_vertices = vertices.data[np.asarray(inlier_indices, dtype=np.int64)]

    vertex_el = PlyElement.describe(filtered_vertices, "vertex")
    PlyData([vertex_el]).write(str(output_path))


if __name__ == "__main__":
    remove_outliers_from_ply(
        input_path=Path("dudley/bonsai.ply"),
        output_path=Path("dudley/bonsai_denoised.ply"),
    )
