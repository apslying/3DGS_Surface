#!/usr/bin/env python3
"""Visualize Euclidean or anisotropic alpha-shapes from 3DGS PLY files."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from plyfile import PlyData, PlyElement


CACHE_VERSION = 1


@dataclass(frozen=True)
class AlphaComplexCache:
    point_hash: str
    point_count: int
    triangles: np.ndarray
    triangle_alpha_sq: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_alpha_sq: np.ndarray


@dataclass(frozen=True)
class GaussianPlyData:
    xyz: np.ndarray
    metrics: np.ndarray | None


@dataclass(frozen=True)
class AnisotropicTriangulationCache:
    point_hash: str
    metric_hash: str
    vertices: np.ndarray
    triangles: np.ndarray
    triangle_alpha_sq: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_alpha_sq: np.ndarray


def load_xyz_from_ply(path: Path) -> np.ndarray:
    ply = PlyData.read(str(path))
    vertices = ply["vertex"].data
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=-1).astype(
        np.float64,
        copy=False,
    )


def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    quat = quat.astype(np.float64, copy=True)
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Found a zero-length Gaussian rotation quaternion.")
    quat /= norms

    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    rot = np.empty((len(quat), 3, 3), dtype=np.float64)
    rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[:, 0, 1] = 2.0 * (x * y - z * w)
    rot[:, 0, 2] = 2.0 * (x * z + y * w)
    rot[:, 1, 0] = 2.0 * (x * y + z * w)
    rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[:, 1, 2] = 2.0 * (y * z - x * w)
    rot[:, 2, 0] = 2.0 * (x * z - y * w)
    rot[:, 2, 1] = 2.0 * (y * z + x * w)
    rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rot


def load_gaussian_ply_data(
    path: Path,
    metric_min_length: float | None,
    metric_max_length: float | None,
    gaussian_scale_multiplier: float,
) -> GaussianPlyData:
    ply = PlyData.read(str(path))
    vertices = ply["vertex"].data
    names = set(vertices.dtype.names or ())
    xyz = np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=-1).astype(
        np.float64,
        copy=False,
    )
    required = {f"scale_{i}" for i in range(3)} | {f"rot_{i}" for i in range(4)}
    if not required.issubset(names):
        return GaussianPlyData(xyz=xyz, metrics=None)

    scales = np.stack([vertices[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64)
    axes = np.exp(scales) * gaussian_scale_multiplier
    if metric_min_length is not None:
        axes = np.maximum(axes, metric_min_length)
    if metric_max_length is not None:
        axes = np.minimum(axes, metric_max_length)
    if np.any(axes <= 0):
        raise ValueError("Gaussian metric axes must be positive.")

    quat = np.stack([vertices[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    rot = quaternion_to_rotation_matrix(quat)
    inv_axis_sq = 1.0 / np.square(axes)
    metrics = rot @ (inv_axis_sq[:, :, None] * np.swapaxes(rot, 1, 2))
    return GaussianPlyData(xyz=xyz, metrics=metrics)


def hash_points(xyz: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(xyz, dtype=np.float64)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("ascii"))
    h.update(contiguous.view(np.uint8))
    return h.hexdigest()


def hash_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(contiguous.shape).encode("ascii"))
    h.update(str(contiguous.dtype).encode("ascii"))
    h.update(contiguous.view(np.uint8))
    return h.hexdigest()


def default_cache_path(input_ply: Path) -> Path:
    return input_ply.with_name(f"{input_ply.stem}_gudhi_alpha_complex.npz")


def default_anisotropic_cache_path(input_ply: Path) -> Path:
    return input_ply.with_name(f"{input_ply.stem}_gmsh_anisotropic_delaunay.npz")


def import_gudhi():
    try:
        import gudhi
    except ImportError as exc:
        raise SystemExit(
            "This script needs GUDHI to build the alpha-complex cache.\n"
            "Install it with: pip install gudhi\n"
            "If a cache already exists, make sure --cache points to it."
        ) from exc
    return gudhi


def import_gmsh():
    try:
        import gmsh
    except ImportError as exc:
        raise SystemExit(
            "This script needs Gmsh for --mode anisotropic.\n"
            "Install it with: pip install gmsh"
        ) from exc
    return gmsh


def load_cache(cache_path: Path, point_hash: str, point_count: int) -> AlphaComplexCache | None:
    if not cache_path.exists():
        return None

    with np.load(cache_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta.get("version") != CACHE_VERSION:
            return None
        if meta.get("point_hash") != point_hash or meta.get("point_count") != point_count:
            return None

        return AlphaComplexCache(
            point_hash=meta["point_hash"],
            point_count=int(meta["point_count"]),
            triangles=data["triangles"].astype(np.int32, copy=False),
            triangle_alpha_sq=data["triangle_alpha_sq"].astype(np.float64, copy=False),
            tetrahedra=data["tetrahedra"].astype(np.int32, copy=False),
            tetrahedron_alpha_sq=data["tetrahedron_alpha_sq"].astype(np.float64, copy=False),
        )


def save_cache(cache_path: Path, cache: AlphaComplexCache, source_path: Path) -> None:
    metadata = {
        "version": CACHE_VERSION,
        "source_path": str(source_path),
        "point_hash": cache.point_hash,
        "point_count": cache.point_count,
        "note": (
            "Generated from gudhi.AlphaComplex(points=xyz).create_simplex_tree(). "
            "Filtration values are squared alpha radii."
        ),
    }
    np.savez_compressed(
        cache_path,
        metadata=json.dumps(metadata),
        triangles=cache.triangles,
        triangle_alpha_sq=cache.triangle_alpha_sq,
        tetrahedra=cache.tetrahedra,
        tetrahedron_alpha_sq=cache.tetrahedron_alpha_sq,
    )


def load_anisotropic_cache(
    cache_path: Path,
    point_hash: str,
    metric_hash: str,
) -> AnisotropicTriangulationCache | None:
    if not cache_path.exists():
        return None

    with np.load(cache_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta.get("version") != CACHE_VERSION:
            return None
        if meta.get("backend") != "gmsh-anisotropic":
            return None
        if meta.get("point_hash") != point_hash or meta.get("metric_hash") != metric_hash:
            return None

        return AnisotropicTriangulationCache(
            point_hash=meta["point_hash"],
            metric_hash=meta["metric_hash"],
            vertices=data["vertices"].astype(np.float64, copy=False),
            triangles=data["triangles"].astype(np.int32, copy=False),
            triangle_alpha_sq=data["triangle_alpha_sq"].astype(np.float64, copy=False),
            tetrahedra=data["tetrahedra"].astype(np.int32, copy=False),
            tetrahedron_alpha_sq=data["tetrahedron_alpha_sq"].astype(np.float64, copy=False),
        )


def save_anisotropic_cache(
    cache_path: Path,
    cache: AnisotropicTriangulationCache,
    source_path: Path,
    settings: dict[str, float | int | str | None],
) -> None:
    metadata = {
        "version": CACHE_VERSION,
        "backend": "gmsh-anisotropic",
        "source_path": str(source_path),
        "point_hash": cache.point_hash,
        "metric_hash": cache.metric_hash,
        "settings": settings,
        "note": (
            "Generated with Gmsh from a 3DGS covariance-derived metric field. "
            "Filtration values are anisotropic squared circumradii."
        ),
    }
    np.savez_compressed(
        cache_path,
        metadata=json.dumps(metadata),
        vertices=cache.vertices,
        triangles=cache.triangles,
        triangle_alpha_sq=cache.triangle_alpha_sq,
        tetrahedra=cache.tetrahedra,
        tetrahedron_alpha_sq=cache.tetrahedron_alpha_sq,
    )


def build_alpha_complex_cache(xyz: np.ndarray, point_hash: str) -> AlphaComplexCache:
    gudhi = import_gudhi()
    alpha_complex = gudhi.AlphaComplex(points=xyz)
    simplex_tree = alpha_complex.create_simplex_tree()

    triangles: list[list[int]] = []
    triangle_alpha_sq: list[float] = []
    tetrahedra: list[list[int]] = []
    tetrahedron_alpha_sq: list[float] = []

    for simplex, filtration in simplex_tree.get_filtration():
        simplex = sorted(simplex)
        if len(simplex) == 3:
            triangles.append(simplex)
            triangle_alpha_sq.append(float(filtration))
        elif len(simplex) == 4:
            tetrahedra.append(simplex)
            tetrahedron_alpha_sq.append(float(filtration))

    return AlphaComplexCache(
        point_hash=point_hash,
        point_count=len(xyz),
        triangles=np.asarray(triangles, dtype=np.int32).reshape(-1, 3),
        triangle_alpha_sq=np.asarray(triangle_alpha_sq, dtype=np.float64),
        tetrahedra=np.asarray(tetrahedra, dtype=np.int32).reshape(-1, 4),
        tetrahedron_alpha_sq=np.asarray(tetrahedron_alpha_sq, dtype=np.float64),
    )


def load_or_build_cache(
    xyz: np.ndarray,
    input_ply: Path,
    cache_path: Path,
    rebuild: bool,
) -> tuple[AlphaComplexCache, bool]:
    point_hash = hash_points(xyz)
    if not rebuild:
        cache = load_cache(cache_path, point_hash, len(xyz))
        if cache is not None:
            return cache, True

    cache = build_alpha_complex_cache(xyz, point_hash)
    save_cache(cache_path, cache, input_ply)
    return cache, False


def estimate_alpha_radius(xyz: np.ndarray, percentile: float, scale: float) -> float:
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        bbox_diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
        return scale * bbox_diag / max(len(xyz) ** (1.0 / 3.0), 1.0)

    distances, _ = cKDTree(xyz).query(xyz, k=2)
    nn_distances = distances[:, 1]
    positive = nn_distances[np.isfinite(nn_distances) & (nn_distances > 0)]
    if positive.size == 0:
        raise ValueError("Could not estimate point spacing; provide --alpha explicitly.")
    return float(np.percentile(positive, percentile) * scale)


def estimate_spacing(xyz: np.ndarray, percentile: float) -> float:
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise SystemExit("SciPy is required for automatic spacing estimates.") from exc

    distances, _ = cKDTree(xyz).query(xyz, k=2)
    positive = distances[:, 1]
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if positive.size == 0:
        raise ValueError("Could not estimate point spacing.")
    return float(np.percentile(positive, percentile))


def simplex_circumradius_sq(points: np.ndarray) -> float:
    base = points[0]
    basis = (points[1:] - base).T
    gram = basis.T @ basis
    rhs = 0.5 * np.diag(gram)
    try:
        coeff = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.pinv(gram) @ rhs
    center_delta = basis @ coeff
    return float(center_delta @ center_delta)


def metric_circumradius_sq(vertices: np.ndarray, metrics: np.ndarray, simplex: np.ndarray) -> float:
    metric = np.mean(metrics[simplex], axis=0)
    metric = 0.5 * (metric + metric.T)
    try:
        chol = np.linalg.cholesky(metric)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(metric)
        eigvals = np.maximum(eigvals, 1e-12)
        chol = eigvecs @ np.diag(np.sqrt(eigvals))
    transformed = vertices[simplex] @ chol
    return simplex_circumradius_sq(transformed)


def metric_circumradii_sq(
    vertices: np.ndarray,
    metrics: np.ndarray,
    simplices: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        [metric_circumradius_sq(vertices, metrics, simplex) for simplex in simplices],
        dtype=np.float64,
    )


def unique_tetrahedron_faces(tetrahedra: np.ndarray) -> np.ndarray:
    faces = tetrahedron_faces(tetrahedra)
    if len(faces) == 0:
        return faces
    return np.unique(faces, axis=0)


def nearest_metrics(query_points: np.ndarray, source_points: np.ndarray, source_metrics: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise SystemExit("SciPy is required to assign Gaussian metrics to Gmsh nodes.") from exc

    _, indices = cKDTree(source_points).query(query_points, k=1)
    return source_metrics[indices]


def gmsh_tensor_point_data(xyz: np.ndarray, metrics: np.ndarray) -> list[float]:
    data: list[float] = []
    for point, metric in zip(xyz, metrics):
        data.extend([float(point[0]), float(point[1]), float(point[2])])
        data.extend(float(v) for v in metric.reshape(-1))
    return data


def build_gmsh_anisotropic_tetrahedra(
    xyz: np.ndarray,
    metrics: np.ndarray,
    mesh_size_min: float,
    mesh_size_max: float,
    box_padding: float,
    aniso_max: float,
    smooth_ratio: float,
    algorithm3d: int,
    use_background_metric: bool,
) -> tuple[np.ndarray, np.ndarray]:
    gmsh = import_gmsh()
    gmsh.initialize(["gmsh", "-nopopup"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("anisotropic_gaussian_delaunay")

        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        span = maxs - mins
        pad = max(float(box_padding) * float(span.max()), mesh_size_max)
        box_min = mins - pad
        box_size = span + 2.0 * pad
        volume_tag = gmsh.model.occ.addBox(
            float(box_min[0]),
            float(box_min[1]),
            float(box_min[2]),
            float(box_size[0]),
            float(box_size[1]),
            float(box_size[2]),
        )

        point_tags = [
            gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2]), mesh_size_min)
            for p in xyz
        ]
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.embed(0, point_tags, 3, volume_tag)

        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_max)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.AnisoMax", aniso_max)
        gmsh.option.setNumber("Mesh.SmoothRatio", smooth_ratio)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm3d)

        if use_background_metric:
            view_tag = gmsh.view.add("3DGS covariance metric")
            gmsh.view.addListData(view_tag, "TP", len(xyz), gmsh_tensor_point_data(xyz, metrics))
            bg_field = gmsh.model.mesh.field.add("PostView")
            gmsh.model.mesh.field.setNumber(bg_field, "ViewIndex", 0)
            gmsh.model.mesh.field.setAsBackgroundMesh(bg_field)

        gmsh.model.mesh.generate(3)

        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        node_tags = np.asarray(node_tags, dtype=np.int64)
        vertices = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        tag_to_index = {int(tag): i for i, tag in enumerate(node_tags)}

        element_types, _, element_node_tags = gmsh.model.mesh.getElements(3)
        tetrahedra_parts = []
        for element_type, flat_tags in zip(element_types, element_node_tags):
            if int(element_type) != 4:
                continue
            flat_tags = np.asarray(flat_tags, dtype=np.int64).reshape(-1, 4)
            tetrahedra_parts.append(
                np.asarray([[tag_to_index[int(tag)] for tag in tet] for tet in flat_tags], dtype=np.int32)
            )
        if not tetrahedra_parts:
            raise RuntimeError("Gmsh did not produce any linear tetrahedra.")
        tetrahedra = np.concatenate(tetrahedra_parts, axis=0)
        tetrahedra.sort(axis=1)
        return vertices, tetrahedra
    finally:
        gmsh.finalize()


def build_anisotropic_triangulation_cache(
    xyz: np.ndarray,
    metrics: np.ndarray,
    point_hash: str,
    metric_hash: str,
    args: argparse.Namespace,
) -> AnisotropicTriangulationCache:
    vertices, tetrahedra = build_gmsh_anisotropic_tetrahedra(
        xyz=xyz,
        metrics=metrics,
        mesh_size_min=args.gmsh_mesh_size_min,
        mesh_size_max=args.gmsh_mesh_size_max,
        box_padding=args.gmsh_box_padding,
        aniso_max=args.gmsh_aniso_max,
        smooth_ratio=args.gmsh_smooth_ratio,
        algorithm3d=args.gmsh_algorithm3d,
        use_background_metric=not args.no_gmsh_background_metric,
    )
    vertex_metrics = nearest_metrics(vertices, xyz, metrics)
    triangles = unique_tetrahedron_faces(tetrahedra)
    return AnisotropicTriangulationCache(
        point_hash=point_hash,
        metric_hash=metric_hash,
        vertices=vertices,
        triangles=triangles,
        triangle_alpha_sq=metric_circumradii_sq(vertices, vertex_metrics, triangles),
        tetrahedra=tetrahedra,
        tetrahedron_alpha_sq=metric_circumradii_sq(vertices, vertex_metrics, tetrahedra),
    )


def load_or_build_anisotropic_cache(
    xyz: np.ndarray,
    metrics: np.ndarray,
    input_ply: Path,
    cache_path: Path,
    rebuild: bool,
    args: argparse.Namespace,
) -> tuple[AnisotropicTriangulationCache, bool]:
    point_hash = hash_points(xyz)
    metric_hash = hash_array(metrics)
    if not rebuild:
        cache = load_anisotropic_cache(cache_path, point_hash, metric_hash)
        if cache is not None:
            return cache, True

    cache = build_anisotropic_triangulation_cache(xyz, metrics, point_hash, metric_hash, args)
    settings = {
        "gmsh_mesh_size_min": args.gmsh_mesh_size_min,
        "gmsh_mesh_size_max": args.gmsh_mesh_size_max,
        "gmsh_box_padding": args.gmsh_box_padding,
        "gmsh_aniso_max": args.gmsh_aniso_max,
        "gmsh_smooth_ratio": args.gmsh_smooth_ratio,
        "gmsh_algorithm3d": args.gmsh_algorithm3d,
        "gmsh_background_metric": not args.no_gmsh_background_metric,
    }
    save_anisotropic_cache(cache_path, cache, input_ply, settings)
    return cache, False


def row_keys(rows: np.ndarray) -> np.ndarray:
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).reshape(-1)


def tetrahedron_faces(tetrahedra: np.ndarray) -> np.ndarray:
    if len(tetrahedra) == 0:
        return np.empty((0, 3), dtype=np.int32)

    faces = np.concatenate(
        [
            tetrahedra[:, [0, 1, 2]],
            tetrahedra[:, [0, 1, 3]],
            tetrahedra[:, [0, 2, 3]],
            tetrahedra[:, [1, 2, 3]],
        ],
        axis=0,
    )
    faces.sort(axis=1)
    return faces


def alpha_surface_faces(cache: AlphaComplexCache, alpha_sq: float) -> np.ndarray:
    triangle_mask = cache.triangle_alpha_sq <= alpha_sq
    included_triangles = cache.triangles[triangle_mask]
    if len(included_triangles) == 0:
        return included_triangles

    tetra_mask = cache.tetrahedron_alpha_sq <= alpha_sq
    faces_from_tetrahedra = tetrahedron_faces(cache.tetrahedra[tetra_mask])
    if len(faces_from_tetrahedra) == 0:
        return included_triangles

    unique_faces, counts = np.unique(faces_from_tetrahedra, axis=0, return_counts=True)
    interior_faces = unique_faces[counts >= 2]
    if len(interior_faces) == 0:
        return included_triangles

    boundary_mask = ~np.isin(row_keys(included_triangles), row_keys(interior_faces))
    return included_triangles[boundary_mask]


def visualize_mesh(
    xyz: np.ndarray,
    faces: np.ndarray,
    output_path: Path,
    dpi: int,
    alpha_radius: float,
    elev: float,
    azim: float,
) -> None:
    if faces.size == 0:
        raise RuntimeError("Alpha-shape has no surface triangles; try a larger --alpha.")

    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection="3d")

    coll = Poly3DCollection(
        xyz[faces],
        linewidths=0.05,
        alpha=0.92,
        facecolor=(0.72, 0.82, 0.88),
        edgecolor=(0.35, 0.42, 0.48),
    )
    ax.add_collection3d(coll)

    ctr = xyz.mean(axis=0)
    span = (xyz.max(axis=0) - xyz.min(axis=0)).max()
    half = 0.55 * span
    ax.set_xlim(ctr[0] - half, ctr[0] + half)
    ax.set_ylim(ctr[1] - half, ctr[1] + half)
    ax.set_zlim(ctr[2] - half, ctr[2] + half)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"Alpha-shape alpha={alpha_radius:.5g} ({len(faces)} triangles)")
    plt.tight_layout()
    fig.savefig(str(output_path), dpi=dpi)
    plt.close(fig)


def write_mesh_ply(xyz: np.ndarray, faces: np.ndarray, output_path: Path) -> None:
    vertex_data = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertex_data["x"] = xyz[:, 0]
    vertex_data["y"] = xyz[:, 1]
    vertex_data["z"] = xyz[:, 2]

    face_data = np.empty(len(faces), dtype=[("vertex_indices", "i4", (3,))])
    face_data["vertex_indices"] = faces

    PlyData(
        [
            PlyElement.describe(vertex_data, "vertex"),
            PlyElement.describe(face_data, "face"),
        ],
        text=False,
    ).write(str(output_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build or reuse a cached alpha triangulation from PLY vertices, "
            "filter it by alpha, and save a 3D alpha-shape visualization. "
            "Use --mode anisotropic for 3DGS covariance ellipsoids."
        ),
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        help="Input PLY path (vertex element must contain x, y, z).",
    )
    parser.add_argument(
        "--mode",
        choices=("anisotropic", "euclidean"),
        default="anisotropic",
        help=(
            "anisotropic: Gmsh tetrahedral mesh with 3DGS covariance metric. "
            "euclidean: GUDHI AlphaComplex over xyz points."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (.png). Default: <input_stem>_alphashape.png",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Cache path. Default depends on --mode.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Recompute the triangulation cache even if a matching cache exists.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=(
            "Alpha radius. In anisotropic mode this is in local ellipsoid-metric units; "
            "in euclidean mode this is in coordinate units. Default: 1.0 for anisotropic, "
            "estimated from nearest-neighbor spacing for euclidean."
        ),
    )
    parser.add_argument(
        "--alpha-square",
        type=float,
        default=None,
        help="Raw squared-alpha filtration threshold. Overrides --alpha.",
    )
    parser.add_argument(
        "--inverse-alpha",
        type=float,
        default=None,
        help="Compatibility with alphashape-style alpha; uses radius 1 / value.",
    )
    parser.add_argument(
        "--spacing-percentile",
        type=float,
        default=95.0,
        help="Nearest-neighbor distance percentile used when alpha is automatic.",
    )
    parser.add_argument(
        "--alpha-scale",
        type=float,
        default=1.1,
        help="Scale applied to automatic nearest-neighbor spacing.",
    )
    parser.add_argument(
        "--mesh-output",
        type=Path,
        default=None,
        help="Optional PLY path for the filtered alpha-shape surface mesh.",
    )
    parser.add_argument(
        "--metric-min-length",
        type=float,
        default=None,
        help=(
            "Clamp Gaussian ellipsoid axes below this coordinate length. "
            "Default in anisotropic mode: 0.5 * p50 nearest-neighbor spacing."
        ),
    )
    parser.add_argument(
        "--metric-max-length",
        type=float,
        default=None,
        help=(
            "Clamp Gaussian ellipsoid axes above this coordinate length. "
            "Default in anisotropic mode: 4 * p95 nearest-neighbor spacing."
        ),
    )
    parser.add_argument(
        "--gaussian-scale-multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to exp(scale_*) before building metric tensors.",
    )
    parser.add_argument(
        "--gmsh-mesh-size-min",
        type=float,
        default=None,
        help="Gmsh Mesh.MeshSizeMin. Default: p95 nearest-neighbor spacing.",
    )
    parser.add_argument(
        "--gmsh-mesh-size-max",
        type=float,
        default=None,
        help="Gmsh Mesh.MeshSizeMax. Default: metric-max-length.",
    )
    parser.add_argument(
        "--gmsh-box-padding",
        type=float,
        default=0.05,
        help="Padding fraction of bbox span for the temporary Gmsh volume.",
    )
    parser.add_argument(
        "--gmsh-aniso-max",
        type=float,
        default=1000.0,
        help="Gmsh Mesh.AnisoMax.",
    )
    parser.add_argument(
        "--gmsh-smooth-ratio",
        type=float,
        default=3.0,
        help="Gmsh Mesh.SmoothRatio.",
    )
    parser.add_argument(
        "--gmsh-algorithm3d",
        type=int,
        default=1,
        help=(
            "Gmsh Mesh.Algorithm3D. Default 1 uses Gmsh's 3D Delaunay path. "
            "7 requests MMG3D anisotropic remeshing, which can be much heavier."
        ),
    )
    parser.add_argument(
        "--no-gmsh-background-metric",
        action="store_true",
        help=(
            "Embed Gaussian means in a Gmsh tetrahedral mesh but skip the tensor background field. "
            "Anisotropic alpha filtering is still computed from covariance metrics."
        ),
    )
    parser.add_argument("--dpi", type=int, default=150, help="Figure DPI for raster output.")
    parser.add_argument("--elev", type=float, default=22.0, help="Matplotlib 3D elevation.")
    parser.add_argument("--azim", type=float, default=-60.0, help="Matplotlib 3D azimuth.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_ply = args.input_ply.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else input_ply.with_name(f"{input_ply.stem}_alphashape.png")
    )
    if args.mode == "anisotropic":
        base_xyz = load_xyz_from_ply(input_ply)
        p50_spacing = estimate_spacing(base_xyz, 50.0)
        p95_spacing = estimate_spacing(base_xyz, 95.0)
        if args.metric_min_length is None:
            args.metric_min_length = 0.5 * p50_spacing
        if args.metric_max_length is None:
            args.metric_max_length = 4.0 * p95_spacing
        if args.gmsh_mesh_size_min is None:
            args.gmsh_mesh_size_min = p95_spacing
        if args.gmsh_mesh_size_max is None:
            args.gmsh_mesh_size_max = args.metric_max_length

    ply_data = load_gaussian_ply_data(
        input_ply,
        metric_min_length=args.metric_min_length,
        metric_max_length=args.metric_max_length,
        gaussian_scale_multiplier=args.gaussian_scale_multiplier,
    )
    xyz = ply_data.xyz
    if len(xyz) < 4:
        print("Fewer than 4 points; alpha-shape is degenerate.", file=sys.stderr)
        sys.exit(1)

    cache_path = (
        args.cache.resolve()
        if args.cache is not None
        else (
            default_anisotropic_cache_path(input_ply)
            if args.mode == "anisotropic"
            else default_cache_path(input_ply)
        ).resolve()
    )

    if args.alpha_square is not None:
        if args.alpha_square <= 0:
            raise ValueError("--alpha-square must be positive.")
        alpha_sq = float(args.alpha_square)
        alpha_radius = float(np.sqrt(alpha_sq))
        alpha_label = f"raw squared alpha={alpha_sq:.6g}"
    elif args.inverse_alpha is not None:
        if args.inverse_alpha <= 0:
            raise ValueError("--inverse-alpha must be positive.")
        alpha_radius = 1.0 / float(args.inverse_alpha)
        alpha_sq = alpha_radius * alpha_radius
        alpha_label = f"inverse-alpha={args.inverse_alpha:.6g}"
    elif args.alpha is not None:
        if args.alpha <= 0:
            raise ValueError("--alpha must be positive.")
        alpha_radius = float(args.alpha)
        alpha_sq = alpha_radius * alpha_radius
        alpha_label = f"alpha={alpha_radius:.6g}"
    elif args.mode == "anisotropic":
        alpha_radius = 1.0
        alpha_sq = 1.0
        alpha_label = "auto anisotropic alpha=1"
    else:
        alpha_radius = estimate_alpha_radius(
            xyz,
            percentile=args.spacing_percentile,
            scale=args.alpha_scale,
        )
        alpha_sq = alpha_radius * alpha_radius
        alpha_label = (
            f"auto alpha={alpha_radius:.6g} "
            f"(p{args.spacing_percentile:g} NN distance * {args.alpha_scale:g})"
        )

    if args.mode == "anisotropic":
        if ply_data.metrics is None:
            raise SystemExit(
                "Anisotropic mode requires 3DGS scale_0..2 and rot_0..3 PLY fields. "
                "Use --mode euclidean for xyz-only PLY files."
            )
        aniso_cache, cache_hit = load_or_build_anisotropic_cache(
            xyz=xyz,
            metrics=ply_data.metrics,
            input_ply=input_ply,
            cache_path=cache_path,
            rebuild=args.rebuild_cache,
            args=args,
        )
        render_vertices = aniso_cache.vertices
        faces = alpha_surface_faces(aniso_cache, alpha_sq)
        cache_counts = (len(aniso_cache.triangles), len(aniso_cache.tetrahedra))
    else:
        cache, cache_hit = load_or_build_cache(
            xyz=xyz,
            input_ply=input_ply,
            cache_path=cache_path,
            rebuild=args.rebuild_cache,
        )
        render_vertices = xyz
        faces = alpha_surface_faces(cache, alpha_sq)
        cache_counts = (len(cache.triangles), len(cache.tetrahedra))

    visualize_mesh(
        xyz=render_vertices,
        faces=faces,
        output_path=output_path,
        dpi=args.dpi,
        alpha_radius=alpha_radius,
        elev=args.elev,
        azim=args.azim,
    )

    if args.mesh_output is not None:
        write_mesh_ply(render_vertices, faces, args.mesh_output.resolve())

    print(f"Input: {input_ply}")
    print(f"Mode: {args.mode}")
    print(f"Cache: {cache_path} ({'hit' if cache_hit else 'rebuilt'})")
    print(f"Alpha: {alpha_label}; threshold alpha^2={alpha_sq:.6g}")
    if args.mode == "anisotropic":
        print(
            "Metric axis clamps: "
            f"min={args.metric_min_length:.6g}, max={args.metric_max_length:.6g}"
        )
        print(
            "Gmsh mesh sizes: "
            f"min={args.gmsh_mesh_size_min:.6g}, max={args.gmsh_mesh_size_max:.6g}"
        )
    print(f"Cached triangles: {cache_counts[0]}")
    print(f"Cached tetrahedra: {cache_counts[1]}")
    print(f"Surface triangles at alpha: {len(faces)}")
    print(f"Wrote visualization: {output_path}")
    if args.mesh_output is not None:
        print(f"Wrote mesh: {args.mesh_output.resolve()}")


if __name__ == "__main__":
    main()
