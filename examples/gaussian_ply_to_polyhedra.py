#!/usr/bin/env python3
"""Convert 3DGS Gaussian PLYs to compact Dudley polytope parameters or explicit mesh.

Default mode (`--mode dudley`) stores a shared fixed normal set plus per-Gaussian
half-space offsets, avoiding per-Gaussian vertex/face storage.

For an ellipsoid E = {c + R diag(a) u : ||u|| <= 1}, with unit normal n,
its support value is h(n) = n.c + ||diag(a) R^T n||_2.
The polytope approximation is the intersection of halfspaces n.x <= h(n) over
all fixed normals n.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from plyfile import PlyData, PlyElement


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert each Gaussian in a 3DGS PLY into either a compact Dudley "
            "half-space representation or an explicit polygon mesh."
        )
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        help="Input Gaussian PLY (must contain x/y/z, scale_0..2, rot_0..3)",
    )
    parser.add_argument(
        "--mode",
        choices=("dudley", "mesh"),
        default="dudley",
        help="Output representation mode (default: dudley).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path. Defaults: dudley=> <input_stem>_dudley_polytope.npz, "
            "mesh=> <input_stem>_gaussian_polyhedra.ply"
        ),
    )

    parser.add_argument(
        "--sigma-scale",
        type=float,
        default=2.0,
        help=(
            "Ellipsoid radius multiplier applied to exp(scale_i). "
            "2.0 corresponds to two standard deviations."
        ),
    )
    parser.add_argument(
        "--min-axis",
        type=float,
        default=None,
        help="Optional lower clamp for ellipsoid axis length in world units.",
    )
    parser.add_argument(
        "--max-axis",
        type=float,
        default=None,
        help="Optional upper clamp for ellipsoid axis length in world units.",
    )
    parser.add_argument(
        "--max-gaussians",
        type=int,
        default=None,
        help="Optional cap (first N Gaussians) for quick previews/debugging.",
    )

    # Dudley half-space mode options
    parser.add_argument(
        "--normal-set",
        choices=("dodeca12", "octa6", "fibonacci"),
        default="dodeca12",
        help=(
            "Global fixed normal set for Dudley mode. "
            "dodeca12 uses 12 directions (dual to dodecahedron faces)."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=12,
        help="Number of normals when --normal-set=fibonacci.",
    )
    parser.add_argument(
        "--offset-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="Stored dtype for per-Gaussian offsets in Dudley mode.",
    )
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Write uncompressed .npz in Dudley mode (default is compressed).",
    )

    # Explicit mesh mode options
    parser.add_argument(
        "--format",
        choices=("auto", "ply", "obj"),
        default="auto",
        help="Mesh output format in mesh mode. 'auto' uses output extension.",
    )
    parser.add_argument(
        "--subdivisions",
        type=int,
        default=1,
        help=(
            "Icosphere subdivision level for mesh mode when --max-error is not set. "
            "0=20 faces/gaussian, 1=80 faces/gaussian, 2=320 faces/gaussian."
        ),
    )
    parser.add_argument(
        "--max-error",
        type=float,
        default=None,
        help=(
            "Target max radial approximation error in world units for mesh mode. "
            "If set, the script auto-selects the smallest subdivision level that "
            "meets this target (up to --max-subdivisions)."
        ),
    )
    parser.add_argument(
        "--max-subdivisions",
        type=int,
        default=4,
        help="Max subdivision level considered by --max-error in mesh mode.",
    )
    parser.add_argument(
        "--ascii-ply",
        action="store_true",
        help="Write ASCII PLY in mesh mode (default is binary PLY).",
    )

    return parser.parse_args()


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


def build_icosahedron() -> Tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)

    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    return verts, faces


def fibonacci_normals(k: int) -> np.ndarray:
    if k < 4:
        raise ValueError("k must be >= 4 for a usable fixed normal set.")

    i = np.arange(k, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / k
    theta = math.pi * (3.0 - math.sqrt(5.0)) * i
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    normals = np.stack([x, y, z], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return normals


def get_fixed_normals(normal_set: str, k: int) -> np.ndarray:
    if normal_set == "dodeca12":
        verts, _ = build_icosahedron()
        return verts

    if normal_set == "octa6":
        normals = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        return normals

    if normal_set == "fibonacci":
        return fibonacci_normals(k)

    raise ValueError(f"Unsupported normal set: {normal_set}")


def subdivide_sphere(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vertex_list = [v.copy() for v in vertices]
    midpoint_cache: Dict[Tuple[int, int], int] = {}

    def midpoint_index(i: int, j: int) -> int:
        edge = (i, j) if i < j else (j, i)
        cached = midpoint_cache.get(edge)
        if cached is not None:
            return cached

        m = vertex_list[i] + vertex_list[j]
        norm = np.linalg.norm(m)
        if norm <= 0:
            raise ValueError("Degenerate edge while subdividing icosphere.")
        m /= norm
        idx = len(vertex_list)
        vertex_list.append(m)
        midpoint_cache[edge] = idx
        return idx

    new_faces = []
    for a, b, c in faces:
        ab = midpoint_index(a, b)
        bc = midpoint_index(b, c)
        ca = midpoint_index(c, a)
        new_faces.extend(
            [
                [a, ab, ca],
                [b, bc, ab],
                [c, ca, bc],
                [ab, bc, ca],
            ]
        )

    out_vertices = np.asarray(vertex_list, dtype=np.float64)
    out_faces = np.asarray(new_faces, dtype=np.int32)
    return out_vertices, out_faces


def max_radial_error_unit_sphere(vertices: np.ndarray, faces: np.ndarray) -> float:
    edge_pairs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    dots = np.sum(vertices[edge_pairs[:, 0]] * vertices[edge_pairs[:, 1]], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    max_theta = float(np.arccos(np.min(dots)))
    return 1.0 - math.cos(max_theta * 0.5)


def build_lods(max_subdivisions: int) -> list[Tuple[np.ndarray, np.ndarray, float]]:
    if max_subdivisions < 0:
        raise ValueError("max_subdivisions must be >= 0")

    lods = []
    verts, faces = build_icosahedron()
    for level in range(max_subdivisions + 1):
        err = max_radial_error_unit_sphere(verts, faces)
        lods.append((verts, faces, err))
        if level != max_subdivisions:
            verts, faces = subdivide_sphere(verts, faces)
    return lods


def choose_subdivision(
    lods: list[Tuple[np.ndarray, np.ndarray, float]],
    max_axis: float,
    max_error_world: float,
) -> int:
    if max_error_world <= 0:
        raise ValueError("--max-error must be > 0")
    if max_axis <= 0:
        return 0

    for level, (_, _, err_unit) in enumerate(lods):
        if err_unit * max_axis <= max_error_world:
            return level
    return len(lods) - 1


def load_gaussian_params(
    input_ply: Path,
    max_gaussians: int | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ply = PlyData.read(str(input_ply))
    vertex = ply["vertex"].data
    names = set(vertex.dtype.names or ())

    required = {"x", "y", "z"} | {f"scale_{i}" for i in range(3)} | {f"rot_{i}" for i in range(4)}
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"Input PLY is missing required fields: {missing}")

    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=-1).astype(np.float64)
    scales = np.stack([vertex[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64)
    quats = np.stack([vertex[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)

    if max_gaussians is not None:
        if max_gaussians <= 0:
            raise ValueError("--max-gaussians must be > 0")
        xyz = xyz[:max_gaussians]
        scales = scales[:max_gaussians]
        quats = quats[:max_gaussians]

    return xyz, scales, quats


def apply_axis_scaling(
    log_scales: np.ndarray,
    sigma_scale: float,
    min_axis: float | None,
    max_axis: float | None,
) -> np.ndarray:
    axes = np.exp(log_scales) * float(sigma_scale)
    if min_axis is not None:
        axes = np.maximum(axes, min_axis)
    if max_axis is not None:
        axes = np.minimum(axes, max_axis)
    if np.any(axes <= 0):
        raise ValueError("All Gaussian axes must be positive after scaling/clamping.")
    return axes


def compute_dudley_offsets(
    means: np.ndarray,
    axes: np.ndarray,
    rotations: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    # local_normals[n, k, 3] = R_n^T @ normals[k]
    local_normals = np.einsum("nij,kj->nki", np.swapaxes(rotations, 1, 2), normals)
    radial = np.sqrt(np.sum(np.square(local_normals * axes[:, None, :]), axis=2))
    center_proj = means @ normals.T
    offsets = center_proj + radial
    return offsets


def write_dudley_npz(
    output_path: Path,
    normals: np.ndarray,
    offsets: np.ndarray,
    offset_dtype: str,
    compressed: bool,
    input_ply: Path,
    sigma_scale: float,
    normal_set: str,
) -> None:
    if offset_dtype == "float16":
        offsets_store = offsets.astype(np.float16)
    elif offset_dtype == "float32":
        offsets_store = offsets.astype(np.float32)
    else:
        raise ValueError(f"Unsupported offset dtype: {offset_dtype}")

    normals_store = normals.astype(np.float32)

    payload = dict(
        normals=normals_store,
        offsets=offsets_store,
        representation=np.array(["dudley_halfspace"], dtype="U32"),
        input_ply=np.array([str(input_ply)], dtype="U256"),
        sigma_scale=np.array([sigma_scale], dtype=np.float32),
        normal_set=np.array([normal_set], dtype="U32"),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(str(output_path), **payload)
    else:
        np.savez(str(output_path), **payload)


def build_mesh(
    means: np.ndarray,
    axes: np.ndarray,
    rotations: np.ndarray,
    base_vertices: np.ndarray,
    base_faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n_gauss = means.shape[0]
    n_base_v = base_vertices.shape[0]
    n_base_f = base_faces.shape[0]

    vertices = np.empty((n_gauss * n_base_v, 3), dtype=np.float32)
    faces = np.empty((n_gauss * n_base_f, 3), dtype=np.int32)

    for i in range(n_gauss):
        v0 = i * n_base_v
        f0 = i * n_base_f

        local = base_vertices * axes[i][None, :]
        world = local @ rotations[i].T + means[i][None, :]

        vertices[v0 : v0 + n_base_v] = world.astype(np.float32, copy=False)
        faces[f0 : f0 + n_base_f] = base_faces + v0

    return vertices, faces


def write_mesh_ply(vertices: np.ndarray, faces: np.ndarray, output_path: Path, ascii_ply: bool) -> None:
    vertex_dtype = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertex_data = np.empty(vertices.shape[0], dtype=vertex_dtype)
    vertex_data["x"] = vertices[:, 0]
    vertex_data["y"] = vertices[:, 1]
    vertex_data["z"] = vertices[:, 2]

    face_dtype = np.dtype([("vertex_indices", "i4", (3,))])
    face_data = np.empty(faces.shape[0], dtype=face_dtype)
    face_data["vertex_indices"] = faces

    PlyData(
        [
            PlyElement.describe(vertex_data, "vertex"),
            PlyElement.describe(face_data, "face"),
        ],
        text=ascii_ply,
    ).write(str(output_path))


def write_mesh_obj(vertices: np.ndarray, faces: np.ndarray, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.8g} {v[1]:.8g} {v[2]:.8g}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def infer_mesh_output_format(output_path: Path, format_arg: str) -> str:
    if format_arg != "auto":
        return format_arg
    if output_path.suffix.lower() == ".obj":
        return "obj"
    return "ply"


def run_dudley_mode(
    input_ply: Path,
    output_path: Path,
    means: np.ndarray,
    axes: np.ndarray,
    rotations: np.ndarray,
    args: argparse.Namespace,
) -> None:
    normals = get_fixed_normals(args.normal_set, args.k)
    offsets = compute_dudley_offsets(means, axes, rotations, normals)

    write_dudley_npz(
        output_path=output_path,
        normals=normals,
        offsets=offsets,
        offset_dtype=args.offset_dtype,
        compressed=not args.uncompressed,
        input_ply=input_ply,
        sigma_scale=float(args.sigma_scale),
        normal_set=args.normal_set,
    )

    bytes_per_gauss = offsets.astype(np.float16 if args.offset_dtype == "float16" else np.float32).nbytes / len(means)
    out_size = output_path.stat().st_size
    print(f"Input: {input_ply}")
    print(f"Output: {output_path} (dudley half-space)")
    print(f"Gaussians converted: {len(means)}")
    print(f"Fixed normals (k): {len(normals)} using set '{args.normal_set}'")
    print(f"Stored offsets dtype: {args.offset_dtype}")
    print(f"Approx bytes/gaussian for offsets: {bytes_per_gauss:.3f}")
    print(f"Output file size: {out_size / (1024 * 1024):.3f} MiB")


def run_mesh_mode(
    input_ply: Path,
    output_path: Path,
    means: np.ndarray,
    axes: np.ndarray,
    rotations: np.ndarray,
    args: argparse.Namespace,
) -> None:
    lods = build_lods(max(args.max_subdivisions, args.subdivisions))
    if args.max_error is not None:
        level = choose_subdivision(lods, float(np.max(axes)), float(args.max_error))
    else:
        level = args.subdivisions

    if level < 0 or level >= len(lods):
        raise ValueError(
            f"Requested subdivision level {level} is outside available range [0, {len(lods) - 1}]"
        )

    base_vertices, base_faces, err_unit = lods[level]
    mesh_vertices, mesh_faces = build_mesh(
        means=means,
        axes=axes,
        rotations=rotations,
        base_vertices=base_vertices,
        base_faces=base_faces,
    )

    mesh_format = infer_mesh_output_format(output_path, args.format)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if mesh_format == "ply":
        write_mesh_ply(mesh_vertices, mesh_faces, output_path, ascii_ply=args.ascii_ply)
    elif mesh_format == "obj":
        write_mesh_obj(mesh_vertices, mesh_faces, output_path)
    else:
        raise ValueError(f"Unsupported mesh output format: {mesh_format}")

    approx_err = err_unit * float(np.max(axes))
    print(f"Input: {input_ply}")
    print(f"Output: {output_path} ({mesh_format} mesh)")
    print(f"Gaussians converted: {len(means)}")
    print(
        "Base polyhedron per Gaussian: "
        f"subdiv={level}, vertices={len(base_vertices)}, faces={len(base_faces)}"
    )
    print(f"Estimated max radial error (conservative): {approx_err:.6g} world units")


def main() -> None:
    args = parse_args()

    input_ply = args.input_ply.resolve()
    if not input_ply.exists():
        raise FileNotFoundError(f"Input PLY not found: {input_ply}")

    if args.output is None:
        if args.mode == "dudley":
            output_path = input_ply.with_name(f"{input_ply.stem}_dudley_polytope.npz")
        else:
            output_path = input_ply.with_name(f"{input_ply.stem}_gaussian_polyhedra.ply")
    else:
        output_path = args.output.resolve()

    means, log_scales, quats = load_gaussian_params(input_ply, args.max_gaussians)
    if len(means) == 0:
        raise ValueError("No Gaussians found in input PLY.")

    axes = apply_axis_scaling(
        log_scales=log_scales,
        sigma_scale=float(args.sigma_scale),
        min_axis=args.min_axis,
        max_axis=args.max_axis,
    )
    rotations = quaternion_to_rotation_matrix(quats)

    if args.mode == "dudley":
        run_dudley_mode(
            input_ply=input_ply,
            output_path=output_path,
            means=means,
            axes=axes,
            rotations=rotations,
            args=args,
        )
    elif args.mode == "mesh":
        run_mesh_mode(
            input_ply=input_ply,
            output_path=output_path,
            means=means,
            axes=axes,
            rotations=rotations,
            args=args,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
