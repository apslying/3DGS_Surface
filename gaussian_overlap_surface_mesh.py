#!/usr/bin/env python3
"""Extract an outer triangle mesh from overlapping 3DGS Gaussians.

Method:
1) Convert each Gaussian to an oriented ellipsoid at a chosen sigma radius.
2) Rasterize the union of ellipsoids into a voxel occupancy grid.
3) Fill interior voids (optional) so only the outside shell remains.
4) Run marching cubes and export a triangle mesh PLY.

This naturally ignores interior Gaussians that are fully hidden by outer layers.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy import ndimage
from skimage import measure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Approximate the outer surface formed by overlapping 3DGS Gaussians "
            "and export a triangle mesh PLY."
        )
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        nargs="?",
        default=Path("dudley/bonsai_denoised.ply"),
        help="Input 3DGS PLY with x/y/z, scale_0..2, rot_0..3 (default: dudley/bonsai_denoised.ply)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output mesh PLY (default: <input_stem>_overlap_surface_mesh.ply)",
    )

    parser.add_argument(
        "--iso-sigma",
        type=float,
        default=2.0,
        help="Ellipsoid level-set radius in Gaussian sigma units (default: 2.0)",
    )
    parser.add_argument(
        "--max-error",
        type=float,
        default=None,
        help=(
            "Approximate max geometric error in world units. "
            "Smaller value => denser mesh. If set, this overrides --target-triangles."
        ),
    )
    parser.add_argument(
        "--target-triangles",
        type=int,
        default=200_000,
        help=(
            "Used only when --max-error is not set. Picks voxel size from bbox area "
            "to target a reasonable face budget (default: 200000)."
        ),
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="Directly set voxel size in world units (overrides --max-error and --target-triangles).",
    )
    parser.add_argument(
        "--padding-factor",
        type=float,
        default=1.0,
        help="Extra bbox padding as a multiple of largest ellipsoid radius (default: 1.0)",
    )
    parser.add_argument(
        "--max-voxels",
        type=int,
        default=80_000_000,
        help="Upper bound on occupancy grid cells. Voxel size is increased if needed (default: 80M)",
    )

    parser.add_argument(
        "--min-opacity",
        type=float,
        default=0.0,
        help=(
            "Optional opacity filter in [0,1] using sigmoid(opacity). "
            "Gaussians below this are skipped (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--max-gaussians",
        type=int,
        default=None,
        help="Optional cap on number of Gaussians for quick previews.",
    )

    parser.add_argument(
        "--keep-cavities",
        action="store_true",
        help="Keep enclosed internal cavities. Default fills them so only outer shell remains.",
    )
    parser.add_argument(
        "--largest-component-only",
        action="store_true",
        help="Keep only the largest connected occupancy component before meshing.",
    )
    parser.add_argument(
        "--ascii-ply",
        action="store_true",
        help="Write ASCII PLY (default: binary).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5000,
        help="Print rasterization progress every N Gaussians (default: 5000).",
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


def load_gaussians(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    ply = PlyData.read(str(path))
    vertex = ply["vertex"].data
    names = set(vertex.dtype.names or ())

    required = {"x", "y", "z"} | {f"scale_{i}" for i in range(3)} | {f"rot_{i}" for i in range(4)}
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"Input PLY is missing required fields: {missing}")

    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    log_scales = np.stack([vertex[f"scale_{i}"] for i in range(3)], axis=1).astype(np.float64)
    axes = np.exp(log_scales)
    quats = np.stack([vertex[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
    rot = quaternion_to_rotation_matrix(quats)

    opacity = None
    if "opacity" in names:
        opacity = np.asarray(vertex["opacity"], dtype=np.float64)

    return xyz, axes, rot, opacity


def choose_voxel_size(
    voxel_size_arg: float | None,
    max_error: float | None,
    target_triangles: int,
    bbox_span: np.ndarray,
) -> tuple[float, str]:
    if voxel_size_arg is not None:
        if voxel_size_arg <= 0:
            raise ValueError("--voxel-size must be > 0")
        return float(voxel_size_arg), "explicit --voxel-size"

    if max_error is not None:
        if max_error <= 0:
            raise ValueError("--max-error must be > 0")
        # Conservative grid quantization relation: error <= (sqrt(3)/2) * voxel_size.
        voxel = 2.0 * float(max_error) / math.sqrt(3.0)
        return voxel, "derived from --max-error"

    if target_triangles <= 0:
        raise ValueError("--target-triangles must be > 0")

    sx, sy, sz = bbox_span
    bbox_area = 2.0 * (sx * sy + sy * sz + sz * sx)
    # Heuristic: triangle count scales ~ area / voxel^2.
    voxel = math.sqrt(max(2.0 * bbox_area / float(target_triangles), 1e-12))
    return voxel, "heuristic from --target-triangles"


def enforce_max_voxels(
    voxel_size: float,
    min_corner: np.ndarray,
    max_corner: np.ndarray,
    max_voxels: int,
) -> tuple[float, np.ndarray]:
    if max_voxels <= 0:
        raise ValueError("--max-voxels must be > 0")

    span = max_corner - min_corner
    dims = np.ceil(span / voxel_size).astype(np.int64) + 1
    voxels = int(dims[0] * dims[1] * dims[2])
    if voxels <= max_voxels:
        return voxel_size, dims

    scale = (voxels / float(max_voxels)) ** (1.0 / 3.0)
    new_voxel = voxel_size * scale
    dims = np.ceil(span / new_voxel).astype(np.int64) + 1
    return float(new_voxel), dims


def sigmoid_stable(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    expx = np.exp(x[~pos])
    out[~pos] = expx / (1.0 + expx)
    return out


def largest_component_mask(volume: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(3, 2)
    labels, count = ndimage.label(volume, structure=structure)
    if count <= 1:
        return volume

    hist = np.bincount(labels.ravel())
    hist[0] = 0
    largest = int(np.argmax(hist))
    return labels == largest


def rasterize_union(
    means: np.ndarray,
    axes: np.ndarray,
    rotations: np.ndarray,
    sigma: float,
    origin: np.ndarray,
    voxel_size: float,
    dims: np.ndarray,
    progress_every: int,
) -> np.ndarray:
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    occ = np.zeros((nx, ny, nz), dtype=bool)

    xs_all = (origin[0] + voxel_size * np.arange(nx, dtype=np.float64)).astype(np.float32)
    ys_all = (origin[1] + voxel_size * np.arange(ny, dtype=np.float64)).astype(np.float32)
    zs_all = (origin[2] + voxel_size * np.arange(nz, dtype=np.float64)).astype(np.float32)

    t2 = float(sigma * sigma)
    max_eval_voxels = 4_000_000

    def rasterize_block(
        ix0_block: int,
        ix1_block: int,
        iy0_block: int,
        iy1_block: int,
        iz0_block: int,
        iz1_block: int,
        center: np.ndarray,
        axis: np.ndarray,
        rot: np.ndarray,
    ) -> None:
        xv = xs_all[ix0_block : ix1_block + 1]
        yv = ys_all[iy0_block : iy1_block + 1]
        zv = zs_all[iz0_block : iz1_block + 1]

        dx = xv[:, None, None] - np.float32(center[0])
        dy = yv[None, :, None] - np.float32(center[1])
        dz = zv[None, None, :] - np.float32(center[2])

        lx = dx * np.float32(rot[0, 0]) + dy * np.float32(rot[1, 0]) + dz * np.float32(rot[2, 0])
        ly = dx * np.float32(rot[0, 1]) + dy * np.float32(rot[1, 1]) + dz * np.float32(rot[2, 1])
        lz = dx * np.float32(rot[0, 2]) + dy * np.float32(rot[1, 2]) + dz * np.float32(rot[2, 2])

        inside = (
            (lx / np.float32(axis[0])) ** 2
            + (ly / np.float32(axis[1])) ** 2
            + (lz / np.float32(axis[2])) ** 2
            <= np.float32(t2)
        )
        occ[ix0_block : ix1_block + 1, iy0_block : iy1_block + 1, iz0_block : iz1_block + 1] |= inside

    for i in range(means.shape[0]):
        c = means[i]
        a = axes[i]
        r = rotations[i]

        half_extent = sigma * (np.abs(r) @ a)
        lo = c - half_extent
        hi = c + half_extent

        ix0 = max(int(math.floor((lo[0] - origin[0]) / voxel_size)), 0)
        iy0 = max(int(math.floor((lo[1] - origin[1]) / voxel_size)), 0)
        iz0 = max(int(math.floor((lo[2] - origin[2]) / voxel_size)), 0)
        ix1 = min(int(math.ceil((hi[0] - origin[0]) / voxel_size)), nx - 1)
        iy1 = min(int(math.ceil((hi[1] - origin[1]) / voxel_size)), ny - 1)
        iz1 = min(int(math.ceil((hi[2] - origin[2]) / voxel_size)), nz - 1)

        if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
            continue

        bx = ix1 - ix0 + 1
        by = iy1 - iy0 + 1
        bz = iz1 - iz0 + 1
        block_voxels = bx * by * bz

        if block_voxels <= max_eval_voxels:
            rasterize_block(ix0, ix1, iy0, iy1, iz0, iz1, c, a, r)
        else:
            yz = by * bz
            x_chunk = max(max_eval_voxels // max(yz, 1), 1)
            for x0 in range(ix0, ix1 + 1, x_chunk):
                x1 = min(x0 + x_chunk - 1, ix1)
                rasterize_block(x0, x1, iy0, iy1, iz0, iz1, c, a, r)

        if progress_every > 0 and (i + 1) % progress_every == 0:
            filled = int(occ.sum())
            print(
                f"Rasterized {i + 1}/{means.shape[0]} gaussians "
                f"({100.0 * (i + 1) / means.shape[0]:.1f}%), occupied voxels={filled}"
            )

    return occ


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
        [PlyElement.describe(vertex_data, "vertex"), PlyElement.describe(face_data, "face")],
        text=ascii_ply,
    ).write(str(output_path))


def main() -> None:
    args = parse_args()

    if args.iso_sigma <= 0:
        raise SystemExit("--iso-sigma must be > 0")
    if args.padding_factor < 0:
        raise SystemExit("--padding-factor must be >= 0")
    if not (0.0 <= args.min_opacity <= 1.0):
        raise SystemExit("--min-opacity must be in [0,1]")

    input_ply = args.input_ply.resolve()
    if not input_ply.exists():
        raise FileNotFoundError(f"Input PLY not found: {input_ply}")

    if args.output is None:
        output_path = input_ply.with_name(f"{input_ply.stem}_overlap_surface_mesh.ply")
    else:
        output_path = args.output.resolve()

    means, axes, rotations, opacity_logit = load_gaussians(input_ply)

    n_original = len(means)
    keep = np.ones(n_original, dtype=bool)

    if args.max_gaussians is not None:
        if args.max_gaussians <= 0:
            raise SystemExit("--max-gaussians must be > 0")
        keep &= np.arange(n_original) < args.max_gaussians

    if opacity_logit is not None and args.min_opacity > 0:
        op = sigmoid_stable(opacity_logit)
        keep &= op >= args.min_opacity

    means = means[keep]
    axes = axes[keep]
    rotations = rotations[keep]

    if len(means) == 0:
        raise SystemExit("No gaussians left after filtering.")

    max_axis = float(np.max(axes))
    max_radius = float(args.iso_sigma * max_axis)

    xyz_min = means.min(axis=0)
    xyz_max = means.max(axis=0)
    pad = float(args.padding_factor) * max_radius
    min_corner = xyz_min - pad
    max_corner = xyz_max + pad

    bbox_span = max_corner - min_corner
    voxel_size, voxel_source = choose_voxel_size(
        voxel_size_arg=args.voxel_size,
        max_error=args.max_error,
        target_triangles=args.target_triangles,
        bbox_span=bbox_span,
    )

    voxel_size, dims = enforce_max_voxels(
        voxel_size=voxel_size,
        min_corner=min_corner,
        max_corner=max_corner,
        max_voxels=args.max_voxels,
    )

    if np.any(dims < 3):
        raise SystemExit("Voxel grid is too small; increase padding or reduce voxel size.")

    print(f"Input: {input_ply}")
    print(f"Output: {output_path}")
    print(f"Gaussians: {n_original} -> {len(means)} after filtering")
    print(f"iso-sigma: {args.iso_sigma}")
    print(f"voxel size: {voxel_size:.6g} ({voxel_source})")
    print(f"Grid dims: {int(dims[0])} x {int(dims[1])} x {int(dims[2])} ({int(np.prod(dims))} voxels)")

    occ = rasterize_union(
        means=means,
        axes=axes,
        rotations=rotations,
        sigma=float(args.iso_sigma),
        origin=min_corner,
        voxel_size=voxel_size,
        dims=dims,
        progress_every=max(int(args.progress_every), 0),
    )

    if args.largest_component_only:
        occ = largest_component_mask(occ)

    if not args.keep_cavities:
        occ = ndimage.binary_fill_holes(occ)

    occupied = int(occ.sum())
    if occupied == 0:
        raise SystemExit("No occupied voxels in union; try increasing --iso-sigma.")

    if occupied == int(np.prod(dims)):
        raise SystemExit("Volume fully occupied; try reducing --iso-sigma or increasing padding.")

    verts, faces, _normals, _values = measure.marching_cubes(
        occ.astype(np.float32),
        level=0.5,
        spacing=(voxel_size, voxel_size, voxel_size),
        allow_degenerate=False,
    )
    verts += min_corner[None, :]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_mesh_ply(verts.astype(np.float32), faces.astype(np.int32), output_path, args.ascii_ply)

    print(f"Occupied voxels: {occupied} ({100.0 * occupied / int(np.prod(dims)):.3f}%)")
    print(f"Mesh vertices: {len(verts)}")
    print(f"Mesh triangles: {len(faces)}")
    if args.max_error is not None:
        print(f"Requested max error: {args.max_error:.6g}")
    est_err = 0.5 * math.sqrt(3.0) * voxel_size
    print(f"Estimated grid quantization error (conservative): {est_err:.6g}")


if __name__ == "__main__":
    main()
