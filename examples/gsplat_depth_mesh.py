#!/usr/bin/env python3
"""Reconstruct a mesh from multi-view gsplat depth renders."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData, PlyElement
from scipy import ndimage
from skimage import measure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render multi-view depth maps from a 3DGS PLY with gsplat and fuse them "
            "into a triangle mesh."
        )
    )
    parser.add_argument(
        "--ply",
        type=Path,
        default=Path("dudley/bonsai_denoised.ply"),
        help="Input 3DGS PLY (default: dudley/bonsai_denoised.ply)",
    )
    parser.add_argument(
        "--out-mesh",
        type=Path,
        default=Path("dudley/bonsai_denoised_depth_mesh.ply"),
        help="Output mesh path (.ply recommended)",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("dudley/bonsai_denoised_depth_mesh_stats.txt"),
        help="Output text file for reconstruction stats",
    )
    parser.add_argument("--num-views", type=int, default=48, help="Number of camera views")
    parser.add_argument("--width", type=int, default=640, help="Depth image width")
    parser.add_argument("--height", type=int, default=640, help="Depth image height")
    parser.add_argument("--fov-deg", type=float, default=55.0, help="Vertical field-of-view")
    parser.add_argument(
        "--distance-mult",
        type=float,
        default=2.6,
        help="Camera distance multiplier relative to scene radius",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=float,
        default=0.08,
        help="Minimum accumulated alpha for a depth pixel to be used",
    )
    parser.add_argument(
        "--max-points-per-view",
        type=int,
        default=150_000,
        help="Random cap on points unprojected from each view",
    )
    parser.add_argument(
        "--target-triangles",
        type=int,
        default=300_000,
        help="Used to choose voxel size for marching cubes",
    )
    parser.add_argument(
        "--max-voxels",
        type=int,
        default=120_000_000,
        help="Upper bound on occupancy grid cells",
    )
    parser.add_argument(
        "--dilation-iters",
        type=int,
        default=1,
        help="Binary dilation iterations before meshing",
    )
    parser.add_argument(
        "--render-batch-size",
        type=int,
        default=6,
        help="Number of views to rasterize per gsplat call",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for view-angle and point subsampling randomness",
    )
    parser.add_argument(
        "--ascii-ply",
        action="store_true",
        help="Write ASCII PLY instead of binary",
    )
    return parser.parse_args()


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return v / n


def look_at_viewmat(camera_pos: np.ndarray, target: np.ndarray, up_world: np.ndarray) -> np.ndarray:
    forward = normalize(target - camera_pos)
    up_world = normalize(up_world)

    right = np.cross(forward, up_world)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(forward, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    right = normalize(right)
    cam_up = normalize(np.cross(right, forward))

    R = np.stack([right, cam_up, forward], axis=0).astype(np.float32)
    t = (-R @ camera_pos.astype(np.float32)).astype(np.float32)

    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = R
    view[:3, 3] = t
    return view


def build_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    fov_rad = math.radians(fov_deg)
    fy = 0.5 * height / math.tan(0.5 * fov_rad)
    fx = fy
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def load_gaussians_depth_only(ply_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32))
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    opacities = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    return means, quats, scales, opacities


def estimate_scene_center_and_radius(means: np.ndarray) -> tuple[np.ndarray, float]:
    center = means.mean(axis=0).astype(np.float32)
    radius = np.linalg.norm(means - center[None, :], axis=1)
    scene_radius = float(np.quantile(radius, 0.95))
    return center, max(scene_radius, 1e-3)


def generate_camera_positions(
    center: np.ndarray,
    radius: float,
    num_views: int,
    rng: np.random.Generator,
    elev_min_deg: float = -25.0,
    elev_max_deg: float = 65.0,
) -> np.ndarray:
    if num_views <= 0:
        raise ValueError("num_views must be > 0")

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(num_views, dtype=np.float64)
    t = (idx + 0.5) / float(num_views)

    elevations = np.deg2rad(elev_min_deg + (elev_max_deg - elev_min_deg) * t)
    azimuths = np.mod(idx * golden_angle + rng.uniform(0.0, 2.0 * math.pi), 2.0 * math.pi)

    dirs = np.stack(
        [
            np.cos(elevations) * np.cos(azimuths),
            np.cos(elevations) * np.sin(azimuths),
            np.sin(elevations),
        ],
        axis=1,
    ).astype(np.float32)

    return center[None, :] + radius * dirs


def unproject_depth_to_world(
    depth: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
    viewmat: np.ndarray,
) -> np.ndarray:
    ys, xs = np.nonzero(valid_mask)
    if ys.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    z = depth[ys, xs].astype(np.float32)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    cam_pts = np.stack([x, y, z], axis=1)

    R = viewmat[:3, :3].astype(np.float32)
    t = viewmat[:3, 3].astype(np.float32)
    world_pts = (cam_pts - t[None, :]) @ R
    return world_pts


def choose_voxel_size(target_triangles: int, bbox_span: np.ndarray) -> float:
    if target_triangles <= 0:
        raise ValueError("target_triangles must be > 0")

    sx, sy, sz = bbox_span
    bbox_area = 2.0 * (sx * sy + sy * sz + sz * sx)
    voxel = math.sqrt(max(2.0 * bbox_area / float(target_triangles), 1e-12))
    return float(voxel)


def enforce_max_voxels(
    voxel_size: float,
    min_corner: np.ndarray,
    max_corner: np.ndarray,
    max_voxels: int,
) -> tuple[float, np.ndarray]:
    span = max_corner - min_corner
    dims = np.ceil(span / voxel_size).astype(np.int64) + 1
    voxels = int(np.prod(dims))
    if voxels <= max_voxels:
        return voxel_size, dims

    scale = (voxels / float(max_voxels)) ** (1.0 / 3.0)
    new_voxel = voxel_size * scale
    dims = np.ceil(span / new_voxel).astype(np.int64) + 1
    return float(new_voxel), dims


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


def reconstruct_mesh_from_gsplat_depth(
    input_ply: Path = Path("dudley/bonsai_denoised.ply"),
    output_mesh: Path = Path("dudley/bonsai_denoised_depth_mesh.ply"),
    stats_out: Path = Path("dudley/bonsai_denoised_depth_mesh_stats.txt"),
    num_views: int = 48,
    width: int = 640,
    height: int = 640,
    fov_deg: float = 55.0,
    distance_mult: float = 2.6,
    alpha_threshold: float = 0.08,
    max_points_per_view: int = 150_000,
    target_triangles: int = 300_000,
    max_voxels: int = 120_000_000,
    dilation_iters: int = 1,
    render_batch_size: int = 6,
    seed: int = 42,
    ascii_ply: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)

    means_np, quats_np, scales_np, opacities_np = load_gaussians_depth_only(input_ply)
    look_at, scene_radius = estimate_scene_center_and_radius(means_np)
    camera_radius = distance_mult * scene_radius

    camera_positions = generate_camera_positions(
        center=look_at,
        radius=camera_radius,
        num_views=num_views,
        rng=rng,
    )
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    viewmats_np = np.stack(
        [look_at_viewmat(pos, look_at, up_world) for pos in camera_positions],
        axis=0,
    )
    K = build_intrinsics(width, height, fov_deg)
    Ks_np = np.repeat(K[None, :, :], repeats=num_views, axis=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    means = torch.from_numpy(means_np).to(device)
    quats = torch.from_numpy(quats_np).to(device)
    quats = quats / torch.clamp(torch.linalg.norm(quats, dim=-1, keepdim=True), min=1e-8)
    scales = torch.from_numpy(scales_np).to(device)
    opacities = torch.from_numpy(opacities_np).to(device)
    colors = torch.zeros((means.shape[0], 3), dtype=torch.float32, device=device)

    all_points: list[np.ndarray] = []
    per_view_stats: list[dict] = []
    global_used_gaussian_ids: set[int] = set()

    for start in range(0, num_views, max(1, render_batch_size)):
        end = min(start + max(1, render_batch_size), num_views)
        viewmats_batch = torch.from_numpy(viewmats_np[start:end]).to(device)
        Ks_batch = torch.from_numpy(Ks_np[start:end]).to(device)

        with torch.no_grad():
            depth_batch, alpha_batch, meta = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=viewmats_batch,
                Ks=Ks_batch,
                width=width,
                height=height,
                sh_degree=None,
                packed=True,
                tile_size=16,
                render_mode="ED",
            )

        depth_np = depth_batch[..., 0].detach().cpu().numpy()
        alpha_np = alpha_batch[..., 0].detach().cpu().numpy()

        cam_ids = meta["camera_ids"].detach().cpu().numpy().astype(np.int64)
        gauss_ids = meta["gaussian_ids"].detach().cpu().numpy().astype(np.int64)

        for b in range(end - start):
            view_idx = start + b
            depth_view = depth_np[b]
            alpha_view = alpha_np[b]

            valid = (
                np.isfinite(depth_view)
                & np.isfinite(alpha_view)
                & (depth_view > 0.0)
                & (alpha_view >= alpha_threshold)
            )

            valid_depth = depth_view[valid]
            if valid_depth.size > 0:
                dmin = float(np.min(valid_depth))
                dmax = float(np.max(valid_depth))
                dmean = float(np.mean(valid_depth))
                dmed = float(np.median(valid_depth))
            else:
                dmin = float("nan")
                dmax = float("nan")
                dmean = float("nan")
                dmed = float("nan")

            points_world = unproject_depth_to_world(
                depth=depth_view,
                valid_mask=valid,
                K=K,
                viewmat=viewmats_np[view_idx],
            )

            if max_points_per_view > 0 and points_world.shape[0] > max_points_per_view:
                sample_idx = rng.choice(points_world.shape[0], size=max_points_per_view, replace=False)
                points_world = points_world[sample_idx]

            if points_world.shape[0] > 0:
                all_points.append(points_world.astype(np.float32))

            view_gauss = np.unique(gauss_ids[cam_ids == b])
            global_used_gaussian_ids.update(view_gauss.tolist())

            per_view_stats.append(
                {
                    "view_idx": view_idx,
                    "valid_depth_pixels": int(valid.sum()),
                    "sampled_points": int(points_world.shape[0]),
                    "depth_min": dmin,
                    "depth_max": dmax,
                    "depth_mean": dmean,
                    "depth_median": dmed,
                    "gaussians_used": int(view_gauss.shape[0]),
                }
            )

    if not all_points:
        raise RuntimeError("No valid depth points were reconstructed. Try reducing --alpha-threshold.")

    points = np.concatenate(all_points, axis=0)

    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    bbox_span = np.maximum(pmax - pmin, 1e-5)

    voxel_size = choose_voxel_size(target_triangles=target_triangles, bbox_span=bbox_span)
    pad = 2.0 * voxel_size
    min_corner = pmin - pad
    max_corner = pmax + pad
    voxel_size, dims = enforce_max_voxels(voxel_size, min_corner, max_corner, max_voxels=max_voxels)

    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    if min(nx, ny, nz) < 3:
        raise RuntimeError("Voxel grid too small to run marching cubes.")

    occ = np.zeros((nx, ny, nz), dtype=bool)
    idx = np.floor((points - min_corner[None, :]) / voxel_size).astype(np.int64)
    idx[:, 0] = np.clip(idx[:, 0], 0, nx - 1)
    idx[:, 1] = np.clip(idx[:, 1], 0, ny - 1)
    idx[:, 2] = np.clip(idx[:, 2], 0, nz - 1)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    if dilation_iters > 0:
        occ = ndimage.binary_dilation(occ, iterations=dilation_iters)
    occ = ndimage.binary_closing(occ, iterations=1)

    occupied = int(occ.sum())
    if occupied == 0:
        raise RuntimeError("Occupancy is empty after fusion.")
    if occupied == int(np.prod(dims)):
        raise RuntimeError("Occupancy is full; increase target triangles or reduce dilation.")

    verts, faces, _normals, _values = measure.marching_cubes(
        occ.astype(np.float32),
        level=0.5,
        spacing=(voxel_size, voxel_size, voxel_size),
        allow_degenerate=False,
    )
    verts += min_corner[None, :]

    output_mesh.parent.mkdir(parents=True, exist_ok=True)
    write_mesh_ply(verts.astype(np.float32), faces.astype(np.int32), output_mesh, ascii_ply)

    valid_counts = np.array([x["valid_depth_pixels"] for x in per_view_stats], dtype=np.int64)
    used_counts = np.array([x["gaussians_used"] for x in per_view_stats], dtype=np.int64)

    stats_out.parent.mkdir(parents=True, exist_ok=True)
    with stats_out.open("w", encoding="utf-8") as f:
        f.write("# gsplat multi-view depth to mesh stats\n")
        f.write(f"input_ply: {input_ply}\n")
        f.write(f"output_mesh: {output_mesh}\n")
        f.write(f"num_input_gaussians: {means_np.shape[0]}\n")
        f.write(f"num_views: {num_views}\n")
        f.write(f"image_size: {width}x{height}\n")
        f.write(f"fov_deg: {fov_deg}\n")
        f.write(f"distance_mult: {distance_mult}\n")
        f.write(f"alpha_threshold: {alpha_threshold}\n")
        f.write(f"max_points_per_view: {max_points_per_view}\n")
        f.write(f"render_batch_size: {render_batch_size}\n")
        f.write(f"seed: {seed}\n")
        f.write(f"scene_radius_p95: {scene_radius:.6f}\n")
        f.write(f"camera_radius: {camera_radius:.6f}\n")
        f.write(f"total_fused_points: {points.shape[0]}\n")
        f.write(f"unique_gaussians_used_across_views: {len(global_used_gaussian_ids)}\n")
        f.write(f"valid_depth_pixels_per_view_min: {int(valid_counts.min())}\n")
        f.write(f"valid_depth_pixels_per_view_max: {int(valid_counts.max())}\n")
        f.write(f"valid_depth_pixels_per_view_mean: {float(valid_counts.mean()):.2f}\n")
        f.write(f"gaussians_used_per_view_min: {int(used_counts.min())}\n")
        f.write(f"gaussians_used_per_view_max: {int(used_counts.max())}\n")
        f.write(f"gaussians_used_per_view_mean: {float(used_counts.mean()):.2f}\n")
        f.write(f"voxel_size: {voxel_size:.8f}\n")
        f.write(f"voxel_dims: {nx} {ny} {nz}\n")
        f.write(f"occupied_voxels: {occupied}\n")
        f.write(f"mesh_vertices: {verts.shape[0]}\n")
        f.write(f"mesh_triangles: {faces.shape[0]}\n")
        f.write("\n")
        f.write("# per-view stats\n")
        f.write(
            "view_idx valid_depth_pixels sampled_points gaussians_used depth_min depth_max depth_mean depth_median\n"
        )
        for s in per_view_stats:
            f.write(
                f"{s['view_idx']} {s['valid_depth_pixels']} {s['sampled_points']} {s['gaussians_used']} "
                f"{s['depth_min']:.6f} {s['depth_max']:.6f} {s['depth_mean']:.6f} {s['depth_median']:.6f}\n"
            )

    summary = {
        "input_gaussians": int(means_np.shape[0]),
        "num_views": int(num_views),
        "total_points": int(points.shape[0]),
        "unique_gaussians_used": int(len(global_used_gaussian_ids)),
        "mesh_vertices": int(verts.shape[0]),
        "mesh_triangles": int(faces.shape[0]),
        "stats_out": str(stats_out),
        "mesh_out": str(output_mesh),
    }
    return summary


def main() -> None:
    args = parse_args()

    if not args.ply.exists():
        raise FileNotFoundError(f"Input PLY not found: {args.ply}")
    if args.num_views <= 0:
        raise SystemExit("--num-views must be > 0")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be > 0")
    if args.max_voxels <= 0:
        raise SystemExit("--max-voxels must be > 0")
    if args.target_triangles <= 0:
        raise SystemExit("--target-triangles must be > 0")

    summary = reconstruct_mesh_from_gsplat_depth(
        input_ply=args.ply,
        output_mesh=args.out_mesh,
        stats_out=args.stats_out,
        num_views=args.num_views,
        width=args.width,
        height=args.height,
        fov_deg=args.fov_deg,
        distance_mult=args.distance_mult,
        alpha_threshold=args.alpha_threshold,
        max_points_per_view=args.max_points_per_view,
        target_triangles=args.target_triangles,
        max_voxels=args.max_voxels,
        dilation_iters=args.dilation_iters,
        render_batch_size=args.render_batch_size,
        seed=args.seed,
        ascii_ply=args.ascii_ply,
    )

    print(f"Input gaussians: {summary['input_gaussians']}")
    print(f"Views rendered: {summary['num_views']}")
    print(f"Total fused depth points: {summary['total_points']}")
    print(f"Unique gaussians used across views: {summary['unique_gaussians_used']}")
    print(f"Mesh vertices: {summary['mesh_vertices']}")
    print(f"Mesh triangles: {summary['mesh_triangles']}")
    print(f"Saved mesh: {summary['mesh_out']}")
    print(f"Saved stats: {summary['stats_out']}")


if __name__ == "__main__":
    main()
