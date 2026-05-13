#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from gsplat import rasterization
from plyfile import PlyData

GSPLAT_OPACITY_CUTOFF = 1.0 / 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a 3DGS .ply file to a 2D image using gsplat."
    )
    parser.add_argument(
        "--ply",
        type=Path,
        default=Path("dudley/bonsai_denoised_surface.ply"),
        help="Path to the 3DGS PLY file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/bonsai_denoised_surface_render.png"),
        help="Output image path.",
    )
    parser.add_argument("--width", type=int, default=1024, help="Output image width.")
    parser.add_argument("--height", type=int, default=1024, help="Output image height.")
    parser.add_argument(
        "--fov-deg",
        type=float,
        default=55.0,
        help="Vertical field-of-view in degrees.",
    )
    parser.add_argument(
        "--camera-pos",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional camera position in world coordinates.",
    )
    parser.add_argument(
        "--look-at",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional look-at point in world coordinates (default: scene center).",
    )
    parser.add_argument(
        "--up",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 1.0],
        metavar=("X", "Y", "Z"),
        help="World-space up direction.",
    )
    parser.add_argument(
        "--azim-deg",
        type=float,
        default=45.0,
        help="Default camera azimuth (deg) if --camera-pos is not set.",
    )
    parser.add_argument(
        "--elev-deg",
        type=float,
        default=20.0,
        help="Default camera elevation (deg) if --camera-pos is not set.",
    )
    parser.add_argument(
        "--distance-mult",
        type=float,
        default=2.6,
        help="Default camera distance multiplier relative to scene radius.",
    )
    parser.add_argument(
        "--bg-color",
        nargs=3,
        type=float,
        default=[1.0, 1.0, 1.0],
        metavar=("R", "G", "B"),
        help="Background color in [0,1].",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("output/bonsai_denoised_surface_render_stats.txt"),
        help="Output path for detailed per-tile rendering statistics.",
    )
    return parser.parse_args()


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def load_3dgs_ply(ply_path: Path):
    ply = PlyData.read(str(ply_path))
    v = ply.elements[0]

    means = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)

    opacities = np.asarray(v["opacity"], dtype=np.float32)

    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)

    dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)

    rest_names = [p.name for p in v.properties if p.name.startswith("f_rest_")]
    rest_names = sorted(rest_names, key=lambda name: int(name.split("_")[-1]))
    if len(rest_names) != 45:
        raise ValueError(f"Expected 45 f_rest_* entries for SH degree 3, found {len(rest_names)}")

    rest_flat = np.stack([np.asarray(v[name], dtype=np.float32) for name in rest_names], axis=1)
    rest = rest_flat.reshape((-1, 3, 15)).transpose(0, 2, 1)

    sh_coeffs = np.concatenate([dc[:, None, :], rest], axis=1)

    return means, quats, scales, opacities, sh_coeffs


def default_camera_position(
    means: np.ndarray,
    look_at: np.ndarray,
    azim_deg: float,
    elev_deg: float,
    distance_mult: float,
) -> np.ndarray:
    centered = means - look_at[None, :]
    radius = np.linalg.norm(centered, axis=1)
    scene_radius = float(np.quantile(radius, 0.95))
    scene_radius = max(scene_radius, 1e-3)

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)

    direction = np.array(
        [
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ],
        dtype=np.float32,
    )
    distance = distance_mult * scene_radius
    return look_at + direction * distance


def look_at_viewmat(camera_pos: np.ndarray, target: np.ndarray, up_world: np.ndarray) -> np.ndarray:
    forward = normalize(target - camera_pos)
    up_world = normalize(up_world)

    right = np.cross(forward, up_world)
    if np.linalg.norm(right) < 1e-6:
        alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, alt_up)
        if np.linalg.norm(right) < 1e-6:
            alt_up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            right = np.cross(forward, alt_up)
    right = normalize(right)

    cam_up = normalize(np.cross(right, forward))

    # World-to-camera transform with +Z forward.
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
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K


def write_tile_stats(
    stats_path: Path,
    means: np.ndarray,
    opacities_t: torch.Tensor,
    meta: dict,
) -> tuple[int, int]:
    total_gaussians = int(means.shape[0])
    low_opacity_count = int((opacities_t <= GSPLAT_OPACITY_CUTOFF).sum().item())

    packed_to_original = meta["gaussian_ids"].detach().cpu().numpy().astype(np.int64)
    packed_depths = meta["depths"].detach().cpu().numpy()

    num_used = int(packed_to_original.shape[0])
    num_discarded = total_gaussians - num_used

    flatten_ids = meta["flatten_ids"].detach().cpu().numpy().astype(np.int64)
    isect_offsets = meta["isect_offsets"][0].detach().cpu().numpy().reshape(-1).astype(np.int64)
    tile_width = int(meta["tile_width"])
    tile_height = int(meta["tile_height"])
    n_isects = int(flatten_ids.shape[0])

    counts = np.empty_like(isect_offsets)
    counts[:-1] = isect_offsets[1:] - isect_offsets[:-1]
    counts[-1] = n_isects - isect_offsets[-1]

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as f:
        f.write("# 3DGS Rasterization Stats\n")
        f.write(f"opacity_cutoff_threshold: {GSPLAT_OPACITY_CUTOFF:.9f}\n")
        f.write(f"num_original_gaussians: {total_gaussians}\n")
        f.write(f"num_original_gaussians_with_opacity_le_cutoff: {low_opacity_count}\n")
        f.write(f"num_gaussians_used_in_view: {num_used}\n")
        f.write(f"num_gaussians_discarded_in_view: {num_discarded}\n")
        f.write(f"tile_size_pixels: {int(meta['tile_size'])}\n")
        f.write(f"tile_grid_width: {tile_width}\n")
        f.write(f"tile_grid_height: {tile_height}\n")
        f.write(f"num_total_tile_intersections: {n_isects}\n")
        f.write(
            "# per-tile: row col intersections unique_gaussians first_sorted_packed first_sorted_original "
            "first_sorted_depth last_sorted_packed last_sorted_original last_sorted_depth\n"
        )

        for tile_idx in range(tile_width * tile_height):
            row = tile_idx // tile_width
            col = tile_idx % tile_width
            start = int(isect_offsets[tile_idx])
            count = int(counts[tile_idx])
            end = start + count

            if count == 0:
                f.write(
                    f"{row:02d} {col:02d} intersections=0 unique_gaussians=0 "
                    "first_sorted_packed=-1 first_sorted_original=-1 first_sorted_depth=nan "
                    "last_sorted_packed=-1 last_sorted_original=-1 last_sorted_depth=nan\n"
                )
                continue

            tile_flatten = flatten_ids[start:end]
            unique_count = int(np.unique(tile_flatten).shape[0])
            first_packed = int(tile_flatten[0])
            last_packed = int(tile_flatten[-1])

            first_original = int(packed_to_original[first_packed])
            last_original = int(packed_to_original[last_packed])
            first_depth = float(packed_depths[first_packed])
            last_depth = float(packed_depths[last_packed])

            f.write(
                f"{row:02d} {col:02d} intersections={count} unique_gaussians={unique_count} "
                f"first_sorted_packed={first_packed} first_sorted_original={first_original} "
                f"first_sorted_depth={first_depth:.6f} "
                f"last_sorted_packed={last_packed} last_sorted_original={last_original} "
                f"last_sorted_depth={last_depth:.6f}\n"
            )

    return num_used, num_discarded


def main() -> None:
    args = parse_args()
    if not args.ply.exists():
        raise FileNotFoundError(f"PLY not found: {args.ply}")

    means, quats, scales, opacities, sh_coeffs = load_3dgs_ply(args.ply)

    if args.look_at is None:
        look_at = means.mean(axis=0).astype(np.float32)
    else:
        look_at = np.array(args.look_at, dtype=np.float32)

    if args.camera_pos is not None:
        camera_pos = np.array(args.camera_pos, dtype=np.float32)
    else:
        camera_pos = default_camera_position(
            means=means,
            look_at=look_at,
            azim_deg=args.azim_deg,
            elev_deg=args.elev_deg,
            distance_mult=args.distance_mult,
        )

    up_world = np.array(args.up, dtype=np.float32)
    viewmat = look_at_viewmat(camera_pos, look_at, up_world)
    K = build_intrinsics(args.width, args.height, args.fov_deg)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    means_t = torch.from_numpy(means).to(device)
    quats_t = torch.from_numpy(quats).to(device)
    quats_t = quats_t / torch.clamp(torch.linalg.norm(quats_t, dim=-1, keepdim=True), min=1e-8)
    scales_t = torch.exp(torch.from_numpy(scales).to(device))
    opacities_t = torch.sigmoid(torch.from_numpy(opacities).to(device))
    colors_t = torch.from_numpy(sh_coeffs).to(device)

    viewmats_t = torch.from_numpy(viewmat).to(device).unsqueeze(0)
    Ks_t = torch.from_numpy(K).to(device).unsqueeze(0)
    with torch.no_grad():
        render_colors, _, meta = rasterization(
            means=means_t,
            quats=quats_t,
            scales=scales_t,
            opacities=opacities_t,
            colors=colors_t,
            viewmats=viewmats_t,
            Ks=Ks_t,
            width=args.width,
            height=args.height,
            sh_degree=3,
            tile_size=16,
            render_mode="RGB",
            packed=True,
        )

    image = render_colors[0].detach().cpu().numpy()
    image_u8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.out, image_u8)
    used_count, discarded_count = write_tile_stats(
        stats_path=args.stats_out,
        means=means,
        opacities_t=opacities_t,
        meta=meta,
    )

    print(f"Camera position (world): [{camera_pos[0]:.6f}, {camera_pos[1]:.6f}, {camera_pos[2]:.6f}]")
    print(f"Opacity cutoff threshold: {GSPLAT_OPACITY_CUTOFF:.9f}")
    print(f"Original gaussians: {means.shape[0]}")
    print(f"Gaussians used in this view: {used_count}")
    print(f"Gaussians discarded in this view: {discarded_count}")
    print("World-to-camera matrix:")
    print(np.array2string(viewmat, precision=6, suppress_small=False))
    print(f"Saved image: {args.out}")
    print(f"Saved stats: {args.stats_out}")


if __name__ == "__main__":
    main()
