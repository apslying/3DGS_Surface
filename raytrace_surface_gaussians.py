#!/usr/bin/env python3
"""Keep surface Gaussians by tracing rays from an enclosing sphere."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def fibonacci_sphere_points(n: int, radius: float, center: torch.Tensor) -> torch.Tensor:
    """Approximately uniform points on a sphere using Fibonacci lattice."""
    i = torch.arange(n, dtype=torch.float32, device=center.device)
    phi = (1.0 + 5.0**0.5) / 2.0
    theta = 2.0 * torch.pi * i / phi
    z = 1.0 - 2.0 * (i + 0.5) / n
    r_xy = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    x = r_xy * torch.cos(theta)
    y = r_xy * torch.sin(theta)
    unit = torch.stack((x, y, z), dim=-1)
    return center[None, :] + radius * unit


def estimate_sphere_spacing(radius: float, n: int) -> float:
    """Area-based spacing estimate between uniformly sampled sphere points."""
    if n <= 0:
        return 0.0
    return float(np.sqrt((4.0 * np.pi * radius * radius) / n))


def raytrace_surface_indices(
    xyz: np.ndarray,
    radii: np.ndarray,
    rays: int,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    device = torch.device("cuda")
    pts = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    rs = torch.as_tensor(radii, dtype=torch.float32, device=device)

    pmin = pts.min(dim=0).values
    pmax = pts.max(dim=0).values
    center = 0.5 * (pmin + pmax)
    extent = pmax - pmin
    radius = 0.5 * torch.linalg.norm(extent) + rs.max()
    radius = float((radius * 1.05).item())  # margin for safety

    origins = fibonacci_sphere_points(rays, radius, center)
    dirs = center[None, :] - origins
    dirs = dirs / torch.linalg.norm(dirs, dim=1, keepdim=True).clamp_min(1e-12)

    n_rays = origins.shape[0]
    best_t = torch.full((n_rays,), float("inf"), dtype=torch.float32, device=device)
    best_idx = torch.full((n_rays,), -1, dtype=torch.int64, device=device)

    for start in range(0, pts.shape[0], chunk_size):
        end = min(start + chunk_size, pts.shape[0])
        c = pts[start:end]  # (C, 3)
        r = rs[start:end]  # (C,)

        oc = c[None, :, :] - origins[:, None, :]  # (R, C, 3)
        t_ca = torch.sum(oc * dirs[:, None, :], dim=-1)  # (R, C)
        d2 = torch.sum(oc * oc, dim=-1) - t_ca * t_ca  # (R, C)
        r2 = r[None, :] * r[None, :]
        hit = (t_ca > 0.0) & (d2 <= r2)
        thc = torch.sqrt(torch.clamp(r2 - d2, min=0.0))
        t_enter = t_ca - thc
        t_enter = torch.where(hit, t_enter, torch.full_like(t_enter, float("inf")))

        chunk_best_t, chunk_local_idx = torch.min(t_enter, dim=1)
        better = chunk_best_t < best_t
        best_t = torch.where(better, chunk_best_t, best_t)
        best_idx = torch.where(better, chunk_local_idx.to(torch.int64) + start, best_idx)

    valid = best_idx >= 0
    hit_indices = best_idx[valid]
    counts = torch.bincount(hit_indices, minlength=pts.shape[0]).cpu().numpy()
    return counts, radius, estimate_sphere_spacing(radius, rays), valid.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter 3DGS PLY to likely surface Gaussians via GPU ray tracing."
    )
    parser.add_argument(
        "input_ply",
        type=Path,
        nargs="?",
        default=Path("dudley/bonsai_denoised.ply"),
        help="Input PLY file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PLY file (default: <input>_surface.ply)",
    )
    parser.add_argument(
        "--num-rays",
        type=int,
        default=20_000,
        help="Number of uniformly spread ray origins on sphere",
    )
    parser.add_argument(
        "--min-ray-hits",
        type=int,
        default=1,
        help="Minimum ray-hit count to keep a Gaussian",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8192,
        help="Gaussian chunk size for GPU intersection batches",
    )
    args = parser.parse_args()

    if args.num_rays <= 0:
        raise SystemExit("--num-rays must be positive.")
    if args.min_ray_hits <= 0:
        raise SystemExit("--min-ray-hits must be positive.")
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive.")

    input_ply = args.input_ply.resolve()
    output_ply = (
        args.output.resolve()
        if args.output is not None
        else input_ply.with_name(f"{input_ply.stem}_surface.ply")
    )

    ply = PlyData.read(str(input_ply))
    vertex = ply["vertex"].data
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=-1).astype(
        np.float32, copy=False
    )
    scales = np.stack(
        [vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]], axis=-1
    ).astype(np.float32, copy=False)
    radii = np.exp(scales).mean(axis=1)

    counts, sphere_radius, spacing, valid_rays = raytrace_surface_indices(
        xyz=xyz,
        radii=radii,
        rays=args.num_rays,
        chunk_size=args.chunk_size,
    )
    keep_mask = counts >= args.min_ray_hits
    kept = vertex[keep_mask]
    PlyData([PlyElement.describe(kept, "vertex")], text=False).write(str(output_ply))

    hit_total = int(counts.sum())
    hit_gaussians = counts[counts > 0]
    avg_hits_all = float(counts.mean())
    avg_hits_hit_only = float(hit_gaussians.mean()) if hit_gaussians.size else 0.0

    print(f"Input: {input_ply}")
    print(f"Output: {output_ply}")
    print(f"Gaussians in input: {len(vertex)}")
    print(f"Gaussians with >=1 ray hit: {int((counts > 0).sum())}")
    print(
        f"Gaussians kept (>= {args.min_ray_hits} hits): {len(kept)} "
        f"({100.0 * len(kept) / len(vertex):.2f}%)"
    )
    print(f"Enclosing sphere radius: {sphere_radius:.6f}")
    print(f"Estimated spacing between sampled sphere points: {spacing:.6f}")
    print(f"Rays cast: {args.num_rays}")
    print(f"Rays with at least one intersection: {int(valid_rays.sum())}")
    print(f"Total ray->nearest-gaussian hits counted: {hit_total}")
    print(f"Average rays hitting a gaussian (all gaussians): {avg_hits_all:.6f}")
    print(
        "Average rays hitting a gaussian (hit gaussians only): "
        f"{avg_hits_hit_only:.6f}"
    )


if __name__ == "__main__":
    main()
