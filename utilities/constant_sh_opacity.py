#!/usr/bin/env python3
"""Read a 3DGS PLY, set all f_dc_* to 0.5, f_rest_* to 0, opacity to a constant, write PLY."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_ply",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "bonsai.ply",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Default: <input_stem>_dc05_rest0_op20.ply",
    )
    parser.add_argument("--dc", type=float, default=0.5, help="Value for all f_dc_*")
    parser.add_argument("--opacity", type=float, default=20.0)
    args = parser.parse_args()

    inp = args.input_ply.resolve()
    out = args.output
    if out is None:
        out = inp.with_name(f"{inp.stem}_dc05_rest0_op20.ply")
    else:
        out = out.resolve()

    ply = PlyData.read(str(inp))
    vertex_el = ply["vertex"]
    data = vertex_el.data.copy()

    for name in data.dtype.names:
        if name.startswith("f_dc_"):
            data[name][:] = args.dc
        elif name.startswith("f_rest_"):
            data[name][:] = 0.0
        elif name == "opacity":
            data[name][:] = args.opacity

    elem = PlyElement.describe(data, "vertex")
    PlyData([elem], text=False).write(str(out))
    print(f"Wrote {out} ({len(data)} vertices)")


if __name__ == "__main__":
    main()
