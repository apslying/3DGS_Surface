"""Plot x,y,z from bonsai_xyz.csv and save a static figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "bonsai_xyz.csv"
OUT_PATH = HERE / "bonsai_xyz_plot.png"
MAX_POINTS = 100_000


def main() -> None:
    xyz = np.loadtxt(CSV_PATH, delimiter=",", skiprows=1)
    n_total = len(xyz)
    if n_total > MAX_POINTS:
        rng = np.random.default_rng(0)
        xyz = xyz[rng.choice(n_total, size=MAX_POINTS, replace=False)]
    n_plot = len(xyz)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        c=xyz[:, 2],
        cmap="viridis",
        s=1,
        alpha=0.35,
        linewidths=0,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title("Bonsai point cloud (x, y, z)")
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved {OUT_PATH} (plotted {n_plot} of {n_total} points)")


if __name__ == "__main__":
    main()
