"""Draw the exact height trees and observed states from the disk PCOT series guide."""

from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt

from vectorfield.topology.cot_interchange import disk_from_cot, read_psiclone_word
from vectorfield.topology.pcot_series import PCOTFrame, summarize_pcot_series


def draw_disk(ax, disk, title):
    centers = sorted(
        (v for v, n in enumerate(disk.neighbors) if len(n) == 1 and v != disk.boundary),
        key=disk.heights.__getitem__,
    )
    deep, shallow = centers
    saddle = next(v for v, n in enumerate(disk.neighbors) if len(n) == 3)
    positions = {disk.boundary: 0, saddle: 0, deep: -0.7, shallow: 0.7}
    for low, high in disk.edges:
        ax.plot([positions[low], positions[high]], [float(disk.heights[low]), float(disk.heights[high])],
                color="#456679", linewidth=2.6, solid_capstyle="round", zorder=2)
    for v, marker, label in ((disk.boundary, "s", "Boundary"), (saddle, "D", "Saddle"),
                             (deep, "o", "Deep center"), (shallow, "o", "Shallow center")):
        point = (positions[v], float(disk.heights[v]))
        ax.scatter(*point, marker=marker, s=60, color="#134b61", zorder=3)
        offset = (8, 4) if v in (disk.boundary, saddle) else (0, -12)
        ax.annotate(f"{label}  {disk.heights[v]}".replace("-", "−"), point, xytext=offset,
                    textcoords="offset points", ha="left" if offset[0] else "center",
                    va="center", fontsize=10, color="#203749")
    ax.set(title=title, xlim=(-1.35, 1.35), ylim=(-6.15, 2.7),
           xticks=[], yticks=[-5, -4, -3, -2, -1, 0, 1, 2])
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e0e7eb", linewidth=0.8)
    ax.tick_params(axis="y", length=0, labelcolor="#546673")


def main():
    times = [0, 0.5, 2, 3]
    interior = read_psiclone_word("b--{s-,s-}")
    frames = []
    for time, a in zip(times, map(Fraction, [1, 1, 0, 2])):
        if a == 0:
            frame = PCOTFrame(time, "wells", "analytic H", failure="Zero field")
        else:
            heights = {(): 0, (0,): -8 * a / 3, (1,): -5 * a / 12}
            disk = disk_from_cot(interior, heights=heights, boundary_height=a, orientation=1)
            frame = PCOTFrame(time, "wells", "analytic H", disk)
        frames.append(frame)
    pcot = summarize_pcot_series(frames)
    cot = summarize_pcot_series(frames, state="cot")

    fig = plt.figure(figsize=(9.2, 5.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(3.3, 1.15), hspace=0.12)
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharey=left)
    draw_disk(left, pcot.states[0], "PCOT state 0  ·  a = 1")
    draw_disk(right, pcot.states[1], "PCOT state 1  ·  a = 2")
    left.set_ylabel("Energy  H")
    right.tick_params(labelleft=False)

    timeline = fig.add_subplot(grid[1, :])
    colors = ["#176b74", "#9b4d24"]
    for row, summary in enumerate((cot, pcot)):
        for run in summary.runs:
            timeline.plot([run.first_time, run.last_time], [row, row],
                          color=colors[run.state_id], linewidth=2)
        for obs in summary.observations:
            if obs.failure:
                timeline.plot(obs.time, row, marker="x", color="#697783", markersize=8)
            else:
                timeline.text(obs.time, row, str(obs.state_id), ha="center", va="center",
                              color="white", size=10, weight="bold",
                              bbox={"boxstyle": "circle,pad=0.32", "fc": colors[obs.state_id],
                                    "ec": "none"})
    timeline.set(xlabel="Observation time", xlim=(-0.18, 3.18), ylim=(-0.45, 1.5),
                 yticks=[0, 1], yticklabels=["COT state", "PCOT state"],
                 xticks=times, xticklabels=["0", "0.5", "2 (zero field)", "3"])
    timeline.spines[["top", "left", "right"]].set_visible(False)
    timeline.spines["bottom"].set_color("#bac6cd")
    timeline.tick_params(length=0, pad=7)
    path = Path(__file__).resolve().parents[1] / "docs" / "pcot-series.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
