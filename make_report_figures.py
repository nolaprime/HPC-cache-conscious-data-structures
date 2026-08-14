"""
make_report_figures.py
-----------------------
Generates the two conceptual/summary figures used in the written report
(as opposed to benchmark.py, which generates the performance-result
figures). Uses the same validated categorical palette as benchmark.py.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

COLOR_SEQ = "#2a78d6"       # sequential-hue blue for single-series magnitude
COLOR_GRID = "#e1e0d9"
COLOR_INK = "#0b0b0b"
COLOR_SECONDARY_INK = "#52514e"
COLOR_SURFACE = "#fcfcfb"

# Fixed-order categorical palette slots (validated colorblind-safe order)
CAT = {
    "mass": "#2a78d6",   # blue
    "vx": "#eb6834",     # orange
    "vy": "#1baf7a",     # aqua
    "vz": "#eda100",     # yellow
}


def _style_axes(ax):
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0, axis="x")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.tick_params(colors=COLOR_SECONDARY_INK, labelsize=9)


def taxonomy_chart():
    """Horizontal bar chart of the HPC performance-bug taxonomy reported
    by Azad et al. (2023), sorted descending -- a single-series magnitude
    comparison, so it uses one sequential hue rather than a categorical
    palette."""
    categories = [
        ("Inefficient algorithm / data structure", 39.3),
        ("Inefficient micro-architecture code", 31.8),
        ("Missing parallelism", 7.0),
        ("Inefficient parallelization", 7.0),
        ("Inefficient memory management", 7.0),
        ("Concurrency control issues", 3.8),
        ("Other (I/O, logic, communication)", 4.1),
    ]
    categories.sort(key=lambda c: c[1])
    labels = [c[0] for c in categories]
    values = [c[1] for c in categories]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    bars = ax.barh(labels, values, color=COLOR_SEQ, zorder=3, height=0.6)
    for bar, v in zip(bars, values):
        ax.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=9, color=COLOR_INK)

    ax.set_xlim(0, 45)
    ax.set_xlabel("Share of 186 confirmed performance-fixing commits (%)")
    ax.set_title("Figure 1. HPC performance-bug taxonomy",
                 color=COLOR_INK, fontsize=12, fontweight="bold", loc="left")
    ax.text(0, -0.9 / len(labels) * len(labels) - 1.6, "", transform=ax.transAxes)
    fig.text(0.02, 0.01,
              "Source: Azad, Iqbal, Hassan, & Roy (2023), MSR 2023.",
              fontsize=8, color=COLOR_SECONDARY_INK)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = RESULTS / "figure1_taxonomy.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def memory_layout_diagram():
    """Conceptual diagram contrasting Array-of-Structures (interleaved,
    non-contiguous per field) with Structure-of-Arrays (contiguous per
    field) memory layouts."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.2), dpi=200)
    fig.patch.set_facecolor(COLOR_SURFACE)

    fields = ["mass", "vx", "vy", "vz"]
    n_particles = 6
    cell_w, cell_h = 1.0, 0.8

    # --- AoS: interleaved [mass,vx,vy,vz][mass,vx,vy,vz]... ---
    ax1.set_facecolor(COLOR_SURFACE)
    for p in range(n_particles):
        for j, f in enumerate(fields):
            x = (p * len(fields) + j) * cell_w
            ax1.add_patch(mpatches.Rectangle((x, 0), cell_w * 0.92, cell_h,
                                              facecolor=CAT[f], edgecolor="white", linewidth=1.2))
        ax1.text((p * len(fields) + 1.5) * cell_w, cell_h + 0.18, f"particle {p}",
                 ha="center", fontsize=7, color=COLOR_SECONDARY_INK)
    ax1.set_xlim(-0.2, n_particles * len(fields) * cell_w + 0.2)
    ax1.set_ylim(-0.15, cell_h + 0.55)
    ax1.axis("off")
    ax1.set_title("Array-of-Structures (AoS): fields interleaved per particle",
                  color=COLOR_INK, fontsize=11, fontweight="bold", loc="left")

    # --- SoA: contiguous per field ---
    ax2.set_facecolor(COLOR_SURFACE)
    for j, f in enumerate(fields):
        for p in range(n_particles):
            x = p * cell_w
            y = (len(fields) - 1 - j) * (cell_h + 0.15)
            ax2.add_patch(mpatches.Rectangle((x, y), cell_w * 0.92, cell_h,
                                              facecolor=CAT[f], edgecolor="white", linewidth=1.2))
        ax2.text(-0.3, (len(fields) - 1 - j) * (cell_h + 0.15) + cell_h / 2, f,
                 ha="right", va="center", fontsize=8, color=COLOR_INK, fontweight="bold")
    ax2.set_xlim(-1.6, n_particles * cell_w + 0.2)
    ax2.set_ylim(-0.15, len(fields) * (cell_h + 0.15) + 0.1)
    ax2.axis("off")
    ax2.set_title("Structure-of-Arrays (SoA): each field its own contiguous array",
                  color=COLOR_INK, fontsize=11, fontweight="bold", loc="left")

    handles = [mpatches.Patch(color=c, label=f) for f, c in CAT.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Figure 2. AoS vs. SoA memory layout for a particle field set",
                 color=COLOR_INK, fontsize=12, fontweight="bold", x=0.02, ha="left")

    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    out = RESULTS / "figure2_aos_soa_layout.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    taxonomy_chart()
    memory_layout_diagram()
