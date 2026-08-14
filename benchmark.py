"""
benchmark.py
------------
Runs the two demonstrations defined in data_structures.py and
particle_layout.py across a range of input sizes, times them with
time.perf_counter(), measures memory footprint with tracemalloc, writes
raw results to CSV, and renders two comparison charts with matplotlib.

Usage:
    python3 benchmark.py
"""

from __future__ import annotations
import csv
import gc
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from data_structures import LinkedList, ContiguousArray
from particle_layout import (
    make_aos, kinetic_energy_aos, ParticlesSoA, kinetic_energy_soa,
)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Palette (validated colorblind-safe categorical palette; see dataviz skill)
COLOR_LINKED = "#eb6834"    # orange -> slower / pointer-chasing structure
COLOR_ARRAY = "#2a78d6"     # blue   -> faster / contiguous structure
COLOR_GRID = "#e1e0d9"
COLOR_INK = "#0b0b0b"
COLOR_SECONDARY_INK = "#52514e"
COLOR_SURFACE = "#fcfcfb"

REPEATS = 5  # number of timed repetitions per size; we report the median
SIZES = [1_000, 10_000, 100_000, 500_000, 1_000_000]


def timeit(fn, repeats: int = REPEATS) -> float:
    """Return the median wall-clock time (seconds) of calling fn() with no
    arguments, across `repeats` trials. gc is disabled during timing so
    garbage-collection pauses don't add noise, matching common
    micro-benchmarking practice."""
    samples = []
    for _ in range(repeats):
        gc.collect()
        gc.disable()
        start = time.perf_counter()
        fn()
        end = time.perf_counter()
        gc.enable()
        samples.append(end - start)
    return statistics.median(samples)


def measure_peak_memory_kib(fn) -> float:
    """Return peak additional memory (KiB) allocated while fn() runs,
    measured with tracemalloc."""
    gc.collect()
    tracemalloc.start()
    fn()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024.0


def run_linked_vs_array_benchmark() -> list[dict]:
    """Benchmark 1: LinkedList vs ContiguousArray -- build, sequential
    traversal, and random search, at several input sizes."""
    rows = []
    for n in SIZES:
        values = list(range(n))

        # --- build ---
        build_ll = timeit(lambda: LinkedList(values), repeats=3)
        build_arr = timeit(lambda: ContiguousArray(values), repeats=3)

        # pre-build structures once for traversal/search timing
        ll = LinkedList(values)
        arr = ContiguousArray(values)

        # --- sequential traversal ---
        trav_ll = timeit(ll.traverse)
        trav_arr = timeit(arr.traverse)

        # --- search (worst case: value not present -> full scan) ---
        search_ll = timeit(lambda: ll.contains(-1))
        search_arr = timeit(lambda: arr.contains(-1))

        # --- memory footprint ---
        mem_ll = measure_peak_memory_kib(lambda: LinkedList(values))
        mem_arr = measure_peak_memory_kib(lambda: ContiguousArray(values))

        rows.append(dict(
            n=n,
            build_linked_s=build_ll, build_array_s=build_arr,
            traverse_linked_s=trav_ll, traverse_array_s=trav_arr,
            search_linked_s=search_ll, search_array_s=search_arr,
            mem_linked_kib=mem_ll, mem_array_kib=mem_arr,
            traversal_speedup_x=trav_ll / trav_arr if trav_arr > 0 else float("nan"),
        ))
        print(f"[linked-vs-array] n={n:>9,}  "
              f"traverse: linked={trav_ll*1e3:8.3f} ms  array={trav_arr*1e3:8.3f} ms  "
              f"speedup={trav_ll/trav_arr:5.2f}x")
    return rows


def run_aos_vs_soa_benchmark() -> list[dict]:
    """Benchmark 2: Array-of-Structures (Python objects) vs
    Structure-of-Arrays (NumPy) for a kinetic-energy reduction kernel."""
    rows = []
    rng = np.random.default_rng(seed=42)
    for n in SIZES:
        aos = make_aos(n, rng)
        soa = ParticlesSoA.from_aos(aos)

        t_aos = timeit(lambda: kinetic_energy_aos(aos), repeats=3)
        t_soa = timeit(lambda: kinetic_energy_soa(soa), repeats=3)

        ke_aos = kinetic_energy_aos(aos)
        ke_soa = kinetic_energy_soa(soa)
        assert abs(ke_aos - ke_soa) / max(ke_aos, 1e-9) < 1e-6, \
            "AoS and SoA layouts disagree on the physical result!"

        rows.append(dict(
            n=n, time_aos_s=t_aos, time_soa_s=t_soa,
            speedup_x=t_aos / t_soa if t_soa > 0 else float("nan"),
        ))
        print(f"[AoS-vs-SoA]      n={n:>9,}  "
              f"AoS={t_aos*1e3:8.3f} ms  SoA={t_soa*1e3:8.3f} ms  "
              f"speedup={t_aos/t_soa:6.1f}x")
    return rows


def write_csv(rows: list[dict], filename: str) -> None:
    path = RESULTS_DIR / filename
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def _style_axes(ax):
    ax.set_facecolor(COLOR_SURFACE)
    ax.grid(True, color=COLOR_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.tick_params(colors=COLOR_SECONDARY_INK, labelsize=9)
    ax.xaxis.label.set_color(COLOR_INK)
    ax.yaxis.label.set_color(COLOR_INK)


def plot_linked_vs_array(rows: list[dict]) -> None:
    ns = [r["n"] for r in rows]
    trav_ll = [r["traverse_linked_s"] * 1e3 for r in rows]
    trav_arr = [r["traverse_array_s"] * 1e3 for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    ax.plot(ns, trav_ll, marker="o", color=COLOR_LINKED, linewidth=2,
            markersize=6, label="LinkedList (pointer-chasing)")
    ax.plot(ns, trav_arr, marker="o", color=COLOR_ARRAY, linewidth=2,
            markersize=6, label="ContiguousArray (array-backed)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Number of elements (log scale)")
    ax.set_ylabel("Median traversal time, ms (log scale)")
    ax.set_title("Sequential traversal: linked list vs. contiguous array",
                 color=COLOR_INK, fontsize=12, fontweight="bold", loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in leg.get_texts():
        text.set_color(COLOR_SECONDARY_INK)

    fig.tight_layout()
    out = RESULTS_DIR / "chart_linked_vs_array_traversal.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def plot_aos_vs_soa(rows: list[dict]) -> None:
    ns = [r["n"] for r in rows]
    t_aos = [r["time_aos_s"] * 1e3 for r in rows]
    t_soa = [r["time_soa_s"] * 1e3 for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    ax.plot(ns, t_aos, marker="o", color=COLOR_LINKED, linewidth=2,
            markersize=6, label="Array-of-Structures (Python objects)")
    ax.plot(ns, t_soa, marker="o", color=COLOR_ARRAY, linewidth=2,
            markersize=6, label="Structure-of-Arrays (NumPy, vectorized)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Number of particles (log scale)")
    ax.set_ylabel("Median kernel time, ms (log scale)")
    ax.set_title("Kinetic-energy kernel: AoS vs. SoA memory layout",
                 color=COLOR_INK, fontsize=12, fontweight="bold", loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in leg.get_texts():
        text.set_color(COLOR_SECONDARY_INK)

    fig.tight_layout()
    out = RESULTS_DIR / "chart_aos_vs_soa.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def plot_speedup_bars(rows1: list[dict], rows2: list[dict]) -> None:
    """Bar chart summarizing the observed speedup factor for both
    demonstrations, across input sizes."""
    ns = [r["n"] for r in rows1]
    speedup1 = [r["traversal_speedup_x"] for r in rows1]
    speedup2 = [r["speedup_x"] for r in rows2]

    x = np.arange(len(ns))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    fig.patch.set_facecolor(COLOR_SURFACE)
    _style_axes(ax)

    ax.bar(x - width / 2, speedup1, width, color=COLOR_LINKED,
           label="Array vs. LinkedList traversal", zorder=3)
    ax.bar(x + width / 2, speedup2, width, color=COLOR_ARRAY,
           label="SoA vs. AoS kinetic-energy kernel", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n:,}" for n in ns], fontsize=8)
    ax.set_xlabel("Input size (N)")
    ax.set_ylabel("Speedup factor (x, higher is better)")
    ax.set_title("Observed speedup from cache-conscious data layout",
                 color=COLOR_INK, fontsize=12, fontweight="bold", loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in leg.get_texts():
        text.set_color(COLOR_SECONDARY_INK)

    fig.tight_layout()
    out = RESULTS_DIR / "chart_speedup_summary.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    print("=" * 78)
    print("DEMO 1: LinkedList (pointer-chasing) vs. ContiguousArray (array-backed)")
    print("=" * 78)
    rows1 = run_linked_vs_array_benchmark()
    write_csv(rows1, "linked_vs_array_results.csv")
    plot_linked_vs_array(rows1)

    print()
    print("=" * 78)
    print("DEMO 2: Array-of-Structures (AoS) vs. Structure-of-Arrays (SoA)")
    print("=" * 78)
    rows2 = run_aos_vs_soa_benchmark()
    write_csv(rows2, "aos_vs_soa_results.csv")
    plot_aos_vs_soa(rows2)

    plot_speedup_bars(rows1, rows2)

    print()
    print("Done. Results written to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
