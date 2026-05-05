"""
Part (a): Dominant color extraction + serial / threads / processes comparison.

Concurrency concepts this script demonstrates:
- Serial: one photo after another — simplest, uses one CPU core for Python logic.
- ThreadPoolExecutor: multiple threads in *one* process. Good when work releases
  Python's GIL (e.g. some NumPy/sklearn routines run native code). Threads share memory.
- ProcessPoolExecutor: multiple *processes* — each has its own Python interpreter
  and memory. True parallelism on CPU-heavy Python code. Pickling overhead + startup cost.

Dominant colors: we shrink the image (faster), then k-means (k=5) in RGB space.
"""

from __future__ import annotations

# Limit nested BLAS parallelism so "5 threads" benchmarks don't explode into 5 × N threads.
# (Import sklearn/numpy AFTER these lines so libs see the caps when they initialize.)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


# -----------------------------------------------------------------------------
# Tunables (explain what they do for learning)
# -----------------------------------------------------------------------------

# Threads/processes pools use this many *workers* — each worker can chew on one photo
# at a time (Roughly). Assignment asks for 5.
POOL_WORKERS = 5

# K-means cluster count = "how many dominant colors we want"
K_DOMINANT = 5

# Downscale longest side to this many pixels before clustering — big speedup,
# still enough detail for palette-style colors
MAX_SIDE = 128

# Subsample at most this many pixels (random) so k-means stays fast on huge images
MAX_SAMPLES = 8000

# Reproducible k-means (same photo => same colors every run)
RANDOM_STATE = 42


def _load_rgb_array(path: Path) -> np.ndarray:
    """
    Open image as RGB uint8 array shape (height, width, 3).
    Handles common formats via Pillow.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _resize_long_side(arr: np.ndarray, max_side: int) -> np.ndarray:
    """Keep aspect ratio; shrink if longer side > max_side."""
    h, w, _ = arr.shape
    long_side = max(h, w)
    if long_side <= max_side:
        return arr
    scale = max_side / long_side
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    img = Image.fromarray(arr)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _subsample_pixels(pixels: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    pixels: (N, 3) float or uint8
    Randomly pick up to max_samples rows without replacement when possible.
    """
    n = pixels.shape[0]
    if n <= max_samples:
        return pixels
    idx = rng.choice(n, size=max_samples, replace=False)
    return pixels[idx]


def dominant_colors_hex(path: Path) -> list[str]:
    """
    Return the K_DOMINANT most frequent colors as Web HEX strings like '#AABBCC'.

    Steps:
    1) Load + resize (cheap global structure)
    2) Flatten to list of RGB pixels
    3) k-means finds k cluster centers = "typical" colors
    4) Sort clusters by how many pixels landed in each (dominance)
    5) Convert centers to hex
    """
    rng = np.random.default_rng(RANDOM_STATE)
    arr = _load_rgb_array(path)
    arr = _resize_long_side(arr, MAX_SIDE)
    flat = arr.reshape(-1, 3).astype(np.float32)

    sample = _subsample_pixels(flat, MAX_SAMPLES, rng)
    kmeans = KMeans(
        n_clusters=K_DOMINANT,
        n_init="auto",
        random_state=RANDOM_STATE,
        max_iter=100,
    )
    labels = kmeans.fit_predict(sample)
    centers = kmeans.cluster_centers_

    # Count labels to rank "dominance"
    counts = np.bincount(labels, minlength=K_DOMINANT)
    order = np.argsort(-counts)

    hex_colors: list[str] = []
    for j in order:
        r, g, b = centers[j]
        # Clip in case of floating drift, then round to int
        r_i = int(np.clip(round(r), 0, 255))
        g_i = int(np.clip(round(g), 0, 255))
        b_i = int(np.clip(round(b), 0, 255))
        hex_colors.append(f"#{r_i:02X}{g_i:02X}{b_i:02X}")

    return hex_colors


def discover_images(folder: Path) -> list[Path]:
    """All common image extensions, sorted for stable CSV order."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
    paths = [p for p in folder.iterdir() if p.suffix.lower() in exts and p.is_file()]
    paths.sort(key=lambda p: p.name.lower())
    return paths


def run_serial(paths: Sequence[Path]) -> tuple[list[list[str]], float]:
    """
    Blocking serial loop: simplest mental model — process path[0], then path[1], ...
    elapsed = wall-clock time for the whole batch.
    """
    t0 = time.perf_counter()
    rows: list[list[str]] = []
    for p in paths:
        colors = dominant_colors_hex(p)
        rows.append([str(p.resolve())] + colors)
    elapsed = time.perf_counter() - t0
    return rows, elapsed


def _analyze_one_photo(path: Path) -> list[str]:
    """
    Top-level function used by ProcessPoolExecutor (must be picklable on macOS/spawn).

    Returns one row fragment: [path, c1..c5] as strings — we join with main process consistency.
    """
    colors = dominant_colors_hex(path)
    return [str(path.resolve())] + colors


def run_thread_pool(paths: Sequence[Path], workers: int) -> tuple[list[list[str]], float]:
    """
    ThreadPoolExecutor: submit one future per photo, up to `workers` run concurrently.

    When this helps vs hurts:
    - Helps when tasks spend time waiting (I/O) or in C extensions that release the GIL.
    - Multiple threads share one interpreter — lower overhead than processes.
    """
    t0 = time.perf_counter()
    rows: list[list[str]] = []
    # Use dict-preserving insertion order workaround: we'll collect as futures complete,
    # but assignment wants deterministic CSV aligned with sorted paths — reorder by path.
    pending: dict[Path, list[str]] = {}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(_analyze_one_photo, p): p for p in paths}
        for fut in as_completed(future_map):
            p = future_map[fut]
            pending[p] = fut.result()

    rows = [pending[p] for p in paths]
    elapsed = time.perf_counter() - t0
    return rows, elapsed


def run_process_pool(paths: Sequence[Path], workers: int) -> tuple[list[list[str]], float]:
    """
    ProcessPoolExecutor: each worker is a separate OS process.

    Costs: spawning processes + pickling arguments/results.
    Wins: bypasses GIL for pure Python; good when CPU work dominates and parallelizes well.

    On macOS, Python often uses 'spawn' — the guard `if __name__ == "__main__"` in the
    driver script is required so child processes don't re-import and re-run top-level code.
    """
    t0 = time.perf_counter()
    pending: dict[Path, list[str]] = {}

    # chunksize default 1 is fine here (each task is heavy)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(_analyze_one_photo, p): p for p in paths}
        for fut in as_completed(future_map):
            p = future_map[fut]
            pending[p] = fut.result()

    rows = [pending[p] for p in paths]
    elapsed = time.perf_counter() - t0
    return rows, elapsed


def write_results_csv(rows: Iterable[Sequence[str]], out_csv: Path) -> None:
    """Write canonical columns the Streamlit viewer expects."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filepath", "color_1", "color_2", "color_3", "color_4", "color_5"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(zip(fieldnames, row)))


def write_benchmark_csv(
    timings: dict[str, float],
    num_images: int,
    workers: int,
    out_csv: Path,
) -> None:
    """Optional small timing summary for reports."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seconds", "num_images", "pool_workers"])
        for mode in ("serial", "thread_pool", "process_pool"):
            w.writerow([mode, f"{timings[mode]:.4f}", num_images, workers])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dominant colors + concurrency benchmark (Assignment 3)")
    p.add_argument(
        "--photos-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "photos",
        help="Folder containing images (default: ./photos)",
    )
    p.add_argument(
        "--out-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "dominant_colors.csv",
        help="Output CSV for Streamlit (default: ./dominant_colors.csv)",
    )
    p.add_argument(
        "--benchmark-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmark_timings.csv",
        help="Optional timing summary CSV",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    photos_dir: Path = args.photos_dir
    if not photos_dir.is_dir():
        raise SystemExit(f"Photos folder not found: {photos_dir}\nRun: python download_photos.py")

    paths = discover_images(photos_dir)
    if len(paths) < 50:
        raise SystemExit(
            f"Need at least 50 images; found {len(paths)} in {photos_dir}.\n"
            "Run: python download_photos.py"
        )

    print(f"Found {len(paths)} images in {photos_dir}")

    # Run three strategies and record wall time for each full pass.
    rows_serial, t_serial = run_serial(paths)
    _, t_threads = run_thread_pool(paths, POOL_WORKERS)
    _, t_procs = run_process_pool(paths, POOL_WORKERS)

    timings = {
        "serial": t_serial,
        "thread_pool": t_threads,
        "process_pool": t_procs,
    }
    print("\n=== Wall-clock seconds (full folder) ===")
    for k, v in timings.items():
        print(f"  {k:15s} {v:.4f}s")

    # Same colors as timed serial pass (don't analyze the folder a fourth time).
    write_results_csv(rows_serial, args.out_csv)
    write_benchmark_csv(timings, len(paths), POOL_WORKERS, args.benchmark_csv)

    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.benchmark_csv}")


if __name__ == "__main__":
    main()
