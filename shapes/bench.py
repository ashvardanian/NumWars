#!/usr/bin/env python3
"""
Many-to-many shape distance benchmarks: NumKong vs Python alternatives.

Scores every row cloud against every column cloud with the correspondence-free distances that
replaced mesh alignment. Clouds pack once, outside the timed loop, centered and rotated onto their
principal axes, and every kind takes the best of the 8 sign flips of those axes:
- chamfers and hausdorffs: against SciPy's cKDTree over the same principal frames and flips
- wassersteinprocrustes: against SciPy's linear_sum_assignment alternated with orthogonal_procrustes,
  as between clouds of one size the exact transport plan is an assignment
- gromovwassersteins: against POT's gromov_wasserstein2 over the same distance matrices, from the 3 starts
  NumKong's Wasserstein-Procrustes reaches, with NumKong's step cap and stopping tolerance

A GPU NumKong build adds rows like `shapes/chamfers/numkong/f16/256x256x32<cuda:0>` for each GPU in
NUMWARS_DEVICES, over a 256 × 256 tile of clouds packed into its unified memory, each first round checked
against NumKong's CPU kernel on the leading rows.

Can be run with uv:
    uv run --with numkong,numpy,scipy,pot,tabulate shapes/bench.py

Or with traditional pip:
    pip install -e ".[shapes]"
    python shapes/bench.py
"""

import json
import sys
from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from numwars import (
    calculate_mps,
    gpu_check,
    gpu_devices,
    measure_average_duration,
    parse_numpy_dtype,
    print_results_table,
    print_settings,
    read_settings,
)

try:
    import numkong as nk
except ImportError:
    print("Error: numkong not found. Install with: pip install numkong")
    sys.exit(1)

try:
    import ot
except ImportError:
    ot = None

CLOUD_COUNT = 8
GPU_CLOUD_COUNT = 256
CHECKED_ROWS = 4
GPU_TOLERANCE = 1e-3
KINDS = ("chamfers", "hausdorffs", "wassersteinprocrustes", "gromovwassersteins")
SIGN_FLIPS = [np.array([-1.0 if flip >> axis & 1 else 1.0 for axis in range(3)]) for flip in range(8)]
GROMOV_STEPS = 32


@dataclass
class BenchmarkResult:
    workload: str
    library: str
    input_dtype: str
    output_dtype: str
    count: int
    points: int
    duration_secs: float
    primary_value: float
    clouds: int = CLOUD_COUNT
    device: str = ""


def build_clouds(points: int, dtype_str: str, rng: np.random.Generator, count: int = CLOUD_COUNT) -> list[np.ndarray]:
    """`count` standard-normal clouds of shape [points,3]."""
    return [rng.standard_normal((points, 3)).astype(parse_numpy_dtype(dtype_str)) for _ in range(count)]


def principal_frame(cloud: np.ndarray) -> np.ndarray:
    """Centers `cloud` and rotates it onto its principal axes in descending spread, as NumKong packs it."""
    centered = cloud.astype(np.float64) - cloud.astype(np.float64).mean(axis=0)
    _, eigenvectors = np.linalg.eigh(centered.T @ centered)
    return centered @ eigenvectors[:, ::-1]


def transport_tolerance(points: int) -> float:
    """`nk_shapes_transport_tolerance_` of NumKong's c/numkong/shapes.h for f16 and f32 inputs over `points`
    = n + m, relative to (r_a + r_b)², as the Python binding exposes none of the shapes bounds."""
    return 2 * points * 2.0**-51


def gromov_wasserstein_error_bound(dtype_str: str, points: int) -> float:
    """`nk_gromovwassersteins_error_bound` of c/numkong/shapes.h for f16 and f32 inputs, relative to (r_a + r_b)²."""
    roundoff = 2.0**-22 if dtype_str == "f16" else 2.0**-51
    return 4 * (points + 72) * roundoff + 6 * transport_tolerance(points)


def pack_error_bound(dtype_str: str) -> float:
    """`nk_shapes_pack_error_bound` of c/numkong/shapes.h: how far packing moves a point, relative to its radius."""
    return 2 * np.sqrt(3) * (2.0**-11 if dtype_str == "f16" else 2.0**-24)


def scipy_distance(workload: str, a: np.ndarray, b: np.ndarray, a_tree: cKDTree, b_tree: cKDTree) -> float:
    """Chamfer or Hausdorff distance between two principal frames, the best of the 8 sign flips."""
    best = np.inf
    for signs in SIGN_FLIPS:
        # A flip is its own inverse, so each direction flips the points it queries
        forward, reverse = b_tree.query(a * signs)[0], a_tree.query(b * signs)[0]
        if workload == "chamfers":
            best = min(best, (forward.mean() + reverse.mean()) / 2)
        else:
            best = min(best, max(forward.max(), reverse.max()))
    return best


def procrustes_alternation(a: np.ndarray, b: np.ndarray, signs: np.ndarray) -> tuple[float, np.ndarray]:
    """From the sign flip `signs` of two principal frames of one size, the optimal assignment alternates with
    the Procrustes fit of its pairs while the cost falls, returning the lowest mean squared cost and the
    columns its assignment matches to the rows of `a`."""
    rotation, cost, best_columns = np.diag(signs), np.inf, None
    while True:
        squares = cdist(a, b @ rotation, "sqeuclidean")
        rows, columns = linear_sum_assignment(squares)
        matched = squares[rows, columns].mean()
        if not matched < cost:
            break
        cost, best_columns = matched, columns
        rotation = orthogonal_procrustes(b[columns], a[rows])[0]
        # Like NumKong, each start stays among the rotations, or among the reflections, it began with
        if np.linalg.det(rotation) * signs.prod() < 0:
            left, _, right = np.linalg.svd(b[columns].T @ a[rows])
            rotation = left @ np.diag([1.0, 1.0, -1.0]) @ right
    return cost, best_columns


def scipy_wasserstein_procrustes(a: np.ndarray, b: np.ndarray) -> float:
    """Wasserstein-Procrustes between two principal frames of one size, the best alternation of the 8 sign flips."""
    return np.sqrt(min(procrustes_alternation(a, b, signs)[0] for signs in SIGN_FLIPS))


def gromov_starts(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """NumKong's Gromov-Wasserstein starts between two principal frames of one size: the product plan, then
    the best Wasserstein-Procrustes plans among the rotations and among the reflections."""
    count = len(a)
    starts = [np.full((count, count), 1 / count**2)]
    for parity in (1.0, -1.0):
        alternations = (procrustes_alternation(a, b, signs) for signs in SIGN_FLIPS if signs.prod() == parity)
        _, columns = min(alternations, key=lambda alternation: alternation[0])
        plan = np.zeros((count, count))
        plan[np.arange(count), columns] = 1 / count
        starts.append(plan)
    return starts


def pairwise(rows: list, columns: list, distance) -> np.ndarray:
    """The [rows,columns] matrix of `distance` from every row to every column."""
    return np.array([[distance(row, column) for column in columns] for row in rows])


def build_candidates(dtype_str: str, points: int, threads: int, rng: np.random.Generator) -> list[tuple]:
    """Every (workload, library, output dtype, callable) row over one tile of fresh clouds."""
    rows, columns = build_clouds(points, dtype_str, rng), build_clouds(points, dtype_str, rng)
    row_pack, column_pack = nk.shapes_pack(rows, threads=threads), nk.shapes_pack(columns, threads=threads)
    output_dtype = {"f32": "f64", "f16": "f32"}[dtype_str]
    out = np.empty((len(rows), len(columns)), dtype=parse_numpy_dtype(output_dtype))
    candidates = []
    for kind in KINDS:
        options = {"out": out, "threads": threads}
        if kind != "hausdorffs":
            size = getattr(nk, f"{kind}_workspace_size")(row_pack, column_pack, threads=threads)
            options["workspace"] = np.empty(size, np.uint8)
        call = partial(getattr(nk, f"{kind}_packed"), row_pack, column_pack, **options)
        candidates.append((kind, "NumKong", output_dtype, call))

    row_frames, column_frames = (
        [principal_frame(cloud) for cloud in rows],
        [principal_frame(cloud) for cloud in columns],
    )
    row_trees, column_trees = [cKDTree(frame) for frame in row_frames], [cKDTree(frame) for frame in column_frames]
    for kind in ("chamfers", "hausdorffs"):
        candidates.append(
            (
                kind,
                "SciPy",
                "f64",
                lambda kind=kind: pairwise(
                    list(zip(row_frames, row_trees)),
                    list(zip(column_frames, column_trees)),
                    lambda row, column: scipy_distance(kind, row[0], column[0], row[1], column[1]),
                ),
            )
        )
    # f16 packs round their points to f16, which can tip a pair into another local optimum
    if dtype_str == "f32":
        expected = np.asarray(nk.wassersteinprocrustes_packed(row_pack, column_pack))[0, 0]
        actual = scipy_wasserstein_procrustes(row_frames[0], column_frames[0])
        assert np.isclose(actual, expected, rtol=1e-6), f"SciPy {actual} vs NumKong {expected}"
    candidates.append(
        (
            "wassersteinprocrustes",
            "SciPy",
            "f64",
            lambda: pairwise(row_frames, column_frames, scipy_wasserstein_procrustes),
        )
    )
    if ot is not None:
        row_distances = [cdist(frame, frame) for frame in row_frames]
        column_distances = [cdist(frame, frame) for frame in column_frames]
        weights = np.full(points, 1 / points)
        expected = np.asarray(nk.gromovwassersteins_packed(row_pack, column_pack, threads=threads))
        radii = np.add.outer(np.asarray(row_pack.max_radii), np.asarray(column_pack.max_radii))
        # Both losses are Σᵢⱼₖₗ (Dxᵢₖ − Dyⱼₗ)² Pᵢⱼ Pₖₗ, so NumKong's gap tolerance is POT's tol_abs as is
        tolerances = radii**2 * transport_tolerance(2 * points)
        starts = {
            (row, column): gromov_starts(row_frames[row], column_frames[column])
            for row, column in np.ndindex(len(rows), len(columns))
        }

        def pot_loss(row: int, column: int) -> float:
            return min(
                ot.gromov.gromov_wasserstein2(
                    row_distances[row],
                    column_distances[column],
                    weights,
                    weights,
                    G0=start,
                    max_iter=GROMOV_STEPS,
                    tol_rel=0,
                    tol_abs=tolerances[row, column],
                )
                for start in starts[row, column]
            )

        # NumKong reports ½√loss, which packing moves by up to both clouds' point moves
        actual = 0.5 * np.sqrt(pairwise(range(len(rows)), range(len(columns)), pot_loss))
        loss_bounds = gromov_wasserstein_error_bound(dtype_str, 2 * points) * radii**2
        slack = 0.5 * np.sqrt(loss_bounds) + pack_error_bound(dtype_str) * radii
        assert np.all(actual >= expected - slack), f"POT undercuts NumKong by {np.max(expected - actual)}"
        candidates.append(
            (
                "gromovwassersteins",
                "POT",
                "f64",
                lambda: pairwise(range(len(rows)), range(len(columns)), pot_loss),
            )
        )
    return candidates


def benchmark_id(
    workload: str, library: str, input_dtype: str, points: int, clouds: int = CLOUD_COUNT, device: str = ""
) -> str:
    return f"shapes/{workload}/{library.lower()}/{input_dtype}/{clouds}x{clouds}x{points}{device}"


def benchmark_gpu(device, input_dtype: str, points: int, settings, rng: np.random.Generator) -> list[BenchmarkResult]:
    """NumKong's kinds on `device` over a tile of clouds packed into its unified memory, each first round
    checked against NumKong's CPU kernel on the leading rows."""
    names = {kind: benchmark_id(kind, "NumKong", input_dtype, points, GPU_CLOUD_COUNT, device.label) for kind in KINDS}
    if not any(map(settings.selects, names.values())):
        return []
    rows, columns = (build_clouds(points, input_dtype, rng, GPU_CLOUD_COUNT) for _ in range(2))
    host_columns = nk.shapes_pack(columns, threads=settings.threads)
    leading = nk.shapes_pack(rows[:CHECKED_ROWS], threads=settings.threads)
    unified = {"capabilities": device.capabilities, "stream": device.stream}
    row_pack = nk.shapes_pack(rows, threads=settings.threads).copy(**unified)
    column_pack = host_columns.copy(**unified)
    output_dtype = {"f32": "f64", "f16": "f32"}[input_dtype]
    out = nk.zeros((GPU_CLOUD_COUNT, GPU_CLOUD_COUNT), dtype=str(parse_numpy_dtype(output_dtype))).copy(**unified)
    results = []
    for kind, name in names.items():
        if not settings.selects(name):
            continue
        options = {"out": out, "stream": device.stream}
        if kind != "hausdorffs":
            size = getattr(nk, f"{kind}_workspace_size")(row_pack, column_pack)
            options["workspace"] = nk.zeros((size,), dtype="uint8").copy(**unified)

        def one_round(kind=kind, options=options):
            getattr(nk, f"{kind}_packed")(row_pack, column_pack, **options)
            nk.synchronize(device.capabilities, device.stream)

        if settings.output == "table":
            print(f"Benchmarking {name}")
        one_round()
        expected = getattr(nk, f"{kind}_packed")(leading, host_columns, threads=settings.threads)
        mismatch = gpu_check(name, np.asarray(out), expected, False, GPU_TOLERANCE)
        if mismatch:
            raise SystemExit(mismatch)
        duration = measure_average_duration(one_round, settings)
        count = GPU_CLOUD_COUNT * GPU_CLOUD_COUNT
        results.append(
            BenchmarkResult(
                workload=kind,
                library="NumKong",
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                count=count,
                points=points,
                duration_secs=duration,
                primary_value=calculate_mps(count, duration),
                clouds=GPU_CLOUD_COUNT,
                device=device.label,
            )
        )
    return results


def result_to_entry(result: BenchmarkResult) -> dict:
    return {
        "suite": "shapes",
        "workload": result.workload,
        "benchmark_id": benchmark_id(
            result.workload, result.library, result.input_dtype, result.points, result.clouds, result.device
        ),
        "library": result.library,
        "dtype": result.input_dtype,
        "input_dtype": result.input_dtype,
        "output_dtype": result.output_dtype,
        "display_signature": f"{result.input_dtype} \u2192 {result.output_dtype}",
        "count": result.count,
        "points": result.points,
        "primary_value": result.primary_value,
        "unit": "MP/s",
        "duration_secs": result.duration_secs,
    }


def main() -> None:
    settings = read_settings("shapes")
    if settings.output == "table":
        print_settings(settings)
    points = settings.shape_points
    count = CLOUD_COUNT * CLOUD_COUNT

    rng = np.random.default_rng(settings.seed)
    results = []
    for input_dtype in ("f32", "f16"):
        for workload, library, output_dtype, func in build_candidates(input_dtype, points, settings.threads, rng):
            if not settings.selects(benchmark_id(workload, library, input_dtype, points)):
                continue
            duration = measure_average_duration(func, settings)
            result = BenchmarkResult(
                workload=workload,
                library=library,
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                count=count,
                points=points,
                duration_secs=duration,
                primary_value=calculate_mps(count, duration),
            )
            results.append(result_to_entry(result))
    for device in gpu_devices(settings):
        for input_dtype in ("f32", "f16"):
            results.extend(map(result_to_entry, benchmark_gpu(device, input_dtype, points, settings, rng)))

    if settings.output == "json":
        json.dump({"results": results}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    if not results:
        print("No benchmarks matched the filter.")
        return

    table_rows = [
        {
            "benchmark": entry["benchmark_id"],
            "library": entry["library"],
            "signature": entry["display_signature"],
            "duration": f"{entry['duration_secs'] * 1e3:.3f} ms",
            "throughput": f"{entry['primary_value']:.2f} {entry['unit']}",
        }
        for entry in results
    ]
    print_results_table(table_rows)


if __name__ == "__main__":
    main()
