//! Benchmark for many-to-many shape distances between 3D point clouds
//!
//! Scores every row cloud against every column cloud with the correspondence-free distances that
//! replaced mesh alignment: Chamfer, Hausdorff, Wasserstein-Procrustes and Gromov-Wasserstein.
//! Clouds pack once, outside the timed loop, centered and rotated onto their principal axes, and
//! every kind takes the best of the 8 sign flips of those axes. The nalgebra baseline packs the
//! same way with `SymmetricEigen` and searches the same flips by brute force. Between clouds of one
//! size the exact transport plan is an assignment, so the lapjv baseline runs NumKong's
//! Wasserstein-Procrustes alternation with `lapjv`'s assignments and nalgebra's SVD.
//! Gromov-Wasserstein has no Rust competitor.
//!
//! A `cuda`, `rocm` or `metal` build adds a group for each GPU in NUMWARS_DEVICES, named like
//! `shapes/chamfers/f16/256x256x32<cuda:0>`, over a 256 × 256 tile of clouds packed into unified
//! memory, each round synchronized and the first checked against NumKong's CPU kernel on the
//! leading rows.
//!
//! Run with:
//! ```bash
//! cargo bench --features bench_shapes --bench bench_shapes
//! NUMWARS_FILTER="shapes/chamfers" NUMWARS_SHAPE_POINTS=128 cargo bench --features bench_shapes
//! ```
//!
//! Benchmark naming: shapes/{kind}/{dtype}/{rows}x{columns}x{points}
//! Examples: shapes/chamfers/f32/8x8x32, shapes/gromovwassersteins/f16/8x8x32

use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput};
use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use numkong as nk;
use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
use numwars::{gpu_check, gpu_devices, GpuDevice, GPU_TOLERANCE};
use numwars::{try_spawn_pool, Settings};

/// Row and column clouds per call, the square tile NumKong's own benchmarks time.
const CLOUD_COUNT: usize = 8;

/// Row and column clouds per GPU call, the tile NumKong's own GPU benchmarks time, which a smaller
/// one leaves idle.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const GPU_CLOUD_COUNT: usize = 256;

/// Leading row clouds of a GPU tile checked against the CPU.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const CHECKED_ROWS: usize = 4;

// region: Operation Model

#[derive(Clone, Copy)]
enum ShapeKind {
    Chamfers,
    Hausdorffs,
    WassersteinProcrustes,
    GromovWassersteins,
}

impl ShapeKind {
    fn slug(self) -> &'static str {
        match self {
            ShapeKind::Chamfers => "chamfers",
            ShapeKind::Hausdorffs => "hausdorffs",
            ShapeKind::WassersteinProcrustes => "wassersteinprocrustes",
            ShapeKind::GromovWassersteins => "gromovwassersteins",
        }
    }
}

// endregion

// region: Baseline Implementations

/// Centers `cloud` on its centroid and rotates it onto its principal axes in descending spread,
/// as NumKong packs it.
fn baseline_pack<T: nk::NumberLike + Copy>(cloud: &[[T; 3]]) -> Vec<Vector3<f64>> {
    let points: Vec<Vector3<f64>> = cloud
        .iter()
        .map(|point| Vector3::from_fn(|axis, _| point[axis].to_f64()))
        .collect();
    let count = points.len() as f64;
    let centroid = points.iter().sum::<Vector3<f64>>() / count;
    let covariance = points
        .iter()
        .map(|point| (point - centroid) * (point - centroid).transpose())
        .sum::<Matrix3<f64>>()
        / count;
    let eigen = SymmetricEigen::new(covariance);
    let mut order = [0, 1, 2];
    order.sort_by(|&first, &second| eigen.eigenvalues[second].total_cmp(&eigen.eigenvalues[first]));
    let axes = Matrix3::from_columns(&order.map(|axis| eigen.eigenvectors.column(axis).into_owned()));
    points
        .iter()
        .map(|point| axes.transpose() * (point - centroid))
        .collect()
}

/// The mean and the largest distance from every point of `from` to its nearest point of `to`
/// flipped by `signs`.
fn baseline_nearest(from: &[Vector3<f64>], to: &[Vector3<f64>], signs: &Vector3<f64>) -> (f64, f64) {
    let (mut sum, mut largest) = (0.0, 0.0f64);
    for point in from {
        let squares = to
            .iter()
            .map(|other| (point - other.component_mul(signs)).norm_squared());
        let nearest = squares.fold(f64::INFINITY, f64::min).sqrt();
        sum += nearest;
        largest = largest.max(nearest);
    }
    (sum / from.len() as f64, largest)
}

/// Chamfer or Hausdorff distance between two packed clouds, the best of the 8 sign flips.
fn baseline_distance(kind: ShapeKind, a: &[Vector3<f64>], b: &[Vector3<f64>]) -> f64 {
    let flipped = |flip: usize| {
        let signs = Vector3::from_fn(|axis, _| if flip >> axis & 1 == 1 { -1.0 } else { 1.0 });
        // A flip is its own inverse, so the reverse direction flips `a` instead of `b`
        let (forward_mean, forward_largest) = baseline_nearest(a, b, &signs);
        let (reverse_mean, reverse_largest) = baseline_nearest(b, a, &signs);
        match kind {
            ShapeKind::Chamfers => (forward_mean + reverse_mean) / 2.0,
            _ => forward_largest.max(reverse_largest),
        }
    };
    (0..8).map(flipped).fold(f64::INFINITY, f64::min)
}

/// Wasserstein-Procrustes between two packed clouds of one size: from each of the 8 sign flips,
/// the optimal assignment alternates with the Kabsch fit of its pairs while the cost falls.
fn baseline_wasserstein_procrustes(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> f64 {
    let count = a.len();
    let mut squares = lapjv::Matrix::<f64>::zeros((count, count));
    let mut best = f64::INFINITY;
    for flip in 0..8 {
        let signs = Vector3::from_fn(|axis, _| if flip >> axis & 1 == 1 { -1.0 } else { 1.0 });
        let (mut rotation, mut cost) = (Matrix3::from_diagonal(&signs), f64::INFINITY);
        loop {
            for ((row, column), square) in squares.indexed_iter_mut() {
                *square = (a[row] - rotation * b[column]).norm_squared();
            }
            let (assignment, _) = lapjv::lapjv(&squares).expect("Assignment failed");
            let matched = assignment
                .iter()
                .enumerate()
                .map(|(row, &column)| squares[(row, column)])
                .sum::<f64>()
                / count as f64;
            if !(matched < cost) {
                break;
            }
            cost = matched;
            let covariance: Matrix3<f64> = assignment
                .iter()
                .enumerate()
                .map(|(row, &column)| b[column] * a[row].transpose())
                .sum();
            let svd = covariance.svd(true, true);
            let (left, right) = (svd.u.expect("Missing U"), svd.v_t.expect("Missing Vᵀ").transpose());
            // Like NumKong, each start stays among the rotations, or among the reflections, it began with
            let handedness = (signs.product() * (right * left.transpose()).determinant()).signum();
            rotation = right * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, handedness)) * left.transpose();
        }
        best = best.min(cost);
    }
    best.sqrt()
}

// endregion

// region: Data Generation

/// Standard-normal points through Box-Muller, like `standard_normal` in `bench.py`.
fn generate_point_cloud<T: nk::NumberLike>(rng: &mut impl Rng, count: usize) -> Vec<[T; 3]> {
    let mut normal = || {
        let (radius, angle) = (1.0 - rng.random::<f64>(), rng.random::<f64>());
        T::from_f64((-2.0 * radius.ln()).sqrt() * (std::f64::consts::TAU * angle).cos())
    };
    (0..count).map(|_| [normal(), normal(), normal()]).collect()
}

// endregion

// region: Per-Library Runs

fn run_numkong<T: nk::Shapes + Sync>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    kind: ShapeKind,
    rows: &[Vec<[T; 3]>],
    columns: &[Vec<[T; 3]>],
    threads: usize,
) {
    let row_slices: Vec<&[[T; 3]]> = rows.iter().map(Vec::as_slice).collect();
    let column_slices: Vec<&[[T; 3]]> = columns.iter().map(Vec::as_slice).collect();
    let mut pool = try_spawn_pool(threads);
    let mut pack = |slices: &[&[[T; 3]]]| match pool.as_mut() {
        Some(pool) => nk::ShapesPackedMatrix::<T>::new_parallel(slices, pool),
        None => nk::ShapesPackedMatrix::<T>::new(slices),
    };
    let row_pack = pack(&row_slices).expect("Failed to pack rows");
    let column_pack = pack(&column_slices).expect("Failed to pack columns");
    let mut distances = vec![T::Distance::default(); rows.len() * columns.len()];
    let stream = nk::Stream::default(nk::Capabilities::enabled_cpu());
    let points = rows.iter().chain(columns).map(Vec::len).max().unwrap_or(0);
    let workspace_bytes = match kind {
        ShapeKind::Chamfers => T::chamfers_workspace_size(points, points, stream.capabilities()),
        ShapeKind::Hausdorffs => Ok(0),
        ShapeKind::WassersteinProcrustes => {
            T::wassersteinprocrustes_workspace_size(points, points, stream.capabilities())
        }
        ShapeKind::GromovWassersteins => T::gromovwassersteins_workspace_size(points, points, stream.capabilities()),
    };
    let mut workspace = Vec::new_in(nk::UnifiedAllocator::new(&stream));
    workspace.resize(workspace_bytes.expect("Failed to size the workspace"), 0u8);
    group.bench_function("numkong", |bench| {
        bench.iter(|| {
            let columns = &column_pack;
            match (kind, pool.as_mut()) {
                (ShapeKind::Chamfers, None) => stream.scope(|scope| {
                    row_pack.chamfers_on(scope, columns, &mut distances, None, T::UNBOUNDED, &mut workspace)
                }),
                (ShapeKind::Chamfers, Some(pool)) => {
                    row_pack.chamfers_parallel(columns, &mut distances, None, T::UNBOUNDED, pool)
                }
                (ShapeKind::Hausdorffs, None) => row_pack.hausdorffs(columns, &mut distances, None, T::UNBOUNDED),
                (ShapeKind::Hausdorffs, Some(pool)) => {
                    row_pack.hausdorffs_parallel(columns, &mut distances, None, T::UNBOUNDED, pool)
                }
                (ShapeKind::WassersteinProcrustes, None) => stream.scope(|scope| {
                    row_pack.wassersteinprocrustes_on(scope, columns, &mut distances, None, &mut workspace)
                }),
                (ShapeKind::WassersteinProcrustes, Some(pool)) => {
                    row_pack.wassersteinprocrustes_parallel(columns, &mut distances, None, pool)
                }
                (ShapeKind::GromovWassersteins, None) => stream.scope(|scope| {
                    row_pack.gromovwassersteins_on(scope, columns, &mut distances, None, &mut workspace)
                }),
                (ShapeKind::GromovWassersteins, Some(pool)) => {
                    row_pack.gromovwassersteins_parallel(columns, &mut distances, None, pool)
                }
            }
            .expect("Shape distances failed");
            black_box(&distances);
        })
    });
}

/// Times `distance` from every row to every column cloud, both packed by `baseline_pack`.
fn run_baseline<T: nk::NumberLike + Copy>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    library: &str,
    rows: &[Vec<[T; 3]>],
    columns: &[Vec<[T; 3]>],
    distance: impl Fn(&[Vector3<f64>], &[Vector3<f64>]) -> f64,
) {
    let row_packs: Vec<_> = rows.iter().map(|cloud| baseline_pack(cloud)).collect();
    let column_packs: Vec<_> = columns.iter().map(|cloud| baseline_pack(cloud)).collect();
    let mut distances = vec![0.0f64; rows.len() * columns.len()];
    group.bench_function(library, |bench| {
        bench.iter(|| {
            for (row_distances, row) in distances.chunks_exact_mut(column_packs.len()).zip(&row_packs) {
                for (result, column) in row_distances.iter_mut().zip(&column_packs) {
                    *result = distance(row, column);
                }
            }
            black_box(&distances);
        })
    });
}

// endregion

// region: Benchmarks

fn bench_kind_dtype<T: nk::Shapes + nk::NumberLike + Copy + Sync>(
    c: &mut Criterion,
    settings: &Settings,
    kind: ShapeKind,
    dtype: &str,
) {
    let points = settings.shape_points;
    let name = format!("shapes/{}/{dtype}/{CLOUD_COUNT}x{CLOUD_COUNT}x{points}", kind.slug());
    if !settings.selects(&name) {
        return;
    }
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let mut clouds = || {
        let clouds = (0..CLOUD_COUNT).map(|_| generate_point_cloud::<T>(&mut rng, points));
        clouds.collect::<Vec<_>>()
    };
    let (rows, columns) = (clouds(), clouds());

    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements((CLOUD_COUNT * CLOUD_COUNT) as u64));
    run_numkong(&mut group, kind, &rows, &columns, settings.threads);
    match kind {
        ShapeKind::Chamfers | ShapeKind::Hausdorffs => run_baseline(&mut group, "nalgebra", &rows, &columns, |a, b| {
            baseline_distance(kind, a, b)
        }),
        ShapeKind::WassersteinProcrustes => {
            run_baseline(&mut group, "lapjv", &rows, &columns, baseline_wasserstein_procrustes)
        }
        ShapeKind::GromovWassersteins => {}
    }
    group.finish();
}

/// Workspace bytes `kind` takes between clouds of up to `points` points under `capabilities`.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn workspace_bytes<T: nk::Shapes>(kind: ShapeKind, points: usize, capabilities: nk::Capabilities) -> usize {
    match kind {
        ShapeKind::Chamfers => T::chamfers_workspace_size(points, points, capabilities),
        ShapeKind::Hausdorffs => Ok(0),
        ShapeKind::WassersteinProcrustes => T::wassersteinprocrustes_workspace_size(points, points, capabilities),
        ShapeKind::GromovWassersteins => T::gromovwassersteins_workspace_size(points, points, capabilities),
    }
    .expect("Failed to size the workspace")
}

/// Every pair of `rows` and `columns` scored by `kind` on `stream`, waiting for it.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn score_on<T: nk::Shapes, Rows: nk::Allocator, Columns: nk::Allocator>(
    kind: ShapeKind,
    stream: &nk::Stream,
    rows: &nk::ShapesPackedMatrix<T, Rows>,
    columns: &nk::ShapesPackedMatrix<T, Columns>,
    distances: &mut [T::Distance],
    workspace: &mut [u8],
) {
    stream
        .scope(|scope| match kind {
            ShapeKind::Chamfers => rows.chamfers_on(scope, columns, distances, None, T::UNBOUNDED, workspace),
            ShapeKind::Hausdorffs => rows.hausdorffs_on(scope, columns, distances, None, T::UNBOUNDED),
            ShapeKind::WassersteinProcrustes => {
                rows.wassersteinprocrustes_on(scope, columns, distances, None, workspace)
            }
            ShapeKind::GromovWassersteins => rows.gromovwassersteins_on(scope, columns, distances, None, workspace),
        })
        .expect("Shape distances failed");
}

/// `kind` over a tile of `T` clouds on each GPU, packed into unified memory, each round
/// synchronized and the first checked against NumKong's CPU kernel on the leading rows.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn bench_kind_dtype_gpu<T: nk::Shapes + nk::NumberLike + Copy + Sync>(
    c: &mut Criterion,
    settings: &Settings,
    devices: &[GpuDevice],
    kind: ShapeKind,
    dtype: &str,
) where
    T::Distance: Into<f64>,
{
    let points = settings.shape_points;
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let mut clouds = || {
        let clouds = (0..GPU_CLOUD_COUNT).map(|_| generate_point_cloud::<T>(&mut rng, points));
        clouds.collect::<Vec<_>>()
    };
    let (rows, columns) = (clouds(), clouds());
    let row_slices: Vec<&[[T; 3]]> = rows.iter().map(Vec::as_slice).collect();
    let column_slices: Vec<&[[T; 3]]> = columns.iter().map(Vec::as_slice).collect();
    let mut expected: Option<Vec<T::Distance>> = None;
    for device in devices {
        let name = format!(
            "shapes/{}/{dtype}/{GPU_CLOUD_COUNT}x{GPU_CLOUD_COUNT}x{points}{}",
            kind.slug(),
            device.label()
        );
        if !settings.selects(&name) {
            continue;
        }
        let expected = expected.get_or_insert_with(|| {
            let stream = nk::Stream::default(nk::Capabilities::enabled_cpu());
            let leading = nk::ShapesPackedMatrix::<T>::new(&row_slices[..CHECKED_ROWS]).expect("Failed to pack rows");
            let all = nk::ShapesPackedMatrix::<T>::new(&column_slices).expect("Failed to pack columns");
            let mut workspace = Vec::new_in(nk::UnifiedAllocator::new(&stream));
            workspace.resize(workspace_bytes::<T>(kind, points, stream.capabilities()), 0u8);
            let mut distances = vec![T::Distance::default(); CHECKED_ROWS * GPU_CLOUD_COUNT];
            score_on(kind, &stream, &leading, &all, &mut distances, &mut workspace);
            distances
        });
        let row_pack =
            nk::ShapesPackedMatrix::<T, _>::new_in(&row_slices, device.allocator()).expect("Failed to pack rows");
        let column_pack =
            nk::ShapesPackedMatrix::<T, _>::new_in(&column_slices, device.allocator()).expect("Failed to pack columns");
        let mut distances = Vec::new_in(device.allocator());
        distances.resize(GPU_CLOUD_COUNT * GPU_CLOUD_COUNT, T::Distance::default());
        let mut workspace = Vec::new_in(device.allocator());
        workspace.resize(workspace_bytes::<T>(kind, points, device.capabilities), 0u8);
        score_on(
            kind,
            &device.stream,
            &row_pack,
            &column_pack,
            &mut distances,
            &mut workspace,
        );
        let leading = &distances[..CHECKED_ROWS * GPU_CLOUD_COUNT];
        gpu_check(&name, leading, expected, GPU_CLOUD_COUNT, false, GPU_TOLERANCE)
            .unwrap_or_else(|error| panic!("{error}"));
        let mut group = c.benchmark_group(&name);
        group.throughput(Throughput::Elements((GPU_CLOUD_COUNT * GPU_CLOUD_COUNT) as u64));
        group.bench_function("numkong", |bench| {
            bench.iter(|| {
                score_on(
                    kind,
                    &device.stream,
                    &row_pack,
                    &column_pack,
                    &mut distances,
                    &mut workspace,
                );
                device.synchronize();
            })
        });
        group.finish();
    }
}

/// Every shape kind on each GPU over `f32` clouds, scored in `f64`, and `f16` clouds, scored in `f32`.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn bench_shapes_gpu(c: &mut Criterion, settings: &Settings, devices: &[GpuDevice]) {
    let kinds = [
        ShapeKind::Chamfers,
        ShapeKind::Hausdorffs,
        ShapeKind::WassersteinProcrustes,
        ShapeKind::GromovWassersteins,
    ];
    for kind in kinds {
        bench_kind_dtype_gpu::<f32>(c, settings, devices, kind, "f32");
        bench_kind_dtype_gpu::<nk::f16>(c, settings, devices, kind, "f16");
    }
}

/// Benchmark every shape kind over `f32` clouds, scored in `f64`, and `f16` clouds, scored in `f32`.
pub fn bench_shapes(c: &mut Criterion, settings: &Settings) {
    let kinds = [
        ShapeKind::Chamfers,
        ShapeKind::Hausdorffs,
        ShapeKind::WassersteinProcrustes,
        ShapeKind::GromovWassersteins,
    ];
    for kind in kinds {
        bench_kind_dtype::<f32>(c, settings, kind, "f32");
        bench_kind_dtype::<nk::f16>(c, settings, kind, "f16");
    }
}

// endregion

// region: Tests

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn baseline_ignores_rotation_and_translation() {
        let cloud = [
            [3.0f32, 0.5, 0.0],
            [-3.0, 0.0, 0.2],
            [0.0, 2.0, 0.0],
            [0.5, -2.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let moved = cloud.map(|[x, y, z]| [10.0 - y, x, z + 5.0]);
        let (a, b) = (baseline_pack(&cloud), baseline_pack(&moved));
        assert!(baseline_distance(ShapeKind::Chamfers, &a, &b) < 1e-5);
        assert!(baseline_distance(ShapeKind::Hausdorffs, &a, &b) < 1e-5);
    }

    #[test]
    fn baseline_hausdorff_bounds_chamfer() {
        let mut rng = StdRng::seed_from_u64(42);
        let a = baseline_pack(&generate_point_cloud::<f32>(&mut rng, 32));
        let b = baseline_pack(&generate_point_cloud::<f32>(&mut rng, 24));
        let chamfer = baseline_distance(ShapeKind::Chamfers, &a, &b);
        assert!(chamfer > 0.0 && chamfer <= baseline_distance(ShapeKind::Hausdorffs, &a, &b));
    }

    #[test]
    fn wasserstein_procrustes_baseline_matches_numkong() {
        nk::Capabilities::enabled_cpu().configure_thread_cpu().unwrap();
        let mut rng = StdRng::seed_from_u64(42);
        let a = generate_point_cloud::<f32>(&mut rng, 32);
        let b = generate_point_cloud::<f32>(&mut rng, 32);
        let row_pack = nk::ShapesPackedMatrix::<f32>::new(&[a.as_slice()]).unwrap();
        let column_pack = nk::ShapesPackedMatrix::<f32>::new(&[b.as_slice()]).unwrap();
        let mut numkong = [0.0f64];
        row_pack
            .wassersteinprocrustes(&column_pack, &mut numkong, None)
            .unwrap();
        let baseline = baseline_wasserstein_procrustes(&baseline_pack(&a), &baseline_pack(&b));
        assert!((baseline - numkong[0]).abs() < 1e-5, "{baseline} vs {}", numkong[0]);
    }
}

// endregion

// region: Main

fn main() {
    let settings = Settings::read("shapes");
    nk::Capabilities::enabled_cpu()
        .configure_thread_cpu()
        .expect("Failed to configure the thread");
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    let devices = gpu_devices(&settings);
    let mut criterion = numwars::configure_criterion(&settings);
    bench_shapes(&mut criterion, &settings);
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    bench_shapes_gpu(&mut criterion, &settings, &devices);
    criterion.final_summary();
}

// endregion
