//! Benchmark for reduction operations
//!
//! Compares NumKong vs baseline Rust implementations, ndarray, polars and argminmax for
//! reduction operations: sum with sum of squares, min and max with their indices, and row-wise norms.
//!
//! Run with:
//! ```bash
//! cargo bench --features bench_reduce --bench bench_reduce
//! NUMWARS_FILTER="moments|minmax" cargo bench --features bench_reduce
//! ```
//!
//! Benchmark naming: reduce/{operation}/{dtype}
//! Examples: reduce/moments/f32, reduce/minmax/u8, reduce/row_norms/f64

use std::hint::black_box;
use std::iter::Sum;
use std::ops::AddAssign;

use argminmax::ArgMinMax;
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput};
use ndarray::{Array1, Array2};
use num_traits::Float;
use numkong::reduce::SumSqToF64;
use numkong::{bf16, f16, Capabilities, FloatLike, MomentsOps, NumberLike, ReduceMinMax, ReduceMoments, Tensor};
use polars::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;

use numwars::{random_values, Settings};

/// Input ranges matching the Python suite's `build_vector` and `build_matrix`.
const FLOATS: (f32, f32) = (-1.0, 1.0);
const UNSIGNED: (f32, f32) = (0.0, 255.0);

// region: Operation Model

#[derive(Clone, Copy)]
enum ReduceOp {
    Moments,
    MinMax,
}

impl ReduceOp {
    fn slug(self) -> &'static str {
        match self {
            ReduceOp::Moments => "moments",
            ReduceOp::MinMax => "minmax",
        }
    }
}

// endregion

// region: Baseline Kernels

/// The sum and the sum of squares, the pair NumKong's `reduce_moments` returns.
fn baseline_moments<T: Float>(data: &[T]) -> (T, T) {
    data.iter().fold((T::zero(), T::zero()), |(sum, sumsq), &value| {
        (sum + value, sumsq + value * value)
    })
}

/// The indices of the first smallest and the first largest element.
fn baseline_minmax<T: Copy + PartialOrd>(data: &[T]) -> (usize, usize) {
    let (mut smallest, mut largest) = (0, 0);
    for (index, value) in data.iter().enumerate() {
        if *value < data[smallest] {
            smallest = index;
        }
        if *value > data[largest] {
            largest = index;
        }
    }
    (smallest, largest)
}

fn baseline_row_norms_float<T: Float + Sum>(data: &[T], output: &mut [T], batch_size: usize, ndim: usize) {
    for row in 0..batch_size {
        let row_data = &data[row * ndim..(row + 1) * ndim];
        output[row] = row_data.iter().map(|&v| v * v).sum::<T>().sqrt();
    }
}

// endregion

// region: Per-Library Run Traits

trait RunBaseline: Sized {
    fn run(_op: ReduceOp, _group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self]) {}
}

impl RunBaseline for f32 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32]) {
        match op {
            ReduceOp::Moments => {
                group.bench_function("baseline", |bench| bench.iter(|| black_box(baseline_moments(data))));
            }
            ReduceOp::MinMax => {
                group.bench_function("baseline", |bench| bench.iter(|| black_box(baseline_minmax(data))));
            }
        }
    }
}

impl RunBaseline for f64 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64]) {
        match op {
            ReduceOp::Moments => {
                group.bench_function("baseline", |bench| bench.iter(|| black_box(baseline_moments(data))));
            }
            ReduceOp::MinMax => {
                group.bench_function("baseline", |bench| bench.iter(|| black_box(baseline_minmax(data))));
            }
        }
    }
}

impl RunBaseline for u8 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[u8]) {
        match op {
            ReduceOp::Moments => {
                group.bench_function("baseline", |bench| {
                    bench.iter(|| {
                        let (mut sum, mut sumsq): (u64, u64) = (0, 0);
                        for &v in data {
                            sum += v as u64;
                            sumsq += v as u64 * v as u64;
                        }
                        black_box((sum, sumsq))
                    })
                });
            }
            ReduceOp::MinMax => {
                group.bench_function("baseline", |bench| bench.iter(|| black_box(baseline_minmax(data))));
            }
        }
    }
}

impl RunBaseline for bf16 {}

trait RunNumKong: Sized {
    fn run(_op: ReduceOp, _group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self]) {}
}

impl<T: ReduceMoments + ReduceMinMax> RunNumKong for T {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[Self]) {
        let stride = std::mem::size_of::<T>();
        match op {
            ReduceOp::Moments => {
                group.bench_function("numkong", |bench| {
                    bench.iter(|| black_box(T::reduce_moments(data, stride).expect("reduce_moments failed")))
                });
            }
            ReduceOp::MinMax => {
                group.bench_function("numkong", |bench| {
                    bench.iter(|| black_box(T::reduce_minmax(data, stride).expect("reduce_minmax failed")))
                });
            }
        }
    }
}

trait RunArgMinMax: Sized {
    fn run(_op: ReduceOp, _group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self]) {}
}

impl RunArgMinMax for f32 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32]) {
        if let ReduceOp::MinMax = op {
            group.bench_function("argminmax", |bench| bench.iter(|| black_box(data.argminmax())));
        }
    }
}

impl RunArgMinMax for f64 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64]) {
        if let ReduceOp::MinMax = op {
            group.bench_function("argminmax", |bench| bench.iter(|| black_box(data.argminmax())));
        }
    }
}

impl RunArgMinMax for u8 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[u8]) {
        if let ReduceOp::MinMax = op {
            group.bench_function("argminmax", |bench| bench.iter(|| black_box(data.argminmax())));
        }
    }
}

impl RunArgMinMax for bf16 {}

trait RunNdarray: Sized {
    fn run(_op: ReduceOp, _group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self]) {}
}

impl RunNdarray for f32 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32]) {
        let array = Array1::from_vec(data.to_vec());
        if let ReduceOp::Moments = op {
            group.bench_function("ndarray", |bench| {
                bench.iter(|| black_box((array.sum(), array.dot(&array))))
            });
        }
    }
}

impl RunNdarray for f64 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64]) {
        let array = Array1::from_vec(data.to_vec());
        if let ReduceOp::Moments = op {
            group.bench_function("ndarray", |bench| {
                bench.iter(|| black_box((array.sum(), array.dot(&array))))
            });
        }
    }
}

impl RunNdarray for u8 {}
impl RunNdarray for bf16 {}

trait RunPolars: Sized {
    fn run(_op: ReduceOp, _group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self]) {}
}

impl RunPolars for f32 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32]) {
        let chunked = Float32Chunked::from_slice("data".into(), data);
        // Values only: `arg_min` and `arg_max` need a Polars feature this build leaves off
        if let ReduceOp::MinMax = op {
            group.bench_function("polars", |bench| {
                bench.iter(|| black_box((chunked.min(), chunked.max())))
            });
        }
    }
}

impl RunPolars for f64 {
    fn run(op: ReduceOp, group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64]) {
        let chunked = Float64Chunked::from_slice("data".into(), data);
        // Values only: `arg_min` and `arg_max` need a Polars feature this build leaves off
        if let ReduceOp::MinMax = op {
            group.bench_function("polars", |bench| {
                bench.iter(|| black_box((chunked.min(), chunked.max())))
            });
        }
    }
}

impl RunPolars for u8 {}
impl RunPolars for bf16 {}

// endregion

// region: Generic Helpers

fn bench_reduce_op_dtype<T>(c: &mut Criterion, settings: &Settings, op: ReduceOp, dtype: &str, range: (f32, f32))
where
    T: NumberLike + RunBaseline + RunNumKong + RunNdarray + RunPolars + RunArgMinMax + 'static,
{
    let name = format!("reduce/{}/{}", op.slug(), dtype);
    if !settings.selects(&name) {
        return;
    }

    let size = settings.batch_size();
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Bytes((size * std::mem::size_of::<T>()) as u64));

    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let data: Vec<T> = random_values(&mut rng, size, range.0, range.1);
    <T as RunBaseline>::run(op, &mut group, &data);
    <T as RunNumKong>::run(op, &mut group, &data);
    <T as RunNdarray>::run(op, &mut group, &data);
    <T as RunPolars>::run(op, &mut group, &data);
    <T as RunArgMinMax>::run(op, &mut group, &data);

    group.finish();
}

// endregion

// region: Benchmarks

pub fn bench_moments(c: &mut Criterion, settings: &Settings) {
    bench_reduce_op_dtype::<f32>(c, settings, ReduceOp::Moments, "f32", FLOATS);
    bench_reduce_op_dtype::<f64>(c, settings, ReduceOp::Moments, "f64", FLOATS);
    bench_reduce_op_dtype::<u8>(c, settings, ReduceOp::Moments, "u8", UNSIGNED);
    bench_reduce_op_dtype::<bf16>(c, settings, ReduceOp::Moments, "bf16", FLOATS);
}

pub fn bench_minmax(c: &mut Criterion, settings: &Settings) {
    bench_reduce_op_dtype::<f32>(c, settings, ReduceOp::MinMax, "f32", FLOATS);
    bench_reduce_op_dtype::<f64>(c, settings, ReduceOp::MinMax, "f64", FLOATS);
    bench_reduce_op_dtype::<u8>(c, settings, ReduceOp::MinMax, "u8", UNSIGNED);
    bench_reduce_op_dtype::<bf16>(c, settings, ReduceOp::MinMax, "bf16", FLOATS);
}

trait RunRowNorms: Clone + 'static {
    fn bench_all(group: &mut BenchmarkGroup<'_, WallTime>, data: &[Self], batch_size: usize, ndim: usize);
}

trait RunRowNormsNdarray: Clone + 'static {
    fn bench_ndarray(_group: &mut BenchmarkGroup<'_, WallTime>, _data: &[Self], _batch_size: usize, _ndim: usize) {}
}

fn bench_row_norms_ndarray<T: Float + Sum + Clone + 'static>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    data: &[T],
    batch_size: usize,
    ndim: usize,
) {
    let matrix = Array2::<T>::from_shape_vec((batch_size, ndim), data.to_vec()).unwrap();
    let mut output = vec![T::zero(); batch_size];
    group.bench_function("ndarray", |bench| {
        bench.iter(|| {
            for (i, row) in matrix.rows().into_iter().enumerate() {
                output[i] = row.dot(&row).sqrt();
            }
            black_box(&output);
        })
    });
}

impl RunRowNormsNdarray for f32 {
    fn bench_ndarray(group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32], batch_size: usize, ndim: usize) {
        bench_row_norms_ndarray(group, data, batch_size, ndim);
    }
}

impl RunRowNormsNdarray for f64 {
    fn bench_ndarray(group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64], batch_size: usize, ndim: usize) {
        bench_row_norms_ndarray(group, data, batch_size, ndim);
    }
}

impl RunRowNormsNdarray for bf16 {}
impl RunRowNormsNdarray for f16 {}

impl RunRowNorms for f32 {
    fn bench_all(group: &mut BenchmarkGroup<'_, WallTime>, data: &[f32], batch_size: usize, ndim: usize) {
        let mut output = vec![0.0f32; batch_size];
        group.bench_function("baseline", |bench| {
            bench.iter(|| {
                baseline_row_norms_float(data, &mut output, batch_size, ndim);
                black_box(&output);
            })
        });
        bench_row_norms_numkong(group, data, batch_size, ndim);
        f32::bench_ndarray(group, data, batch_size, ndim);
    }
}

impl RunRowNorms for f64 {
    fn bench_all(group: &mut BenchmarkGroup<'_, WallTime>, data: &[f64], batch_size: usize, ndim: usize) {
        let mut output = vec![0.0f64; batch_size];
        group.bench_function("baseline", |bench| {
            bench.iter(|| {
                baseline_row_norms_float(data, &mut output, batch_size, ndim);
                black_box(&output);
            })
        });
        bench_row_norms_numkong(group, data, batch_size, ndim);
        f64::bench_ndarray(group, data, batch_size, ndim);
    }
}

fn bench_row_norms_mini<T>(group: &mut BenchmarkGroup<'_, WallTime>, data: &[T], batch_size: usize, ndim: usize)
where
    T: FloatLike + ReduceMoments + Clone + 'static,
    T::SumOutput: Clone + Default + AddAssign,
    T::SumSqOutput: Clone + Default + AddAssign + SumSqToF64,
{
    let mut output = vec![0.0f32; batch_size];
    group.bench_function("baseline", |bench| {
        bench.iter(|| {
            for row in 0..batch_size {
                let s = &data[row * ndim..(row + 1) * ndim];
                output[row] = s
                    .iter()
                    .map(|v| {
                        let f = v.to_f32();
                        f * f
                    })
                    .sum::<f32>()
                    .sqrt();
            }
            black_box(&output);
        })
    });
    bench_row_norms_numkong(group, data, batch_size, ndim);
}

/// Times NumKong's `norm_axis_into` over the rows, into f64 norms, as `nk.norm(axis=1)` does.
fn bench_row_norms_numkong<T>(group: &mut BenchmarkGroup<'_, WallTime>, data: &[T], batch_size: usize, ndim: usize)
where
    T: ReduceMoments + Clone + 'static,
    T::SumOutput: Clone + Default + AddAssign,
    T::SumSqOutput: Clone + Default + AddAssign + SumSqToF64,
{
    let matrix = Tensor::<T>::from_slice(data, &[batch_size, ndim]).expect("Failed to create the matrix");
    let mut norms = Tensor::<f64>::zeros(&[batch_size]).expect("Failed to allocate the norms");
    group.bench_function("numkong", |bench| {
        bench.iter(|| {
            matrix
                .norm_axis_into(1, false, &mut norms)
                .expect("norm_axis_into failed");
            black_box(&norms);
        })
    });
}

impl RunRowNorms for bf16 {
    fn bench_all(group: &mut BenchmarkGroup<'_, WallTime>, data: &[bf16], batch_size: usize, ndim: usize) {
        bench_row_norms_mini(group, data, batch_size, ndim);
    }
}

impl RunRowNorms for f16 {
    fn bench_all(group: &mut BenchmarkGroup<'_, WallTime>, data: &[f16], batch_size: usize, ndim: usize) {
        bench_row_norms_mini(group, data, batch_size, ndim);
    }
}

fn bench_row_norms_dtype<T: RunRowNorms + NumberLike>(c: &mut Criterion, settings: &Settings, dtype: &str) {
    let name = format!("reduce/row_norms/{dtype}");
    if !settings.selects(&name) {
        return;
    }

    let (batch_size, ndim) = (settings.batch_size(), settings.dims);
    let total_elements = batch_size * ndim;
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Bytes((total_elements * std::mem::size_of::<T>()) as u64));
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let data: Vec<T> = random_values(&mut rng, total_elements, FLOATS.0, FLOATS.1);

    T::bench_all(&mut group, &data, batch_size, ndim);
    group.finish();
}

pub fn bench_row_norms(c: &mut Criterion, settings: &Settings) {
    bench_row_norms_dtype::<f32>(c, settings, "f32");
    bench_row_norms_dtype::<f64>(c, settings, "f64");
    bench_row_norms_dtype::<bf16>(c, settings, "bf16");
    bench_row_norms_dtype::<f16>(c, settings, "f16");
}

// endregion

// region: Tests

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn baseline_moments_correctness() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(baseline_moments(&data), (10.0, 30.0));
    }

    #[test]
    fn baseline_minmax_takes_first_extremes() {
        assert_eq!(baseline_minmax(&[3u8, 1, 7, 1, 7]), (1, 2));
    }

    #[test]
    fn baseline_row_norms_float_correctness() {
        // 2 rows of 2 elements: [3, 4] and [5, 12]
        let data = vec![3.0f32, 4.0, 5.0, 12.0];
        let mut norms = vec![0.0f32; 2];
        baseline_row_norms_float(&data, &mut norms, 2, 2);
        assert!((norms[0] - 5.0).abs() < 1e-6);
        assert!((norms[1] - 13.0).abs() < 1e-6);
    }
}

// endregion

// region: Main

fn main() {
    let settings = Settings::read("reduce");
    Capabilities::enabled_cpu()
        .configure_thread_cpu()
        .expect("Failed to configure the thread");
    let mut criterion = numwars::configure_criterion(&settings);
    bench_moments(&mut criterion, &settings);
    bench_minmax(&mut criterion, &settings);
    bench_row_norms(&mut criterion, &settings);
    criterion.final_summary();
}

// endregion
