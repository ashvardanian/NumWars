//! Benchmark for MaxSim (ColBERT-style late-interaction) operations
//!
//! MaxSim computes: score = Sigma_i max_j dot(q_i, d_j)
//! Used in ColBERT and other late-interaction retrieval models.
//!
//! Competitors:
//! - numkong (MaxSimPackedMatrix::score on pre-packed tensors)
//! - ndarray (matmul-based: Q × Dᵀ, then a row-wise max and sum)
//!
//! Run with:
//! ```bash
//! cargo bench --features bench_maxsim --bench bench_maxsim
//! NUMWARS_FILTER="f16|bf16|f32" cargo bench --features bench_maxsim
//! ```
//!
//! Benchmark naming: maxsim/{dtype}
//! Examples: maxsim/f32, maxsim/bf16, maxsim/f16

use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput};
use ndarray::Array2;
use numkong::prelude::*;
use numkong::{bf16, f16, Capabilities, MaxSim, MaxSimPackedMatrix, NumberLike};
use rand::rngs::StdRng;
use rand::SeedableRng;

use numwars::{random_values, Settings};

// region: Per-Library Run Traits

trait RunNumKong: Sized {
    fn run(
        _group: &mut BenchmarkGroup<'_, WallTime>,
        _query_vectors: &[Self],
        _document_vectors: &[Self],
        _qc: usize,
        _dc: usize,
        _dim: usize,
    ) {
    }
}

fn run_numkong<T: MaxSim + Clone>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    query_vectors: &[T],
    document_vectors: &[T],
    qc: usize,
    dc: usize,
    dim: usize,
) {
    let query_tensor = Tensor::<T>::from_slice(query_vectors, &[qc, dim]).expect("Failed to create query tensor");
    let document_tensor =
        Tensor::<T>::from_slice(document_vectors, &[dc, dim]).expect("Failed to create document tensor");
    let packed_queries = MaxSimPackedMatrix::<T>::new(&query_tensor.view()).expect("Failed to pack queries");
    let packed_documents = MaxSimPackedMatrix::<T>::new(&document_tensor.view()).expect("Failed to pack documents");
    group.bench_function("numkong", |bench| {
        bench.iter(|| black_box(packed_queries.score(&packed_documents).expect("scoring failed")))
    });
}

impl<T: MaxSim + Clone> RunNumKong for T {
    fn run(
        group: &mut BenchmarkGroup<'_, WallTime>,
        query_vectors: &[Self],
        document_vectors: &[Self],
        qc: usize,
        dc: usize,
        dim: usize,
    ) {
        run_numkong(group, query_vectors, document_vectors, qc, dc, dim);
    }
}

trait RunNdarray: Sized {
    fn run(
        _group: &mut BenchmarkGroup<'_, WallTime>,
        _query_vectors: &[Self],
        _document_vectors: &[Self],
        _qc: usize,
        _dc: usize,
        _dim: usize,
    ) {
    }
}

impl RunNdarray for f32 {
    fn run(
        group: &mut BenchmarkGroup<'_, WallTime>,
        query_vectors: &[f32],
        document_vectors: &[f32],
        qc: usize,
        dc: usize,
        dim: usize,
    ) {
        let query_matrix =
            Array2::from_shape_vec((qc, dim), query_vectors.to_vec()).expect("Failed to build query matrix");
        let document_matrix =
            Array2::from_shape_vec((dc, dim), document_vectors.to_vec()).expect("Failed to build document matrix");
        let mut scores_matrix = Array2::<f32>::zeros((qc, dc));
        group.bench_function("ndarray", |bench| {
            bench.iter(|| {
                ndarray::linalg::general_mat_mul(1.0, &query_matrix, &document_matrix.t(), 0.0, &mut scores_matrix);
                let total: f32 = scores_matrix
                    .rows()
                    .into_iter()
                    .map(|row| row.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                    .sum();
                black_box(total)
            })
        });
    }
}

impl RunNdarray for f16 {}
impl RunNdarray for bf16 {}

// endregion

// region: Generic Helpers

fn bench_maxsim_dtype<T>(c: &mut Criterion, settings: &Settings, dtype: &str)
where
    T: NumberLike + RunNumKong + RunNdarray + 'static,
{
    let name = format!("maxsim/{dtype}");
    if !settings.selects(&name) {
        return;
    }

    let (query_count, document_count, dimension) = (settings.dims_height, settings.dims_width, settings.dims_depth);

    let mut group = c.benchmark_group(name);
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let query_vectors: Vec<T> = random_values(&mut rng, query_count * dimension, -1.0, 1.0);
    let document_vectors: Vec<T> = random_values(&mut rng, document_count * dimension, -1.0, 1.0);
    group.throughput(Throughput::Elements(
        (2 * query_count * document_count * dimension) as u64,
    ));

    <T as RunNumKong>::run(
        &mut group,
        &query_vectors,
        &document_vectors,
        query_count,
        document_count,
        dimension,
    );
    <T as RunNdarray>::run(
        &mut group,
        &query_vectors,
        &document_vectors,
        query_count,
        document_count,
        dimension,
    );

    group.finish();
}

// endregion

// region: Benchmarks

/// Benchmark MaxSim scoring.
pub fn bench_maxsim(c: &mut Criterion, settings: &Settings) {
    bench_maxsim_dtype::<f32>(c, settings, "f32");
    bench_maxsim_dtype::<bf16>(c, settings, "bf16");
    bench_maxsim_dtype::<f16>(c, settings, "f16");
}

// endregion

// region: Main

fn main() {
    let settings = Settings::read("maxsim");
    Capabilities::enabled_cpu()
        .configure_thread_cpu()
        .expect("Failed to configure the thread");
    let mut criterion = numwars::configure_criterion(&settings);
    bench_maxsim(&mut criterion, &settings);
    criterion.final_summary();
}

// endregion
