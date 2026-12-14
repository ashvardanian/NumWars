//! Benchmark for ragged scaled-dot-product attention
//!
//! Computes O = softmax(Q K^T / sqrt(d)) V for a single ragged segment with NUMWARS_HEADS_QUERY
//! query heads over NUMWARS_HEADS_SHARED key-value heads, comparing NumKong's pre-packed KV-cache
//! kernels against a composed candle CPU pipeline (matmul -> softmax -> matmul, the mainstream Rust
//! shape — candle's fused flash-attention exists only for CUDA).
//!
//! Competitors:
//! - numkong (AttentionPackedMatrix::attention on pre-packed KV)
//! - candle (candle-core matmul + candle-nn softmax_last_dim)
//!
//! A `cuda`, `rocm` or `metal` build adds a group for each GPU in NUMWARS_DEVICES and each dtype
//! NumKong's attention takes on that GPU, named like `attention/bf16<cuda:0>`. Its operands are
//! random and live in unified memory, every round synchronizes the stream, and the first round is
//! compared with NumKong's CPU attention on the leading queries. On CUDA the BF16 and F16 groups
//! race a cuBLASLt composition shaped like candle's: `Q × Kᵀ` per head, a softmax kernel, then
//! `P × V` per head; on Metal they race candle's own composition on the same device. Neither takes
//! grouped heads, so both read each key-value head repeated for the query heads sharing it.
//!
//! Run with:
//! ```bash
//! cargo bench --features bench_attention --bench bench_attention
//! NUMWARS_FILTER="bf16|i8" cargo bench --features bench_attention
//! ```
//!
//! Benchmark naming: attention/{dtype}
//! Examples: attention/f32, attention/bf16, attention/i8

#[cfg(feature = "cuda")]
use std::ffi::{c_void, CString};
use std::hint::black_box;

use candle_core::{DType, Device, Tensor as CandleTensor};
use criterion::measurement::WallTime;
use criterion::{BenchmarkGroup, Criterion, Throughput};
#[cfg(feature = "cuda")]
use cudarc::{cublaslt::sys::cudaDataType, driver::result as driver};
use numkong as nk;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[cfg(feature = "cuda")]
use numwars::devices::cuda::{self, CublasLtGemm, CublasLtLayout, CublasLtTypes};
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
use numwars::{gpu_check, gpu_devices, GpuDevice, GpuScalar, Vendor, GPU_TOLERANCE};
use numwars::{random_values, try_spawn_pool, Settings};

/// Input ranges with the spread of the Python suite's `0.3 × standard_normal` and `integers(-32, 32)`.
const FLOATS: (f32, f32) = (-0.5, 0.5);
const SIGNED: (f32, f32) = (-32.0, 32.0);

// region: Per-library runs

fn run_numkong<T: nk::Attention + nk::NumberLike>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    range: (f32, f32),
    settings: &Settings,
) {
    let (kv_length, head_dim, query_count) = (settings.dims_height, settings.dims_width, settings.dims_depth);
    let (row_width, kv_width) = (settings.heads_query * head_dim, settings.heads_shared * head_dim);
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let mut random = |rows: usize, width: usize| {
        let data: Vec<T> = random_values(&mut rng, rows * width, range.0, range.1);
        nk::Tensor::<T>::from_slice(&data, &[rows, width]).expect("Failed to create the operand")
    };
    let queries = random(query_count, row_width);
    let (keys, values) = (random(kv_length, kv_width), random(kv_length, kv_width));
    let mut outputs = nk::Tensor::<f32>::zeros(&[query_count, row_width]).expect("Failed to allocate the outputs");
    let kv_offsets = [0u32, kv_length as u32];
    let query_offsets = [0u32, query_count as u32];

    // Bidirectional, like candle's unmasked softmax
    match try_spawn_pool(settings.threads) {
        Some(mut pool) => {
            let cache = nk::AttentionPackedMatrix::<T>::new_parallel(
                &keys.view(),
                &values.view(),
                head_dim,
                &kv_offsets,
                None,
                &mut pool,
            )
            .expect("Failed to pack the KV cache");
            group.bench_function("numkong", |b| {
                b.iter(|| {
                    cache
                        .attention_parallel_into(
                            black_box(&queries.view()),
                            &query_offsets,
                            None,
                            usize::MAX,
                            usize::MAX,
                            &mut outputs,
                            &mut pool,
                        )
                        .expect("Attention failed");
                    black_box(&outputs);
                })
            });
        }
        None => {
            let cache = nk::AttentionPackedMatrix::<T>::new(&keys.view(), &values.view(), head_dim, &kv_offsets, None)
                .expect("Failed to pack the KV cache");
            group.bench_function("numkong", |b| {
                b.iter(|| {
                    cache
                        .attention_into(
                            black_box(&queries.view()),
                            &query_offsets,
                            None,
                            usize::MAX,
                            usize::MAX,
                            &mut outputs,
                        )
                        .expect("Attention failed");
                    black_box(&outputs);
                })
            });
        }
    }
}

fn run_candle(group: &mut BenchmarkGroup<'_, WallTime>, dtype: DType, settings: &Settings) {
    let (kv_length, head_dim, query_count) = (settings.dims_height, settings.dims_width, settings.dims_depth);
    let (heads, kv_heads) = (settings.heads_query, settings.heads_shared);
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(settings.seed.into());
    let mut random = |heads: usize, rows: usize| {
        let data: Vec<f32> = random_values(&mut rng, heads * rows * head_dim, FLOATS.0, FLOATS.1);
        CandleTensor::from_vec(data, (1, heads, rows, head_dim), &device)
            .and_then(|t| t.to_dtype(dtype))
            .expect("Failed to create the operand")
    };
    let queries = random(heads, query_count);
    // candle's matmul takes no grouped heads, so each key-value head repeats per query head.
    let mut repeated = || {
        let shared = (1, kv_heads, heads / kv_heads, kv_length, head_dim);
        random(kv_heads, kv_length)
            .unsqueeze(2)
            .and_then(|t| t.broadcast_as(shared)?.reshape((1, heads, kv_length, head_dim)))
            .expect("Failed to repeat the key-value heads")
    };
    let (keys, values) = (repeated(), repeated());
    let scale = 1.0 / (head_dim as f64).sqrt();

    group.bench_function("candle", |b| {
        b.iter(|| {
            let scores = black_box(&queries)
                .matmul(&keys.transpose(2, 3).expect("transpose failed"))
                .and_then(|t| t.affine(scale, 0.0))
                .expect("Q K^T failed");
            let weights = candle_nn::ops::softmax_last_dim(&scores).expect("softmax failed");
            let outputs = weights.matmul(&values).expect("P V failed");
            black_box(outputs)
        })
    });
}

// endregion

// region: Benchmarks

/// Scalar operations of one call: `Q × Kᵀ` and `P × V` each cost
/// 2 · heads · queries · keys · depth, counting query heads.
fn attention_operations(settings: &Settings) -> u64 {
    (4 * settings.heads_query * settings.dims_depth * settings.dims_height * settings.dims_width) as u64
}

fn bench_attention_dtype(
    c: &mut Criterion,
    settings: &Settings,
    dtype: &str,
    run: impl FnOnce(&mut BenchmarkGroup<'_, WallTime>),
) {
    let name = format!("attention/{dtype}");
    if !settings.selects(&name) {
        return;
    }

    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(attention_operations(settings)));
    run(&mut group);
    group.finish();
}

/// Benchmark ragged scaled-dot-product attention.
pub fn bench_attention(c: &mut Criterion, settings: &Settings) {
    // candle's CPU matmul fans out over the global rayon pool, which would compare a many-core
    // run against single-threaded peers. Must be set before the pool is first used.
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        std::env::set_var("RAYON_NUM_THREADS", settings.threads.to_string());
    }

    // candle's CPU backend has no BF16 matmul ("unsupported dtype BF16 for op matmul"),
    // so it competes only in the F16 and F32 groups.
    bench_attention_dtype(c, settings, "bf16", |group| {
        run_numkong::<nk::bf16>(group, FLOATS, settings);
    });
    bench_attention_dtype(c, settings, "f16", |group| {
        run_numkong::<nk::f16>(group, FLOATS, settings);
        run_candle(group, DType::F16, settings);
    });
    bench_attention_dtype(c, settings, "e4m3", |group| {
        run_numkong::<nk::e4m3>(group, FLOATS, settings);
    });
    bench_attention_dtype(c, settings, "i8", |group| {
        run_numkong::<i8>(group, SIGNED, settings);
    });
    bench_attention_dtype(c, settings, "f32", |group| {
        run_candle(group, DType::F32, settings);
    });
}

// endregion

// region: GPU Rows

/// Leading queries a GPU result's first round is compared on.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const CHECKED_ROWS: usize = 16;

/// The spacing of each precision the softmax weights are rounded to before `P × V`, at 1: BF16 for
/// `bf16`, F16 for `f16`, E4M3 for `e4m3` as SM120 rounds them for its native MMAs, and the 1/255
/// steps of the U8 weights `i8` quantizes to.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const BF16_EPSILON: f64 = 1.0 / 128.0;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const F16_EPSILON: f64 = 1.0 / 1024.0;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const E4M3_EPSILON: f64 = 1.0 / 8.0;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const U8_EPSILON: f64 = 1.0 / 255.0;

/// Relative error a GPU attention row may show against the CPU's when each rounds its softmax
/// weights to a precision of spacing `epsilon`, the rounding the dots suite grants a rival's output:
/// twice the spacing, or the summation tolerance if larger.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn rounded_tolerance(epsilon: f64) -> f64 {
    GPU_TOLERANCE.max(2.0 * epsilon)
}

/// The rival's softmax between its two cuBLASLt products, over each row of scores in place and in
/// the input precision, as candle's CPU composition keeps them: BF16 when `BRAIN` is set, else F16.
#[cfg(feature = "cuda")]
const SOFTMAX: &str = r#"
__device__ float widen(unsigned short bits) {
#if BRAIN
    return __uint_as_float((unsigned)bits << 16);
#else
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
#endif
}
__device__ unsigned short narrow(float value) {
#if BRAIN
    unsigned bits = __float_as_uint(value);
    return (unsigned short)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
#else
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
#endif
}
__device__ float reduce(float value, bool maximum, float *shared) {
    for (int offset = 16; offset; offset >>= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, value, offset);
        value = maximum ? fmaxf(value, other) : value + other;
    }
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
    __syncthreads();
    value = shared[0];
    for (unsigned warp = 1; warp < blockDim.x / 32; ++warp)
        value = maximum ? fmaxf(value, shared[warp]) : value + shared[warp];
    __syncthreads();
    return value;
}
extern "C" __global__ void softmax(unsigned short *scores, unsigned long long columns, float scale) {
    __shared__ float shared[32];
    unsigned short *row = scores + blockIdx.x * columns;
    float maximum = -3.4e38f, sum = 0;
    for (unsigned long long column = threadIdx.x; column < columns; column += blockDim.x)
        maximum = fmaxf(maximum, widen(row[column]));
    maximum = reduce(maximum, true, shared);
    for (unsigned long long column = threadIdx.x; column < columns; column += blockDim.x)
        sum += __expf((widen(row[column]) - maximum) * scale);
    float const inverse = 1 / reduce(sum, false, shared);
    for (unsigned long long column = threadIdx.x; column < columns; column += blockDim.x)
        row[column] = narrow(__expf((widen(row[column]) - maximum) * scale) * inverse);
}
"#;

/// A rival added to a GPU group, given the queries, keys, values, depth and the CPU's leading rows.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
type Rival<T> =
    fn(&mut BenchmarkGroup<'_, WallTime>, &str, &GpuDevice, [&nk::Tensor<T, nk::UnifiedAllocator>; 3], usize, &[f32]);

/// NumKong's CPU attention for the leading queries against every key, the reference each GPU
/// row's first round is compared with.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn cpu_leading_rows<T: GpuScalar + nk::Attention>(
    [queries, keys, values]: [&nk::Tensor<T, nk::UnifiedAllocator>; 3],
    depth: usize,
) -> Vec<f32> {
    let (rows, width, key_count) = (
        queries.shape()[0].min(CHECKED_ROWS),
        queries.shape()[1],
        keys.shape()[0],
    );
    let leading =
        nk::Tensor::<T>::from_slice(&queries.as_slice()[..rows * width], &[rows, width]).expect("Failed to copy");
    let cache = nk::AttentionPackedMatrix::<T>::new(keys, values, depth, &[0, key_count as u32], None)
        .expect("Failed to pack on the CPU");
    let outputs = cache.attention(&leading, &[0, rows as u32], None, usize::MAX, usize::MAX);
    outputs.expect("CPU attention failed").as_slice().to_vec()
}

/// Adds the cuBLASLt composition, `Q × Kᵀ` per head, the softmax kernel, then `P × V` per head,
/// all in the input precision, to `group` as `cublaslt`, marking a first round off `expected`.
#[cfg(feature = "cuda")]
fn bench_cublaslt<T: GpuScalar + nk::NumberLike>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    [queries, keys, values]: [&nk::Tensor<T, nk::UnifiedAllocator>; 3],
    depth: usize,
    expected: &[f32],
) {
    let Some(CublasLtTypes {
        input, compute, scale, ..
    }) = cuda::cublaslt_types::<T>()
    else {
        return;
    };
    let types = CublasLtTypes {
        input,
        output: input,
        compute,
        scale,
    };
    let (query_count, width, key_count) = (queries.shape()[0], queries.shape()[1], keys.shape()[0]);
    let heads = width / depth;
    let scores_layout = CublasLtLayout {
        rows: query_count,
        columns: key_count,
        depth,
        b_transposed: true,
        row_strides: [width, width, key_count],
        batches: heads,
        batch_strides: [depth, depth, query_count * key_count],
    };
    let outputs_layout = CublasLtLayout {
        rows: query_count,
        columns: depth,
        depth: key_count,
        b_transposed: false,
        row_strides: [key_count, width, width],
        batches: heads,
        batch_strides: [query_count * key_count, depth, depth],
    };
    let gemms = CublasLtGemm::new(device, types, scores_layout)
        .and_then(|scores| Ok((scores, CublasLtGemm::new(device, types, outputs_layout)?)));
    let (scores_gemm, outputs_gemm) = match gemms {
        Ok(gemms) => gemms,
        Err(error) => return println!("{name}/cublaslt is unavailable: {error}"),
    };
    let brain = (input == cudaDataType::CUDA_R_16BF) as u8;
    let ptx = cudarc::nvrtc::compile_ptx(format!("#define BRAIN {brain}\n{SOFTMAX}")).expect("NVRTC failed");
    let image = CString::new(ptx.to_src()).expect("PTX holds no zero bytes");
    let module = unsafe { driver::module::load_data(image.as_ptr().cast()) }.expect("Failed to load the softmax");
    let entry = CString::new("softmax").expect("A plain name");
    let softmax = unsafe { driver::module::get_function(module, entry) }.expect("No softmax in the module");
    let mut scores = nk::Tensor::<T, _>::zeros_in(&[heads * query_count, key_count], device.allocator())
        .expect("Failed to allocate");
    let mut outputs =
        nk::Tensor::<T, _>::zeros_in(&[query_count, width], device.allocator()).expect("Failed to allocate");
    let launch = |scores: &mut nk::Tensor<T, nk::UnifiedAllocator>,
                  outputs: &mut nk::Tensor<T, nk::UnifiedAllocator>| {
        scores_gemm.launch(queries, keys, scores);
        let (target, columns, scale) = (scores.as_mut_ptr(), key_count as u64, 1.0 / (depth as f32).sqrt());
        let mut arguments = [
            (&target as *const *mut T).cast_mut().cast::<c_void>(),
            (&columns as *const u64).cast_mut().cast(),
            (&scale as *const f32).cast_mut().cast(),
        ];
        let blocks = (heads * query_count) as u32;
        unsafe {
            driver::launch_kernel(
                softmax,
                (blocks, 1, 1),
                (256, 1, 1),
                0,
                device.stream.as_raw().cast(),
                &mut arguments,
            )
        }
        .expect("Failed to launch the softmax");
        outputs_gemm.launch(scores, values, outputs);
        device.synchronize();
    };
    launch(&mut scores, &mut outputs);
    let found: Vec<f64> = outputs.as_slice()[..expected.len()]
        .iter()
        .map(|value| value.to_f64())
        .collect();
    // The rival rounds its scores, weights and outputs to its input precision.
    let tolerance = rounded_tolerance(if brain == 1 { BF16_EPSILON } else { F16_EPSILON });
    if let Err(error) = gpu_check(&format!("{name}/cublaslt"), &found, expected, width, false, tolerance) {
        println!("✗ {error}");
    }
    group.bench_function("cublaslt", |bench| bench.iter(|| launch(&mut scores, &mut outputs)));
    unsafe { driver::module::unload(module) }.expect("Failed to unload the softmax");
}

/// Adds candle's composition on the same Metal device, `Q × Kᵀ` per head, a softmax, then `P × V`
/// per head, all in the input precision as on the CPU, to `group` as `candle`, marking a first
/// round off `expected`.
#[cfg(feature = "metal")]
fn bench_candle<T: GpuScalar + nk::NumberLike>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    [queries, keys, values]: [&nk::Tensor<T, nk::UnifiedAllocator>; 3],
    depth: usize,
    expected: &[f32],
) {
    let dtype = match T::DTYPE {
        <nk::bf16 as GpuScalar>::DTYPE => DType::BF16,
        <nk::f16 as GpuScalar>::DTYPE => DType::F16,
        _ => return,
    };
    let metal = match Device::new_metal(device.ordinal) {
        Ok(metal) => metal,
        Err(error) => return println!("{name}/candle is unavailable: {error}"),
    };
    let width = queries.shape()[1];
    let heads = width / depth;
    // The unified `[tokens, heads × depth]` operands, as candle's `[1, heads, tokens, depth]`.
    let heads_first = |tensor: &nk::Tensor<T, nk::UnifiedAllocator>| {
        let values: Vec<f32> = tensor.as_slice().iter().map(|value| value.to_f32()).collect();
        CandleTensor::from_vec(values, (1, tensor.shape()[0], heads, depth), &metal)
            .and_then(|tensor| tensor.transpose(1, 2)?.contiguous()?.to_dtype(dtype))
    };
    let operands = heads_first(queries).and_then(|q| Ok((q, heads_first(keys)?, heads_first(values)?)));
    let (queries, keys, values) = match operands {
        Ok(operands) => operands,
        Err(error) => return println!("{name}/candle is unavailable: {error}"),
    };
    let scale = 1.0 / (depth as f64).sqrt();
    let launch = || -> candle_core::Result<CandleTensor> {
        let scores = queries.matmul(&keys.transpose(2, 3)?)?.affine(scale, 0.0)?;
        let outputs = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&values)?;
        metal.synchronize()?;
        Ok(outputs)
    };
    let found = launch().and_then(|outputs| {
        let rows = expected.len() / width;
        let outputs = outputs
            .transpose(1, 2)?
            .narrow(1, 0, rows)?
            .contiguous()?
            .flatten_all()?;
        outputs.to_dtype(DType::F32)?.to_vec1::<f32>()
    });
    let found = match found {
        Ok(found) => found,
        Err(error) => return println!("{name}/candle is unavailable: {error}"),
    };
    // The rival rounds its scores, weights and outputs to its input precision.
    let tolerance = rounded_tolerance(if dtype == DType::BF16 {
        BF16_EPSILON
    } else {
        F16_EPSILON
    });
    if let Err(error) = gpu_check(&format!("{name}/candle"), &found, expected, width, false, tolerance) {
        println!("✗ {error}");
    }
    group.bench_function("candle", |bench| {
        bench.iter(|| launch().expect("candle failed on Metal"))
    });
}

/// `tensor`, `[rows, heads × depth]`, with each head repeated `repeats` times, for the rivals that
/// take no grouped heads.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn repeat_heads<'device, T: GpuScalar>(
    device: &'device GpuDevice,
    tensor: &nk::Tensor<T, nk::UnifiedAllocator>,
    depth: usize,
    repeats: usize,
) -> nk::Tensor<T, nk::UnifiedAllocator<'device>> {
    let shape = [tensor.shape()[0], tensor.shape()[1] * repeats];
    let heads = tensor.as_slice().chunks(depth);
    let repeated: Vec<T> = heads
        .flat_map(|head| std::iter::repeat_n(head, repeats).flatten().copied())
        .collect();
    nk::Tensor::<T, _>::from_slice_in(&repeated, &shape, device.allocator()).expect("Failed to allocate")
}

/// Adds the rival of `device`'s vendor to `group`: cuBLASLt on CUDA and candle on Metal, while no
/// softmax kernel is written for hipBLASLt.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
fn bench_rival<T: GpuScalar + nk::NumberLike>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    operands: [&nk::Tensor<T, nk::UnifiedAllocator>; 3],
    depth: usize,
    expected: &[f32],
) {
    match device.vendor {
        #[cfg(feature = "cuda")]
        Vendor::Cuda => bench_cublaslt(group, name, device, operands, depth, expected),
        Vendor::Rocm => println!("{name}/hipblaslt is unavailable: no softmax kernel runs between its products"),
        #[cfg(feature = "metal")]
        Vendor::Metal => bench_candle(group, name, device, operands, depth, expected),
        #[allow(unreachable_patterns)]
        _ => unreachable!("devices open only for the vendors this build compiled"),
    }
}

/// The group of `T` on each GPU: NumKong's bidirectional attention over random operands in
/// unified memory, each round synchronized and the first marked when it strays from the CPU.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn bench_attention_gpu<T: GpuScalar + nk::Attention>(
    c: &mut Criterion,
    settings: &Settings,
    devices: &[GpuDevice],
    dtype: &str,
    tolerance: f64,
    rival: Option<Rival<T>>,
) {
    let (key_count, depth, query_count) = (settings.dims_height, settings.dims_width, settings.dims_depth);
    let (width, kv_width) = (settings.heads_query * depth, settings.heads_shared * depth);
    let seed = u64::from(settings.seed);
    for device in devices {
        let name = format!("attention/{dtype}{}", device.label());
        if !settings.selects(&name) {
            continue;
        }
        let queries = device.random::<T>(&[query_count, width], seed);
        let keys = device.random::<T>(&[key_count, kv_width], seed + 1);
        let values = device.random::<T>(&[key_count, kv_width], seed + 2);
        let Some(key_values) = device.attention_pack(&keys, &values, depth) else {
            println!("{name} is unavailable: NumKong has no GPU attention for {dtype}");
            continue;
        };
        let query_offsets = nk::Tensor::<u32, _>::from_slice_in(&[0, query_count as u32], &[2], device.allocator())
            .expect("Failed to allocate");
        let mut outputs =
            nk::Tensor::<f32, _>::zeros_in(&[query_count, width], device.allocator()).expect("Failed to allocate");
        let launch = |outputs: &mut nk::Tensor<f32, nk::UnifiedAllocator>| {
            device
                .attention(&queries, &key_values, &query_offsets, outputs)
                .expect("No GPU attention");
            device.synchronize();
        };
        launch(&mut outputs);
        let operands = [&queries, &keys, &values];
        let expected = cpu_leading_rows(operands, depth);
        if let Err(error) = gpu_check(&name, outputs.as_slice(), &expected, width, false, tolerance) {
            println!("✗ {error}");
        }
        let mut group = c.benchmark_group(&name);
        group.throughput(Throughput::Elements(attention_operations(settings)));
        group.bench_function("numkong", |bench| bench.iter(|| launch(&mut outputs)));
        if let Some(rival) = rival {
            let repeats = settings.heads_query / settings.heads_shared;
            let (keys, values) = (
                repeat_heads(device, &keys, depth, repeats),
                repeat_heads(device, &values, depth, repeats),
            );
            rival(&mut group, &name, device, [&queries, &keys, &values], depth, &expected);
        }
        group.finish();
    }
}

/// Every dtype NumKong's GPU attention takes, on each GPU; the vendor's rival races the 16-bit floats.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
fn bench_attention_gpus(c: &mut Criterion, settings: &Settings, devices: &[GpuDevice]) {
    let bf16_tolerance = rounded_tolerance(BF16_EPSILON);
    bench_attention_gpu::<nk::bf16>(
        c,
        settings,
        devices,
        "bf16",
        bf16_tolerance,
        Some(bench_rival::<nk::bf16>),
    );
    let f16_tolerance = rounded_tolerance(F16_EPSILON);
    bench_attention_gpu::<nk::f16>(c, settings, devices, "f16", f16_tolerance, Some(bench_rival::<nk::f16>));
    bench_attention_gpu::<nk::e4m3>(c, settings, devices, "e4m3", rounded_tolerance(E4M3_EPSILON), None);
    bench_attention_gpu::<i8>(c, settings, devices, "i8", rounded_tolerance(U8_EPSILON), None);
}

// endregion

// region: Main

fn main() {
    let settings = Settings::read("attention");
    nk::Capabilities::enabled_cpu()
        .configure_thread_cpu()
        .expect("Failed to configure the thread");
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    let devices = gpu_devices(&settings);
    let mut criterion = numwars::configure_criterion(&settings);
    bench_attention(&mut criterion, &settings);
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    bench_attention_gpus(&mut criterion, &settings, &devices);
    criterion.final_summary();
}

// endregion
