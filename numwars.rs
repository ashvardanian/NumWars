//! Shared harness for the NumWars Rust suites. Mirrors `numwars.py`.
//!
//! Variable                Default  Meaning
//! NUMWARS_FILTER          none     Regex over benchmark names, or a substring if not a regex
//! NUMWARS_SEED            42       32-bit seed for random inputs, or `random`
//! NUMWARS_WARMUP          1s       Warm-up per benchmark, like `200ms` or `1s`
//! NUMWARS_TIME_LIMIT      10s      Measurement time per benchmark, like `200ms` or `10s`
//! NUMWARS_BATCH_PER_CORE  2048     Items per call, times the threads: elements, rows, points
//! NUMWARS_THREADS         1        Threads for NumKong and competitors, `0` for all cores
//! NUMWARS_DIMS            1536     Vector length
//! NUMWARS_DIMS_HEIGHT     1024     Rows of `C = A × Bᵀ` in GEMM-shaped suites
//! NUMWARS_DIMS_WIDTH      128      Columns of `C = A × Bᵀ` in GEMM-shaped suites
//! NUMWARS_DIMS_DEPTH      1536     Shared dimension of `A` and `B` in GEMM-shaped suites
//! NUMWARS_HEADS_QUERY     32       Query heads in the attention suite
//! NUMWARS_HEADS_SHARED    8        Key-value heads, a divisor of `NUMWARS_HEADS_QUERY`
//! NUMWARS_SHAPE_POINTS    32       Points per cloud in the shape-distance suite
//! NUMWARS_DEVICES         probed   GPUs in GPU suites, like `cuda:0,cuda:1`, `rocm:0` or `metal:0`, one row per device
//! NUMWARS_SAMPLE_SIZE     50       Criterion samples per benchmark

// Feature unification can switch on `ndarray/blas` for every binary in a `--features all` build,
// so the OpenBLAS provider must be linked wherever it is enabled.
#[cfg(feature = "blas-src")]
extern crate blas_src;
#[cfg(feature = "openblas-src")]
extern crate openblas_src;

use std::env;
#[cfg(feature = "openblas-src")]
use std::ffi::c_int;
use std::hash::{BuildHasher, Hasher};
use std::time::Duration;

use criterion::Criterion;
#[cfg(feature = "forkunion")]
use forkunion as fu;
use numkong as nk;
#[cfg(feature = "rand")]
use rand::RngExt;

// region: Environment variables

/// Reads `name`, or `None` when it is unset or empty.
pub fn env_text(name: &str) -> Option<String> {
    env::var(name).ok().filter(|text| !text.is_empty())
}

/// Reads `name` through `parse`, or `fallback` when unset or empty; exits with status 1 if it does not parse.
pub fn env_parsed<T>(name: &str, fallback: T, parse: impl FnOnce(&str) -> Option<T>, expected: &str) -> T {
    let Some(text) = env_text(name) else {
        return fallback;
    };
    parse(&text).unwrap_or_else(|| {
        eprintln!("{name}=\"{text}\" does not parse, expected {expected}");
        std::process::exit(1)
    })
}

/// Reads a positive count like `128`, or `fallback` when unset or empty; exits if it does not parse.
pub fn env_count(name: &str, fallback: usize) -> usize {
    env_parsed(name, fallback, parse_count, "a positive count")
}

/// Reads a duration like `200ms` or `10s`, or `fallback` when unset or empty; exits if it does not parse.
pub fn env_duration(name: &str, fallback: Duration) -> Duration {
    env_parsed(name, fallback, parse_duration, "a duration like 200ms or 10s")
}

/// Reads a 32-bit seed or `random`, or `fallback` when unset or empty; exits if it does not parse.
pub fn env_seed(name: &str, fallback: u32) -> u32 {
    env_parsed(name, fallback, parse_seed, "an unsigned integer or random")
}

/// Parses a 32-bit unsigned integer, or `random` as 32 bits from the OS entropy source.
pub fn parse_seed(text: &str) -> Option<u32> {
    if text == "random" {
        return Some(std::hash::RandomState::new().build_hasher().finish() as u32);
    }
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok()).flatten()
}

/// Parses a thread count like `8`, or `0` as every available core.
pub fn parse_threads(text: &str) -> Option<usize> {
    match text {
        "0" => Some(std::thread::available_parallelism().map_or(1, usize::from)),
        _ => parse_count(text),
    }
}

/// Parses a positive whole number in ASCII digits, like `128`; zero is `None`.
pub fn parse_count(text: &str) -> Option<usize> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok()).flatten().filter(|&count| count != 0)
}

/// Parses a duration like `200ms` or `10s`; a bare number, a fraction or zero is `None`.
pub fn parse_duration(text: &str) -> Option<Duration> {
    match text.strip_suffix("ms") {
        Some(count) => parse_count(count).map(|count| Duration::from_millis(count as u64)),
        None => parse_count(text.strip_suffix('s')?).map(|count| Duration::from_secs(count as u64)),
    }
}

/// Spells a duration the way `parse_duration` reads it: `1s`, `1500ms`.
pub fn spell_duration(duration: Duration) -> String {
    let milliseconds = duration.as_millis();
    match milliseconds % 1000 {
        0 => format!("{}s", milliseconds / 1000),
        _ => format!("{milliseconds}ms"),
    }
}

// endregion

// region: Settings

/// Suites that put rows on a GPU, and so accept `NUMWARS_DEVICES`.
pub const GPU_SUITES: [&str; 4] = ["dots", "similarities", "attention", "shapes"];

/// Every `NUMWARS_*` setting, read once at the top of `main` and passed down. Mirrors the Python
/// `Settings` field for field, plus `sample_size`.
pub struct Settings {
    pub devices: Option<Vec<(Vendor, usize)>>,
    pub filter: String,
    pub filter_pattern: Option<regex::Regex>,
    pub seed: u32,
    pub warmup: Duration,
    pub time_limit: Duration,
    pub batch_per_core: usize,
    pub threads: usize,
    pub dims: usize,
    pub dims_height: usize,
    pub dims_width: usize,
    pub dims_depth: usize,
    pub heads_query: usize,
    pub heads_shared: usize,
    pub shape_points: usize,
    pub sample_size: usize,
}

impl Settings {
    /// Reads every `NUMWARS_*` variable `suite` uses, exiting with status 1 on the first that does
    /// not parse, and prints each as "- Name: value".
    pub fn read(suite: &str) -> Self {
        let devices = env_text("NUMWARS_DEVICES").map(|selection| {
            let mut selectors = Vec::new();
            for item in selection.split(',') {
                let selector = Vendor::ALL.into_iter().find_map(|vendor| {
                    let digits = item.strip_prefix(vendor.prefix())?.strip_prefix(':')?;
                    let digits = digits.bytes().all(|byte| byte.is_ascii_digit()).then_some(digits)?;
                    Some((vendor, digits.parse().ok()?))
                });
                let Some(selector) = selector else {
                    eprintln!("NUMWARS_DEVICES takes selectors such as cuda:0, rocm:0 or metal:0");
                    std::process::exit(1)
                };
                // A repeated selector would name two rows identically, so the first wins.
                if !selectors.contains(&selector) {
                    selectors.push(selector);
                }
            }
            selectors
        });
        if devices.is_some() && !GPU_SUITES.contains(&suite) {
            eprintln!("NUMWARS_DEVICES is unsupported by the {suite} suite, which has no GPU rows");
            std::process::exit(1);
        }
        if devices.is_some() && !cfg!(any(feature = "cuda", feature = "rocm", feature = "metal")) {
            eprintln!("NUMWARS_DEVICES needs the {suite} suite built with the `cuda`, `rocm` or `metal` feature");
            std::process::exit(1);
        }
        let filter = env_text("NUMWARS_FILTER").unwrap_or_default();
        let settings = Settings {
            devices,
            filter_pattern: (!filter.is_empty()).then(|| regex::Regex::new(&filter).ok()).flatten(),
            filter,
            seed: env_seed("NUMWARS_SEED", 42),
            warmup: env_duration("NUMWARS_WARMUP", Duration::from_secs(1)),
            time_limit: env_duration("NUMWARS_TIME_LIMIT", Duration::from_secs(10)),
            batch_per_core: env_count("NUMWARS_BATCH_PER_CORE", 2048),
            threads: env_parsed("NUMWARS_THREADS", 1, parse_threads, "a count, 0 for all cores"),
            dims: env_count("NUMWARS_DIMS", 1536),
            dims_height: env_count("NUMWARS_DIMS_HEIGHT", 1024),
            dims_width: env_count("NUMWARS_DIMS_WIDTH", 128),
            dims_depth: env_count("NUMWARS_DIMS_DEPTH", 1536),
            heads_query: env_count("NUMWARS_HEADS_QUERY", 32),
            heads_shared: env_count("NUMWARS_HEADS_SHARED", 8),
            shape_points: env_count("NUMWARS_SHAPE_POINTS", 32),
            sample_size: env_count("NUMWARS_SAMPLE_SIZE", 50),
        };
        if !settings.heads_query.is_multiple_of(settings.heads_shared) {
            let shared = settings.heads_shared;
            eprintln!("NUMWARS_HEADS_SHARED=\"{shared}\" does not parse, expected a divisor of NUMWARS_HEADS_QUERY");
            std::process::exit(1);
        }
        settings.print();
        settings
    }

    /// Prints every setting as "- Name: value", in the grammar it is read in.
    pub fn print(&self) {
        if let Some(devices) = &self.devices {
            let selectors: Vec<String> = devices
                .iter()
                .map(|(vendor, ordinal)| format!("{}:{ordinal}", vendor.prefix()))
                .collect();
            println!("- Devices: {}", selectors.join(","));
        }
        println!("- Seed: {}", self.seed);
        println!(
            "- Filter: {}",
            if self.filter.is_empty() { "none" } else { &self.filter }
        );
        println!("- Warm-up: {}", spell_duration(self.warmup));
        println!("- Time limit: {}", spell_duration(self.time_limit));
        println!("- Batch per core: {}", self.batch_per_core);
        println!("- Threads: {}", self.threads);
        println!("- Dims: {}", self.dims);
        println!("- Dims height: {}", self.dims_height);
        println!("- Dims width: {}", self.dims_width);
        println!("- Dims depth: {}", self.dims_depth);
        println!("- Heads query: {}", self.heads_query);
        println!("- Heads shared: {}", self.heads_shared);
        println!("- Shape points: {}", self.shape_points);
        println!("- Sample size: {}", self.sample_size);
    }

    /// Whether `NUMWARS_FILTER` selects the row `name`, as a regex or else as a substring.
    pub fn selects(&self, name: &str) -> bool {
        match &self.filter_pattern {
            Some(pattern) => pattern.is_match(name),
            None => name.contains(&self.filter),
        }
    }

    /// Items one call processes: the batch per core times the threads.
    pub fn batch_size(&self) -> usize {
        self.batch_per_core * self.threads
    }
}

/// Criterion with the warm-up, time limit and sample size from `settings`.
pub fn configure_criterion(settings: &Settings) -> Criterion {
    Criterion::default()
        .warm_up_time(settings.warmup)
        .measurement_time(settings.time_limit)
        .sample_size(settings.sample_size)
        .configure_from_args()
}

// endregion

// region: Baseline Conversion

/// Trait for converting element types to accumulator types in baselines.
/// Replaces `NumCast` for types (like mini-floats) that can't implement it.
pub trait BaselineConvert<Acc>: Copy {
    fn to_acc(self) -> Acc;
}

impl BaselineConvert<f32> for f32 {
    fn to_acc(self) -> f32 {
        self
    }
}
impl BaselineConvert<f64> for f64 {
    fn to_acc(self) -> f64 {
        self
    }
}
impl BaselineConvert<i32> for i8 {
    fn to_acc(self) -> i32 {
        self as i32
    }
}
impl BaselineConvert<i32> for u8 {
    fn to_acc(self) -> i32 {
        self as i32
    }
}
impl BaselineConvert<u32> for u8 {
    fn to_acc(self) -> u32 {
        self as u32
    }
}
impl BaselineConvert<f32> for nk::f16 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}
impl BaselineConvert<f32> for nk::bf16 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}
impl BaselineConvert<f32> for nk::e4m3 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}
impl BaselineConvert<f32> for nk::e5m2 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}
impl BaselineConvert<f32> for nk::e2m3 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}
impl BaselineConvert<f32> for nk::e3m2 {
    fn to_acc(self) -> f32 {
        self.to_f32()
    }
}

// endregion

// region: Random Inputs

/// `count` values drawn uniformly from `low..high` and rounded into `Scalar`, the way the Python
/// suites draw theirs with `rng.uniform` and `rng.integers`.
#[cfg(feature = "rand")]
pub fn random_values<Scalar: nk::NumberLike>(rng: &mut impl RngExt, count: usize, low: f32, high: f32) -> Vec<Scalar> {
    (0..count)
        .map(|_| Scalar::from_f32(rng.random_range(low..high)))
        .collect()
}

// endregion

// region: Parallelism Helpers
//
// Shared by every benchmark that drives a NumKong `*_parallel` entry point, so pool setup and
// packing look identical across binaries and only `NUMWARS_THREADS` decides the shape of a run.

/// Process-wide CPU topology, probed once; ForkUnion pools spawn onto this shared handle.
#[cfg(feature = "forkunion")]
pub fn topology() -> &'static fu::Topology {
    static TOPOLOGY: std::sync::OnceLock<fu::Topology> = std::sync::OnceLock::new();
    TOPOLOGY.get_or_init(|| fu::Topology::new().expect("Failed to probe CPU topology"))
}

/// Spawn a pool of `threads`, or `None` when the run is single-threaded.
/// No warm-up pass is needed: NumKong's parallel kernels call `configure_thread_cpu` on every worker.
#[cfg(feature = "forkunion")]
pub fn try_spawn_pool(threads: usize) -> Option<fu::ThreadPool> {
    if threads <= 1 {
        return None;
    }
    let pool = fu::ThreadPool::spawn(topology(), threads).expect("Failed to spawn thread pool");
    Some(pool)
}

/// Pack the B operand into a [`DotsPackedMatrix`], on the pool when one is running.
#[cfg(feature = "forkunion")]
pub fn pack_dots_matrix<Scalar, Matrix, const MAX_RANK: usize>(
    b: &Matrix,
    pool: Option<&mut fu::ThreadPool>,
) -> nk::DotsPackedMatrix<Scalar>
where
    Scalar: nk::Dots + Clone + Send + Sync,
    Matrix: nk::TensorRef<Scalar, MAX_RANK>,
{
    match pool {
        Some(pool) => nk::DotsPackedMatrix::new_parallel(b, pool).expect("Failed to pack B"),
        None => nk::DotsPackedMatrix::new(b).expect("Failed to pack B"),
    }
}

#[cfg(feature = "openblas-src")]
extern "C" {
    fn openblas_set_num_threads(num_threads: c_int);
}

/// Propagate `threads` to competitor backends at runtime.
///
/// OpenBLAS ignores env vars set after library init, so we call the C API directly.
/// matrixmultiply reads MATMUL_NUM_THREADS lazily on first use, so env var works.
#[cfg(feature = "openblas-src")]
pub fn propagate_thread_count(threads: usize) {
    unsafe { openblas_set_num_threads(threads as c_int) };
    std::env::set_var("MATMUL_NUM_THREADS", threads.to_string());
}

// endregion

// region: GPU Devices

/// A GPU vendor, whose prefix opens its `NUMWARS_DEVICES` selectors and row labels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Cuda,
    Rocm,
    Metal,
}

impl Vendor {
    pub const ALL: [Vendor; 3] = [Vendor::Cuda, Vendor::Rocm, Vendor::Metal];

    /// The selector prefix, like `cuda` in `cuda:0`, which is also the vendor's Cargo feature.
    pub fn prefix(self) -> &'static str {
        match self {
            Vendor::Cuda => "cuda",
            Vendor::Rocm => "rocm",
            Vendor::Metal => "metal",
        }
    }

    /// The mask device `ordinal` dispatches with, or an error where the machine or the build lacks it.
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    fn enabled(self, ordinal: usize) -> Result<numkong::Capabilities, numkong::Error> {
        match self {
            Vendor::Cuda => numkong::Capabilities::enabled_cuda(ordinal),
            Vendor::Rocm => numkong::Capabilities::enabled_rocm(ordinal),
            Vendor::Metal => numkong::Capabilities::enabled_metal(ordinal),
        }
    }
}

pub mod devices;

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
pub use gpu::*;

/// The GPU rows' devices and operands. NumKong's Rust verbs dispatch with `Capabilities::CPUS` and
/// a null stream, so these reach its GPU kernels through the C dispatch it exports,
/// `nk_find_kernel_punned`, with one device's mask and stream. Every operand lives in unified
/// memory, which the host fills and checks.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
mod gpu {
    use std::ffi::{c_int, c_void};

    use numkong as nk;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    use super::{Settings, Vendor};

    extern "C" {
        fn nk_find_kernel_punned(
            kind: c_int,
            dtype: c_int,
            capabilities: u64,
            kernel: *mut Option<unsafe extern "C" fn()>,
            capability: *mut u64,
        ) -> c_int;
    }

    // C's `nk_dots_pack_size_punned_t`, `nk_dots_pack_punned_t`, `nk_dots_packed_punned_t`,
    // `nk_dots_symmetric_punned_t` and their two workspace queries, which the angular and Euclidean
    // kernels share.
    type PackSizeKernel = unsafe extern "C" fn(usize, usize, *mut usize) -> c_int;
    type PackKernel =
        unsafe extern "C" fn(*const c_void, usize, usize, usize, *mut c_void, usize, usize, *mut c_void) -> c_int;
    type PackedKernel = unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;
    type SymmetricKernel = unsafe extern "C" fn(
        *const c_void,
        usize,
        usize,
        usize,
        *mut c_void,
        usize,
        usize,
        usize,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;
    type PackedWorkspaceKernel = unsafe extern "C" fn(usize, usize, usize, *mut nk::Workspace, *mut c_void) -> c_int;
    type SymmetricWorkspaceKernel =
        unsafe extern "C" fn(usize, usize, usize, usize, *mut nk::Workspace, *mut c_void) -> c_int;

    // C's `nk_attention_pack_size_punned_t`, `nk_attention_pack_punned_t` and `nk_attention_packed_punned_t`.
    type AttentionPackSizeKernel = unsafe extern "C" fn(usize, usize, usize, usize, *mut usize) -> c_int;
    type AttentionPackKernel = unsafe extern "C" fn(
        usize,
        usize,
        *const u32,
        *const u32,
        usize,
        *const c_void,
        usize,
        *const c_void,
        usize,
        *mut c_void,
        usize,
        usize,
        *mut c_void,
    ) -> c_int;
    type AttentionPackedKernel = unsafe extern "C" fn(
        usize,
        usize,
        usize,
        *const u32,
        usize,
        f32,
        usize,
        usize,
        *const c_void,
        usize,
        *const c_void,
        *mut c_void,
        usize,
        *mut f32,
        usize,
        usize,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;

    /// Relative error a GPU row may show against the CPU, which sums in another order.
    pub const GPU_TOLERANCE: f64 = 1e-3;

    /// What a GPU row computes between two rows, which picks its packed and symmetric kernels.
    #[derive(Clone, Copy)]
    pub enum GpuMetric {
        Dots,
        Angulars,
        Euclideans,
    }

    impl GpuMetric {
        /// C's `nk_kernel_kind_t` of the packed and of the symmetric kernel.
        fn kinds(self) -> (u8, u8) {
            match self {
                GpuMetric::Dots => (b'G', b'y'),
                GpuMetric::Angulars => (b'N', b'n'),
                GpuMetric::Euclideans => (b'E', b'D'),
            }
        }

        /// C's `nk_kernel_kind_t` of the packed and of the symmetric kernel's workspace query.
        fn workspace_kinds(self) -> (u8, u8) {
            match self {
                GpuMetric::Dots => (b'!', b'#'),
                GpuMetric::Angulars => (b'$', b'%'),
                GpuMetric::Euclideans => (b'&', b','),
            }
        }
    }

    /// A scalar NumKong's GPU kernels take: its C `nk_dtype_t`, which each vendor file maps to its
    /// rival's types, what a rival GEMM multiplies it into, and a random operand.
    pub trait GpuScalar: nk::Dots<Accumulator: Default + Into<f64>> {
        const DTYPE: u32;
        /// What a rival GEMM multiplies `Self` into, which is NumKong's accumulator but for F32.
        type Product: nk::StorageElement + Default + Into<f64>;
        /// Uniform over `[-1, 1)` for floats, ±100 for `i8`, up to 200 for `u8`, any nibbles when packed.
        fn random(rng: &mut StdRng) -> Self;
    }

    impl GpuScalar for f64 {
        const DTYPE: u32 = 1 << 10;
        type Product = f64;
        fn random(rng: &mut StdRng) -> Self {
            rng.random_range(-1.0..1.0)
        }
    }
    impl GpuScalar for f32 {
        const DTYPE: u32 = 1 << 11;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            rng.random_range(-1.0..1.0)
        }
    }
    impl GpuScalar for nk::f16 {
        const DTYPE: u32 = 1 << 12;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::f16::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::bf16 {
        const DTYPE: u32 = 1 << 13;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::bf16::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::e4m3 {
        const DTYPE: u32 = 1 << 14;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::e4m3::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::e5m2 {
        const DTYPE: u32 = 1 << 15;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::e5m2::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::e2m3 {
        const DTYPE: u32 = 1 << 18;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::e2m3::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::e3m2 {
        const DTYPE: u32 = 1 << 19;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::e3m2::from_f32(rng.random_range(-1.0..1.0))
        }
    }
    impl GpuScalar for nk::e2m1x2 {
        const DTYPE: u32 = 1 << 24;
        type Product = f32;
        fn random(rng: &mut StdRng) -> Self {
            nk::e2m1x2(rng.random())
        }
    }
    impl GpuScalar for i8 {
        const DTYPE: u32 = 1 << 2;
        type Product = i32;
        fn random(rng: &mut StdRng) -> Self {
            rng.random_range(-100..=100)
        }
    }
    impl GpuScalar for u8 {
        const DTYPE: u32 = 1 << 6;
        type Product = u32;
        fn random(rng: &mut StdRng) -> Self {
            rng.random_range(0..=200)
        }
    }
    impl GpuScalar for nk::i4x2 {
        const DTYPE: u32 = 1 << 16;
        type Product = i32;
        fn random(rng: &mut StdRng) -> Self {
            nk::i4x2(rng.random())
        }
    }
    impl GpuScalar for nk::u4x2 {
        const DTYPE: u32 = 1 << 17;
        type Product = u32;
        fn random(rng: &mut StdRng) -> Self {
            nk::u4x2(rng.random())
        }
    }

    /// One GPU a suite puts rows on: its vendor and ordinal, the capabilities it dispatches with,
    /// and a stream on it, which names the device to every kernel and is freed with it.
    pub struct GpuDevice {
        pub vendor: Vendor,
        pub ordinal: usize,
        pub capabilities: nk::Capabilities,
        pub stream: nk::Stream,
    }

    /// B packed on one GPU for its packed kernels, with the columns it holds.
    pub struct GpuPacked<'device> {
        bytes: nk::Tensor<u8, nk::UnifiedAllocator<'device>>,
        columns: usize,
    }

    impl GpuDevice {
        /// The suffix naming this device's rows, like `<cuda:0>`.
        pub fn label(&self) -> String {
            format!("<{}:{}>", self.vendor.prefix(), self.ordinal)
        }

        /// Memory the host and this device both address, where every operand of a GPU row lives.
        pub fn allocator(&self) -> nk::UnifiedAllocator<'_> {
            nk::UnifiedAllocator::new(&self.stream)
        }

        /// A unified `shape` tensor of random operands drawn from `seed`.
        pub fn random<Scalar: GpuScalar>(
            &self,
            shape: &[usize],
            seed: u64,
        ) -> nk::Tensor<Scalar, nk::UnifiedAllocator<'_>> {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut tensor = nk::Tensor::zeros_in(shape, self.allocator()).expect("Failed to allocate unified memory");
            tensor
                .as_mut_slice()
                .iter_mut()
                .for_each(|value| *value = Scalar::random(&mut rng));
            tensor
        }

        /// Waits for every launch queued on the stream, so a timed round counts finished work.
        pub fn synchronize(&self) {
            self.stream.synchronize().expect("Failed to synchronize the stream");
        }

        /// The kernel of `kind` for `dtype` this device runs, cast to its punned signature `Kernel`.
        unsafe fn kernel<Kernel: Copy>(&self, kind: u8, dtype: u32) -> Option<Kernel> {
            let (mut kernel, mut capability) = (None, 0);
            let mask = self.capabilities.bits();
            unsafe { nk_find_kernel_punned(kind.into(), dtype as c_int, mask, &mut kernel, &mut capability) };
            kernel.map(|kernel| unsafe { std::mem::transmute_copy(&kernel) })
        }

        /// Panics naming `kernel` and this device unless `status` is `nk_success_k`.
        fn check(&self, kernel: &str, status: c_int) {
            assert_eq!(
                status,
                0,
                "NumKong's {kernel} failed on {}:{} with status {status}",
                self.vendor.prefix(),
                self.ordinal
            );
        }

        /// Queues packing `matrix`, `[columns, depth]`, for this device's packed kernels, or answers
        /// `None` when it has no packer for `Scalar`.
        pub fn pack<Scalar: GpuScalar>(
            &self,
            matrix: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
        ) -> Option<GpuPacked<'_>> {
            let &[columns, depth] = matrix.shape() else {
                panic!("Packing needs a matrix");
            };
            let size: PackSizeKernel = unsafe { self.kernel(b'P', Scalar::DTYPE) }?;
            let pack: PackKernel = unsafe { self.kernel(b'Q', Scalar::DTYPE) }?;
            let mut bytes = 0;
            self.check("dots_pack_size", unsafe { size(columns, depth, &mut bytes) });
            let mut packed =
                nk::Tensor::<u8, _>::zeros_in(&[bytes], self.allocator()).expect("Failed to allocate unified memory");
            let stride = matrix.stride_bytes(0) as usize;
            let (source, target) = (matrix.as_ptr().cast(), packed.as_mut_ptr().cast());
            self.check("dots_pack", unsafe {
                pack(source, columns, depth, stride, target, 0, columns, self.stream.as_raw())
            });
            Some(GpuPacked { bytes: packed, columns })
        }

        /// Bytes of scratch `metric`'s kernel for `Scalar` runs fastest with over `rows` rows of
        /// `depth`, against the `packed` columns or, without them, against the rows themselves, or
        /// `None` when this device has no such kernel.
        pub fn workspace_bytes<Scalar: GpuScalar>(
            &self,
            metric: GpuMetric,
            rows: usize,
            depth: usize,
            packed: Option<&GpuPacked>,
        ) -> Option<usize> {
            let (packed_kind, symmetric_kind) = metric.workspace_kinds();
            let (mut workspace, stream) = (nk::Workspace::default(), self.stream.as_raw());
            let status = match packed {
                Some(packed) => {
                    let query: PackedWorkspaceKernel = unsafe { self.kernel(packed_kind, Scalar::DTYPE) }?;
                    unsafe { query(rows, packed.columns, depth, &mut workspace, stream) }
                }
                None => {
                    let query: SymmetricWorkspaceKernel = unsafe { self.kernel(symmetric_kind, Scalar::DTYPE) }?;
                    unsafe { query(rows, depth, 0, rows, &mut workspace, stream) }
                }
            };
            self.check("workspace", status);
            Some(workspace.fastest_bytes)
        }

        /// Queues `output = metric(rows, packed)`, `[rows, columns]` of the kernel's output type, over
        /// `workspace` of `workspace_bytes`, or answers `None` when this device has no such kernel for
        /// `Scalar`.
        pub fn packed<Scalar: GpuScalar, Output: nk::StorageElement>(
            &self,
            metric: GpuMetric,
            rows: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
            packed: &GpuPacked,
            output: &mut nk::Tensor<Output, nk::UnifiedAllocator>,
            workspace: &mut [u8],
        ) -> Option<()> {
            let kernel: PackedKernel = unsafe { self.kernel(metric.kinds().0, Scalar::DTYPE) }?;
            let &[count, depth] = rows.shape() else {
                panic!("The packed kernels need a matrix of rows");
            };
            let strides = (rows.stride_bytes(0) as usize, output.stride_bytes(0) as usize);
            let (source, target) = (rows.as_ptr().cast(), output.as_mut_ptr().cast());
            let status = unsafe {
                kernel(
                    source,
                    packed.bytes.as_ptr().cast(),
                    target,
                    count,
                    packed.columns,
                    depth,
                    strides.0,
                    strides.1,
                    workspace.as_mut_ptr().cast(),
                    workspace.len(),
                    self.stream.as_raw(),
                )
            };
            self.check("packed", status);
            Some(())
        }

        /// Queues the upper triangle of `output = metric(vectors, vectors)` over `workspace` of
        /// `workspace_bytes`, or answers `None` when this device has no such kernel for `Scalar`.
        pub fn symmetric<Scalar: GpuScalar, Output: nk::StorageElement>(
            &self,
            metric: GpuMetric,
            vectors: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
            output: &mut nk::Tensor<Output, nk::UnifiedAllocator>,
            workspace: &mut [u8],
        ) -> Option<()> {
            let kernel: SymmetricKernel = unsafe { self.kernel(metric.kinds().1, Scalar::DTYPE) }?;
            let &[count, depth] = vectors.shape() else {
                panic!("The symmetric kernels need a matrix of vectors");
            };
            let strides = (vectors.stride_bytes(0) as usize, output.stride_bytes(0) as usize);
            let (source, target) = (vectors.as_ptr().cast(), output.as_mut_ptr().cast());
            let status = unsafe {
                kernel(
                    source,
                    count,
                    depth,
                    strides.0,
                    target,
                    strides.1,
                    0,
                    count,
                    workspace.as_mut_ptr().cast(),
                    workspace.len(),
                    self.stream.as_raw(),
                )
            };
            self.check("symmetric", status);
            Some(())
        }

        /// Packs `keys` and `values`, `[tokens, heads × depth]` of one segment, for this device's
        /// attention kernel, or answers `None` when it has none for `Scalar`.
        pub fn attention_pack<Scalar: GpuScalar>(
            &self,
            keys: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
            values: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
            depth: usize,
        ) -> Option<GpuKeyValues<'_>> {
            let &[tokens, width] = keys.shape() else {
                panic!("Packing needs a matrix of keys");
            };
            let heads = width / depth;
            let size: AttentionPackSizeKernel = unsafe { self.kernel(b'B', Scalar::DTYPE) }?;
            let pack: AttentionPackKernel = unsafe { self.kernel(b'V', Scalar::DTYPE) }?;
            let mut bytes = 0;
            self.check("attention_pack_size", unsafe {
                size(heads, depth, tokens, 1, &mut bytes)
            });
            let mut packed = nk::Tensor::<u8, _>::zeros_in(&[bytes], self.allocator()).expect("Failed to allocate");
            let offsets = nk::Tensor::<u32, _>::from_slice_in(&[0, tokens as u32], &[2], self.allocator())
                .expect("Failed to allocate");
            let strides = (keys.stride_bytes(0) as usize, values.stride_bytes(0) as usize);
            let (keys, values, target) = (keys.as_ptr().cast(), values.as_ptr().cast(), packed.as_mut_ptr().cast());
            let status = unsafe {
                pack(
                    heads,
                    depth,
                    offsets.as_ptr(),
                    std::ptr::null(),
                    1,
                    keys,
                    strides.0,
                    values,
                    strides.1,
                    target,
                    0,
                    heads,
                    self.stream.as_raw(),
                )
            };
            self.check("attention_pack", status);
            // The packing reads the offsets as it runs, and they are freed on return.
            self.synchronize();
            Some(GpuKeyValues {
                bytes: packed,
                heads,
                depth,
            })
        }

        /// Queues bidirectional attention of `queries`, `[tokens, heads × depth]` of one segment
        /// spanning `query_offsets`, over `key_values`, whose heads each serve an equal share of
        /// the query heads, into F32 `output`, or answers `None` when this device has no attention
        /// kernel for `Scalar`.
        pub fn attention<Scalar: GpuScalar>(
            &self,
            queries: &nk::Tensor<Scalar, nk::UnifiedAllocator>,
            key_values: &GpuKeyValues,
            query_offsets: &nk::Tensor<u32, nk::UnifiedAllocator>,
            output: &mut nk::Tensor<f32, nk::UnifiedAllocator>,
        ) -> Option<()> {
            let kernel: AttentionPackedKernel = unsafe { self.kernel(b'F', Scalar::DTYPE) }?;
            let (tokens, depth) = (queries.shape()[0], key_values.depth);
            let heads = queries.shape()[1] / depth;
            let scale = 1.0 / (depth as f32).sqrt();
            let strides = (queries.stride_bytes(0) as usize, output.stride_bytes(0) as usize);
            let (source, target) = (queries.as_ptr().cast(), output.as_mut_ptr().cast());
            let status = unsafe {
                kernel(
                    heads,
                    key_values.heads,
                    depth,
                    query_offsets.as_ptr(),
                    tokens,
                    scale,
                    usize::MAX,
                    usize::MAX,
                    source,
                    strides.0,
                    key_values.bytes.as_ptr().cast(),
                    target,
                    strides.1,
                    std::ptr::null_mut(),
                    0,
                    tokens * heads,
                    std::ptr::null_mut(),
                    0,
                    self.stream.as_raw(),
                )
            };
            self.check("attention_packed", status);
            Some(())
        }
    }

    /// Keys and values packed on one GPU for its attention kernel, with their heads and depth.
    pub struct GpuKeyValues<'device> {
        bytes: nk::Tensor<u8, nk::UnifiedAllocator<'device>>,
        heads: usize,
        depth: usize,
    }

    impl Drop for GpuDevice {
        fn drop(&mut self) {
            self.synchronize();
        }
    }

    /// The GPUs that carry rows: each one `NUMWARS_DEVICES` names, refusing the run when one cannot
    /// be opened, or else device zero of every vendor, skipped where the machine or build lacks it.
    pub fn gpu_devices(settings: &Settings) -> Vec<GpuDevice> {
        let mut devices = Vec::new();
        let probed = Vendor::ALL.map(|vendor| (vendor, 0));
        for (vendor, ordinal) in settings.devices.clone().unwrap_or_else(|| probed.to_vec()) {
            let opened = vendor.enabled(ordinal).and_then(|capabilities| {
                Ok(GpuDevice {
                    vendor,
                    ordinal,
                    capabilities,
                    stream: nk::Stream::new(capabilities, ordinal)?,
                })
            });
            let selector = format!("{}:{ordinal}", vendor.prefix());
            match opened {
                Ok(device) => {
                    println!("- GPU device: {selector} running {}", device.capabilities);
                    devices.push(device);
                }
                Err(error) if settings.devices.is_some() => {
                    eprintln!("Requested device {selector} is unavailable: {error}");
                    std::process::exit(1);
                }
                Err(_) => {}
            }
        }
        devices
    }

    /// Whether the first round of `name`, a `[rows, columns]` result, matches the CPU's `expected`
    /// leading rows within `tolerance` of each expected value, or of their root mean square if
    /// larger, as a sum near zero carries the rounding of its large terms, naming the first mismatch
    /// if not. A symmetric result is compared above its diagonal only, where a vector's distance to
    /// itself cancels to rounding noise.
    pub fn gpu_check<Found: Copy + Into<f64>, Expected: Copy + Into<f64>>(
        name: &str,
        found: &[Found],
        expected: &[Expected],
        columns: usize,
        upper_only: bool,
        tolerance: f64,
    ) -> Result<(), String> {
        let squares: f64 = expected.iter().map(|&value| Into::<f64>::into(value).powi(2)).sum();
        let root_mean_square = (squares / expected.len() as f64).sqrt();
        for (row, expected_row) in expected.chunks(columns).enumerate() {
            for column in (if upper_only { row + 1 } else { 0 })..columns {
                let (found, expected) = (found[row * columns + column].into(), expected_row[column].into());
                if !((found - expected).abs() <= tolerance * expected.abs().max(root_mean_square)) {
                    return Err(format!(
                        "{name} disagrees with the CPU on its first round at [{row}, {column}]: {found} against {expected}"
                    ));
                }
            }
        }
        Ok(())
    }
}

// endregion
