//! hipBLASLt, the ROCm rival of the GPU rows, loaded at run time the way cudarc loads CUDA's
//! libraries, so a build needs no ROCm SDK.

use std::ffi::c_void;
use std::sync::OnceLock;

use criterion::measurement::WallTime;
use criterion::BenchmarkGroup;
use libloading::Library;
use numkong as nk;

use crate::{gpu_check, GpuDevice, GpuScalar, GPU_TOLERANCE};

/// Workspace offered to hipBLASLt, as much as cuBLASLt gets.
const WORKSPACE_BYTES: usize = 32 << 20;

// The `hipDataType`, `hipblasComputeType_t`, `hipblasOperation_t` and attribute values of the ROCm headers.
const HIP_R_32F: i32 = 0;
const HIP_R_64F: i32 = 1;
const HIP_R_16F: i32 = 2;
const HIP_R_8I: i32 = 3;
const HIP_R_32I: i32 = 10;
const HIP_R_16BF: i32 = 14;
const HIP_R_8F_E4M3: i32 = 28;
const HIPBLAS_COMPUTE_32F: i32 = 2;
const HIPBLAS_COMPUTE_64F: i32 = 7;
const HIPBLAS_COMPUTE_32I: i32 = 9;
const HIPBLAS_OP_N: i32 = 111;
const HIPBLAS_OP_T: i32 = 112;
const HIPBLASLT_MATMUL_DESC_TRANSA: i32 = 0;
const HIPBLASLT_MATMUL_DESC_TRANSB: i32 = 1;
const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

/// Any of hipBLASLt's opaque handles, descriptors, layouts and preferences.
type Handle = *mut c_void;

/// C's `hipblasLtMatmulAlgo_t`: 16 opaque bytes and the workspace they were ranked for.
type Algorithm = [u64; 3];

/// C's `hipblasLtMatmulHeuristicResult_t`: the algorithm, then its workspace size, its state, its
/// waves count and four reserved words.
type Heuristic = [u64; 7];

/// The hipBLASLt entry points the rival calls, resolved once from the shared library.
struct HipblasLt {
    create_handle: unsafe extern "C" fn(*mut Handle) -> i32,
    destroy_handle: unsafe extern "C" fn(Handle) -> i32,
    create_matmul_desc: unsafe extern "C" fn(*mut Handle, i32, i32) -> i32,
    destroy_matmul_desc: unsafe extern "C" fn(Handle) -> i32,
    set_matmul_desc_attribute: unsafe extern "C" fn(Handle, i32, *const c_void, usize) -> i32,
    create_matrix_layout: unsafe extern "C" fn(*mut Handle, i32, u64, u64, i64) -> i32,
    destroy_matrix_layout: unsafe extern "C" fn(Handle) -> i32,
    create_matmul_pref: unsafe extern "C" fn(*mut Handle) -> i32,
    destroy_matmul_pref: unsafe extern "C" fn(Handle) -> i32,
    set_matmul_pref_attribute: unsafe extern "C" fn(Handle, i32, *const c_void, usize) -> i32,
    get_matmul_algo_heuristic: unsafe extern "C" fn(
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        i32,
        *mut Heuristic,
        *mut i32,
    ) -> i32,
    matmul: unsafe extern "C" fn(
        Handle,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *const c_void,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *mut c_void,
        Handle,
        *const Algorithm,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> i32,
    _library: Library,
}

impl HipblasLt {
    /// The library, loaded on first use, or why it could not be.
    fn get() -> Result<&'static HipblasLt, String> {
        static LOADED: OnceLock<Result<HipblasLt, String>> = OnceLock::new();
        LOADED
            .get_or_init(|| unsafe { Self::load() })
            .as_ref()
            .map_err(String::clone)
    }

    unsafe fn load() -> Result<HipblasLt, String> {
        let library = ["libhipblaslt.so", "libhipblaslt.so.1", "libhipblaslt.so.0"]
            .into_iter()
            .find_map(|name| unsafe { Library::new(name) }.ok())
            .ok_or("libhipblaslt is not on the loader's path")?;
        unsafe {
            Ok(HipblasLt {
                create_handle: symbol(&library, "hipblasLtCreate")?,
                destroy_handle: symbol(&library, "hipblasLtDestroy")?,
                create_matmul_desc: symbol(&library, "hipblasLtMatmulDescCreate")?,
                destroy_matmul_desc: symbol(&library, "hipblasLtMatmulDescDestroy")?,
                set_matmul_desc_attribute: symbol(&library, "hipblasLtMatmulDescSetAttribute")?,
                create_matrix_layout: symbol(&library, "hipblasLtMatrixLayoutCreate")?,
                destroy_matrix_layout: symbol(&library, "hipblasLtMatrixLayoutDestroy")?,
                create_matmul_pref: symbol(&library, "hipblasLtMatmulPreferenceCreate")?,
                destroy_matmul_pref: symbol(&library, "hipblasLtMatmulPreferenceDestroy")?,
                set_matmul_pref_attribute: symbol(&library, "hipblasLtMatmulPreferenceSetAttribute")?,
                get_matmul_algo_heuristic: symbol(&library, "hipblasLtMatmulAlgoGetHeuristic")?,
                matmul: symbol(&library, "hipblasLtMatmul")?,
                _library: library,
            })
        }
    }
}

/// The function `name` exports from `library`, as the signature `Function` the caller states.
unsafe fn symbol<Function: Copy>(library: &Library, name: &str) -> Result<Function, String> {
    let function = unsafe { library.get::<Function>(name.as_bytes()) };
    function.map(|function| *function).map_err(|error| error.to_string())
}

/// Turns a `hipblasStatus_t` into an error unless it is `HIPBLAS_STATUS_SUCCESS`.
fn check(status: i32) -> Result<(), String> {
    match status {
        0 => Ok(()),
        status => Err(format!("hipBLASLt failed with status {status}")),
    }
}

/// The hipBLASLt types of one GEMM: its operands', its output's, its accumulator's and its scalars'.
#[derive(Clone, Copy)]
struct HipblasLtTypes {
    input: i32,
    output: i32,
    compute: i32,
    scale: i32,
}

/// Floats multiplied into F32 outputs, accumulating in F32.
const fn into_f32(input: i32) -> Option<HipblasLtTypes> {
    Some(HipblasLtTypes {
        input,
        output: HIP_R_32F,
        compute: HIPBLAS_COMPUTE_32F,
        scale: HIP_R_32F,
    })
}

/// The hipBLASLt types multiplying `Scalar`, or `None` where hipBLASLt has no such GEMM.
fn hipblaslt_types<Scalar: GpuScalar>() -> Option<HipblasLtTypes> {
    match Scalar::DTYPE {
        <f64 as GpuScalar>::DTYPE => Some(HipblasLtTypes {
            input: HIP_R_64F,
            output: HIP_R_64F,
            compute: HIPBLAS_COMPUTE_64F,
            scale: HIP_R_64F,
        }),
        <f32 as GpuScalar>::DTYPE => into_f32(HIP_R_32F),
        <nk::f16 as GpuScalar>::DTYPE => into_f32(HIP_R_16F),
        <nk::bf16 as GpuScalar>::DTYPE => into_f32(HIP_R_16BF),
        <nk::e4m3 as GpuScalar>::DTYPE => into_f32(HIP_R_8F_E4M3),
        <i8 as GpuScalar>::DTYPE => Some(HipblasLtTypes {
            input: HIP_R_8I,
            output: HIP_R_32I,
            compute: HIPBLAS_COMPUTE_32I,
            scale: HIP_R_32I,
        }),
        _ => None,
    }
}

/// One hipBLASLt `C = A × Bᵀ` over row-major operands in unified memory, planned once with the
/// algorithm hipBLASLt ranks first, and queued on a device's stream.
struct HipblasLtGemm<'device> {
    library: &'static HipblasLt,
    handle: Handle,
    description: Handle,
    layouts: [Handle; 3],
    algorithm: Algorithm,
    workspace: nk::Tensor<u8, nk::UnifiedAllocator<'device>>,
    alpha: [u8; 8],
    beta: [u8; 8],
    stream: *mut c_void,
}

impl<'device> HipblasLtGemm<'device> {
    /// Plans `[rows, depth] × [columns, depth]ᵀ` on `device`, or answers why hipBLASLt cannot.
    fn new(
        device: &'device GpuDevice,
        types: HipblasLtTypes,
        rows: usize,
        columns: usize,
        depth: usize,
    ) -> Result<Self, String> {
        let library = HipblasLt::get()?;
        let mut handle = std::ptr::null_mut();
        check(unsafe { (library.create_handle)(&mut handle) })?;
        let mut gemm = HipblasLtGemm {
            library,
            handle,
            description: std::ptr::null_mut(),
            layouts: [std::ptr::null_mut(); 3],
            algorithm: [0; 3],
            workspace: nk::Tensor::zeros_in(&[WORKSPACE_BYTES], device.allocator()).expect("Failed to allocate"),
            alpha: [0; 8],
            beta: [0; 8],
            stream: device.stream.as_raw(),
        };
        check(unsafe { (library.create_matmul_desc)(&mut gemm.description, types.compute, types.scale) })?;
        // Row-major `A × Bᵀ` is column-major `B × Aᵀ` with B transposed, the TN layout FP8 and INT8 need.
        let operations = [HIPBLAS_OP_T, HIPBLAS_OP_N];
        let attributes = [HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLASLT_MATMUL_DESC_TRANSB];
        for (attribute, operation) in attributes.into_iter().zip(&operations) {
            let value = (operation as *const i32).cast();
            check(unsafe { (library.set_matmul_desc_attribute)(gemm.description, attribute, value, 4) })?;
        }
        let (depth, columns, rows) = (depth as u64, columns as u64, rows as u64);
        let shapes = [
            (types.input, depth, columns),
            (types.input, depth, rows),
            (types.output, columns, rows),
        ];
        for (layout, (kind, height, width)) in gemm.layouts.iter_mut().zip(shapes) {
            check(unsafe { (library.create_matrix_layout)(layout, kind, height, width, height as i64) })?;
        }
        let mut preference = std::ptr::null_mut();
        check(unsafe { (library.create_matmul_pref)(&mut preference) })?;
        let [first, second, output] = gemm.layouts;
        let limit = WORKSPACE_BYTES as u64;
        let (mut heuristic, mut found): (Heuristic, i32) = ([0; 7], 0);
        let attribute = HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES;
        let ranked = check(unsafe {
            (library.set_matmul_pref_attribute)(preference, attribute, (&limit as *const u64).cast(), 8)
        })
        .and_then(|()| {
            check(unsafe {
                (library.get_matmul_algo_heuristic)(
                    handle,
                    gemm.description,
                    first,
                    second,
                    output,
                    output,
                    preference,
                    1,
                    &mut heuristic,
                    &mut found,
                )
            })
        });
        unsafe { (library.destroy_matmul_pref)(preference) };
        ranked?;
        if found == 0 {
            return Err("hipBLASLt ranks no algorithm for these types and shape".into());
        }
        gemm.algorithm = [heuristic[0], heuristic[1], heuristic[2]];
        (gemm.alpha, gemm.beta) = match types.scale {
            HIP_R_64F => (1f64.to_ne_bytes(), 0f64.to_ne_bytes()),
            HIP_R_32I => ((1u64).to_ne_bytes(), 0u64.to_ne_bytes()),
            _ => ((1f32.to_bits() as u64).to_ne_bytes(), 0u64.to_ne_bytes()),
        };
        Ok(gemm)
    }

    /// Queues `c = a × bᵀ` as planned, on the stream it was planned for.
    fn launch<Input: nk::StorageElement, Output: nk::StorageElement>(
        &self,
        a: &nk::Tensor<Input, nk::UnifiedAllocator>,
        b: &nk::Tensor<Input, nk::UnifiedAllocator>,
        c: &mut nk::Tensor<Output, nk::UnifiedAllocator>,
    ) {
        let [first, second, output] = self.layouts;
        let (alpha, beta) = (self.alpha.as_ptr().cast(), self.beta.as_ptr().cast());
        let workspace = self.workspace.as_ptr() as *mut c_void;
        let target = c.as_mut_ptr().cast::<c_void>();
        let status = unsafe {
            (self.library.matmul)(
                self.handle,
                self.description,
                alpha,
                b.as_ptr().cast(),
                first,
                a.as_ptr().cast(),
                second,
                beta,
                target,
                output,
                target,
                output,
                &self.algorithm,
                workspace,
                WORKSPACE_BYTES,
                self.stream,
            )
        };
        check(status).expect("hipBLASLt failed to queue its GEMM");
    }
}

impl Drop for HipblasLtGemm<'_> {
    fn drop(&mut self) {
        unsafe {
            for layout in self.layouts.into_iter().filter(|layout| !layout.is_null()) {
                (self.library.destroy_matrix_layout)(layout);
            }
            if !self.description.is_null() {
                (self.library.destroy_matmul_desc)(self.description);
            }
            (self.library.destroy_handle)(self.handle);
        }
    }
}

/// Adds the hipBLASLt product `a × bᵀ` to `group` as `hipblaslt`, once its first round matches
/// `expected`, the full product of a SYRK group included.
pub fn bench_hipblaslt<T: GpuScalar>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    a: &nk::Tensor<T, nk::UnifiedAllocator>,
    b: &nk::Tensor<T, nk::UnifiedAllocator>,
    expected: &[T::Accumulator],
    upper_only: bool,
) {
    let Some(types) = hipblaslt_types::<T>() else {
        return;
    };
    let (rows, columns, depth) = (a.shape()[0], b.shape()[0], a.shape()[1]);
    let gemm = match HipblasLtGemm::new(device, types, rows, columns, depth) {
        Ok(gemm) => gemm,
        Err(error) => return println!("{name}/hipblaslt is unavailable: {error}"),
    };
    let mut product =
        nk::Tensor::<T::Product, _>::zeros_in(&[rows, columns], device.allocator()).expect("Failed to allocate");
    let launch = |product: &mut nk::Tensor<T::Product, nk::UnifiedAllocator>| {
        gemm.launch(a, b, product);
        device.synchronize();
    };
    launch(&mut product);
    match gpu_check(
        &format!("{name}/hipblaslt"),
        product.as_slice(),
        expected,
        columns,
        upper_only,
        GPU_TOLERANCE,
    ) {
        Ok(()) => {
            group.bench_function("hipblaslt", |bench| bench.iter(|| launch(&mut product)));
        }
        Err(error) => println!("Skipping a rival that {error}"),
    }
}
