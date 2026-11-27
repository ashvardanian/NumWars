//! cuBLASLt and cuBLAS, the CUDA rivals of the GPU rows, reached through cudarc's dynamic loading.

use std::ffi::c_void;

use criterion::measurement::WallTime;
use criterion::BenchmarkGroup;
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{result as cublas, sys as cublas_sys};
use cudarc::cublaslt::sys::cublasLtMatmulDescAttributes_t as matmul_attributes;
use cudarc::cublaslt::sys::cublasLtMatrixLayoutAttribute_t as layout_attributes;
use cudarc::cublaslt::{result as cublaslt, sys};
use numkong as nk;

use crate::{gpu_check, GpuDevice, GpuScalar, GPU_TOLERANCE};

/// Workspace offered to cuBLASLt, NVIDIA's recommendation from Hopper on.
const WORKSPACE_BYTES: usize = 32 << 20;

/// The cuBLASLt types of one GEMM: its operands', its output's, its accumulator's and its scalars'.
#[derive(Clone, Copy)]
pub struct CublasLtTypes {
    pub input: sys::cudaDataType,
    pub output: sys::cudaDataType,
    pub compute: sys::cublasComputeType_t,
    pub scale: sys::cudaDataType,
}

/// Floats multiplied into F32 outputs, accumulating in F32.
const fn into_f32(input: sys::cudaDataType) -> Option<CublasLtTypes> {
    Some(CublasLtTypes {
        input,
        output: sys::cudaDataType::CUDA_R_32F,
        compute: sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        scale: sys::cudaDataType::CUDA_R_32F,
    })
}

/// The cuBLASLt types multiplying `Scalar`, or `None` where cuBLASLt has no such GEMM.
pub fn cublaslt_types<Scalar: GpuScalar>() -> Option<CublasLtTypes> {
    match Scalar::DTYPE {
        <f64 as GpuScalar>::DTYPE => Some(CublasLtTypes {
            input: sys::cudaDataType::CUDA_R_64F,
            output: sys::cudaDataType::CUDA_R_64F,
            compute: sys::cublasComputeType_t::CUBLAS_COMPUTE_64F,
            scale: sys::cudaDataType::CUDA_R_64F,
        }),
        <f32 as GpuScalar>::DTYPE => into_f32(sys::cudaDataType::CUDA_R_32F),
        <nk::f16 as GpuScalar>::DTYPE => into_f32(sys::cudaDataType::CUDA_R_16F),
        <nk::bf16 as GpuScalar>::DTYPE => into_f32(sys::cudaDataType::CUDA_R_16BF),
        <nk::e4m3 as GpuScalar>::DTYPE => into_f32(sys::cudaDataType::CUDA_R_8F_E4M3),
        <nk::e2m1x2 as GpuScalar>::DTYPE => into_f32(sys::cudaDataType::CUDA_R_4F_E2M1),
        <i8 as GpuScalar>::DTYPE => Some(CublasLtTypes {
            input: sys::cudaDataType::CUDA_R_8I,
            output: sys::cudaDataType::CUDA_R_32I,
            compute: sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
            scale: sys::cudaDataType::CUDA_R_32I,
        }),
        // cuBLASLt multiplies E5M2 only against E4M3
        _ => None,
    }
}

/// One cuBLASLt `C = A × Bᵀ` over row-major operands in unified memory, planned once with the
/// algorithm cuBLASLt ranks first, and queued on a device's stream.
pub struct CublasLtGemm<'device> {
    handle: sys::cublasLtHandle_t,
    description: sys::cublasLtMatmulDesc_t,
    layouts: [sys::cublasLtMatrixLayout_t; 3],
    algorithm: sys::cublasLtMatmulAlgo_t,
    workspace: nk::Tensor<u8, nk::UnifiedAllocator<'device>>,
    scales: Vec<nk::Tensor<u8, nk::UnifiedAllocator<'device>>>,
    alpha: [u8; 8],
    beta: [u8; 8],
    stream: *mut c_void,
}

/// The row-major operands of one cuBLASLt GEMM, `C = A × Bᵀ`, or `C = A × B` when B is
/// `[depth, columns]`, repeated over `batches` with each operand's start moving by its batch
/// stride. Strides count elements, ordered A, B, C.
#[derive(Clone, Copy)]
pub struct CublasLtLayout {
    pub rows: usize,
    pub columns: usize,
    pub depth: usize,
    pub b_transposed: bool,
    pub row_strides: [usize; 3],
    pub batches: usize,
    pub batch_strides: [usize; 3],
}

impl CublasLtLayout {
    /// One `[rows, depth] × [columns, depth]ᵀ` over contiguous rows.
    pub fn new(rows: usize, columns: usize, depth: usize) -> Self {
        CublasLtLayout {
            rows,
            columns,
            depth,
            b_transposed: true,
            row_strides: [depth, depth, columns],
            batches: 1,
            batch_strides: [0; 3],
        }
    }
}

impl<'device> CublasLtGemm<'device> {
    /// Plans the GEMM `layout` describes on `device`, or answers the error cuBLASLt gives for
    /// types or a shape it has no kernel for.
    pub fn new(
        device: &'device GpuDevice,
        types: CublasLtTypes,
        layout: CublasLtLayout,
    ) -> Result<Self, cublaslt::CublasError> {
        let CublasLtLayout {
            rows, columns, depth, ..
        } = layout;
        let mut gemm = CublasLtGemm {
            handle: cublaslt::create_handle()?,
            description: std::ptr::null_mut(),
            layouts: [std::ptr::null_mut(); 3],
            algorithm: unsafe { std::mem::zeroed() },
            workspace: nk::Tensor::zeros_in(&[WORKSPACE_BYTES], device.allocator()).expect("Failed to allocate"),
            scales: Vec::new(),
            alpha: [0; 8],
            beta: [0; 8],
            stream: device.stream.as_raw(),
        };
        let description = cublaslt::create_matmul_desc(types.compute, types.scale)?;
        gemm.description = description;
        let set = |attribute, value: *const c_void, bytes| unsafe {
            cublaslt::set_matmul_desc_attribute(description, attribute, value, bytes)
        };
        // Row-major `A × Bᵀ` is column-major `B × Aᵀ` with B transposed, the TN layout FP8 and INT8 need.
        let first_operation = match layout.b_transposed {
            true => cublasOperation_t::CUBLAS_OP_T,
            false => cublasOperation_t::CUBLAS_OP_N,
        };
        let operations = [first_operation, cublasOperation_t::CUBLAS_OP_N];
        set(
            matmul_attributes::CUBLASLT_MATMUL_DESC_TRANSA,
            (&operations[0] as *const cublasOperation_t).cast(),
            4,
        )?;
        set(
            matmul_attributes::CUBLASLT_MATMUL_DESC_TRANSB,
            (&operations[1] as *const cublasOperation_t).cast(),
            4,
        )?;
        if types.input == sys::cudaDataType::CUDA_R_4F_E2M1 {
            // FP4 takes a UE4M3 scale per 16 values, here all 1.0, so the tiled layout cannot matter.
            let mode = sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 as u32;
            let operands = [
                (
                    columns,
                    matmul_attributes::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                    matmul_attributes::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                ),
                (
                    rows,
                    matmul_attributes::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    matmul_attributes::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                ),
            ];
            for (outer, mode_attribute, pointer_attribute) in operands {
                let bytes = outer.next_multiple_of(128) * (depth / 16).next_multiple_of(4);
                let ones = nk::Tensor::full_in(&[bytes], 0x38u8, device.allocator()).expect("Failed to allocate");
                let pointer = ones.as_ptr();
                set(mode_attribute, (&mode as *const u32).cast(), 4)?;
                set(
                    pointer_attribute,
                    (&pointer as *const *const u8).cast(),
                    size_of::<*const u8>(),
                )?;
                gemm.scales.push(ones);
            }
        }
        let (depth, columns, rows) = (depth as u64, columns as u64, rows as u64);
        let [a_stride, b_stride, c_stride] = layout.row_strides.map(|stride| stride as i64);
        let (b_rows, b_columns) = if layout.b_transposed {
            (depth, columns)
        } else {
            (columns, depth)
        };
        gemm.layouts[0] = cublaslt::create_matrix_layout(types.input, b_rows, b_columns, b_stride)?;
        gemm.layouts[1] = cublaslt::create_matrix_layout(types.input, depth, rows, a_stride)?;
        gemm.layouts[2] = cublaslt::create_matrix_layout(types.output, columns, rows, c_stride)?;
        if layout.batches > 1 {
            let count = layout.batches as i32;
            let [a_batch, b_batch, c_batch] = layout.batch_strides.map(|stride| stride as i64);
            for (matrix, batch_stride) in gemm.layouts.into_iter().zip([b_batch, a_batch, c_batch]) {
                unsafe {
                    let count_pointer = (&count as *const i32).cast();
                    cublaslt::set_matrix_layout_attribute(
                        matrix,
                        layout_attributes::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        count_pointer,
                        4,
                    )?;
                    let offset_pointer = (&batch_stride as *const i64).cast();
                    let offset = layout_attributes::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET;
                    cublaslt::set_matrix_layout_attribute(matrix, offset, offset_pointer, 8)?;
                }
            }
        }
        let preference = cublaslt::create_matmul_pref()?;
        let [first, second, output] = gemm.layouts;
        let limit = WORKSPACE_BYTES as u64;
        let attribute = sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES;
        let heuristic = unsafe {
            cublaslt::set_matmul_pref_attribute(preference, attribute, (&limit as *const u64).cast(), 8).and_then(
                |()| {
                    cublaslt::get_matmul_algo_heuristic(
                        gemm.handle,
                        description,
                        first,
                        second,
                        output,
                        output,
                        preference,
                    )
                },
            )
        };
        unsafe { cublaslt::destroy_matmul_pref(preference) }?;
        gemm.algorithm = heuristic?.algo;
        (gemm.alpha, gemm.beta) = match types.scale {
            sys::cudaDataType::CUDA_R_64F => (1f64.to_ne_bytes(), 0f64.to_ne_bytes()),
            sys::cudaDataType::CUDA_R_32I => ((1u64).to_ne_bytes(), 0u64.to_ne_bytes()),
            _ => ((1f32.to_bits() as u64).to_ne_bytes(), 0u64.to_ne_bytes()),
        };
        Ok(gemm)
    }

    /// Queues `c = a × bᵀ`, or `a × b`, as planned, on the stream it was planned for.
    pub fn launch<Input: nk::StorageElement, Output: nk::StorageElement>(
        &self,
        a: &nk::Tensor<Input, nk::UnifiedAllocator>,
        b: &nk::Tensor<Input, nk::UnifiedAllocator>,
        c: &mut nk::Tensor<Output, nk::UnifiedAllocator>,
    ) {
        let [first, second, output] = self.layouts;
        let (alpha, beta) = (self.alpha.as_ptr().cast(), self.beta.as_ptr().cast());
        let workspace = self.workspace.as_ptr() as *mut c_void;
        let target = c.as_mut_ptr().cast::<c_void>();
        unsafe {
            cublaslt::matmul(
                self.handle,
                self.description,
                alpha,
                beta,
                b.as_ptr().cast(),
                first,
                a.as_ptr().cast(),
                second,
                target,
                output,
                target,
                output,
                &self.algorithm,
                workspace,
                WORKSPACE_BYTES,
                self.stream.cast(),
            )
        }
        .expect("cuBLASLt failed to queue its GEMM");
    }
}

impl Drop for CublasLtGemm<'_> {
    fn drop(&mut self) {
        unsafe {
            for layout in self.layouts.into_iter().filter(|layout| !layout.is_null()) {
                let _ = cublaslt::destroy_matrix_layout(layout);
            }
            if !self.description.is_null() {
                let _ = cublaslt::destroy_matmul_desc(self.description);
            }
            let _ = cublaslt::destroy_handle(self.handle);
        }
    }
}

/// cuBLAS's own SYRK over row-major `[count, depth]` vectors, whose lower column-major triangle
/// is the upper row-major one, punned to the scalar it was picked for.
type CublasSyrk =
    unsafe fn(cublas_sys::cublasHandle_t, *const c_void, *mut c_void, usize, usize) -> cublas_sys::cublasStatus_t;

unsafe fn cublas_ssyrk(
    handle: cublas_sys::cublasHandle_t,
    vectors: *const c_void,
    gram: *mut c_void,
    count: usize,
    depth: usize,
) -> cublas_sys::cublasStatus_t {
    let (count, depth) = (count as i64, depth as i64);
    unsafe {
        cublas_sys::cublasSsyrk_v2_64(
            handle,
            cublas_sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
            cublasOperation_t::CUBLAS_OP_T,
            count,
            depth,
            &1.0,
            vectors.cast(),
            depth,
            &0.0,
            gram.cast(),
            count,
        )
    }
}

unsafe fn cublas_dsyrk(
    handle: cublas_sys::cublasHandle_t,
    vectors: *const c_void,
    gram: *mut c_void,
    count: usize,
    depth: usize,
) -> cublas_sys::cublasStatus_t {
    let (count, depth) = (count as i64, depth as i64);
    unsafe {
        cublas_sys::cublasDsyrk_v2_64(
            handle,
            cublas_sys::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
            cublasOperation_t::CUBLAS_OP_T,
            count,
            depth,
            &1.0,
            vectors.cast(),
            depth,
            &0.0,
            gram.cast(),
            count,
        )
    }
}

/// Adds the cuBLASLt product `a × bᵀ` to `group` as `cublaslt`, once its first round matches
/// `expected`, the full product of a SYRK group included.
pub fn bench_cublaslt<T: GpuScalar>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    a: &nk::Tensor<T, nk::UnifiedAllocator>,
    b: &nk::Tensor<T, nk::UnifiedAllocator>,
    expected: &[T::Accumulator],
    upper_only: bool,
) {
    let Some(types) = cublaslt_types::<T>() else {
        return;
    };
    let (rows, columns, depth) = (a.shape()[0], b.shape()[0], a.shape()[1]);
    let gemm = match CublasLtGemm::new(device, types, CublasLtLayout::new(rows, columns, depth)) {
        Ok(gemm) => gemm,
        Err(error) => return println!("{name}/cublaslt is unavailable: {error}"),
    };
    let mut product =
        nk::Tensor::<T::Product, _>::zeros_in(&[rows, columns], device.allocator()).expect("Failed to allocate");
    let launch = |product: &mut nk::Tensor<T::Product, nk::UnifiedAllocator>| {
        gemm.launch(a, b, product);
        device.synchronize();
    };
    launch(&mut product);
    match gpu_check(
        &format!("{name}/cublaslt"),
        product.as_slice(),
        expected,
        columns,
        upper_only,
        GPU_TOLERANCE,
    ) {
        Ok(()) => {
            group.bench_function("cublaslt", |bench| bench.iter(|| launch(&mut product)));
        }
        Err(error) => println!("Skipping a rival that {error}"),
    }
}

/// Adds cuBLAS's own SYRK of `vectors` to `group` as `cublas` for f32 and f64, once its first round
/// matches `expected`, and the full cuBLASLt product for every other scalar.
pub fn bench_cublas_syrk<T: GpuScalar>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    vectors: &nk::Tensor<T, nk::UnifiedAllocator>,
    expected: &[T::Accumulator],
) {
    let syrk: CublasSyrk = match T::DTYPE {
        <f32 as GpuScalar>::DTYPE => cublas_ssyrk,
        <f64 as GpuScalar>::DTYPE => cublas_dsyrk,
        _ => return bench_cublaslt(group, name, device, vectors, vectors, expected, true),
    };
    let (count, depth) = (vectors.shape()[0], vectors.shape()[1]);
    let handle = cublas::create_handle().expect("Failed to create a cuBLAS handle");
    unsafe { cublas::set_stream(handle, device.stream.as_raw().cast()) }.expect("Failed to set the cuBLAS stream");
    let mut gram =
        nk::Tensor::<T::Product, _>::zeros_in(&[count, count], device.allocator()).expect("Failed to allocate");
    let launch = |gram: &mut nk::Tensor<T::Product, nk::UnifiedAllocator>| {
        let status = unsafe { syrk(handle, vectors.as_ptr().cast(), gram.as_mut_ptr().cast(), count, depth) };
        assert_eq!(
            status,
            cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "cuBLAS SYRK failed"
        );
        device.synchronize();
    };
    launch(&mut gram);
    match gpu_check(
        &format!("{name}/cublas"),
        gram.as_slice(),
        expected,
        count,
        true,
        GPU_TOLERANCE,
    ) {
        Ok(()) => {
            group.bench_function("cublas", |bench| bench.iter(|| launch(&mut gram)));
        }
        Err(error) => println!("Skipping a rival that {error}"),
    }
    unsafe { cublas::destroy_handle(handle) }.expect("Failed to destroy the cuBLAS handle");
}
