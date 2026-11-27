//! Metal Performance Shaders, the Apple-GPU rival of the GPU rows, multiplying the unified operands
//! in place on the queue NumKong's kernels use.

use std::ffi::c_void;
use std::ptr::NonNull;

use criterion::measurement::WallTime;
use criterion::BenchmarkGroup;
use numkong::{f16, Tensor, UnifiedAllocator};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2::AnyThread;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLDevice, MTLResourceOptions};
use objc2_metal_performance_shaders::{MPSDataType, MPSMatrix, MPSMatrixDescriptor, MPSMatrixMultiplication};

use crate::{gpu_check, GpuDevice, GpuScalar, GPU_TOLERANCE};

/// The MPS type of `Scalar`'s operands, multiplied into F32, or `None` where MPS cannot; it aborts
/// on any other input type, BF16 included.
fn mps_type<Scalar: GpuScalar>() -> Option<MPSDataType> {
    match Scalar::DTYPE {
        <f32 as GpuScalar>::DTYPE => Some(MPSDataType::Float32),
        <f16 as GpuScalar>::DTYPE => Some(MPSDataType::Float16),
        _ => None,
    }
}

/// A row-major `[rows, columns]` MPS matrix over the unified bytes at `pointer`. NumKong keeps the
/// shared buffer behind each block to itself, so Metal wraps the same bytes again without a copy.
fn matrix(
    metal: &ProtocolObject<dyn MTLDevice>,
    pointer: *mut c_void,
    [rows, columns]: [usize; 2],
    row_bytes: usize,
    data_type: MPSDataType,
) -> Option<Retained<MPSMatrix>> {
    let shared = MTLResourceOptions::StorageModeShared;
    let length = rows * row_bytes;
    let buffer = unsafe {
        metal.newBufferWithBytesNoCopy_length_options_deallocator(NonNull::new(pointer)?, length, shared, None)
    }?;
    unsafe {
        let descriptor = MPSMatrixDescriptor::matrixDescriptorWithRows_columns_rowBytes_dataType(
            rows, columns, row_bytes, data_type,
        );
        Some(MPSMatrix::initWithBuffer_descriptor(
            MPSMatrix::alloc(),
            &buffer,
            &descriptor,
        ))
    }
}

/// Adds the MPS product `a × bᵀ` to `group` as `mps`, once its first round matches `expected`, the
/// full product of a SYRK group included.
pub fn bench_mps<T: GpuScalar>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    name: &str,
    device: &GpuDevice,
    a: &Tensor<T, UnifiedAllocator>,
    b: &Tensor<T, UnifiedAllocator>,
    expected: &[T::Accumulator],
    upper_only: bool,
) {
    let Some(input) = mps_type::<T>() else {
        return;
    };
    let (rows, columns, depth) = (a.shape()[0], b.shape()[0], a.shape()[1]);
    // NumKong's Metal stream is the device's `id<MTLCommandQueue>`.
    let queue = unsafe { &*device.stream.as_raw().cast::<ProtocolObject<dyn MTLCommandQueue>>() };
    let metal = queue.device();
    let mut product =
        Tensor::<T::Product, _>::zeros_in(&[rows, columns], device.allocator()).expect("Failed to allocate");
    let strides = [a, b].map(|operand| operand.stride_bytes(0) as usize);
    let left = matrix(&metal, a.as_ptr().cast_mut().cast(), [rows, depth], strides[0], input);
    let right = matrix(
        &metal,
        b.as_ptr().cast_mut().cast(),
        [columns, depth],
        strides[1],
        input,
    );
    let output_stride = product.stride_bytes(0) as usize;
    let result = matrix(
        &metal,
        product.as_mut_ptr().cast(),
        [rows, columns],
        output_stride,
        MPSDataType::Float32,
    );
    let (Some(left), Some(right), Some(result)) = (left, right, result) else {
        return println!("{name}/mps is unavailable: Metal would not wrap the unified operands");
    };
    let gemm = unsafe {
        MPSMatrixMultiplication::initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta(
            MPSMatrixMultiplication::alloc(),
            &metal,
            false,
            true,
            rows,
            columns,
            depth,
            1.0,
            0.0,
        )
    };
    let launch = || {
        autoreleasepool(|_| {
            let commands = queue.commandBuffer().expect("Failed to make a command buffer");
            unsafe {
                gemm.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix(&commands, &left, &right, &result)
            };
            commands.commit();
            commands.waitUntilCompleted();
            commands.status()
        })
    };
    let status = launch();
    if status != MTLCommandBufferStatus::Completed {
        return println!("{name}/mps is unavailable: its command buffer ended as {status:?}");
    }
    match gpu_check(
        &format!("{name}/mps"),
        product.as_slice(),
        expected,
        columns,
        upper_only,
        GPU_TOLERANCE,
    ) {
        Ok(()) => {
            group.bench_function("mps", |bench| bench.iter(launch));
        }
        Err(error) => println!("Skipping a rival that {error}"),
    }
}
