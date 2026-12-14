#!/usr/bin/env python3
"""
Ragged scaled-dot-product attention benchmarks: NumKong vs PyTorch vs NumPy.

Computes O = softmax(Q K^T / sqrt(d)) V for a single ragged segment with NUMWARS_HEADS_QUERY query
heads over NUMWARS_HEADS_SHARED key-value heads, comparing NumKong's pre-packed KV-cache kernels
against PyTorch's fused CPU `scaled_dot_product_attention` and a NumPy matmul + softmax baseline,
which repeats each key-value head.

With a CUDA or ROCm build of NumKong and PyTorch's, each GPU in NUMWARS_DEVICES adds rows named like
`attention/numkong/bf16/16384x128x16384<cuda:0>` for every dtype NumKong's GPU attention takes,
against PyTorch's fused `scaled_dot_product_attention` under each backend that accepts the shape,
labelled like `<cudnn,cuda:0>`, and on CUDA a CuPy matmul + softmax floor mirroring the NumPy one.
A Metal device adds NumKong's rows over copies in its unified memory, and PyTorch's MPS and MLX's fused
attention, labelled like `<metal:0>`. Every round synchronizes, and a first round that strays from
NumKong's CPU attention on the leading queries is marked ✗.

Can be run with uv:
    uv run --with numkong,numpy,tabulate,torch attention/bench.py

Or with traditional pip:
    pip install -e ".[attention]"
    python attention/bench.py
"""

import contextlib
import json
import sys
from dataclasses import dataclass

import numpy as np

from devices import cuda, metal, rocm
from numwars import (
    GpuDevice,
    Settings,
    calculate_gso_per_sec,
    format_duration,
    gpu_check,
    gpu_devices,
    measure_average_duration,
    numkong_dtype_name,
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
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

try:
    import cupy
except ImportError:
    cupy = None


@dataclass
class BenchmarkResult:
    library: str
    input_dtype: str
    output_dtype: str
    display_signature: str
    kv_length: int
    head_dim: int
    query_count: int
    duration_secs: float
    gso_per_sec: float
    device: str = ""
    mismatch: str = ""


def display_signature_name(input_dtype: str, output_dtype: str) -> str:
    return f"{input_dtype} → {output_dtype}"


def attention_operations(heads: int, kv_length: int, head_dim: int, query_count: int) -> int:
    # Q·K^T and P·V each cost 2·h·q·kv·d scalar operations, h counting query heads
    return 4 * heads * query_count * kv_length * head_dim


def benchmark_numkong(
    kv_length: int, head_dim: int, query_count: int, dtype_str: str, settings: Settings
) -> BenchmarkResult:
    rng = np.random.default_rng(settings.seed)
    row_width, kv_width = settings.heads_query * head_dim, settings.heads_shared * head_dim
    if dtype_str == "i8":
        queries = nk.Tensor(rng.integers(-32, 32, (query_count, row_width)).astype(np.int8))
        keys = nk.Tensor(rng.integers(-32, 32, (kv_length, kv_width)).astype(np.int8))
        values = nk.Tensor(rng.integers(-32, 32, (kv_length, kv_width)).astype(np.int8))
    else:
        queries = nk.Tensor((rng.standard_normal((query_count, row_width)) * 0.3).astype(np.float32)).astype(dtype_str)
        keys = nk.Tensor((rng.standard_normal((kv_length, kv_width)) * 0.3).astype(np.float32)).astype(dtype_str)
        values = nk.Tensor((rng.standard_normal((kv_length, kv_width)) * 0.3).astype(np.float32)).astype(dtype_str)
    kv_offsets = np.array([0, kv_length], dtype=np.uint32)
    query_offsets = np.array([0, query_count], dtype=np.uint32)
    packed = nk.attention_pack(keys, values, key_offsets=kv_offsets, depth=head_dim, threads=settings.threads)
    outputs = nk.zeros((query_count, row_width), dtype="float32")

    duration = measure_average_duration(
        lambda: nk.attention_packed(
            queries, packed, query_offsets=query_offsets, out=outputs, threads=settings.threads
        ),
        settings,
    )
    num_operations = attention_operations(settings.heads_query, kv_length, head_dim, query_count)
    return BenchmarkResult(
        library="NumKong",
        input_dtype=dtype_str,
        output_dtype="f32",
        display_signature=display_signature_name(dtype_str, "f32"),
        kv_length=kv_length,
        head_dim=head_dim,
        query_count=query_count,
        duration_secs=duration,
        gso_per_sec=calculate_gso_per_sec(num_operations, duration),
    )


def benchmark_torch(
    kv_length: int, head_dim: int, query_count: int, dtype_str: str, settings: Settings
) -> BenchmarkResult:
    dtype = {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}[dtype_str]
    generator = torch.Generator().manual_seed(settings.seed)
    queries = torch.randn(1, settings.heads_query, query_count, head_dim, generator=generator).to(dtype) * 0.3
    keys = torch.randn(1, settings.heads_shared, kv_length, head_dim, generator=generator).to(dtype) * 0.3
    values = torch.randn(1, settings.heads_shared, kv_length, head_dim, generator=generator).to(dtype) * 0.3

    with torch.no_grad():
        duration = measure_average_duration(
            lambda: F.scaled_dot_product_attention(
                queries, keys, values, enable_gqa=True
            ),  # timed: SDPA allocates its output
            settings,
            dtype_str,
        )
    num_operations = attention_operations(settings.heads_query, kv_length, head_dim, query_count)
    return BenchmarkResult(
        library="PyTorch",
        input_dtype=dtype_str,
        output_dtype=dtype_str,
        display_signature=display_signature_name(dtype_str, dtype_str),
        kv_length=kv_length,
        head_dim=head_dim,
        query_count=query_count,
        duration_secs=duration,
        gso_per_sec=calculate_gso_per_sec(num_operations, duration),
    )


def composed_operands(
    kv_length: int, head_dim: int, query_count: int, settings: Settings
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.float32]:
    """Heads-first F32 queries, keys and values of the matmul + softmax compositions, each key-value head
    repeated for the query heads sharing it, and their F32 softmax scale."""
    rng = np.random.default_rng(settings.seed)
    group = settings.heads_query // settings.heads_shared
    queries = (rng.standard_normal((settings.heads_query, query_count, head_dim)) * 0.3).astype(np.float32)
    kv_shape = (settings.heads_shared, kv_length, head_dim)
    keys, values = (np.repeat((rng.standard_normal(kv_shape) * 0.3).astype(np.float32), group, 0) for _ in range(2))
    return queries, keys, values, np.float32(1 / np.sqrt(head_dim))


def benchmark_numpy(kv_length: int, head_dim: int, query_count: int, settings: Settings) -> BenchmarkResult:
    queries, keys, values, scale = composed_operands(kv_length, head_dim, query_count, settings)

    def _numpy_attention():
        scores = np.matmul(queries, keys.transpose(0, 2, 1))  # timed: NumPy allocates each step
        np.multiply(scores, scale, out=scores, dtype=np.float32)
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        return np.matmul(weights, values)  # timed: NumPy allocates each step

    duration = measure_average_duration(_numpy_attention, settings, "f32")
    num_operations = attention_operations(settings.heads_query, kv_length, head_dim, query_count)
    return BenchmarkResult(
        library="NumPy",
        input_dtype="f32",
        output_dtype="f32",
        display_signature=display_signature_name("f32", "f32"),
        kv_length=kv_length,
        head_dim=head_dim,
        query_count=query_count,
        duration_secs=duration,
        gso_per_sec=calculate_gso_per_sec(num_operations, duration),
    )


# Relative error a GPU row may show against the CPU, which sums the keys in another order.
GPU_TOLERANCE = 1e-3

# The spacing at 1 of each precision NumKong rounds the softmax weights to before `P × V`, per input dtype:
# BF16 for `bf16`, F16 for `f16`, E4M3 for `e4m3` as SM120 rounds them for its native MMAs, and the 1/255
# steps of the U8 weights `i8` quantizes to.
WEIGHTS_EPSILONS = {"bf16": 2**-7, "f16": 2**-10, "e4m3": 2**-3, "i8": 1 / 255}

# Relative error NumKong's GPU rows may show against its CPU attention: twice the spacing of the weights
# each side rounds, the rounding the dots suite grants a rival's output, or the summation tolerance if larger.
NUMKONG_TOLERANCES = {dtype: max(GPU_TOLERANCE, 2 * epsilon) for dtype, epsilon in WEIGHTS_EPSILONS.items()}

# Leading queries a GPU result's first round is compared on.
CHECKED_ROWS = 16

# NumKong's GPU attention dtypes and the PyTorch type holding their bits.
GPU_DTYPES = {"bf16": "bfloat16", "f16": "float16", "e4m3": "float8_e4m3fn", "i8": "int8"}

# The libraries with GPU rows, by the slug their row names carry.
GPU_LIBRARIES = {"numkong": "NumKong", "torch": "PyTorch", "mlx": "MLX"}


def gpu_operands(rows: int, width: int, dtype_str: str, rng: np.random.Generator) -> np.ndarray:
    """Random `[rows, width]` operands as a host array NumKong's CPU kernels read: floats normal with a 0.3
    deviation and `i8` within ±32, as the CPU rows draw."""
    if dtype_str == "i8":
        return rng.integers(-32, 32, (rows, width)).astype(np.int8)
    return (rng.standard_normal((rows, width)) * 0.3).astype(np.float32).astype(parse_numpy_dtype(dtype_str))


def torch_operand(device: GpuDevice, host: np.ndarray, dtype_str: str):
    """The bits of `host` in a PyTorch tensor on a CUDA or ROCm `device`, which PyTorch names `cuda:N` for
    both vendors."""
    bits = torch.from_numpy(host.view(f"u{host.itemsize}"))
    return bits.to(f"cuda:{device.ordinal}").view(getattr(torch, GPU_DTYPES[dtype_str]))


def pinned_offsets(count: int) -> np.ndarray:
    """The offsets `[0, count]` of one segment, in pinned memory the host and a GPU both read."""
    return torch.tensor([0, count], dtype=torch.int32).pin_memory().numpy().view(np.uint32)


def gpu_result(library: str, dtype_str: str, output_dtype: str, shape: tuple, duration: float, label: str, mismatch):
    _, kv_length, head_dim, query_count = shape
    return BenchmarkResult(
        library=library,
        input_dtype=dtype_str,
        output_dtype=output_dtype,
        display_signature=display_signature_name(dtype_str, output_dtype),
        kv_length=kv_length,
        head_dim=head_dim,
        query_count=query_count,
        duration_secs=duration,
        gso_per_sec=calculate_gso_per_sec(attention_operations(*shape), duration),
        device=label,
        mismatch="✗" if mismatch else "",
    )


def numkong_gpu_round(device: GpuDevice, queries, keys, values, head_dim: int, dtype_str: str):
    """NumKong's attention of PyTorch operands on a CUDA or ROCm `device`, returning its synchronized output."""
    nk_dtype = numkong_dtype_name(dtype_str)
    pack_bytes = nk.AttentionPackedMatrix.pack_size(
        keys.shape[1] // head_dim, head_dim, keys.shape[0], 1, nk_dtype, capabilities=int(device.capabilities)
    )
    storage = torch.empty(pack_bytes, dtype=torch.uint8, device=queries.device)
    key_offsets, query_offsets = pinned_offsets(keys.shape[0]), pinned_offsets(queries.shape[0])
    key_values = nk.attention_pack(
        nk.from_dlpack(keys),
        nk.from_dlpack(values),
        key_offsets=key_offsets,
        depth=head_dim,
        out=nk.from_dlpack(storage),
        stream=device.stream,
    )
    # The pack reads `key_offsets` on the stream, and they are freed on return.
    nk.synchronize(device.capabilities, stream=device.stream)
    output = torch.empty(queries.shape, dtype=torch.float32, device=queries.device)
    queries_tensor, output_tensor = nk.from_dlpack(queries), nk.from_dlpack(output)

    def numkong_round():
        nk.attention_packed(
            queries_tensor, key_values, query_offsets=query_offsets, out=output_tensor, stream=device.stream
        )
        nk.synchronize(device.capabilities, stream=device.stream)
        return output

    return numkong_round


def numkong_metal_round(device: GpuDevice, queries_host, keys_host, values_host, head_dim: int, dtype_str: str):
    """NumKong's attention of copies of the host operands on a Metal `device`, returning its synchronized output."""
    nk_dtype = numkong_dtype_name(dtype_str)
    pack_bytes = nk.AttentionPackedMatrix.pack_size(
        keys_host.shape[1] // head_dim, head_dim, keys_host.shape[0], 1, nk_dtype, capabilities=int(device.capabilities)
    )
    storage = metal.numkong_operand(device, nk.zeros((pack_bytes,), dtype="uint8"))
    key_offsets, query_offsets = (
        metal.numkong_operand(device, np.array([0, count], dtype=np.uint32))
        for count in (keys_host.shape[0], queries_host.shape[0])
    )
    key_values = nk.attention_pack(
        metal.numkong_operand(device, keys_host),
        metal.numkong_operand(device, values_host),
        key_offsets=key_offsets,
        depth=head_dim,
        out=storage,
        capabilities=device.capabilities,
        stream=device.stream,
    )
    queries = metal.numkong_operand(device, queries_host)
    output = metal.numkong_operand(device, nk.zeros(queries_host.shape, dtype="float32"))
    found = torch.from_dlpack(output)

    def numkong_round():
        nk.attention_packed(queries, key_values, query_offsets=query_offsets, out=output, stream=device.stream)
        nk.synchronize(device.capabilities, stream=device.stream)
        return found

    return numkong_round


def benchmark_gpu(
    device: GpuDevice, kv_length: int, head_dim: int, query_count: int, dtype_str: str, settings: Settings
) -> list[BenchmarkResult]:
    """NumKong's attention on `device` and its vendor's fused rivals, each first round compared with
    NumKong's CPU attention on the leading queries, printing and marking any mismatch."""
    shape = (settings.heads_query, kv_length, head_dim, query_count)
    size = f"{kv_length}x{head_dim}x{query_count}"
    rng = np.random.default_rng(settings.seed)
    width, kv_width = settings.heads_query * head_dim, settings.heads_shared * head_dim
    hosts = [
        gpu_operands(rows, columns, dtype_str, rng)
        for rows, columns in ((query_count, width), (kv_length, kv_width), (kv_length, kv_width))
    ]
    match device.vendor:
        case "cuda":
            operands = [torch_operand(device, host, dtype_str) for host in hosts]
            numkong = {("numkong", device.label): numkong_gpu_round(device, *operands, head_dim, dtype_str)}
            rivals = cuda.attention_rivals(device, dtype_str, *operands, head_dim)
        case "rocm":
            operands = [torch_operand(device, host, dtype_str) for host in hosts]
            numkong = {("numkong", device.label): numkong_gpu_round(device, *operands, head_dim, dtype_str)}
            rivals = rocm.attention_rivals(device, dtype_str, *operands, head_dim)
        case "metal":
            numkong = {("numkong", device.label): numkong_metal_round(device, *hosts, head_dim, dtype_str)}
            rivals = metal.attention_rivals(device, dtype_str, hosts, head_dim)
    # The rivals round their scores, weights and outputs to their input precision.
    rounds = {
        key: (one_round, contextlib.nullcontext(), "f32", NUMKONG_TOLERANCES[dtype_str])
        for key, one_round in numkong.items()
    }
    for key, (one_round, context) in rivals.items():
        rounds[key] = (
            one_round,
            context,
            dtype_str,
            max(GPU_TOLERANCE, 2 * torch.finfo(getattr(torch, GPU_DTYPES[dtype_str])).eps),
        )
    names = {(slug, label): f"attention/{slug}/{dtype_str}/{size}{label}" for slug, label in rounds}
    if not any(map(settings.selects, names.values())):
        return []
    queries_host, keys_host, values_host = hosts
    leading = min(CHECKED_ROWS, query_count)
    reference = nk.attention_pack(
        keys_host, values_host, key_offsets=np.array([0, kv_length], np.uint32), depth=head_dim
    )
    expected = np.asarray(
        nk.attention_packed(queries_host[:leading], reference, query_offsets=np.array([0, leading], np.uint32))
    )

    results = []
    for (slug, label), (one_round, context, output_dtype, tolerance) in rounds.items():
        name = names[slug, label]
        if not settings.selects(name):
            continue
        if settings.output == "table":
            print(f"Benchmarking {name}")
        with context:
            try:
                found = one_round()
            except RuntimeError as error:  # a backend that declines this shape or device skips its own row
                print(f"Skipping {name}: {str(error).splitlines()[0]}")
                continue
            if found.dim() == 4:  # PyTorch's heads-first [1, heads, queries, depth] back to [queries, heads × depth]
                found = found[0].transpose(0, 1).reshape(query_count, width)
            mismatch = gpu_check(name, found[:leading].cpu().double().numpy(), expected, False, tolerance)
            if mismatch:
                print(f"✗ {mismatch}")
            duration = measure_average_duration(one_round, settings, output_dtype)
        results.append(gpu_result(GPU_LIBRARIES[slug], dtype_str, output_dtype, shape, duration, label, mismatch))
    torch.cuda.empty_cache()
    return results


def benchmark_cupy_gpu(
    device: GpuDevice, kv_length: int, head_dim: int, query_count: int, settings: Settings
) -> list[BenchmarkResult]:
    """The NumPy matmul + softmax composition on `device` through CuPy in F32, its first round compared
    with NumPy on the leading queries."""
    name = f"attention/cupy/f32/{kv_length}x{head_dim}x{query_count}{device.label}"
    if not settings.selects(name):
        return []
    if cupy is None:
        return []
    queries_host, keys_host, values_host, scale = composed_operands(kv_length, head_dim, query_count, settings)
    leading = min(CHECKED_ROWS, query_count)
    scores = np.matmul(queries_host[:, :leading], keys_host.transpose(0, 2, 1)) * scale
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = np.matmul(weights / weights.sum(axis=-1, keepdims=True), values_host).transpose(1, 0, 2)
    with cupy.cuda.Device(device.ordinal):
        queries, keys, values = (cupy.asarray(array) for array in (queries_host, keys_host, values_host))

        def cupy_round():
            scores = cupy.matmul(queries, keys.transpose(0, 2, 1))  # timed: CuPy allocates each step
            cupy.multiply(scores, scale, out=scores, dtype=cupy.float32)
            scores -= scores.max(axis=-1, keepdims=True)
            weights = cupy.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            attended = cupy.matmul(weights, values)  # timed: CuPy allocates each step
            cupy.cuda.Device().synchronize()
            return attended

        if settings.output == "table":
            print(f"Benchmarking {name}")
        found = cupy_round()[:, :leading].get().transpose(1, 0, 2)
        mismatch = gpu_check(name, found.reshape(leading, -1), expected.reshape(leading, -1), False, GPU_TOLERANCE)
        if mismatch:
            print(f"✗ {mismatch}")
        duration = measure_average_duration(cupy_round, settings, "f32")
        cupy.get_default_memory_pool().free_all_blocks()
    shape = (settings.heads_query, kv_length, head_dim, query_count)
    return [gpu_result("CuPy", "f32", "f32", shape, duration, device.label, mismatch)]


def result_to_entry(result: BenchmarkResult) -> dict:
    return {
        "suite": "attention",
        "workload": "attention",
        "benchmark_id": f"attention/{result.library.lower()}/{result.input_dtype}/"
        f"{result.kv_length}x{result.head_dim}x{result.query_count}{result.device}",
        "library": result.library,
        "dtype": result.input_dtype,
        "input_dtype": result.input_dtype,
        "output_dtype": result.output_dtype,
        "display_dtype": result.display_signature,
        "display_signature": result.display_signature,
        "accumulator_dtype": "f32",
        "height": result.kv_length,
        "width": result.head_dim,
        "depth": result.query_count,
        "primary_value": result.gso_per_sec,
        "unit": "GSO/s",
        "duration_secs": result.duration_secs,
    }


def main():
    settings = read_settings("attention")
    if settings.output == "table":
        print_settings(settings)

    kv_length, head_dim, query_count = settings.dims_height, settings.dims_width, settings.dims_depth

    metadata = {
        "kv_length": kv_length,
        "head_dim": head_dim,
        "query_count": query_count,
        "heads_query": settings.heads_query,
        "heads_shared": settings.heads_shared,
        "numkong_version": getattr(nk, "__version__", None),
        "numpy_version": np.__version__,
        "torch_version": getattr(torch, "__version__", None) if torch else None,
    }

    candidates = [
        ("numkong", "bf16"),
        ("numkong", "f16"),
        ("numkong", "e4m3"),
        ("numkong", "i8"),
        ("torch", "f32"),
        ("torch", "bf16"),
        ("torch", "f16"),
        ("numpy", "f32"),
    ]

    all_results: list[BenchmarkResult] = []
    for library_slug, dtype in candidates:
        benchmark_name = f"attention/{library_slug}/{dtype}/{kv_length}x{head_dim}x{query_count}"
        if not settings.selects(benchmark_name):
            continue
        if library_slug == "torch" and torch is None:
            continue
        if settings.output == "table":
            print(f"Benchmarking {benchmark_name}")
        if library_slug == "numkong":
            all_results.append(benchmark_numkong(kv_length, head_dim, query_count, dtype, settings))
        elif library_slug == "torch":
            all_results.append(benchmark_torch(kv_length, head_dim, query_count, dtype, settings))
        else:
            all_results.append(benchmark_numpy(kv_length, head_dim, query_count, settings))

    for device in gpu_devices(settings):
        for dtype in GPU_DTYPES:
            all_results.extend(benchmark_gpu(device, kv_length, head_dim, query_count, dtype, settings))
        all_results.extend(benchmark_cupy_gpu(device, kv_length, head_dim, query_count, settings))

    if settings.output == "json":
        print(
            json.dumps(
                {
                    "suite": "attention",
                    "settings": metadata,
                    "results": [result_to_entry(r) for r in all_results],
                },
                indent=2,
            )
        )
        return

    if not all_results:
        print("No benchmarks were run.")
        return

    heads = f"{settings.heads_query} heads over {settings.heads_shared} key-value heads"
    print(f"Attention: {heads}, Q({query_count}×{head_dim}) over KV({kv_length}×{head_dim})")
    print()
    table_rows = [
        {
            "Library": f"{result.library}{result.device}{result.mismatch}",
            "Precision": result.display_signature,
            "GSO/s": f"{result.gso_per_sec:.2f}",
            "Time": format_duration(result.duration_secs),
        }
        for result in all_results
    ]
    print_results_table(table_rows)


if __name__ == "__main__":
    main()
