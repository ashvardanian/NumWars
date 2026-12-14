"""CUDA rivals of the GPU suites: PyTorch on NVIDIA devices and CuPy, over the PyTorch operands NumKong
reads through DLPack."""

from numwars import GpuDevice

try:
    import torch
    import torch.nn.attention as sdpa
except ImportError:
    torch = sdpa = None

try:
    import cupy
except ImportError:
    cupy = None


def dots_rivals(dtype_str: str, a, b) -> dict:
    """The PyTorch and CuPy rounds of `C = A × Bᵀ` for `dtype_str`, by library, each with the output it
    writes and synchronizes. cuBLASLt multiplies E5M2 only against E4M3, and neither library packs nibbles."""
    rounds = {}

    def output(dtype):
        return torch.empty((a.shape[0], b.shape[0]), dtype=dtype, device=a.device)

    if dtype_str in ("f64", "f32", "f16", "bf16"):
        product = output(a.dtype)
        rounds["pytorch"] = (
            lambda: (torch.matmul(a, b.T, out=product), torch.cuda.synchronize(a.device)),
            product,
        )
    elif dtype_str == "e4m3":
        scale, product = torch.ones((), dtype=torch.float32, device=a.device), output(torch.float32)
        rounds["pytorch"] = (
            lambda: (
                torch._scaled_mm(a, b.T, scale, scale, out_dtype=torch.float32, out=product),
                torch.cuda.synchronize(a.device),
            ),
            product,
        )
    elif dtype_str == "i8":
        product = output(torch.int32)
        rounds["pytorch"] = (lambda: (torch._int_mm(a, b.T, out=product), torch.cuda.synchronize(a.device)), product)
    if cupy is not None and dtype_str in ("f64", "f32", "f16"):
        device = cupy.cuda.Device(a.device.index)
        cupy_product = output(a.dtype)
        left, right, target = cupy.from_dlpack(a), cupy.from_dlpack(b).T, cupy.from_dlpack(cupy_product)

        def cupy_round():
            with device:
                cupy.matmul(left, right, out=target)
                device.synchronize()

        rounds["cupy"] = (cupy_round, cupy_product)
    return rounds


# The norm epilogues CuPy fuses after its cuBLAS product, given the row norms of either side.
EPILOGUES = {
    "angular": ("T dot, F norm_a, F norm_b", "F distance", "distance = 1 - (F)dot / (norm_a * norm_b)"),
    "euclidean": (
        "T dot, F norm_a, F norm_b",
        "F distance",
        "distance = sqrt(max(norm_a * norm_a + norm_b * norm_b - 2 * (F)dot, (F)0))",
    ),
}


def similarities_rivals(metric: str, dtype_str: str, a, b) -> dict:
    """The CuPy and PyTorch rounds of `metric` between the rows of `a` and `b`, by library, each returning
    its synchronized output: CuPy's norms of the rows of `a`, cuBLAS product and fused epilogue, and
    `torch.cdist` for Euclidean."""
    rounds = {}
    if cupy is not None and dtype_str in ("f64", "f32", "f16", "bf16"):
        device = cupy.cuda.Device(a.device.index)
        with device:
            left, right = cupy.from_dlpack(a), cupy.from_dlpack(b)
            precision = cupy.float64 if dtype_str == "f64" else cupy.float32
            norms_b = cupy.linalg.norm(right.astype(precision, copy=False), axis=1)
            product = cupy.empty((left.shape[0], right.shape[0]), dtype=left.dtype)
            distances = cupy.empty(product.shape, dtype=precision)
            epilogue = cupy.ElementwiseKernel(*EPILOGUES[metric], name=f"numwars_{metric}s")
            found = torch.from_dlpack(distances)

        def cupy_round():
            with device:
                norms_a = cupy.linalg.norm(
                    left.astype(precision, copy=False), axis=1
                )  # timed: CuPy allocates the norms
                epilogue(cupy.matmul(left, right.T, out=product), norms_a[:, None], norms_b[None, :], distances)
                device.synchronize()
            return found

        rounds["cupy"] = cupy_round
    if metric == "euclidean" and dtype_str in ("f64", "f32"):

        def pytorch_round():
            distances = torch.cdist(a, b)  # timed: torch.cdist allocates its output
            torch.cuda.synchronize(a.device)
            return distances

        rounds["pytorch"] = pytorch_round
    return rounds


# PyTorch's fused attention backends on CUDA, by the name their rows carry.
SDPA_BACKENDS = {"cudnn": "CUDNN_ATTENTION", "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}


def attention_rivals(device: GpuDevice, dtype_str: str, queries, keys, values, head_dim: int) -> dict:
    """PyTorch's fused `scaled_dot_product_attention` over heads-first copies of the `[rows, heads × depth]`
    operands under each backend, by library slug and row label like `<cudnn,cuda:0>`, each with the context
    that selects its backend and a round returning its synchronized `[1, heads, queries, depth]` output."""
    if dtype_str not in ("bf16", "f16"):
        return {}
    heads_first = [
        tensor.view(tensor.shape[0], -1, head_dim).transpose(0, 1).contiguous()[None]
        for tensor in (queries, keys, values)
    ]

    def torch_round():
        attended = torch.nn.functional.scaled_dot_product_attention(
            *heads_first, enable_gqa=True
        )  # timed: SDPA allocates its output
        torch.cuda.synchronize(queries.device)
        return attended

    return {
        ("torch", f"<{backend},cuda:{device.ordinal}>"): (
            torch_round,
            sdpa.sdpa_kernel(getattr(sdpa.SDPBackend, member)),
        )
        for backend, member in SDPA_BACKENDS.items()
    }
