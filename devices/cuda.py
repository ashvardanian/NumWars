"""CUDA rivals of the GPU suites: PyTorch on NVIDIA devices and CuPy, over the PyTorch operands NumKong
reads through DLPack."""


def dots_rivals(dtype_str: str, a, b) -> dict:
    """The PyTorch and CuPy rounds of `C = A × Bᵀ` for `dtype_str`, by library, each with the output it
    writes and synchronizes. cuBLASLt multiplies E5M2 only against E4M3, and neither library packs nibbles."""
    import torch

    rounds = {}

    def output(dtype):
        return torch.empty((a.shape[0], b.shape[0]), dtype=dtype, device=a.device)

    if dtype_str in ("f64", "f32", "f16", "bf16"):
        product = output(a.dtype)
        rounds["pytorch"] = (lambda: torch.matmul(a, b.T, out=product), product)
    elif dtype_str == "e4m3":
        scale, product = torch.ones((), dtype=torch.float32, device=a.device), output(torch.float32)
        rounds["pytorch"] = (
            lambda: torch._scaled_mm(a, b.T, scale, scale, out_dtype=torch.float32, out=product),
            product,
        )
    elif dtype_str == "i8":
        product = output(torch.int32)
        rounds["pytorch"] = (lambda: torch._int_mm(a, b.T, out=product), product)
    try:
        import cupy
    except ImportError:
        cupy = None
    if cupy is not None and dtype_str in ("f64", "f32", "f16"):
        cupy_product = output(a.dtype)
        left, right, target = cupy.from_dlpack(a), cupy.from_dlpack(b).T, cupy.from_dlpack(cupy_product)
        rounds["cupy"] = (lambda: cupy.matmul(left, right, out=target), cupy_product)
    return {
        library: ((lambda multiply=multiply: (multiply(), torch.cuda.synchronize(a.device))), product)
        for library, (multiply, product) in rounds.items()
    }


# The norm epilogues CuPy fuses after its cuBLAS product, reading norms computed beforehand.
EPILOGUES = {
    "angular": ("T dot, F inverse_a, F inverse_b", "F distance", "distance = 1 - (F)dot * inverse_a * inverse_b"),
    "euclidean": (
        "T dot, F squared_a, F squared_b",
        "F distance",
        "distance = sqrt(max(squared_a + squared_b - 2 * (F)dot, (F)0))",
    ),
}


def similarities_rivals(metric: str, dtype_str: str, a, b) -> dict:
    """The CuPy and PyTorch rounds of `metric` between the rows of `a` and `b`, by library, each returning
    its synchronized output: CuPy's cuBLAS product and fused epilogue, and `torch.cdist` for Euclidean."""
    import torch

    rounds = {}
    try:
        import cupy
    except ImportError:
        cupy = None
    if cupy is not None and dtype_str in ("f64", "f32", "f16", "bf16"):
        left, right = cupy.from_dlpack(a), cupy.from_dlpack(b)
        precision = cupy.float64 if dtype_str == "f64" else cupy.float32
        squared_a = (left.astype(precision) ** 2).sum(axis=1)
        squared_b = (right.astype(precision) ** 2).sum(axis=1)
        if metric == "angular":
            squared_a, squared_b = 1 / cupy.sqrt(squared_a), 1 / cupy.sqrt(squared_b)
        norms = squared_a[:, None], squared_b[None, :]
        product = cupy.empty((left.shape[0], right.shape[0]), dtype=left.dtype)
        distances = cupy.empty(product.shape, dtype=precision)
        epilogue = cupy.ElementwiseKernel(*EPILOGUES[metric], name=f"numwars_{metric}s")

        def cupy_round():
            epilogue(cupy.matmul(left, right.T, out=product), *norms, distances)
            torch.cuda.synchronize(a.device)
            return torch.from_dlpack(distances)

        rounds["cupy"] = cupy_round
    if metric == "euclidean" and dtype_str in ("f64", "f32"):

        def pytorch_round():
            distances = torch.cdist(a, b)
            torch.cuda.synchronize(a.device)
            return distances

        rounds["pytorch"] = pytorch_round
    return rounds


# PyTorch's fused attention backends on CUDA, by the name their rows carry.
SDPA_BACKENDS = {"cudnn": "CUDNN_ATTENTION", "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}


def attention_rivals(device, dtype_str: str, queries, keys, values, head_dim: int) -> dict:
    """PyTorch's fused `scaled_dot_product_attention` over heads-first copies of the `[rows, heads × depth]`
    operands under each backend, by library slug and row label like `<cudnn,cuda:0>`, each round returning
    its synchronized `[1, heads, queries, depth]` output."""
    import torch
    import torch.nn.attention as sdpa

    if dtype_str not in ("bf16", "f16"):
        return {}
    heads_first = [
        tensor.view(tensor.shape[0], -1, head_dim).transpose(0, 1).contiguous()[None]
        for tensor in (queries, keys, values)
    ]
    rounds = {}
    for backend, member in SDPA_BACKENDS.items():

        def torch_round(member=member):
            with sdpa.sdpa_kernel(getattr(sdpa.SDPBackend, member)), torch.no_grad():
                attended = torch.nn.functional.scaled_dot_product_attention(*heads_first)
            torch.cuda.synchronize(queries.device)
            return attended

        rounds["torch", f"<{backend},cuda:{device.ordinal}>"] = torch_round
    return rounds
