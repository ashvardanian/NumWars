"""ROCm rivals of the GPU suites: PyTorch built for ROCm, which drives AMD devices through its `torch.cuda`
API under `cuda:N` names, over the PyTorch operands NumKong reads through DLPack."""

from numwars import GpuDevice

try:
    import torch
    import torch.nn.attention as sdpa
except ImportError:
    torch = sdpa = None


def dots_rivals(dtype_str: str, a, b) -> dict:
    """PyTorch's rounds of `C = A × Bᵀ` for the floats, by library, each with the output it writes and
    synchronizes."""
    if dtype_str not in ("f64", "f32", "f16", "bf16"):
        return {}
    product = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
    return {"pytorch": (lambda: (torch.matmul(a, b.T, out=product), torch.cuda.synchronize(a.device)), product)}


def similarities_rivals(metric: str, dtype_str: str, a, b) -> dict:
    """`torch.cdist` between the rows of `a` and `b` for Euclidean distances, by library, returning its
    synchronized output."""
    if metric != "euclidean" or dtype_str not in ("f64", "f32"):
        return {}

    def pytorch_round():
        distances = torch.cdist(a, b)  # timed: torch.cdist allocates its output
        torch.cuda.synchronize(a.device)
        return distances

    return {"pytorch": pytorch_round}


# PyTorch's fused attention backends on ROCm, by the name their rows carry, as cuDNN is NVIDIA's.
SDPA_BACKENDS = {"flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}


def attention_rivals(device: GpuDevice, dtype_str: str, queries, keys, values, head_dim: int) -> dict:
    """PyTorch's fused `scaled_dot_product_attention` over heads-first copies of the `[rows, heads × depth]`
    operands under each backend, by library slug and row label like `<flash,rocm:0>`, each with the context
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
        ("torch", f"<{backend},rocm:{device.ordinal}>"): (
            torch_round,
            sdpa.sdpa_kernel(getattr(sdpa.SDPBackend, member)),
        )
        for backend, member in SDPA_BACKENDS.items()
    }
