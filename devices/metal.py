"""Metal rivals of the GPU suites: PyTorch on MPS and MLX, over copies of the host operands in the unified
memory of an Apple GPU, beside the copies NumKong's own Metal rows read. Each round returns PyTorch tensors,
which MLX arrays and NumKong tensors become through DLPack without a copy."""

import contextlib

import numkong as nk

from numwars import GpuDevice

try:
    import torch
except ImportError:
    torch = None

try:
    import mlx.core as mx
except ImportError:
    mx = None

# The dtypes MPS and MLX both hold on the GPU, by the name rows carry, and their type in either library.
DTYPES = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "i8": "int8"}


def numkong_operand(device: GpuDevice, host):
    """A copy of `host` in NumKong's unified memory on `device`, the only memory its Metal kernels reach."""
    return nk.Tensor(host).copy(capabilities=device.capabilities, stream=device.stream)


def torch_operand(host, dtype_str: str):
    """The bits of `host` in a PyTorch tensor on MPS."""
    return torch.from_numpy(host.view(f"i{host.itemsize}")).view(getattr(torch, DTYPES[dtype_str])).to("mps")


def mlx_operand(host, dtype_str: str):
    """The bits of `host` in an MLX array."""
    return mx.array(host.view(f"i{host.itemsize}")).view(getattr(mx, DTYPES[dtype_str]))


def dots_rivals(dtype_str: str, a_host, b_host) -> dict:
    """The PyTorch and MLX rounds of `C = A × Bᵀ` for `dtype_str`, by library, each with the output it
    writes and synchronizes. MPS has no `torch._scaled_mm`, and MLX multiplies only floats."""
    if dtype_str not in DTYPES:
        return {}
    a = torch_operand(a_host, dtype_str)
    b = a if b_host is a_host else torch_operand(b_host, dtype_str)
    product = torch.empty((a.shape[0], b.shape[0]), dtype=torch.int32 if dtype_str == "i8" else a.dtype, device="mps")
    if dtype_str == "i8":
        return {"pytorch": (lambda: (torch._int_mm(a, b.T, out=product), torch.mps.synchronize()), product)}
    left = mlx_operand(a_host, dtype_str)
    right = left if b_host is a_host else mlx_operand(b_host, dtype_str)
    # MLX takes no `out=`, so the product checked is one evaluated ahead of the timed rounds.
    checked = left @ right.T
    mx.eval(checked)
    return {
        "pytorch": (lambda: (torch.matmul(a, b.T, out=product), torch.mps.synchronize()), product),
        "mlx": (lambda: mx.eval(left @ right.T), torch.from_dlpack(checked)),  # timed: MLX allocates its product
    }


def similarities_rivals(metric: str, dtype_str: str, a_host, b_host) -> dict:
    """The MLX and PyTorch rounds of `metric` between the rows of `a_host` and `b_host`, by library, each
    returning its synchronized output: MLX's row norms of `a_host`, product and compiled epilogue over the
    other side's norms computed beforehand, as CuPy races on CUDA, and `torch.cdist` for Euclidean, as MPS
    holds no FP64."""
    rounds = {}
    if dtype_str in ("f32", "f16", "bf16"):
        left = mlx_operand(a_host, dtype_str)
        right = left if b_host is a_host else mlx_operand(b_host, dtype_str)

        def norms(side):
            return mx.linalg.norm(side.astype(mx.float32), axis=1)

        epilogues = {
            "angular": lambda dot, side, norms_b: 1 - dot.astype(mx.float32) / (norms(side)[:, None] * norms_b),
            "euclidean": lambda dot, side, norms_b: mx.sqrt(
                mx.maximum(norms(side)[:, None] ** 2 + norms_b**2 - 2 * dot.astype(mx.float32), 0)
            ),
        }
        norms_b = norms(right)[None, :]
        mx.eval(norms_b)
        epilogue = mx.compile(epilogues[metric])
        # MLX takes no `out=`, so the distances checked are ones evaluated ahead of the timed rounds.
        checked = epilogue(left @ right.T, left, norms_b)
        mx.eval(checked)
        found = torch.from_dlpack(checked)

        def mlx_round():
            mx.eval(epilogue(left @ right.T, left, norms_b))  # timed: MLX allocates its product and distances
            return found

        rounds["mlx"] = mlx_round
    if metric == "euclidean" and dtype_str == "f32":
        a = torch_operand(a_host, dtype_str)
        b = a if b_host is a_host else torch_operand(b_host, dtype_str)

        def pytorch_round():
            distances = torch.cdist(a, b)  # timed: torch.cdist allocates its output
            torch.mps.synchronize()
            return distances

        rounds["pytorch"] = pytorch_round
    return rounds


def attention_rivals(device: GpuDevice, dtype_str: str, hosts, head_dim: int) -> dict:
    """PyTorch's and MLX's fused scaled-dot-product attention over heads-first copies of the `[rows, heads ×
    depth]` host queries, keys and values, by library slug and row label like `<metal:0>`, each with the
    context its rounds run in and a round returning its synchronized `[1, heads, queries, depth]` output.
    MPS ignores PyTorch's backend choice, so its rows name none."""
    if dtype_str not in ("bf16", "f16"):
        return {}
    queries, keys, values = (
        torch_operand(host, dtype_str).view(host.shape[0], -1, head_dim).transpose(0, 1).contiguous()[None]
        for host in hosts
    )
    mlx_operands = [
        mx.contiguous(mlx_operand(host, dtype_str).reshape(host.shape[0], -1, head_dim).transpose(1, 0, 2))[None]
        for host in hosts
    ]
    mx.eval(*mlx_operands)
    checked = mx.fast.scaled_dot_product_attention(*mlx_operands, scale=head_dim**-0.5)
    mx.eval(checked)
    found = torch.from_dlpack(checked)

    def torch_round():
        attended = torch.nn.functional.scaled_dot_product_attention(
            queries, keys, values, enable_gqa=True
        )  # timed: SDPA allocates its output
        torch.mps.synchronize()
        return attended

    def mlx_round():
        mx.eval(
            mx.fast.scaled_dot_product_attention(*mlx_operands, scale=head_dim**-0.5)
        )  # timed: MLX allocates its output
        return found

    return {
        ("torch", device.label): (torch_round, torch.no_grad()),
        ("mlx", device.label): (mlx_round, contextlib.nullcontext()),
    }
