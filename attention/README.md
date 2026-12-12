# Attention Benchmarks

Ragged scaled-dot-product attention over a pre-packed KV cache with 8 heads:

$$O = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

Speeds are in scalar operations per second: GSO/s on CPUs and TSO/s on GPUs.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, with the same input type; `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong's attention kernels are mixed-precision by design: _bf16_, _f16_, _e4m3_ and _i8_ inputs all produce _f32_ outputs.
The mainstream baselines have no fused CPU attention below _f32_ and _bf16_:

- __PyTorch__ (Python) ships a fused flash-style CPU `scaled_dot_product_attention`, routed through oneDNN on x86 and reference vector kernels on Arm.
- __candle__ (Rust) composes attention from `matmul` → `softmax_last_dim` → `matmul` over temporaries; its fused flash-attention crate is CUDA-only.
- __NumPy__ (Python) is the naive matmul → exp → normalize floor.

No baseline offers _e4m3_ or _i8_ attention on CPU, so those rows have no alternative.
The GPU rows race NumKong's CUDA kernels against:

- __PyTorch__ (Python) CUDA `scaled_dot_product_attention`, one row per backend that takes the shape: cuDNN, FlashAttention and the memory-efficient kernel.
- __cuBLASLt__ (Rust) in candle's composition: batched `Q × Kᵀ`, a softmax kernel, then batched `P × V`, all in the input precision.
- __CuPy__ (Python) running the NumPy floor in _f32_.

A `✗` marks a GPU row whose first round strays from NumKong's CPU attention by more than the rounding of its probability format.

## Intel Xeon6 Granite Rapids

### Rust

| NumKong                                                        |      Speed | Speedup | Alternative                                |      Speed |
| :------------------------------------------------------------- | ---------: | ------: | :----------------------------------------- | ---------: |
| `numkong::AttentionPackedMatrix::attention_into`, _bf16 → f32_ |  672 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _f16 → f32_  | 1.56 GSO/s |  0.062× | `candle_core::Tensor::matmul`, _f16 → f16_ | 25.2 GSO/s |
| `numkong::AttentionPackedMatrix::attention_into`, _e4m3 → f32_ |  758 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _i8 → f32_   |  860 GSO/s |       – | –                                          |          – |

> Measured November 27, 2026.

### Python

Also benchmarked: `numpy.matmul`.

| NumKong                                  |      Speed | Speedup | Alternative                                                       |     Speed |
| :--------------------------------------- | ---------: | ------: | :---------------------------------------------------------------- | --------: |
| `numkong.attention_packed`, _bf16 → f32_ |  592 GSO/s |   1.04× | `torch.nn.functional.scaled_dot_product_attention`, _bf16 → bf16_ | 569 GSO/s |
| `numkong.attention_packed`, _f16 → f32_  | 1.50 GSO/s | 0.0025× | `torch.nn.functional.scaled_dot_product_attention`, _f16 → f16_   | 603 GSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ |  621 GSO/s |       – | –                                                                 |         – |
| `numkong.attention_packed`, _i8 → f32_   |  767 GSO/s |       – | –                                                                 |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| NumKong                                                        |      Speed | Speedup | Alternative                                |      Speed |
| :------------------------------------------------------------- | ---------: | ------: | :----------------------------------------- | ---------: |
| `numkong::AttentionPackedMatrix::attention_into`, _bf16 → f32_ | 29.4 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _f16 → f32_  | 32.4 GSO/s |   0.88× | `candle_core::Tensor::matmul`, _f16 → f16_ | 37.0 GSO/s |
| `numkong::AttentionPackedMatrix::attention_into`, _e4m3 → f32_ | 32.1 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _i8 → f32_   |  149 GSO/s |       – | –                                          |          – |

> Measured November 27, 2026.

### Python

Also benchmarked: `numpy.matmul`.

| NumKong                                  |      Speed | Speedup | Alternative                                                       |      Speed |
| :--------------------------------------- | ---------: | ------: | :---------------------------------------------------------------- | ---------: |
| `numkong.attention_packed`, _bf16 → f32_ | 27.4 GSO/s |   0.19× | `torch.nn.functional.scaled_dot_product_attention`, _bf16 → bf16_ |  140 GSO/s |
| `numkong.attention_packed`, _f16 → f32_  | 27.3 GSO/s |   8.34× | `torch.nn.functional.scaled_dot_product_attention`, _f16 → f16_   | 3.28 GSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ | 32.0 GSO/s |       – | –                                                                 |          – |
| `numkong.attention_packed`, _i8 → f32_   |  150 GSO/s |       – | –                                                                 |          – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

| NumKong                                                        |     Speed | Speedup | Alternative                                |      Speed |
| :------------------------------------------------------------- | --------: | ------: | :----------------------------------------- | ---------: |
| `numkong::AttentionPackedMatrix::attention_into`, _bf16 → f32_ | 795 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _f16 → f32_  | 791 GSO/s |   14.3× | `candle_core::Tensor::matmul`, _f16 → f16_ | 55.3 GSO/s |
| `numkong::AttentionPackedMatrix::attention_into`, _e4m3 → f32_ | 771 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _i8 → f32_   | 878 GSO/s |       – | –                                          |          – |

> Measured November 27, 2026.

### Python

Also benchmarked: `numpy.matmul`.

| NumKong                                  |     Speed | Speedup | Alternative                                                       |      Speed |
| :--------------------------------------- | --------: | ------: | :---------------------------------------------------------------- | ---------: |
| `numkong.attention_packed`, _bf16 → f32_ | 794 GSO/s |   92.3× | `torch.nn.functional.scaled_dot_product_attention`, _bf16 → bf16_ | 8.60 GSO/s |
| `numkong.attention_packed`, _f16 → f32_  | 792 GSO/s |   92.0× | `torch.nn.functional.scaled_dot_product_attention`, _f16 → f16_   | 8.61 GSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ | 769 GSO/s |       – | –                                                                 |          – |
| `numkong.attention_packed`, _i8 → f32_   | 877 GSO/s |       – | –                                                                 |          – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

| NumKong                                                        |      Speed | Speedup | Alternative                                |      Speed |
| :------------------------------------------------------------- | ---------: | ------: | :----------------------------------------- | ---------: |
| `numkong::AttentionPackedMatrix::attention_into`, _bf16 → f32_ | 49.1 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _f16 → f32_  | 1.86 GSO/s |  0.099× | `candle_core::Tensor::matmul`, _f16 → f16_ | 18.8 GSO/s |
| `numkong::AttentionPackedMatrix::attention_into`, _e4m3 → f32_ | 15.0 GSO/s |       – | –                                          |          – |
| `numkong::AttentionPackedMatrix::attention_into`, _i8 → f32_   |  160 GSO/s |       – | –                                          |          – |

> Measured December 11, 2026.

### Python

Also benchmarked: `numpy.matmul`.

| NumKong                                  |      Speed | Speedup | Alternative                                                       |     Speed |
| :--------------------------------------- | ---------: | ------: | :---------------------------------------------------------------- | --------: |
| `numkong.attention_packed`, _bf16 → f32_ | 51.5 GSO/s |   0.40× | `torch.nn.functional.scaled_dot_product_attention`, _bf16 → bf16_ | 128 GSO/s |
| `numkong.attention_packed`, _f16 → f32_  | 1.97 GSO/s |  0.015× | `torch.nn.functional.scaled_dot_product_attention`, _f16 → f16_   | 130 GSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ | 14.6 GSO/s |       – | –                                                                 |         – |
| `numkong.attention_packed`, _i8 → f32_   |  164 GSO/s |       – | –                                                                 |         – |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| NumKong                             |       Speed | Speedup | Alternative                     |      Speed |
| :---------------------------------- | ----------: | ------: | :------------------------------ | ---------: |
| `nk_attention_packed`, _bf16 → f32_ |   234 TSO/s |   2.85× | `cublasLtMatmul`, _bf16 → bf16_ | 82.0 TSO/s |
| `nk_attention_packed`, _f16 → f32_  |   227 TSO/s |   2.77× | `cublasLtMatmul`, _f16 → f16_   | 82.0 TSO/s |
| `nk_attention_packed`, _e4m3 → f32_ | 362 TSO/s ✗ |       – | –                               |          – |
| `nk_attention_packed`, _i8 → f32_   |   358 TSO/s |       – | –                               |          – |

> Measured November 27, 2026.

### Python

Also benchmarked: `torch.nn.functional.scaled_dot_product_attention<flash>`, `torch.nn.functional.scaled_dot_product_attention<efficient>`, `cupy.matmul`.

| NumKong                                  |       Speed | Speedup | Alternative                                                              |     Speed |
| :--------------------------------------- | ----------: | ------: | :----------------------------------------------------------------------- | --------: |
| `numkong.attention_packed`, _bf16 → f32_ |   231 TSO/s |   0.67× | `torch.nn.functional.scaled_dot_product_attention<cudnn>`, _bf16 → bf16_ | 345 TSO/s |
| `numkong.attention_packed`, _f16 → f32_  |   224 TSO/s |   0.67× | `torch.nn.functional.scaled_dot_product_attention<cudnn>`, _f16 → f16_   | 336 TSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ | 357 TSO/s ✗ |       – | –                                                                        |         – |
| `numkong.attention_packed`, _i8 → f32_   |   353 TSO/s |       – | –                                                                        |         – |

> Measured November 27, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run 4096 queries over 4096 keys, a quarter of the SM120 shape, on Metal 4.

| NumKong                             |      Speed | Speedup | Alternative                                  |        Speed |
| :---------------------------------- | ---------: | ------: | :------------------------------------------- | -----------: |
| `nk_attention_packed`, _bf16 → f32_ | 15.3 TSO/s |   4.59× | `candle_core::Tensor::matmul`, _bf16 → bf16_ |   3.34 TSO/s |
| `nk_attention_packed`, _f16 → f32_  | 15.3 TSO/s |   4.62× | `candle_core::Tensor::matmul`, _f16 → f16_   | 3.32 TSO/s ✗ |
| `nk_attention_packed`, _e4m3 → f32_ | 2.80 TSO/s |       – | –                                            |            – |
| `nk_attention_packed`, _i8 → f32_   | 1.87 TSO/s |       – | –                                            |            – |

> Measured November 28, 2026.

### Python

| NumKong                                  |      Speed | Speedup | Alternative                                                 |      Speed |
| :--------------------------------------- | ---------: | ------: | :---------------------------------------------------------- | ---------: |
| `numkong.attention_packed`, _bf16 → f32_ | 15.3 TSO/s |   0.63× | `mlx.core.fast.scaled_dot_product_attention`, _bf16 → bf16_ | 24.2 TSO/s |
| `numkong.attention_packed`, _f16 → f32_  | 15.3 TSO/s |   0.63× | `mlx.core.fast.scaled_dot_product_attention`, _f16 → f16_   | 24.2 TSO/s |
| `numkong.attention_packed`, _e4m3 → f32_ | 2.80 TSO/s |       – | –                                                           |          – |
| `numkong.attention_packed`, _i8 → f32_   | 1.85 TSO/s |       – | –                                                           |          – |

> Measured November 28, 2026.

## Settings

| Variable              | Meaning            |
| :-------------------- | :----------------- |
| `NUMWARS_DIMS_HEIGHT` | KV context length  |
| `NUMWARS_DIMS_WIDTH`  | Head dimension     |
| `NUMWARS_DIMS_DEPTH`  | Query count        |
| `NUMWARS_FILTER`      | Rows to run        |
| `NUMWARS_THREADS`     | Competitor threads |

Throughput counts 4 · heads · queries · kv · head_dim scalar operations per call: two matrix products at 2 operations per multiply-add.

## Run It

```bash
uv run --with numkong,numpy,tabulate,torch attention/bench.py
NUMWARS_DIMS_HEIGHT=4096 NUMWARS_DIMS_DEPTH=4096 uv run --with numkong,numpy,tabulate,torch attention/bench.py
cargo bench --features bench_attention --bench bench_attention
NUMWARS_FILTER="bf16|i8" cargo bench --features bench_attention

# Only the GPU rows, on device zero, 16384 queries over 16384 keys at head dimension 128
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda NUMWARS_SAMPLE_SIZE=10 \
NUMWARS_DIMS_HEIGHT=16384 NUMWARS_DIMS_WIDTH=128 NUMWARS_DIMS_DEPTH=16384 \
cargo bench --features "bench_attention cuda" --bench bench_attention
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda \
NUMWARS_DIMS_HEIGHT=16384 NUMWARS_DIMS_WIDTH=128 NUMWARS_DIMS_DEPTH=16384 python attention/bench.py
```
