# Reduce Benchmarks

Horizontal sum, min-max and row-norm benchmarks comparing NumKong against Polars, ndarray, argminmax, NumPy, and scalar baselines.
The Rust moments rows return the sum and the sum of squares, which the serial baselines compute in one pass and ndarray as a `sum` and a `dot`, while the Python rows time `numkong.sum` against `numpy.sum`.
The min-max rows find the smallest and the largest element: NumKong returns both values with their indices, argminmax, NumPy and the serial loop return the indices, and Polars returns the values.
The unit is GB/s.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens its sums: i8 → i64, u8 → u64, bf16 → f32, f32 → f64, and every norm → f64.
The `baseline_*` and `bench_row_norms_mini` alternatives are the hand-written serial loops of `bench.rs`, and `RunBaseline::run` is its inlined u8 sum and sum of squares.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `baseline_moments`, `baseline_minmax`, `polars::ChunkedArray::min/max`, `baseline_row_norms_float`.

| NumKong                                                |     Speed | Speedup | Alternative                                |     Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `numkong::ReduceMoments::reduce_moments`, _f32 → f64_  | 50.8 GB/s |   1.47× | `ndarray::sum → ndarray::dot`, _f32 → f32_ | 34.5 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _f64 → f64_  | 27.9 GB/s |   0.54× | `ndarray::sum → ndarray::dot`              | 51.2 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _u8 → u64_   | 42.3 GB/s |   3.52× | `RunBaseline::run`                         | 12.0 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _bf16 → f32_ | 32.5 GB/s |       – | –                                          |         – |
| `numkong::ReduceMinMax::reduce_minmax`, _f32 → f32_    | 46.1 GB/s |   0.99× | `argminmax::ArgMinMax`                     | 46.5 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _f64 → f64_    | 50.2 GB/s |   0.99× | `argminmax::ArgMinMax`                     | 50.7 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _u8 → u8_      | 39.7 GB/s |   2.34× | `argminmax::ArgMinMax`                     | 17.0 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _bf16 → bf16_  | 28.9 GB/s |       – | –                                          |         – |
| `numkong::MomentsOps::norm_axis_into`, _f32 → f64_     | 23.9 GB/s |   0.90× | `ndarray::dot`, _f32 → f32_                | 26.5 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f64 → f64_     | 17.3 GB/s |   0.64× | `ndarray::dot`                             | 26.9 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _bf16 → f64_    | 22.2 GB/s |   42.3× | `bench_row_norms_mini`, _bf16 → f32_       | 0.53 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f16 → f64_     | 21.6 GB/s |   41.2× | `bench_row_norms_mini`, _f16 → f32_        | 0.52 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                         |     Speed | Speedup | Alternative                      |     Speed |
| :------------------------------ | --------: | ------: | :------------------------------- | --------: |
| `numkong.sum`, _f32 → f64_      | 31.2 GB/s |   5.90× | `numpy.sum`, _f32 → f32_         | 5.29 GB/s |
| `numkong.sum`, _f64 → f64_      | 23.7 GB/s |   2.32× | `numpy.sum`                      | 10.2 GB/s |
| `numkong.sum`, _i8 → i64_       | 12.3 GB/s |   14.5× | `numpy.sum`                      | 0.85 GB/s |
| `numkong.sum`, _u8 → u64_       | 11.9 GB/s |   13.9× | `numpy.sum`                      | 0.86 GB/s |
| `numkong.sum`, _bf16 → f32_     | 17.0 GB/s |       – | –                                |         – |
| `numkong.minmax`, _f32 → f32_   | 22.2 GB/s |   4.59× | `numpy.argmin → numpy.argmax`    | 4.83 GB/s |
| `numkong.minmax`, _f64 → f64_   | 32.4 GB/s |   3.93× | `numpy.argmin → numpy.argmax`    | 8.25 GB/s |
| `numkong.minmax`, _u8 → u8_     | 11.4 GB/s |   9.25× | `numpy.argmin → numpy.argmax`    | 1.23 GB/s |
| `numkong.minmax`, _bf16 → bf16_ | 13.3 GB/s |       – | –                                |         – |
| `numkong.norm`, _f32 → f64_     | 22.5 GB/s |   3.52× | `numpy.linalg.norm`, _f32 → f32_ | 6.39 GB/s |
| `numkong.norm`, _f64 → f64_     | 17.0 GB/s |   2.21× | `numpy.linalg.norm`              | 7.69 GB/s |
| `numkong.norm`, _bf16 → f64_    | 19.1 GB/s |       – | –                                |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `baseline_moments`, `baseline_minmax`, `baseline_row_norms_float`.

| NumKong                                                |     Speed | Speedup | Alternative                                |     Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `numkong::ReduceMoments::reduce_moments`, _f32 → f64_  | 10.5 GB/s |   0.48× | `ndarray::sum → ndarray::dot`, _f32 → f32_ | 21.7 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _f64 → f64_  | 7.49 GB/s |   0.27× | `ndarray::sum → ndarray::dot`              | 27.8 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _u8 → u64_   | 33.9 GB/s |   1.50× | `RunBaseline::run`                         | 22.6 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _bf16 → f32_ | 15.0 GB/s |       – | –                                          |         – |
| `numkong::ReduceMinMax::reduce_minmax`, _f32 → f32_    | 6.94 GB/s |   0.36× | `polars::ChunkedArray::min/max`            | 19.4 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _f64 → f64_    | 6.97 GB/s |   0.34× | `polars::ChunkedArray::min/max`            | 20.4 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _u8 → u8_      | 13.3 GB/s |   0.89× | `argminmax::ArgMinMax`                     | 14.9 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _bf16 → bf16_  | 4.11 GB/s |       – | –                                          |         – |
| `numkong::MomentsOps::norm_axis_into`, _f32 → f64_     | 10.3 GB/s |   0.25× | `ndarray::dot`, _f32 → f32_                | 40.6 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f64 → f64_     | 7.42 GB/s |   0.18× | `ndarray::dot`                             | 40.4 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _bf16 → f64_    | 15.1 GB/s |   9.03× | `bench_row_norms_mini`, _bf16 → f32_       | 1.68 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f16 → f64_     | 10.3 GB/s |   9.31× | `bench_row_norms_mini`, _f16 → f32_        | 1.11 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                         |     Speed | Speedup | Alternative                      |     Speed |
| :------------------------------ | --------: | ------: | :------------------------------- | --------: |
| `numkong.sum`, _f32 → f64_      | 8.73 GB/s |   2.01× | `numpy.sum`, _f32 → f32_         | 4.34 GB/s |
| `numkong.sum`, _f64 → f64_      | 7.00 GB/s |   0.85× | `numpy.sum`                      | 8.26 GB/s |
| `numkong.sum`, _i8 → i64_       | 8.39 GB/s |   13.3× | `numpy.sum`                      | 0.63 GB/s |
| `numkong.sum`, _u8 → u64_       | 8.37 GB/s |   13.3× | `numpy.sum`                      | 0.63 GB/s |
| `numkong.sum`, _bf16 → f32_     | 9.16 GB/s |       – | –                                |         – |
| `numkong.minmax`, _f32 → f32_   | 5.65 GB/s |   1.82× | `numpy.argmin → numpy.argmax`    | 3.10 GB/s |
| `numkong.minmax`, _f64 → f64_   | 6.30 GB/s |   1.35× | `numpy.argmin → numpy.argmax`    | 4.66 GB/s |
| `numkong.minmax`, _u8 → u8_     | 5.98 GB/s |   5.81× | `numpy.argmin → numpy.argmax`    | 1.03 GB/s |
| `numkong.minmax`, _bf16 → bf16_ | 3.26 GB/s |       – | –                                |         – |
| `numkong.norm`, _f32 → f64_     | 9.94 GB/s |   0.95× | `numpy.linalg.norm`, _f32 → f32_ | 10.5 GB/s |
| `numkong.norm`, _f64 → f64_     | 7.34 GB/s |   0.51× | `numpy.linalg.norm`              | 14.5 GB/s |
| `numkong.norm`, _bf16 → f64_    | 13.0 GB/s |       – | –                                |         – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `baseline_moments`, `baseline_minmax`, `baseline_row_norms_float`.

| NumKong                                                |     Speed | Speedup | Alternative                                |     Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `numkong::ReduceMoments::reduce_moments`, _f32 → f64_  | 10.9 GB/s |   0.31× | `ndarray::sum → ndarray::dot`, _f32 → f32_ | 35.4 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _f64 → f64_  | 17.5 GB/s |   0.84× | `ndarray::sum → ndarray::dot`              | 21.0 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _u8 → u64_   | 37.6 GB/s |   3.89× | `RunBaseline::run`                         | 9.65 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _bf16 → f32_ | 30.1 GB/s |       – | –                                          |         – |
| `numkong::ReduceMinMax::reduce_minmax`, _f32 → f32_    | 17.7 GB/s |   0.50× | `polars::ChunkedArray::min/max`            | 35.1 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _f64 → f64_    | 17.4 GB/s |   0.51× | `polars::ChunkedArray::min/max`            | 34.2 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _u8 → u8_      | 30.8 GB/s |   0.89× | `argminmax::ArgMinMax`                     | 34.8 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _bf16 → bf16_  | 7.05 GB/s |       – | –                                          |         – |
| `numkong::MomentsOps::norm_axis_into`, _f32 → f64_     | 11.4 GB/s |   0.17× | `ndarray::dot`, _f32 → f32_                | 67.8 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f64 → f64_     | 17.4 GB/s |   0.24× | `ndarray::dot`                             | 72.2 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _bf16 → f64_    | 27.8 GB/s |   10.2× | `bench_row_norms_mini`, _bf16 → f32_       | 2.73 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f16 → f64_     | 13.4 GB/s |   6.48× | `bench_row_norms_mini`, _f16 → f32_        | 2.08 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                         |     Speed | Speedup | Alternative                      |     Speed |
| :------------------------------ | --------: | ------: | :------------------------------- | --------: |
| `numkong.sum`, _f32 → f64_      | 9.26 GB/s |   1.10× | `numpy.sum`, _f32 → f32_         | 8.45 GB/s |
| `numkong.sum`, _f64 → f64_      | 16.8 GB/s |   0.89× | `numpy.sum`                      | 18.9 GB/s |
| `numkong.sum`, _i8 → i64_       | 15.1 GB/s |   7.46× | `numpy.sum`                      | 2.03 GB/s |
| `numkong.sum`, _u8 → u64_       | 15.1 GB/s |   7.56× | `numpy.sum`                      | 2.00 GB/s |
| `numkong.sum`, _bf16 → f32_     | 23.1 GB/s |       – | –                                |         – |
| `numkong.minmax`, _f32 → f32_   | 14.1 GB/s |   3.42× | `numpy.argmin → numpy.argmax`    | 4.13 GB/s |
| `numkong.minmax`, _f64 → f64_   | 15.7 GB/s |   2.63× | `numpy.argmin → numpy.argmax`    | 5.98 GB/s |
| `numkong.minmax`, _u8 → u8_     | 16.5 GB/s |   6.33× | `numpy.argmin → numpy.argmax`    | 2.61 GB/s |
| `numkong.minmax`, _bf16 → bf16_ | 5.90 GB/s |       – | –                                |         – |
| `numkong.norm`, _f32 → f64_     | 11.1 GB/s |   0.52× | `numpy.linalg.norm`, _f32 → f32_ | 21.2 GB/s |
| `numkong.norm`, _f64 → f64_     | 17.0 GB/s |   0.56× | `numpy.linalg.norm`              | 30.2 GB/s |
| `numkong.norm`, _bf16 → f64_    | 26.2 GB/s |       – | –                                |         – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `baseline_moments`, `baseline_minmax`, `baseline_row_norms_float`.

| NumKong                                                |     Speed | Speedup | Alternative                                |     Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `numkong::ReduceMoments::reduce_moments`, _f32 → f64_  | 40.9 GB/s |   0.78× | `ndarray::sum → ndarray::dot`, _f32 → f32_ | 52.7 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _f64 → f64_  | 20.5 GB/s |   0.25× | `ndarray::sum → ndarray::dot`              | 81.3 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _u8 → u64_   | 37.3 GB/s |   2.88× | `RunBaseline::run`                         | 12.9 GB/s |
| `numkong::ReduceMoments::reduce_moments`, _bf16 → f32_ | 18.0 GB/s |       – | –                                          |         – |
| `numkong::ReduceMinMax::reduce_minmax`, _f32 → f32_    | 28.2 GB/s |   0.94× | `polars::ChunkedArray::min/max`            | 30.0 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _f64 → f64_    | 28.5 GB/s |   0.82× | `polars::ChunkedArray::min/max`            | 34.7 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _u8 → u8_      | 31.8 GB/s |   1.89× | `argminmax::ArgMinMax`                     | 16.8 GB/s |
| `numkong::ReduceMinMax::reduce_minmax`, _bf16 → bf16_  | 19.0 GB/s |       – | –                                          |         – |
| `numkong::MomentsOps::norm_axis_into`, _f32 → f64_     | 32.5 GB/s |   0.64× | `ndarray::dot`, _f32 → f32_                | 50.9 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f64 → f64_     | 14.5 GB/s |   0.36× | `ndarray::dot`                             | 40.8 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _bf16 → f64_    | 17.1 GB/s |   24.7× | `bench_row_norms_mini`, _bf16 → f32_       | 0.69 GB/s |
| `numkong::MomentsOps::norm_axis_into`, _f16 → f64_     | 18.1 GB/s |   30.8× | `bench_row_norms_mini`, _f16 → f32_        | 0.59 GB/s |

> Measured December 11, 2026.

### Python

| NumKong                         |     Speed | Speedup | Alternative                      |     Speed |
| :------------------------------ | --------: | ------: | :------------------------------- | --------: |
| `numkong.sum`, _f32 → f64_      | 29.5 GB/s |   4.26× | `numpy.sum`, _f32 → f32_         | 6.94 GB/s |
| `numkong.sum`, _f64 → f64_      | 18.9 GB/s |   1.39× | `numpy.sum`                      | 13.6 GB/s |
| `numkong.sum`, _i8 → i64_       | 12.5 GB/s |   10.9× | `numpy.sum`                      | 1.15 GB/s |
| `numkong.sum`, _u8 → u64_       | 13.8 GB/s |   11.8× | `numpy.sum`                      | 1.17 GB/s |
| `numkong.sum`, _bf16 → f32_     | 12.3 GB/s |       – | –                                |         – |
| `numkong.minmax`, _f32 → f32_   | 19.1 GB/s |   3.58× | `numpy.argmin → numpy.argmax`    | 5.35 GB/s |
| `numkong.minmax`, _f64 → f64_   | 22.9 GB/s |   2.65× | `numpy.argmin → numpy.argmax`    | 8.63 GB/s |
| `numkong.minmax`, _u8 → u8_     | 12.3 GB/s |   7.79× | `numpy.argmin → numpy.argmax`    | 1.58 GB/s |
| `numkong.minmax`, _bf16 → bf16_ | 10.9 GB/s |       – | –                                |         – |
| `numkong.norm`, _f32 → f64_     | 33.6 GB/s |   2.72× | `numpy.linalg.norm`, _f32 → f32_ | 12.4 GB/s |
| `numkong.norm`, _f64 → f64_     | 15.2 GB/s |   1.69× | `numpy.linalg.norm`              | 9.00 GB/s |
| `numkong.norm`, _bf16 → f64_    | 14.0 GB/s |       – | –                                |         – |

> Measured December 11, 2026.

## Run It

### Rust

```bash
# Default 2048-element tensors
cargo bench --bench bench_reduce --features bench_reduce

# Larger 1M-element tensors
NUMWARS_BATCH_PER_CORE=1000000 \
cargo bench --bench bench_reduce --features bench_reduce

# Focus on one operation
NUMWARS_FILTER="reduce/moments|reduce/row_norms" \
cargo bench --bench bench_reduce --features bench_reduce
```

### Python

```bash
python reduce/bench.py
```
