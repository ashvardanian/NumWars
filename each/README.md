# Each Benchmarks

Elementwise sum, scale and fused multiply-add bandwidth benchmarks comparing NumKong against scalar baselines, ndarray, nalgebra, and NumPy.
Scale computes α × a + β, and FMA computes α × a × b + β × c.
The unit is GB/s.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Every output keeps its input type, so NumKong widens nothing here.
The `baseline_*` alternatives are the hand-written serial loops of `bench.rs`, whose i8 variants round and saturate as NumKong does, and every Rust alternative writes into a preallocated output.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `nalgebra::add_to`, `baseline_scale`, `nalgebra::cmpy`.

| NumKong                                         |     Speed | Speedup | Alternative              |     Speed |
| :---------------------------------------------- | --------: | ------: | :----------------------- | --------: |
| `numkong::EachSum::each_sum`, _f32 → f32_       |  168 GB/s |   1.27× | `baseline_sum`           |  132 GB/s |
| `numkong::EachSum::each_sum`, _f64 → f64_       |  158 GB/s |   0.82× | `baseline_sum`           |  193 GB/s |
| `numkong::EachSum::each_sum`, _f16 → f16_       |  174 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _bf16 → bf16_     | 29.2 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _i8 → i8_         |  122 GB/s |   4.39× | `baseline_sum_i8`        | 27.7 GB/s |
| `numkong::EachScale::each_scale`, _f32 → f32_   | 80.7 GB/s |   1.16× | `nalgebra::zip_apply`    | 69.8 GB/s |
| `numkong::EachScale::each_scale`, _f64 → f64_   | 82.2 GB/s |   0.86× | `nalgebra::zip_apply`    | 95.0 GB/s |
| `numkong::EachScale::each_scale`, _f16 → f16_   | 48.3 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _bf16 → bf16_ | 16.6 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _i8 → i8_     | 10.5 GB/s |   1.57× | `baseline_scale_i8`      | 6.72 GB/s |
| `numkong::EachFma::each_fma`, _f32 → f32_       |  152 GB/s |   1.14× | `baseline_fma`           |  133 GB/s |
| `numkong::EachFma::each_fma`, _f64 → f64_       | 84.4 GB/s |   0.87× | `ndarray::Zip::for_each` | 96.8 GB/s |
| `numkong::EachFma::each_fma`, _f16 → f16_       | 59.8 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _bf16 → bf16_     | 34.3 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _i8 → i8_         | 19.3 GB/s |   1.20× | `baseline_fma_i8`        | 16.0 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                        |     Speed | Speedup | Alternative                  |     Speed |
| :----------------------------- | --------: | ------: | :--------------------------- | --------: |
| `numkong.add`, _f32 → f32_     | 42.1 GB/s |   0.82× | `numpy.add`                  | 51.5 GB/s |
| `numkong.add`, _f64 → f64_     | 50.4 GB/s |   0.84× | `numpy.add`                  | 60.2 GB/s |
| `numkong.add`, _f16 → f16_     | 22.9 GB/s |   14.3× | `numpy.add`                  | 1.60 GB/s |
| `numkong.add`, _bf16 → bf16_   | 2.07 GB/s |       – | –                            |         – |
| `numkong.add`, _i8 → i8_       | 12.2 GB/s |   0.75× | `numpy.add`                  | 16.2 GB/s |
| `numkong.scale`, _f32 → f32_   | 37.0 GB/s |   3.69× | `numpy.multiply → numpy.add` | 10.0 GB/s |
| `numkong.scale`, _f64 → f64_   | 61.7 GB/s |   3.21× | `numpy.multiply → numpy.add` | 19.2 GB/s |
| `numkong.scale`, _f16 → f16_   | 19.5 GB/s |   39.1× | `numpy.multiply → numpy.add` | 0.50 GB/s |
| `numkong.scale`, _bf16 → bf16_ | 2.01 GB/s |       – | –                            |         – |
| `numkong.scale`, _i8 → i8_     | 7.75 GB/s |   2.91× | `numpy.multiply → numpy.add` | 2.66 GB/s |
| `numkong.fma`, _f32 → f32_     | 49.8 GB/s |   4.02× | `numpy.multiply → numpy.add` | 12.4 GB/s |
| `numkong.fma`, _f64 → f64_     | 60.7 GB/s |   3.26× | `numpy.multiply → numpy.add` | 18.6 GB/s |
| `numkong.fma`, _f16 → f16_     | 25.1 GB/s |   49.3× | `numpy.multiply → numpy.add` | 0.51 GB/s |
| `numkong.fma`, _bf16 → bf16_   | 2.21 GB/s |       – | –                            |         – |
| `numkong.fma`, _i8 → i8_       | 10.9 GB/s |   3.06× | `numpy.multiply → numpy.add` | 3.57 GB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `baseline_sum`, `nalgebra::add_to`, `baseline_fma`, `nalgebra::cmpy`.

| NumKong                                         |     Speed | Speedup | Alternative              |     Speed |
| :---------------------------------------------- | --------: | ------: | :----------------------- | --------: |
| `numkong::EachSum::each_sum`, _f32 → f32_       | 49.1 GB/s |   0.50× | `ndarray::Zip::for_each` | 97.6 GB/s |
| `numkong::EachSum::each_sum`, _f64 → f64_       | 50.0 GB/s |   0.52× | `ndarray::Zip::for_each` | 96.7 GB/s |
| `numkong::EachSum::each_sum`, _f16 → f16_       | 49.3 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _bf16 → bf16_     | 20.5 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _i8 → i8_         | 63.7 GB/s |   1.71× | `baseline_sum_i8`        | 37.3 GB/s |
| `numkong::EachScale::each_scale`, _f32 → f32_   | 26.9 GB/s |   0.46× | `nalgebra::zip_apply`    | 57.8 GB/s |
| `numkong::EachScale::each_scale`, _f64 → f64_   | 27.2 GB/s |   0.46× | `baseline_scale`         | 59.3 GB/s |
| `numkong::EachScale::each_scale`, _f16 → f16_   | 9.66 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _bf16 → bf16_ | 11.9 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _i8 → i8_     | 3.05 GB/s |   1.33× | `baseline_scale_i8`      | 2.30 GB/s |
| `numkong::EachFma::each_fma`, _f32 → f32_       | 62.5 GB/s |   0.74× | `ndarray::Zip::for_each` | 84.8 GB/s |
| `numkong::EachFma::each_fma`, _f64 → f64_       | 63.1 GB/s |   0.73× | `ndarray::Zip::for_each` | 86.4 GB/s |
| `numkong::EachFma::each_fma`, _f16 → f16_       | 25.7 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _bf16 → bf16_     | 21.0 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _i8 → i8_         | 7.34 GB/s |   1.54× | `baseline_fma_i8`        | 4.76 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                        |     Speed | Speedup | Alternative                  |     Speed |
| :----------------------------- | --------: | ------: | :--------------------------- | --------: |
| `numkong.add`, _f32 → f32_     | 25.5 GB/s |   0.67× | `numpy.add`                  | 37.8 GB/s |
| `numkong.add`, _f64 → f64_     | 39.0 GB/s |   0.74× | `numpy.add`                  | 52.6 GB/s |
| `numkong.add`, _f16 → f16_     | 15.9 GB/s |   4.71× | `numpy.add`                  | 3.38 GB/s |
| `numkong.add`, _bf16 → bf16_   | 1.63 GB/s |       – | –                            |         – |
| `numkong.add`, _i8 → i8_       | 8.69 GB/s |   0.75× | `numpy.add`                  | 11.5 GB/s |
| `numkong.scale`, _f32 → f32_   | 21.4 GB/s |   2.71× | `numpy.multiply → numpy.add` | 7.89 GB/s |
| `numkong.scale`, _f64 → f64_   | 30.9 GB/s |   1.96× | `numpy.multiply → numpy.add` | 15.7 GB/s |
| `numkong.scale`, _f16 → f16_   | 9.44 GB/s |   9.35× | `numpy.multiply → numpy.add` | 1.01 GB/s |
| `numkong.scale`, _bf16 → bf16_ | 1.56 GB/s |       – | –                            |         – |
| `numkong.scale`, _i8 → i8_     | 3.65 GB/s |   1.67× | `numpy.multiply → numpy.add` | 2.19 GB/s |
| `numkong.fma`, _f32 → f32_     | 30.7 GB/s |   3.06× | `numpy.multiply → numpy.add` | 10.0 GB/s |
| `numkong.fma`, _f64 → f64_     | 47.2 GB/s |   2.80× | `numpy.multiply → numpy.add` | 16.8 GB/s |
| `numkong.fma`, _f16 → f16_     | 15.3 GB/s |   14.3× | `numpy.multiply → numpy.add` | 1.07 GB/s |
| `numkong.fma`, _bf16 → bf16_   | 1.65 GB/s |       – | –                            |         – |
| `numkong.fma`, _i8 → i8_       | 5.76 GB/s |   1.98× | `numpy.multiply → numpy.add` | 2.91 GB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `baseline_sum`, `baseline_scale`, `nalgebra::zip_apply`, `baseline_fma`, `nalgebra::cmpy`.

| NumKong                                         |     Speed | Speedup | Alternative              |     Speed |
| :---------------------------------------------- | --------: | ------: | :----------------------- | --------: |
| `numkong::EachSum::each_sum`, _f32 → f32_       |  119 GB/s |   0.70× | `ndarray::Zip::for_each` |  169 GB/s |
| `numkong::EachSum::each_sum`, _f64 → f64_       |  121 GB/s |   0.71× | `nalgebra::add_to`       |  171 GB/s |
| `numkong::EachSum::each_sum`, _f16 → f16_       |  106 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _bf16 → bf16_     | 50.5 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _i8 → i8_         |  113 GB/s |   1.55× | `baseline_sum_i8`        | 72.7 GB/s |
| `numkong::EachScale::each_scale`, _f32 → f32_   | 60.0 GB/s |   0.55× | `ndarray::Zip::for_each` |  108 GB/s |
| `numkong::EachScale::each_scale`, _f64 → f64_   | 62.9 GB/s |   0.55× | `ndarray::Zip::for_each` |  115 GB/s |
| `numkong::EachScale::each_scale`, _f16 → f16_   | 42.4 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _bf16 → bf16_ | 29.6 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _i8 → i8_     | 10.7 GB/s |   1.83× | `baseline_scale_i8`      | 5.86 GB/s |
| `numkong::EachFma::each_fma`, _f32 → f32_       | 52.6 GB/s |   0.29× | `ndarray::Zip::for_each` |  181 GB/s |
| `numkong::EachFma::each_fma`, _f64 → f64_       | 47.0 GB/s |   0.26× | `ndarray::Zip::for_each` |  183 GB/s |
| `numkong::EachFma::each_fma`, _f16 → f16_       | 64.4 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _bf16 → bf16_     | 46.9 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _i8 → i8_         | 20.5 GB/s |   1.75× | `baseline_fma_i8`        | 11.7 GB/s |

> Measured November 27, 2026.

### Python

| NumKong                        |     Speed | Speedup | Alternative                  |     Speed |
| :----------------------------- | --------: | ------: | :--------------------------- | --------: |
| `numkong.add`, _f32 → f32_     | 67.2 GB/s |   0.83× | `numpy.add`                  | 81.4 GB/s |
| `numkong.add`, _f64 → f64_     | 95.7 GB/s |   0.74× | `numpy.add`                  |  130 GB/s |
| `numkong.add`, _f16 → f16_     | 41.4 GB/s |   10.3× | `numpy.add`                  | 4.01 GB/s |
| `numkong.add`, _bf16 → bf16_   | 4.03 GB/s |       – | –                            |         – |
| `numkong.add`, _i8 → i8_       | 22.4 GB/s |   0.66× | `numpy.add`                  | 34.0 GB/s |
| `numkong.scale`, _f32 → f32_   | 54.5 GB/s |   2.91× | `numpy.multiply → numpy.add` | 18.8 GB/s |
| `numkong.scale`, _f64 → f64_   | 76.5 GB/s |   2.04× | `numpy.multiply → numpy.add` | 37.6 GB/s |
| `numkong.scale`, _f16 → f16_   | 30.5 GB/s |   24.2× | `numpy.multiply → numpy.add` | 1.26 GB/s |
| `numkong.scale`, _bf16 → bf16_ | 4.01 GB/s |       – | –                            |         – |
| `numkong.scale`, _i8 → i8_     | 11.9 GB/s |   2.21× | `numpy.multiply → numpy.add` | 5.40 GB/s |
| `numkong.fma`, _f32 → f32_     | 83.2 GB/s |   3.58× | `numpy.multiply → numpy.add` | 23.2 GB/s |
| `numkong.fma`, _f64 → f64_     |  118 GB/s |   2.84× | `numpy.multiply → numpy.add` | 41.7 GB/s |
| `numkong.fma`, _f16 → f16_     | 39.1 GB/s |   30.3× | `numpy.multiply → numpy.add` | 1.29 GB/s |
| `numkong.fma`, _bf16 → bf16_   | 4.25 GB/s |       – | –                            |         – |
| `numkong.fma`, _i8 → i8_       | 16.1 GB/s |   3.24× | `numpy.multiply → numpy.add` | 4.96 GB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `nalgebra::add_to`, `nalgebra::cmpy`, `nalgebra::zip_apply`, `baseline_fma`.

| NumKong                                         |     Speed | Speedup | Alternative              |     Speed |
| :---------------------------------------------- | --------: | ------: | :----------------------- | --------: |
| `numkong::EachSum::each_sum`, _f32 → f32_       |  139 GB/s |   0.50× | `ndarray::Zip::for_each` |  280 GB/s |
| `numkong::EachSum::each_sum`, _f64 → f64_       |  144 GB/s |   0.62× | `baseline_sum`           |  234 GB/s |
| `numkong::EachSum::each_sum`, _f16 → f16_       | 59.0 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _bf16 → bf16_     | 24.5 GB/s |       – | –                        |         – |
| `numkong::EachSum::each_sum`, _i8 → i8_         |  131 GB/s |   3.43× | `baseline_sum_i8`        | 38.2 GB/s |
| `numkong::EachScale::each_scale`, _f32 → f32_   | 84.8 GB/s |   0.62× | `baseline_scale`         |  138 GB/s |
| `numkong::EachScale::each_scale`, _f64 → f64_   | 91.9 GB/s |   0.58× | `ndarray::Zip::for_each` |  159 GB/s |
| `numkong::EachScale::each_scale`, _f16 → f16_   | 34.1 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _bf16 → bf16_ | 13.5 GB/s |       – | –                        |         – |
| `numkong::EachScale::each_scale`, _i8 → i8_     | 8.80 GB/s |   1.06× | `baseline_scale_i8`      | 8.32 GB/s |
| `numkong::EachFma::each_fma`, _f32 → f32_       |  178 GB/s |   0.80× | `ndarray::Zip::for_each` |  222 GB/s |
| `numkong::EachFma::each_fma`, _f64 → f64_       |  110 GB/s |   0.82× | `ndarray::Zip::for_each` |  134 GB/s |
| `numkong::EachFma::each_fma`, _f16 → f16_       | 62.7 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _bf16 → bf16_     | 27.8 GB/s |       – | –                        |         – |
| `numkong::EachFma::each_fma`, _i8 → i8_         | 18.1 GB/s |   1.03× | `baseline_fma_i8`        | 17.5 GB/s |

> Measured December 11, 2026.

### Python

| NumKong                        |     Speed | Speedup | Alternative                  |     Speed |
| :----------------------------- | --------: | ------: | :--------------------------- | --------: |
| `numkong.add`, _f32 → f32_     | 45.6 GB/s |   0.70× | `numpy.add`                  | 65.2 GB/s |
| `numkong.add`, _f64 → f64_     | 61.4 GB/s |   1.47× | `numpy.add`                  | 41.9 GB/s |
| `numkong.add`, _f16 → f16_     | 22.0 GB/s |   13.2× | `numpy.add`                  | 1.67 GB/s |
| `numkong.add`, _bf16 → bf16_   | 2.64 GB/s |       – | –                            |         – |
| `numkong.add`, _i8 → i8_       | 14.1 GB/s |   0.67× | `numpy.add`                  | 21.0 GB/s |
| `numkong.scale`, _f32 → f32_   | 42.8 GB/s |   3.40× | `numpy.multiply → numpy.add` | 12.6 GB/s |
| `numkong.scale`, _f64 → f64_   | 58.5 GB/s |   2.56× | `numpy.multiply → numpy.add` | 22.8 GB/s |
| `numkong.scale`, _f16 → f16_   | 20.1 GB/s |   30.5× | `numpy.multiply → numpy.add` | 0.66 GB/s |
| `numkong.scale`, _bf16 → bf16_ | 2.58 GB/s |       – | –                            |         – |
| `numkong.scale`, _i8 → i8_     | 7.69 GB/s |   2.36× | `numpy.multiply → numpy.add` | 3.26 GB/s |
| `numkong.fma`, _f32 → f32_     | 59.9 GB/s |   4.03× | `numpy.multiply → numpy.add` | 14.9 GB/s |
| `numkong.fma`, _f64 → f64_     | 75.0 GB/s |   3.30× | `numpy.multiply → numpy.add` | 22.8 GB/s |
| `numkong.fma`, _f16 → f16_     | 28.2 GB/s |   42.7× | `numpy.multiply → numpy.add` | 0.66 GB/s |
| `numkong.fma`, _bf16 → bf16_   | 2.75 GB/s |       – | –                            |         – |
| `numkong.fma`, _i8 → i8_       | 11.2 GB/s |   2.50× | `numpy.multiply → numpy.add` | 4.49 GB/s |

> Measured December 11, 2026.

## Run It

### Rust

```bash
# Default 2048-element tensors
cargo bench --bench bench_each --features bench_each

# Focus on one operation family
NUMWARS_FILTER="each/sum|each/scale" \
cargo bench --bench bench_each --features bench_each
```

### Python

```bash
# Default 2048-element tensors, add on f32
NUMWARS_FILTER='each/add/f32' python each/bench.py
```
