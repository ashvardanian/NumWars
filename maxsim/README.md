# MaxSim Benchmarks

ColBERT-style late-interaction scoring benchmarks comparing NumKong against ndarray and NumPy.

Speeds are in scalar operations per second: GSO/s.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens its outputs: bf16 and f16 → f32, f32 → f64.

## Intel Xeon6 Granite Rapids

### Rust

| NumKong                                            |       Speed | Speedup | Alternative                                     |     Speed |
| :------------------------------------------------- | ----------: | ------: | :---------------------------------------------- | --------: |
| `numkong::MaxSimPackedMatrix::score`, _f32 → f64_  |  95.1 GSO/s |   0.68× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 140 GSO/s |
| `numkong::MaxSimPackedMatrix::score`, _bf16 → f32_ | 1,271 GSO/s |       – | –                                               |         – |
| `numkong::MaxSimPackedMatrix::score`, _f16 → f32_  |   173 GSO/s |       – | –                                               |         – |

> Measured November 27, 2026.

### Python

| NumKong                               |       Speed | Speedup | Alternative                 |     Speed |
| :------------------------------------ | ----------: | ------: | :-------------------------- | --------: |
| `numkong.maxsim_packed`, _f32 → f64_  |   104 GSO/s |   0.74× | `numpy.matmul`, _f32 → f32_ | 141 GSO/s |
| `numkong.maxsim_packed`, _bf16 → f32_ | 1,138 GSO/s |       – | –                           |         – |
| `numkong.maxsim_packed`, _f16 → f32_  |   171 GSO/s |       – | –                           |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| NumKong                                            |      Speed | Speedup | Alternative                                     |      Speed |
| :------------------------------------------------- | ---------: | ------: | :---------------------------------------------- | ---------: |
| `numkong::MaxSimPackedMatrix::score`, _f32 → f64_  | 71.9 GSO/s |   1.02× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 70.6 GSO/s |
| `numkong::MaxSimPackedMatrix::score`, _bf16 → f32_ |  107 GSO/s |       – | –                                               |          – |
| `numkong::MaxSimPackedMatrix::score`, _f16 → f32_  | 76.5 GSO/s |       – | –                                               |          – |

> Measured November 27, 2026.

### Python

| NumKong                               |      Speed | Speedup | Alternative                 |      Speed |
| :------------------------------------ | ---------: | ------: | :-------------------------- | ---------: |
| `numkong.maxsim_packed`, _f32 → f64_  | 73.3 GSO/s |   1.03× | `numpy.matmul`, _f32 → f32_ | 70.9 GSO/s |
| `numkong.maxsim_packed`, _bf16 → f32_ | 97.0 GSO/s |       – | –                           |          – |
| `numkong.maxsim_packed`, _f16 → f32_  | 76.4 GSO/s |       – | –                           |          – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

| NumKong                                            |       Speed | Speedup | Alternative                                     |     Speed |
| :------------------------------------------------- | ----------: | ------: | :---------------------------------------------- | --------: |
| `numkong::MaxSimPackedMatrix::score`, _f32 → f64_  |  82.7 GSO/s |   0.77× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 108 GSO/s |
| `numkong::MaxSimPackedMatrix::score`, _bf16 → f32_ | 2,056 GSO/s |       – | –                                               |         – |
| `numkong::MaxSimPackedMatrix::score`, _f16 → f32_  | 2,062 GSO/s |       – | –                                               |         – |

> Measured November 27, 2026.

### Python

| NumKong                               |       Speed | Speedup | Alternative                 |       Speed |
| :------------------------------------ | ----------: | ------: | :-------------------------- | ----------: |
| `numkong.maxsim_packed`, _f32 → f64_  |  80.5 GSO/s |  0.059× | `numpy.matmul`, _f32 → f32_ | 1,360 GSO/s |
| `numkong.maxsim_packed`, _bf16 → f32_ | 1,998 GSO/s |       – | –                           |           – |
| `numkong.maxsim_packed`, _f16 → f32_  | 1,988 GSO/s |       – | –                           |           – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

| NumKong                                            |      Speed | Speedup | Alternative                                     |     Speed |
| :------------------------------------------------- | ---------: | ------: | :---------------------------------------------- | --------: |
| `numkong::MaxSimPackedMatrix::score`, _f32 → f64_  | 91.4 GSO/s |   0.74× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 123 GSO/s |
| `numkong::MaxSimPackedMatrix::score`, _bf16 → f32_ |  150 GSO/s |       – | –                                               |         – |
| `numkong::MaxSimPackedMatrix::score`, _f16 → f32_  |  137 GSO/s |       – | –                                               |         – |

> Measured December 11, 2026.

### Python

| NumKong                               |      Speed | Speedup | Alternative                 |     Speed |
| :------------------------------------ | ---------: | ------: | :-------------------------- | --------: |
| `numkong.maxsim_packed`, _f32 → f64_  | 88.3 GSO/s |   0.61× | `numpy.matmul`, _f32 → f32_ | 145 GSO/s |
| `numkong.maxsim_packed`, _bf16 → f32_ |  145 GSO/s |       – | –                           |         – |
| `numkong.maxsim_packed`, _f16 → f32_  |  134 GSO/s |       – | –                           |         – |

> Measured December 11, 2026.

## Run It

### Rust

```bash
# Default 1024×128×1536 workload
cargo bench --bench bench_maxsim --features bench_maxsim

# Smaller 128×128×256 workload
NUMWARS_DIMS_HEIGHT=128 NUMWARS_DIMS_WIDTH=128 NUMWARS_DIMS_DEPTH=256 \
cargo bench --bench bench_maxsim --features bench_maxsim

# Focus on one dtype
NUMWARS_FILTER="maxsim/f32" \
cargo bench --bench bench_maxsim --features bench_maxsim
```

### Python

```bash
uv run --with numkong,numpy,tabulate,ml_dtypes python maxsim/bench.py
```
