# Dots Benchmarks

Packed GEMM-style matrix multiplication benchmarks comparing NumKong against faer, matrixmultiply, ndarray, nalgebra, and NumPy.
The SYRK rows multiply one matrix by its own transpose, C = A × Aᵀ, beside the GEMM rows' C = A × Bᵀ.
NumKong fills the upper triangle, faer's triangular matmul fills the lower one, NumPy hands `a @ a.T` to BLAS `syrk`, and the other competitors compute the full product.
Every SYRK row counts only the n(n+1)/2 useful pairs of one triangle times the depth, at a multiply and an add per pair and dimension like the GEMM rows, so a full product earns no credit for the mirrored half.

Speeds are in scalar operations per second: GSO/s on CPUs and TSO/s on GPUs.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens its outputs: i8 → i32, bf16, f16 and the FP8, FP6 and FP4 formats → f32, f32 → f64.
SM120 runs FP64 at 1/64 of its FP32 rate, so its _f64_ rows at the 16384³ shape are left unmeasured.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `nalgebra::gemm`, `matrixmultiply::sgemm`, `faer::linalg::matmul::matmul`, `matrixmultiply::dgemm`, `faer::linalg::matmul::triangular::matmul`.

| NumKong                                      |       Speed | Speedup | Alternative                                             |      Speed |
| :------------------------------------------- | ----------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::dots_packed_into`, _i8 → i32_      | 2,713 GSO/s |   29.5× | `ndarray::linalg::general_mat_mul`, _i8 → i8_           | 92.0 GSO/s |
| `numkong::dots_packed_into`, _u8 → u32_      | 2,257 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _bf16 → f32_    | 1,325 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f16 → f32_     | 1,265 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f32 → f64_     |  51.7 GSO/s |   0.38× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         |  135 GSO/s |
| `numkong::dots_packed_into`, _f64 → f64_     |  10.2 GSO/s |   0.15× | `ndarray::linalg::general_mat_mul`                      | 68.6 GSO/s |
| `numkong::dots_packed_into`, _e4m3 → f32_    |   600 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e5m2 → f32_    | 1,030 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m3 → f32_    |   216 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e3m2 → f32_    |   948 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m1 → f32_    |   160 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _i4 → i32_      |   346 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u4 → u32_      |   454 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u1 → u32_      | 1,486 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i8 → i32_   |   745 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u8 → u32_   |   900 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _bf16 → f32_ |   384 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f16 → f32_  |   368 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f32 → f64_  |  26.9 GSO/s |   0.30× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 89.6 GSO/s |
| `numkong::dots_symmetric_into`, _f64 → f64_  |  10.6 GSO/s |   0.23× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 46.5 GSO/s |
| `numkong::dots_symmetric_into`, _e4m3 → f32_ |   175 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e5m2 → f32_ |   389 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m3 → f32_ |   169 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e3m2 → f32_ |   297 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m1 → f32_ |   195 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i4 → i32_   |   261 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u4 → u32_   |   303 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u1 → u32_   |   995 GSO/s |       – | –                                                       |          – |

> Measured November 27, 2026.

### Python

| NumKong                                |       Speed | Speedup | Alternative                         |      Speed |
| :------------------------------------- | ----------: | ------: | :---------------------------------- | ---------: |
| `numkong.dots_packed`, _i8 → i32_      | 1,559 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _bf16 → f32_    |   796 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _f16 → f32_     |   766 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _f32 → f64_     |  31.2 GSO/s |   0.23× | `numpy.matmul`, _f32 → f32_         |  136 GSO/s |
| `numkong.dots_symmetric`, _i8 → i32_   |   804 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _bf16 → f32_ |   385 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _f16 → f32_  |   384 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _f32 → f64_  |  26.8 GSO/s |   0.27× | `numpy.matmul`, _f32 → f32_, A × Aᵀ | 98.5 GSO/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `nalgebra::gemm`, `matrixmultiply::sgemm`, `matrixmultiply::dgemm`.

| NumKong                                      |      Speed | Speedup | Alternative                                             |      Speed |
| :------------------------------------------- | ---------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::dots_packed_into`, _i8 → i32_      |  275 GSO/s |   2.91× | `ndarray::linalg::general_mat_mul`, _i8 → i8_           | 94.5 GSO/s |
| `numkong::dots_packed_into`, _u8 → u32_      |  275 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _bf16 → f32_    |  130 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f16 → f32_     | 83.9 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f32 → f64_     | 20.9 GSO/s |   0.27× | `faer::linalg::matmul::matmul`, _f32 → f32_             | 77.0 GSO/s |
| `numkong::dots_packed_into`, _f64 → f64_     | 2.59 GSO/s |  0.070× | `faer::linalg::matmul::matmul`                          | 36.8 GSO/s |
| `numkong::dots_packed_into`, _e4m3 → f32_    | 18.5 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e5m2 → f32_    | 56.0 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m3 → f32_    |  103 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e3m2 → f32_    | 22.1 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m1 → f32_    |  159 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _i4 → i32_      |  146 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u4 → u32_      |  223 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u1 → u32_      |  566 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i8 → i32_   | 83.4 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u8 → u32_   | 83.4 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _bf16 → f32_ | 41.5 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f16 → f32_  | 40.4 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f32 → f64_  | 10.6 GSO/s |   0.15× | `faer::linalg::matmul::triangular::matmul`, _f32 → f32_ | 71.0 GSO/s |
| `numkong::dots_symmetric_into`, _f64 → f64_  | 2.61 GSO/s |  0.079× | `faer::linalg::matmul::triangular::matmul`              | 32.9 GSO/s |
| `numkong::dots_symmetric_into`, _e4m3 → f32_ | 19.2 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e5m2 → f32_ | 48.0 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m3 → f32_ | 71.8 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e3m2 → f32_ | 21.8 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m1 → f32_ |  122 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i4 → i32_   |  123 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u4 → u32_   |  154 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u1 → u32_   |  452 GSO/s |       – | –                                                       |          – |

> Measured November 27, 2026.

### Python

| NumKong                                |      Speed | Speedup | Alternative                         |      Speed |
| :------------------------------------- | ---------: | ------: | :---------------------------------- | ---------: |
| `numkong.dots_packed`, _i8 → i32_      |  142 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _bf16 → f32_    | 70.8 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _f16 → f32_     | 50.7 GSO/s |       – | –                                   |          – |
| `numkong.dots_packed`, _f32 → f64_     | 13.5 GSO/s |   0.19× | `numpy.matmul`, _f32 → f32_         | 71.2 GSO/s |
| `numkong.dots_symmetric`, _i8 → i32_   | 83.4 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _bf16 → f32_ | 41.5 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _f16 → f32_  | 40.6 GSO/s |       – | –                                   |          – |
| `numkong.dots_symmetric`, _f32 → f64_  | 10.6 GSO/s |   0.15× | `numpy.matmul`, _f32 → f32_, A × Aᵀ | 68.6 GSO/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `nalgebra::gemm`, `matrixmultiply::sgemm`.

| NumKong                                      |        Speed | Speedup | Alternative                                             |      Speed |
| :------------------------------------------- | -----------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::dots_packed_into`, _i8 → i32_      |  3,681 GSO/s |   19.3× | `ndarray::linalg::general_mat_mul`, _i8 → i8_           |  191 GSO/s |
| `numkong::dots_packed_into`, _u8 → u32_      |  3,709 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _bf16 → f32_    |  1,894 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f16 → f32_     |  1,876 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f32 → f64_     |    254 GSO/s |   2.22× | `faer::linalg::matmul::matmul`, _f32 → f32_             |  114 GSO/s |
| `numkong::dots_packed_into`, _f64 → f64_     |   20.7 GSO/s |   0.34× | `matrixmultiply::dgemm`                                 | 60.7 GSO/s |
| `numkong::dots_packed_into`, _e4m3 → f32_    |  1,099 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e5m2 → f32_    |  1,278 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m3 → f32_    |  2,894 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e3m2 → f32_    |  1,376 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m1 → f32_    |  2,834 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _i4 → i32_      |  3,589 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u4 → u32_      |  3,768 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u1 → u32_      | 13,526 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i8 → i32_   |  3,036 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u8 → u32_   |  3,038 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _bf16 → f32_ |  1,500 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f16 → f32_  |  1,504 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f32 → f64_  |   96.3 GSO/s |   0.88× | `faer::linalg::matmul::triangular::matmul`, _f32 → f32_ |  109 GSO/s |
| `numkong::dots_symmetric_into`, _f64 → f64_  |   9.92 GSO/s |   0.18× | `faer::linalg::matmul::triangular::matmul`              | 54.5 GSO/s |
| `numkong::dots_symmetric_into`, _e4m3 → f32_ |    844 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e5m2 → f32_ |    994 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m3 → f32_ |  1,398 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e3m2 → f32_ |  1,072 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m1 → f32_ |  1,365 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i4 → i32_   |  2,914 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u4 → u32_   |  3,098 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u1 → u32_   |  1,126 GSO/s |       – | –                                                       |          – |

> Measured November 27, 2026.

### Python

| NumKong                                |       Speed | Speedup | Alternative                         |       Speed |
| :------------------------------------- | ----------: | ------: | :---------------------------------- | ----------: |
| `numkong.dots_packed`, _i8 → i32_      | 3,353 GSO/s |       – | –                                   |           – |
| `numkong.dots_packed`, _bf16 → f32_    | 1,814 GSO/s |       – | –                                   |           – |
| `numkong.dots_packed`, _f16 → f32_     | 1,805 GSO/s |       – | –                                   |           – |
| `numkong.dots_packed`, _f32 → f64_     |   250 GSO/s |   0.18× | `numpy.matmul`, _f32 → f32_         | 1,404 GSO/s |
| `numkong.dots_symmetric`, _i8 → i32_   | 2,135 GSO/s |       – | –                                   |           – |
| `numkong.dots_symmetric`, _bf16 → f32_ | 1,070 GSO/s |       – | –                                   |           – |
| `numkong.dots_symmetric`, _f16 → f32_  | 1,071 GSO/s |       – | –                                   |           – |
| `numkong.dots_symmetric`, _f32 → f64_  |  96.5 GSO/s |   0.15× | `numpy.matmul`, _f32 → f32_, A × Aᵀ |   631 GSO/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `nalgebra::gemm`, `matrixmultiply::sgemm`, `faer::linalg::matmul::matmul`, `matrixmultiply::dgemm`.

| NumKong                                      |      Speed | Speedup | Alternative                                             |      Speed |
| :------------------------------------------- | ---------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::dots_packed_into`, _i8 → i32_      |  434 GSO/s |   3.31× | `ndarray::linalg::general_mat_mul`, _i8 → i8_           |  131 GSO/s |
| `numkong::dots_packed_into`, _u8 → u32_      |  433 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _bf16 → f32_    | 86.1 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f16 → f32_     |  121 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _f32 → f64_     | 50.3 GSO/s |   0.34× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         |  147 GSO/s |
| `numkong::dots_packed_into`, _f64 → f64_     | 10.1 GSO/s |   0.14× | `ndarray::linalg::general_mat_mul`                      | 71.7 GSO/s |
| `numkong::dots_packed_into`, _e4m3 → f32_    | 48.6 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e5m2 → f32_    |  103 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m3 → f32_    |  101 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e3m2 → f32_    |  102 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _e2m1 → f32_    |  248 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _i4 → i32_      |  156 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u4 → u32_      |  144 GSO/s |       – | –                                                       |          – |
| `numkong::dots_packed_into`, _u1 → u32_      |  641 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i8 → i32_   |  258 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u8 → u32_   |  259 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _bf16 → f32_ |  110 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f16 → f32_  | 74.7 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _f32 → f64_  | 34.3 GSO/s |   0.36× | `faer::linalg::matmul::triangular::matmul`, _f32 → f32_ | 94.6 GSO/s |
| `numkong::dots_symmetric_into`, _f64 → f64_  | 10.1 GSO/s |   0.23× | `faer::linalg::matmul::triangular::matmul`              | 43.3 GSO/s |
| `numkong::dots_symmetric_into`, _e4m3 → f32_ | 25.8 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e5m2 → f32_ | 65.1 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m3 → f32_ |  101 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e3m2 → f32_ | 64.6 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _e2m1 → f32_ |  251 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _i4 → i32_   |  152 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u4 → u32_   |  144 GSO/s |       – | –                                                       |          – |
| `numkong::dots_symmetric_into`, _u1 → u32_   |  569 GSO/s |       – | –                                                       |          – |

> Measured December 11, 2026.

### Python

| NumKong                                |      Speed | Speedup | Alternative                         |     Speed |
| :------------------------------------- | ---------: | ------: | :---------------------------------- | --------: |
| `numkong.dots_packed`, _i8 → i32_      |  387 GSO/s |       – | –                                   |         – |
| `numkong.dots_packed`, _bf16 → f32_    | 77.1 GSO/s |       – | –                                   |         – |
| `numkong.dots_packed`, _f16 → f32_     | 81.5 GSO/s |       – | –                                   |         – |
| `numkong.dots_packed`, _f32 → f64_     | 38.0 GSO/s |   0.26× | `numpy.matmul`, _f32 → f32_         | 147 GSO/s |
| `numkong.dots_symmetric`, _i8 → i32_   |  231 GSO/s |       – | –                                   |         – |
| `numkong.dots_symmetric`, _bf16 → f32_ |  100 GSO/s |       – | –                                   |         – |
| `numkong.dots_symmetric`, _f16 → f32_  | 75.5 GSO/s |       – | –                                   |         – |
| `numkong.dots_symmetric`, _f32 → f64_  | 34.4 GSO/s |   0.27× | `numpy.matmul`, _f32 → f32_, A × Aᵀ | 129 GSO/s |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| NumKong                           |       Speed | Speedup | Alternative                     |      Speed |
| :-------------------------------- | ----------: | ------: | :------------------------------ | ---------: |
| `nk_dots_packed`, _i8 → i32_      |   625 TSO/s |   0.84× | `cublasLtMatmul`                |  747 TSO/s |
| `nk_dots_packed`, _u8 → u32_      |   629 TSO/s |       – | –                               |          – |
| `nk_dots_packed`, _bf16 → f32_    |   246 TSO/s |   0.62× | `cublasLtMatmul`                |  398 TSO/s |
| `nk_dots_packed`, _f16 → f32_     |   245 TSO/s |   0.64× | `cublasLtMatmul`                |  384 TSO/s |
| `nk_dots_packed`, _f32 → f64_     |  1.46 TSO/s |  0.022× | `cublasLtMatmul`, _f32 → f32_   | 65.4 TSO/s |
| `nk_dots_packed`, _f64 → f64_     |           ⋯ |       ⋯ | `cublasLtMatmul`                |          ⋯ |
| `nk_dots_packed`, _e4m3 → f32_    |   595 TSO/s |   0.77× | `cublasLtMatmul`                |  772 TSO/s |
| `nk_dots_packed`, _e5m2 → f32_    |   617 TSO/s |       – | –                               |          – |
| `nk_dots_packed`, _e2m3 → f32_    |   647 TSO/s |       – | –                               |          – |
| `nk_dots_packed`, _e3m2 → f32_    |   630 TSO/s |       – | –                               |          – |
| `nk_dots_packed`, _e2m1 → f32_    | 1,226 TSO/s |   1.24× | `cublasLtMatmul`, NVFP4         |  992 TSO/s |
| `nk_dots_packed`, _i4 → i32_      |   651 TSO/s |       – | –                               |          – |
| `nk_dots_packed`, _u4 → u32_      |   778 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _i8 → i32_   |   628 TSO/s |   1.68× | `cublasLtMatmul`, A × Aᵀ        |  373 TSO/s |
| `nk_dots_symmetric`, _u8 → u32_   |   638 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _bf16 → f32_ |   311 TSO/s |   1.56× | `cublasLtMatmul`, A × Aᵀ        |  200 TSO/s |
| `nk_dots_symmetric`, _f16 → f32_  |   300 TSO/s |   1.56× | `cublasLtMatmul`, A × Aᵀ        |  193 TSO/s |
| `nk_dots_symmetric`, _f32 → f64_  |  1.42 TSO/s |  0.024× | `cublasSsyrk`, _f32 → f32_      | 58.7 TSO/s |
| `nk_dots_symmetric`, _f64 → f64_  |           ⋯ |       ⋯ | `cublasDsyrk`                   |          ⋯ |
| `nk_dots_symmetric`, _e4m3 → f32_ |   608 TSO/s |   1.57× | `cublasLtMatmul`, A × Aᵀ        |  388 TSO/s |
| `nk_dots_symmetric`, _e5m2 → f32_ |   623 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _e2m3 → f32_ |   648 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _e3m2 → f32_ |   638 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _e2m1 → f32_ | 1,257 TSO/s |   2.26× | `cublasLtMatmul`, NVFP4, A × Aᵀ |  555 TSO/s |
| `nk_dots_symmetric`, _i4 → i32_   |   653 TSO/s |       – | –                               |          – |
| `nk_dots_symmetric`, _u4 → u32_   |   747 TSO/s |       – | –                               |          – |

> Measured November 27, 2026.

### Python

| NumKong                                |       Speed | Speedup | Alternative                           |      Speed |
| :------------------------------------- | ----------: | ------: | :------------------------------------ | ---------: |
| `numkong.dots_packed`, _i8 → i32_      |   622 TSO/s |   0.77× | `torch._int_mm`                       |  812 TSO/s |
| `numkong.dots_packed`, _u8 → u32_      |   630 TSO/s |       – | –                                     |          – |
| `numkong.dots_packed`, _bf16 → f32_    |   251 TSO/s |   0.61× | `torch.matmul`, _bf16 → bf16_         |  413 TSO/s |
| `numkong.dots_packed`, _f16 → f32_     |   237 TSO/s |   0.59× | `cupy.matmul`, _f16 → f16_            |  403 TSO/s |
| `numkong.dots_packed`, _f32 → f64_     |  1.51 TSO/s |  0.023× | `cupy.matmul`, _f32 → f32_            | 65.1 TSO/s |
| `numkong.dots_packed`, _f64 → f64_     |           ⋯ |       ⋯ | `torch.matmul`                        |          ⋯ |
| `numkong.dots_packed`, _e4m3 → f32_    |   594 TSO/s |   0.77× | `torch._scaled_mm`                    |  776 TSO/s |
| `numkong.dots_packed`, _e5m2 → f32_    |   615 TSO/s |       – | –                                     |          – |
| `numkong.dots_packed`, _e2m1 → f32_    | 1,228 TSO/s |       – | –                                     |          – |
| `numkong.dots_packed`, _i4 → i32_      |   650 TSO/s |       – | –                                     |          – |
| `numkong.dots_packed`, _u4 → u32_      |   777 TSO/s |       – | –                                     |          – |
| `numkong.dots_symmetric`, _i8 → i32_   |   627 TSO/s |   1.54× | `torch._int_mm`, A × Aᵀ               |  408 TSO/s |
| `numkong.dots_symmetric`, _u8 → u32_   |   636 TSO/s |       – | –                                     |          – |
| `numkong.dots_symmetric`, _bf16 → f32_ |   312 TSO/s |   1.51× | `torch.matmul`, _bf16 → bf16_, A × Aᵀ |  207 TSO/s |
| `numkong.dots_symmetric`, _f16 → f32_  |   301 TSO/s |   1.49× | `cupy.matmul`, _f16 → f16_, A × Aᵀ    |  202 TSO/s |
| `numkong.dots_symmetric`, _f32 → f64_  |  1.44 TSO/s |  0.044× | `torch.matmul`, _f32 → f32_, A × Aᵀ   | 32.6 TSO/s |
| `numkong.dots_symmetric`, _f64 → f64_  |           ⋯ |       ⋯ | `torch.matmul`, A × Aᵀ                |          ⋯ |
| `numkong.dots_symmetric`, _e4m3 → f32_ |   607 TSO/s |   1.56× | `torch._scaled_mm`, A × Aᵀ            |  389 TSO/s |
| `numkong.dots_symmetric`, _e5m2 → f32_ |   623 TSO/s |       – | –                                     |          – |
| `numkong.dots_symmetric`, _e2m1 → f32_ | 1,256 TSO/s |       – | –                                     |          – |
| `numkong.dots_symmetric`, _i4 → i32_   |   650 TSO/s |       – | –                                     |          – |
| `numkong.dots_symmetric`, _u4 → u32_   |   746 TSO/s |       – | –                                     |          – |

> Measured November 27, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run at 4096×4096×4096, a quarter of the SM120 side, on Metal 4.

NumKong has no Apple GPU kernel yet for f32 or f64 inputs, so those rows and their rivals are absent.

| NumKong                           |      Speed | Speedup | Alternative                       |      Speed |
| :-------------------------------- | ---------: | ------: | :-------------------------------- | ---------: |
| `nk_dots_packed`, _i8 → i32_      | 50.2 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _u8 → u32_      | 47.9 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _bf16 → f32_    | 18.5 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _f16 → f32_     | 17.8 TSO/s |   0.75× | `MPSMatrixMultiplication`         | 23.7 TSO/s |
| `nk_dots_packed`, _e4m3 → f32_    | 8.23 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _e5m2 → f32_    | 12.1 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _e2m3 → f32_    | 8.53 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _e3m2 → f32_    | 8.45 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _e2m1 → f32_    | 11.9 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _i4 → i32_      | 8.35 TSO/s |       – | –                                 |          – |
| `nk_dots_packed`, _u4 → u32_      | 8.46 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _i8 → i32_   | 47.7 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _u8 → u32_   | 45.2 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _bf16 → f32_ | 21.3 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _f16 → f32_  | 20.8 TSO/s |   1.71× | `MPSMatrixMultiplication`, A × Aᵀ | 12.1 TSO/s |
| `nk_dots_symmetric`, _e4m3 → f32_ | 8.11 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _e5m2 → f32_ | 12.9 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _e2m3 → f32_ | 8.22 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _e3m2 → f32_ | 8.19 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _e2m1 → f32_ | 11.4 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _i4 → i32_   | 8.62 TSO/s |       – | –                                 |          – |
| `nk_dots_symmetric`, _u4 → u32_   | 8.88 TSO/s |       – | –                                 |          – |

> Measured November 28, 2026.

### Python

| NumKong                                |      Speed | Speedup | Alternative                              |       Speed |
| :------------------------------------- | ---------: | ------: | :--------------------------------------- | ----------: |
| `numkong.dots_packed`, _i8 → i32_      | 48.5 TSO/s |   48.1× | `torch._int_mm`, _i8 → i32_              |  1.01 TSO/s |
| `numkong.dots_packed`, _u8 → u32_      | 48.9 TSO/s |       – | –                                        |           – |
| `numkong.dots_packed`, _bf16 → f32_    | 19.8 TSO/s |   0.75× | `mlx.core.matmul`, _bf16 → bf16_         |  26.4 TSO/s |
| `numkong.dots_packed`, _f16 → f32_     | 19.7 TSO/s |    0.8× | `mlx.core.matmul`, _f16 → f16_           |  24.7 TSO/s |
| `numkong.dots_packed`, _e4m3 → f32_    | 8.46 TSO/s |       – | –                                        |           – |
| `numkong.dots_packed`, _e5m2 → f32_    | 12.2 TSO/s |       – | –                                        |           – |
| `numkong.dots_packed`, _e2m1 → f32_    | 13.0 TSO/s |       – | –                                        |           – |
| `numkong.dots_packed`, _i4 → i32_      | 8.40 TSO/s |       – | –                                        |           – |
| `numkong.dots_packed`, _u4 → u32_      | 8.60 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _i8 → i32_   | 47.3 TSO/s |   93.8× | `torch._int_mm`, _i8 → i32_, A × Aᵀ      | 0.505 TSO/s |
| `numkong.dots_symmetric`, _u8 → u32_   | 45.7 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _bf16 → f32_ | 21.9 TSO/s |   1.62× | `mlx.core.matmul`, _bf16 → bf16_, A × Aᵀ |  13.6 TSO/s |
| `numkong.dots_symmetric`, _f16 → f32_  | 21.4 TSO/s |   1.63× | `mlx.core.matmul`, _f16 → f16_, A × Aᵀ   |  13.1 TSO/s |
| `numkong.dots_symmetric`, _e4m3 → f32_ | 8.19 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _e5m2 → f32_ | 13.0 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _e2m1 → f32_ | 12.2 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _i4 → i32_   | 8.64 TSO/s |       – | –                                        |           – |
| `numkong.dots_symmetric`, _u4 → u32_   | 8.91 TSO/s |       – | –                                        |           – |

> Measured November 28, 2026.

## Run It

### Rust

```bash
# Default 1024×128×1536 workload
cargo bench --bench bench_dots --features bench_dots

# Smaller 512×512×512 workload
NUMWARS_DIMS_WIDTH=512 NUMWARS_DIMS_HEIGHT=512 NUMWARS_DIMS_DEPTH=512 \
cargo bench --bench bench_dots --features bench_dots

# Focus on float32
NUMWARS_FILTER="dots/f32" \
cargo bench --bench bench_dots --features bench_dots

# Only the SYRK rows, 1024×1024 Gram matrices at 1536 dimensions
NUMWARS_FILTER="dots/symmetric" \
cargo bench --bench bench_dots --features bench_dots

# Only the GPU rows, on device zero at the 16384×16384×16384 shape above
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda NUMWARS_SAMPLE_SIZE=10 \
NUMWARS_DIMS_HEIGHT=16384 NUMWARS_DIMS_WIDTH=16384 NUMWARS_DIMS_DEPTH=16384 \
cargo bench --bench bench_dots --features "bench_dots cuda"
```

### Python

```bash
# Default 1024×128×1536 workload, f32 only
NUMWARS_FILTER='dots/numpy/f32' python dots/bench.py

# Only the SYRK rows, 1024×1024 Gram matrices at 1536 dimensions
NUMWARS_FILTER='dots/symmetric' python dots/bench.py

# Only the GPU rows, on device zero at the 16384×16384×16384 shape above
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda \
NUMWARS_DIMS_HEIGHT=16384 NUMWARS_DIMS_WIDTH=16384 NUMWARS_DIMS_DEPTH=16384 python dots/bench.py
```
