# Similarities Benchmarks

All-pairs distance matrix benchmarks comparing NumKong packed kernels against ndarray and nalgebra.
The SYRK rows score one matrix against itself, A × Aᵀ, where NumKong's `*_symmetric` kernels fill the upper triangle.
In Rust, ndarray and nalgebra compute the full Gram matrix and apply the distance formula to its upper triangle, reading the norms off its diagonal, and a serial `count_ones` loop over 64-bit words is the bit-set baseline.
In the packed rows the Rust, CuPy and MLX alternatives compute the norms of the query rows inside each call, as NumKong does, and those of the other side beforehand, as NumKong's packing does.
In Python, SciPy's `pdist` returns the condensed upper triangle without the diagonal, and its Hamming distance is the fraction of differing bits rather than their count.
Every SYRK row counts only the n(n+1)/2 useful pairs of one triangle times the depth, so a full product earns no credit for the mirrored half.
The packed rows count all n² pairs times the depth, and the Rust ones derive their GSO/s from Criterion's time per call.

Speeds are in scalar operations per second: GSO/s on CPUs and TSO/s on GPUs.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens its outputs: i8, u8, i4, u4, bf16, f16 and the FP8, FP6 and FP4 formats → f32, f32 → f64.
The Rust ndarray and nalgebra alternatives are named by the matrix product they run before the distance epilogue, and `baseline_*` are the serial `count_ones` loops of `bench.rs`.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `nalgebra::gemm`.

| NumKong                                                    |      Speed | Speedup | Alternative                                             |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::Tensor::angulars_packed_into`, _f32 → f64_       | 23.9 GSO/s |   0.30× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 80.0 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _f64 → f64_       | 5.02 GSO/s |   0.12× | `ndarray::linalg::general_mat_mul`                      | 42.2 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _i8 → f32_        |  624 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _u8 → f32_        |  622 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _bf16 → f32_      |  383 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _f32 → f64_    | 13.3 GSO/s |   0.32× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 41.7 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _f64 → f64_    | 5.18 GSO/s |   0.24× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 21.6 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _i8 → f32_     |  290 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _u8 → f32_     |  299 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _bf16 → f32_   |  167 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _f32 → f64_     | 25.2 GSO/s |   0.32× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 79.0 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _f64 → f64_     | 5.23 GSO/s |   0.13× | `ndarray::linalg::general_mat_mul`                      | 41.7 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _i8 → f32_      |  672 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _u8 → f32_      |  673 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _bf16 → f32_    |  382 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _f32 → f64_  | 13.6 GSO/s |   0.31× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 44.1 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _f64 → f64_  | 5.22 GSO/s |   0.24× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 21.8 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _i8 → f32_   |  304 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _u8 → f32_   |  284 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _bf16 → f32_ |  168 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_packed_into`, _u1 → u32_        |  552 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_symmetric_into`, _u1 → u32_     |  399 GSO/s |   1.20× | `baseline_hammings_symmetric`                           |  334 GSO/s |
| `numkong::Tensor::jaccards_packed_into`, _u1 → f32_        |  552 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::jaccards_symmetric_into`, _u1 → f32_     |  354 GSO/s |   1.95× | `baseline_jaccards_symmetric`                           |  181 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                                      |      Speed | Speedup | Alternative                                           |      Speed |
| :------------------------------------------- | ---------: | ------: | :---------------------------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        |  594 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _u8 → f32_        |  489 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _bf16 → f32_      |  299 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _f32 → f64_       | 15.2 GSO/s |   4.98× | `scipy.spatial.distance.cdist`, cosine                | 3.06 GSO/s |
| `numkong.angulars_symmetric`, _i8 → f32_     |  182 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     |  181 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   | 89.6 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _f32 → f64_    | 10.2 GSO/s |   4.11× | `scipy.spatial.distance.pdist`, cosine                | 2.48 GSO/s |
| `numkong.euclideans_packed`, _i8 → f32_      |  630 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _u8 → f32_      |  525 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    |  300 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _f32 → f64_     | 15.3 GSO/s |   4.50× | `scipy.spatial.distance.cdist`, euclidean             | 3.39 GSO/s |
| `numkong.euclideans_symmetric`, _i8 → f32_   |  184 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   |  183 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ | 89.5 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _f32 → f64_  | 11.2 GSO/s |   3.33× | `scipy.spatial.distance.pdist`, euclidean             | 3.38 GSO/s |
| `numkong.hammings_symmetric`, _u1 → u32_     |  434 GSO/s |    128× | `scipy.spatial.distance.pdist`, hamming, _bool → f64_ | 3.40 GSO/s |
| `numkong.jaccards_symmetric`, _u1 → f32_     |  442 GSO/s |    713× | `scipy.spatial.distance.pdist`, jaccard, _bool → f64_ | 0.62 GSO/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| NumKong                                                    |      Speed | Speedup | Alternative                                     |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :---------------------------------------------- | ---------: |
| `numkong::Tensor::angulars_packed_into`, _f32 → f64_       | 10.2 GSO/s |   0.31× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 33.6 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _f64 → f64_       | 1.29 GSO/s |  0.084× | `ndarray::linalg::general_mat_mul`              | 15.4 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _i8 → f32_        |  125 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::angulars_packed_into`, _u8 → f32_        |  127 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::angulars_packed_into`, _bf16 → f32_      | 61.8 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::angulars_symmetric_into`, _f32 → f64_    | 5.27 GSO/s |   0.31× | `nalgebra::gemm`, _f32 → f32_, A × Aᵀ           | 17.3 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _f64 → f64_    | 1.30 GSO/s |   0.17× | `ndarray::linalg::general_mat_mul`, A × Aᵀ      | 7.83 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _i8 → f32_     | 40.6 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::angulars_symmetric_into`, _u8 → f32_     | 40.7 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::angulars_symmetric_into`, _bf16 → f32_   | 20.4 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_packed_into`, _f32 → f64_     | 10.3 GSO/s |   0.31× | `ndarray::linalg::general_mat_mul`, _f32 → f32_ | 33.4 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _f64 → f64_     | 1.29 GSO/s |  0.081× | `ndarray::linalg::general_mat_mul`              | 16.0 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _i8 → f32_      |  131 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_packed_into`, _u8 → f32_      |  131 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_packed_into`, _bf16 → f32_    | 63.1 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _f32 → f64_  | 5.28 GSO/s |   0.30× | `nalgebra::gemm`, _f32 → f32_, A × Aᵀ           | 17.6 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _f64 → f64_  | 1.30 GSO/s |   0.16× | `ndarray::linalg::general_mat_mul`, A × Aᵀ      | 8.25 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _i8 → f32_   | 41.2 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _u8 → f32_   | 41.1 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _bf16 → f32_ | 20.5 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::hammings_packed_into`, _u1 → u32_        |  273 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::hammings_symmetric_into`, _u1 → u32_     |  218 GSO/s |   1.03× | `baseline_hammings_symmetric`                   |  212 GSO/s |
| `numkong::Tensor::jaccards_packed_into`, _u1 → f32_        |  255 GSO/s |       – | –                                               |          – |
| `numkong::Tensor::jaccards_symmetric_into`, _u1 → f32_     |  211 GSO/s |   1.85× | `baseline_jaccards_symmetric`                   |  114 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                                      |      Speed | Speedup | Alternative                                           |      Speed |
| :------------------------------------------- | ---------: | ------: | :---------------------------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        | 67.1 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _u8 → f32_        | 67.5 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _bf16 → f32_      | 34.5 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _f32 → f64_       | 6.64 GSO/s |   2.43× | `scipy.spatial.distance.cdist`, cosine                | 2.73 GSO/s |
| `numkong.angulars_symmetric`, _i8 → f32_     | 37.6 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     | 37.9 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   | 18.0 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _f32 → f64_    | 4.73 GSO/s |   1.71× | `scipy.spatial.distance.pdist`, cosine                | 2.77 GSO/s |
| `numkong.euclideans_packed`, _i8 → f32_      | 68.7 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _u8 → f32_      | 68.8 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    | 35.0 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _f32 → f64_     | 6.68 GSO/s |   2.33× | `scipy.spatial.distance.cdist`, euclidean             | 2.87 GSO/s |
| `numkong.euclideans_symmetric`, _i8 → f32_   | 38.2 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   | 38.4 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ | 18.0 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _f32 → f64_  | 4.74 GSO/s |   1.80× | `scipy.spatial.distance.pdist`, euclidean             | 2.63 GSO/s |
| `numkong.hammings_symmetric`, _u1 → u32_     |  205 GSO/s |    280× | `scipy.spatial.distance.pdist`, hamming, _bool → f64_ | 0.73 GSO/s |
| `numkong.jaccards_symmetric`, _u1 → f32_     |  193 GSO/s |    207× | `scipy.spatial.distance.pdist`, jaccard, _bool → f64_ | 0.93 GSO/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `nalgebra::gemm`.

| NumKong                                                    |        Speed | Speedup | Alternative                                             |      Speed |
| :--------------------------------------------------------- | -----------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::Tensor::angulars_packed_into`, _f32 → f64_       |   93.4 GSO/s |   1.64× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 56.8 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _f64 → f64_       |   9.88 GSO/s |   0.33× | `ndarray::linalg::general_mat_mul`                      | 29.9 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _i8 → f32_        |  1,016 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _u8 → f32_        |  1,078 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _bf16 → f32_      |    855 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _f32 → f64_    |   41.4 GSO/s |   1.40× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 29.5 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _f64 → f64_    |   4.83 GSO/s |   0.32× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 15.1 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _i8 → f32_     |    886 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _u8 → f32_     |    934 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _bf16 → f32_   |    586 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _f32 → f64_     |    118 GSO/s |   2.07× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 56.8 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _f64 → f64_     |   10.2 GSO/s |   0.34× | `ndarray::linalg::general_mat_mul`                      | 29.7 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _i8 → f32_      |  1,283 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _u8 → f32_      |  1,281 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _bf16 → f32_    |    745 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _f32 → f64_  |   46.2 GSO/s |   1.54× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 30.1 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _f64 → f64_  |   4.89 GSO/s |   0.32× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 15.2 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _i8 → f32_   |  1,042 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _u8 → f32_   |  1,041 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _bf16 → f32_ |    538 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_packed_into`, _u1 → u32_        | 12,468 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_symmetric_into`, _u1 → u32_     |  6,813 GSO/s |   18.6× | `baseline_hammings_symmetric`                           |  366 GSO/s |
| `numkong::Tensor::jaccards_packed_into`, _u1 → f32_        |  2,528 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::jaccards_symmetric_into`, _u1 → f32_     |    483 GSO/s |   2.70× | `baseline_jaccards_symmetric`                           |  179 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                                      |       Speed | Speedup | Alternative                                           |      Speed |
| :------------------------------------------- | ----------: | ------: | :---------------------------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        | 1,014 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _u8 → f32_        | 1,050 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _bf16 → f32_      |   793 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _f32 → f64_       |  88.7 GSO/s |   62.0× | `scipy.spatial.distance.cdist`, cosine                | 1.43 GSO/s |
| `numkong.angulars_symmetric`, _i8 → f32_     |   223 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     |   225 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   |   105 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _f32 → f64_    |  31.4 GSO/s |   21.8× | `scipy.spatial.distance.pdist`, cosine                | 1.44 GSO/s |
| `numkong.euclideans_packed`, _i8 → f32_      | 1,259 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _u8 → f32_      | 1,225 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    |   676 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _f32 → f64_     |   104 GSO/s |   18.7× | `scipy.spatial.distance.cdist`, euclidean             | 5.55 GSO/s |
| `numkong.euclideans_symmetric`, _i8 → f32_   |   231 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   |   230 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ |   103 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _f32 → f64_  |  30.9 GSO/s |   5.30× | `scipy.spatial.distance.pdist`, euclidean             | 5.82 GSO/s |
| `numkong.hammings_symmetric`, _u1 → u32_     | 6,721 GSO/s |  1,664× | `scipy.spatial.distance.pdist`, hamming, _bool → f64_ | 4.04 GSO/s |
| `numkong.jaccards_symmetric`, _u1 → f32_     |   482 GSO/s |    273× | `scipy.spatial.distance.pdist`, jaccard, _bool → f64_ | 1.77 GSO/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `nalgebra::gemm`.

| NumKong                                                    |      Speed | Speedup | Alternative                                             |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :------------------------------------------------------ | ---------: |
| `numkong::Tensor::angulars_packed_into`, _f32 → f64_       | 24.9 GSO/s |   0.35× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 70.3 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _f64 → f64_       | 4.97 GSO/s |   0.14× | `ndarray::linalg::general_mat_mul`                      | 36.4 GSO/s |
| `numkong::Tensor::angulars_packed_into`, _i8 → f32_        |  182 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _u8 → f32_        |  188 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_packed_into`, _bf16 → f32_      | 40.5 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _f32 → f64_    | 16.5 GSO/s |   0.44× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 37.3 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _f64 → f64_    | 4.92 GSO/s |   0.26× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 18.9 GSO/s |
| `numkong::Tensor::angulars_symmetric_into`, _i8 → f32_     |  116 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _u8 → f32_     |  118 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::angulars_symmetric_into`, _bf16 → f32_   | 51.3 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _f32 → f64_     | 25.2 GSO/s |   0.35× | `ndarray::linalg::general_mat_mul`, _f32 → f32_         | 71.4 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _f64 → f64_     | 4.96 GSO/s |   0.14× | `ndarray::linalg::general_mat_mul`                      | 36.2 GSO/s |
| `numkong::Tensor::euclideans_packed_into`, _i8 → f32_      |  194 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _u8 → f32_      |  195 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_packed_into`, _bf16 → f32_    | 41.3 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _f32 → f64_  | 16.8 GSO/s |   0.45× | `ndarray::linalg::general_mat_mul`, _f32 → f32_, A × Aᵀ | 37.4 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _f64 → f64_  | 4.95 GSO/s |   0.26× | `ndarray::linalg::general_mat_mul`, A × Aᵀ              | 18.7 GSO/s |
| `numkong::Tensor::euclideans_symmetric_into`, _i8 → f32_   |  120 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _u8 → f32_   |  122 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::euclideans_symmetric_into`, _bf16 → f32_ | 52.5 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_packed_into`, _u1 → u32_        |  305 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::hammings_symmetric_into`, _u1 → u32_     |  272 GSO/s |   0.92× | `baseline_hammings_symmetric`                           |  296 GSO/s |
| `numkong::Tensor::jaccards_packed_into`, _u1 → f32_        |  300 GSO/s |       – | –                                                       |          – |
| `numkong::Tensor::jaccards_symmetric_into`, _u1 → f32_     |  250 GSO/s |   1.55× | `baseline_jaccards_symmetric`                           |  161 GSO/s |

> Measured December 11, 2026.

### Python

| NumKong                                      |      Speed | Speedup | Alternative                                           |      Speed |
| :------------------------------------------- | ---------: | ------: | :---------------------------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        |  176 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _u8 → f32_        |  184 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _bf16 → f32_      | 37.7 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_packed`, _f32 → f64_       | 18.5 GSO/s |   4.73× | `scipy.spatial.distance.cdist`, cosine                | 3.91 GSO/s |
| `numkong.angulars_symmetric`, _i8 → f32_     |  102 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     |  104 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   | 40.5 GSO/s |       – | –                                                     |          – |
| `numkong.angulars_symmetric`, _f32 → f64_    | 15.2 GSO/s |   3.36× | `scipy.spatial.distance.pdist`, cosine                | 4.53 GSO/s |
| `numkong.euclideans_packed`, _i8 → f32_      |  186 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _u8 → f32_      |  194 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    | 38.3 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_packed`, _f32 → f64_     | 18.6 GSO/s |   4.41× | `scipy.spatial.distance.cdist`, euclidean             | 4.22 GSO/s |
| `numkong.euclideans_symmetric`, _i8 → f32_   |  106 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   |  107 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ | 41.3 GSO/s |       – | –                                                     |          – |
| `numkong.euclideans_symmetric`, _f32 → f64_  | 15.2 GSO/s |   3.34× | `scipy.spatial.distance.pdist`, euclidean             | 4.55 GSO/s |
| `numkong.hammings_symmetric`, _u1 → u32_     |  257 GSO/s |   52.5× | `scipy.spatial.distance.pdist`, hamming, _bool → f64_ | 4.90 GSO/s |
| `numkong.jaccards_symmetric`, _u1 → f32_     |  255 GSO/s |    284× | `scipy.spatial.distance.pdist`, jaccard, _bool → f64_ | 0.90 GSO/s |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| NumKong                                 |        Speed | Speedup | Alternative                           |      Speed |
| :-------------------------------------- | -----------: | ------: | :------------------------------------ | ---------: |
| `nk_angulars_packed`, _i8 → f32_        |   36.3 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _u8 → f32_        |   53.4 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _bf16 → f32_      |    140 TSO/s |   1.27× | `cublasLtMatmul`                      |  110 TSO/s |
| `nk_angulars_packed`, _f16 → f32_       |    137 TSO/s |   1.25× | `cublasLtMatmul`                      |  109 TSO/s |
| `nk_angulars_packed`, _f32 → f64_       |   0.69 TSO/s |  0.026× | `cublasLtMatmul`, _f32 → f32_         | 26.3 TSO/s |
| `nk_angulars_packed`, _f64 → f64_       | 0.0763 TSO/s |  0.097× | `cublasLtMatmul`                      | 0.79 TSO/s |
| `nk_angulars_packed`, _e4m3 → f32_      |    205 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _e5m2 → f32_      |    226 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _e2m3 → f32_      |    224 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _e3m2 → f32_      |    221 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _e2m1 → f32_      |    342 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _i4 → f32_        |   36.8 TSO/s |       – | –                                     |          – |
| `nk_angulars_packed`, _u4 → f32_        |   54.8 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _i8 → f32_     |   34.2 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _u8 → f32_     |   50.0 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _bf16 → f32_   |    129 TSO/s |   2.22× | `cublasLtMatmul`, A × Aᵀ              | 57.9 TSO/s |
| `nk_angulars_symmetric`, _f16 → f32_    |    125 TSO/s |   2.20× | `cublasLtMatmul`, A × Aᵀ              | 57.0 TSO/s |
| `nk_angulars_symmetric`, _f32 → f64_    |   0.61 TSO/s |  0.046× | `cublasLtMatmul`, _f32 → f32_, A × Aᵀ | 13.2 TSO/s |
| `nk_angulars_symmetric`, _f64 → f64_    | 0.0727 TSO/s |   0.18× | `cublasLtMatmul`, A × Aᵀ              | 0.39 TSO/s |
| `nk_angulars_symmetric`, _e4m3 → f32_   |    162 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _e5m2 → f32_   |    200 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _e2m3 → f32_   |    192 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _e3m2 → f32_   |    188 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _e2m1 → f32_   |    311 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _i4 → f32_     |   35.0 TSO/s |       – | –                                     |          – |
| `nk_angulars_symmetric`, _u4 → f32_     |   51.7 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _i8 → f32_      |   96.4 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _u8 → f32_      |   96.6 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _bf16 → f32_    |    142 TSO/s |   1.29× | `cublasLtMatmul`                      |  110 TSO/s |
| `nk_euclideans_packed`, _f16 → f32_     |    139 TSO/s |   1.27× | `cublasLtMatmul`                      |  109 TSO/s |
| `nk_euclideans_packed`, _f32 → f64_     |   0.69 TSO/s |  0.026× | `cublasLtMatmul`, _f32 → f32_         | 26.3 TSO/s |
| `nk_euclideans_packed`, _f64 → f64_     | 0.0761 TSO/s |  0.096× | `cublasLtMatmul`                      | 0.79 TSO/s |
| `nk_euclideans_packed`, _e4m3 → f32_    |    211 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _e5m2 → f32_    |    231 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _e2m3 → f32_    |    232 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _e3m2 → f32_    |    228 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _e2m1 → f32_    |    358 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _i4 → f32_      |    102 TSO/s |       – | –                                     |          – |
| `nk_euclideans_packed`, _u4 → f32_      |    103 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _i8 → f32_   |   88.0 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _u8 → f32_   |   88.1 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _bf16 → f32_ |    131 TSO/s |   2.26× | `cublasLtMatmul`, A × Aᵀ              | 57.7 TSO/s |
| `nk_euclideans_symmetric`, _f16 → f32_  |    128 TSO/s |   2.25× | `cublasLtMatmul`, A × Aᵀ              | 56.8 TSO/s |
| `nk_euclideans_symmetric`, _f32 → f64_  |   0.61 TSO/s |  0.046× | `cublasLtMatmul`, _f32 → f32_, A × Aᵀ | 13.2 TSO/s |
| `nk_euclideans_symmetric`, _f64 → f64_  | 0.0720 TSO/s |   0.18× | `cublasLtMatmul`, A × Aᵀ              | 0.39 TSO/s |
| `nk_euclideans_symmetric`, _e4m3 → f32_ |    166 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _e5m2 → f32_ |    204 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _e2m3 → f32_ |    197 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _e3m2 → f32_ |    192 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _e2m1 → f32_ |    324 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _i4 → f32_   |   93.9 TSO/s |       – | –                                     |          – |
| `nk_euclideans_symmetric`, _u4 → f32_   |   94.7 TSO/s |       – | –                                     |          – |

> Measured November 27, 2026.

### Python

| NumKong                                      |        Speed | Speedup | Alternative                        |      Speed |
| :------------------------------------------- | -----------: | ------: | :--------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        |   36.2 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _u8 → f32_        |   53.4 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _bf16 → f32_      |    140 TSO/s |   1.17× | `cupy.matmul`                      |  119 TSO/s |
| `numkong.angulars_packed`, _f16 → f32_       |    137 TSO/s |   1.15× | `cupy.matmul`                      |  119 TSO/s |
| `numkong.angulars_packed`, _f32 → f64_       |   0.69 TSO/s |  0.026× | `cupy.matmul`, _f32 → f32_         | 26.3 TSO/s |
| `numkong.angulars_packed`, _f64 → f64_       | 0.0763 TSO/s |  0.099× | `cupy.matmul`                      | 0.77 TSO/s |
| `numkong.angulars_packed`, _e4m3 → f32_      |    205 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _e5m2 → f32_      |    226 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _e2m1 → f32_      |    342 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _i4 → f32_        |   36.8 TSO/s |       – | –                                  |          – |
| `numkong.angulars_packed`, _u4 → f32_        |   54.8 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _i8 → f32_     |   34.2 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     |   49.9 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   |    128 TSO/s |   2.15× | `cupy.matmul`, A × Aᵀ              | 59.6 TSO/s |
| `numkong.angulars_symmetric`, _f16 → f32_    |    126 TSO/s |   2.12× | `cupy.matmul`, A × Aᵀ              | 59.5 TSO/s |
| `numkong.angulars_symmetric`, _f32 → f64_    |   0.61 TSO/s |  0.046× | `cupy.matmul`, _f32 → f32_, A × Aᵀ | 13.2 TSO/s |
| `numkong.angulars_symmetric`, _f64 → f64_    | 0.0737 TSO/s |   0.19× | `cupy.matmul`, A × Aᵀ              | 0.39 TSO/s |
| `numkong.angulars_symmetric`, _e4m3 → f32_   |    162 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _e5m2 → f32_   |    199 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _e2m1 → f32_   |    310 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _i4 → f32_     |   34.9 TSO/s |       – | –                                  |          – |
| `numkong.angulars_symmetric`, _u4 → f32_     |   51.6 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _i8 → f32_      |   96.4 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _u8 → f32_      |   96.5 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    |    142 TSO/s |   1.19× | `cupy.matmul`                      |  119 TSO/s |
| `numkong.euclideans_packed`, _f16 → f32_     |    139 TSO/s |   1.17× | `cupy.matmul`                      |  119 TSO/s |
| `numkong.euclideans_packed`, _f32 → f64_     |   0.69 TSO/s |  0.026× | `cupy.matmul`, _f32 → f32_         | 26.1 TSO/s |
| `numkong.euclideans_packed`, _f64 → f64_     | 0.0763 TSO/s |  0.097× | `cupy.matmul`                      | 0.79 TSO/s |
| `numkong.euclideans_packed`, _e4m3 → f32_    |    210 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _e5m2 → f32_    |    232 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _e2m1 → f32_    |    359 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _i4 → f32_      |    101 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_packed`, _u4 → f32_      |    103 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _i8 → f32_   |   88.0 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   |   88.2 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ |    130 TSO/s |   2.19× | `cupy.matmul`, A × Aᵀ              | 59.6 TSO/s |
| `numkong.euclideans_symmetric`, _f16 → f32_  |    128 TSO/s |   2.15× | `cupy.matmul`, A × Aᵀ              | 59.4 TSO/s |
| `numkong.euclideans_symmetric`, _f32 → f64_  |   0.61 TSO/s |  0.047× | `cupy.matmul`, _f32 → f32_, A × Aᵀ | 13.1 TSO/s |
| `numkong.euclideans_symmetric`, _f64 → f64_  | 0.0738 TSO/s |   0.19× | `cupy.matmul`, A × Aᵀ              | 0.39 TSO/s |
| `numkong.euclideans_symmetric`, _e4m3 → f32_ |    166 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _e5m2 → f32_ |    204 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _e2m1 → f32_ |    319 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _i4 → f32_   |   93.7 TSO/s |       – | –                                  |          – |
| `numkong.euclideans_symmetric`, _u4 → f32_   |   95.0 TSO/s |       – | –                                  |          – |

> Measured November 27, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run the SM120 batch of 16384 vectors per core at 1536 dimensions, on Metal 4.

NumKong has no Apple GPU kernel yet for f32 or f64 inputs, so those rows and their rivals are absent.

| NumKong                                 |      Speed | Speedup | Alternative | Speed |
| :-------------------------------------- | ---------: | ------: | :---------- | ----: |
| `nk_angulars_packed`, _i8 → f32_        | 12.8 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _u8 → f32_        | 12.2 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _bf16 → f32_      | 7.28 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _f16 → f32_       | 7.26 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _e4m3 → f32_      | 2.91 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _e5m2 → f32_      | 5.45 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _e2m3 → f32_      | 3.12 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _e3m2 → f32_      | 3.24 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _e2m1 → f32_      | 4.20 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _i4 → f32_        | 3.92 TSO/s |       – | –           |     – |
| `nk_angulars_packed`, _u4 → f32_        | 4.08 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _i8 → f32_     | 10.3 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _u8 → f32_     | 10.4 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _bf16 → f32_   | 6.46 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _f16 → f32_    | 6.18 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _e4m3 → f32_   | 2.30 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _e5m2 → f32_   | 4.94 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _e2m3 → f32_   | 2.64 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _e3m2 → f32_   | 2.66 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _e2m1 → f32_   | 3.34 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _i4 → f32_     | 3.74 TSO/s |       – | –           |     – |
| `nk_angulars_symmetric`, _u4 → f32_     | 3.93 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _i8 → f32_      | 12.9 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _u8 → f32_      | 13.2 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _bf16 → f32_    | 7.22 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _f16 → f32_     | 7.40 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _e4m3 → f32_    | 2.94 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _e5m2 → f32_    | 5.48 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _e2m3 → f32_    | 3.26 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _e3m2 → f32_    | 3.28 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _e2m1 → f32_    | 4.27 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _i4 → f32_      | 4.03 TSO/s |       – | –           |     – |
| `nk_euclideans_packed`, _u4 → f32_      | 4.19 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _i8 → f32_   | 9.75 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _u8 → f32_   | 11.0 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _bf16 → f32_ | 6.41 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _f16 → f32_  | 6.17 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _e4m3 → f32_ | 2.39 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _e5m2 → f32_ | 5.12 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _e2m3 → f32_ | 2.67 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _e3m2 → f32_ | 2.69 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _e2m1 → f32_ | 3.38 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _i4 → f32_   | 3.81 TSO/s |       – | –           |     – |
| `nk_euclideans_symmetric`, _u4 → f32_   | 4.02 TSO/s |       – | –           |     – |

> Measured November 28, 2026.

### Python

| NumKong                                      |      Speed | Speedup | Alternative                             |      Speed |
| :------------------------------------------- | ---------: | ------: | :-------------------------------------- | ---------: |
| `numkong.angulars_packed`, _i8 → f32_        | 12.8 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _u8 → f32_        | 13.1 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _bf16 → f32_      | 8.07 TSO/s |   0.69× | `mlx.core.matmul`, _bf16 → f32_         | 11.8 TSO/s |
| `numkong.angulars_packed`, _f16 → f32_       | 8.09 TSO/s |   0.68× | `mlx.core.matmul`, _f16 → f32_          | 11.9 TSO/s |
| `numkong.angulars_packed`, _e4m3 → f32_      | 3.16 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _e5m2 → f32_      | 5.68 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _e2m1 → f32_      | 4.56 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _i4 → f32_        | 3.94 TSO/s |       – | –                                       |          – |
| `numkong.angulars_packed`, _u4 → f32_        | 4.08 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _i8 → f32_     | 10.6 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _u8 → f32_     | 11.3 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _bf16 → f32_   | 6.93 TSO/s |   1.32× | `mlx.core.matmul`, _bf16 → f32_, A × Aᵀ | 5.25 TSO/s |
| `numkong.angulars_symmetric`, _f16 → f32_    | 6.97 TSO/s |   1.32× | `mlx.core.matmul`, _f16 → f32_, A × Aᵀ  | 5.29 TSO/s |
| `numkong.angulars_symmetric`, _e4m3 → f32_   | 2.50 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _e5m2 → f32_   | 5.31 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _e2m1 → f32_   | 3.57 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _i4 → f32_     | 3.76 TSO/s |       – | –                                       |          – |
| `numkong.angulars_symmetric`, _u4 → f32_     | 3.92 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _i8 → f32_      | 13.7 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _u8 → f32_      | 14.0 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _bf16 → f32_    | 8.14 TSO/s |   0.77× | `mlx.core.matmul`, _bf16 → f32_         | 10.6 TSO/s |
| `numkong.euclideans_packed`, _f16 → f32_     | 8.21 TSO/s |   0.73× | `mlx.core.matmul`, _f16 → f32_          | 11.2 TSO/s |
| `numkong.euclideans_packed`, _e4m3 → f32_    | 3.18 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _e5m2 → f32_    | 5.79 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _e2m1 → f32_    | 4.62 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _i4 → f32_      | 4.06 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_packed`, _u4 → f32_      | 4.19 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _i8 → f32_   | 11.3 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _u8 → f32_   | 12.2 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _bf16 → f32_ | 7.02 TSO/s |   1.30× | `mlx.core.matmul`, _bf16 → f32_, A × Aᵀ | 5.38 TSO/s |
| `numkong.euclideans_symmetric`, _f16 → f32_  | 7.08 TSO/s |   1.28× | `mlx.core.matmul`, _f16 → f32_, A × Aᵀ  | 5.55 TSO/s |
| `numkong.euclideans_symmetric`, _e4m3 → f32_ | 2.56 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _e5m2 → f32_ | 5.40 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _e2m1 → f32_ | 3.61 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _i4 → f32_   | 3.85 TSO/s |       – | –                                       |          – |
| `numkong.euclideans_symmetric`, _u4 → f32_   | 4.02 TSO/s |       – | –                                       |          – |

> Measured November 28, 2026.

## Run It

### Rust

```bash
# Default 2048×2048 pairs at 1536 dimensions
cargo bench --bench bench_similarities --features bench_similarities

# Smaller 256×256 pairs at 256 dimensions
NUMWARS_DIMS=256 NUMWARS_BATCH_PER_CORE=256 \
cargo bench --bench bench_similarities --features bench_similarities

# Focus on one metric
NUMWARS_FILTER="similarities/angulars/f32" \
cargo bench --bench bench_similarities --features bench_similarities

# Only the SYRK rows, 2048×2048 matrices with one triangle each
NUMWARS_FILTER="similarities/symmetric" \
cargo bench --bench bench_similarities --features bench_similarities

# Only the GPU rows, on device zero at 16384×16384 pairs of 1536 dimensions
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda NUMWARS_SAMPLE_SIZE=10 NUMWARS_BATCH_PER_CORE=16384 NUMWARS_DIMS=1536 \
cargo bench --bench bench_similarities --features "bench_similarities cuda"
```

### Python

```bash
# Run the Python suite
python similarities/bench.py

# Only the SYRK rows
NUMWARS_FILTER='similarities/symmetric' python similarities/bench.py

# Only the GPU rows, on device zero at 16384×16384 pairs of 1536 dimensions
NUMWARS_DEVICES=cuda:0 NUMWARS_FILTER=cuda NUMWARS_BATCH_PER_CORE=16384 NUMWARS_DIMS=1536 python similarities/bench.py
```
