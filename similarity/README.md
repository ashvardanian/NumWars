# Similarity Benchmarks

Pairwise vector-vector distance and dot-product benchmarks comparing NumKong against scalar baselines and BLAS-backed libraries.
GSO/s counts one scalar operation per dimension of the pair, as the Python harness does, and the Rust rows derive it from Criterion's time per call.

Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens its outputs: i8 → i32, bf16, f16 and the FP8 and FP6 formats → f32, f32 → f64, and its Python functions return every distance as an f64.
The `baseline_*` alternatives are the hand-written serial loops of `bench.rs`.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `nalgebra::dot`, `cblas_ddot`, `nalgebra::norm`, `nalgebra::norm_squared`, `ndarray_stats::kl_divergence`.

| NumKong                                                  |      Speed | Speedup | Alternative                             |      Speed |
| :------------------------------------------------------- | ---------: | ------: | :-------------------------------------- | ---------: |
| `numkong::Dot::dot`, _f32 → f64_                         | 8.20 GSO/s |   0.25× | `cblas_sdot`, _f32 → f32_               | 33.4 GSO/s |
| `numkong::Dot::dot`, _f64 → f64_                         | 4.95 GSO/s |   0.28× | `ndarray::dot`                          | 17.4 GSO/s |
| `numkong::Dot::dot`, _i8 → i32_                          | 54.5 GSO/s |   10.8× | `baseline_dot`                          | 5.04 GSO/s |
| `numkong::Dot::dot`, _u8 → u32_                          | 59.9 GSO/s |   11.9× | `baseline_dot`                          | 5.03 GSO/s |
| `numkong::Dot::dot`, _f16 → f32_                         | 17.2 GSO/s |   86.3× | `baseline_dot`                          | 0.20 GSO/s |
| `numkong::Dot::dot`, _bf16 → f32_                        | 21.0 GSO/s |   76.3× | `baseline_dot`                          | 0.28 GSO/s |
| `numkong::Dot::dot`, _e4m3 → f32_                        | 9.11 GSO/s |   34.4× | `baseline_dot`                          | 0.26 GSO/s |
| `numkong::Dot::dot`, _e5m2 → f32_                        | 6.65 GSO/s |   23.9× | `baseline_dot`                          | 0.28 GSO/s |
| `numkong::Dot::dot`, _e2m3 → f32_                        | 40.0 GSO/s |    129× | `baseline_dot`                          | 0.31 GSO/s |
| `numkong::Dot::dot`, _e3m2 → f32_                        | 19.2 GSO/s |   69.9× | `baseline_dot`                          | 0.27 GSO/s |
| `numkong::Angular::angular`, _f32 → f64_                 | 7.21 GSO/s |   2.49× | `baseline_angular`, _f32 → f32_         | 2.90 GSO/s |
| `numkong::Angular::angular`, _f64 → f64_                 | 1.62 GSO/s |   0.72× | `baseline_angular`                      | 2.26 GSO/s |
| `numkong::Angular::angular`, _i8 → f32_                  | 24.4 GSO/s |   7.66× | `baseline_angular`                      | 3.19 GSO/s |
| `numkong::Angular::angular`, _u8 → f32_                  | 31.0 GSO/s |   7.45× | `baseline_angular`                      | 4.16 GSO/s |
| `numkong::Angular::angular`, _f16 → f32_                 | 13.5 GSO/s |   69.3× | `baseline_angular`                      | 0.19 GSO/s |
| `numkong::Angular::angular`, _bf16 → f32_                | 14.5 GSO/s |   54.9× | `baseline_angular`                      | 0.26 GSO/s |
| `numkong::Angular::angular`, _e4m3 → f32_                | 7.10 GSO/s |   28.2× | `baseline_angular`                      | 0.25 GSO/s |
| `numkong::Angular::angular`, _e5m2 → f32_                | 11.3 GSO/s |   42.7× | `baseline_angular`                      | 0.27 GSO/s |
| `numkong::Angular::angular`, _e2m3 → f32_                | 32.8 GSO/s |    113× | `baseline_angular`                      | 0.29 GSO/s |
| `numkong::Angular::angular`, _e3m2 → f32_                | 13.9 GSO/s |   52.5× | `baseline_angular`                      | 0.27 GSO/s |
| `numkong::Euclidean::euclidean`, _f32 → f64_             | 7.40 GSO/s |   0.74× | `ndarray::norm`, _f32 → f32_            | 9.98 GSO/s |
| `numkong::Euclidean::euclidean`, _f64 → f64_             | 4.13 GSO/s |   0.84× | `ndarray::norm`                         | 4.93 GSO/s |
| `numkong::Euclidean::euclidean`, _i8 → f32_              | 38.7 GSO/s |   7.48× | `baseline_euclidean`                    | 5.17 GSO/s |
| `numkong::Euclidean::euclidean`, _u8 → f32_              | 41.9 GSO/s |   8.17× | `baseline_euclidean`                    | 5.14 GSO/s |
| `numkong::Euclidean::euclidean`, _f16 → f32_             | 16.6 GSO/s |   78.1× | `baseline_euclidean`                    | 0.21 GSO/s |
| `numkong::Euclidean::euclidean`, _bf16 → f32_            | 15.3 GSO/s |   53.9× | `baseline_euclidean`                    | 0.28 GSO/s |
| `numkong::Euclidean::euclidean`, _e4m3 → f32_            | 7.35 GSO/s |   27.7× | `baseline_euclidean`                    | 0.27 GSO/s |
| `numkong::Euclidean::euclidean`, _e5m2 → f32_            | 13.3 GSO/s |   47.1× | `baseline_euclidean`                    | 0.28 GSO/s |
| `numkong::Euclidean::euclidean`, _e2m3 → f32_            | 32.9 GSO/s |    106× | `baseline_euclidean`                    | 0.31 GSO/s |
| `numkong::Euclidean::euclidean`, _e3m2 → f32_            | 17.5 GSO/s |   62.9× | `baseline_euclidean`                    | 0.28 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f32 → f64_           | 7.91 GSO/s |   0.75× | `ndarray::dot`, _f32 → f32_             | 10.6 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f64 → f64_           | 4.16 GSO/s |   0.81× | `ndarray::dot`                          | 5.14 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _i8 → u32_            | 45.2 GSO/s |   9.14× | `baseline_sqeuclidean`                  | 4.95 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _u8 → u32_            | 48.5 GSO/s |   9.52× | `baseline_sqeuclidean`                  | 5.09 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f16 → f32_           | 16.7 GSO/s |   79.5× | `baseline_sqeuclidean`                  | 0.21 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _bf16 → f32_          | 15.7 GSO/s |   56.9× | `baseline_sqeuclidean`                  | 0.28 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e4m3 → f32_          | 7.39 GSO/s |   27.3× | `baseline_sqeuclidean`                  | 0.27 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e5m2 → f32_          | 13.2 GSO/s |   47.0× | `baseline_sqeuclidean`                  | 0.28 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e2m3 → f32_          | 38.5 GSO/s |    121× | `baseline_sqeuclidean`                  | 0.32 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e3m2 → f32_          | 17.4 GSO/s |   60.6× | `baseline_sqeuclidean`                  | 0.29 GSO/s |
| `numkong::Hamming::hamming`, _u1 → u32_                  |  246 GSO/s |   2.89× | `baseline_hamming_u1x8`                 | 85.2 GSO/s |
| `numkong::Jaccard::jaccard`, _u1 → f32_                  |  191 GSO/s |   4.69× | `baseline_jaccard_u1x8`                 | 40.8 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f32 → f64_ | 2.57 GSO/s |   6.97× | `baseline_kullbackleibler`, _f32 → f32_ | 0.37 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f64 → f64_ | 0.82 GSO/s |   3.17× | `baseline_kullbackleibler`              | 0.26 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f32 → f64_     | 1.36 GSO/s |   8.15× | `baseline_jensenshannon`, _f32 → f32_   | 0.17 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f64 → f64_     | 0.42 GSO/s |   3.54× | `baseline_jensenshannon`                | 0.12 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                             |      Speed | Speedup | Alternative              |      Speed |
| :---------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong.dot`, _f32 → f64_          | 3.84 GSO/s |   1.11× | `numpy.dot`, _f32 → f32_ | 3.47 GSO/s |
| `numkong.dot`, _f64 → f64_          | 2.91 GSO/s |   0.99× | `numpy.dot`              | 2.95 GSO/s |
| `numkong.dot`, _i8 → f64_           | 6.19 GSO/s |       – | –                        |          – |
| `numkong.dot`, _u8 → f64_           | 5.98 GSO/s |       – | –                        |          – |
| `numkong.dot`, _bf16 → f64_         | 0.45 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f32 → f64_      | 3.69 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f64 → f64_      | 1.33 GSO/s |       – | –                        |          – |
| `numkong.angular`, _i8 → f64_       | 5.56 GSO/s |       – | –                        |          – |
| `numkong.angular`, _u8 → f64_       | 5.89 GSO/s |       – | –                        |          – |
| `numkong.angular`, _bf16 → f64_     | 0.45 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f32 → f64_    | 3.56 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f64 → f64_    | 2.57 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _i8 → f64_     | 6.23 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _u8 → f64_     | 6.23 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _bf16 → f64_   | 0.46 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f32 → f64_  | 3.75 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f64 → f64_  | 2.59 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _i8 → f64_   | 5.97 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _u8 → f64_   | 5.71 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _bf16 → f64_ | 0.46 GSO/s |       – | –                        |          – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `ndarray::dot`, `cblas_ddot`, `ndarray::norm`, `ndarray_stats::kl_divergence`.

| NumKong                                                  |        Speed | Speedup | Alternative                             |      Speed |
| :------------------------------------------------------- | -----------: | ------: | :-------------------------------------- | ---------: |
| `numkong::Dot::dot`, _f32 → f64_                         |   2.75 GSO/s |   0.25× | `cblas_sdot`, _f32 → f32_               | 11.2 GSO/s |
| `numkong::Dot::dot`, _f64 → f64_                         |   1.35 GSO/s |   0.21× | `nalgebra::dot`                         | 6.56 GSO/s |
| `numkong::Dot::dot`, _i8 → i32_                          |   35.2 GSO/s |   3.05× | `baseline_dot`                          | 11.5 GSO/s |
| `numkong::Dot::dot`, _u8 → u32_                          |   35.2 GSO/s |   3.05× | `baseline_dot`                          | 11.5 GSO/s |
| `numkong::Dot::dot`, _f16 → f32_                         |   5.35 GSO/s |   16.8× | `baseline_dot`                          | 0.32 GSO/s |
| `numkong::Dot::dot`, _bf16 → f32_                        |   8.39 GSO/s |   21.9× | `baseline_dot`                          | 0.38 GSO/s |
| `numkong::Dot::dot`, _e4m3 → f32_                        |   3.82 GSO/s |   12.9× | `baseline_dot`                          | 0.30 GSO/s |
| `numkong::Dot::dot`, _e5m2 → f32_                        |   5.88 GSO/s |   17.7× | `baseline_dot`                          | 0.33 GSO/s |
| `numkong::Dot::dot`, _e2m3 → f32_                        |   14.9 GSO/s |   45.3× | `baseline_dot`                          | 0.33 GSO/s |
| `numkong::Dot::dot`, _e3m2 → f32_                        |   5.56 GSO/s |   16.7× | `baseline_dot`                          | 0.33 GSO/s |
| `numkong::Angular::angular`, _f32 → f64_                 |   2.17 GSO/s |   1.55× | `baseline_angular`, _f32 → f32_         | 1.40 GSO/s |
| `numkong::Angular::angular`, _f64 → f64_                 |   1.06 GSO/s |   0.67× | `baseline_angular`                      | 1.59 GSO/s |
| `numkong::Angular::angular`, _i8 → f32_                  |   21.5 GSO/s |   2.91× | `baseline_angular`                      | 7.40 GSO/s |
| `numkong::Angular::angular`, _u8 → f32_                  |   21.4 GSO/s |   6.78× | `baseline_angular`                      | 3.16 GSO/s |
| `numkong::Angular::angular`, _f16 → f32_                 |   4.11 GSO/s |   14.1× | `baseline_angular`                      | 0.29 GSO/s |
| `numkong::Angular::angular`, _bf16 → f32_                |   7.38 GSO/s |   20.0× | `baseline_angular`                      | 0.37 GSO/s |
| `numkong::Angular::angular`, _e4m3 → f32_                |   0.80 GSO/s |   2.90× | `baseline_angular`                      | 0.28 GSO/s |
| `numkong::Angular::angular`, _e5m2 → f32_                |   2.25 GSO/s |   7.04× | `baseline_angular`                      | 0.32 GSO/s |
| `numkong::Angular::angular`, _e2m3 → f32_                |   0.85 GSO/s |   2.70× | `baseline_angular`                      | 0.32 GSO/s |
| `numkong::Angular::angular`, _e3m2 → f32_                |   0.85 GSO/s |   2.67× | `baseline_angular`                      | 0.32 GSO/s |
| `numkong::Euclidean::euclidean`, _f32 → f64_             |   2.44 GSO/s |   0.45× | `nalgebra::norm`, _f32 → f32_           | 5.48 GSO/s |
| `numkong::Euclidean::euclidean`, _f64 → f64_             |   1.24 GSO/s |   0.29× | `baseline_euclidean`                    | 4.28 GSO/s |
| `numkong::Euclidean::euclidean`, _i8 → f32_              |   28.4 GSO/s |   6.16× | `baseline_euclidean`                    | 4.61 GSO/s |
| `numkong::Euclidean::euclidean`, _u8 → f32_              |   28.6 GSO/s |   6.18× | `baseline_euclidean`                    | 4.63 GSO/s |
| `numkong::Euclidean::euclidean`, _f16 → f32_             |   4.80 GSO/s |   15.3× | `baseline_euclidean`                    | 0.31 GSO/s |
| `numkong::Euclidean::euclidean`, _bf16 → f32_            |   5.32 GSO/s |   13.6× | `baseline_euclidean`                    | 0.39 GSO/s |
| `numkong::Euclidean::euclidean`, _e4m3 → f32_            |   0.83 GSO/s |   2.79× | `baseline_euclidean`                    | 0.30 GSO/s |
| `numkong::Euclidean::euclidean`, _e5m2 → f32_            |   2.57 GSO/s |   7.67× | `baseline_euclidean`                    | 0.33 GSO/s |
| `numkong::Euclidean::euclidean`, _e2m3 → f32_            |   0.93 GSO/s |   2.79× | `baseline_euclidean`                    | 0.33 GSO/s |
| `numkong::Euclidean::euclidean`, _e3m2 → f32_            |   0.93 GSO/s |   2.77× | `baseline_euclidean`                    | 0.34 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f32 → f64_           |   2.45 GSO/s |   0.44× | `nalgebra::norm_squared`, _f32 → f32_   | 5.59 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f64 → f64_           |   1.25 GSO/s |   0.29× | `baseline_sqeuclidean`                  | 4.36 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _i8 → u32_            |   32.7 GSO/s |   7.03× | `baseline_sqeuclidean`                  | 4.64 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _u8 → u32_            |   32.6 GSO/s |   7.00× | `baseline_sqeuclidean`                  | 4.67 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f16 → f32_           |   4.82 GSO/s |   15.3× | `baseline_sqeuclidean`                  | 0.31 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _bf16 → f32_          |   5.38 GSO/s |   13.7× | `baseline_sqeuclidean`                  | 0.39 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e4m3 → f32_          |   0.83 GSO/s |   2.79× | `baseline_sqeuclidean`                  | 0.30 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e5m2 → f32_          |   2.58 GSO/s |   7.71× | `baseline_sqeuclidean`                  | 0.34 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e2m3 → f32_          |   0.93 GSO/s |   2.79× | `baseline_sqeuclidean`                  | 0.33 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e3m2 → f32_          |   0.93 GSO/s |   2.77× | `baseline_sqeuclidean`                  | 0.34 GSO/s |
| `numkong::Hamming::hamming`, _u1 → u32_                  |    129 GSO/s |   0.51× | `baseline_hamming_u1x8`                 |  250 GSO/s |
| `numkong::Jaccard::jaccard`, _u1 → f32_                  |   89.3 GSO/s |   0.69× | `baseline_jaccard_u1x8`                 |  129 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f32 → f64_ |   0.88 GSO/s |   2.71× | `baseline_kullbackleibler`, _f32 → f32_ | 0.32 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f64 → f64_ |   0.16 GSO/s |   0.64× | `baseline_kullbackleibler`              | 0.25 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f32 → f64_     |   0.46 GSO/s |   2.92× | `baseline_jensenshannon`, _f32 → f32_   | 0.16 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f64 → f64_     | 0.0913 GSO/s |   0.81× | `baseline_jensenshannon`                | 0.11 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                             |      Speed | Speedup | Alternative              |      Speed |
| :---------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong.dot`, _f32 → f64_          | 1.83 GSO/s |   0.74× | `numpy.dot`, _f32 → f32_ | 2.47 GSO/s |
| `numkong.dot`, _f64 → f64_          | 1.08 GSO/s |   0.52× | `numpy.dot`              | 2.08 GSO/s |
| `numkong.dot`, _i8 → f64_           | 4.33 GSO/s |       – | –                        |          – |
| `numkong.dot`, _u8 → f64_           | 4.35 GSO/s |       – | –                        |          – |
| `numkong.dot`, _bf16 → f64_         | 0.34 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f32 → f64_      | 1.56 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f64 → f64_      | 0.94 GSO/s |       – | –                        |          – |
| `numkong.angular`, _i8 → f64_       | 4.26 GSO/s |       – | –                        |          – |
| `numkong.angular`, _u8 → f64_       | 4.16 GSO/s |       – | –                        |          – |
| `numkong.angular`, _bf16 → f64_     | 0.34 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f32 → f64_    | 1.69 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f64 → f64_    | 0.98 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _i8 → f64_     | 4.43 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _u8 → f64_     | 4.37 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _bf16 → f64_   | 0.33 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f32 → f64_  | 1.69 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f64 → f64_  | 0.98 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _i8 → f64_   | 4.15 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _u8 → f64_   | 4.16 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _bf16 → f64_ | 0.33 GSO/s |       – | –                        |          – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `cblas_sdot`, `cblas_ddot`, `nalgebra::norm`, `ndarray::norm`, `nalgebra::norm_squared`, `ndarray_stats::kl_divergence`.

| NumKong                                                  |      Speed | Speedup | Alternative                             |      Speed |
| :------------------------------------------------------- | ---------: | ------: | :-------------------------------------- | ---------: |
| `numkong::Dot::dot`, _f32 → f64_                         | 5.30 GSO/s |   0.25× | `ndarray::dot`, _f32 → f32_             | 21.1 GSO/s |
| `numkong::Dot::dot`, _f64 → f64_                         | 3.04 GSO/s |   0.24× | `nalgebra::dot`                         | 12.6 GSO/s |
| `numkong::Dot::dot`, _i8 → i32_                          | 46.3 GSO/s |   1.99× | `baseline_dot`                          | 23.3 GSO/s |
| `numkong::Dot::dot`, _u8 → u32_                          | 46.9 GSO/s |   2.00× | `baseline_dot`                          | 23.4 GSO/s |
| `numkong::Dot::dot`, _f16 → f32_                         | 7.60 GSO/s |   12.8× | `baseline_dot`                          | 0.59 GSO/s |
| `numkong::Dot::dot`, _bf16 → f32_                        | 17.2 GSO/s |   24.8× | `baseline_dot`                          | 0.69 GSO/s |
| `numkong::Dot::dot`, _e4m3 → f32_                        | 4.88 GSO/s |   9.05× | `baseline_dot`                          | 0.54 GSO/s |
| `numkong::Dot::dot`, _e5m2 → f32_                        | 7.53 GSO/s |   11.5× | `baseline_dot`                          | 0.66 GSO/s |
| `numkong::Dot::dot`, _e2m3 → f32_                        | 27.4 GSO/s |   40.8× | `baseline_dot`                          | 0.67 GSO/s |
| `numkong::Dot::dot`, _e3m2 → f32_                        | 11.7 GSO/s |   17.3× | `baseline_dot`                          | 0.67 GSO/s |
| `numkong::Angular::angular`, _f32 → f64_                 | 4.76 GSO/s |   1.65× | `baseline_angular`, _f32 → f32_         | 2.88 GSO/s |
| `numkong::Angular::angular`, _f64 → f64_                 | 1.17 GSO/s |   0.39× | `baseline_angular`                      | 2.97 GSO/s |
| `numkong::Angular::angular`, _i8 → f32_                  | 33.0 GSO/s |   6.12× | `baseline_angular`                      | 5.39 GSO/s |
| `numkong::Angular::angular`, _u8 → f32_                  | 34.3 GSO/s |   12.9× | `baseline_angular`                      | 2.65 GSO/s |
| `numkong::Angular::angular`, _f16 → f32_                 | 9.75 GSO/s |   17.0× | `baseline_angular`                      | 0.57 GSO/s |
| `numkong::Angular::angular`, _bf16 → f32_                | 10.5 GSO/s |   15.7× | `baseline_angular`                      | 0.67 GSO/s |
| `numkong::Angular::angular`, _e4m3 → f32_                | 2.27 GSO/s |   4.44× | `baseline_angular`                      | 0.51 GSO/s |
| `numkong::Angular::angular`, _e5m2 → f32_                | 5.80 GSO/s |   9.08× | `baseline_angular`                      | 0.64 GSO/s |
| `numkong::Angular::angular`, _e2m3 → f32_                | 2.71 GSO/s |   4.19× | `baseline_angular`                      | 0.65 GSO/s |
| `numkong::Angular::angular`, _e3m2 → f32_                | 2.72 GSO/s |   4.23× | `baseline_angular`                      | 0.64 GSO/s |
| `numkong::Euclidean::euclidean`, _f32 → f64_             | 5.26 GSO/s |   0.46× | `baseline_euclidean`, _f32 → f32_       | 11.4 GSO/s |
| `numkong::Euclidean::euclidean`, _f64 → f64_             | 3.01 GSO/s |   0.33× | `baseline_euclidean`                    | 9.08 GSO/s |
| `numkong::Euclidean::euclidean`, _i8 → f32_              | 41.7 GSO/s |   4.39× | `baseline_euclidean`                    | 9.49 GSO/s |
| `numkong::Euclidean::euclidean`, _u8 → f32_              | 41.7 GSO/s |   4.39× | `baseline_euclidean`                    | 9.51 GSO/s |
| `numkong::Euclidean::euclidean`, _f16 → f32_             | 11.3 GSO/s |   19.4× | `baseline_euclidean`                    | 0.58 GSO/s |
| `numkong::Euclidean::euclidean`, _bf16 → f32_            | 6.13 GSO/s |   9.09× | `baseline_euclidean`                    | 0.67 GSO/s |
| `numkong::Euclidean::euclidean`, _e4m3 → f32_            | 2.37 GSO/s |   4.46× | `baseline_euclidean`                    | 0.53 GSO/s |
| `numkong::Euclidean::euclidean`, _e5m2 → f32_            | 6.39 GSO/s |   10.3× | `baseline_euclidean`                    | 0.62 GSO/s |
| `numkong::Euclidean::euclidean`, _e2m3 → f32_            | 2.85 GSO/s |   4.43× | `baseline_euclidean`                    | 0.64 GSO/s |
| `numkong::Euclidean::euclidean`, _e3m2 → f32_            | 2.84 GSO/s |   4.41× | `baseline_euclidean`                    | 0.64 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f32 → f64_           | 5.18 GSO/s |   0.46× | `baseline_sqeuclidean`, _f32 → f32_     | 11.3 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f64 → f64_           | 2.98 GSO/s |   0.33× | `baseline_sqeuclidean`                  | 9.15 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _i8 → u32_            | 43.9 GSO/s |   4.66× | `baseline_sqeuclidean`                  | 9.41 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _u8 → u32_            | 43.9 GSO/s |   4.65× | `baseline_sqeuclidean`                  | 9.44 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f16 → f32_           | 11.2 GSO/s |   19.3× | `baseline_sqeuclidean`                  | 0.58 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _bf16 → f32_          | 6.14 GSO/s |   9.23× | `baseline_sqeuclidean`                  | 0.66 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e4m3 → f32_          | 2.33 GSO/s |   4.55× | `baseline_sqeuclidean`                  | 0.51 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e5m2 → f32_          | 6.30 GSO/s |   9.94× | `baseline_sqeuclidean`                  | 0.63 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e2m3 → f32_          | 2.79 GSO/s |   4.38× | `baseline_sqeuclidean`                  | 0.64 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e3m2 → f32_          | 2.80 GSO/s |   4.94× | `baseline_sqeuclidean`                  | 0.57 GSO/s |
| `numkong::Hamming::hamming`, _u1 → u32_                  |  288 GSO/s |   0.45× | `baseline_hamming_u1x8`                 |  638 GSO/s |
| `numkong::Jaccard::jaccard`, _u1 → f32_                  |  243 GSO/s |   0.78× | `baseline_jaccard_u1x8`                 |  312 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f32 → f64_ | 2.89 GSO/s |   4.16× | `baseline_kullbackleibler`, _f32 → f32_ | 0.69 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f64 → f64_ | 0.78 GSO/s |   1.35× | `baseline_kullbackleibler`              | 0.58 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f32 → f64_     | 1.50 GSO/s |   4.38× | `baseline_jensenshannon`, _f32 → f32_   | 0.34 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f64 → f64_     | 0.37 GSO/s |   1.32× | `baseline_jensenshannon`                | 0.28 GSO/s |

> Measured November 27, 2026.

### Python

| NumKong                             |      Speed | Speedup | Alternative              |      Speed |
| :---------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong.dot`, _f32 → f64_          | 3.71 GSO/s |   0.65× | `numpy.dot`, _f32 → f32_ | 5.70 GSO/s |
| `numkong.dot`, _f64 → f64_          | 2.48 GSO/s |   0.81× | `numpy.dot`              | 3.05 GSO/s |
| `numkong.dot`, _i8 → f64_           | 9.40 GSO/s |       – | –                        |          – |
| `numkong.dot`, _u8 → f64_           | 8.69 GSO/s |       – | –                        |          – |
| `numkong.dot`, _bf16 → f64_         | 0.83 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f32 → f64_      | 3.48 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f64 → f64_      | 1.06 GSO/s |       – | –                        |          – |
| `numkong.angular`, _i8 → f64_       | 9.16 GSO/s |       – | –                        |          – |
| `numkong.angular`, _u8 → f64_       | 9.17 GSO/s |       – | –                        |          – |
| `numkong.angular`, _bf16 → f64_     | 0.85 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f32 → f64_    | 3.68 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f64 → f64_    | 2.44 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _i8 → f64_     | 9.46 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _u8 → f64_     | 9.40 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _bf16 → f64_   | 0.79 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f32 → f64_  | 3.63 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f64 → f64_  | 2.43 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _i8 → f64_   | 8.58 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _u8 → f64_   | 8.63 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _bf16 → f64_ | 0.75 GSO/s |       – | –                        |          – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `cblas_ddot`, `nalgebra::norm_squared`, `ndarray_stats::kl_divergence`, `ndarray::norm`.

| NumKong                                                  |      Speed | Speedup | Alternative                             |      Speed |
| :------------------------------------------------------- | ---------: | ------: | :-------------------------------------- | ---------: |
| `numkong::Dot::dot`, _f32 → f64_                         | 5.30 GSO/s |   0.15× | `cblas_sdot`, _f32 → f32_               | 36.4 GSO/s |
| `numkong::Dot::dot`, _f64 → f64_                         | 4.18 GSO/s |   0.21× | `nalgebra::dot`                         | 20.1 GSO/s |
| `numkong::Dot::dot`, _i8 → i32_                          | 43.7 GSO/s |   2.21× | `baseline_dot`                          | 19.8 GSO/s |
| `numkong::Dot::dot`, _u8 → u32_                          | 46.1 GSO/s |   2.37× | `baseline_dot`                          | 19.5 GSO/s |
| `numkong::Dot::dot`, _f16 → f32_                         | 9.89 GSO/s |   52.9× | `baseline_dot`                          | 0.19 GSO/s |
| `numkong::Dot::dot`, _bf16 → f32_                        | 12.7 GSO/s |   30.0× | `baseline_dot`                          | 0.42 GSO/s |
| `numkong::Dot::dot`, _e4m3 → f32_                        | 4.09 GSO/s |   13.2× | `baseline_dot`                          | 0.31 GSO/s |
| `numkong::Dot::dot`, _e5m2 → f32_                        | 15.5 GSO/s |   36.9× | `baseline_dot`                          | 0.42 GSO/s |
| `numkong::Dot::dot`, _e2m3 → f32_                        | 23.8 GSO/s |   57.5× | `baseline_dot`                          | 0.41 GSO/s |
| `numkong::Dot::dot`, _e3m2 → f32_                        | 13.3 GSO/s |   32.2× | `baseline_dot`                          | 0.41 GSO/s |
| `numkong::Angular::angular`, _f32 → f64_                 | 5.23 GSO/s |   1.75× | `baseline_angular`, _f32 → f32_         | 2.98 GSO/s |
| `numkong::Angular::angular`, _f64 → f64_                 | 1.66 GSO/s |   0.55× | `baseline_angular`                      | 3.02 GSO/s |
| `numkong::Angular::angular`, _i8 → f32_                  | 31.4 GSO/s |   5.52× | `baseline_angular`                      | 5.70 GSO/s |
| `numkong::Angular::angular`, _u8 → f32_                  | 31.4 GSO/s |   3.87× | `baseline_angular`                      | 8.11 GSO/s |
| `numkong::Angular::angular`, _f16 → f32_                 | 8.66 GSO/s |   41.7× | `baseline_angular`                      | 0.21 GSO/s |
| `numkong::Angular::angular`, _bf16 → f32_                | 9.41 GSO/s |   23.4× | `baseline_angular`                      | 0.40 GSO/s |
| `numkong::Angular::angular`, _e4m3 → f32_                | 3.61 GSO/s |   12.1× | `baseline_angular`                      | 0.30 GSO/s |
| `numkong::Angular::angular`, _e5m2 → f32_                | 8.50 GSO/s |   21.6× | `baseline_angular`                      | 0.39 GSO/s |
| `numkong::Angular::angular`, _e2m3 → f32_                | 20.7 GSO/s |   52.4× | `baseline_angular`                      | 0.39 GSO/s |
| `numkong::Angular::angular`, _e3m2 → f32_                | 11.3 GSO/s |   28.6× | `baseline_angular`                      | 0.40 GSO/s |
| `numkong::Euclidean::euclidean`, _f32 → f64_             | 4.43 GSO/s |   0.37× | `nalgebra::norm`, _f32 → f32_           | 11.9 GSO/s |
| `numkong::Euclidean::euclidean`, _f64 → f64_             | 4.22 GSO/s |   0.47× | `baseline_euclidean`                    | 8.89 GSO/s |
| `numkong::Euclidean::euclidean`, _i8 → f32_              | 33.7 GSO/s |   4.81× | `baseline_euclidean`                    | 7.01 GSO/s |
| `numkong::Euclidean::euclidean`, _u8 → f32_              | 33.2 GSO/s |   4.70× | `baseline_euclidean`                    | 7.06 GSO/s |
| `numkong::Euclidean::euclidean`, _f16 → f32_             | 9.47 GSO/s |   48.2× | `baseline_euclidean`                    | 0.20 GSO/s |
| `numkong::Euclidean::euclidean`, _bf16 → f32_            | 10.7 GSO/s |   25.8× | `baseline_euclidean`                    | 0.41 GSO/s |
| `numkong::Euclidean::euclidean`, _e4m3 → f32_            | 3.78 GSO/s |   12.5× | `baseline_euclidean`                    | 0.30 GSO/s |
| `numkong::Euclidean::euclidean`, _e5m2 → f32_            | 13.4 GSO/s |   32.4× | `baseline_euclidean`                    | 0.41 GSO/s |
| `numkong::Euclidean::euclidean`, _e2m3 → f32_            | 20.9 GSO/s |   51.2× | `baseline_euclidean`                    | 0.41 GSO/s |
| `numkong::Euclidean::euclidean`, _e3m2 → f32_            | 11.1 GSO/s |   27.2× | `baseline_euclidean`                    | 0.41 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f32 → f64_           | 4.49 GSO/s |   0.34× | `ndarray::dot`, _f32 → f32_             | 13.1 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f64 → f64_           | 4.28 GSO/s |   0.47× | `baseline_sqeuclidean`                  | 9.09 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _i8 → u32_            | 34.3 GSO/s |   4.87× | `baseline_sqeuclidean`                  | 7.05 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _u8 → u32_            | 33.6 GSO/s |   4.77× | `baseline_sqeuclidean`                  | 7.05 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _f16 → f32_           | 9.66 GSO/s |   48.9× | `baseline_sqeuclidean`                  | 0.20 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _bf16 → f32_          | 10.9 GSO/s |   26.3× | `baseline_sqeuclidean`                  | 0.41 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e4m3 → f32_          | 3.82 GSO/s |   12.5× | `baseline_sqeuclidean`                  | 0.31 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e5m2 → f32_          | 13.4 GSO/s |   32.8× | `baseline_sqeuclidean`                  | 0.41 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e2m3 → f32_          | 21.1 GSO/s |   51.5× | `baseline_sqeuclidean`                  | 0.41 GSO/s |
| `numkong::Euclidean::sqeuclidean`, _e3m2 → f32_          | 11.1 GSO/s |   27.2× | `baseline_sqeuclidean`                  | 0.41 GSO/s |
| `numkong::Hamming::hamming`, _u1 → u32_                  |  212 GSO/s |   3.42× | `baseline_hamming_u1x8`                 | 62.1 GSO/s |
| `numkong::Jaccard::jaccard`, _u1 → f32_                  |  136 GSO/s |   4.47× | `baseline_jaccard_u1x8`                 | 30.4 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f32 → f64_ | 2.70 GSO/s |   5.47× | `baseline_kullbackleibler`, _f32 → f32_ | 0.49 GSO/s |
| `numkong::KullbackLeibler::kullbackleibler`, _f64 → f64_ | 0.60 GSO/s |   1.76× | `baseline_kullbackleibler`              | 0.34 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f32 → f64_     | 1.48 GSO/s |   6.79× | `baseline_jensenshannon`, _f32 → f32_   | 0.22 GSO/s |
| `numkong::JensenShannon::jensenshannon`, _f64 → f64_     | 0.33 GSO/s |   2.11× | `baseline_jensenshannon`                | 0.15 GSO/s |

> Measured December 11, 2026.

### Python

| NumKong                             |      Speed | Speedup | Alternative              |      Speed |
| :---------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong.dot`, _f32 → f64_          | 3.34 GSO/s |   0.80× | `numpy.dot`, _f32 → f32_ | 4.15 GSO/s |
| `numkong.dot`, _f64 → f64_          | 3.02 GSO/s |   0.83× | `numpy.dot`              | 3.64 GSO/s |
| `numkong.dot`, _i8 → f64_           | 7.30 GSO/s |       – | –                        |          – |
| `numkong.dot`, _u8 → f64_           | 7.09 GSO/s |       – | –                        |          – |
| `numkong.dot`, _bf16 → f64_         | 0.53 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f32 → f64_      | 3.31 GSO/s |       – | –                        |          – |
| `numkong.angular`, _f64 → f64_      | 1.39 GSO/s |       – | –                        |          – |
| `numkong.angular`, _i8 → f64_       | 7.16 GSO/s |       – | –                        |          – |
| `numkong.angular`, _u8 → f64_       | 7.15 GSO/s |       – | –                        |          – |
| `numkong.angular`, _bf16 → f64_     | 0.54 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f32 → f64_    | 2.90 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _f64 → f64_    | 2.81 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _i8 → f64_     | 7.22 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _u8 → f64_     | 7.17 GSO/s |       – | –                        |          – |
| `numkong.euclidean`, _bf16 → f64_   | 0.53 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f32 → f64_  | 2.89 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _f64 → f64_  | 2.79 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _i8 → f64_   | 7.12 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _u8 → f64_   | 6.88 GSO/s |       – | –                        |          – |
| `numkong.sqeuclidean`, _bf16 → f64_ | 0.52 GSO/s |       – | –                        |          – |

> Measured December 11, 2026.

## Run It

### Rust

```bash
# Default 1536-dimensional vectors
cargo bench --bench bench_similarity --features bench_similarity

# Smaller 512-dimensional vectors
NUMWARS_DIMS=512 cargo bench --bench bench_similarity --features bench_similarity

# One benchmark group
NUMWARS_FILTER="similarity/angular/f32" \
cargo bench --bench bench_similarity --features bench_similarity
```

### Python

```bash
# Default 1536-dimensional pairwise distances
NUMWARS_FILTER='angular/f32' python similarity/bench.py

# Shorter vectors
NUMWARS_DIMS=256 NUMWARS_FILTER='dot' python similarity/bench.py
```
