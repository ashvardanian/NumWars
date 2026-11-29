# Shapes Benchmarks

Many-to-many shape distance benchmarks between 3D point clouds, comparing NumKong against nalgebra, lapjv, SciPy, and POT.
Every call scores 8 row clouds against 8 column clouds of 32 points each, with the correspondence-free distances that replaced mesh alignment: _Chamfer_, _Hausdorff_, _Wasserstein-Procrustes_ and _Gromov-Wasserstein_.
Clouds pack once outside the timed loop, centered and rotated onto their principal axes, and every distance takes the best of the 8 sign flips of those axes.
The baselines pack the same way and search the same flips.
Between clouds of one size the exact transport plan is an assignment, so the Wasserstein-Procrustes baselines alternate an optimal assignment with a Procrustes fit, through `lapjv` and nalgebra's SVD in Rust and SciPy's `linear_sum_assignment` and `orthogonal_procrustes` in Python.
Gromov-Wasserstein has no Rust competitor.
In Python, POT's `gromov_wasserstein2` races it with equal work: from the same 3 starts NumKong's Wasserstein-Procrustes reaches, under NumKong's cap of 32 steps and its stopping tolerance, and the run checks that no POT loss undercuts NumKong's beyond the error bound.
GPU rows score a 256 × 256 tile of clouds packed into unified memory, which a smaller tile leaves idle, and have no alternative.
The unit is MP/s, or million cloud pairs per second.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens _f16_ inputs to _f32_ outputs.
The `baseline_*` alternatives are the hand-written nalgebra and lapjv loops of `bench.rs`.

## Intel Xeon6 Granite Rapids

### Rust

| NumKong                                                              |         Speed | Speedup | Alternative                                    |        Speed |
| :------------------------------------------------------------------- | ------------: | ------: | :--------------------------------------------- | -----------: |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f32 → f64_              |     0.82 MP/s |   9.85× | `baseline_distance`                            |  0.0836 MP/s |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f16 → f32_              |     1.46 MP/s |   17.5× | `baseline_distance`, _f16 → f64_               |  0.0832 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f32 → f64_               |     0.65 MP/s |   7.83× | `baseline_distance`                            |  0.0835 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f16 → f32_               |     1.08 MP/s |   12.9× | `baseline_distance`, _f16 → f64_               |  0.0837 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f32 → f64_ |  0.00268 MP/s |   1.01× | `baseline_wasserstein_procrustes`              | 0.00264 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f16 → f32_ |  0.00267 MP/s |   1.02× | `baseline_wasserstein_procrustes`, _f16 → f64_ | 0.00262 MP/s |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f32 → f64_    | 0.000965 MP/s |       – | –                                              |            – |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f16 → f32_    | 0.000903 MP/s |       – | –                                              |            – |

> Measured November 27, 2026.

### Python

Also benchmarked: `ot.gromov.gromov_wasserstein2`.

| NumKong                                             |         Speed | Speedup | Alternative                                         |         Speed |
| :-------------------------------------------------- | ------------: | ------: | :-------------------------------------------------- | ------------: |
| `numkong.chamfers_packed`, _f32 → f64_              |     0.81 MP/s |    229× | `scipy.spatial.cKDTree`                             |  0.00354 MP/s |
| `numkong.chamfers_packed`, _f16 → f32_              |     1.44 MP/s |    411× | `scipy.spatial.cKDTree`, _f16 → f64_                |  0.00349 MP/s |
| `numkong.hausdorffs_packed`, _f32 → f64_            |     0.66 MP/s |    172× | `scipy.spatial.cKDTree`                             |  0.00382 MP/s |
| `numkong.hausdorffs_packed`, _f16 → f32_            |     1.07 MP/s |    289× | `scipy.spatial.cKDTree`, _f16 → f64_                |  0.00370 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f32 → f64_ |  0.00263 MP/s |   4.90× | `scipy.optimize.linear_sum_assignment`              | 0.000537 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f16 → f32_ |  0.00266 MP/s |   4.82× | `scipy.optimize.linear_sum_assignment`, _f16 → f64_ | 0.000553 MP/s |
| `numkong.gromovwassersteins_packed`, _f32 → f64_    | 0.000944 MP/s |       – | –                                                   |             – |
| `numkong.gromovwassersteins_packed`, _f16 → f32_    | 0.000986 MP/s |       – | –                                                   |             – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| NumKong                                                              |         Speed | Speedup | Alternative                                    |        Speed |
| :------------------------------------------------------------------- | ------------: | ------: | :--------------------------------------------- | -----------: |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f32 → f64_              |     0.23 MP/s |   4.13× | `baseline_distance`                            |  0.0563 MP/s |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f16 → f32_              |     0.43 MP/s |   7.63× | `baseline_distance`, _f16 → f64_               |  0.0563 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f32 → f64_               |     0.19 MP/s |   3.31× | `baseline_distance`                            |  0.0564 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f16 → f32_               |     0.30 MP/s |   5.32× | `baseline_distance`, _f16 → f64_               |  0.0564 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f32 → f64_ |  0.00202 MP/s |   0.87× | `baseline_wasserstein_procrustes`              | 0.00232 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f16 → f32_ |  0.00204 MP/s |   0.88× | `baseline_wasserstein_procrustes`, _f16 → f64_ | 0.00232 MP/s |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f32 → f64_    | 0.000739 MP/s |       – | –                                              |            – |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f16 → f32_    | 0.000683 MP/s |       – | –                                              |            – |

> Measured November 27, 2026.

### Python

Also benchmarked: `ot.gromov.gromov_wasserstein2`.

| NumKong                                             |         Speed | Speedup | Alternative                                         |         Speed |
| :-------------------------------------------------- | ------------: | ------: | :-------------------------------------------------- | ------------: |
| `numkong.chamfers_packed`, _f32 → f64_              |     0.23 MP/s |   73.2× | `scipy.spatial.cKDTree`                             |  0.00317 MP/s |
| `numkong.chamfers_packed`, _f16 → f32_              |     0.43 MP/s |    138× | `scipy.spatial.cKDTree`, _f16 → f64_                |  0.00311 MP/s |
| `numkong.hausdorffs_packed`, _f32 → f64_            |     0.19 MP/s |   55.6× | `scipy.spatial.cKDTree`                             |  0.00336 MP/s |
| `numkong.hausdorffs_packed`, _f16 → f32_            |     0.30 MP/s |   89.7× | `scipy.spatial.cKDTree`, _f16 → f64_                |  0.00334 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f32 → f64_ |  0.00198 MP/s |   4.14× | `scipy.optimize.linear_sum_assignment`              | 0.000478 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f16 → f32_ |  0.00203 MP/s |   4.17× | `scipy.optimize.linear_sum_assignment`, _f16 → f64_ | 0.000488 MP/s |
| `numkong.gromovwassersteins_packed`, _f32 → f64_    | 0.000715 MP/s |       – | –                                                   |             – |
| `numkong.gromovwassersteins_packed`, _f16 → f32_    | 0.000728 MP/s |       – | –                                                   |             – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

| NumKong                                                              |        Speed | Speedup | Alternative                                    |        Speed |
| :------------------------------------------------------------------- | -----------: | ------: | :--------------------------------------------- | -----------: |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f32 → f64_              |    0.74 MP/s |   6.21× | `baseline_distance`                            |    0.12 MP/s |
| `numkong::ShapesPackedMatrix::chamfers_on`, _f16 → f32_              |    1.46 MP/s |   12.3× | `baseline_distance`, _f16 → f64_               |    0.12 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f32 → f64_               |    0.52 MP/s |   4.36× | `baseline_distance`                            |    0.12 MP/s |
| `numkong::ShapesPackedMatrix::hausdorffs`, _f16 → f32_               |    1.01 MP/s |   8.44× | `baseline_distance`, _f16 → f64_               |    0.12 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f32 → f64_ | 0.00335 MP/s |   0.73× | `baseline_wasserstein_procrustes`              | 0.00458 MP/s |
| `numkong::ShapesPackedMatrix::wassersteinprocrustes_on`, _f16 → f32_ | 0.00341 MP/s |   0.75× | `baseline_wasserstein_procrustes`, _f16 → f64_ | 0.00457 MP/s |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f32 → f64_    | 0.00150 MP/s |       – | –                                              |            – |
| `numkong::ShapesPackedMatrix::gromovwassersteins_on`, _f16 → f32_    | 0.00142 MP/s |       – | –                                              |            – |

> Measured November 27, 2026.

### Python

Also benchmarked: `ot.gromov.gromov_wasserstein2`.

| NumKong                                             |        Speed | Speedup | Alternative                                         |        Speed |
| :-------------------------------------------------- | -----------: | ------: | :-------------------------------------------------- | -----------: |
| `numkong.chamfers_packed`, _f32 → f64_              |    0.73 MP/s |    113× | `scipy.spatial.cKDTree`                             | 0.00652 MP/s |
| `numkong.chamfers_packed`, _f16 → f32_              |    1.44 MP/s |    212× | `scipy.spatial.cKDTree`, _f16 → f64_                | 0.00680 MP/s |
| `numkong.hausdorffs_packed`, _f32 → f64_            |    0.52 MP/s |   71.6× | `scipy.spatial.cKDTree`                             | 0.00722 MP/s |
| `numkong.hausdorffs_packed`, _f16 → f32_            |    1.00 MP/s |    137× | `scipy.spatial.cKDTree`, _f16 → f64_                | 0.00729 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f32 → f64_ | 0.00329 MP/s |   3.02× | `scipy.optimize.linear_sum_assignment`              | 0.00109 MP/s |
| `numkong.wassersteinprocrustes_packed`, _f16 → f32_ | 0.00341 MP/s |   3.07× | `scipy.optimize.linear_sum_assignment`, _f16 → f64_ | 0.00111 MP/s |
| `numkong.gromovwassersteins_packed`, _f32 → f64_    | 0.00145 MP/s |       – | –                                                   |            – |
| `numkong.gromovwassersteins_packed`, _f16 → f32_    | 0.00147 MP/s |       – | –                                                   |            – |

> Measured November 27, 2026.

## Run It

### Rust

```bash
# Default 8×8 clouds of 32 points
cargo bench --bench bench_shapes --features bench_shapes

# Larger 128-point clouds
NUMWARS_SHAPE_POINTS=128 cargo bench --bench bench_shapes --features bench_shapes

# Focus on one distance
NUMWARS_FILTER="shapes/chamfers" \
cargo bench --bench bench_shapes --features bench_shapes
```

### Python

```bash
# Default 8×8 clouds of 32 points
python shapes/bench.py

# Larger 128-point clouds
NUMWARS_SHAPE_POINTS=128 python shapes/bench.py

# Focus on one distance
NUMWARS_FILTER="shapes/chamfers" python shapes/bench.py
```
