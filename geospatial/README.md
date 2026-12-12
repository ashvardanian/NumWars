# Geospatial Benchmarks

Many-to-many geospatial distance benchmarks comparing NumKong's packed kernels against `geo`, ndarray, scikit-learn, pyproj, SciPy, NumPy, and scalar baselines.
Every call scores each of 1024 row points against each of 128 column points into a row-major matrix, and each point set packs once outside the timed loop, as the dots suite packs its B operand.
_Haversine_ distances run on the IUGG mean sphere, and _Vincenty_ distances on the WGS-84 ellipsoid, where `geo` and pyproj answer with Karney's geodesic solver instead.
_Squared Euclidean_ distances between Earth-fixed points take _i32_ centimeters, exact in _u64_, or _f64_ meters.
NumKong's _f64_ kernel compensates its sums, as does the Rust baseline, while ndarray and SciPy's `cdist` do not, so they race only the _i32_ rows.
The unit is MP/s, or million coordinate pairs per second.
Speedup is NumKong's speed over the fastest alternative on the same chip, in the same language, on the same operation and input type.
A `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
NumKong widens _i32_ inputs to _u64_ outputs.
The `baseline_*` and `*_sqeuclideans3d` alternatives are the hand-written serial and broadcast loops of the benches.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `baseline_haversine`, `geo::Geodesic`, `ndarray_sqeuclideans3d`.

| NumKong                                                    |      Speed | Speedup | Alternative              |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong::HaversinesPackedMatrix::haversines`, _f64 → f64_ |   296 MP/s |   12.3× | `geo::Haversine`         |  24.1 MP/s |
| `numkong::VincentysPackedMatrix::vincentys`, _f64 → f64_   |  23.5 MP/s |   7.44× | `baseline_vincenty`      |  3.15 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _i32 → u64_     | 4,509 MP/s |   2.49× | `baseline_sqeuclidean3d` | 1,812 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _f64 → f64_     | 1,270 MP/s |   1.43× | `baseline_sqeuclidean3d` |   890 MP/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `sklearn.metrics.pairwise.haversine_distances`.

| NumKong                                  |      Speed | Speedup | Alternative                                 |     Speed |
| :--------------------------------------- | ---------: | ------: | :------------------------------------------ | --------: |
| `numkong.haversines_packed`, _f64 → f64_ |   294 MP/s |   9.28× | `numpy_haversines`                          | 31.7 MP/s |
| `numkong.vincentys_packed`, _f64 → f64_  |  24.1 MP/s |   19.4× | `pyproj.Geod.inv`                           | 1.24 MP/s |
| `numkong.sqeuclideans3d`, _i32 → u64_    | 4,704 MP/s |   5.93× | `scipy.spatial.distance.cdist`, _i32 → f64_ |  793 MP/s |
| `numkong.sqeuclideans3d`, _f64 → f64_    | 1,261 MP/s |       – | –                                           |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `baseline_haversine`, `geo::Geodesic`, `ndarray_sqeuclideans3d`.

| NumKong                                                    |      Speed | Speedup | Alternative              |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong::HaversinesPackedMatrix::haversines`, _f64 → f64_ |  70.2 MP/s |   3.12× | `geo::Haversine`         |  22.5 MP/s |
| `numkong::VincentysPackedMatrix::vincentys`, _f64 → f64_   |  5.79 MP/s |   2.09× | `baseline_vincenty`      |  2.77 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _i32 → u64_     | 1,577 MP/s |   1.15× | `baseline_sqeuclidean3d` | 1,377 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _f64 → f64_     |   470 MP/s |   0.97× | `baseline_sqeuclidean3d` |   484 MP/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `sklearn.metrics.pairwise.haversine_distances`.

| NumKong                                  |      Speed | Speedup | Alternative                                 |     Speed |
| :--------------------------------------- | ---------: | ------: | :------------------------------------------ | --------: |
| `numkong.haversines_packed`, _f64 → f64_ |  69.2 MP/s |   2.12× | `numpy_haversines`                          | 32.6 MP/s |
| `numkong.vincentys_packed`, _f64 → f64_  |  5.84 MP/s |   4.97× | `pyproj.Geod.inv`                           | 1.17 MP/s |
| `numkong.sqeuclideans3d`, _i32 → u64_    | 1,372 MP/s |   1.44× | `scipy.spatial.distance.cdist`, _i32 → f64_ |  956 MP/s |
| `numkong.sqeuclideans3d`, _f64 → f64_    |   469 MP/s |       – | –                                           |         – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `geo::Haversine`, `geo::Geodesic`, `ndarray_sqeuclideans3d`.

| NumKong                                                    |      Speed | Speedup | Alternative              |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong::HaversinesPackedMatrix::haversines`, _f64 → f64_ |   247 MP/s |   2.85× | `baseline_haversine`     |  86.5 MP/s |
| `numkong::VincentysPackedMatrix::vincentys`, _f64 → f64_   |  14.8 MP/s |   2.58× | `baseline_vincenty`      |  5.72 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _i32 → u64_     | 4,946 MP/s |   2.07× | `baseline_sqeuclidean3d` | 2,387 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _f64 → f64_     | 1,044 MP/s |   1.06× | `baseline_sqeuclidean3d` |   985 MP/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `sklearn.metrics.pairwise.haversine_distances`.

| NumKong                                  |      Speed | Speedup | Alternative                                 |      Speed |
| :--------------------------------------- | ---------: | ------: | :------------------------------------------ | ---------: |
| `numkong.haversines_packed`, _f64 → f64_ |   246 MP/s |   2.29× | `numpy_haversines`                          |   107 MP/s |
| `numkong.vincentys_packed`, _f64 → f64_  |  15.0 MP/s |   5.57× | `pyproj.Geod.inv`                           |  2.69 MP/s |
| `numkong.sqeuclideans3d`, _i32 → u64_    | 5,388 MP/s |   3.83× | `scipy.spatial.distance.cdist`, _i32 → f64_ | 1,407 MP/s |
| `numkong.sqeuclideans3d`, _f64 → f64_    | 1,040 MP/s |       – | –                                           |          – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `baseline_haversine`, `geo::Geodesic`, `ndarray_sqeuclideans3d`.

| NumKong                                                    |      Speed | Speedup | Alternative              |      Speed |
| :--------------------------------------------------------- | ---------: | ------: | :----------------------- | ---------: |
| `numkong::HaversinesPackedMatrix::haversines`, _f64 → f64_ |   328 MP/s |   10.9× | `geo::Haversine`         |  30.0 MP/s |
| `numkong::VincentysPackedMatrix::vincentys`, _f64 → f64_   |  18.5 MP/s |   4.17× | `baseline_vincenty`      |  4.45 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _i32 → u64_     | 4,326 MP/s |   2.33× | `baseline_sqeuclidean3d` | 1,860 MP/s |
| `numkong::SqEuclideans3D::sqeuclideans3d`, _f64 → f64_     | 1,424 MP/s |   0.94× | `baseline_sqeuclidean3d` | 1,510 MP/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `sklearn.metrics.pairwise.haversine_distances`.

| NumKong                                  |      Speed | Speedup | Alternative                                 |      Speed |
| :--------------------------------------- | ---------: | ------: | :------------------------------------------ | ---------: |
| `numkong.haversines_packed`, _f64 → f64_ |   319 MP/s |   8.40× | `numpy_haversines`                          |  38.0 MP/s |
| `numkong.vincentys_packed`, _f64 → f64_  |  18.5 MP/s |   11.0× | `pyproj.Geod.inv`                           |  1.68 MP/s |
| `numkong.sqeuclideans3d`, _i32 → u64_    | 4,439 MP/s |   4.20× | `scipy.spatial.distance.cdist`, _i32 → f64_ | 1,057 MP/s |
| `numkong.sqeuclideans3d`, _f64 → f64_    | 1,470 MP/s |   1.38× | `scipy.spatial.distance.cdist`              | 1,062 MP/s |

> Measured December 11, 2026.

## Run It

### Rust

```bash
# Default 1024×128 coordinate pairs
cargo bench --bench bench_geospatial --features bench_geospatial

# Square 512×512 coordinate pairs
NUMWARS_DIMS_HEIGHT=512 NUMWARS_DIMS_WIDTH=512 \
cargo bench --bench bench_geospatial --features bench_geospatial

# Focus on one metric
NUMWARS_FILTER="geospatial/haversines" \
cargo bench --bench bench_geospatial --features bench_geospatial
```

### Python

```bash
# Run the Python suite
uv run --with numkong,numpy,scipy,scikit-learn,pyproj,tabulate python geospatial/bench.py
```
