# LSTM 2D

This page explains some of the details of the LSTM 2D implementation.

## Equations

The LSTM 2D implements the following equations, for each coordinate _(i,j)_ in
the input image **x**.

[[images/lstm2d_equation_500x220.png]]

Vector **a** is the pre-cell activation input. Vectors **f, g, k, o** are the forget 
gates for the y-coordinate and x-coordinate, the input gate and the output gate, 
respectively. Finally, **c** and **y** are the cell state and layer output vectors.

Matrices named **W**, **U**, **V** are the input weights, recurrent weights for the 
y-coordinate and x-coordinate, respectively. And vectors named **b** are the biases
for each of the gates.

## Design

The first obvious observation is that all elements in the batch can be 
processed concurrently, since they are independent. The second observation is 
that processing the input image in the 4 possible directions (top-left origin,
top-right origin, bottom-left origin and bottom-right origin) can also
be done in parallel. Most of the parallel implementations of the LSTM 2D 
exploit these two aspects.

However, notice that all elements on the same diagonal are independent from 
each other. Thus, in order to further exploit parallelism the image is processed 
diagonal-wise in the four possible directions.

I got this idea from the paper "Parallel Multi-Dimensional LSTM, With 
Application to Fast Biomedical Volumetric Image Segmentation" 
(Marijn F. Stollenga, Wonmin Byeon, Marcus Liwicki, Juergen Schmidhuber), where
they change the recurrent topology from the traditional LSTM 2D so that they can 
process all elements in each row/column (depending on the direction) in parallel.
Using a similar idea, one can easily notice that in the regular LSTM 2D topology
the elements in any diagonal are independent. This is shown in the two images
bellow: the first image shows the dependencies of each output coordinate, and
the second image shows the order in which coordinates are processed (all elements
processed concurrently are labeled with the same number and color).

[[images/lstm2d_dependency_200x209.png]]
[[images/lstm2d_order_200x209.png]]

Using this idea, and assuming that the number of cores is not the bottleneck, one 
can reduce the time needed to process an image from _O(W * H)_ to _O(W + H)_, 
since there are _W + H - 1_ diagonals in a image with _H_ rows and _W_ columns.

The funny thing is that, people from Aachen developed the same idea independently
and published it (winning the Best Student Paper Award at ICFHR-2016):
"Handwriting Recognition with Large Multidimensional Long Short-Term Memory 
Recurrent Neural Networks" (Paul Voigtlaender, Patrick Doetsch and Hermann Ney).
Their implementation is also publicly available and, in fact, is very similar to
this. However, it is embedded in their own Deep Learning toolkit and it's not easy
to use it out-of-the-box.

## Performance

Benchmarks can be run again using the `bench/lstm_{cpu,gpu}_benchmark` binaries
(you will need the Google Benchmark library).

Parameters of the input/output:
- Height (H) = 32
- Width (W) = 256
- Batch (N) = 16
- Input dim. (K) = 16
- Output dim. (D) = 16

The throughput is measured terms of the size parameters over the duration (in seconds) to process it.
That is: `H * W * N * K * D / duration`. 

The table shows the mean and standard deviation over 50 repetitions. More specifically, 
all benchmarks were run with options:
- `--benchmark_filter="BM_(fw|bw_ALL)"`
- `--benchmark_min_time=1`
- `--benchmark_repetitions=50`
- `--benchmark_report_aggregates_only=true`

### CPU (ATLAS, Intel(R) Core(TM) i7-3820, 4 cores @ 3.60GHz, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)    | Throughput (M items/s) |
|-----------------------------|-------------------|------------------------|
| Forward Inference (float)   | 1103.70 +/- 28.06 |       29.010 +/- 0.666 |
| Forward Training (float)    | 1106.51 +/- 34.41 |       28.945 +/- 0.818 |
| Backward (float)            | 935.52 +/- 113.30 |       34.683 +/- 3.967 |
| Forward Inference (double)  | 1110.14 +/- 27.52 |       28.841 +/- 0.669 |
| Forward Training (double)   | 1116.45 +/- 41.64 |       28.698 +/- 0.987 |
| Backward (double)           | 1040.95 +/- 95.25 |       30.997 +/- 2.806 |

### CPU (OpenBLAS, Intel(R) Core(TM) i7-3820, 4 cores @ 3.60GHz, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)    | Throughput (M items/s) |
|-----------------------------|-------------------|------------------------|
| Forward Inference (float)   |  920.68 +/- 40.30 |       34.816 +/- 1.352 |
| Forward Training (float)    |  911.67 +/- 20.58 |       35.117 +/- 0.734 |
| Backward (float)            |  422.96 +/- 28.68 |       75.973 +/- 4.660 |
| Forward Inference (double)  |  487.31 +/- 60.76 |       66.583 +/- 7.365 |
| Forward Training (double)   |  481.00 +/- 55.17 |       67.282 +/- 6.594 |
| Backward (double)           |  564.12 +/- 38.41 |       56.969 +/- 3.579 |

### CPU (MKL, Intel(R) Core(TM) i7-3820, 4 cores @ 3.60GHz, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)   | Throughput (M items/s) |
|-----------------------------|------------------|------------------------|
| Forward Inference (float)   | 466.47 +/- 50.95 |       69.409 +/- 7.418 |
| Forward Training (float)    | 457.35 +/- 49.39 |       70.745 +/- 7.209 |
| Backward (float)            | 393.45 +/- 42.93 |       82.271 +/- 8.659 |
| Forward Inference (double)  | 531.69 +/- 63.26 |       61.043 +/- 7.237 |
| Forward Training (double)   | 524.35 +/- 59.41 |       61.818 +/- 7.005 |
| Backward (double)           | 521.32 +/- 52.75 |       61.980 +/- 5.915 |

### GPU (NVIDIA GTX 780, Kepler, 2304 cores @ 1.03 GHz, CUDA 7.5, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  32.32 +/- 0.04 |      990.247 +/- 1.225 |
| Forward Training (float)    |  32.30 +/- 0.03 |      990.778 +/- 0.875 |
| Backward (float)            |  41.50 +/- 0.25 |      771.087 +/- 4.523 |
| Forward Inference (double)  |  64.47 +/- 0.08 |      496.318 +/- 0.631 |
| Forward Training (double)   |  64.48 +/- 0.05 |      496.290 +/- 0.393 |
| Backward (double)           | 117.04 +/- 0.04 |      273.407 +/- 0.103 |

### GPU (NVIDIA GTX 660 Ti, Kepler, 1344 cores @ 0.98 GHz, CUDA 7.5, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  51.03 +/- 0.14 |      627.133 +/- 1.703 |
| Forward Training (float)    |  51.16 +/- 0.07 |      625.466 +/- 0.898 |
| Backward (float)            | 107.32 +/- 0.50 |      298.184 +/- 1.378 |
| Forward Inference (double)  | 102.50 +/- 0.68 |      312.195 +/- 2.023 |
| Forward Training (double)   | 102.50 +/- 0.22 |      312.963 +/- 0.765 |
| Backward (double)           | 239.06 +/- 1.14 |      133.864 +/- 0.651 |

### GPU (NVIDIA Titan X, Maxwell, 3072 cores @ 1.08 GHz, CUDA 7.5, Ubuntu 14.04.5, GCC 4.8.5)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  22.83 +/- 0.02 |     1369.140 +/- 0.929 |
| Forward Training (float)    |  22.89 +/- 0.01 |     1365.220 +/- 0.601 |
| Backward (float)            |  25.43 +/- 0.05 |     1229.080 +/- 2.215 |
| Forward Inference (double)  |  61.85 +/- 0.07 |      517.358 +/- 0.604 |
| Forward Training (double)   |  61.72 +/- 0.03 |      518.493 +/- 0.236 |
| Backward (double)           | 109.81 +/- 0.05 |      291.413 +/- 0.143 |

### GPU (NVIDIA Titan X, Maxwell, 3072 cores @ 1.08 GHz, CUDA 8.0, Ubuntu 14.04.5, GCC 4.8.5)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  32.03 +/- 0.19 |      999.193 +/- 5.908 |
| Forward Training (float)    |  32.47 +/- 0.11 |      985.505 +/- 3.297 |
| Backward (float)            |  84.70 +/- 0.25 |      377.795 +/- 1.134 |
| Forward Inference (double)  | 165.01 +/- 0.10 |      193.923 +/- 0.114 |
| Forward Training (double)   | 165.36 +/- 1.45 |      193.531 +/- 1.638 |
| Backward (double)           | 663.10 +/- 3.13 |       50.546 +/- 0.257 |

### GPU (NVIDIA GTX 1060, Pascal, 1280 cores @ 1.55 GHz, CUDA 8.0, Ubuntu 16.04.1, GCC 5.4.0)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  37.23 +/- 0.12 |      859.683 +/- 2.651 |
| Forward Training (float)    |  37.09 +/- 0.03 |      862.661 +/- 0.723 |
| Backward (float)            | 103.05 +/- 1.45 |      310.601 +/- 4.263 |
| Forward Inference (double)  | 213.05 +/- 0.09 |      150.201 +/- 0.066 |
| Forward Training (double)   | 213.01 +/- 0.10 |      150.228 +/- 0.074 |
| Backward (double)           | 840.80 +/- 2.83 |       38.058 +/- 0.130 |
