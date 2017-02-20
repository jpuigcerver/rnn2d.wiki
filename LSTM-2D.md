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

All experiments where performed on a . The operating system was Ubuntu 16.04.1 with
GCC 5.4.0.

For the CPU benchmarks the ATLAS and MKL BLAS implementation were used and are 
shown in two different tables. For the GPU benchmark, CUDA 7.5 and 8.0 were used. 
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

### CPU (ATLAS, Intel(R) Core(TM) i7-3820, 4 cores @ 3.60GHz)
pending

### CPU (MKL, Intel(R) Core(TM) i7-3820, 4 cores @ 3.60GHz)
pending

### GPU (NVIDIA GTX 780, Kepler, 2304 cores @ 1.03 GHz, CUDA 7.5)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  32.32 +/- 0.04 |      990.247 +/- 1.225 |
| Forward Training (float)    |  32.30 +/- 0.03 |      990.778 +/- 0.875 |
| Backward (float)            |  41.50 +/- 0.25 |      771.087 +/- 4.523 |
| Forward Inference (double)  |  64.47 +/- 0.08 |      496.318 +/- 0.631 |
| Forward Training (double)   |  64.48 +/- 0.05 |      496.290 +/- 0.393 |
| Backward (double)           | 117.04 +/- 0.04 |      273.407 +/- 0.103 |

### GPU (NVIDIA GTX 660 Ti, Kepler, 1344 cores @ 0.98 GHz, CUDA 7.5)
|      Algorithm              |  Duration (ms)  | Throughput (M items/s) |
|-----------------------------|-----------------|------------------------|
| Forward Inference (float)   |  51.03 +/- 0.14 |      627.133 +/- 1.703 |
| Forward Training (float)    |  51.16 +/- 0.07 |      625.466 +/- 0.898 |
| Backward (float)            | 107.32 +/- 0.50 |      298.184 +/- 1.378 |
| Forward Inference (double)  | 102.50 +/- 0.68 |      312.195 +/- 2.023 |
| Forward Training (double)   | 102.50 +/- 0.22 |      312.963 +/- 0.765 |
| Backward (double)           | 239.06 +/- 1.14 |      133.864 +/- 0.651 |

### GPU (NVIDIA Titan X, Maxwell, 3072 cores @ 1.08 GHz, CUDA 7.5)
|      Algorithm                  |  Duration (ms)  | Throughput (M items/s) |
|---------------------------------|-----------------|------------------------|
| BM_lstm_gpu_float_fw_inference  |  20.77 +/- 0.04 |     1504.740 +/- 2.897 |
| BM_lstm_gpu_float_fw_training   |  20.80 +/- 0.04 |     1502.460 +/- 2.832 |
| BM_lstm_gpu_float_bw            |  27.48 +/- 0.14 |     1137.320 +/- 6.021 |
| BM_lstm_gpu_double_fw_inference |  56.48 +/- 0.18 |      566.606 +/- 1.767 |
| BM_lstm_gpu_double_fw_training  |  56.68 +/- 0.08 |      564.669 +/- 0.838 |
| BM_lstm_gpu_double_bw           | 261.64 +/- 0.20 |      248.582 +/- 0.398 |

### GPU (NVIDIA Titan X, Maxwell, 3072 cores @ 1.08 GHz, CUDA 8.0)
|      Algorithm                  |  Duration (ms)  | Throughput (M items/s) |
|---------------------------------|-----------------|------------------------|
| BM_lstm_gpu_float_fw_inference  |  39.06 +/- 0.12 |      819.287 +/- 2.469 |
| BM_lstm_gpu_float_fw_training   |  39.08 +/- 0.05 |      818.828 +/- 1.183 |
| BM_lstm_gpu_float_bw            |  94.02 +/- 0.56 |      340.360 +/- 2.000 |
| BM_lstm_gpu_double_fw_inference | 165.65 +/- 0.40 |      193.176 +/- 0.473 |
| BM_lstm_gpu_double_fw_training  | 167.13 +/- 0.92 |      191.479 +/- 1.077 |
| BM_lstm_gpu_double_bw           | 657.35 +/- 0.96 |       48.680 +/- 0.072 |

### GPU (NVIDIA GTX 1060, Pascal, 1280 cores @ 1.55 GHz, CUDA 8.0)
Pending

