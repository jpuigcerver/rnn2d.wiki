# LSTM 2D

This page explains some of the details of the LSTM 2D implementation.

## Equations

The LSTM 2D implements the following equations, for each coordinate _(i,j)_ in
the input image **x**.

![LSTM 2D equations](https://lh3.googleusercontent.com/qmmqVuizROSGcaOcbZSLJb2D6pT7mnVYD-EnKCJHgz_IKjoUy5qukfkJkFeuzxCzEHZs7FZmZBzXJXk)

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

![LSTM 2D Dependencies diagram](https://lh5.googleusercontent.com/jb7g-8JWaVRD5y1M5SX18bsTEyamppQgAmUbS1Qtm2wtR8pdh4yAO-2lu4eCO5SI8qnKMvN--XS4hZY)
![LSTM 2D Processing order](https://lh6.googleusercontent.com/I3wj9jkLkbH-MZUGNcgx0k3o8WS9vMTZgLj1c6KmRWmFMKjdX3wL0tFq2KjcJiF0sdVnCaTWOrMCZ8g)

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

All experiments where performed on a Intel(R) Core(TM) i5-4460  CPU @ 3.20GHz 
(4 cores), and using a NVIDIA Titan X (kindly provided by NVIDIA). 
ATLAS BLAS implementation was used for the CPU benchmark and 
CUDA 8.0 for the GPU benchmark.

Parameters of the input/output:

- Height (H) = 32
- Width (W) = 256
- Batch (N) = 16
- Input dim. (K) = 16
- Output dim. (D) = 16

The throughput is measured terms of the size parameters over 
the duration (in seconds) to process it.
That is: `H * W * N * K * D / duration`.

### CPU
|      Algorithm                  | Duration |    Throughput    |
|---------------------------------|----------|------------------|
| BM_lstm_cpu_float_fw_inference  | 811 ms   | 39.4657M items/s |
| BM_lstm_cpu_float_fw_training   | 812 ms   | 39.4275M items/s |
| BM_lstm_cpu_float_bw            | 1366 ms  | 23.4206M items/s |
| BM_lstm_cpu_double_fw_inference | 819 ms   | 39.0957M items/s |
| BM_lstm_cpu_double_fw_training  | 825 ms   | 38.7963M items/s |
| BM_lstm_cpu_double_bw           | 1491 ms  | 21.4661M items/s |

It is worth mentioning that, in terms of speed, the BLAS implementation
plays a decisive role: From the fastest to the slowest, in my machine
I got the following results: ATLAS > MKL > OPENBLAS ~= GENERIC.

### GPU
|      Algorithm                  | Duration |    Throughput    |
|---------------------------------|----------|------------------|
| BM_lstm_gpu_float_fw_inference  | 39 ms    | 810.148M items/s |
| BM_lstm_gpu_float_fw_training   | 40 ms    | 809.749M items/s |
| BM_lstm_gpu_float_bw            | 95 ms    | 335.517M items/s |
| BM_lstm_gpu_double_fw_inference | 168 ms   | 189.929M items/s |
| BM_lstm_gpu_double_fw_training  | 169 ms   | 189.847M items/s |
| BM_lstm_gpu_double_bw           | 649 ms   | 49.3099M items/s |

These times were taken using the benchmarks in `bench/lstm_{cpu,gpu}_benchmark`.
