# LSTM-2D

This page explains some of the details of the LSTM-2D implementation.

## Design

The first obvious observation is that all elements in the batch can be 
processed concurrently, since they are independent. The second observation is 
that processing the input image in the 4 possible directions (top-left origin,
top-right origin, bottom-left origin and bottom-right origin) can also
be done in parallel. Most of the parallel implementations of the LSTM-2D 
exploit these two aspects.

However, notice that all elements on the same diagonal are independent from 
each other. Thus, in order to further exploit parallelism the image is processed 
diagonal-wise in the four possible directions.

I got this idea from the paper "Parallel Multi-Dimensional LSTM, With 
Application to Fast Biomedical Volumetric Image Segmentation" 
(Marijn F. Stollenga, Wonmin Byeon, Marcus Liwicki, Juergen Schmidhuber), where
they change the recurrent topology from the traditional LSTM-2D so that they can 
process all elements in each row/column (depending on the direction) in parallel.

The funny thing is that, people from Aachen developed the same idea independently
and published it (winning the Best Student Paper Award at ICFHR-2016):
"Handwriting Recognition with Large Multidimensional Long Short-Term Memory 
Recurrent Neural Networks" (Paul Voigtlaender, Patrick Doetsch and Hermann Ney).
Their implementation is also publicly available and, in fact, is very similar to
this. However, it is embedded in their own Deep Learning toolkit and it's not easy
to use it out-of-the-box.

## Performance

All experiments where performed on a Intel(R) Core(TM) i5-4460  CPU @ 3.20GHz,
and using a NVIDIA Titan X (kindly provided by NVIDIA).

Parameters of the input/output:

- Height (H) = 32
- Width (W) = 256
- Batch (N) = 16
- Input dim. (K) = 16
- Output dim. (D) = 16

The throughput is measured terms of processed input elements per second.
That is: `H * W * N * K / duration`.

### CPU
|      Algorithm        | Duration |    Throughput    |
|-----------------------|----------|------------------|
| BM_lstm_cpu_float_fw  | 806 ms   | 2.48094M items/s |
| BM_lstm_cpu_float_bw  | 2170 ms  | 943.899k items/s |
| BM_lstm_cpu_double_fw | 830 ms   | 2.40985M items/s |
| BM_lstm_cpu_double_bw | 2297 ms  | 891.424k items/s |

### GPU
|      Algorithm        | Duration |    Throughput    |
|-----------------------|----------|------------------|
| BM_lstm_gpu_float_fw  | 38 ms    | 52.8798M items/s |
| BM_lstm_gpu_float_bw  | 387 ms   | 5.16576M items/s |
| BM_lstm_gpu_double_fw | 168 ms   | 11.9179M items/s |
| BM_lstm_gpu_double_bw | 1201 ms  | 1.66474M items/s |
