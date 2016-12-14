# Tile 2D

This layer groups neighboring pixels into a single super pixel to reduce the size of the 
image without losing any information. This layer is also known as *block layer* in 
Alex Grave's RNNLIB and the seminal NIPS paper 
"Offline Handwriting Recognition with Multidimensional Recurrent Neural Networks" 
by A. Graves and J. Schmidhuber.

## Design

This layer has a fairly straightforward implementation. The only detail is that shared memory was used
in the GPU implementation.

![Tile 2D](images/tile2d_200x209.png)

## Performance

