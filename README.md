# CUDA Batch Edge Detection

## Project Description
This project performs edge detection on a large batch of images using
custom CUDA kernels on the GPU. All 155 images of the USC-SIPI Textures
dataset (130 images of size 512x512 and 25 images of size 1024x1024) are
processed in a single execution of the program.

Each image goes through two kernels:
1. Gaussian blur (5x5): smooths the image to reduce noise before edge
   detection. The filter weights are stored in constant memory.
2. Sobel operator: computes the horizontal and vertical gradients and
   outputs the gradient magnitude, or a binary edge map if a threshold
   greater than 0 is given.

Each CUDA thread computes one output pixel, using 16x16 thread blocks.
Image borders are handled by clamping to the nearest edge pixel. GPU
buffers are reused across images and only grow when a larger image is
loaded. Kernel time is measured using CUDA events.

## Code Organization
bin/ - Holds the compiled executable edge_detect.exe, built by make.

data/ - Holds get_data.sh, which downloads and converts the dataset.
input/ contains the source images and output/ contains the edge maps,
run_log.txt and timings.csv.

lib/ - Holds the header-only libraries stb_image.h and stb_image_write.h
used for reading and writing images. They are downloaded by get_data.sh.

src/ - Holds main.cu, which contains the CUDA kernels, command line
argument parsing and the batch processing loop.

README.md - Description of the project.

INSTALL - Instructions for installing and running the project.

Makefile - Builds the project using nvcc.

run.sh - Builds and runs the program on the full dataset and saves the
console output to data/output/run_log.txt.

## How to Run
    bash data/get_data.sh
    bash run.sh

Or run the executable directly:

    ./bin/edge_detect.exe --input data/input --output data/output --log data/output/timings.csv --threshold 0

Command line arguments:
--input DIR      Folder containing input images (default: data/input)
--output DIR     Folder for output edge maps (default: data/output)
--log FILE       CSV file for per-image timings (default: data/output/timings.csv)
--threshold N    0 gives the edge magnitude image, N > 0 gives binary edges (default: 0)
--help           Shows usage

## Proof of Execution
- data/output/run_log.txt: console output of a full run, including the
  GPU name, every image processed and a summary
- data/output/timings.csv: kernel time for each image
- data/output/*_edges.png: 155 edge maps produced in a single run

## Results
GPU:
Images processed: 155
Total megapixels:
Total kernel time (ms):
Kernel throughput (Mpix/s):
Wall time including disk I/O (s):

## Lessons Learned
- The kernels take only a small part of the total runtime. Most of the
  time is spent loading and saving PNG files on the CPU. Using CUDA
  streams with pinned memory would let file I/O overlap with GPU work.
- Blurring before applying Sobel reduces a lot of noisy edges in the
  texture images.
- The images come in different sizes, so GPU buffers are grown only when
  needed instead of being allocated and freed for every image.