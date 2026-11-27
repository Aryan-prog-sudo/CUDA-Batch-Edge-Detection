# CUDA Batch Edge Detection

## Project Description
This project performs edge detection on a large batch of images using
custom CUDA kernels on the GPU. All images from three volumes of the
USC-SIPI Image Database (Textures, Miscellaneous and Aerials) are
processed in a single execution of the program. The images range from
small 256x256 and 512x512 images to large aerial photographs.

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

data/ - Holds get_data.sh, which downloads the three SIPI volumes and
converts them to PNG.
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
- data/output/*_edges.png: one edge map for every input image, all
  produced in a single run
- run_summary_screenshot.png: screenshot of the summary printed at the
  end of the run on the RTX 5070

## Results
GPU: NVIDIA GeForce RTX 5070
Images processed:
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
- The first kernel launch took about 225 ms because of one-time CUDA
  initialisation, while later images took under 0.1 ms each. A warm-up
  launch was added before the main loop so this start-up cost is not
  counted in the per-image timings.