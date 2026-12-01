# GPU-Accelerated Batch Image Processing Using CUDA

## 1. Project Overview

This project implements batch image processing using CUDA C++.
It processes 200 RGB images from the STL-10 dataset using an
NVIDIA Tesla T4 GPU.

The project performs grayscale conversion and Sobel edge detection
using parallel GPU kernels.

## 2. Objectives

- Process multiple images in one execution.
- Implement CUDA kernels for image processing.
- Compare CPU and GPU execution times.
- Understand CUDA memory allocation and data transfers.
- Evaluate GPU acceleration.

## 3. Technologies Used

- CUDA C++
- NVIDIA CUDA Toolkit 13.0
- NVIDIA Tesla T4 GPU
- Python
- NumPy
- Matplotlib
- Pandas

## 4. Dataset

STL-10 image dataset.

A batch of 200 RGB images was used for this project.
The images were converted into PPM format for CUDA processing.

Dataset information:
https://cs.stanford.edu/~acoates/stl10/

## 5. CUDA Kernels

### Grayscale Conversion

The first CUDA kernel converts RGB pixels into grayscale values.

Formula:

Gray = 0.299R + 0.587G + 0.114B

### Sobel Edge Detection

The second CUDA kernel applies the Sobel operator.
It calculates horizontal and vertical gradients to detect
edges in each grayscale image.

## 6. CPU and GPU Comparison

The project includes CPU implementations of grayscale conversion
and Sobel edge detection for performance comparison.

Measured execution results from the recorded run:

| Measurement | Result |
|---|---:|
| Number of images | 200 |
| CPU execution time | 22.6954 ms |
| GPU execution time | 14.1363 ms |
| Overall speedup | 1.60547x |

These measurements are from one execution on an NVIDIA Tesla T4.

## 7. Project Structure

- main.cu: CUDA kernels and CPU implementations
- data/input/: Input images
- output/grayscale/: Grayscale output images
- output/edges/: Edge-detected output images
- results/performance.csv: Per-image timing results
- screenshots/: Execution and performance evidence
- Makefile: Compilation instructions
- run.sh: Build and execution script

## 8. Build and Run

Requirements:
- NVIDIA GPU
- CUDA Toolkit
- C++17-compatible compiler

Compile:

make build

Run:

./image_processing

Or use:

./run.sh

## 9. Learning Outcomes

This project helped me understand CUDA kernel programming,
thread and block organization, GPU memory management,
host-to-device and device-to-host data transfers,
parallel image processing, and CPU-GPU performance comparison.

One important observation was that GPU performance depends
on image size, kernel launch overhead, and memory transfers.
