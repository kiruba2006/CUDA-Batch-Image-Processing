#!/bin/bash
set -e

echo "=================================="
echo "CUDA Batch Image Processing"
echo "=================================="

make clean
make build
./image_processing

echo "=================================="
echo "Execution completed successfully"
echo "=================================="
