#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="/tmp/pr2_gpu_package_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$OUTPUT_DIR"

cp "$SCRIPT_DIR/matrix_mul_cuda.cu" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/matrix_mul_cuda_shared.cu" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/matrix_mul_cublas.cu" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/safe_parse.h" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/cuda_check.h" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/Makefile.gpu" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/Makefile.gpu" "$OUTPUT_DIR/Makefile"

ARCHIVE_NAME="pr2_gpu_matrix_mul_$(date +%Y%m%d).tar.gz"
cd "$OUTPUT_DIR"
tar -czf "$SCRIPT_DIR/$ARCHIVE_NAME" .

echo "GPU Package created: $SCRIPT_DIR/$ARCHIVE_NAME"
echo ""
echo "Contents:"
tar -tzf "$SCRIPT_DIR/$ARCHIVE_NAME"

rm -rf "$OUTPUT_DIR"
