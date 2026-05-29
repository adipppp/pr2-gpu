#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="/tmp/pr2_cpu_package_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$OUTPUT_DIR"

cp "$SCRIPT_DIR/matrix_mul_seq.c" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/matrix_mul_mpi.c" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/safe_parse.h" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/Makefile.cpu" "$OUTPUT_DIR/"
cp "$SCRIPT_DIR/Makefile.cpu" "$OUTPUT_DIR/Makefile"

ARCHIVE_NAME="pr2_cpu_matrix_mul_$(date +%Y%m%d).tar.gz"
cd "$OUTPUT_DIR"
tar -czf "$SCRIPT_DIR/$ARCHIVE_NAME" .

echo "CPU Package created: $SCRIPT_DIR/$ARCHIVE_NAME"
echo ""
echo "Contents:"
tar -tzf "$SCRIPT_DIR/$ARCHIVE_NAME"

rm -rf "$OUTPUT_DIR"
