#ifndef CUDA_CHECK_H
#define CUDA_CHECK_H

#include <stdio.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

/**
 * CHECK_CUDA(call): Wrap CUDA API calls, check for errors.
 * Usage: CHECK_CUDA(cudaMalloc(&ptr, size));
 */
#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

/**
 * CHECK_CUBLAS(call): Wrap cuBLAS API calls, check for errors.
 * Usage: CHECK_CUBLAS(cublasDgemm(...));
 */
#define CHECK_CUBLAS(call) do { \
    cublasStatus_t stat = (call); \
    if (stat != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[CUBLAS ERROR] %s:%d: status=%d\n", \
                __FILE__, __LINE__, stat); \
        exit(1); \
    } \
} while (0)

#endif
