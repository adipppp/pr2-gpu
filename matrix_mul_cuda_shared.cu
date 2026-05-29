#include <stdio.h>
#include <stdlib.h>
#include "cuda_check.h"
#include "safe_parse.h"
#include <cuda.h>
#include <omp.h>

#define TOLERANCE 1e-6

typedef struct {
    double *A;
    double *B;
    double *C;
    double *A_d;
    double *B_d;
    double *C_d;
    int N;
} MatrixContext;

void init_matrices(double *A, double *B, double *C, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i * N + j] = 1.0;
            B[i * N + j] = 2.0;
        }
    }
    for (int i = 0; i < N * N; i++) {
        C[i] = 0.0;
    }
}

template <int BLOCK_SIZE>
__global__ void matrix_mul_tiled(double *A, double *B, double *C, int N) {
    __shared__ double As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ double Bs[BLOCK_SIZE][BLOCK_SIZE];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * BLOCK_SIZE + ty;
    int col = bx * BLOCK_SIZE + tx;

    double sum = 0.0;

    for (int m = 0; m < (N + BLOCK_SIZE - 1) / BLOCK_SIZE; m++) {
        if (row < N && (m * BLOCK_SIZE + tx) < N) {
            As[ty][tx] = A[row * N + m * BLOCK_SIZE + tx];
        } else {
            As[ty][tx] = 0.0;
        }

        if (col < N && (m * BLOCK_SIZE + ty) < N) {
            Bs[ty][tx] = B[(m * BLOCK_SIZE + ty) * N + col];
        } else {
            Bs[ty][tx] = 0.0;
        }

        __syncthreads();

        for (int k = 0; k < BLOCK_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

int verify_result(double *C_seq, double *C_cuda, int N, double tolerance) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            double diff = fabs(C_seq[i * N + j] - C_cuda[i * N + j]);
            if (diff > tolerance) {
                printf("Verification FAILED at [%d,%d]: expected %f, got %f (diff: %e)\n",
                       i, j, C_seq[i * N + j], C_cuda[i * N + j], diff);
                return 0;
            }
        }
    }
    printf("Verification PASSED\n");
    return 1;
}

void cleanup(MatrixContext *ctx) {
    if (ctx->A) free(ctx->A);
    if (ctx->B) free(ctx->B);
    if (ctx->C) free(ctx->C);
    if (ctx->A_d) cudaFree(ctx->A_d);
    if (ctx->B_d) cudaFree(ctx->B_d);
    if (ctx->C_d) cudaFree(ctx->C_d);
}

int main(int argc, char **argv) {
    int N = 512;
    int blockSize = 16;
    int doVerify = 1;

    if (argc > 1) {
        N = safe_parse_int(argv[1], 1, 100000);
        if (N == -1) return 1;
    }
    if (argc > 2) {
        blockSize = safe_parse_int(argv[2], 1, 1024);
        if (blockSize == -1) return 1;
    }
    if (argc > 3) {
        doVerify = safe_parse_int(argv[3], 0, 1);
        if (doVerify == -1) return 1;
    }

    printf("CUDA Matrix Multiplication with Shared Memory (N=%d, blockSize=%d)\n", N, blockSize);
    printf("======================================================================\n");

    // Validate shared memory footprint
    size_t shared_mem_size = 2 * blockSize * blockSize * sizeof(double);
    size_t max_shared_mem = 96 * 1024;  // 96KB default for most NVIDIA GPUs
    if (shared_mem_size > max_shared_mem) {
        fprintf(stderr, "Error: shared memory size %zu bytes exceeds device limit %zu bytes\n",
                shared_mem_size, max_shared_mem);
        fprintf(stderr, "For blockSize=%d: 2*%d*%d*8 = %zu bytes\n",
                blockSize, blockSize, blockSize, shared_mem_size);
        return 1;
    }

    // Query device properties for robust check
    int device;
    CHECK_CUDA(cudaGetDevice(&device));
    struct cudaDeviceProp props;
    CHECK_CUDA(cudaGetDeviceProperties(&props, device));
    if (shared_mem_size > (size_t)props.sharedMemPerBlock) {
        fprintf(stderr, "Error: shared memory size %zu exceeds device limit %zu\n",
                shared_mem_size, (size_t)props.sharedMemPerBlock);
        return 1;
    }

    MatrixContext ctx = {0};
    ctx.N = N;

    // Check for overflow before multiplication
    if (N > 0 && N > (size_t)-1 / (N * sizeof(double))) {
        fprintf(stderr, "Error: matrix size N=%d too large, would overflow\n", N);
        cleanup(&ctx);
        return 1;
    }
    size_t size = (size_t)N * N * sizeof(double);

    ctx.A = (double *)malloc(size);
    ctx.B = (double *)malloc(size);
    ctx.C = (double *)malloc(size);

    if (!ctx.A || !ctx.B || !ctx.C) {
        fprintf(stderr, "Host memory allocation failed\n");
        cleanup(&ctx);
        return 1;
    }

    CHECK_CUDA(cudaMalloc((void **)&ctx.A_d, size));
    CHECK_CUDA(cudaMalloc((void **)&ctx.B_d, size));
    CHECK_CUDA(cudaMalloc((void **)&ctx.C_d, size));

    init_matrices(ctx.A, ctx.B, ctx.C, N);

    cudaEvent_t start, stop, startMem, stopMem;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventCreate(&startMem));
    CHECK_CUDA(cudaEventCreate(&stopMem));

    float memTime = 0.0f;

    CHECK_CUDA(cudaEventRecord(startMem));
    CHECK_CUDA(cudaMemcpy(ctx.A_d, ctx.A, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ctx.B_d, ctx.B, size, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventRecord(stopMem));
    CHECK_CUDA(cudaEventSynchronize(stopMem));
    CHECK_CUDA(cudaEventElapsedTime(&memTime, startMem, stopMem));

    dim3 dimBlock(blockSize, blockSize);
    int gridSize = (N + blockSize - 1) / blockSize;
    dim3 dimGrid(gridSize, gridSize);

    printf("Grid: %dx%d, Block: %dx%d\n", gridSize, gridSize, blockSize, blockSize);

    CHECK_CUDA(cudaEventRecord(start));
    if (blockSize == 8) {
        matrix_mul_tiled<8><<<dimGrid, dimBlock>>>(ctx.A_d, ctx.B_d, ctx.C_d, N);
        CHECK_CUDA(cudaGetLastError());
    } else if (blockSize == 16) {
        matrix_mul_tiled<16><<<dimGrid, dimBlock>>>(ctx.A_d, ctx.B_d, ctx.C_d, N);
        CHECK_CUDA(cudaGetLastError());
    } else if (blockSize == 32) {
        matrix_mul_tiled<32><<<dimGrid, dimBlock>>>(ctx.A_d, ctx.B_d, ctx.C_d, N);
        CHECK_CUDA(cudaGetLastError());
    } else {
        fprintf(stderr, "Error: Unsupported blockSize %d. Please use 8, 16, or 32.\n", blockSize);
        cleanup(&ctx);
        return 1;
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float kernelTime = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&kernelTime, start, stop));

    CHECK_CUDA(cudaEventRecord(startMem));
    CHECK_CUDA(cudaMemcpy(ctx.C, ctx.C_d, size, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(stopMem));
    CHECK_CUDA(cudaEventSynchronize(stopMem));
    float memTimeOut = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&memTimeOut, startMem, stopMem));

    float totalKernel = kernelTime / 1000.0f;
    float totalMem = (memTime + memTimeOut) / 1000.0f;

    printf("Computation time: %.6f seconds\n", totalKernel);
    printf("Communication time: %.6f seconds\n", totalMem);

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            checksum += ctx.C[i * N + j];
        }
    }
    printf("Checksum: %.6f (expected: %.1f)\n", checksum, (double)N * N * N * 2.0);

    if (doVerify) {
        double *C_seq = (double *)malloc(N * N * sizeof(double));
        if (!C_seq) {
            fprintf(stderr, "Host memory allocation failed for verification\n");
            cleanup(&ctx);
            return 1;
        }
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                C_seq[i * N + j] = 0.0;
            }
            for (int k = 0; k < N; k++) {
                double aik = ctx.A[i * N + k];
                for (int j = 0; j < N; j++) {
                    C_seq[i * N + j] += aik * ctx.B[k * N + j];
                }
            }
        }
        verify_result(C_seq, ctx.C, N, TOLERANCE);
        free(C_seq);
    } else {
        printf("Verification SKIPPED by user.\n");
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaEventDestroy(startMem));
    CHECK_CUDA(cudaEventDestroy(stopMem));

    cleanup(&ctx);

    return 0;
}