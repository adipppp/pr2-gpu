#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <omp.h>
#include "cuda_check.h"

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
    if (ctx->A_d) CHECK_CUDA(cudaFree(ctx->A_d));
    if (ctx->B_d) CHECK_CUDA(cudaFree(ctx->B_d));
    if (ctx->C_d) CHECK_CUDA(cudaFree(ctx->C_d));
}

int main(int argc, char **argv) {
    int N = 512;
    int doVerify = 1;

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) doVerify = atoi(argv[2]);

    printf("cuBLAS Matrix Multiplication (N=%d)\n", N);
    printf("====================================\n");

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

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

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

    double alpha = 1.0;
    double beta = 0.0;

    CHECK_CUDA(cudaEventRecord(start));
    CHECK_CUBLAS(cublasDgemm(handle,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            N, N, N,
                            &alpha,
                            ctx.A_d, N,
                            ctx.B_d, N,
                            &beta,
                            ctx.C_d, N));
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
            CHECK_CUBLAS(cublasDestroy(handle));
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

    CHECK_CUBLAS(cublasDestroy(handle));
    cleanup(&ctx);

    return 0;
}