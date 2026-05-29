#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include "safe_parse.h"

typedef struct {
    double *A;
    double *B;
    double *C;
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

void matrix_multiply_seq(double *A, double *B, double *C, int N) {
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < N; k++) {
            double aik = A[i * N + k];
            for (int j = 0; j < N; j++) {
                C[i * N + j] += aik * B[k * N + j];
            }
        }
    }
}

void cleanup(MatrixContext *ctx) {
    if (ctx->A) free(ctx->A);
    if (ctx->B) free(ctx->B);
    if (ctx->C) free(ctx->C);
}

int main(int argc, char **argv) {
    int N = 512;
    if (argc > 1) {
        int parsed = safe_parse_int(argv[1], 1, 10000);
        if (parsed == -1) return 1;
        N = parsed;
    }

    printf("Sequential Matrix Multiplication (N=%d)\n", N);
    printf("========================================\n");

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
        fprintf(stderr, "Memory allocation failed\n");
        cleanup(&ctx);
        return 1;
    }

    init_matrices(ctx.A, ctx.B, ctx.C, N);

    struct timeval start, stop;
    gettimeofday(&start, 0);

    matrix_multiply_seq(ctx.A, ctx.B, ctx.C, N);

    gettimeofday(&stop, 0);

    double elapsed = (stop.tv_sec + stop.tv_usec * 1e-6) - (start.tv_sec + start.tv_usec * 1e-6);

    printf("Computation time: %.6f seconds\n", elapsed);
    printf("Communication time: 0.000000 seconds\n");

    double checksum = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            checksum += ctx.C[i * N + j];
        }
    }
    printf("Checksum: %.6f (expected: %.1f)\n", checksum, (double)N * N * N * 2.0);

    cleanup(&ctx);

    return 0;
}
