#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include "safe_parse.h"

#define TOLERANCE 1e-6

typedef struct {
    double *A;
    double *B;
    double *C;
    double *local_A;
    double *local_B;
    double *local_C;
    int N;
    int local_rows;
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

void cleanup(MatrixContext *ctx, int world_rank) {
    if (world_rank == 0) {
        if (ctx->A) free(ctx->A);
        if (ctx->B) free(ctx->B);
        if (ctx->C) free(ctx->C);
    }
    if (ctx->local_A) free(ctx->local_A);
    if (ctx->local_B) free(ctx->local_B);
    if (ctx->local_C) free(ctx->local_C);
}

int main(int argc, char **argv) {
    int N = 512;
    if (argc > 1) {
        N = safe_parse_int(argv[1], 1, INT_MAX);
        if (N == -1) return 1;
    }

    MPI_Init(NULL, NULL);

    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    if (N % world_size != 0) {
        if (world_rank == 0) {
            fprintf(stderr, "Error: N (%d) must be divisible by world_size (%d)\n", N, world_size);
        }
        MPI_Finalize();
        return 1;
    }

    if (world_rank == 0) {
        printf("MPI Matrix Multiplication (N=%d, ranks=%d)\n", N, world_size);
        printf("==========================================\n");
    }

    int local_rows = N / world_size;
    if (local_rows == 0) {
        if (world_rank == 0) {
            fprintf(stderr, "Error: world_size (%d) > N (%d), cannot distribute\n", world_size, N);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Check for overflow
    if (local_rows > 0 && N > (size_t)-1 / local_rows) {
        fprintf(stderr, "Error: matrix size overflow: local_rows=%d, N=%d\n", 
                local_rows, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int local_elems = local_rows * N;

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;
    double *local_A = (double *)malloc(local_elems * sizeof(double));
    double *local_B = (double *)malloc(N * N * sizeof(double));
    double *local_C = (double *)malloc(local_elems * sizeof(double));

    MatrixContext ctx = {.A=A, .B=B, .C=C, .local_A=local_A, .local_B=local_B, .local_C=local_C, .N=N, .local_rows=local_rows};

    if (!local_A || !local_B || !local_C) {
        fprintf(stderr, "Memory allocation failed on rank %d\n", world_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (world_rank == 0) {
        A = (double *)malloc(N * N * sizeof(double));
        B = (double *)malloc(N * N * sizeof(double));
        C = (double *)malloc(N * N * sizeof(double));
        ctx.A = A;
        ctx.B = B;
        ctx.C = C;

        if (!A || !B || !C) {
            fprintf(stderr, "Memory allocation failed on rank 0\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        init_matrices(A, B, C, N);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    double comm_time = 0.0;
    double comp_time = 0.0;
    double t0;

    t0 = MPI_Wtime();
    double *actual_B = (world_rank == 0) ? B : local_B;
    int bcast_err = MPI_Bcast(actual_B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (bcast_err != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d: MPI_Bcast failed with code %d\n", world_rank, bcast_err);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int scatter_err = MPI_Scatter(A, local_elems, MPI_DOUBLE, local_A, local_elems, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (scatter_err != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d: MPI_Scatter failed with code %d\n", world_rank, scatter_err);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    comm_time += MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < N; j++) {
            local_C[i * N + j] = 0.0;
        }
    }

    for (int i = 0; i < local_rows; i++) {
        for (int k = 0; k < N; k++) {
            double aik = local_A[i * N + k];
            for (int j = 0; j < N; j++) {
                local_C[i * N + j] += aik * actual_B[k * N + j];
            }
        }
    }
    comp_time += MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    int gather_err = MPI_Gather(local_C, local_elems, MPI_DOUBLE, C, local_elems, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (gather_err != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d: MPI_Gather failed with code %d\n", world_rank, gather_err);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    comm_time += MPI_Wtime() - t0;

    double end_time = MPI_Wtime();

    double max_times[2];
    double local_times[] = {comm_time, comp_time};
    int reduce_err = MPI_Reduce(local_times, max_times, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (reduce_err != MPI_SUCCESS && world_rank == 0) {
        fprintf(stderr, "MPI_Reduce failed with code %d\n", reduce_err);
    }

    if (world_rank == 0) {
        printf("Total time: %.6f seconds\n", end_time - start_time);
        printf("Computation time: %.6f seconds\n", max_times[1]);
        printf("Communication time: %.6f seconds\n", max_times[0]);

        double checksum = 0.0;
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                checksum += C[i * N + j];
            }
        }
        printf("Checksum: %.6f (expected: %.1f)\n", checksum, (double)N * N * N * 2.0);
    }

    cleanup(&ctx, world_rank);

    MPI_Finalize();
    return 0;
}
