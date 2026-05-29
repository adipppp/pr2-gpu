.PHONY: all clean seq cuda cuda_shared cublas mpi run

CC = gcc
NVCC = nvcc
MPICC = mpicc

CFLAGS = -O3 -lm
NVCCFLAGS = -O3 -allow-unsupported-compiler -Xcompiler -fopenmp
MPICFLAGS = -O3 -lm

all: seq cuda cuda_shared cublas mpi

seq: matrix_mul_seq
matrix_mul_seq: matrix_mul_seq.c
	$(CC) $(CFLAGS) -o $@ $<

cuda: matrix_mul_cuda
matrix_mul_cuda: matrix_mul_cuda.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cuda_shared: matrix_mul_cuda_shared
matrix_mul_cuda_shared: matrix_mul_cuda_shared.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cublas: matrix_mul_cublas
matrix_mul_cublas: matrix_mul_cublas.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $< -lcublas

mpi: matrix_mul_mpi
matrix_mul_mpi: matrix_mul_mpi.c
	$(MPICC) $(MPICFLAGS) -o $@ $<

clean:
	rm -f matrix_mul_seq matrix_mul_cuda matrix_mul_cuda_shared matrix_mul_cublas matrix_mul_mpi

run-seq:
	./matrix_mul_seq 512

run-cuda:
	./matrix_mul_cuda 512 16 1

run-cuda-shared:
	./matrix_mul_cuda_shared 512 16

run-cublas:
	./matrix_mul_cublas 512

run-mpi:
	mpirun -np 8 ./matrix_mul_mpi 512