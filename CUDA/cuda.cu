#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#define N 500  // size of matrix

__global__ void matrixmul(double* A, double* B, double* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; // global row index
    int col = blockIdx.x * blockDim.x + threadIdx.x; // global column index

    if (row < n && col < n) {
        double sum = 0.0;
        for (int k = 0; k < n; k++) {  // dot product of row from A and column from B
            sum += A[row*n + k] * B[k*n + col];
        }
        C[row*n + col] = sum;
    }
}

void init(double* M, int n, int seed) {
    srand(seed);
    for (int i = 0; i < n*n; i++) {
        M[i] = rand() % 10;
    }
}

int main() {
    int n = N;
    size_t size = n * n * sizeof(double);

    double *A = (double*)malloc(size); // CPU memory allocation
    double *B = (double*)malloc(size);
    double *C = (double*)malloc(size);

    init(A, n, 1);  // initialize input matrices
    init(B, n, 2);

    double *dA, *dB, *dC;
    cudaMalloc(&dA, size);  // GPU memory allocation
    cudaMalloc(&dB, size);
    cudaMalloc(&dC, size);

    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);

  
    int threadsPerBlockX = 16; 
    int threadsPerBlockY = 16; 

    dim3 threads(threadsPerBlockX, threadsPerBlockY);
    dim3 blocks((n + threadsPerBlockX - 1)/threadsPerBlockX,
                (n + threadsPerBlockY - 1)/threadsPerBlockY);
  
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    matrixmul<<<blocks, threads>>>(dA, dB, dC, n);  // Launch CUDA kernel

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    printf("Threads per block: %dx%d\n", threadsPerBlockX, threadsPerBlockY);
    printf("Blocks per grid: %dx%d\n", blocks.x, blocks.y);
    printf("Execution time = %.3f ms\n", ms);

    cudaMemcpy(C, dC, size, cudaMemcpyDeviceToHost); // Copy result back to CPU

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(C);

    return 0;
}