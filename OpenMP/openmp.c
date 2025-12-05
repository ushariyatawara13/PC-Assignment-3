#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>

#define N 500 // size of matrix

void matrixMultiply(int A[N][N], int B[N][N], int C[N][N]) {
    #pragma omp parallel for collapse(2) // parallelize nested loops using OpenMP
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int sum = 0; // local accumulator for dot product
            for (int k = 0; k < N; k++) {
                sum += A[i][k] * B[k][j];
            }
            C[i][j] = sum; // store result
        }
    }
}

int main(void) {
    static int A[N][N]; // static to avoid stack overflow
    static int B[N][N];
    static int C[N][N];  
    srand((unsigned int)time(NULL)); // random number generator 

    // Initialize matrices A and B with random values and C with zeros
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            A[i][j] = rand() % 10;
            B[i][j] = rand() % 10;
            C[i][j] = 0;
        }

    double start = omp_get_wtime();  // gives wall clock time
    matrixMultiply(A, B, C);
    double end = omp_get_wtime();

    printf("Execution time: %.6f seconds\n", end - start); // print execution time

    return 0;
}

