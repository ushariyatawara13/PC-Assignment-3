#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <time.h>

#define MATRIX_SIZE 500  // size of matrix

void initialize_matrix(double* M, int size, int seed) {
    srand(seed);
    for (long i = 0; i < (long)size * size; i++)
        M[i] = (double)(rand() % 10);
}

int main(int argc, char** argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  // get process ID
    MPI_Comm_size(MPI_COMM_WORLD, &size); // get no of processes

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;

    if (rank == 0) {
        A = (double*)malloc(sizeof(double) * MATRIX_SIZE * MATRIX_SIZE);
        B = (double*)malloc(sizeof(double) * MATRIX_SIZE * MATRIX_SIZE);
        C = (double*)malloc(sizeof(double) * MATRIX_SIZE * MATRIX_SIZE);
        initialize_matrix(A, MATRIX_SIZE, 1);  // initialize A with seed 1
        initialize_matrix(B, MATRIX_SIZE, 2);  // initialize B with seed 2
    }

    int rows_per_proc = MATRIX_SIZE / size;  
    int remainder = MATRIX_SIZE % size;
    int start_row = rank * rows_per_proc + (rank < remainder ? rank : remainder);
    int local_rows = rows_per_proc + (rank < remainder ? 1 : 0);

    double *local_A = (double*)malloc(sizeof(double) * local_rows * MATRIX_SIZE);
    double *local_C = (double*)malloc(sizeof(double) * local_rows * MATRIX_SIZE);

    int *sendcounts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        sendcounts = (int*)malloc(sizeof(int) * size);
        displs = (int*)malloc(sizeof(int) * size);
        int offset = 0;
        for (int i = 0; i < size; i++) {
            int rows = rows_per_proc + (i < remainder ? 1 : 0);
            sendcounts[i] = rows * MATRIX_SIZE;
            displs[i] = offset;
            offset += rows * MATRIX_SIZE;
        }
    }

    MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE,
                 local_A, local_rows * MATRIX_SIZE, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank != 0) B = (double*)malloc(sizeof(double) * MATRIX_SIZE * MATRIX_SIZE);
    MPI_Bcast(B, MATRIX_SIZE * MATRIX_SIZE, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD); // synchronize all processes
    double start_time = MPI_Wtime();

    for (int i = 0; i < local_rows; i++) {
        for (int j = 0; j < MATRIX_SIZE; j++) {
            double sum = 0.0;
            for (int k = 0; k < MATRIX_SIZE; k++) {
                sum += local_A[i * MATRIX_SIZE + k] * B[k * MATRIX_SIZE + j];
            }
            local_C[i * MATRIX_SIZE + j] = sum;
        }
    }

    MPI_Gatherv(local_C, local_rows * MATRIX_SIZE, MPI_DOUBLE,
                C, sendcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = MPI_Wtime();


    if (rank == 0) {
        printf("MPI parallel matrix multiplication time = %.6f seconds\n", end_time - start_time);
        printf("%d %f\n", size, end_time - start_time); // <-- added for evaluation
        free(A); free(B); free(C); free(sendcounts); free(displs);
    } else {
        free(B);
    }

    free(local_A);
    free(local_C);

    MPI_Finalize();
    return 0;
}


