#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

double now() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec / 1000000.0;
}

double* allocate_matrix(int N) {
    return (double*)aligned_alloc(64, sizeof(double)*N*N);
}

void initialize_matrix(double* M, int N, int seed) {
    srand(seed);
    for (long i = 0; i < (long)N*N; i++) {
        M[i] = ((double)rand()/RAND_MAX);
    }
}

void zero_matrix(double *M, int N) {
    for (long i = 0; i < (long)N*N; i++) {
        M[i] = 0.0;
    }
}

void blocked_matrix_multiply(double *A, double *B, double *C, int N, int BS) {

    for (int ii = 0; ii < N; ii += BS)
      for (int kk = 0; kk < N; kk += BS)
        for (int jj = 0; jj < N; jj += BS) {

          int i_end = (ii + BS < N ? ii + BS : N);
          int k_end = (kk + BS < N ? kk + BS : N);
          int j_end = (jj + BS < N ? jj + BS : N);

          for (int i = ii; i < i_end; ++i)
            for (int k = kk; k < k_end; ++k) {
                double aik = A[i*N + k];
                for (int j = jj; j < j_end; ++j)
                    C[i*N + j] += aik * B[k*N + j];
            }
        }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("Usage: %s N BS\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int BS = atoi(argv[2]);

    double *A = allocate_matrix(N);
    double *B = allocate_matrix(N);
    double *C = allocate_matrix(N);

    initialize_matrix(A, N, 1);
    initialize_matrix(B, N, 2);
    zero_matrix(C, N);

    double t0 = now();
    blocked_matrix_multiply(A, B, C, N, BS);
    double t1 = now();

    printf("N=%d BS=%d time=%.6f\n", N, BS, t1 - t0);

    double s = 0;
    for (long i = 0; i < (long)N*N; i++)
        s += C[i];
    printf("checksum=%.12f\n", s);

    free(A);
    free(B);
    free(C);

    return 0;
}