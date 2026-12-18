#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "my_rand.h"

void input_mat(double* A, int n, int my_rank){
    if (my_rank == 0){
        unsigned seed = 1;
        for (int i = 0; i < n; i++){
            for (int j = 0; j < n; j++){
                A[i * n + j] = my_drand(&seed);
            }
        }
    }
}

void input_vec(double* v, int n, int my_rank){
    if (my_rank == 0){
        unsigned seed = 2;
        for (int i = 0; i < n; i++){
            v[i] = my_drand(&seed);
        }
    }
}

void mat_vec_mult(double* local_mat, double* vec, double* local_vec, int n, int local_n){
    for (int i = 0; i < local_n; i++){
        local_vec[i] = 0.0;
        for (int j = 0; j < n; j++){
            local_vec[i] += local_mat[i*n+j] * vec[j];
        }
    }
}

void build_distribution(int n, int comm_sz, int* mat_counts, int* mat_displs, int* vec_counts, int* vec_displs){

    int base = n / comm_sz;
    int dop = n % comm_sz;

    int offset = 0;

    for (int i = 0; i < comm_sz; i++){
        int rows = base + (i < dop ? 1 : 0);
        vec_counts[i] = rows;
        vec_displs[i] = offset;
        mat_counts[i] = rows * n;
        mat_displs[i] = offset * n;
        offset += rows;
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int my_rank;
    int comm_sz;

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    int n = atoi(argv[1]);

    int base = n / comm_sz;
    int dop = n % comm_sz;
    int local_n = base + (my_rank < dop ? 1 : 0);
    
    double* mat = NULL;
    double* res_vec = NULL;
    int* mat_counts = NULL;
    int* mat_displs = NULL;
    int* vec_counts = NULL;
    int* vec_displs = NULL;
    
    
    if (my_rank == 0) {
        mat = malloc(n * n * sizeof(double));
        res_vec = malloc(n * sizeof(double));
        mat_counts = malloc(comm_sz * sizeof(int));
        mat_displs = malloc(comm_sz * sizeof(int));
        vec_counts = malloc(comm_sz * sizeof(int));
        vec_displs = malloc(comm_sz * sizeof(int));
    }
    
    double* vec = malloc(n * sizeof(double));
    double* local_vec = malloc(local_n * sizeof(double));
    double* local_mat = malloc(local_n * n * sizeof(double));
    
    input_mat(mat, n, my_rank);
    input_vec(vec, n, my_rank);
    
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    if (my_rank == 0){
        build_distribution(n, comm_sz, mat_counts, mat_displs, vec_counts, vec_displs);
    }

    MPI_Bcast(vec, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    MPI_Scatterv(mat, mat_counts, mat_displs, MPI_DOUBLE, local_mat, local_n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    mat_vec_mult(local_mat, vec, local_vec, n, local_n);

    MPI_Gatherv(local_vec, local_n, MPI_DOUBLE, res_vec, vec_counts, vec_displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double finish = MPI_Wtime();

    double elapsed = finish - start;

    double max_time = 0;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0){
        printf("TIME:%f\n", max_time);
    }

    free(mat);
    free(res_vec);
    free(vec);
    free(local_vec);
    free(local_mat);
    free(mat_counts);
    free(mat_displs);
    free(vec_counts);
    free(vec_displs);


    MPI_Finalize();
    return 0;
}