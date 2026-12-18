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

void build_distribution(int n, int comm_sz, int* counts, int* displs){
    int base = n / comm_sz;
    int dop = n % comm_sz;
    int offset = 0;
    for (int i = 0; i < comm_sz; i++){
        int cols = base + (i < dop ? 1 : 0);
        counts[i] = cols;
        displs[i] = offset;
        offset += cols;
    }
}

void mat_vec_mult(double* local_mat, double* local_res_vec, double* local_vec, int n, int local_n){
    for (int i = 0; i < n; i++){
        local_res_vec[i] = 0.0;
    }

    for (int j = 0; j < local_n; j++){
        for (int i = 0; i < n; i++){
            local_res_vec[i] += local_mat[j*n+i] * local_vec[j];
        }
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
    double* vec = NULL;
    double* res_vec = NULL;
    int* counts = NULL;
    int* displs = NULL;
    
    
    if (my_rank == 0){
        mat = malloc(n * n * sizeof(double));
        vec = malloc(n * sizeof(double));
        res_vec = malloc(n * sizeof(double));
        counts = malloc(comm_sz * sizeof(int));
        displs = malloc(comm_sz * sizeof(int));
    }
    double* local_mat = malloc(n * local_n * sizeof(double));
    double* local_vec = malloc(local_n * sizeof(double));
    double* local_res_vec = malloc(n * sizeof(double));
    
    input_mat(mat, n, my_rank);
    input_vec(vec, n, my_rank);
    
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();
    if (my_rank == 0){
        build_distribution(n, comm_sz, counts, displs);
    }

    MPI_Datatype column_type;
    MPI_Type_vector(n, 1, n, MPI_DOUBLE, &column_type);
    MPI_Datatype column_resized;
    MPI_Type_create_resized(column_type, 0, sizeof(double), &column_resized);
    MPI_Type_commit(&column_resized);


    MPI_Scatterv(mat, counts, displs, column_resized, local_mat, local_n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(vec, counts, displs, MPI_DOUBLE, local_vec, local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    mat_vec_mult(local_mat, local_res_vec, local_vec, n, local_n);
    MPI_Reduce(local_res_vec, res_vec, n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    
    MPI_Type_free(&column_type);
    MPI_Type_free(&column_resized);
    double finish = MPI_Wtime();
    double elapsed = finish - start;
    double max_time = 0.0;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0){
        printf("TIME:%.9f\n", max_time);
    }
    
    free(mat);
    free(res_vec);
    free(vec);
    free(local_vec);
    free(local_mat);
    free(counts);
    free(displs);
    free(local_res_vec);
    
    MPI_Finalize();
    return 0;
}