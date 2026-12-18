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

void distribute_matrix(double* mat, double* local_mat, int n, int my_rank, int comm_sz, int rows_segments, int cols_segments, int local_rows, int local_cols){
    if (my_rank == 0){
        for (int i = 0; i < comm_sz; i++){
            int dest_row = i / cols_segments;
            int dest_col = i % cols_segments;
            int dest_base_rows = n / rows_segments;
            int dest_dop_rows = n % rows_segments;
            int dest_local_rows = dest_base_rows + (dest_row < dest_dop_rows ? 1 : 0);
            int dest_base_cols = n / cols_segments;
            int dest_dop_cols = n % cols_segments;
            int dest_local_cols = dest_base_cols + (dest_col < dest_dop_cols ? 1 : 0);
            int dest_offset_rows = dest_row * dest_base_rows + (dest_row < dest_dop_rows ? dest_row : dest_dop_rows);
            int dest_offset_cols = dest_col * dest_base_cols + (dest_col < dest_dop_cols ? dest_col : dest_dop_cols);
            
            if (i == 0){
                int j = 0;
                for (int x = 0; x < local_rows; x++){
                    for (int y = 0; y < local_cols; y++){
                        local_mat[j] = mat[x * n + y];
                        j++;
                    }
                }
            } else {
                MPI_Datatype block_type;
                MPI_Type_vector(dest_local_rows, dest_local_cols, n, MPI_DOUBLE, &block_type);
                MPI_Type_commit(&block_type);
                MPI_Send(mat + dest_offset_rows * n + dest_offset_cols, 1, block_type, i, 0, MPI_COMM_WORLD);
                MPI_Type_free(&block_type);
            }
        }
    } else {
        MPI_Recv(local_mat, local_rows * local_cols, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    }
}

void distribute_vector(double* vec, double* local_vec, int n, int my_rank, int comm_sz, int cols_segments, int local_cols){
    if (my_rank == 0){
        int base_cols = n / cols_segments;
        int dop_cols = n % cols_segments;
        for (int i = 0; i < comm_sz; i++){
            int dest_col = i % cols_segments;
            int dest_local_cols = base_cols + (dest_col < dop_cols ? 1 : 0);
            int dest_offset_cols = base_cols * dest_col + (dest_col < dop_cols ? dest_col : dop_cols);

            if (i == 0) {
                for (int j = 0; j < local_cols; j++){
                    local_vec[j] = vec[j];
                }
            } else {
                MPI_Send(vec + dest_offset_cols, dest_local_cols, MPI_DOUBLE, i, 1, MPI_COMM_WORLD);
            }
        }
    } else {
        MPI_Recv(local_vec, local_cols, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
}

void mat_vec_mult(double* local_mat, double* local_vec, double* local_res_vec, int local_rows, int local_cols) {
    for (int i = 0; i < local_rows; i++){
        local_res_vec[i] = 0.0;
    }
    for (int i = 0; i < local_rows; i++){
        for (int j = 0; j < local_cols; j++){
            local_res_vec[i] += local_mat[i * local_cols + j] * local_vec[j];
        }
    }
}

void calculate_result(double* local_res_vec, int local_rows, double* res_vec, int my_rank, int n, int comm_sz, int rows_segments, int cols_segments, double* tmp){
    if (my_rank == 0){
        for (int i = 0; i < n; i++){
            res_vec[i] = 0.0;
        }
        // double* tmp = malloc(n * sizeof(double));
        int base_rows = n / rows_segments;
        int dop_rows = n % rows_segments;
        for (int i = 0; i < comm_sz; i++){
            int src_row = i / cols_segments;
            int src_local_row = base_rows + (src_row < dop_rows ? 1 : 0);
            int src_offset_row = base_rows * src_row + (src_row < dop_rows ? src_row : dop_rows);
            if (i == 0){
                for (int j = 0; j < local_rows; j++){
                    res_vec[j] += local_res_vec[j];
                }
            } else {
                MPI_Recv(tmp, src_local_row, MPI_DOUBLE, i, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (int j = 0; j < src_local_row; j++){
                    res_vec[src_offset_row + j] += tmp[j];
                }
            }
        }
        // free(tmp);

    } else {
        MPI_Send(local_res_vec, local_rows, MPI_DOUBLE, 0, 2, MPI_COMM_WORLD);
    }
}

int main(int argc, char* argv[]){
    MPI_Init(&argc, &argv);

    int my_rank;
    int comm_sz;

    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);

    int n = atoi(argv[1]);
    
    int dims[2] = {0, 0};
    MPI_Dims_create(comm_sz, 2, dims);
    int rows_segments = dims[0];
    int cols_segments = dims[1];
    int row = my_rank / cols_segments;
    int col = my_rank % cols_segments;

    int base_rows = n / rows_segments;
    int dop_rows = n % rows_segments;
    int local_rows = base_rows + (row < dop_rows ? 1 : 0);

    int base_cols = n / cols_segments;
    int dop_cols = n % cols_segments;
    int local_cols = base_cols + (col < dop_cols ? 1 : 0);

    double* mat = NULL;
    double* vec = NULL;
    double* res_vec = NULL;
    if (my_rank == 0){
        mat = malloc(n * n * sizeof(double));
        vec = malloc(n * sizeof(double));
        res_vec = malloc(n * sizeof(double));
    }
    double* local_mat = malloc(local_rows * local_cols * sizeof(double));
    double* local_vec = malloc(local_cols * sizeof(double));
    double* local_res_vec = malloc(local_rows * sizeof(double));
    // int offset_rows = row * base_rows + (row < dop_rows ? row : dop_rows);
    // int offset_cols = col * base_cols + (col < dop_cols ? col : dop_cols);

    input_mat(mat, n, my_rank);
    input_vec(vec, n, my_rank);

    double* tmp = NULL;
    if (my_rank == 0){
        tmp = malloc(n * sizeof(double));
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    distribute_matrix(mat, local_mat, n, my_rank, comm_sz, rows_segments, cols_segments, local_rows, local_cols);
    distribute_vector(vec, local_vec, n, my_rank, comm_sz, cols_segments, local_cols);
    mat_vec_mult(local_mat, local_vec, local_res_vec, local_rows, local_cols);
    calculate_result(local_res_vec, local_rows, res_vec, my_rank, n, comm_sz, rows_segments, cols_segments, tmp);

    double finish = MPI_Wtime();
    double elapsed = finish - start;
    double max_time = 0.0;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (my_rank == 0){
        printf("TIME:%.9f\n", max_time);
    }

    free(tmp);
    free(mat);
    free(res_vec);
    free(vec);
    free(local_vec);
    free(local_mat);
    free(local_res_vec);

    MPI_Finalize();
    return 0;
}