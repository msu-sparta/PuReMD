#include "hip/hip_runtime.h"
/*----------------------------------------------------------------------
  PuReMD - Purdue ReaxFF Molecular Dynamics Program

  Copyright (2010) Purdue University
  Hasan Metin Aktulga, haktulga@cs.purdue.edu
  Joseph Fogarty, jcfogart@mail.usf.edu
  Sagar Pandit, pandit@usf.edu
  Ananth Y Grama, ayg@cs.purdue.edu

  This program is free software; you can redistribute it and/or
  modify it under the terms of the GNU General Public License as
  published by the Free Software Foundation; either version 2 of 
  the License, or (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  
  See the GNU General Public License for more details:
  <http://www.gnu.org/licenses/>.
  ----------------------------------------------------------------------*/

#include "gpu_spar_lin_alg.h"

#if defined(GPU_DEVICE_PACK)
  #include "gpu_basic_comm.h"
#endif
#include "gpu_copy.h"
#include "gpu_dense_lin_alg.h"
#include "gpu_helpers.h"
#include "gpu_utils.h"
#include "gpu_reduction.h"

#if !defined(GPU_DEVICE_PACK)
  #include "../basic_comm.h"
#endif
#include "../comm_tools.h"
#include "../tool_box.h"

#include <hipcub/warp/warp_reduce.hpp>
#include <cstdlib>


#if defined(USE_HIPBLAS)
  #define GPU_ARG (control->hipblas_handle)
#else
  #define GPU_ARG control->gpu_block_size, s
#endif


#if !defined(GPU_DEVICE_PACK)
/* single rank: ghost atom -> native source atom (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;
/* step 46: FSAI preconditioner factor built in gpu_forces.cu (ELL, column-major) */
extern int gpu_fsai_on;
extern int gpu_fsai_K;
extern int gpu_fsai_n;
extern int gpu_fsai_rows;
extern int *gpu_fsai_col;
extern real *gpu_fsai_val;


/* fill ghost entries [str, str + k) of x from their source entries */
GPU_GLOBAL void k_self_ghost_fill_real( real * const x, int const * const index,
        int str, int k )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= k )
    {
        return;
    }

    x[str + i] = x[index[i]];
}


GPU_GLOBAL void k_self_ghost_fill_rvec2( rvec2 * const x, int const * const index,
        int str, int k )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= k )
    {
        return;
    }

    x[str + i][0] = x[index[i]][0];
    x[str + i][1] = x[index[i]][1];
}


/* Device-side equivalent of Dist for a single MPI rank with periodic
 * boundaries (same order of operations as the self branch of Dist in
 * basic_comm.c): in dimension d, the ghosts of neighbor 2d are images of the
 * atoms in egress buffer 2d+1 and vice versa. Later dimensions forward ghosts
 * of earlier ones, so the three stages stay ordered on the stream.
 *
 * returns: TRUE if the ghost entries were filled on the device */
static int GPU_Dist_Self( reax_system const * const system,
        mpi_datatypes * const mpi_data, void * const x, int buf_type,
        int block_size, hipStream_t s )
{
    int d, k, cnt, str, blocks;
    int const * index;

    if ( buf_type != REAL_PTR_TYPE && buf_type != RVEC2_PTR_TYPE )
    {
        return FALSE;
    }
    for ( d = 0; d < 6; ++d )
    {
        if ( mpi_data->d_out_buffers[d].cnt < 0 )
        {
            return FALSE;
        }
    }

    for ( d = 0; d < 3; ++d )
    {
        for ( k = 0; k < 2; ++k )
        {
            str = system->my_nbrs[2 * d + k].atoms_str;
            cnt = mpi_data->d_out_buffers[2 * d + 1 - k].cnt;
            index = mpi_data->d_out_buffers[2 * d + 1 - k].index;

            if ( cnt == 0 )
            {
                continue;
            }

            blocks = (cnt + block_size - 1) / block_size;

            if ( buf_type == REAL_PTR_TYPE )
            {
                k_self_ghost_fill_real <<< blocks, block_size, 0, s >>>
                    ( (real *) x, index, str, cnt );
            }
            else
            {
                k_self_ghost_fill_rvec2 <<< blocks, block_size, 0, s >>>
                    ( (rvec2 *) x, index, str, cnt );
            }
            hipCheckError( );
        }
    }

    return TRUE;
}
#endif


enum preconditioner_type
{
    LEFT = 0,
    RIGHT = 1,
};


/* Jacobi preconditioner computation */
GPU_GLOBAL void k_jacobi_cm_half( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        real * const Hdia_inv, int N )
{
    int i;
    real diag;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    if ( FABS( vals[row_ptr_end[i]] ) >= 1.0e-12 )
    {
        diag = 1.0 / vals[row_ptr_end[i]];
    }
    else
    {
        diag = 1.0;
    }

    Hdia_inv[i] = diag;
}


/* Jacobi preconditioner computation */
GPU_GLOBAL void k_jacobi_cm_full( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        real * const Hdia_inv, int N )
{
    int i, pj;
    real diag;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    for ( pj = row_ptr_start[i]; pj < row_ptr_end[i]; ++pj )
    {
        if ( col_ind[pj] == i )
        {
            if ( FABS( vals[pj] ) >= 1.0e-12 )
            {
                diag = 1.0 / vals[pj];
            }
            else
            {
                diag = 1.0;
            }

            break;
        }
    }

    Hdia_inv[i] = diag;
}


GPU_GLOBAL void k_dual_jacobi_apply( real const * const Hdia_inv, rvec2 const * const y,
        rvec2 * const x, int n )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = Hdia_inv[i] * y[i][0];
    x[i][1] = Hdia_inv[i] * y[i][1];
}


GPU_GLOBAL void k_jacobi_apply( real const * const Hdia_inv, real const * const y,
        real * const x, int n )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i] = Hdia_inv[i] * y[i];
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where one GPU thread multiplies a row
 *
 * A: symmetric (upper triangular portion only stored) matrix,
 *    stored in CSR format
 * x: dense vector, size equal to num. columns in A
 * b (output): dense vector, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_sparse_matvec_half_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const real * const x, real * const b, int N )
{
    int i, pj, si, ei;
    real sum;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    si = row_ptr_start[i];
    ei = row_ptr_end[i];

    /* A symmetric, upper triangular portion stored
     * => diagonal only contributes once */
    sum = vals[si] * x[i];

    for ( pj = si + 1; pj < ei; ++pj )
    {
        sum += vals[pj] * x[col_ind[pj]];
        /* symmetric contribution to row j */
        atomicAdd( (double *) &b[col_ind[pj]], (double) (vals[pj] * x[i]) );
    }

    /* local contribution to row i for this thread */
    atomicAdd( (double *) &b[i], (double) sum );
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where warps of WARP_SIZE threads collaborate to multiply each row
 *
 * A: symmetric (upper triangular portion only stored) matrix,
 *    stored in CSR format
 * x: dense vector, size equal to num. columns in A
 * b (output): dense vector, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_sparse_matvec_half_opt_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const real * const x, real * const b, int N )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id, itr, col_ind_l;
    real vals_l, sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= N )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];
    sum = 0.0;

    /* partial sums per thread */
    for ( itr = 0, pj = si + lane_id;
            itr < (ei - si + warpSize - 1) / warpSize; ++itr )
    {
        /* coalesced aligned reads from global memory */
        vals_l = vals[pj];
        col_ind_l = col_ind[pj];

        /* only threads with value non-zero positions accumulate the result */
        if ( pj < ei )
        {
            /* gather on x from global memory and compute partial sum for this non-zero entry */
            sum += vals_l * x[col_ind_l];

            /* A symmetric, upper triangular portion stored
             * => diagonal only contributes once */
            if ( pj > si )
            {
                /* symmetric contribution to row j */
                atomicAdd( (double *) &b[col_ind[pj]], (double) (vals_l * x[warp_id]) );
            }
        }

        pj += warpSize;
    }

    sum = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum);

    /* local contribution to row i for this warp */
    if ( lane_id == 0 )
    {
        atomicAdd( (double *) &b[warp_id], (double) sum );
    }
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where one GPU thread multiplies a row
 *
 * A: symmetric matrix,
 *    stored in CSR format
 * x: dense vector, size equal to num. columns in A
 * b (output): dense vector, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_sparse_matvec_full_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const real * const x, real * const b, int n )
{
    int i, pj, si, ei;
    real sum;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    sum = 0.0;
    si = row_ptr_start[i];
    ei = row_ptr_end[i];

    for ( pj = si; pj < ei; ++pj )
    {
        sum += vals[pj] * x[col_ind[pj]];
    }

    b[i] = sum;
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where warps of WARP_SIZE threads collaborate to multiply each row
 *
 * A: symmetric matrix,
 *    stored in CSR format
 * x: dense vector, size equal to num. columns in A
 * b (output): dense vector, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_sparse_matvec_full_opt_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const real * const x, real * const b, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id, itr, col_ind_l;
    real vals_l, sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= n )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];
    sum = 0.0;

    /* partial sums per thread */
    pj = si + lane_id;
    for ( itr = 0; itr < (ei - si + warpSize - 1) / warpSize; ++itr )
    {
        if ( pj < ei )
        {
            vals_l = vals[pj];
            col_ind_l = col_ind[pj];

            sum += vals_l * x[col_ind_l];
        }

        pj += warpSize;
    }

    sum = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum);

    /* first thread within a warp writes sum to global memory */
    if ( lane_id == 0 )
    {
        b[warp_id] = sum;
    }
}


/* single precision copy of the matrix entries for the mixed precision
 * matrix-vector products (WARP_SIZE threads per row) */
GPU_GLOBAL void k_csr_vals_to_float( int const * const row_ptr_start,
        int const * const row_ptr_end, real const * const vals,
        float * const vals_f, int n )
{
    int pj, ei, warp_id, lane_id;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= n )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize;
    ei = row_ptr_end[warp_id];

    for ( pj = row_ptr_start[warp_id] + lane_id; pj < ei; pj += warpSize )
    {
        vals_f[pj] = (float) vals[pj];
    }
}


/* mixed precision variant: matrix entries in single precision,
 * vectors and sums in double precision */
GPU_GLOBAL void k_sparse_matvec_full_opt_csr_f( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, float const * const vals,
        const real * const x, real * const b, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id, itr, col_ind_l;
    real vals_l, sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= n )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];
    sum = 0.0;

    /* partial sums per thread */
    pj = si + lane_id;
    for ( itr = 0; itr < (ei - si + warpSize - 1) / warpSize; ++itr )
    {
        if ( pj < ei )
        {
            vals_l = (real) vals[pj];
            col_ind_l = col_ind[pj];

            sum += vals_l * x[col_ind_l];
        }

        pj += warpSize;
    }

    sum = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum);

    /* first thread within a warp writes sum to global memory */
    if ( lane_id == 0 )
    {
        b[warp_id] = sum;
    }
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where one GPU thread multiplies a row
 *
 * A: symmetric (upper triangular portion only stored) matrix,
 *    stored in CSR format
 * X: 2 dense vectors, size equal to num. columns in A
 * B (output): 2 dense vectors, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_dual_sparse_matvec_half_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const rvec2 * const x, rvec2 * const b, int N )
{
    int i, pj, si, ei;
    rvec2 sum;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    si = row_ptr_start[i];
    ei = row_ptr_end[i];

    /* A symmetric, upper triangular portion stored
     * => diagonal only contributes once */
    sum[0] = vals[si] * x[i][0];
    sum[1] = vals[si] * x[i][1];

    for ( pj = si + 1; pj < ei; ++pj )
    {
        sum[0] += vals[pj] * x[col_ind[pj]][0];
        sum[1] += vals[pj] * x[col_ind[pj]][1];
        /* symmetric contribution to row j */
        atomicAdd( (double *) &b[col_ind[pj]][0], (double) (vals[pj] * x[i][0]) );
        atomicAdd( (double *) &b[col_ind[pj]][1], (double) (vals[pj] * x[i][1]) );
    }

    /* local contribution to row i for this thread */
    atomicAdd( (double *) &b[i][0], (double) sum[0] );
    atomicAdd( (double *) &b[i][1], (double) sum[1] );
}


/* sparse matrix, dense vector multiplication Ax = b,
 * where warps of WARP_SIZE threads collaborate to multiply each row
 *
 * A: symmetric (upper triangular portion only stored) matrix,
 *    stored in CSR format
 * X: 2 dense vectors, size equal to num. columns in A
 * B (output): 2 dense vectors, size equal to num. columns in A
 * N: number of rows in A */
GPU_GLOBAL void k_dual_sparse_matvec_half_opt_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        const rvec2 * const x, rvec2 * const b, int N )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id;
    rvec2 sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= N )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];

    /* A symmetric, upper triangular portion stored
     * => diagonal only contributes once */
    if ( lane_id == 0 )
    {
        sum[0] = vals[si] * x[warp_id][0];
        sum[1] = vals[si] * x[warp_id][1];
    }
    else
    {
        sum[0] = 0.0;
        sum[1] = 0.0;
    }

    /* partial sums per thread */
    for ( pj = si + lane_id + 1; pj < ei; pj += warpSize )
    {
        sum[0] += vals[pj] * x[col_ind[pj]][0];
        sum[1] += vals[pj] * x[col_ind[pj]][1];
        /* symmetric contribution to row j */
        atomicAdd( (double *) &b[col_ind[pj]][0], (double) (vals[pj] * x[warp_id][0]) );
        atomicAdd( (double *) &b[col_ind[pj]][1], (double) (vals[pj] * x[warp_id][1]) );
    }

    sum[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[0]);
    sum[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[1]);

    /* local contribution to row i for this warp */
    if ( lane_id == 0 )
    {
        atomicAdd( (double *) &b[warp_id][0], (double) sum[0] );
        atomicAdd( (double *) &b[warp_id][1], (double) sum[1] );
    }
}


/* sparse matrix, dense vector multiplication AX = B,
 * 1 thread per row implementation
 *
 * A: symmetric matrix,
 *    stored in CSR format
 * X: 2 dense vectors, size equal to num. columns in A
 * B (output): 2 dense vectors, size equal to num. columns in A
 * n: number of rows in A */
GPU_GLOBAL void k_dual_sparse_matvec_full_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,

        rvec2 const * const x, rvec2 * const b, int n )
{
    int i, pj, si, ei;
    rvec2 sum;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    sum[0] = 0.0;
    sum[1] = 0.0;
    si = row_ptr_start[i];
    ei = row_ptr_end[i];

    for ( pj = si; pj < ei; ++pj )
    {
        sum[0] += vals[pj] * x[col_ind[pj]][0];
        sum[1] += vals[pj] * x[col_ind[pj]][1];
    }

    b[i][0] = sum[0];
    b[i][1] = sum[1];
}


/* sparse matrix, dense vector multiplication AX = B,
 * where warps of WARP_SIZE threads
 * collaborate to multiply each row
 *
 * A: symmetric matrix,
 *    stored in CSR format
 * X: 2 dense vectors, size equal to num. columns in A
 * B (output): 2 dense vectors, size equal to num. columns in A
 * n: number of rows in A */
GPU_GLOBAL void k_dual_sparse_matvec_full_opt_csr( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, real const * const vals,
        rvec2 const * const x, rvec2 * const b, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id, itr, col_ind_l;
    real vals_l;
    rvec2 sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= n )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];
    sum[0] = 0.0;
    sum[1] = 0.0;

    /* partial sums per thread */
    pj = si + lane_id;
    for ( itr = 0; itr < (ei - si + warpSize - 1) / warpSize; ++itr )
    {
        if ( pj < ei )
        {
            vals_l = vals[pj];
            col_ind_l = col_ind[pj];

            sum[0] += vals_l * x[col_ind_l][0];
            sum[1] += vals_l * x[col_ind_l][1];
        }

        pj += warpSize;
    }

    sum[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[0]);
    sum[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[1]);

    /* first thread within a warp writes sum to global memory */
    if ( lane_id == 0 )
    {
        b[warp_id][0] = sum[0];
        b[warp_id][1] = sum[1];
    }
}


/* mixed precision variant: matrix entries in single precision,
 * vectors and sums in double precision */
GPU_GLOBAL void k_dual_sparse_matvec_full_opt_csr_f( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, float const * const vals,
        rvec2 const * const x, rvec2 * const b, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, si, ei, warp_id, lane_id, itr, col_ind_l;
    real vals_l;
    rvec2 sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;

    if ( warp_id >= n )
    {
        return;
    }

    lane_id = (blockDim.x * blockIdx.x + threadIdx.x) % warpSize; 
    si = row_ptr_start[warp_id];
    ei = row_ptr_end[warp_id];
    sum[0] = 0.0;
    sum[1] = 0.0;

    /* partial sums per thread */
    pj = si + lane_id;
    for ( itr = 0; itr < (ei - si + warpSize - 1) / warpSize; ++itr )
    {
        if ( pj < ei )
        {
            vals_l = (real) vals[pj];
            col_ind_l = col_ind[pj];

            sum[0] += vals_l * x[col_ind_l][0];
            sum[1] += vals_l * x[col_ind_l][1];
        }

        pj += warpSize;
    }

    sum[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[0]);
    sum[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(sum[1]);

    /* first thread within a warp writes sum to global memory */
    if ( lane_id == 0 )
    {
        b[warp_id][0] = sum[0];
        b[warp_id][1] = sum[1];
    }
}


void dual_jacobi_apply( real const * const Hdia_inv, rvec2 const * const y,
        rvec2 * const x, int n, int block_size, hipStream_t s )
{
    int blocks;

    blocks = (n / block_size) + ((n % block_size == 0) ? 0 : 1);

    k_dual_jacobi_apply <<< blocks, block_size, 0, s >>>
        ( Hdia_inv, y, x, n );
    hipCheckError( );
}


void jacobi_apply( real const * const Hdia_inv, real const * const y,
        real * const x, int n, int block_size, hipStream_t s )
{
    int blocks;

    blocks = (n / block_size) + ((n % block_size == 0) ? 0 : 1);

    k_jacobi_apply <<< blocks, block_size, 0, s >>>
        ( Hdia_inv, y, x, n );
    hipCheckError( );
}


int gpu_cm_vals_gen = 0;
static float *d_vals_f = NULL;
static size_t vals_f_size = 0;
static int vals_f_gen = -1;
static const real *vals_f_src = NULL;


/* returns the single precision copy of the entries of A (refreshed after
 * every rebuild of the matrix), or NULL if the mixed precision
 * matrix-vector product is switched off (control keyword cm_single) */
static float * CM_Float_Vals( control_params const * const control,
        sparse_matrix const * const A, hipStream_t s )
{
    int blocks;

    if ( control->cm_single <= 0 )
    {
        return NULL;
    }

    if ( d_vals_f == NULL || vals_f_size < (size_t) A->m )
    {
        if ( d_vals_f != NULL )
        {
            hipStreamSynchronize( s );
            hipFree( d_vals_f );
        }
        hipMalloc( (void **) &d_vals_f, sizeof(float) * (size_t) A->m );
        hipCheckError( );
        vals_f_size = (size_t) A->m;
        vals_f_gen = -1;
    }

    if ( vals_f_gen != gpu_cm_vals_gen || vals_f_src != A->val )
    {
        blocks = ((A->n * WARP_SIZE) / control->gpu_block_size)
            + (((A->n * WARP_SIZE) % control->gpu_block_size) == 0 ? 0 : 1);

        k_csr_vals_to_float <<< blocks, control->gpu_block_size, 0, s >>>
            ( A->start, A->end, A->val, d_vals_f, A->n );
        hipCheckError( );

        vals_f_gen = gpu_cm_vals_gen;
        vals_f_src = A->val;
    }

    return d_vals_f;
}


/* Communications for sparse matrix-dense vector multiplication AX = B
 *
 * system:
 * mpi_data:
 * x: dense vector (device)
 * n: number of entries in x
 * buf_type: data structure type for x
 * mpi_type: MPI_Datatype struct for communications
 * block_size: GPU threads per block
 * s: GPU stream
 *
 * returns: communication time
 */
static void Dual_Sparse_MatVec_Comm_Part1( const reax_system * const system,
        storage * const workspace, mpi_datatypes * const mpi_data,
        void const * const x, int n, int buf_type, MPI_Datatype mpi_type,
        int block_size, hipStream_t s )
{
#if !defined(GPU_DEVICE_PACK)
    /* charge matrix columns point at native atoms: no ghost entry is read */
    if ( gpu_ghost_src_ok == TRUE )
    {
        return;
    }

    if ( GPU_Dist_Self( system, mpi_data, (void *) x, buf_type, block_size, s ) == TRUE )
    {
        return;
    }

    /* several ranks: only the boundary entries cross the host (mgpu step 2a) */
    if ( GPU_Halo_Dist( system, mpi_data, (void *) x, buf_type, block_size, s ) == TRUE )
    {
        return;
    }

    sHipHostMallocCheck( &workspace->scratch[5], &workspace->scratch_size[5],
            sizeof(rvec2) * n, hipHostMallocNumaUser | hipHostMallocPortable, TRUE, SAFE_ZONE,
            __FILE__, __LINE__ );

    sHipMemcpyAsync( workspace->scratch[5], (void *) x, sizeof(rvec2) * n,
            hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );

    hipStreamSynchronize( s );

    /* exploit 3D domain decomposition of simulation space with 3-stage communication pattern */
    Dist( system, mpi_data, workspace->scratch[5], buf_type, mpi_type );

    sHipMemcpyAsync( (void *) x, workspace->scratch[5], sizeof(rvec2) * n,
            hipMemcpyHostToDevice, s, __FILE__, __LINE__ );
#else
    /* exploit 3D domain decomposition of simulation space with 3-stage communication pattern */
    GPU_Dist( system, workspace, mpi_data, x, buf_type, mpi_type, block_size, s );
#endif
}


/* Local arithmetic portion of sparse matrix-dense vector multiplication AX = B
 *
 * control:
 * A: sparse matrix, 1D partitioned row-wise
 * x: dense vector
 * b (output): dense vector
 * n: number of entries in b
 * s: GPU stream
 */
static void Dual_Sparse_MatVec_local( control_params const * const control,
        sparse_matrix const * const A, rvec2 const * const x,
        rvec2 * const b, int n, hipStream_t s )
{
    int blocks;

    if ( A->format == SYM_HALF_MATRIX )
    {
        /* half-format requires entries of b be initialized to zero */
        sHipMemsetAsync( b, 0, sizeof(rvec2) * n, s, __FILE__, __LINE__ );

        /* 1 thread per row implementation */
//        k_dual_sparse_matvec_half_csr <<< control->blocks_n, control->gpu_block_size, 0, s >>>
//            ( A->start, A->end, A->j, A->val, x, b, A->n );

        blocks = A->n * WARP_SIZE / control->gpu_block_size
            + (A->n * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);
        
        /* WARP_SIZE threads per row implementation
         * using registers to accumulate partial row sums */
        k_dual_sparse_matvec_half_opt_csr <<< blocks, control->gpu_block_size,
                                          sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
             ( A->start, A->end, A->j, A->val, x, b, A->n );
    }
    else if ( A->format == SYM_FULL_MATRIX || A->format == FULL_MATRIX )
    {
        /* 1 thread per row implementation */
//        k_dual_sparse_matvec_full_csr <<< control->blocks_n, control->gpu_block_size, 0, s >>>
//             ( A->start, A->end, A->j, A->val,, x, b, A->n );

        blocks = ((A->n * WARP_SIZE) / control->gpu_block_size)
            + (((A->n * WARP_SIZE) % control->gpu_block_size) == 0 ? 0 : 1);
        
        /* WARP_SIZE threads per row implementation
         * using registers to accumulate partial row sums */
        float * const vf = CM_Float_Vals( control, A, s );

        if ( vf != NULL )
        {
            k_dual_sparse_matvec_full_opt_csr_f <<< blocks, control->gpu_block_size,
                                              sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
                    ( A->start, A->end, A->j, vf, x, b, A->n );
        }
        else
        {
            k_dual_sparse_matvec_full_opt_csr <<< blocks, control->gpu_block_size,
                                              sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
                    ( A->start, A->end, A->j, A->val, x, b, A->n );
        }
    }
    hipCheckError( );
}


/* Communications for collecting the distributed partial sums
 * in the sparse matrix-dense vector multiplication AX = B.
 * Specifically, B contains the distributed partial sums
 * (and hence has the same number of entries as X).
 *
 * system:
 * mpi_data:
 * mat_format: storage type of sparse matrix A
 * b: dense vector (device)
 * n1: number of entries in x
 * n2: number of entries in b (at output)
 * buf_type: data structure type for b
 * mpi_type: MPI_Datatype struct for communications
 * block_size: GPU threads per block
 * s: GPU stream
 *
 * returns: communication time
 */
static void Dual_Sparse_MatVec_Comm_Part2( const reax_system * const system,
        storage * const workspace, mpi_datatypes * const mpi_data, int mat_format,
        void * const b, int n1, int n2, int buf_type, MPI_Datatype mpi_type,
        int block_size, hipStream_t s )
{
    /* reduction required for symmetric half matrix */
    if ( mat_format == SYM_HALF_MATRIX )
    {
#if !defined(GPU_DEVICE_PACK)
        sHipHostMallocCheck( &workspace->scratch[5], &workspace->scratch_size[5],
                sizeof(rvec2) * n1, hipHostMallocPortable, TRUE, SAFE_ZONE,
                __FILE__, __LINE__ );

        sHipMemcpyAsync( workspace->scratch[5], b, sizeof(rvec2) * n1,
                hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );

        hipStreamSynchronize( s );

        Coll( system, mpi_data, workspace->scratch[5], buf_type, mpi_type );

        sHipMemcpyAsync( b, workspace->scratch[5], sizeof(rvec2) * n2, hipMemcpyHostToDevice,
                s, __FILE__, __LINE__ );
#else
        GPU_Coll( system, mpi_data, b, buf_type, mpi_type, block_size, s );
#endif
    }
}


/* sparse matrix, dense vector multiplication AX = B
 *
 * system:
 * control:
 * data:
 * workspace: storage container for workspace structures
 * A: symmetric matrix,
 *    stored in CSR format
 * X: dense vector, size equal to num. columns in A
 * n: number of rows in X
 * B (output): dense vector
 * s: GPU stream
 */
/* mgpu step 151 (PUREMD_QEQ_GHOST_X): the next Dual_Sparse_MatVec does not exchange x */
static int dual_mv_no_dist = FALSE;


static void Dual_Sparse_MatVec( const reax_system * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        sparse_matrix const * const A, rvec2 const * const x,
        int n, rvec2 * const b, hipStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    /* mgpu step 151 (PUREMD_QEQ_GHOST_X): the ghost entries of x are current already */
    if ( dual_mv_no_dist == FALSE )
    {
        Dual_Sparse_MatVec_Comm_Part1( system, workspace, mpi_data,
                x, n, RVEC2_PTR_TYPE, mpi_data->mpi_rvec2, control->gpu_block_size, s );
    }

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif

    Dual_Sparse_MatVec_local( control, A, x, b, n, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_spmv );
#endif

    Dual_Sparse_MatVec_Comm_Part2( system, workspace, mpi_data, A->format, b, n,
            A->n, RVEC2_PTR_TYPE, mpi_data->mpi_rvec2, control->gpu_block_size, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif
}


/* Communications for sparse matrix-dense vector multiplication Ax = b
 *
 * system:
 * mpi_data:
 * x: dense vector (device)
 * n: number of entries in x
 * buf_type: data structure type for x
 * mpi_type: MPI_Datatype struct for communications
 * block_size: GPU threads per block
 * s: GPU stream
 */
static void Sparse_MatVec_Comm_Part1( const reax_system * const system,
        storage * const workspace, mpi_datatypes * const mpi_data,
        void const * const x, int n, int buf_type, MPI_Datatype mpi_type,
        int block_size, hipStream_t s )
{
#if !defined(GPU_DEVICE_PACK)
    /* charge matrix columns point at native atoms: no ghost entry is read */
    if ( gpu_ghost_src_ok == TRUE )
    {
        return;
    }

    if ( GPU_Dist_Self( system, mpi_data, (void *) x, buf_type, block_size, s ) == TRUE )
    {
        return;
    }

    /* several ranks: only the boundary entries cross the host (mgpu step 2a) */
    if ( GPU_Halo_Dist( system, mpi_data, (void *) x, buf_type, block_size, s ) == TRUE )
    {
        return;
    }

    sHipHostMallocCheck( &workspace->scratch[5], &workspace->scratch_size[5],
            sizeof(real) * n, hipHostMallocPortable, TRUE, SAFE_ZONE,
            __FILE__, __LINE__ );

    sHipMemcpyAsync( workspace->scratch[5], (void *) x, sizeof(real) * n,
            hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );

    hipStreamSynchronize( s );

    /* exploit 3D domain decomposition of simulation space with 3-stage communication pattern */
    Dist( system, mpi_data, workspace->scratch[5], buf_type, mpi_type );

    sHipMemcpyAsync( (void *) x, workspace->scratch[5], sizeof(real) * n,
            hipMemcpyHostToDevice, s, __FILE__, __LINE__ );
#else
    /* exploit 3D domain decomposition of simulation space with 3-stage communication pattern */
    GPU_Dist( system, workspace, mpi_data, x, buf_type, mpi_type, block_size, s );
#endif
}


/* Local arithmetic portion of sparse matrix-dense vector multiplication Ax = b
 *
 * control:
 * A: sparse matrix, 1D partitioned row-wise
 * x: dense vector
 * b (output): dense vector
 * n: number of entries in b
 * s: GPU stream
 */
static void Sparse_MatVec_local( control_params const * const control,
        sparse_matrix const * const A, real const * const x,
        real * const b, int n, hipStream_t s )
{
    int blocks;

    if ( A->format == SYM_HALF_MATRIX )
    {
        /* half-format requires entries of b be initialized to zero */
        sHipMemsetAsync( b, 0, sizeof(real) * n, s, __FILE__, __LINE__ );

        /* 1 thread per row implementation */
//        k_sparse_matvec_half_csr <<< control->blocks_n, control->gpu_block_size, 0, s >>>
//            ( A->start, A->end, A->j, A->val, x, b, A->n );

        blocks = (A->n * WARP_SIZE / control->gpu_block_size)
            + (A->n * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

        /* WARP_SIZE threads per row implementation
         * using registers to accumulate partial row sums */
        k_sparse_matvec_half_opt_csr <<< blocks, control->gpu_block_size,
                                     sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
             ( A->start, A->end, A->j, A->val, x, b, A->n );
    }
    else if ( A->format == SYM_FULL_MATRIX || A->format == FULL_MATRIX )
    {
        /* 1 thread per row implementation */
//        k_sparse_matvec_full_csr <<< control->blocks_n, control->gpu_block_size, 0, s >>>
//             ( A->start, A->end, A->j, A->val, x, b, A->n );

        blocks = ((A->n * WARP_SIZE) / control->gpu_block_size)
            + (((A->n * WARP_SIZE) % control->gpu_block_size) == 0 ? 0 : 1);

        /* WARP_SIZE threads per row implementation
         * using registers to accumulate partial row sums */
        float * const vf = CM_Float_Vals( control, A, s );

        if ( vf != NULL )
        {
            k_sparse_matvec_full_opt_csr_f <<< blocks, control->gpu_block_size,
                                         sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
                 ( A->start, A->end, A->j, vf, x, b, A->n );
        }
        else
        {
            k_sparse_matvec_full_opt_csr <<< blocks, control->gpu_block_size,
                                         sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
                 ( A->start, A->end, A->j, A->val, x, b, A->n );
        }
    }
    hipCheckError( );
}


/* Communications for collecting the distributed partial sums
 * in the sparse matrix-dense vector multiplication Ax = b.
 * Specifically, b contains the distributed partial sums
 * (and hence has the same number of entries as x).
 *
 * system:
 * mpi_data:
 * mat_format: storage type of sparse matrix A
 * b: dense vector (device)
 * n1: number of entries in x
 * n2: number of entries in b (at output)
 * buf_type: data structure type for b
 * mpi_type: MPI_Datatype struct for communications
 * block_size: GPU threads per block
 * s: GPU stream
 */
static void Sparse_MatVec_Comm_Part2( const reax_system * const system,
        storage * const workspace, mpi_datatypes * const mpi_data, int mat_format,
        void * const b, int n1, int n2, int buf_type, MPI_Datatype mpi_type,
        int block_size, hipStream_t s )
{
    /* reduction required for symmetric half matrix */
    if ( mat_format == SYM_HALF_MATRIX )
    {
#if !defined(GPU_DEVICE_PACK)
        sHipHostMallocCheck( &workspace->scratch[5], &workspace->scratch_size[5],
                sizeof(real) * n1, hipHostMallocPortable, TRUE, SAFE_ZONE,
                __FILE__, __LINE__ );

        sHipMemcpyAsync( workspace->scratch[5], b, sizeof(real) * n1,
                hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );

        hipStreamSynchronize( s );

        Coll( system, mpi_data, workspace->scratch[5], buf_type, mpi_type );

        sHipMemcpyAsync( b, workspace->scratch[5], sizeof(real) * n2,
                hipMemcpyHostToDevice, s, __FILE__, __LINE__ );
#else
        GPU_Coll( system, mpi_data, b, buf_type, mpi_type, block_size, s );
#endif
    }
}


/* sparse matrix, dense vector multiplication Ax = b
 *
 * system:
 * control:
 * data:
 * workspace: storage container for workspace structures
 * A: symmetric matrix,
 *    stored in CSR format
 * x: dense vector
 * n: number of entries in x
 * b (output): dense vector
 * s: GPU stream
 */
static void Sparse_MatVec( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        sparse_matrix const * const A, real const * const x,
        int n, real * const b, hipStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    Sparse_MatVec_Comm_Part1( system, workspace, mpi_data, x, n,
            REAL_PTR_TYPE, MPI_DOUBLE, control->gpu_block_size, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif

    Sparse_MatVec_local( control, A, x, b, n, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_spmv );
#endif

    Sparse_MatVec_Comm_Part2( system, workspace, mpi_data, A->format, b, n, A->n,
            REAL_PTR_TYPE, MPI_DOUBLE, control->gpu_block_size, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif
}


/* Apply left-sided preconditioning while solving M^{-1}AX = M^{-1}B
 *
 * system:
 * workspace: data struct containing matrices and vectors, stored in CSR
 * control: data struct containing parameters
 * data: struct containing timing simulation data (including performance data)
 * y: vector to which to apply preconditioning,
 *  specific to internals of iterative solver being used
 * x (output): preconditioned vector
 * fresh_pre: parameter indicating if this is a newly computed (fresh) preconditioner
 * side: used in determining how to apply preconditioner if the preconditioner is
 *  factorized as M = M_{1}M_{2} (e.g., incomplete LU, A \approx LU)
 * s: GPU stream
 *
 * Assumptions:
 *   Matrices have non-zero diagonals
 *   Each row of a matrix has at least one non-zero (i.e., no rows with all zeros) */
static void dual_apply_preconditioner( reax_system const * const system,
        storage * const workspace, control_params const * const control,
        simulation_data * const data, mpi_datatypes * const  mpi_data,
        rvec2 const * const y, rvec2 * const x, int fresh_pre, int side,
        hipStream_t s )
{
//    int i, si;

    switch ( control->cm_solver_pre_comp_type )
    {
        case NONE_PC:
            if ( x != y )
            {
                Vector_Copy_rvec2( x, y, system->n, GPU_ARG );
            }
            break;

        case JACOBI_PC:
            switch ( side )
            {
                case LEFT:
                    dual_jacobi_apply( workspace->d_workspace->Hdia_inv,
                            y, x, system->n, control->gpu_block_size, s );
                    break;

                case RIGHT:
                    if ( x != y )
                    {
                        Vector_Copy_rvec2( x, y, system->n, GPU_ARG );
                    }
                    break;
            }
            break;

        case SAI_PC:
            switch ( side )
            {
                case LEFT:
#if defined(NEUTRAL_TERRITORY)
                    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                            &workspace->d_workspace->H_app_inv,
                            y, H->NT, x, s );
#else
                    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                            &workspace->d_workspace->H_app_inv,
                            y, system->N, x, s );
#endif
                    break;

                case RIGHT:
                    if ( x != y )
                    {
                        Vector_Copy_rvec2( x, y, system->n, GPU_ARG );
                    }
                    break;
            }
            break;

        case ICHOLT_PC:
        case ILUT_PC:
        case ILUTP_PC:
            switch ( side )
            {
                case LEFT:
                    switch ( control->cm_solver_pre_app_type )
                    {
                        case TRI_SOLVE_PA:
//                            tri_solve( workspace->L, y, x, workspace->L->n, LOWER );
                            break;

                        case TRI_SOLVE_LEVEL_SCHED_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->L, y, x, workspace->L->n, LOWER, fresh_pre );
                            break;

                        case TRI_SOLVE_GC_PA:
//                            for ( i = 0; i < workspace->H->n; ++i )
//                            {
//                                workspace->y_p[i] = y[i];
//                            }
//
//                            permute_vector( workspace, workspace->y_p, workspace->H->n, FALSE, LOWER );
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->L, workspace->y_p, x, workspace->L->n, LOWER, fresh_pre );
                            break;

                        case JACOBI_ITER_PA:
//                            // construct D^{-1}_L
//                            if ( fresh_pre == TRUE )
//                            {
//                                for ( i = 0; i < workspace->L->n; ++i )
//                                {
//                                    si = workspace->L->start[i + 1] - 1;
//                                    workspace->Dinv_L[i] = 1.0 / workspace->L->val[si];
//                                }
//                            }
//
//                            jacobi_iter( workspace, workspace->L, workspace->Dinv_L,
//                                    y, x, LOWER, control->cm_solver_pre_app_jacobi_iters );
                            break;

                        default:
                            fprintf( stderr, "Unrecognized preconditioner application method. Terminating...\n" );
                            exit( INVALID_INPUT );
                            break;
                    }
                    break;

                case RIGHT:
                    switch ( control->cm_solver_pre_app_type )
                    {
                        case TRI_SOLVE_PA:
//                            tri_solve( workspace->U, y, x, workspace->U->n, UPPER );
                            break;

                        case TRI_SOLVE_LEVEL_SCHED_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->U, y, x, workspace->U->n, UPPER, fresh_pre );
                            break;

                        case TRI_SOLVE_GC_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->U, y, x, workspace->U->n, UPPER, fresh_pre );
//                            permute_vector( workspace, x, workspace->H->n, TRUE, UPPER );
                            break;

                        case JACOBI_ITER_PA:
//                            if ( fresh_pre == TRUE )
//                            {
//                                for ( i = 0; i < workspace->U->n; ++i )
//                                {
//                                    si = workspace->U->start[i];
//                                    workspace->Dinv_U[i] = 1.0 / workspace->U->val[si];
//                                }
//                            }
//
//                            jacobi_iter( workspace, workspace->U, workspace->Dinv_U,
//                                    y, x, UPPER, control->cm_solver_pre_app_jacobi_iters );
                            break;

                        default:
                            fprintf( stderr, "Unrecognized preconditioner application method. Terminating...\n" );
                            exit( INVALID_INPUT );
                            break;
                    }
                    break;
            }
            break;

            default:
                fprintf( stderr, "Unrecognized preconditioner computation method. Terminating...\n" );
                exit( INVALID_INPUT );
                break;
    }
}


/* Apply left-sided preconditioning while solving M^{-1}Ax = M^{-1}b
 *
 * system:
 * workspace: data struct containing matrices and vectors, stored in CSR
 * control: data struct containing parameters
 * data: struct containing timing simulation data (including performance data)
 * y: vector to which to apply preconditioning,
 *  specific to internals of iterative solver being used
 * x (output): preconditioned vector
 * fresh_pre: parameter indicating if this is a newly computed (fresh) preconditioner
 * side: used in determining how to apply preconditioner if the preconditioner is
 *  factorized as M = M_{1}M_{2} (e.g., incomplete LU, A \approx LU)
 * s: GPU stream
 *
 * Assumptions:
 *   Matrices have non-zero diagonals
 *   Each row of a matrix has at least one non-zero (i.e., no rows with all zeros) */
static void apply_preconditioner( reax_system const * const system,
        storage * const workspace, control_params const * const control,
        simulation_data * const data, mpi_datatypes * const  mpi_data,
        real const * const y, real * const x, int fresh_pre, int side,
        hipStream_t s )
{
//    int i, si;

    switch ( control->cm_solver_pre_comp_type )
    {
        case NONE_PC:
            if ( x != y )
            {
                Vector_Copy( x, y, system->n, GPU_ARG );
            }
            break;

        case JACOBI_PC:
            switch ( side )
            {
                case LEFT:
                    jacobi_apply( workspace->d_workspace->Hdia_inv,
                            y, x, system->n, control->gpu_block_size, s );
                    break;

                case RIGHT:
                    if ( x != y )
                    {
                        Vector_Copy( x, y, system->n, GPU_ARG );
                    }
                    break;
            }
            break;

        case SAI_PC:
            switch ( side )
            {
                case LEFT:
#if defined(NEUTRAL_TERRITORY)
                    Sparse_MatVec( system, control, data, workspace, mpi_data,
                            &workspace->d_workspace->H_app_inv,
                            y, H->NT, x, s );
#else
                    Sparse_MatVec( system, control, data, workspace, mpi_data,
                            &workspace->d_workspace->H_app_inv,
                            y, system->N, x, s );
#endif
                    break;

                case RIGHT:
                    if ( x != y )
                    {
                        Vector_Copy( x, y, system->n, GPU_ARG );
                    }
                    break;
            }
            break;

        case ICHOLT_PC:
        case ILUT_PC:
        case ILUTP_PC:
            switch ( side )
            {
                case LEFT:
                    switch ( control->cm_solver_pre_app_type )
                    {
                        case TRI_SOLVE_PA:
//                            tri_solve( workspace->L, y, x, workspace->L->n, LOWER );
                            break;

                        case TRI_SOLVE_LEVEL_SCHED_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->L, y, x, workspace->L->n, LOWER, fresh_pre );
                            break;

                        case TRI_SOLVE_GC_PA:
//                            for ( i = 0; i < workspace->H->n; ++i )
//                            {
//                                workspace->y_p[i] = y[i];
//                            }
//
//                            permute_vector( workspace, workspace->y_p, workspace->H->n, FALSE, LOWER );
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->L, workspace->y_p, x, workspace->L->n, LOWER, fresh_pre );
                            break;

                        case JACOBI_ITER_PA:
//                            // construct D^{-1}_L
//                            if ( fresh_pre == TRUE )
//                            {
//                                for ( i = 0; i < workspace->L->n; ++i )
//                                {
//                                    si = workspace->L->start[i + 1] - 1;
//                                    workspace->Dinv_L[i] = 1.0 / workspace->L->val[si];
//                                }
//                            }
//
//                            jacobi_iter( workspace, workspace->L, workspace->Dinv_L,
//                                    y, x, LOWER, control->cm_solver_pre_app_jacobi_iters );
                            break;

                        default:
                            fprintf( stderr, "Unrecognized preconditioner application method. Terminating...\n" );
                            exit( INVALID_INPUT );
                            break;
                    }
                    break;

                case RIGHT:
                    switch ( control->cm_solver_pre_app_type )
                    {
                        case TRI_SOLVE_PA:
//                            tri_solve( workspace->U, y, x, workspace->U->n, UPPER );
                            break;

                        case TRI_SOLVE_LEVEL_SCHED_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->U, y, x, workspace->U->n, UPPER, fresh_pre );
                            break;

                        case TRI_SOLVE_GC_PA:
//                            tri_solve_level_sched( (static_storage *) workspace,
//                                    workspace->U, y, x, workspace->U->n, UPPER, fresh_pre );
//                            permute_vector( workspace, x, workspace->H->n, TRUE, UPPER );
                            break;

                        case JACOBI_ITER_PA:
//                            if ( fresh_pre == TRUE )
//                            {
//                                for ( i = 0; i < workspace->U->n; ++i )
//                                {
//                                    si = workspace->U->start[i];
//                                    workspace->Dinv_U[i] = 1.0 / workspace->U->val[si];
//                                }
//                            }
//
//                            jacobi_iter( workspace, workspace->U, workspace->Dinv_U,
//                                    y, x, UPPER, control->cm_solver_pre_app_jacobi_iters );
                            break;

                        default:
                            fprintf( stderr, "Unrecognized preconditioner application method. Terminating...\n" );
                            exit( INVALID_INPUT );
                            break;
                    }
                    break;
            }
            break;

            default:
                fprintf( stderr, "Unrecognized preconditioner computation method. Terminating...\n" );
                exit( INVALID_INPUT );
                break;
    }
}


int GPU_dual_SDM( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    rvec2 tmp, alpha, sig, b_norm;
    real redux[4];
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->q2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r2, workspace->d_workspace->q2, fresh_pre, LEFT, s );
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->q2, workspace->d_workspace->d2, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Dot_local_rvec2( workspace, b, b, system->n, &redux[0], &redux[1], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->r2,
            workspace->d_workspace->d2, system->n, &redux[2], &redux[3], GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    b_norm[0] = SQRT( redux[0] );
    b_norm[1] = SQRT( redux[1] );
    sig[0] = redux[2];
    sig[1] = redux[3];

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        if ( SQRT(sig[0]) / b_norm[0] <= tol || SQRT(sig[1]) / b_norm[1] <= tol )
        {
            break;
        }

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d2, system->N, workspace->d_workspace->q2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        Dot_local_rvec2( workspace, workspace->d_workspace->r2,
                workspace->d_workspace->d2, system->n, &redux[0], &redux[1], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->d2,
                workspace->d_workspace->q2, system->n, &redux[2], &redux[3], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sig[0] = redux[0];
        sig[1] = redux[1];
        tmp[0] = redux[2];
        tmp[1] = redux[3];
        alpha[0] = sig[0] / tmp[0];
        alpha[1] = sig[1] / tmp[1];
        Vector_Add_rvec2( x, alpha[0], alpha[1], workspace->d_workspace->d2, system->n,
                GPU_ARG );
        Vector_Add_rvec2( workspace->d_workspace->r2, -1.0 * alpha[0], -1.0 * alpha[1],
                workspace->d_workspace->q2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->r2, workspace->d_workspace->q2, FALSE, LEFT, s );
        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->q2, workspace->d_workspace->d2, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif
    }

    if ( SQRT(sig[0]) / b_norm[0] <= tol && SQRT(sig[1]) / b_norm[1] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->t,
                workspace->d_workspace->x, 1, system->n, GPU_ARG );

        i += GPU_SDM( system, control, data, workspace, H,
                workspace->d_workspace->b_t, tol,
                workspace->d_workspace->t, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->t, 1, system->n, GPU_ARG );
    }
    else if ( SQRT(sig[1]) / b_norm[1] <= tol && SQRT(sig[0]) / b_norm[0] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->s,
                workspace->d_workspace->x, 0, system->n, GPU_ARG );

        i += GPU_SDM( system, control, data, workspace, H,
                workspace->d_workspace->b_s, tol,
                workspace->d_workspace->s, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->s, 0, system->n, GPU_ARG );
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual SDM convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", SQRT(sig[0]) / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", SQRT(sig[1]) / b_norm[1] );
    }

    return i;
}


/* Steepest Descent */
int GPU_SDM( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, real const * const b, real tol, real * const x,
        mpi_datatypes * const mpi_data, int fresh_pre, hipStream_t s )
{
    unsigned int i;
    int ret;
    real tmp, alpha, sig, b_norm;
    real redux[2];
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum( workspace->d_workspace->r, 1.0, b,
            -1.0, workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r, workspace->d_workspace->q, fresh_pre, LEFT, s );
    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->q, workspace->d_workspace->d, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    redux[0] = Dot_local( workspace, b, b, system->n, GPU_ARG );
    redux[1] = Dot_local( workspace, workspace->d_workspace->r,
            workspace->d_workspace->d, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    b_norm = SQRT( redux[0] );
    sig = redux[1];

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters && SQRT(sig) / b_norm > tol; ++i )
    {
        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d, system->N, workspace->d_workspace->q, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        redux[0] = Dot_local( workspace, workspace->d_workspace->r,
                workspace->d_workspace->d, system->n, GPU_ARG );
        redux[1] = Dot_local( workspace, workspace->d_workspace->d,
                workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sig = redux[0];
        tmp = redux[1];
        alpha = sig / tmp;
        Vector_Add( x, alpha, workspace->d_workspace->d, system->n, GPU_ARG );
        Vector_Add( workspace->d_workspace->r, -1.0 * alpha,
                workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->r, workspace->d_workspace->q, FALSE, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->q, workspace->d_workspace->d, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: SDM convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error: %e\n", SQRT(sig) / b_norm );
    }

    return i;
}


/* Fused portion of one dual CG iteration with the Jacobi preconditioner:
 *   x = x + alpha * d,  r = r - alpha * q,  q = p = Hdia_inv * r,
 *   sums = { r.p (s), r.p (t), p.p (s), p.p (t) }
 * Each block sums its entries in a fixed order and adds its partial sums
 * to the four accumulators atomically. */
GPU_GLOBAL void k_dual_cg_fused_update( rvec2 * const x, rvec2 * const r,
        rvec2 * const q, rvec2 * const p, rvec2 const * const d,
        real const * const Hdia_inv, real a0, real a1, real * const sums, int n )
{
    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, p0, p1, s0, s1, s2, s3;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        x[i][0] += a0 * d[i][0];
        x[i][1] += a1 * d[i][1];
        r0 = r[i][0] - a0 * q[i][0];
        r1 = r[i][1] - a1 * q[i][1];
        r[i][0] = r0;
        r[i][1] = r1;
        p0 = Hdia_inv[i] * r0;
        p1 = Hdia_inv[i] * r1;
        q[i][0] = p0;
        q[i][1] = p1;
        p[i][0] = p0;
        p[i][1] = p1;
        sdata[4 * threadIdx.x] = r0 * p0;
        sdata[4 * threadIdx.x + 1] = r1 * p1;
        sdata[4 * threadIdx.x + 2] = p0 * p0;
        sdata[4 * threadIdx.x + 3] = p1 * p1;
    }
    else
    {
        sdata[4 * threadIdx.x] = 0.0;
        sdata[4 * threadIdx.x + 1] = 0.0;
        sdata[4 * threadIdx.x + 2] = 0.0;
        sdata[4 * threadIdx.x + 3] = 0.0;
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        s0 = 0.0;
        s1 = 0.0;
        s2 = 0.0;
        s3 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[4 * j];
            s1 += sdata[4 * j + 1];
            s2 += sdata[4 * j + 2];
            s3 += sdata[4 * j + 3];
        }
        atomicAdd( &sums[0], s0 );
        atomicAdd( &sums[1], s1 );
        atomicAdd( &sums[2], s2 );
        atomicAdd( &sums[3], s3 );
    }
}


static void Dual_CG_Fused_Update( storage * const workspace, rvec2 * const x,
        rvec2 const alpha, int n, real * const redux, int block_size, hipStream_t s )
{
    int blocks;
    real *sums;

    sHipCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * 4, __FILE__, __LINE__ );
    sums = (real *) workspace->d_workspace->scratch[5];
    sHipMemsetAsync( sums, 0, sizeof(real) * 4, s, __FILE__, __LINE__ );

    blocks = (n + block_size - 1) / block_size;

    k_dual_cg_fused_update <<< blocks, block_size, sizeof(real) * 4 * block_size, s >>>
        ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
          workspace->d_workspace->p2, workspace->d_workspace->d2,
          workspace->d_workspace->Hdia_inv, alpha[0], alpha[1], sums, n );
    hipCheckError( );

    sHipMemcpyAsync( redux, sums, sizeof(real) * 4, hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );
}


/* FSAI preconditioned CG, part 1: x += alpha d, r -= alpha q (if upd), p = 0,
 * sums[2..3] = |D^{-1} r|^2 (the norm of the stopping test, as with Jacobi) */
GPU_GLOBAL void k_dual_fsai_update( rvec2 * const x, rvec2 * const r,
        rvec2 const * const q, rvec2 * const p, rvec2 const * const d,
        real const * const Hdia_inv, real a0, real a1, int upd, real * const sums, int n )
{
    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, s0, s1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        r0 = r[i][0];
        r1 = r[i][1];
        if ( upd == TRUE )
        {
            x[i][0] += a0 * d[i][0];
            x[i][1] += a1 * d[i][1];
            r0 -= a0 * q[i][0];
            r1 -= a1 * q[i][1];
            r[i][0] = r0;
            r[i][1] = r1;
        }
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        sdata[2 * threadIdx.x] = r0 * r0;
        sdata[2 * threadIdx.x + 1] = r1 * r1;
    }
    else
    {
        sdata[2 * threadIdx.x] = 0.0;
        sdata[2 * threadIdx.x + 1] = 0.0;
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        s0 = 0.0;
        s1 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[2 * j];
            s1 += sdata[2 * j + 1];
        }
        atomicAdd( &sums[2], s0 );
        atomicAdd( &sums[3], s1 );
    }
}


/* mgpu step 151 (PUREMD_QEQ_GHOST_X, PUREMD_CG_LAZY): the vector updates of
 * k_dual_fsai_update (same expressions for the native atoms) with
 *  - the sums of the updated x of the native atoms in sums[4..5] (u = sum s / sum t
 *    then needs no reduction of its own after the solve), and
 *  - x of the ghost atoms (entries n to ng - 1) moved along the same direction: their d
 *    was received for the product A d, so x stays equal to the owner's x without an
 *    exchange (ng == n: native atoms only).
 * sums[2..3] = |D^{-1} r|^2 as in k_dual_fsai_update; p = 0 */
GPU_GLOBAL void k_dual_fsai_update_xs( rvec2 * const x, rvec2 * const r,
        rvec2 const * const q, rvec2 * const p, rvec2 const * const d,
        real const * const Hdia_inv, real a0, real a1, real * const sums, int n, int ng )
{
    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, s0, s1, s2, s3;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[4 * threadIdx.x] = 0.0;
    sdata[4 * threadIdx.x + 1] = 0.0;
    sdata[4 * threadIdx.x + 2] = 0.0;
    sdata[4 * threadIdx.x + 3] = 0.0;

    if ( i < n )
    {
        r0 = r[i][0];
        r1 = r[i][1];
        x[i][0] += a0 * d[i][0];
        x[i][1] += a1 * d[i][1];
        r0 -= a0 * q[i][0];
        r1 -= a1 * q[i][1];
        r[i][0] = r0;
        r[i][1] = r1;
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        sdata[4 * threadIdx.x] = r0 * r0;
        sdata[4 * threadIdx.x + 1] = r1 * r1;
        sdata[4 * threadIdx.x + 2] = x[i][0];
        sdata[4 * threadIdx.x + 3] = x[i][1];
    }
    else if ( i < ng )
    {
        x[i][0] += a0 * d[i][0];
        x[i][1] += a1 * d[i][1];
    }

    __syncthreads( );

    if ( threadIdx.x == 0 && blockIdx.x * blockDim.x < n )
    {
        s0 = 0.0;
        s1 = 0.0;
        s2 = 0.0;
        s3 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[4 * j];
            s1 += sdata[4 * j + 1];
            s2 += sdata[4 * j + 2];
            s3 += sdata[4 * j + 3];
        }
        atomicAdd( &sums[2], s0 );
        atomicAdd( &sums[3], s1 );
        atomicAdd( &sums[4], s2 );
        atomicAdd( &sums[5], s3 );
    }
}


/* part 2: t = G r (one thread per row), sums[0..1] = t.t = r.(G^T G r) */
GPU_GLOBAL void k_dual_fsai_gather( int const * const col, real const * const val,
        int K, rvec2 const * const r, rvec2 * const t, real * const sums, int n )
{
    extern __shared__ real sdata[];
    int i, j, k, c;
    real v, t0, t1, s0, s1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        t0 = 0.0;
        t1 = 0.0;
        for ( k = 0; k < K; ++k )
        {
            v = val[(size_t) k * n + i];
            if ( v != 0.0 )
            {
                c = col[(size_t) k * n + i];
                t0 += v * r[c][0];
                t1 += v * r[c][1];
            }
        }
        t[i][0] = t0;
        t[i][1] = t1;
        sdata[2 * threadIdx.x] = t0 * t0;
        sdata[2 * threadIdx.x + 1] = t1 * t1;
    }
    else
    {
        sdata[2 * threadIdx.x] = 0.0;
        sdata[2 * threadIdx.x + 1] = 0.0;
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        s0 = 0.0;
        s1 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[2 * j];
            s1 += sdata[2 * j + 1];
        }
        atomicAdd( &sums[0], s0 );
        atomicAdd( &sums[1], s1 );
    }
}


/* part 2 with the rows of ghost atoms (gpu_fsai_xr == 2, mgpu step 151): t = G r for
 * all rows stored (native and ghost atoms, column-major with stride rows; a row marked
 * with column -1 in entry 0 is not needed and is skipped, its t is never read),
 * sums[0..1] = t.t over the n native rows only */
GPU_GLOBAL void k_dual_fsai_gather_gr( int const * const col, real const * const val,
        int K, rvec2 const * const r, rvec2 * const t, real * const sums, int rows, int n )
{
    extern __shared__ real sdata[];
    int i, j, k, c;
    real v, t0, t1, s0, s1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[2 * threadIdx.x] = 0.0;
    sdata[2 * threadIdx.x + 1] = 0.0;
    if ( i < rows && col[i] >= 0 )
    {
        t0 = 0.0;
        t1 = 0.0;
        for ( k = 0; k < K; ++k )
        {
            v = val[(size_t) k * rows + i];
            if ( v != 0.0 )
            {
                c = col[(size_t) k * rows + i];
                t0 += v * r[c][0];
                t1 += v * r[c][1];
            }
        }
        t[i][0] = t0;
        t[i][1] = t1;
        if ( i < n )
        {
            sdata[2 * threadIdx.x] = t0 * t0;
            sdata[2 * threadIdx.x + 1] = t1 * t1;
        }
    }

    __syncthreads( );

    /* blocks of ghost rows only add nothing */
    if ( threadIdx.x == 0 && blockIdx.x * blockDim.x < n )
    {
        s0 = 0.0;
        s1 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[2 * j];
            s1 += sdata[2 * j + 1];
        }
        atomicAdd( &sums[0], s0 );
        atomicAdd( &sums[1], s1 );
    }
}


/* part 3: p += G^T t (p zeroed in part 1) */
GPU_GLOBAL void k_dual_fsai_scatter( int const * const col, real const * const val,
        int K, rvec2 const * const t, rvec2 * const p, int n )
{
    int i, k, c;
    real v, t0, t1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    t0 = t[i][0];
    t1 = t[i][1];
    for ( k = 0; k < K; ++k )
    {
        v = val[(size_t) k * n + i];
        if ( v != 0.0 )
        {
            c = col[(size_t) k * n + i];
            atomicAdd( &p[c][0], v * t0 );
            atomicAdd( &p[c][1], v * t1 );
        }
    }
}


/* Transposed copy of the FSAI factor
 *
 * k_dual_fsai_scatter computes p += G^T t from the rows of G with two atomic adds
 * per entry, and nearly every one of them goes to a cache line of its own. On GPUs
 * that serve an atomic add from memory (seen on AMD MI300A, see GPU_NB_F_SOA in
 * gpu_nonbonded.cu) the scatter then costs more than twice the product with G.
 * With GPU_FSAI_TRANSPOSE the rows of G^T are stored whenever G is built (after a
 * neighbor rebuild), column-major like G: entry k of row c at [k * rows + c],
 * fsai_tcnt[c] entries, and the product with G^T is a gather without atomic adds
 * (k_dual_fsai_tgather).
 * Default: on for the AMD backend of HIP (measured on MI300A only), off elsewhere. */
/* same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026) */
#ifndef GPU_FSAI_TRANSPOSE
  #define GPU_FSAI_TRANSPOSE (1)
#endif
static int *fsai_tcnt = NULL;
static int *fsai_tcol = NULL;
static real *fsai_tval = NULL;
static size_t fsai_tcnt_size = 0, fsai_tcol_size = 0, fsai_tval_size = 0;
static int *d_fsai_tmax = NULL;
static int *fsai_tmax_pinned = NULL;
/* rows of the transposed copy, and TRUE if it matches the current factor */
static int fsai_trows = 0;
static int fsai_t_ok = FALSE;


/* number of entries of every column of G below rows: cnt[c] (zeroed before) */
GPU_GLOBAL void k_fsai_t_count( int const * const col, real const * const val,
        int K, int n, int * const cnt, int rows )
{
    int i, k, c;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    for ( k = 0; k < K; ++k )
    {
        if ( val[(size_t) k * n + i] != 0.0 )
        {
            c = col[(size_t) k * n + i];
            if ( c < rows )
            {
                atomicAdd( &cnt[c], 1 );
            }
        }
    }
}


/* largest entry of v[0..n), all at least 0, into *out (zeroed before) */
GPU_GLOBAL void k_fsai_t_max( int const * const v, int n, int * const out )
{
    extern __shared__ int smax[];
    int i, j, m;

    i = blockIdx.x * blockDim.x + threadIdx.x;
    smax[threadIdx.x] = (i < n) ? v[i] : 0;

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        m = 0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            if ( smax[j] > m )
            {
                m = smax[j];
            }
        }
        atomicMax( out, m );
    }
}


/* rows of G^T: entry (i, c) of G with c below rows becomes the next entry of row c
 * (cnt zeroed before; afterwards cnt[c] is the number of entries of row c) */
GPU_GLOBAL void k_fsai_t_fill( int const * const col, real const * const val,
        int K, int n, int * const cnt, int * const tcol, real * const tval, int rows )
{
    int i, k, c, slot;
    real v;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    for ( k = 0; k < K; ++k )
    {
        v = val[(size_t) k * n + i];
        if ( v != 0.0 )
        {
            c = col[(size_t) k * n + i];
            if ( c < rows )
            {
                slot = atomicAdd( &cnt[c], 1 );
                tcol[(size_t) slot * rows + c] = i;
                tval[(size_t) slot * rows + c] = v;
            }
        }
    }
}


/* part 3 from the transposed copy: p += G^T t, one thread per row of G^T */
GPU_GLOBAL void k_dual_fsai_tgather( int const * const tcnt, int const * const tcol,
        real const * const tval, rvec2 const * const t, rvec2 * const p, int rows )
{
    int c, i, k, m;
    real v, p0, p1;

    c = blockIdx.x * blockDim.x + threadIdx.x;

    if ( c >= rows )
    {
        return;
    }

    m = tcnt[c];
    p0 = 0.0;
    p1 = 0.0;
    for ( k = 0; k < m; ++k )
    {
        i = tcol[(size_t) k * rows + c];
        v = tval[(size_t) k * rows + c];
        p0 += v * t[i][0];
        p1 += v * t[i][1];
    }

    if ( m > 0 )
    {
        p[c][0] += p0;
        p[c][1] += p1;
    }
}


/* Builds the transposed copy of the factor that k_fsai_build_warp has just been
 * launched for on stream s (n rows, K entries per row): the rows of G^T of the columns
 * below rows. rows is at least n when every column gets its row, and below n when G
 * holds rows of ghost atoms and only the native columns are needed (gpu_fsai_xr == 2,
 * mgpu step 151). Waits for the stream: the number of entries per row of G^T sizes
 * the arrays. */
void GPU_Fsai_Transpose( int n, int rows, int K, int block_size, hipStream_t s )
{
    fsai_t_ok = FALSE;

#if GPU_FSAI_TRANSPOSE
    int blocks, tK;

    if ( n <= 0 || rows <= 0 )
    {
        return;
    }

    if ( fsai_tmax_pinned == NULL )
    {
        sHipMalloc( (void **) &d_fsai_tmax, sizeof(int), __FILE__, __LINE__ );
        hipHostMalloc( (void **) &fsai_tmax_pinned, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );
        hipCheckError( );
    }
    sHipCheckMalloc( (void **) &fsai_tcnt, &fsai_tcnt_size, sizeof(int) * rows,
            __FILE__, __LINE__ );

    blocks = (n + block_size - 1) / block_size;

    sHipMemsetAsync( fsai_tcnt, 0, sizeof(int) * rows, s, __FILE__, __LINE__ );
    sHipMemsetAsync( d_fsai_tmax, 0, sizeof(int), s, __FILE__, __LINE__ );
    k_fsai_t_count <<< blocks, block_size, 0, s >>>
        ( gpu_fsai_col, gpu_fsai_val, K, n, fsai_tcnt, rows );
    k_fsai_t_max <<< (rows + block_size - 1) / block_size, block_size,
                 sizeof(int) * block_size, s >>>
        ( fsai_tcnt, rows, d_fsai_tmax );
    hipCheckError( );
    sHipMemcpyAsync( fsai_tmax_pinned, d_fsai_tmax, sizeof(int), hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );
    tK = *fsai_tmax_pinned;

    if ( tK < 1 )
    {
        return;
    }

    sHipCheckMalloc( (void **) &fsai_tcol, &fsai_tcol_size, sizeof(int) * (size_t) tK * rows,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &fsai_tval, &fsai_tval_size, sizeof(real) * (size_t) tK * rows,
            __FILE__, __LINE__ );
    sHipMemsetAsync( fsai_tcnt, 0, sizeof(int) * rows, s, __FILE__, __LINE__ );
    k_fsai_t_fill <<< blocks, block_size, 0, s >>>
        ( gpu_fsai_col, gpu_fsai_val, K, n, fsai_tcnt, fsai_tcol, fsai_tval, rows );
    hipCheckError( );

    fsai_trows = rows;
    fsai_t_ok = TRUE;
#endif
}


/* p += G^T t (t: n rows): the gather over the transposed copy if there is one, else
 * the scatter over the rows of G */
static void Dual_FSAI_GT( rvec2 const * const t, rvec2 * const p, int n, int block_size,
        hipStream_t s )
{
    if ( fsai_t_ok == TRUE )
    {
        k_dual_fsai_tgather <<< (fsai_trows + block_size - 1) / block_size, block_size, 0, s >>>
            ( fsai_tcnt, fsai_tcol, fsai_tval, t, p, fsai_trows );
    }
    else if ( gpu_fsai_xr == 2 )
    {
        /* rows of ghost atoms: only the transposed copy has the native columns alone
         * (none without native atoms) */
        if ( n > 0 )
        {
            fprintf( stderr, "[ERROR] PUREMD_FSAI_XRANK=2 needs the transposed copy of the FSAI factor (GPU_FSAI_TRANSPOSE)\n" );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }
    }
    else
    {
        k_dual_fsai_scatter <<< (n + block_size - 1) / block_size, block_size, 0, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, t, p, n );
    }
}


/* vector updates (if upd), p = G^T G r and the sums r.p and |D^{-1} r|^2 */
static void Dual_FSAI_Step( reax_system const * const system,
        mpi_datatypes * const mpi_data, storage * const workspace, rvec2 * const x,
        rvec2 const alpha, int upd, int n, real * const redux, int block_size,
        hipStream_t s )
{
    int blocks;
    real *sums;

    sHipCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * 4, __FILE__, __LINE__ );
    sums = (real *) workspace->d_workspace->scratch[5];
    sHipMemsetAsync( sums, 0, sizeof(real) * 4, s, __FILE__, __LINE__ );

    blocks = (n + block_size - 1) / block_size;

    k_dual_fsai_update <<< blocks, block_size, sizeof(real) * 2 * block_size, s >>>
        ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
          workspace->d_workspace->p2, workspace->d_workspace->d2,
          workspace->d_workspace->Hdia_inv, alpha[0], alpha[1], upd, sums, n );
    if ( gpu_fsai_xr == TRUE && system->N > n )
    {
        /* columns of other ranks (mgpu step 3a): ghost entries of r, zero ghost p */
        GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2,
                RVEC2_PTR_TYPE, block_size, s );
        sHipMemsetAsync( &workspace->d_workspace->p2[n], 0,
                sizeof(rvec2) * (system->N - n), s, __FILE__, __LINE__ );
    }
    if ( gpu_fsai_xr == 2 )
    {
        /* rows of ghost atoms (mgpu step 151): the ghost entries of r are all that
         * other ranks have to send; t of the ghost rows is computed here, so p of the
         * native atoms is complete without a Coll */
        if ( system->N > n )
        {
            GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2,
                    RVEC2_PTR_TYPE, block_size, s );
        }
        k_dual_fsai_gather_gr <<< (gpu_fsai_rows + block_size - 1) / block_size, block_size,
                              sizeof(real) * 2 * block_size, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
              workspace->d_workspace->q2, sums, gpu_fsai_rows, n );
    }
    else
    {
        k_dual_fsai_gather <<< blocks, block_size, sizeof(real) * 2 * block_size, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
              workspace->d_workspace->q2, sums, n );
    }
    Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2, n, block_size, s );
    hipCheckError( );

    if ( gpu_fsai_xr == TRUE && system->N > n )
    {
        GPU_Halo_Coll_Rvec2( system, mpi_data, workspace->d_workspace->p2, block_size, s );
    }
    sHipMemcpyAsync( redux, sums, sizeof(real) * 4, hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );
}


/* GPU_MATVEC_DOT_FUSED: in k_dual_matvec_dot every block adds its part of the
 * dot product to one address with atomic adds (2 adds per block, a block holds
 * gpu_block_size / WARP_SIZE rows). Where atomic adds to one cache line are
 * served one after the other by memory (AMD GPUs: about 9 ns per add on MI300A,
 * against about 1 ns on NVIDIA H200), these adds cost as much as the product
 * itself, and the plain product followed by k_dual_dot_dev (one block per
 * gpu_block_size rows) is faster.
 * Default: fused, except on the AMD backend of HIP (measured on MI300A only). */
/* same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026); the fused kernel gains at most 0.6% on H200 alone */
#ifndef GPU_MATVEC_DOT_FUSED
  #define GPU_MATVEC_DOT_FUSED (0)
#endif


/* step 55: matrix-vector product b = A x with the dot product x.b
 * accumulated on the device (dq += x.b, per block one atomic add) */
template <typename VT>
GPU_GLOBAL void k_dual_matvec_dot( int const * const row_ptr_start,
        int const * const row_ptr_end, int const * const col_ind, VT const * const vals,
        rvec2 const * const x, rvec2 * const b, real * const dq, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    __shared__ real sd[2 * 32];
    int pj, si, ei, warp_id, lane_id, w, itr, j, col_ind_l;
    real vals_l, s0, s1;
    rvec2 sum;

    warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / warpSize;
    lane_id = threadIdx.x % warpSize;
    w = threadIdx.x / warpSize;
    sum[0] = 0.0;
    sum[1] = 0.0;

    if ( warp_id < n )
    {
        si = row_ptr_start[warp_id];
        ei = row_ptr_end[warp_id];

        /* partial sums per thread */
        pj = si + lane_id;
        for ( itr = 0; itr < (ei - si + warpSize - 1) / warpSize; ++itr )
        {
            if ( pj < ei )
            {
                vals_l = vals[pj];
                col_ind_l = col_ind[pj];

                sum[0] += vals_l * x[col_ind_l][0];
                sum[1] += vals_l * x[col_ind_l][1];
            }

            pj += warpSize;
        }
    }

    sum[0] = hipcub::WarpReduce<double>(temp_storage[w]).Sum(sum[0]);
    sum[1] = hipcub::WarpReduce<double>(temp_storage[w]).Sum(sum[1]);

    if ( lane_id == 0 )
    {
        if ( warp_id < n )
        {
            b[warp_id][0] = sum[0];
            b[warp_id][1] = sum[1];
            sd[2 * w] = sum[0] * x[warp_id][0];
            sd[2 * w + 1] = sum[1] * x[warp_id][1];
        }
        else
        {
            sd[2 * w] = 0.0;
            sd[2 * w + 1] = 0.0;
        }
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        s0 = 0.0;
        s1 = 0.0;
        for ( j = 0; j < (int) (blockDim.x / warpSize); ++j )
        {
            s0 += sd[2 * j];
            s1 += sd[2 * j + 1];
        }
        atomicAdd( &dq[0], s0 );
        atomicAdd( &dq[1], s1 );
    }
}


/* Sum of the partial sums of the threads of a block (nv per thread, value v
 * of thread t in sdata[nv * t + v]); afterwards the sums are in
 * sdata[0 .. nv - 1]. All threads of the block call it after a
 * __syncthreads( ). Pairwise over the threads in log2(block size) rounds;
 * GPU_SUM_TREE 0: thread 0 adds them up one after the other. */
#ifndef GPU_SUM_TREE
  #define GPU_SUM_TREE (1)
#endif

GPU_DEVICE static inline void block_sums( real * const sdata, int nv )
{
#if GPU_SUM_TREE
    int w, h, v;

    for ( w = blockDim.x; w > 1; w = h )
    {
        h = (w + 1) / 2;
        if ( (int) threadIdx.x < w / 2 )
        {
            for ( v = 0; v < nv; ++v )
            {
                sdata[nv * threadIdx.x + v] += sdata[nv * (threadIdx.x + h) + v];
            }
        }
        __syncthreads( );
    }
#else
    int j, v;

    if ( threadIdx.x == 0 )
    {
        for ( j = 1; j < (int) blockDim.x; ++j )
        {
            for ( v = 0; v < nv; ++v )
            {
                sdata[v] += sdata[nv * j + v];
            }
        }
    }
#endif
}


/* step 55: out[0..1] += a.b (both components), result stays on the device */
GPU_GLOBAL void k_dual_dot_dev( rvec2 const * const a, rvec2 const * const b,
        real * const out, int n )
{
    extern __shared__ real sdata[];
    int i;
    real s0, s1;

    /* the threads stride over the entries, so any number of blocks covers
     * them (see GPU_SUM_BLOCKS) */
    s0 = 0.0;
    s1 = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        s0 += a[i][0] * b[i][0];
        s1 += a[i][1] * b[i][1];
    }
    sdata[2 * threadIdx.x] = s0;
    sdata[2 * threadIdx.x + 1] = s1;

    __syncthreads( );

    block_sums( sdata, 2 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &out[0], sdata[0] );
        atomicAdd( &out[1], sdata[1] );
    }
}


/* step 55: k_dual_fsai_update with the step lengths taken from the device:
 * alpha = sc[0..1] / sc[2..3] (r.p of the previous iteration over d.q),
 * rn_out[0..1] += |D^{-1} r|^2, xs_out[0..1] += sum of the entries of x */
GPU_GLOBAL void k_dual_fsai_update_dev( rvec2 * const x, rvec2 * const r,
        rvec2 const * const q, rvec2 * const p, rvec2 const * const d,
        real const * const Hdia_inv, real const * const sc, int upd,
        real * const rn_out, real * const xs_out, int n, int ng )
{
    extern __shared__ real sdata[];
    int i;
    real r0, r1, x0, x1, s0, s1, s2, s3, a0, a1;

    /* the threads stride over the entries, see GPU_SUM_BLOCKS */
    s0 = 0.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    a0 = 0.0;
    a1 = 0.0;
    if ( upd == TRUE )
    {
        a0 = sc[0] / sc[2];
        a1 = sc[1] / sc[3];
    }
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        r0 = r[i][0];
        r1 = r[i][1];
        x0 = x[i][0];
        x1 = x[i][1];
        if ( upd == TRUE )
        {
            x0 += a0 * d[i][0];
            x1 += a1 * d[i][1];
            x[i][0] = x0;
            x[i][1] = x1;
            r0 -= a0 * q[i][0];
            r1 -= a1 * q[i][1];
            r[i][0] = r0;
            r[i][1] = r1;
        }
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        s2 += x0;
        s3 += x1;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s0 += r0 * r0;
        s1 += r1 * r1;
    }
    /* mgpu step 151 (PUREMD_QEQ_GHOST_X): x of the ghost atoms along the same direction
     * (ng == n: none) */
    if ( upd == TRUE )
    {
        for ( i = n + blockIdx.x * blockDim.x + threadIdx.x; i < ng; i += gridDim.x * blockDim.x )
        {
            x[i][0] += a0 * d[i][0];
            x[i][1] += a1 * d[i][1];
        }
    }
    sdata[4 * threadIdx.x] = s0;
    sdata[4 * threadIdx.x + 1] = s1;
    sdata[4 * threadIdx.x + 2] = s2;
    sdata[4 * threadIdx.x + 3] = s3;

    __syncthreads( );

    block_sums( sdata, 4 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &rn_out[0], sdata[0] );
        atomicAdd( &rn_out[1], sdata[1] );
        atomicAdd( &xs_out[0], sdata[2] );
        atomicAdd( &xs_out[1], sdata[3] );
    }
}


/* step 55: d = p + beta d with beta = sig_new / sig_old read on the device */
GPU_GLOBAL void k_dual_cg_dir_dev( rvec2 * const d, rvec2 const * const p,
        real const * const sig_old, real const * const sig_new, int n )
{
    int i;
    real b0, b1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( sig_old == NULL )
    {
        d[i][0] = p[i][0];
        d[i][1] = p[i][1];
        return;
    }

    b0 = sig_new[0] / sig_old[0];
    b1 = sig_new[1] / sig_old[1];
    d[i][0] = 1.0 * p[i][0] + b0 * d[i][0];
    d[i][1] = 1.0 * p[i][1] + b1 * d[i][1];
}


/* Blocks of the kernels that only stream over vectors and add a sum to one
 * address (k_dual_dot_dev, k_dual_fsai_update_dev, k_dual_cg_init_dev). Every
 * block ends with atomic adds to that address, and adds to one address are
 * served one after the other (about 9 ns each on AMD MI300A, 1 to 3 ns on
 * NVIDIA), so with one block per gpu_block_size entries the adds cost more
 * than the vector work. The threads of these kernels stride over the entries,
 * and at most GPU_SUM_BLOCKS blocks are launched. */
#ifndef GPU_SUM_BLOCKS
  #define GPU_SUM_BLOCKS (64)
#endif
#define SUM_BLOCKS( b ) (((b) < (GPU_SUM_BLOCKS)) ? (b) : (GPU_SUM_BLOCKS))


/* start of the chained CG in one kernel: r = b - q (q = A x), p = 0,
 * bb_out[0..1] += b.b, rn_out[0..1] += |D^{-1} r|^2,
 * xs_out[0..1] += sum of the entries of x */
GPU_GLOBAL void k_dual_cg_init_dev( rvec2 const * const b, rvec2 const * const q,
        rvec2 const * const x, rvec2 * const r, rvec2 * const p,
        real const * const Hdia_inv, real * const bb_out, real * const rn_out,
        real * const xs_out, int n )
{
    extern __shared__ real sdata[];
    int i;
    real r0, r1, s0, s1, s2, s3, s4, s5;

    s0 = 0.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    s4 = 0.0;
    s5 = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        r0 = 1.0 * b[i][0] + -1.0 * q[i][0];
        r1 = 1.0 * b[i][1] + -1.0 * q[i][1];
        r[i][0] = r0;
        r[i][1] = r1;
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        s0 += b[i][0] * b[i][0];
        s1 += b[i][1] * b[i][1];
        s4 += x[i][0];
        s5 += x[i][1];
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s2 += r0 * r0;
        s3 += r1 * r1;
    }
    sdata[6 * threadIdx.x] = s0;
    sdata[6 * threadIdx.x + 1] = s1;
    sdata[6 * threadIdx.x + 2] = s2;
    sdata[6 * threadIdx.x + 3] = s3;
    sdata[6 * threadIdx.x + 4] = s4;
    sdata[6 * threadIdx.x + 5] = s5;

    __syncthreads( );

    block_sums( sdata, 6 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &bb_out[0], sdata[0] );
        atomicAdd( &bb_out[1], sdata[1] );
        atomicAdd( &rn_out[0], sdata[2] );
        atomicAdd( &rn_out[1], sdata[3] );
        atomicAdd( &xs_out[0], sdata[4] );
        atomicAdd( &xs_out[1], sdata[5] );
    }
}


/* k_dual_fsai_tgather followed by the direction update of the first n rows in
 * the same kernel: p += G^T t, then d = p + beta d with beta = sig_new / sig_old
 * read on the device (sig_old NULL: d = p) */
GPU_GLOBAL void k_dual_fsai_tgather_dir( int const * const tcnt, int const * const tcol,
        real const * const tval, rvec2 const * const t, rvec2 * const p, rvec2 * const d,
        real const * const sig_old, real const * const sig_new, int rows, int n )
{
    int c, i, k, m;
    real v, p0, p1;

    c = blockIdx.x * blockDim.x + threadIdx.x;

    if ( c >= rows )
    {
        return;
    }

    m = tcnt[c];
    p0 = 0.0;
    p1 = 0.0;
    for ( k = 0; k < m; ++k )
    {
        i = tcol[(size_t) k * rows + c];
        v = tval[(size_t) k * rows + c];
        p0 += v * t[i][0];
        p1 += v * t[i][1];
    }

    p0 = p[c][0] + p0;
    p1 = p[c][1] + p1;
    if ( m > 0 )
    {
        p[c][0] = p0;
        p[c][1] = p1;
    }

    if ( c < n )
    {
        if ( sig_old != NULL )
        {
            const real b0 = sig_new[0] / sig_old[0];
            const real b1 = sig_new[1] / sig_old[1];

            d[c][0] = 1.0 * p0 + b0 * d[c][0];
            d[c][1] = 1.0 * p1 + b1 * d[c][1];
        }
        else
        {
            d[c][0] = p0;
            d[c][1] = p1;
        }
    }
}


/* p += G^T t (t: n rows) and the direction update d = p + beta d (sig_old NULL:
 * d = p): one kernel if there is a transposed copy of the factor, else the
 * scatter over the rows of G and k_dual_cg_dir_dev */
static void Dual_FSAI_GT_Dir( rvec2 const * const t, rvec2 * const p, rvec2 * const d,
        real const * const sig_old, real const * const sig_new, int n, int block_size,
        hipStream_t s )
{
    if ( fsai_t_ok == TRUE && fsai_trows >= n )
    {
        k_dual_fsai_tgather_dir <<< (fsai_trows + block_size - 1) / block_size, block_size, 0, s >>>
            ( fsai_tcnt, fsai_tcol, fsai_tval, t, p, d, sig_old, sig_new, fsai_trows, n );
    }
    else
    {
        Dual_FSAI_GT( t, p, n, block_size, s );
        k_dual_cg_dir_dev <<< (n + block_size - 1) / block_size, block_size, 0, s >>>
            ( d, p, sig_old, sig_new, n );
    }
}


/* mgpu step 151, default off:
 * PUREMD_QEQ_GHOST_X=1  s and t of the ghost atoms are kept current on every rank: the
 *   solver moves the ghost entries of x with the same updates as the native ones (their
 *   search direction arrives with every product anyway), the history of the last
 *   solutions is kept for ghost atoms too, and the initial guess of the ghost atoms is
 *   extrapolated locally. Saves the exchange of x before the first product and the
 *   exchange of the ghost charges after the solve. After a setup of the ghost region the
 *   history of the new ghost atoms is filled during the next solves (initial guess
 *   exchanged as before), and every GX_WIN solves the initial guess is exchanged for
 *   GX_NEED solves in a row, which removes any rounding difference between a ghost atom
 *   and its owner.
 *   2 = test mode: every skipped exchange is done as well, the ghost values are compared
 *   and the local ones kept; the largest difference is printed.
 * PUREMD_CG_LAZY=1  the stopping test is made before the preconditioner is applied to the
 *   new residual (the test does not use it), so the solve that stops saves that
 *   application with its exchange of r; an iteration that goes on pays one more
 *   reduction. Same iterates. */
int gpu_qeq_gx = -1;
/* the ghost entries of x hold the initial guess of the next solve (set in QEq) */
int gpu_qeq_gx_x0 = FALSE;
/* the ghost entries of x hold the solution of the last solve */
int gpu_qeq_gx_final = FALSE;
/* solves in a row, since the ghost region was set up, whose solution the history of the
 * ghost atoms holds */
int gpu_qeq_gx_cnt = 0;
static int cg_lazy = -1;


int GPU_QEq_Ghost_X( reax_system const * const system,
        control_params const * const control )
{
    if ( gpu_qeq_gx < 0 )
    {
        char const * const e = getenv( "PUREMD_QEQ_GHOST_X" );

        /* on by default; PUREMD_QEQ_GHOST_X=0 turns it off */
        gpu_qeq_gx = (e != NULL) ? atoi( e ) : 1;
        if ( gpu_qeq_gx < 0 || gpu_qeq_gx > 2 || control->nprocs == 1 )
        {
            gpu_qeq_gx = 0;
        }
        if ( gpu_qeq_gx != 0 && e != NULL && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] charge solver: s and t of the ghost atoms kept current on every rank, no exchange of the initial guess or of the ghost charges (PUREMD_QEQ_GHOST_X=%d%s)\n",
                    gpu_qeq_gx, (gpu_qeq_gx == 2) ? ", test mode" : "" );
        }
    }

    return gpu_qeq_gx;
}


static int Dual_CG_Lazy( reax_system const * const system,
        control_params const * const control )
{
    if ( cg_lazy < 0 )
    {
        char const * const e = getenv( "PUREMD_CG_LAZY" );

        /* on by default; PUREMD_CG_LAZY=0 turns it off */
        cg_lazy = ((e == NULL || atoi( e ) != 0) && control->nprocs > 1) ? 1 : 0;
        if ( cg_lazy == 1 && e != NULL && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] charge solver: stopping test before the preconditioner is applied (PUREMD_CG_LAZY=1)\n" );
        }
    }

    return cg_lazy;
}


static int cg_chain_pred = 0;
static real *d_cgs = NULL;
static real *h_cgs = NULL;
static int cgs_cap = 0;
/* scalars per iteration in d_cgs */
#define CGS_W (8)
/* sums of the entries of x after the last chained solve (GPU_Dual_CG_X_Sum) */
static real cg_chain_xsum[2] = { 0.0, 0.0 };
static int cg_chain_xsum_ok = FALSE;
/* the sums are over all ranks already (Dual_CG_Chained_Shm) */
static int cg_chain_xsum_global = FALSE;
/* relative residuals |D^{-1} r| / |b| of the two systems for the solution that the last
 * GPU_dual_CG call returned (diagnostic, GPU_Dual_CG_Last_Res) */
static real cg_last_res[2] = { -1.0, -1.0 };


/* step 55: FSAI preconditioned dual CG without a host round trip inside an
 * iteration. All scalars of iteration k live on the device in
 * cgs[2 + CGS_W k ...] = { r.p (2), d.q (2), |D^{-1} r|^2 (2), sum of x (2) },
 * cgs[0..1] = b.b.
 * The host queues one iteration less than the previous solve needed, reads
 * the residual norms of all queued iterations in one copy and then goes on
 * one iteration at a time: same iterations, same stopping test. */
static int Dual_CG_Chained( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, hipStream_t s )
{
    int k, done, target, need, blocks, blocks_w, max_it, len;
    const int bs = control->gpu_block_size;
    const int n = system->n;
    real *slot;
    float *vf;

    max_it = (int) control->cm_solver_max_iters;
    len = 2 + CGS_W * (max_it + 2);

    if ( d_cgs == NULL || cgs_cap < len )
    {
        if ( d_cgs != NULL )
        {
            hipStreamSynchronize( s );
            hipFree( d_cgs );
            hipHostFree( h_cgs );
        }
        hipMalloc( (void **) &d_cgs, sizeof(real) * len );
        hipHostMalloc( (void **) &h_cgs, sizeof(real) * len );
        hipCheckError( );
        cgs_cap = len;
    }

    sHipMemsetAsync( d_cgs, 0, sizeof(real) * len, s, __FILE__, __LINE__ );

    blocks = (n + bs - 1) / bs;
    blocks_w = ((H->n * WARP_SIZE) / bs) + (((H->n * WARP_SIZE) % bs) == 0 ? 0 : 1);

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q2, s );

    slot = &d_cgs[2];
    /* r = b - A x, p = 0, b.b and |D^{-1} r|^2 */
    k_dual_cg_init_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 6 * bs, s >>>
        ( b, workspace->d_workspace->q2, x, workspace->d_workspace->r2,
          workspace->d_workspace->p2, workspace->d_workspace->Hdia_inv,
          &d_cgs[0], &slot[4], &slot[6], n );
    k_dual_fsai_gather <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
        ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
          workspace->d_workspace->q2, slot, n );
    /* p = G^T G r and d = p */
    Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
            workspace->d_workspace->d2, NULL, NULL, n, bs, s );
    hipCheckError( );

    vf = CM_Float_Vals( control, H, s );

    done = 0;
    need = -1;
    target = (cg_chain_pred > 1) ? cg_chain_pred - 1 : 0;
    if ( target > max_it )
    {
        target = max_it;
    }

    while ( TRUE )
    {
        for ( ; done < target; ++done )
        {
            slot = &d_cgs[2 + CGS_W * done];

#if GPU_MATVEC_DOT_FUSED
            if ( vf != NULL )
            {
                k_dual_matvec_dot<float> <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, vf, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, &slot[2], H->n );
            }
            else
            {
                k_dual_matvec_dot<real> <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, H->val, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, &slot[2], H->n );
            }
#else
            if ( vf != NULL )
            {
                k_dual_sparse_matvec_full_opt_csr_f <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, vf, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            else
            {
                k_dual_sparse_matvec_full_opt_csr <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, H->val, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            k_dual_dot_dev <<< SUM_BLOCKS( (H->n + bs - 1) / bs ), bs, sizeof(real) * 2 * bs, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->q2, &slot[2], H->n );
#endif
            k_dual_fsai_update_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 4 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE,
                  &slot[CGS_W + 4], &slot[CGS_W + 6], n, n );
            k_dual_fsai_gather <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                  workspace->d_workspace->q2, &slot[CGS_W], n );
            /* p = G^T t and d = p + beta d */
            Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    workspace->d_workspace->d2, slot, &slot[CGS_W], n, bs, s );
            hipCheckError( );
        }

        sHipMemcpyAsync( h_cgs, d_cgs, sizeof(real) * (2 + CGS_W * (done + 1)),
                hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        hipStreamSynchronize( s );

        for ( k = 0; k <= done; ++k )
        {
            if ( SQRT( h_cgs[2 + CGS_W * k + 4] ) / SQRT( h_cgs[0] ) <= tol
                    && SQRT( h_cgs[2 + CGS_W * k + 5] ) / SQRT( h_cgs[1] ) <= tol )
            {
                need = k;
                break;
            }
        }

        if ( need >= 0 || done >= max_it )
        {
            break;
        }

        target = done + 1;
    }

    cg_chain_pred = (need >= 0) ? need : done;
    cg_last_res[0] = SQRT( h_cgs[2 + CGS_W * done + 4] ) / SQRT( h_cgs[0] );
    cg_last_res[1] = SQRT( h_cgs[2 + CGS_W * done + 5] ) / SQRT( h_cgs[1] );

    /* x after the last queued update */
    cg_chain_xsum[0] = h_cgs[2 + CGS_W * done + 6];
    cg_chain_xsum[1] = h_cgs[2 + CGS_W * done + 7];
    cg_chain_xsum_ok = TRUE;

    if ( need < 0 )
    {
        fprintf( stderr, "[WARNING] p%d: dual CG convergence failed (%d iters)\n",
                system->my_rank, done );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n",
                SQRT( h_cgs[2 + CGS_W * done + 4] ) / SQRT( h_cgs[0] ) );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n",
                SQRT( h_cgs[2 + CGS_W * done + 5] ) / SQRT( h_cgs[1] ) );
    }

    return done;
}


/*****************************************************************************
 * mgpu step 151: the chained solver with several ranks on one node
 * (PUREMD_CG_SHM=1, default off; needs PUREMD_FSAI_XRANK=2, PUREMD_HALO_DIRECT=1
 * and PUREMD_HALO_SHM=1, and all ranks of the job on one node).
 * Same iteration as Dual_CG_Chained. What other ranks contribute goes from GPU
 * to GPU through the shared memory of the node, queued on the stream like the
 * kernels: the ghost entries of d before the product and of r before the
 * preconditioner (GPU_Halo_Dist: one round each), and the sums over all ranks
 * of the scalars of an iteration (GPU_Halo_Shm_Reduce, 2 per iteration). The
 * host does not take part inside an iteration: it queues one iteration less
 * than the previous solve needed and reads the residual norms once, as in the
 * single rank case. The sums are the same bits on every rank, so all ranks
 * take the same decisions and queue the same rounds.
 * PUREMD_CG_SHM=2 (for tests): the residual norms are read after every
 * iteration, so no iteration is done beyond the one that meets the tolerance:
 * the iteration counts of the host-driven solver.
 *****************************************************************************/
static int cg_shm_mode = -1;


/* TRUE if this solve runs queued on all ranks (decided together after each setup of
 * the ghost region, when the preconditioner and the exchange lists are rebuilt) */
static int Dual_CG_Shm_Use( reax_system const * const system,
        control_params const * const control, sparse_matrix const * const H, int fsai )
{
    static int epoch = -1, use = FALSE;
    char const *e;
    int loc, ret;

    if ( cg_shm_mode < 0 )
    {
        e = getenv( "PUREMD_CG_SHM" );
        cg_shm_mode = (e != NULL) ? atoi( e ) : 0;
        if ( cg_shm_mode < 0 || cg_shm_mode > 2 )
        {
            cg_shm_mode = 0;
        }
    }
    /* PUREMD_MGPU_AUTO: queued or not is set for the steps between two setups of the
     * ghost region (the value of PUREMD_CG_SHM if it is set) */
    if ( GPU_Halo_Auto( ) == TRUE )
    {
        cg_shm_mode = GPU_Halo_Auto_Queue( );
    }
    if ( cg_shm_mode == 0 || control->nprocs == 1 )
    {
        return FALSE;
    }

    loc = (fsai == TRUE && gpu_fsai_xr == 2 && gpu_fsai_rows == system->N
            && GPU_Halo_Shm_Chain_Ok( ) == TRUE
            && (H->format == SYM_FULL_MATRIX || H->format == FULL_MATRIX)) ? TRUE : FALSE;

    if ( GPU_Halo_Setup_Epoch( ) != epoch )
    {
        static int printed = FALSE;

        use = loc;
        ret = MPI_Allreduce( MPI_IN_PLACE, &use, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        epoch = GPU_Halo_Setup_Epoch( );
        if ( GPU_Halo_Auto( ) == TRUE )
        {
            GPU_Halo_Auto_Queue_Used( use );
        }
        if ( printed == FALSE && system->my_rank == MASTER_NODE && GPU_Halo_Auto( ) == FALSE )
        {
            fprintf( stderr, "[INFO] charge solver queued on the device across ranks (PUREMD_CG_SHM=%d): %s\n",
                    cg_shm_mode, (use == TRUE) ? "on" : "NOT possible (needs PUREMD_FSAI_XRANK=2, PUREMD_HALO_DIRECT=1, PUREMD_HALO_SHM=1, all ranks on one node), host-driven solver used" );
            printed = TRUE;
        }
    }
    else if ( use == TRUE && loc == FALSE )
    {
        /* the other ranks go on queued: no way to fall back alone */
        fprintf( stderr, "[ERROR] p%d: PUREMD_CG_SHM=1: the conditions of the queued solver changed between two setups of the ghost region\n",
                system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    return use;
}


static int Dual_CG_Chained_Shm( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, hipStream_t s )
{
    int k, done, target, need, blocks, blocks_w, blocks_g, max_it, len;
    const int bs = control->gpu_block_size;
    const int n = system->n;
    /* mgpu step 151: ghost entries of x kept current (PUREMD_QEQ_GHOST_X) */
    const int gx = GPU_QEq_Ghost_X( system, control );
    /* mgpu step 151 (PUREMD_CG_LAZY): the preconditioner is applied to the residual of an
     * iteration only when the next iteration is queued */
    const int lazy = Dual_CG_Lazy( system, control );
    real *slot;
    float *vf;

    max_it = (int) control->cm_solver_max_iters;
    len = 2 + CGS_W * (max_it + 2);

    if ( d_cgs == NULL || cgs_cap < len )
    {
        if ( d_cgs != NULL )
        {
            hipStreamSynchronize( s );
            hipFree( d_cgs );
            hipHostFree( h_cgs );
        }
        hipMalloc( (void **) &d_cgs, sizeof(real) * len );
        hipHostMalloc( (void **) &h_cgs, sizeof(real) * len );
        hipCheckError( );
        cgs_cap = len;
    }

    sHipMemsetAsync( d_cgs, 0, sizeof(real) * len, s, __FILE__, __LINE__ );

    blocks = (n + bs - 1) / bs;
    blocks_w = ((H->n * WARP_SIZE) / bs) + (((H->n * WARP_SIZE) % bs) == 0 ? 0 : 1);
    blocks_g = (gpu_fsai_rows + bs - 1) / bs;

    /* q = A x with the ghost entries of x (current already with PUREMD_QEQ_GHOST_X once
     * the history of the ghost atoms is filled) */
    if ( gx == 0 || gpu_qeq_gx_x0 == FALSE )
    {
        GPU_Halo_Dist( system, mpi_data, (void *) x, RVEC2_PTR_TYPE, bs, s );
    }
    Dual_Sparse_MatVec_local( control, H, x, workspace->d_workspace->q2, system->N, s );

    slot = &d_cgs[2];
    /* r = b - A x, p = 0, b.b and |D^{-1} r|^2 */
    k_dual_cg_init_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 6 * bs, s >>>
        ( b, workspace->d_workspace->q2, x, workspace->d_workspace->r2,
          workspace->d_workspace->p2, workspace->d_workspace->Hdia_inv,
          &d_cgs[0], &slot[4], &slot[6], n );
    /* t = G r for the rows of native and ghost atoms, r.p */
    GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2, RVEC2_PTR_TYPE, bs, s );
    k_dual_fsai_gather_gr <<< blocks_g, bs, sizeof(real) * 2 * bs, s >>>
        ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
          workspace->d_workspace->q2, slot, gpu_fsai_rows, n );
    /* b.b and the scalars of the first slot over all ranks (d.q is still zero) */
    GPU_Halo_Shm_Reduce( d_cgs, 2 + CGS_W, s );
    /* p = G^T G r and d = p */
    Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
            workspace->d_workspace->d2, NULL, NULL, n, bs, s );
    hipCheckError( );

    vf = CM_Float_Vals( control, H, s );

    done = 0;
    need = -1;
    target = (cg_chain_pred > 1 && cg_shm_mode != 2) ? cg_chain_pred - 1 : 0;
    if ( target > max_it )
    {
        target = max_it;
    }

    while ( TRUE )
    {
        for ( ; done < target; ++done )
        {
            slot = &d_cgs[2 + CGS_W * done];

            if ( lazy == 1 && done > 0 )
            {
                /* the preconditioner on the residual of the last iteration, now that
                 * another one follows: t = G r with the ghost entries of r, r.p over all
                 * ranks, p = G^T t and d = p + beta d */
                GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2,
                        RVEC2_PTR_TYPE, bs, s );
                k_dual_fsai_gather_gr <<< blocks_g, bs, sizeof(real) * 2 * bs, s >>>
                    ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                      workspace->d_workspace->q2, slot, gpu_fsai_rows, n );
                GPU_Halo_Shm_Reduce( slot, 2, s );
                Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                        workspace->d_workspace->d2, slot - CGS_W, slot, n, bs, s );
                hipCheckError( );
            }

            GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->d2,
                    RVEC2_PTR_TYPE, bs, s );
            if ( vf != NULL )
            {
                k_dual_sparse_matvec_full_opt_csr_f <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, vf, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            else
            {
                k_dual_sparse_matvec_full_opt_csr <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, H->val, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            k_dual_dot_dev <<< SUM_BLOCKS( (H->n + bs - 1) / bs ), bs, sizeof(real) * 2 * bs, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->q2, &slot[2], H->n );
            /* d.q over all ranks */
            GPU_Halo_Shm_Reduce( &slot[2], 2, s );
            k_dual_fsai_update_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 4 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE,
                  &slot[CGS_W + 4], &slot[CGS_W + 6], n, (gx != 0) ? system->N : n );
            if ( lazy == 1 )
            {
                /* |D^{-1} r|^2 and the sums of x over all ranks; the preconditioner
                 * waits for the next iteration */
                GPU_Halo_Shm_Reduce( &slot[CGS_W + 4], 4, s );
                hipCheckError( );
                continue;
            }
            GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2,
                    RVEC2_PTR_TYPE, bs, s );
            k_dual_fsai_gather_gr <<< blocks_g, bs, sizeof(real) * 2 * bs, s >>>
                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                  workspace->d_workspace->q2, &slot[CGS_W], gpu_fsai_rows, n );
            /* r.p, |D^{-1} r|^2 and the sums of x over all ranks (d.q of the next
             * iteration is still zero) */
            GPU_Halo_Shm_Reduce( &slot[CGS_W], CGS_W, s );
            /* p = G^T t and d = p + beta d */
            Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    workspace->d_workspace->d2, slot, &slot[CGS_W], n, bs, s );
            hipCheckError( );
        }

        sHipMemcpyAsync( h_cgs, d_cgs, sizeof(real) * (2 + CGS_W * (done + 1)),
                hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        hipStreamSynchronize( s );

        if ( GPU_Halo_Shm_Error( ) == TRUE )
        {
            fprintf( stderr, "[ERROR] p%d: PUREMD_CG_SHM=1: a rank did not answer in the charge solver\n",
                    system->my_rank );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }

        for ( k = 0; k <= done; ++k )
        {
            if ( SQRT( h_cgs[2 + CGS_W * k + 4] ) / SQRT( h_cgs[0] ) <= tol
                    && SQRT( h_cgs[2 + CGS_W * k + 5] ) / SQRT( h_cgs[1] ) <= tol )
            {
                need = k;
                break;
            }
        }

        if ( need >= 0 || done >= max_it )
        {
            break;
        }

        target = done + 1;
    }

    cg_chain_pred = (need >= 0) ? need : done;
    cg_last_res[0] = SQRT( h_cgs[2 + CGS_W * done + 4] ) / SQRT( h_cgs[0] );
    cg_last_res[1] = SQRT( h_cgs[2 + CGS_W * done + 5] ) / SQRT( h_cgs[1] );

    /* x after the last queued update, summed over all ranks */
    cg_chain_xsum[0] = h_cgs[2 + CGS_W * done + 6];
    cg_chain_xsum[1] = h_cgs[2 + CGS_W * done + 7];
    cg_chain_xsum_ok = TRUE;
    cg_chain_xsum_global = TRUE;
    /* every queued update moved the ghost entries of x too */
    gpu_qeq_gx_final = (gx != 0) ? TRUE : FALSE;

    if ( need < 0 && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[WARNING] p%d: dual CG convergence failed (%d iters)\n",
                system->my_rank, done );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n",
                SQRT( h_cgs[2 + CGS_W * done + 4] ) / SQRT( h_cgs[0] ) );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n",
                SQRT( h_cgs[2 + CGS_W * done + 5] ) / SQRT( h_cgs[1] ) );
    }

    return done;
}


/* Dual iteration for the Preconditioned Conjugate Gradient Method
 * for QEq (2 simultaneous solves) */
/*****************************************************************************
 * mgpu step 3b: single-reduction and pipelined FSAI dual CG (several ranks)
 *****************************************************************************/
static int cg_sr_mode = -1;
static rvec2 *sr_buf = NULL;
static size_t sr_cap = 0;
static real *sr_sums = NULL;
static real sr_red[8];


static int Dual_CG_SR_Mode( void )
{
    char const *e;

    if ( cg_sr_mode < 0 )
    {
        e = getenv( "PUREMD_CG_SR" );
        cg_sr_mode = (e == NULL) ? 0 : atoi( e );
        if ( cg_sr_mode < 0 || cg_sr_mode > 2 )
        {
            cg_sr_mode = 0;
        }
    }

    return cg_sr_mode;
}


/* sums[0..1] += r.u, sums[2..3] += w.u, sums[4..5] += |D^{-1} r|^2 */
GPU_GLOBAL void k_sr_dots( rvec2 const * const r, rvec2 const * const u,
        rvec2 const * const w, real const * const Hdia_inv, real * const sums, int n )
{
    extern __shared__ real sdata[];
    int i, j, k;
    real a[6];

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        a[0] = r[i][0] * u[i][0];
        a[1] = r[i][1] * u[i][1];
        a[2] = w[i][0] * u[i][0];
        a[3] = w[i][1] * u[i][1];
        a[4] = r[i][0] * Hdia_inv[i];
        a[5] = r[i][1] * Hdia_inv[i];
        a[4] *= a[4];
        a[5] *= a[5];
    }
    else
    {
        for ( k = 0; k < 6; ++k )
        {
            a[k] = 0.0;
        }
    }
    for ( k = 0; k < 6; ++k )
    {
        sdata[6 * threadIdx.x + k] = a[k];
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        for ( j = 1; j < blockDim.x; ++j )
        {
            for ( k = 0; k < 6; ++k )
            {
                a[k] += sdata[6 * j + k];
            }
        }
        for ( k = 0; k < 6; ++k )
        {
            atomicAdd( &sums[k], a[k] );
        }
    }
}


/* single reduction: p = u + beta p, s = w + beta s (first: p = u, s = w),
 * then x += alpha p, r -= alpha s */
GPU_GLOBAL void k_sr_update( rvec2 * const x, rvec2 * const r, rvec2 * const p,
        rvec2 * const sv, rvec2 const * const u, rvec2 const * const w,
        real a0, real a1, real b0, real b1, int first, int n )
{
    int i;
    real p0, p1, s0, s1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( first == TRUE )
    {
        p0 = u[i][0];
        p1 = u[i][1];
        s0 = w[i][0];
        s1 = w[i][1];
    }
    else
    {
        p0 = u[i][0] + b0 * p[i][0];
        p1 = u[i][1] + b1 * p[i][1];
        s0 = w[i][0] + b0 * sv[i][0];
        s1 = w[i][1] + b1 * sv[i][1];
    }
    p[i][0] = p0;
    p[i][1] = p1;
    sv[i][0] = s0;
    sv[i][1] = s1;
    x[i][0] += a0 * p0;
    x[i][1] += a1 * p1;
    r[i][0] -= a0 * s0;
    r[i][1] -= a1 * s1;
}


/* pipelined: z = nv + beta z, q = m + beta q, s = w + beta s, p = u + beta p,
 * x += alpha p, r -= alpha s, u -= alpha q, w -= alpha z, then the sums of k_sr_dots */
GPU_GLOBAL void k_pipe_update( rvec2 * const x, rvec2 * const r, rvec2 * const u,
        rvec2 * const w, rvec2 * const z, rvec2 * const q, rvec2 * const sv,
        rvec2 * const p, rvec2 const * const m, rvec2 const * const nv,
        real const * const Hdia_inv, real a0, real a1, real b0, real b1, int first,
        real * const sums, int n )
{
    extern __shared__ real sdata[];
    int i, j, k, c;
    real a[6], al, be, zz, qq, ss, pp, rr, uu, ww;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    for ( k = 0; k < 6; ++k )
    {
        a[k] = 0.0;
    }

    if ( i < n )
    {
        for ( c = 0; c < 2; ++c )
        {
            al = (c == 0) ? a0 : a1;
            be = (first == TRUE) ? 0.0 : ((c == 0) ? b0 : b1);
            zz = nv[i][c] + ((first == TRUE) ? 0.0 : be * z[i][c]);
            qq = m[i][c] + ((first == TRUE) ? 0.0 : be * q[i][c]);
            ss = w[i][c] + ((first == TRUE) ? 0.0 : be * sv[i][c]);
            pp = u[i][c] + ((first == TRUE) ? 0.0 : be * p[i][c]);
            z[i][c] = zz;
            q[i][c] = qq;
            sv[i][c] = ss;
            p[i][c] = pp;
            x[i][c] += al * pp;
            rr = r[i][c] - al * ss;
            uu = u[i][c] - al * qq;
            ww = w[i][c] - al * zz;
            r[i][c] = rr;
            u[i][c] = uu;
            w[i][c] = ww;
            a[c] = rr * uu;
            a[2 + c] = ww * uu;
            rr *= Hdia_inv[i];
            a[4 + c] = rr * rr;
        }
    }
    for ( k = 0; k < 6; ++k )
    {
        sdata[6 * threadIdx.x + k] = a[k];
    }

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        for ( j = 1; j < blockDim.x; ++j )
        {
            for ( k = 0; k < 6; ++k )
            {
                a[k] += sdata[6 * j + k];
            }
        }
        for ( k = 0; k < 6; ++k )
        {
            atomicAdd( &sums[k], a[k] );
        }
    }
}


/* out = G^T G in (columns of other ranks through the device halo); t: scratch (n) */
static void SR_Fsai_Apply( reax_system const * const system, mpi_datatypes * const mpi_data,
        rvec2 * const in, rvec2 * const out, rvec2 * const t, real * const dummy,
        int block_size, hipStream_t s )
{
    int const n = system->n;
    int const blocks = (n + block_size - 1) / block_size;
    int const xr = (gpu_fsai_xr == TRUE && system->N > n) ? TRUE : FALSE;

    if ( xr == TRUE || (gpu_fsai_xr == 2 && system->N > n) )
    {
        GPU_Halo_Dist( system, mpi_data, (void *) in, RVEC2_PTR_TYPE, block_size, s );
    }
    sHipMemsetAsync( out, 0, sizeof(rvec2) * ((xr == TRUE) ? system->N : n), s,
            __FILE__, __LINE__ );
    if ( gpu_fsai_xr == 2 )
    {
        /* rows of ghost atoms (mgpu step 151): no Coll */
        k_dual_fsai_gather_gr <<< (gpu_fsai_rows + block_size - 1) / block_size, block_size,
                              sizeof(real) * 2 * block_size, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, in, t, dummy, gpu_fsai_rows, n );
    }
    else
    {
        k_dual_fsai_gather <<< blocks, block_size, sizeof(real) * 2 * block_size, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, in, t, dummy, n );
    }
    Dual_FSAI_GT( t, out, n, block_size, s );
    hipCheckError( );
    if ( xr == TRUE )
    {
        GPU_Halo_Coll_Rvec2( system, mpi_data, out, block_size, s );
    }
}


static int Dual_CG_SR( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, sparse_matrix const * const H,
        rvec2 const * const b, real tol, rvec2 * const x,
        mpi_datatypes * const mpi_data, int mode, hipStream_t s )
{
    unsigned int i;
    int ret, k;
    int const n = system->n;
    int const bs = control->gpu_block_size;
    int const blocks = (n + bs - 1) / bs;
    size_t const N = (size_t) system->N;
    rvec2 alpha, beta, gamma_old, r_norm, b_norm;
    real gam[2], del[2];
    rvec2 *u, *w, *t, *m, *nv, *z, *q, *sv, *p, *r;
    MPI_Request req;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    /* 10 vectors of N entries (ghosts: inputs of the halo Dist, outputs of Coll) */
    if ( sr_cap < N )
    {
        if ( sr_buf != NULL )
        {
            sHipFree( sr_buf, __FILE__, __LINE__ );
        }
        sr_cap = (size_t) (1.2 * N) + 64;
        sHipMalloc( (void **) &sr_buf, sizeof(rvec2) * 10 * sr_cap, __FILE__, __LINE__ );
    }
    if ( sr_sums == NULL )
    {
        sHipMalloc( (void **) &sr_sums, sizeof(real) * 16, __FILE__, __LINE__ );
    }
    u = sr_buf;
    w = sr_buf + sr_cap;
    t = sr_buf + 2 * sr_cap;
    m = sr_buf + 3 * sr_cap;
    nv = sr_buf + 4 * sr_cap;
    z = sr_buf + 5 * sr_cap;
    q = sr_buf + 6 * sr_cap;
    sv = sr_buf + 7 * sr_cap;
    p = sr_buf + 8 * sr_cap;
    r = workspace->d_workspace->r2;

    /* r = b - A x, u = M r, w = A u */
    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data, H, x, system->N, t, s );
    Vector_Sum_rvec2( r, 1.0, 1.0, b, -1.0, -1.0, t, n, GPU_ARG );
    SR_Fsai_Apply( system, mpi_data, r, u, t, sr_sums + 8, bs, s );
    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data, H, u, system->N, w, s );

    sHipMemsetAsync( sr_sums, 0, sizeof(real) * 8, s, __FILE__, __LINE__ );
    k_sr_dots <<< blocks, bs, sizeof(real) * 6 * bs, s >>>
        ( r, u, w, workspace->d_workspace->Hdia_inv, sr_sums, n );
    k_dual_dot_dev <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
        ( b, b, sr_sums + 6, n );
    hipCheckError( );
    sHipMemcpyAsync( sr_red, sr_sums, sizeof(real) * 8, hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif
    if ( mode == 2 )
    {
        ret = MPI_Iallreduce( MPI_IN_PLACE, sr_red, 8, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD, &req );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        SR_Fsai_Apply( system, mpi_data, w, m, t, sr_sums + 8, bs, s );
        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data, H, m, system->N, nv, s );
#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif
        ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
    }
    else
    {
        ret = MPI_Allreduce( MPI_IN_PLACE, sr_red, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    }
    Check_MPI_Error( ret, __FILE__, __LINE__ );
#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    b_norm[0] = SQRT( sr_red[6] );
    b_norm[1] = SQRT( sr_red[7] );

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        gam[0] = sr_red[0];
        gam[1] = sr_red[1];
        del[0] = sr_red[2];
        del[1] = sr_red[3];
        r_norm[0] = SQRT( sr_red[4] );
        r_norm[1] = SQRT( sr_red[5] );

        if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] <= tol )
        {
            break;
        }

        for ( k = 0; k < 2; ++k )
        {
            if ( i > 0 )
            {
                beta[k] = gam[k] / gamma_old[k];
                alpha[k] = gam[k] / (del[k] - beta[k] / alpha[k] * gam[k]);
            }
            else
            {
                beta[k] = 0.0;
                alpha[k] = gam[k] / del[k];
            }
            gamma_old[k] = gam[k];
        }

        sHipMemsetAsync( sr_sums, 0, sizeof(real) * 6, s, __FILE__, __LINE__ );
        if ( mode == 2 )
        {
            k_pipe_update <<< blocks, bs, sizeof(real) * 6 * bs, s >>>
                ( x, r, u, w, z, q, sv, p, m, nv, workspace->d_workspace->Hdia_inv,
                  alpha[0], alpha[1], beta[0], beta[1], (i == 0) ? TRUE : FALSE,
                  sr_sums, n );
            hipCheckError( );
        }
        else
        {
            k_sr_update <<< blocks, bs, 0, s >>>
                ( x, r, p, sv, u, w, alpha[0], alpha[1], beta[0], beta[1],
                  (i == 0) ? TRUE : FALSE, n );
            hipCheckError( );
            SR_Fsai_Apply( system, mpi_data, r, u, t, sr_sums + 8, bs, s );
            Dual_Sparse_MatVec( system, control, data, workspace, mpi_data, H, u,
                    system->N, w, s );
            k_sr_dots <<< blocks, bs, sizeof(real) * 6 * bs, s >>>
                ( r, u, w, workspace->d_workspace->Hdia_inv, sr_sums, n );
            hipCheckError( );
        }
        sHipMemcpyAsync( sr_red, sr_sums, sizeof(real) * 6, hipMemcpyDeviceToHost,
                s, __FILE__, __LINE__ );
        hipStreamSynchronize( s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif
        if ( mode == 2 )
        {
            ret = MPI_Iallreduce( MPI_IN_PLACE, sr_red, 6, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD, &req );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            SR_Fsai_Apply( system, mpi_data, w, m, t, sr_sums + 8, bs, s );
            Dual_Sparse_MatVec( system, control, data, workspace, mpi_data, H, m,
                    system->N, nv, s );
#if defined(LOG_PERFORMANCE)
            time = Get_Time( );
#endif
            ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
        }
        else
        {
            ret = MPI_Allreduce( MPI_IN_PLACE, sr_red, 6, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD );
        }
        Check_MPI_Error( ret, __FILE__, __LINE__ );
#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual CG (mode %d) convergence failed (%d iters)\n",
                system->my_rank, mode, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", r_norm[0] / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", r_norm[1] / b_norm[1] );
    }

    return i;
}


/* Diagnostic (PUREMD_QCHECK): continues the solve of the last GPU_dual_CG call from x
 * down to the tolerance tol and copies the solution of the native atoms to xt
 * (host, system->n entries). x, the queue depth of the chained solvers and the
 * sums of the last solve are left as they were, so the run goes on as without
 * the check.
 *
 * returns: number of iterations of the continued solve */
int GPU_Dual_CG_Tight( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, rvec2 * const xt, mpi_datatypes * const mpi_data,
        hipStream_t s )
{
    static rvec2 *xs = NULL;
    static int xs_cap = 0;
    const int pred = cg_chain_pred;
    const real res0 = cg_last_res[0], res1 = cg_last_res[1];
    int it;

    if ( xs_cap < system->N )
    {
        hipStreamSynchronize( s );
        if ( xs != NULL )
        {
            hipFree( xs );
        }
        xs_cap = (int) (system->N * 1.2) + 1;
        hipMalloc( (void **) &xs, sizeof(rvec2) * xs_cap );
        hipCheckError( );
    }

    sHipMemcpyAsync( xs, x, sizeof(rvec2) * system->N, hipMemcpyDeviceToDevice,
            s, __FILE__, __LINE__ );

    it = GPU_dual_CG( system, control, data, workspace, H, b, tol, x, mpi_data, FALSE, s );

    sHipMemcpyAsync( xt, x, sizeof(rvec2) * system->n, hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    sHipMemcpyAsync( x, xs, sizeof(rvec2) * system->N, hipMemcpyDeviceToDevice,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );

    cg_chain_pred = pred;
    cg_last_res[0] = res0;
    cg_last_res[1] = res1;
    cg_chain_xsum_ok = FALSE;
    cg_chain_xsum_global = FALSE;

    return it;
}


/* Diagnostic (PUREMD_QCHECK): for the solution x of the two systems, with r = b - H x
 * and the FSAI preconditioner M = G^T G:
 * out = { |D^{-1} r|^2 (2), r.Mr (2), |Mr|^2 (2), |b|^2 (2) }, sums over all ranks, and
 * z = M r of the native atoms (host array of n entries). Returns FALSE without FSAI.
 * Uses the work vectors of the solver: call it between two solves only. */
int GPU_Dual_CG_Diag( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b,
        rvec2 * const x, mpi_datatypes * const mpi_data, real * const out,
        rvec2 * const z, hipStream_t s )
{
    const int fsai = (gpu_fsai_on == 1 && gpu_fsai_n == system->n
            && control->cm_solver_pre_comp_type == JACOBI_PC) ? TRUE : FALSE;
    rvec2 tmp;
    real redux[4];
    int ret;

    if ( fsai == FALSE )
    {
        return FALSE;
    }

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q2, s );
    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->q2, system->n, GPU_ARG );
    tmp[0] = 0.0;
    tmp[1] = 0.0;
    Dual_FSAI_Step( system, mpi_data, workspace, x, tmp, FALSE, system->n, redux,
            control->gpu_block_size, s );
    out[0] = redux[2];
    out[1] = redux[3];
    out[2] = redux[0];
    out[3] = redux[1];
    Dot_local_rvec2( workspace, workspace->d_workspace->p2,
            workspace->d_workspace->p2, system->n, &out[4], &out[5], GPU_ARG );
    Dot_local_rvec2( workspace, b, b, system->n, &out[6], &out[7], GPU_ARG );
    ret = MPI_Allreduce( MPI_IN_PLACE, out, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    sHipMemcpyAsync( z, workspace->d_workspace->p2, sizeof(rvec2) * system->n,
            hipMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );

    return TRUE;
}


/* Diagnostic: relative residuals |D^{-1} r| / |b| of the two systems for the solution
 * of the last GPU_dual_CG call (negative: not set by the solver that ran) */
void GPU_Dual_CG_Last_Res( real * const res )
{
    res[0] = cg_last_res[0];
    res[1] = cg_last_res[1];
}


/* Sums of the entries of the solution of the last GPU_dual_CG call, if that
 * solve returned them with its scalars (chained solver); they are handed out
 * once.
 *
 * returns: FALSE if sum[0..1] was not set, TRUE if it holds the sums over the
 * entries of this rank, 2 if it holds the sums over all ranks */
int GPU_Dual_CG_X_Sum( real * const sum )
{
    if ( cg_chain_xsum_ok == FALSE )
    {
        return FALSE;
    }

    sum[0] = cg_chain_xsum[0];
    sum[1] = cg_chain_xsum[1];
    cg_chain_xsum_ok = FALSE;

    return (cg_chain_xsum_global == TRUE) ? 2 : TRUE;
}


int GPU_dual_CG( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    rvec2 tmp, alpha, beta, r_norm, b_norm, sig_old, sig_new;
    real redux[6];
    /* step 46: FSAI preconditioner, both systems iterate until both converge */
    const int fsai = (gpu_fsai_on == 1 && gpu_fsai_n == system->n
            && control->cm_solver_pre_comp_type == JACOBI_PC) ? TRUE : FALSE;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    cg_chain_xsum_ok = FALSE;
    cg_chain_xsum_global = FALSE;
    gpu_qeq_gx_final = FALSE;

    /* step 55: iterations chained on the device (single process, ghost
     * entries never read, full matrix) */
    if ( fsai == TRUE && control->nprocs == 1
            && gpu_ghost_src_ok == TRUE
            && (H->format == SYM_FULL_MATRIX || H->format == FULL_MATRIX) )
    {
        return Dual_CG_Chained( system, control, data, workspace, mpi_data,
                H, b, tol, x, s );
    }

    /* mgpu step 151: iterations chained on the device with several ranks on one node,
     * exchanges and sums through shared memory (PUREMD_CG_SHM=1) */
    if ( control->nprocs > 1 && Dual_CG_Shm_Use( system, control, H, fsai ) == TRUE )
    {
        return Dual_CG_Chained_Shm( system, control, data, workspace, mpi_data,
                H, b, tol, x, s );
    }

    /* mgpu step 3b: one allreduce per iteration (PUREMD_CG_SR=1) or pipelined (=2) */
    if ( fsai == TRUE && control->nprocs > 1 && Dual_CG_SR_Mode( ) > 0 )
    {
        return Dual_CG_SR( system, control, data, workspace, H, b, tol, x, mpi_data,
                Dual_CG_SR_Mode( ), s );
    }

    /* mgpu step 151 (default off, FSAI with the rows of ghost atoms and a full matrix):
     * gx: the ghost entries of x are moved with every update (PUREMD_QEQ_GHOST_X);
     * lazy: stopping test before the preconditioner is applied (PUREMD_CG_LAZY) */
    const int gx_ok = (fsai == TRUE && control->nprocs > 1 && gpu_fsai_xr == 2
            && (H->format == SYM_FULL_MATRIX || H->format == FULL_MATRIX)) ? TRUE : FALSE;
    const int gx = (gx_ok == TRUE && GPU_QEq_Ghost_X( system, control ) != 0) ? TRUE : FALSE;
    const int lazy = (gx_ok == TRUE && Dual_CG_Lazy( system, control ) == 1) ? TRUE : FALSE;
    int have_xs = FALSE;
    real xs[2] = { 0.0, 0.0 };

    if ( gx == TRUE && gpu_qeq_gx_x0 == TRUE )
    {
        /* the ghost entries of x were extrapolated on this rank */
        dual_mv_no_dist = TRUE;
    }
    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q2, s );
    dual_mv_no_dist = FALSE;

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->q2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    if ( fsai == TRUE )
    {
        tmp[0] = 0.0;
        tmp[1] = 0.0;
        Dual_FSAI_Step( system, mpi_data, workspace, x, tmp, FALSE, system->n, redux,
                control->gpu_block_size, s );
        Vector_Sum_rvec2( workspace->d_workspace->d2,
                1.0, 1.0, workspace->d_workspace->p2,
                0.0, 0.0, workspace->d_workspace->p2, system->n, GPU_ARG );
    }
    else
    {
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r2, workspace->d_workspace->q2, fresh_pre, LEFT, s );
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->q2, workspace->d_workspace->d2, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Dot_local_rvec2( workspace, workspace->d_workspace->r2,
            workspace->d_workspace->d2, system->n, &redux[0], &redux[1], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->d2,
            workspace->d_workspace->d2, system->n, &redux[2], &redux[3], GPU_ARG );
    }
    Dot_local_rvec2( workspace, b, b, system->n, &redux[4], &redux[5], GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    sig_new[0] = redux[0];
    sig_new[1] = redux[1];
    r_norm[0] = SQRT( redux[2] );
    r_norm[1] = SQRT( redux[3] );
    b_norm[0] = SQRT( redux[4] );
    b_norm[1] = SQRT( redux[5] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        if ( (fsai == TRUE)
                ? (r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] <= tol)
                : (r_norm[0] / b_norm[0] <= tol || r_norm[1] / b_norm[1] <= tol) )
        {
            break;
        }

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d2, system->N, workspace->d_workspace->q2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        Dot_local_rvec2( workspace, workspace->d_workspace->d2,
                workspace->d_workspace->q2, system->n, &redux[0], &redux[1], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        tmp[0] = redux[0];
        tmp[1] = redux[1];

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        alpha[0] = sig_new[0] / tmp[0];
        alpha[1] = sig_new[1] / tmp[1];
        int red_done = FALSE;
        if ( gx == TRUE || lazy == TRUE )
        {
            const int bs = control->gpu_block_size;
            const int ng = (gx == TRUE) ? system->N : system->n;
            real *sums;

            sHipCheckMalloc( &workspace->d_workspace->scratch[5],
                    &workspace->d_workspace->scratch_size[5],
                    sizeof(real) * 6, __FILE__, __LINE__ );
            sums = (real *) workspace->d_workspace->scratch[5];
            sHipMemsetAsync( sums, 0, sizeof(real) * 6, s, __FILE__, __LINE__ );

            /* x and r (x of the ghost atoms too), |D^{-1} r|^2 and the sums of x */
            k_dual_fsai_update_xs <<< (ng + bs - 1) / bs, bs, sizeof(real) * 4 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, alpha[0], alpha[1], sums,
                  system->n, ng );
            hipCheckError( );

            if ( lazy == TRUE )
            {
                sHipMemcpyAsync( redux, sums, sizeof(real) * 6, hipMemcpyDeviceToHost,
                        s, __FILE__, __LINE__ );
                hipStreamSynchronize( s );

#if defined(LOG_PERFORMANCE)
                Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

                ret = MPI_Allreduce( MPI_IN_PLACE, &redux[2], 4, MPI_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD );
                Check_MPI_Error( ret, __FILE__, __LINE__ );
                r_norm[0] = SQRT( redux[2] );
                r_norm[1] = SQRT( redux[3] );
                xs[0] = redux[4];
                xs[1] = redux[5];
                have_xs = TRUE;

#if defined(LOG_PERFORMANCE)
                Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

                if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] <= tol )
                {
                    /* done: the preconditioner is not applied to this residual */
                    ++i;
                    break;
                }
            }

            /* p = G^T G r with the ghost entries of r, r.p */
            if ( system->N > system->n )
            {
                GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->r2,
                        RVEC2_PTR_TYPE, bs, s );
            }
            k_dual_fsai_gather_gr <<< (gpu_fsai_rows + bs - 1) / bs, bs,
                                  sizeof(real) * 2 * bs, s >>>
                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                  workspace->d_workspace->q2, sums, gpu_fsai_rows, system->n );
            Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    system->n, bs, s );
            hipCheckError( );
            sHipMemcpyAsync( redux, sums, sizeof(real) * 6, hipMemcpyDeviceToHost,
                    s, __FILE__, __LINE__ );
            hipStreamSynchronize( s );

#if defined(LOG_PERFORMANCE)
            Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

            if ( lazy == TRUE )
            {
                ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD );
                Check_MPI_Error( ret, __FILE__, __LINE__ );
                redux[2] = r_norm[0] * r_norm[0];
                redux[3] = r_norm[1] * r_norm[1];
            }
            else
            {
                ret = MPI_Allreduce( MPI_IN_PLACE, redux, 6, MPI_DOUBLE, MPI_SUM,
                        MPI_COMM_WORLD );
                Check_MPI_Error( ret, __FILE__, __LINE__ );
                xs[0] = redux[4];
                xs[1] = redux[5];
                have_xs = TRUE;
            }
            red_done = TRUE;
        }
        else if ( fsai == TRUE )
        {
            Dual_FSAI_Step( system, mpi_data, workspace, x, alpha, TRUE, system->n, redux,
                    control->gpu_block_size, s );
        }
        else if ( control->cm_solver_pre_comp_type == JACOBI_PC )
        {
            /* one kernel and one readback for the vector updates, the Jacobi
             * preconditioner and both dot products */
            Dual_CG_Fused_Update( workspace, x, alpha, system->n, redux,
                    control->gpu_block_size, s );
        }
        else
        {
            Vector_Add_rvec2( x, alpha[0], alpha[1],
                    workspace->d_workspace->d2, system->n, GPU_ARG );
            Vector_Add_rvec2( workspace->d_workspace->r2, -1.0 * alpha[0], -1.0 * alpha[1],
                    workspace->d_workspace->q2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
            Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

            dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                    workspace->d_workspace->r2, workspace->d_workspace->q2, FALSE, LEFT, s );
            dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                    workspace->d_workspace->q2, workspace->d_workspace->p2, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
            Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

            Dot_local_rvec2( workspace, workspace->d_workspace->r2,
                    workspace->d_workspace->p2, system->n, &redux[0], &redux[1], GPU_ARG );
            Dot_local_rvec2( workspace, workspace->d_workspace->p2,
                    workspace->d_workspace->p2, system->n, &redux[2], &redux[3], GPU_ARG );

#if defined(LOG_PERFORMANCE)
            Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
        }

        if ( red_done == FALSE )
        {
            ret = MPI_Allreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sig_old[0] = sig_new[0];
        sig_old[1] = sig_new[1];
        sig_new[0] = redux[0];
        sig_new[1] = redux[1];
        r_norm[0] = SQRT( redux[2] );
        r_norm[1] = SQRT( redux[3] );
        beta[0] = sig_new[0] / sig_old[0];
        beta[1] = sig_new[1] / sig_old[1];
        /* d = p + beta * d */
        Vector_Sum_rvec2( workspace->d_workspace->d2,
                1.0, 1.0, workspace->d_workspace->p2,
                beta[0], beta[1], workspace->d_workspace->d2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    /* (with FSAI both systems stop together; otherwise the system that goes on alone
     * below is reported as it was here) */
    cg_last_res[0] = r_norm[0] / b_norm[0];
    cg_last_res[1] = r_norm[1] / b_norm[1];

    /* mgpu step 151: the ghost entries of x followed every update, and the sums of x over
     * all ranks came with the last reduction (not if one system goes on alone below) */
    if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] <= tol )
    {
        gpu_qeq_gx_final = gx;
        if ( have_xs == TRUE )
        {
            cg_chain_xsum[0] = xs[0];
            cg_chain_xsum[1] = xs[1];
            cg_chain_xsum_ok = TRUE;
            cg_chain_xsum_global = TRUE;
        }
    }

    if ( r_norm[0] / b_norm[0] > tol && r_norm[1] / b_norm[1] <= tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->s,
                workspace->d_workspace->x, 0, system->n, GPU_ARG );

        i += GPU_CG( system, control, data, workspace, H,
                workspace->d_workspace->b_s, tol,
                workspace->d_workspace->s, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->s, 0, system->n, GPU_ARG );
    }
    else if ( r_norm[1] / b_norm[1] > tol && r_norm[0] / b_norm[0] <= tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->t,
                workspace->d_workspace->x, 1, system->n, GPU_ARG );

        i += GPU_CG( system, control, data, workspace, H,
                workspace->d_workspace->b_t, tol,
                workspace->d_workspace->t, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->t, 1, system->n, GPU_ARG );
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual CG convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", r_norm[0] / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", r_norm[1] / b_norm[1] );
    }

    return i;
}


/* Preconditioned Conjugate Gradient Method */
int GPU_CG( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, real const * const b, real tol,
        real * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    real tmp, alpha, beta, r_norm, b_norm;
    real sig_old, sig_new;
    real redux[3];
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->q, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum( workspace->d_workspace->r, 1.0, b,
            -1.0, workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r, workspace->d_workspace->q, fresh_pre, LEFT, s );
    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->q, workspace->d_workspace->d, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    redux[0] = Dot_local( workspace, workspace->d_workspace->r,
            workspace->d_workspace->d, system->n, GPU_ARG );
    redux[1] = Dot_local( workspace, workspace->d_workspace->d,
            workspace->d_workspace->d, system->n, GPU_ARG );
    redux[2] = Dot_local( workspace, b, b, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 3, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    sig_new = redux[0];
    r_norm = SQRT( redux[1] );
    b_norm = SQRT( redux[2] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters && r_norm / b_norm > tol; ++i )
    {
        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d, system->N, workspace->d_workspace->q, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        tmp = Dot( workspace, workspace->d_workspace->d, workspace->d_workspace->q,
                system->n, MPI_COMM_WORLD, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        alpha = sig_new / tmp;
        Vector_Add( x, alpha, workspace->d_workspace->d, system->n, GPU_ARG );
        Vector_Add( workspace->d_workspace->r, -1.0 * alpha,
                workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->r, workspace->d_workspace->q, FALSE, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->q, workspace->d_workspace->p, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        redux[0] = Dot_local( workspace, workspace->d_workspace->r,
                workspace->d_workspace->p, system->n, GPU_ARG );
        redux[1] = Dot_local( workspace, workspace->d_workspace->p,
                workspace->d_workspace->p, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sig_old = sig_new;
        sig_new = redux[0];
        r_norm = SQRT( redux[1] );
        beta = sig_new / sig_old;
        Vector_Sum( workspace->d_workspace->d, 1.0, workspace->d_workspace->p,
                beta, workspace->d_workspace->d, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: CG convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error: %e\n", r_norm / b_norm );
    }

    return i;
}


/* Bi-conjugate gradient stabalized method with left preconditioning for
 * solving nonsymmetric linear systems
 * Note: this version is for the dual QEq solver
 *
 * system: 
 * workspace: struct containing storage for workspace for the linear solver
 * control: struct containing parameters governing the simulation and numeric methods
 * data: struct containing simulation data (e.g., atom info)
 * H: sparse, symmetric matrix in CSR format
 * b: right-hand side of the linear system
 * tol: tolerence compared against the relative residual for determining convergence
 * x: inital guess
 * mpi_data: 
 *
 * Reference: Netlib (in MATLAB)
 *  http://www.netlib.org/templates/matlab/bicgstab.m
 * */
int GPU_dual_BiCGStab( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    rvec2 tmp, alpha, beta, omega, sigma, rho, rho_old, r_norm, b_norm;
    real redux[4];
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->d2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->d2, system->n, GPU_ARG );
    Dot_local_rvec2( workspace, b,
            b, system->n, &redux[0], &redux[1], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->r2,
            workspace->d_workspace->r2, system->n, &redux[2], &redux[3], GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    b_norm[0] = SQRT( redux[0] );
    b_norm[1] = SQRT( redux[1] );
    r_norm[0] = SQRT( redux[2] );
    r_norm[1] = SQRT( redux[3] );
    if ( b_norm[0] == 0.0 )
    {
        b_norm[0] = 1.0;
    }
    if ( b_norm[1] == 0.0 )
    {
        b_norm[1] = 1.0;
    }
    Vector_Copy_rvec2( workspace->d_workspace->r_hat2,
            workspace->d_workspace->r2, system->n, GPU_ARG );
    omega[0] = 1.0;
    omega[1] = 1.0;
    rho[0] = 1.0;
    rho[1] = 1.0;

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        if ( r_norm[0] / b_norm[0] <= tol || r_norm[1] / b_norm[1] <= tol )
        {
            break;
        }

        Dot_local_rvec2( workspace, workspace->d_workspace->r_hat2,
                workspace->d_workspace->r2, system->n, &redux[0], &redux[1], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        rho[0] = redux[0];
        rho[1] = redux[1];
        if ( rho[0] == 0.0 || rho[1] == 0.0 )
        {
            break;
        }
        if ( i > 0 )
        {
            beta[0] = (rho[0] / rho_old[0]) * (alpha[0] / omega[0]);
            beta[1] = (rho[1] / rho_old[1]) * (alpha[1] / omega[1]);
            Vector_Sum_rvec2( workspace->d_workspace->q2,
                    1.0, 1.0, workspace->d_workspace->p2,
                    -1.0 * omega[0], -1.0 * omega[1], workspace->d_workspace->z2, system->n, GPU_ARG );
            Vector_Sum_rvec2( workspace->d_workspace->p2,
                    1.0, 1.0, workspace->d_workspace->r2,
                    beta[0], beta[1], workspace->d_workspace->q2, system->n, GPU_ARG );
        }
        else
        {
            Vector_Copy_rvec2( workspace->d_workspace->p2,
                    workspace->d_workspace->r2, system->n, GPU_ARG );
        }

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->p2, workspace->d_workspace->y2,
                i == 0 ? fresh_pre : FALSE, LEFT, s );
        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->y2, workspace->d_workspace->d2,
                i == 0 ? fresh_pre : FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d2, system->N, workspace->d_workspace->z2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        Dot_local_rvec2( workspace, workspace->d_workspace->r_hat2,
                workspace->d_workspace->z2, system->n, &redux[0], &redux[1], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        tmp[0] = redux[0];
        tmp[1] = redux[1];
        alpha[0] = rho[0] / tmp[0];
        alpha[1] = rho[1] / tmp[1];
        Vector_Sum_rvec2( workspace->d_workspace->q2,
                1.0, 1.0, workspace->d_workspace->r2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->z2, system->n, GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->q2,
                workspace->d_workspace->q2, system->n, &redux[0], &redux[1], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        tmp[0] = redux[0];
        tmp[1] = redux[1];
        /* early convergence check */
        if ( tmp[0] < tol || tmp[1] < tol )
        {
            Vector_Add_rvec2( x, alpha[0], alpha[1], workspace->d_workspace->d2,
                    system->n, GPU_ARG );
            break;
        }

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->q2, workspace->d_workspace->y2, fresh_pre, LEFT, s );
        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->y2, workspace->d_workspace->q_hat2, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->q_hat2, system->N, workspace->d_workspace->y2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        Dot_local_rvec2( workspace, workspace->d_workspace->y2,
                workspace->d_workspace->q2, system->n, &redux[0], &redux[1], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->y2,
                workspace->d_workspace->y2, system->n, &redux[2], &redux[3], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sigma[0] = redux[0];
        sigma[1] = redux[1];
        tmp[0] = redux[2];
        tmp[1] = redux[3];
        omega[0] = sigma[0] / tmp[0];
        omega[1] = sigma[1] / tmp[1];
        Vector_Sum_rvec2( workspace->d_workspace->g2,
                alpha[0], alpha[1], workspace->d_workspace->d2,
                omega[0], omega[1], workspace->d_workspace->q_hat2, system->n, GPU_ARG );
        Vector_Add_rvec2( x, 1.0, 1.0, workspace->d_workspace->g2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->r2,
                1.0, 1.0, workspace->d_workspace->q2,
                -1.0 * omega[0], -1.0 * omega[1], workspace->d_workspace->y2, system->n, GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->r2,
                workspace->d_workspace->r2, system->n, &redux[0], &redux[1], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        r_norm[0] = SQRT( redux[0] );
        r_norm[1] = SQRT( redux[1] );
        if ( omega[0] == 0.0 || omega[1] == 0.0 )
        {
            break;
        }
        rho_old[0] = rho[0];
        rho_old[1] = rho[1];

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->t,
                workspace->d_workspace->x, 1, system->n, GPU_ARG );

        i += GPU_BiCGStab( system, control, data, workspace, H,
                workspace->d_workspace->b_t, tol,
                workspace->d_workspace->t, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->t, 1, system->n, GPU_ARG );
    }
    else if ( r_norm[1] / b_norm[1] <= tol && r_norm[0] / b_norm[0] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->s,
                workspace->d_workspace->x, 0, system->n, GPU_ARG );

        i += GPU_BiCGStab( system, control, data, workspace, H,
                workspace->d_workspace->b_s, tol,
                workspace->d_workspace->s, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->s, 0, system->n, GPU_ARG );
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual BiCGStab convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", r_norm[0] / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", r_norm[1] / b_norm[1] );
    }

    return i;
}


/* Bi-conjugate gradient stabalized method with left preconditioning for
 * solving nonsymmetric linear systems
 *
 * system: 
 * workspace: struct containing storage for workspace for the linear solver
 * control: struct containing parameters governing the simulation and numeric methods
 * data: struct containing simulation data (e.g., atom info)
 * H: sparse, symmetric matrix in CSR format
 * b: right-hand side of the linear system
 * tol: tolerence compared against the relative residual for determining convergence
 * x: inital guess
 * mpi_data: 
 *
 * Reference: Netlib (in MATLAB)
 *  http://www.netlib.org/templates/matlab/bicgstab.m
 * */
int GPU_BiCGStab( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, real const * const b, real tol,
        real * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    real tmp, alpha, beta, omega, sigma, rho, rho_old, r_norm, b_norm;
    real redux[2];
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->d, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum( workspace->d_workspace->r, 1.0, b,
            -1.0, workspace->d_workspace->d, system->n, GPU_ARG );
    redux[0] = Dot_local( workspace, b, b, system->n, GPU_ARG );
    redux[1] = Dot_local( workspace, workspace->d_workspace->r,
            workspace->d_workspace->r, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
            MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    b_norm = SQRT( redux[0] );
    r_norm = SQRT( redux[1] );
    if ( b_norm == 0.0 )
    {
        b_norm = 1.0;
    }
    Vector_Copy( workspace->d_workspace->r_hat,
            workspace->d_workspace->r, system->n, GPU_ARG );
    omega = 1.0;
    rho = 1.0;

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    for ( i = 0; i < control->cm_solver_max_iters && r_norm / b_norm > tol; ++i )
    {
        redux[0] = Dot_local( workspace, workspace->d_workspace->r_hat,
                workspace->d_workspace->r, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 1, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        rho = redux[0];
        if ( rho == 0.0 )
        {
            break;
        }
        if ( i > 0 )
        {
            beta = (rho / rho_old) * (alpha / omega);
            Vector_Sum( workspace->d_workspace->q,
                    1.0, workspace->d_workspace->p,
                    -1.0 * omega, workspace->d_workspace->z, system->n, GPU_ARG );
            Vector_Sum( workspace->d_workspace->p,
                    1.0, workspace->d_workspace->r,
                    beta, workspace->d_workspace->q, system->n, GPU_ARG );
        }
        else
        {
            Vector_Copy( workspace->d_workspace->p,
                    workspace->d_workspace->r, system->n, GPU_ARG );
        }

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->p, workspace->d_workspace->y,
                i == 0 ? fresh_pre : FALSE, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->y, workspace->d_workspace->d,
                i == 0 ? fresh_pre : FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->d, system->N, workspace->d_workspace->z, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        redux[0] = Dot_local( workspace, workspace->d_workspace->r_hat,
                workspace->d_workspace->z, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 1, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        tmp = redux[0];
        alpha = rho / tmp;
        Vector_Sum( workspace->d_workspace->q,
                1.0, workspace->d_workspace->r,
                -1.0 * alpha, workspace->d_workspace->z, system->n, GPU_ARG );
        redux[0] = Dot_local( workspace, workspace->d_workspace->q,
                workspace->d_workspace->q, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 1, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        tmp = redux[0];
        /* early convergence check */
        if ( tmp < tol )
        {
            Vector_Add( x, alpha, workspace->d_workspace->d, system->n, GPU_ARG );
            break;
        }

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->q, workspace->d_workspace->y, fresh_pre, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->y, workspace->d_workspace->q_hat, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->q_hat, system->N, workspace->d_workspace->y, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        redux[0] = Dot_local( workspace, workspace->d_workspace->y,
                workspace->d_workspace->q, system->n, GPU_ARG );
        redux[1] = Dot_local( workspace, workspace->d_workspace->y,
                workspace->d_workspace->y, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        sigma = redux[0];
        tmp = redux[1];
        omega = sigma / tmp;
        Vector_Sum( workspace->d_workspace->g,
                alpha, workspace->d_workspace->d,
                omega, workspace->d_workspace->q_hat, system->n, GPU_ARG );
        Vector_Add( x, 1.0, workspace->d_workspace->g, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->r,
                1.0, workspace->d_workspace->q,
                -1.0 * omega, workspace->d_workspace->y, system->n, GPU_ARG );
        redux[0] = Dot_local( workspace, workspace->d_workspace->r,
                workspace->d_workspace->r, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, redux, 1, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        r_norm = SQRT( redux[0] );
        if ( omega == 0.0 )
        {
            break;
        }
        rho_old = rho;

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: BiCGStab convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error: %e\n", r_norm / b_norm );
    }

    return i;
}


/* Dual iteration for the Pipelined Preconditioned Conjugate Gradient Method
 * for QEq (2 simultaneous solves)
 *
 * References:
 * 1) Hiding global synchronization latency in the preconditioned Conjugate Gradient algorithm,
 *  P. Ghysels and W. Vanroose, Parallel Computing, 2014.
 * 2) Scalable Non-blocking Preconditioned Conjugate Gradient Methods,
 *  Paul R. Eller and William Gropp, SC '16 Proceedings of the International Conference
 *  for High Performance Computing, Networking, Storage and Analysis, 2016.
 *  */
int GPU_dual_PIPECG( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    rvec2 alpha, beta, delta, gamma_old, gamma_new, r_norm, b_norm;
    real redux[8];
    MPI_Request req;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->u2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->u2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r2, workspace->d_workspace->m2, fresh_pre, LEFT, s );
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->m2, workspace->d_workspace->u2, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->u2, system->N, workspace->d_workspace->w2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Dot_local_rvec2( workspace, workspace->d_workspace->w2,
            workspace->d_workspace->u2, system->n, &redux[0], &redux[1], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->r2,
            workspace->d_workspace->u2, system->n, &redux[2], &redux[3], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->u2,
            workspace->d_workspace->u2, system->n, &redux[4], &redux[5], GPU_ARG );
    Dot_local_rvec2( workspace, b, b, system->n, &redux[6], &redux[7], GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 8, MPI_DOUBLE, MPI_SUM,
            MPI_COMM_WORLD, &req );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->w2, workspace->d_workspace->n2, FALSE, LEFT, s );
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->n2, workspace->d_workspace->m2, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->m2, system->N, workspace->d_workspace->n2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    delta[0] = redux[0];
    delta[1] = redux[1];
    gamma_new[0] = redux[2];
    gamma_new[1] = redux[3];
    r_norm[0] = SQRT( redux[4] );
    r_norm[1] = SQRT( redux[5] );
    b_norm[0] = SQRT( redux[6] );
    b_norm[1] = SQRT( redux[7] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        if ( r_norm[0] / b_norm[0] <= tol || r_norm[1] / b_norm[1] <= tol )
        {
            break;
        }

        if ( i > 0 )
        {
            beta[0] = gamma_new[0] / gamma_old[0];
            beta[1] = gamma_new[1] / gamma_old[1];
            alpha[0] = gamma_new[0] / (delta[0] - beta[0] / alpha[0] * gamma_new[0]);
            alpha[1] = gamma_new[1] / (delta[1] - beta[1] / alpha[1] * gamma_new[1]);
        }
        else
        {
            beta[0] = 0.0;
            beta[1] = 0.0;
            alpha[0] = gamma_new[0] / delta[0];
            alpha[1] = gamma_new[1] / delta[1];
        }

        Vector_Sum_rvec2( workspace->d_workspace->z2, 1.0, 1.0, workspace->d_workspace->n2,
                beta[0], beta[1], workspace->d_workspace->z2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->q2, 1.0, 1.0, workspace->d_workspace->m2,
                beta[0], beta[1], workspace->d_workspace->q2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->p2, 1.0, 1.0, workspace->d_workspace->u2,
                beta[0], beta[1], workspace->d_workspace->p2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->d2, 1.0, 1.0, workspace->d_workspace->w2,
                beta[0], beta[1], workspace->d_workspace->d2, system->n, GPU_ARG );
        Vector_Sum_rvec2( x, 1.0, 1.0, x,
                alpha[0], alpha[1], workspace->d_workspace->p2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->u2, 1.0, 1.0, workspace->d_workspace->u2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->q2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->w2, 1.0, 1.0, workspace->d_workspace->w2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->z2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, workspace->d_workspace->r2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->d2, system->n, GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->w2,
                workspace->d_workspace->u2, system->n, &redux[0], &redux[1], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->r2,
                workspace->d_workspace->u2, system->n, &redux[2], &redux[3], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->u2,
                workspace->d_workspace->u2, system->n, &redux[4], &redux[5], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 6, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD, &req );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->w2, workspace->d_workspace->n2, FALSE, LEFT, s );
        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->n2, workspace->d_workspace->m2, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->m2, system->N, workspace->d_workspace->n2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        gamma_old[0] = gamma_new[0];
        gamma_old[1] = gamma_new[1];

        ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        delta[0] = redux[0];
        delta[1] = redux[1];
        gamma_new[0] = redux[2];
        gamma_new[1] = redux[3];
        r_norm[0] = SQRT( redux[4] );
        r_norm[1] = SQRT( redux[5] );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }

    if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->t,
                workspace->d_workspace->x, 1, system->n, GPU_ARG );

        i += GPU_PIPECG( system, control, data, workspace, H,
                workspace->d_workspace->b_t, tol,
                workspace->d_workspace->t, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->t, 1, system->n, GPU_ARG );
    }
    else if ( r_norm[1] / b_norm[1] <= tol && r_norm[0] / b_norm[0] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->s,
                workspace->d_workspace->x, 0, system->n, GPU_ARG );

        i += GPU_PIPECG( system, control, data, workspace, H,
                workspace->d_workspace->b_s, tol,
                workspace->d_workspace->s, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->s, 0, system->n, GPU_ARG );
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual PIPECG convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", r_norm[0] / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", r_norm[1] / b_norm[1] );
    }

    return i;
}


/* Pipelined Preconditioned Conjugate Gradient Method
 *
 * References:
 * 1) Hiding global synchronization latency in the preconditioned Conjugate Gradient algorithm,
 *  P. Ghysels and W. Vanroose, Parallel Computing, 2014.
 * 2) Scalable Non-blocking Preconditioned Conjugate Gradient Methods,
 *  Paul R. Eller and William Gropp, SC '16 Proceedings of the International Conference
 *  for High Performance Computing, Networking, Storage and Analysis, 2016.
 *  */
int GPU_PIPECG( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, real const * const b, real tol,
        real * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    real alpha, beta, delta, gamma_old, gamma_new, r_norm, b_norm;
    real redux[4];
    MPI_Request req;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->u, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum( workspace->d_workspace->r, 1.0, b,
            -1.0, workspace->d_workspace->u, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r, workspace->d_workspace->m, fresh_pre, LEFT, s );
    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->m, workspace->d_workspace->u, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->u, system->N, workspace->d_workspace->w, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    redux[0] = Dot_local( workspace, workspace->d_workspace->w,
            workspace->d_workspace->u, system->n, GPU_ARG );
    redux[1] = Dot_local( workspace, workspace->d_workspace->r,
            workspace->d_workspace->u, system->n, GPU_ARG );
    redux[2] = Dot_local( workspace, workspace->d_workspace->u,
            workspace->d_workspace->u, system->n, GPU_ARG );
    redux[3] = Dot_local( workspace, b, b, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE, MPI_SUM,
            MPI_COMM_WORLD, &req );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->w, workspace->d_workspace->n, FALSE, LEFT, s );
    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->n, workspace->d_workspace->m, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->m, system->N, workspace->d_workspace->n, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    delta = redux[0];
    gamma_new = redux[1];
    r_norm = SQRT( redux[2] );
    b_norm = SQRT( redux[3] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters && r_norm / b_norm > tol; ++i )
    {
        if ( i > 0 )
        {
            beta = gamma_new / gamma_old;
            alpha = gamma_new / (delta - beta / alpha * gamma_new);
        }
        else
        {
            beta = 0.0;
            alpha = gamma_new / delta;
        }

        Vector_Sum( workspace->d_workspace->z, 1.0, workspace->d_workspace->n,
                beta, workspace->d_workspace->z, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->q, 1.0, workspace->d_workspace->m,
                beta, workspace->d_workspace->q, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->p, 1.0, workspace->d_workspace->u,
                beta, workspace->d_workspace->p, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->d, 1.0, workspace->d_workspace->w,
                beta, workspace->d_workspace->d, system->n, GPU_ARG );
        Vector_Sum( x, 1.0, x,
                alpha, workspace->d_workspace->p, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->u, 1.0, workspace->d_workspace->u,
                -1.0 * alpha, workspace->d_workspace->q, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->w, 1.0, workspace->d_workspace->w,
                -1.0 * alpha, workspace->d_workspace->z, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->r, 1.0, workspace->d_workspace->r,
                -1.0 * alpha, workspace->d_workspace->d, system->n, GPU_ARG );
        redux[0] = Dot_local( workspace, workspace->d_workspace->w,
                workspace->d_workspace->u, system->n, GPU_ARG );
        redux[1] = Dot_local( workspace, workspace->d_workspace->r,
                workspace->d_workspace->u, system->n, GPU_ARG );
        redux[2] = Dot_local( workspace, workspace->d_workspace->u,
                workspace->d_workspace->u, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 3, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD, &req );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->w, workspace->d_workspace->n, FALSE, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->n, workspace->d_workspace->m, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->m, system->N, workspace->d_workspace->n, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        gamma_old = gamma_new;

        ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        delta = redux[0];
        gamma_new = redux[1];
        r_norm = SQRT( redux[2] );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: PIPECG convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error: %e\n", r_norm / b_norm );
    }

    return i;
}


/* Dual iteration for the Pipelined Preconditioned Conjugate Residual Method
 * for QEq (2 simultaneous solves)
 *
 * References:
 * 1) Hiding global synchronization latency in the preconditioned Conjugate Gradient algorithm,
 *  P. Ghysels and W. Vanroose, Parallel Computing, 2014.
 *  */
int GPU_dual_PIPECR( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, rvec2 const * const b, real tol,
        rvec2 * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    rvec2 alpha, beta, delta, gamma_old, gamma_new, r_norm, b_norm;
    real redux[6];
    MPI_Request req;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->u2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->u2, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r2, workspace->d_workspace->n2, fresh_pre, LEFT, s );
    dual_apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->n2, workspace->d_workspace->u2, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    Dot_local_rvec2( workspace, b, b, system->n, &redux[0], &redux[1], GPU_ARG );
    Dot_local_rvec2( workspace, workspace->d_workspace->u2,
            workspace->d_workspace->u2, system->n, &redux[2], &redux[3], GPU_ARG );

    ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 4, MPI_DOUBLE, MPI_SUM,
            MPI_COMM_WORLD, &req );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->u2, system->N, workspace->d_workspace->w2, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    b_norm[0] = SQRT( redux[0] );
    b_norm[1] = SQRT( redux[1] );
    r_norm[0] = SQRT( redux[2] );
    r_norm[1] = SQRT( redux[3] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters; ++i )
    {
        if ( r_norm[0] / b_norm[0] <= tol || r_norm[1] / b_norm[1] <= tol )
        {
            break;
        }

        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->w2, workspace->d_workspace->n2, FALSE, LEFT, s );
        dual_apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->n2, workspace->d_workspace->m2, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        Dot_local_rvec2( workspace, workspace->d_workspace->w2,
                workspace->d_workspace->u2, system->n, &redux[0], &redux[1], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->m2,
                workspace->d_workspace->w2, system->n, &redux[2], &redux[3], GPU_ARG );
        Dot_local_rvec2( workspace, workspace->d_workspace->u2,
                workspace->d_workspace->u2, system->n, &redux[4], &redux[5], GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 6, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD, &req );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        Dual_Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->m2, system->N, workspace->d_workspace->n2, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        gamma_new[0] = redux[0];
        gamma_new[1] = redux[1];
        delta[0] = redux[2];
        delta[1] = redux[3];
        r_norm[0] = SQRT( redux[4] );
        r_norm[1] = SQRT( redux[5] );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        if ( i > 0 )
        {
            beta[0] = gamma_new[0] / gamma_old[0];
            beta[1] = gamma_new[1] / gamma_old[1];
            alpha[0] = gamma_new[0] / (delta[0] - beta[0] / alpha[0] * gamma_new[0]);
            alpha[1] = gamma_new[1] / (delta[1] - beta[1] / alpha[1] * gamma_new[1]);
        }
        else
        {
            beta[0] = 0.0;
            beta[1] = 0.0;
            alpha[0] = gamma_new[0] / delta[0];
            alpha[1] = gamma_new[1] / delta[1];
        }

        Vector_Sum_rvec2( workspace->d_workspace->z2, 1.0, 1.0, workspace->d_workspace->n2,
                beta[0], beta[1], workspace->d_workspace->z2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->q2, 1.0, 1.0, workspace->d_workspace->m2,
                beta[0], beta[1], workspace->d_workspace->q2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->p2, 1.0, 1.0, workspace->d_workspace->u2,
                beta[0], beta[1], workspace->d_workspace->p2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->d2, 1.0, 1.0, workspace->d_workspace->w2,
                beta[0], beta[1], workspace->d_workspace->d2, system->n, GPU_ARG );
        Vector_Sum_rvec2( x, 1.0, 1.0, x,
                alpha[0], alpha[1], workspace->d_workspace->p2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->u2, 1.0, 1.0, workspace->d_workspace->u2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->q2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->w2, 1.0, 1.0, workspace->d_workspace->w2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->z2, system->n, GPU_ARG );
        Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, workspace->d_workspace->r2,
                -1.0 * alpha[0], -1.0 * alpha[1], workspace->d_workspace->d2, system->n, GPU_ARG );

        gamma_old[0] = gamma_new[0];
        gamma_old[1] = gamma_new[1];

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    if ( r_norm[0] / b_norm[0] <= tol && r_norm[1] / b_norm[1] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->t,
                workspace->d_workspace->x, 1, system->n, GPU_ARG );

        i += GPU_PIPECR( system, control, data, workspace, H,
                workspace->d_workspace->b_t, tol,
                workspace->d_workspace->t, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->t, 1, system->n, GPU_ARG );
    }
    else if ( r_norm[1] / b_norm[1] <= tol && r_norm[0] / b_norm[0] > tol )
    {
        Vector_Copy_From_rvec2( workspace->d_workspace->s,
                workspace->d_workspace->x, 0, system->n, GPU_ARG );

        i += GPU_PIPECR( system, control, data, workspace, H,
                workspace->d_workspace->b_s, tol,
                workspace->d_workspace->s, mpi_data, FALSE, s );

        Vector_Copy_To_rvec2( workspace->d_workspace->x,
                workspace->d_workspace->s, 0, system->n, GPU_ARG );
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: dual PIPECR convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error for s solve: %e\n", r_norm[0] / b_norm[0] );
        fprintf( stderr, "    [INFO] Rel. residual error for t solve: %e\n", r_norm[1] / b_norm[1] );
    }

    return i;
}


/* Pipelined Preconditioned Conjugate Residual Method
 *
 * References:
 * 1) Hiding global synchronization latency in the preconditioned Conjugate Gradient algorithm,
 *  P. Ghysels and W. Vanroose, Parallel Computing, 2014.
 *  */
int GPU_PIPECR( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        sparse_matrix const * const H, real const * const b, real tol,
        real * const x, mpi_datatypes * const mpi_data, int fresh_pre,
        hipStream_t s )
{
    unsigned int i;
    int ret;
    real alpha, beta, delta, gamma_old, gamma_new, r_norm, b_norm;
    real redux[3];
    MPI_Request req;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, x, system->N, workspace->d_workspace->u, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    Vector_Sum( workspace->d_workspace->r, 1.0, b,
            -1.0, workspace->d_workspace->u, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->r, workspace->d_workspace->n, fresh_pre, LEFT, s );
    apply_preconditioner( system, workspace, control, data, mpi_data,
            workspace->d_workspace->n, workspace->d_workspace->u, fresh_pre, RIGHT, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

    redux[0] = Dot_local( workspace, b, b, system->n, GPU_ARG );
    redux[1] = Dot_local( workspace, workspace->d_workspace->u,
            workspace->d_workspace->u, system->n, GPU_ARG );

    ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 2, MPI_DOUBLE, MPI_SUM,
            MPI_COMM_WORLD, &req );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

    Sparse_MatVec( system, control, data, workspace, mpi_data,
            H, workspace->d_workspace->u, system->N, workspace->d_workspace->w, s );

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    b_norm = SQRT( redux[0] );
    r_norm = SQRT( redux[1] );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

    for ( i = 0; i < control->cm_solver_max_iters && r_norm / b_norm > tol; ++i )
    {
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->w, workspace->d_workspace->n, FALSE, LEFT, s );
        apply_preconditioner( system, workspace, control, data, mpi_data,
                workspace->d_workspace->n, workspace->d_workspace->m, FALSE, RIGHT, s );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_pre_app );
#endif

        redux[0] = Dot_local( workspace, workspace->d_workspace->w,
                workspace->d_workspace->u, system->n, GPU_ARG );
        redux[1] = Dot_local( workspace, workspace->d_workspace->m,
                workspace->d_workspace->w, system->n, GPU_ARG );
        redux[2] = Dot_local( workspace, workspace->d_workspace->u,
                workspace->d_workspace->u, system->n, GPU_ARG );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif

        ret = MPI_Iallreduce( MPI_IN_PLACE, redux, 3, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD, &req );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        Sparse_MatVec( system, control, data, workspace, mpi_data,
                H, workspace->d_workspace->m, system->N, workspace->d_workspace->n, s );

#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        ret = MPI_Wait( &req, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        gamma_new = redux[0];
        delta = redux[1];
        r_norm = SQRT( redux[2] );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif

        if ( i > 0 )
        {
            beta = gamma_new / gamma_old;
            alpha = gamma_new / (delta - beta / alpha * gamma_new);
        }
        else
        {
            beta = 0.0;
            alpha = gamma_new / delta;
        }

        Vector_Sum( workspace->d_workspace->z, 1.0, workspace->d_workspace->n,
                beta, workspace->d_workspace->z, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->q, 1.0, workspace->d_workspace->m,
                beta, workspace->d_workspace->q, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->p, 1.0, workspace->d_workspace->u,
                beta, workspace->d_workspace->p, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->d, 1.0, workspace->d_workspace->w,
                beta, workspace->d_workspace->d, system->n, GPU_ARG );
        Vector_Sum( x, 1.0, x,
                alpha, workspace->d_workspace->p, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->u, 1.0, workspace->d_workspace->u,
                -1.0 * alpha, workspace->d_workspace->q, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->w, 1.0, workspace->d_workspace->w,
                -1.0 * alpha, workspace->d_workspace->z, system->n, GPU_ARG );
        Vector_Sum( workspace->d_workspace->r, 1.0, workspace->d_workspace->r,
                -1.0 * alpha, workspace->d_workspace->d, system->n, GPU_ARG );

        gamma_old = gamma_new;

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_vector_ops );
#endif
    }

    if ( i >= control->cm_solver_max_iters )
    {
        fprintf( stderr, "[WARNING] p%d: PIPECR convergence failed (%d iters)\n",
                system->my_rank, i );
        fprintf( stderr, "    [INFO] Rel. residual error: %e\n", r_norm / b_norm );
    }

    return i;
}
