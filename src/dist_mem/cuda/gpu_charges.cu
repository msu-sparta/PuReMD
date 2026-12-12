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

#include "gpu_charges.h"

#include "gpu_allocate.h"
#include "gpu_copy.h"
#include "gpu_reduction.h"
#include "gpu_spar_lin_alg.h"
#include "gpu_utils.h"

#include "../allocate.h"
#include "../charges.h"
#include "../comm_tools.h"
#include "../lin_alg.h"
#include "../tool_box.h"

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
  #include "../basic_comm.h"
#else
  #include "gpu_basic_comm.h"
#endif

#include <cub/device/device_radix_sort.cuh>

/* single rank: ghost atom -> native source atom (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;
/* several ranks: device halo exchange usable (gpu_copy.cu) */
extern int gpu_halo_ok;
/* mgpu step 151 (PUREMD_QEQ_GHOST_X, see gpu_spar_lin_alg.cu) */
extern int gpu_qeq_gx_x0;
extern int gpu_qeq_gx_final;
extern int gpu_qeq_gx_cnt;
/* solves after a setup of the ghost region before the history of a ghost atom holds all
 * the solutions the extrapolation reads, and the window after which the initial guess is
 * exchanged again for that many solves */
#define GX_NEED (4)
#define GX_WIN (64)


//TODO: move k_jacob and jacboi to gpu_lin_alg.cu
GPU_GLOBAL void k_jacobi( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        real * const Hdia_inv, int n  )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    Hdia_inv[i] = 1.0 / sbp[ my_atoms[i].type ].eta;
}


GPU_GLOBAL void k_spline_extrapolate_charges_qeq( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, int cm_init_guess_extrap1,
        int cm_init_guess_extrap2, real * const b_s, real * const b_t,
        real * const s, real * const t, rvec2 * const b, rvec2 * const x, int n )
{
    int i;
    real s_tmp, t_tmp;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    /* RHS vectors for linear system */
    b_s[i] = -1.0 * sbp[ my_atoms[i].type ].chi;
    b_t[i] = -1.0;
#if defined(DUAL_SOLVER)
    b[i][0] = -1.0 * sbp[ my_atoms[i].type ].chi;
    b[i][1] = -1.0;
#endif

    /* no extrapolation, previous solution as initial guess */
    if ( cm_init_guess_extrap1 == 0 )
    {
        s_tmp = my_atoms[i].s[0];
    }
    /* linear */
    else if ( cm_init_guess_extrap1 == 1 )
    {
        s_tmp = 2.0 * my_atoms[i].s[0] - my_atoms[i].s[1];
    }
    /* quadratic */
    else if ( cm_init_guess_extrap1 == 2 )
    {
        s_tmp = my_atoms[i].s[2] + 3.0 * (my_atoms[i].s[0] - my_atoms[i].s[1]);
    }
    /* cubic */
    else if ( cm_init_guess_extrap1 == 3 )
    {
        s_tmp = 4.0 * (my_atoms[i].s[0] + my_atoms[i].s[2])
            - (6.0 * my_atoms[i].s[1] + my_atoms[i].s[3]);
    }
    else
    {
        s_tmp = 0.0;
    }

    /* no extrapolation, previous solution as initial guess */
    if ( cm_init_guess_extrap2 == 0 )
    {
        t_tmp = my_atoms[i].t[0];
    }
    /* linear */
    else if ( cm_init_guess_extrap2 == 1 )
    {
        t_tmp = 2.0 * my_atoms[i].t[0] - my_atoms[i].t[1];
    }
    /* quadratic */
    else if ( cm_init_guess_extrap2 == 2 )
    {
        t_tmp = my_atoms[i].t[2] + 3.0 * (my_atoms[i].t[0] - my_atoms[i].t[1]);
    }
    /* cubic */
    else if ( cm_init_guess_extrap2 == 3 )
    {
        t_tmp = 4.0 * (my_atoms[i].t[0] + my_atoms[i].t[2])
            - (6.0 * my_atoms[i].t[1] + my_atoms[i].t[3]);
    }
    else
    {
        t_tmp = 0.0;
    }

#if defined(DUAL_SOLVER)
    x[i][0] = s_tmp;
    x[i][1] = t_tmp;
#else
    s[i] = s_tmp;
    t[i] = t_tmp;
#endif
}


GPU_GLOBAL void k_extrapolate_charges_qeq_part2( reax_atom * const my_atoms,
        real const * const s, real const * const t, rvec2 const * const x,
        real u, real * const q, int n )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    /* compute charge based on s & t */
#if defined(DUAL_SOLVER)
    my_atoms[i].q = x[i][0] - u * x[i][1];
#else
    my_atoms[i].q = s[i] - u * t[i];
#endif
    q[i] = my_atoms[i].q;

    my_atoms[i].s[3] = my_atoms[i].s[2];
    my_atoms[i].s[2] = my_atoms[i].s[1];
    my_atoms[i].s[1] = my_atoms[i].s[0];
#if defined(DUAL_SOLVER)
    my_atoms[i].s[0] = x[i][0];
#else
    my_atoms[i].s[0] = s[i];
#endif

    my_atoms[i].t[3] = my_atoms[i].t[2];
    my_atoms[i].t[2] = my_atoms[i].t[1];
    my_atoms[i].t[1] = my_atoms[i].t[0];
#if defined(DUAL_SOLVER)
    my_atoms[i].t[0] = x[i][1];
#else
    my_atoms[i].t[0] = t[i];
#endif
}


GPU_GLOBAL void k_update_ghost_atom_charges( reax_atom * const my_atoms,
        real const * const q, int n, int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= (N - n) )
    {
        return;
    }

    my_atoms[n + i].q = q[i];
}


/* single rank: a ghost atom has the charge of its native source atom */
GPU_GLOBAL void k_ghost_charges_self( reax_atom * const my_atoms,
        int const * const ghost_src, int n, int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= (N - n) )
    {
        return;
    }

    my_atoms[n + i].q = my_atoms[ghost_src[n + i]].q;
}


static void jacobi( reax_system const * const system,
        control_params const * const control, storage const * const workspace,
        cudaStream_t s )
{
    k_jacobi <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, 
          workspace->d_workspace->Hdia_inv, system->n );
    cudaCheckError( );
}


/* Routine used for sorting nonzeros within a sparse matrix row;
 *  internally, a combination of qsort and manual sorting is utilized
 *
 * A: sparse matrix for which to sort nonzeros within a row, stored in CSR format
 */
void Sort_Matrix_Rows( sparse_matrix * const A, storage * const workspace,
        cudaStream_t s )
{
    int i, *start, *end, *d_j_temp;
    real *d_val_temp;
    void *d_temp_storage;
    size_t temp_storage_bytes, max_temp_storage_bytes;

    d_temp_storage = NULL;
    temp_storage_bytes = 0;
    max_temp_storage_bytes = 0;

    /* copy row indices from device */
    start = (int *) smalloc( sizeof(int) * A->n_max, __FILE__, __LINE__ );
    end = (int *) smalloc( sizeof(int) * A->n_max, __FILE__, __LINE__ );
    sCudaMemcpyAsync( start, A->start, sizeof(int) * A->n_max, 
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( end, A->end, sizeof(int) * A->n_max, 
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );

    /* make copies of column indices and non-zero values */
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            (sizeof(int) + sizeof(real)) * A->m, __FILE__, __LINE__ );
    d_j_temp = (int *) workspace->d_workspace->scratch[5];
    d_val_temp = (real *) &((int *) workspace->d_workspace->scratch[5])[A->m];
    sCudaMemcpyAsync( d_j_temp, A->j, sizeof(int) * A->m,
            cudaMemcpyDeviceToDevice, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( d_val_temp, A->val, sizeof(real) * A->m,
            cudaMemcpyDeviceToDevice, s, __FILE__, __LINE__ );

    for ( i = 0; i < A->n; ++i )
    {
        /* determine temporary device storage requirements */
        cub::DeviceRadixSort::SortPairs( NULL, temp_storage_bytes,
                &d_j_temp[start[i]], &A->j[start[i]],
                &d_val_temp[start[i]], &A->val[start[i]],
                end[i] - start[i], 0, sizeof(int) * 8, s );
        cudaCheckError( );

        if ( d_temp_storage == NULL )
        {
            /* allocate temporary storage */
            sCudaMalloc( &d_temp_storage, temp_storage_bytes,
                    __FILE__, __LINE__ );

            max_temp_storage_bytes = temp_storage_bytes;
        }
        else if ( max_temp_storage_bytes < temp_storage_bytes )
        {
            /* deallocate temporary storage */
            sCudaFree( d_temp_storage, __FILE__, __LINE__ );

            /* allocate temporary storage */
            sCudaMalloc( &d_temp_storage, temp_storage_bytes,
                    __FILE__, __LINE__ );

            max_temp_storage_bytes = temp_storage_bytes;
        }

        /* run sorting operation */
        cub::DeviceRadixSort::SortPairs( d_temp_storage, temp_storage_bytes,
                &d_j_temp[start[i]], &A->j[start[i]],
                &d_val_temp[start[i]], &A->val[start[i]],
                end[i] - start[i], 0, sizeof(int) * 8, s);
        cudaCheckError( );
    }

    /* deallocate temporary storage */
    sCudaFree( d_temp_storage, __FILE__, __LINE__ );
    sfree( start, __FILE__, __LINE__ );
    sfree( end, __FILE__, __LINE__ );
}


/* PUREMD_QEQ_GHOST_X=2: the exchange of x that mode 1 skips is done here, the ghost
 * entries are compared with what this rank holds, and the local values are kept (the run
 * goes on as with mode 1). which: 0 initial guess, 1 solution */
static void Ghost_X_Check( reax_system const * const system,
        control_params const * const control, storage const * const workspace,
        mpi_datatypes * const mpi_data, int which, cudaStream_t s )
{
    static void *h_loc = NULL, *h_ref = NULL;
    static size_t loc_size = 0, ref_size = 0;
    static double stat[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    static int calls = 0;
    const int ng = system->N - system->n;
    int i, ret;
    double d, all[6];
    rvec2 *loc, *ref;

    if ( ng > 0 )
    {
        sCudaHostAllocCheck( &h_loc, &loc_size, sizeof(rvec2) * ng,
                cudaHostAllocPortable, TRUE, SAFE_ZONE, __FILE__, __LINE__ );
        sCudaHostAllocCheck( &h_ref, &ref_size, sizeof(rvec2) * ng,
                cudaHostAllocPortable, TRUE, SAFE_ZONE, __FILE__, __LINE__ );
        sCudaMemcpyAsync( h_loc, &workspace->d_workspace->x[system->n], sizeof(rvec2) * ng,
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    }
    GPU_Halo_Dist( system, mpi_data, (void *) workspace->d_workspace->x, RVEC2_PTR_TYPE,
            control->gpu_block_size, s );
    if ( ng > 0 )
    {
        sCudaMemcpyAsync( h_ref, &workspace->d_workspace->x[system->n], sizeof(rvec2) * ng,
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        sCudaMemcpyAsync( &workspace->d_workspace->x[system->n], h_loc, sizeof(rvec2) * ng,
                cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
        cudaStreamSynchronize( s );

        loc = (rvec2 *) h_loc;
        ref = (rvec2 *) h_ref;
        /* stat: entries compared, entries that differ, largest difference; per kind */
        for ( i = 0; i < ng; ++i )
        {
            d = FABS( loc[i][0] - ref[i][0] );
            if ( FABS( loc[i][1] - ref[i][1] ) > d )
            {
                d = FABS( loc[i][1] - ref[i][1] );
            }
            stat[which] += 1.0;
            if ( d != 0.0 )
            {
                stat[2 + which] += 1.0;
            }
            if ( d > stat[4 + which] )
            {
                stat[4 + which] = d;
            }
        }
    }

    if ( which == 1 )
    {
        ++calls;
        if ( calls <= 4 || calls % 250 == 0 )
        {
            ret = MPI_Allreduce( stat, all, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Allreduce( &stat[4], &all[4], 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            if ( system->my_rank == MASTER_NODE )
            {
                fprintf( stderr, "[INFO] QEQ_GHOST_X test after %d solves: ghost entries of the initial guess compared %.0f, differing %.0f, largest difference %.3e; of the solution compared %.0f, differing %.0f, largest difference %.3e\n",
                        calls, all[0], all[2], all[4], all[1], all[3], all[5] );
            }
        }
    }
}


static void Spline_Extrapolate_Charges_QEq( reax_system const * const system,
        control_params const * const control,
        simulation_data const * const data,
        storage const * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    int nx;

    /* mgpu step 151 (PUREMD_QEQ_GHOST_X): once the history of the ghost atoms holds the
     * last solutions, their initial guess is extrapolated here like that of the native
     * atoms and the solver does not exchange x before its first product */
    nx = system->n;
    gpu_qeq_gx_x0 = FALSE;
    if ( control->nprocs > 1 && GPU_QEq_Ghost_X( system, control ) != 0
            && gpu_halo_ok == TRUE && gpu_ghost_src_ok == FALSE
            && gpu_qeq_gx_cnt % GX_WIN >= GX_NEED )
    {
        nx = system->N;
        gpu_qeq_gx_x0 = TRUE;
    }

    k_spline_extrapolate_charges_qeq <<< (nx + control->gpu_block_size - 1) / control->gpu_block_size,
                                     control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, 
          control->cm_init_guess_extrap1, control->cm_init_guess_extrap2,
          workspace->d_workspace->b_s, workspace->d_workspace->b_t,
          workspace->d_workspace->s, workspace->d_workspace->t,
          workspace->d_workspace->b, workspace->d_workspace->x, nx );
    cudaCheckError( );

    if ( gpu_qeq_gx_x0 == TRUE && GPU_QEq_Ghost_X( system, control ) == 2 )
    {
        Ghost_X_Check( system, control, workspace, mpi_data, 0, s );
    }
}


static void Spline_Extrapolate_Charges_EE( reax_system const * const system,
        control_params const * const control,
        simulation_data const * const data,
        storage const * const workspace,
        mpi_datatypes const * const mpi_data, cudaStream_t s )
{
}


static void Setup_Preconditioner_QEq( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
//    int ret;
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    switch ( control->cm_solver_pre_comp_type )
    {
        case NONE_PC:
            break;

        case JACOBI_PC:
            break;

        case ICHOLT_PC:
        case ILUT_PC:
        case ILUTP_PC:
        case FG_ILUT_PC:
            fprintf( stderr, "[ERROR] Unsupported preconditioner computation method (%d). Terminating...\n",
                   control->cm_solver_pre_comp_type );
            exit( INVALID_INPUT );
            break;

        case SAI_PC:
            if ( workspace->H.allocated == FALSE )
            {
                Allocate_Matrix( &workspace->H,
                        workspace->d_workspace->H.n, workspace->d_workspace->H.n_max,
                        workspace->d_workspace->H.m, workspace->d_workspace->H.format );
            }
            else if ( workspace->H.m < workspace->d_workspace->H.m
                   || workspace->H.n_max < workspace->d_workspace->H.n_max )
            {
                Deallocate_Matrix( &workspace->H );
                Allocate_Matrix( &workspace->H,
                        workspace->d_workspace->H.n, workspace->d_workspace->H.n_max,
                        workspace->d_workspace->H.m, workspace->d_workspace->H.format );
            }

            GPU_Copy_Matrix_Device_to_Host( &workspace->H,
                    &workspace->d_workspace->H, s );

            setup_sparse_approx_inverse( system, data,
                    &workspace->H, &workspace->H_spar_patt, 
                    control->nprocs, control->cm_solver_pre_comp_sai_thres );
            break;

        default:
            fprintf( stderr, "[ERROR] Unrecognized preconditioner computation method (%d). Terminating...\n",
                   control->cm_solver_pre_comp_type );
            exit( INVALID_INPUT );
            break;
    }

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_comp );
#endif
}


static void Setup_Preconditioner_EE( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes const * const mpi_data, cudaStream_t s )
{
}


static void Setup_Preconditioner_ACKS2( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes const * const mpi_data, cudaStream_t s )
{
}


static void Compute_Preconditioner_QEq( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    if ( control->cm_solver_pre_comp_type == JACOBI_PC )
    {
        jacobi( system, control, workspace, s );
    }
    else if ( control->cm_solver_pre_comp_type == SAI_PC )
    {
#if defined(HAVE_LAPACKE) || defined(HAVE_LAPACKE_MKL)
        sparse_approx_inverse( system, data, mpi_data,
                &workspace->H, &workspace->H_spar_patt,
                &workspace->H_app_inv, control->nprocs );

        if ( workspace->d_workspace->H_app_inv.allocated == FALSE )
        {
            GPU_Allocate_Matrix( &workspace->d_workspace->H_app_inv,
                    workspace->H_app_inv.n, workspace->H_app_inv.n_max,
                    workspace->H_app_inv.m, workspace->H_app_inv.format, s );
        }
        else if ( workspace->d_workspace->H_app_inv.m < workspace->H_app_inv.m
               || workspace->d_workspace->H_app_inv.n_max < workspace->H_app_inv.n_max )
        {
            GPU_Deallocate_Matrix( &workspace->d_workspace->H_app_inv );
            GPU_Allocate_Matrix( &workspace->d_workspace->H_app_inv,
                    workspace->H_app_inv.n, workspace->H_app_inv.n_max,
                    workspace->H_app_inv.m, workspace->H_app_inv.format, s );
        }

        GPU_Copy_Matrix_Host_to_Device( &workspace->H_app_inv,
                &workspace->d_workspace->H_app_inv, s );

#else
        fprintf( stderr, "[ERROR] LAPACKE support disabled. Re-compile before enabling. Terminating...\n" );
        exit( INVALID_INPUT );
#endif
    }

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_pre_comp );
#endif
}


static void Extrapolate_Charges_QEq_Part2( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        real * const q, real u, cudaStream_t s )
{
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    real *spad;
#endif

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * system->n, __FILE__, __LINE__ );
    /* no fill: the kernel writes all n entries */
    spad = (real *) workspace->d_workspace->scratch[5];
#endif

    k_extrapolate_charges_qeq_part2 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms, workspace->d_workspace->s, workspace->d_workspace->t,
          workspace->d_workspace->x, u,
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
          spad,
#else
          q,
#endif
          system->n );
    cudaCheckError( );

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    /* the charges stay on the device when the ghosts are set there */
    if ( gpu_ghost_src_ok == FALSE )
    {
        sCudaMemcpyAsync( q, spad, sizeof(real) * system->n, 
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );

        cudaStreamSynchronize( s );
    }
#endif
}


static void Update_Ghost_Atom_Charges( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        real * const q, cudaStream_t s )
{
    int blocks;
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    real *spad;
#endif

    blocks = (system->N - system->n) / control->gpu_block_size
        + (((system->N - system->n) % control->gpu_block_size == 0) ? 0 : 1);

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * (system->N - system->n), __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[5];

    sCudaMemcpyAsync( spad, &q[system->n], sizeof(real) * (system->N - system->n),
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );

    cudaStreamSynchronize( s );
#endif

    k_update_ghost_atom_charges <<< blocks, control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms,
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
          spad,
#else
          &q[system->n],
#endif
          system->n, system->N );
    cudaCheckError( );
}


static void Calculate_Charges_QEq( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    int ret, have_sum;
    real u;
    rvec2 my_sum, all_sum;
#if defined(DUAL_SOLVER)
    rvec2 *spad;
#else
    real *spad;
#endif

    have_sum = FALSE;

#if defined(DUAL_SOLVER)
    /* the chained solver returns the sums of s and t with its scalars:
     * no reduction, copy and wait here */
    have_sum = GPU_Dual_CG_X_Sum( my_sum );

    if ( have_sum == FALSE )
    {
        sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
                &workspace->d_workspace->scratch_size[5],
                sizeof(rvec2), __FILE__, __LINE__ );
        spad = (rvec2 *) workspace->d_workspace->scratch[5];

        /* compute local sums of pseudo-charges in s and t on device */
        GPU_Reduction_Sum( workspace->d_workspace->x, spad, system->n, 5, s );

        sCudaMemcpyAsync( &my_sum, spad, sizeof(rvec2), cudaMemcpyDeviceToHost,
                s, __FILE__, __LINE__ );
    }
#else
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * 2, __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[5];

    /* local reductions (sums) on device */
    GPU_Reduction_Sum( workspace->d_workspace->s, &spad[0], system->n, 5, s );
    GPU_Reduction_Sum( workspace->d_workspace->t, &spad[1], system->n, 5, s );

    sCudaMemcpyAsync( my_sum, spad, sizeof(real) * 2,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
#endif

    if ( have_sum == FALSE )
    {
        cudaStreamSynchronize( s );
    }

    if ( have_sum == 2 )
    {
        /* the queued solver of several ranks summed over all ranks already */
        all_sum[0] = my_sum[0];
        all_sum[1] = my_sum[1];
    }
    else
    {
        /* global reduction on pseudo-charges for s and t */
        ret = MPI_Allreduce( &my_sum, &all_sum, 2, MPI_DOUBLE,
                MPI_SUM, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }

    u = all_sum[0] / all_sum[1];

#if defined(DUAL_SOLVER)
    /* mgpu step 151 (PUREMD_QEQ_GHOST_X): the solver kept the ghost entries of x equal to
     * those of their owners, so the charge and the history of the last solutions are set
     * for the ghost atoms as for the native ones, without an exchange */
    if ( control->nprocs > 1 && GPU_QEq_Ghost_X( system, control ) != 0 )
    {
        if ( gpu_qeq_gx_final == TRUE && gpu_halo_ok == TRUE && gpu_ghost_src_ok == FALSE )
        {
            real *dq;

            gpu_qeq_gx_final = FALSE;
            if ( GPU_QEq_Ghost_X( system, control ) == 2 )
            {
                Ghost_X_Check( system, control, workspace, mpi_data, 1, s );
            }

            sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
                    &workspace->d_workspace->scratch_size[5],
                    sizeof(real) * system->N, __FILE__, __LINE__ );
            dq = (real *) workspace->d_workspace->scratch[5];

            k_extrapolate_charges_qeq_part2 <<< (system->N + control->gpu_block_size - 1)
                / control->gpu_block_size, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, workspace->d_workspace->s, workspace->d_workspace->t,
                  workspace->d_workspace->x, u, dq, system->N );
            cudaCheckError( );

            ++gpu_qeq_gx_cnt;

            return;
        }

        /* the history of the ghost atoms is not continued by this solve */
        gpu_qeq_gx_cnt = 0;
    }
#endif

    /* mgpu step 151: the charges of the ghost atoms through the device halo exchange
     * (on by default; PUREMD_HALO_CHARGES=0 turns it off). Without it (and without
     * CUDA-aware MPI at compile time) the charges of all native atoms are copied to the
     * host, exchanged there in stages and the ghost charges copied back, with two waits
     * for the stream. Same values either way. */
    {
        static int halo_charges = -1;

        if ( halo_charges < 0 )
        {
            char const * const e = getenv( "PUREMD_HALO_CHARGES" );

            halo_charges = (e == NULL || atoi( e ) != 0) ? 1 : 0;
            if ( system->my_rank == MASTER_NODE && control->nprocs > 1 )
            {
                fprintf( stderr, "[INFO] charges of the ghost atoms after the solve: %s\n",
                        (halo_charges == 1) ? "device halo exchange"
                        : "host exchange (PUREMD_HALO_CHARGES=0)" );
            }
        }
        if ( halo_charges == 1 && control->nprocs > 1 && gpu_ghost_src_ok == FALSE
                && gpu_halo_ok == TRUE )
        {
            real *dq;

            sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
                    &workspace->d_workspace->scratch_size[5],
                    sizeof(real) * system->N, __FILE__, __LINE__ );
            dq = (real *) workspace->d_workspace->scratch[5];

            k_extrapolate_charges_qeq_part2 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, workspace->d_workspace->s, workspace->d_workspace->t,
                  workspace->d_workspace->x, u, dq, system->n );
            cudaCheckError( );

            GPU_Halo_Dist( system, mpi_data, (void *) dq, REAL_PTR_TYPE,
                    control->gpu_block_size, s );

            if ( system->N > system->n )
            {
                k_update_ghost_atom_charges <<< (system->N - system->n + control->gpu_block_size - 1)
                    / control->gpu_block_size, control->gpu_block_size, 0, s >>>
                    ( system->d_my_atoms, &dq[system->n], system->n, system->N );
                cudaCheckError( );
            }

            return;
        }
    }

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    sCudaHostAllocCheck( &workspace->scratch[5], &workspace->scratch_size[5],
            sizeof(real) * system->N, cudaHostAllocPortable, TRUE, SAFE_ZONE,
            __FILE__, __LINE__ );
#else
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * system->N, __FILE__, __LINE__ );
#endif

    /* derive atomic charges from pseudo-charges
     * and set up extrapolation for next time step */
    Extrapolate_Charges_QEq_Part2( system, control, workspace,
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
            (real *) workspace->scratch[5],
#else
            (real *) workspace->d_workspace->scratch[5],
#endif
            u, s );

    if ( gpu_ghost_src_ok == TRUE )
    {
        if ( system->N > system->n )
        {
            k_ghost_charges_self <<< (system->N - system->n + control->gpu_block_size - 1)
                / control->gpu_block_size, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, gpu_ghost_src, system->n, system->N );
            cudaCheckError( );
        }

        return;
    }

#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
    Dist( system, mpi_data, workspace->scratch[5], REAL_PTR_TYPE,
            MPI_DOUBLE );
#else
    GPU_Dist( system, workspace, mpi_data, workspace->d_workspace->scratch[5],
            REAL_PTR_TYPE, MPI_DOUBLE, control->gpu_block_size, s );
#endif

    /* copy atomic charges to ghost atoms in case of ownership transfer */
    Update_Ghost_Atom_Charges( system, control, workspace,
#if !defined(MPIX_CUDA_AWARE_SUPPORT) || !MPIX_CUDA_AWARE_SUPPORT
            (real *) workspace->scratch[5],
#else
            (real *) workspace->d_workspace->scratch[5],
#endif
            s );
}


static void Calculate_Charges_EE( reax_system const * const system,
        control_params const * const control,
        storage const * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
}


static void Calculate_Charges_ACKS2( reax_system const * const system,
        control_params const * const control,
        storage const * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
}


#if defined(DUAL_SOLVER)
/* see PUREMD_QCHECK in QEq */
static void Charge_Check_QEq( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, int iters,
        real tol, cudaStream_t s )
{
    int i, it, ret, dg;
    real u, d, loc[2], glob[2], st[2], gt[2], mx, gmx, res[2], dia[8], est, gest;
    reax_atom *at;
    rvec2 *xt, *zt;

    GPU_Dual_CG_Last_Res( res );
    at = (reax_atom *) malloc( sizeof(reax_atom) * (system->n + 1) );
    xt = (rvec2 *) malloc( sizeof(rvec2) * (system->n + 1) );
    zt = (rvec2 *) malloc( sizeof(rvec2) * (system->n + 1) );
    if ( at == NULL || xt == NULL || zt == NULL )
    {
        fprintf( stderr, "[ERROR] p%d: PUREMD_QCHECK: no memory\n", system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, INSUFFICIENT_MEMORY );
    }

    /* charges of this step */
    sCudaMemcpyAsync( at, system->d_my_atoms, sizeof(reax_atom) * system->n,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );

    /* residual of the solution as it is, and what the preconditioner makes of it */
    dg = GPU_Dual_CG_Diag( system, control, data, workspace,
            &workspace->d_workspace->H, workspace->d_workspace->b,
            workspace->d_workspace->x, mpi_data, dia, zt, s );

    it = GPU_Dual_CG_Tight( system, control, data, workspace,
            &workspace->d_workspace->H, workspace->d_workspace->b, tol,
            workspace->d_workspace->x, xt, mpi_data, s );

    loc[0] = 0.0;
    loc[1] = 0.0;
    for ( i = 0; i < system->n; ++i )
    {
        loc[0] += xt[i][0];
        loc[1] += xt[i][1];
    }
    ret = MPI_Allreduce( loc, glob, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    u = glob[0] / glob[1];

    st[0] = 0.0;
    st[1] = (real) system->n;
    mx = 0.0;
    for ( i = 0; i < system->n; ++i )
    {
        d = at[i].q - (xt[i][0] - u * xt[i][1]);
        st[0] += d * d;
        if ( FABS( d ) > mx )
        {
            mx = FABS( d );
        }
    }
    ret = MPI_Allreduce( st, gt, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Allreduce( &mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* estimate of the charge error from the preconditioned residuals: z_s - u z_t */
    est = 0.0;
    for ( i = 0; dg == TRUE && i < system->n; ++i )
    {
        d = zt[i][0] - u * zt[i][1];
        est += d * d;
    }
    ret = MPI_Allreduce( &est, &gest, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    if ( system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[INFO] QCHECK step %d: %d iterations, charges against the solve continued to %.0e (%d more): rms difference %.3e, largest %.3e (e); residuals at the stop %.3e %.3e",
                data->step, iters, tol, it, SQRT( gt[0] / gt[1] ), gmx, res[0], res[1] );
        if ( dg == TRUE )
        {
            fprintf( stderr, "; recomputed |D^-1 r|/|b| %.3e %.3e, sqrt(r.Mr) %.3e %.3e, |Mr|/|b| %.3e %.3e, rms of Mr_s - u Mr_t %.3e",
                    SQRT( dia[0] / dia[6] ), SQRT( dia[1] / dia[7] ), SQRT( FABS( dia[2] ) ),
                    SQRT( FABS( dia[3] ) ), SQRT( dia[4] / dia[6] ), SQRT( dia[5] / dia[7] ),
                    SQRT( gest / gt[1] ) );
        }
        fprintf( stderr, "\n" );
    }

    free( zt );
    free( xt );
    free( at );
}
#endif


/* Main driver method for QEq kernel
 *  1) init / setup routines for preconditioning of linear solver
 *  2) compute preconditioner
 *  3) extrapolate charges
 *  4) perform 2 linear solves
 *  5) compute atomic charges based on output of (4)
 */
void QEq( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        output_controls const * const out_control,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    int iters, refactor;

    iters = 0;
    refactor = is_refactoring_step( control, data );

    if ( refactor == TRUE )
    {
        Setup_Preconditioner_QEq( system, control, data, workspace, mpi_data, s );

        Compute_Preconditioner_QEq( system, control, data, workspace, mpi_data, s );
    }

//    switch ( control->cm_init_guess_type )
//    {
//    case SPLINE:
        Spline_Extrapolate_Charges_QEq( system, control, data, workspace, mpi_data, s );
//        break;
//
//    case TF_FROZEN_MODEL_LSTM:
//#if defined(HAVE_TENSORFLOW)
//        if ( data->step < control->cm_init_guess_win_size )
//        {
//            Spline_Extrapolate_Charges_QEq( system, control, data, workspace, mpi_data, s );
//        }
//        else
//        {
//            Predict_Charges_TF_LSTM( system, control, data, workspace );
//        }
//#else
//        fprintf( stderr, "[ERROR] Tensorflow support disabled. Re-compile to enable. Terminating...\n" );
//        exit( INVALID_INPUT );
//#endif
//        break;
//
//    default:
//        fprintf( stderr, "[ERROR] Unrecognized solver initial guess type (%d). Terminating...\n",
//              control->cm_init_guess_type );
//        exit( INVALID_INPUT );
//        break;
//    }

    switch ( control->cm_solver_type )
    {
    case GMRES_S:
    case GMRES_H_S:
        fprintf( stderr, "[ERROR] Unsupported solver selection. Terminating...\n" );
        exit( INVALID_INPUT );
        break;

    case CG_S:
#if defined(DUAL_SOLVER)
        iters = GPU_dual_CG( system, control, data, workspace,
                &workspace->d_workspace->H, workspace->d_workspace->b,
                control->cm_solver_q_err, workspace->d_workspace->x, mpi_data,
                refactor, s );
#else
        iters = GPU_CG( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_s, control->cm_solver_q_err, workspace->d_workspace->s,
                mpi_data, refactor, s );
        iters += GPU_CG( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_t, control->cm_solver_q_err, workspace->d_workspace->t,
                mpi_data, FALSE, s );
#endif
        break;

    case SDM_S:
#if defined(DUAL_SOLVER)
        iters = GPU_dual_SDM( system, control, data, workspace,
                &workspace->d_workspace->H, workspace->d_workspace->b,
                control->cm_solver_q_err, workspace->d_workspace->x, mpi_data,
                refactor, s );
#else
        iters = GPU_SDM( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_s, control->cm_solver_q_err, workspace->d_workspace->s,
                mpi_data, refactor, s );
        iters += GPU_SDM( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_t, control->cm_solver_q_err, workspace->d_workspace->t,
                mpi_data, FALSE, s );
#endif
        break;

    case BiCGStab_S:
#if defined(DUAL_SOLVER)
        iters = GPU_dual_BiCGStab( system, control, data, workspace,
                &workspace->d_workspace->H, workspace->d_workspace->b,
                control->cm_solver_q_err, workspace->d_workspace->x, mpi_data,
                refactor, s );
#else
        iters = GPU_BiCGStab( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_s, control->cm_solver_q_err, workspace->d_workspace->s,
                mpi_data, refactor, s );
        iters += GPU_BiCGStab( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_t, control->cm_solver_q_err, workspace->d_workspace->t,
                mpi_data, FALSE, s );
#endif
        break;

    case PIPECG_S:
#if defined(DUAL_SOLVER)
        iters = GPU_dual_PIPECG( system, control, data, workspace,
                &workspace->d_workspace->H, workspace->d_workspace->b,
                control->cm_solver_q_err, workspace->d_workspace->x, mpi_data,
                refactor, s );
#else
        iters = GPU_PIPECG( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_s, control->cm_solver_q_err, workspace->d_workspace->s,
                mpi_data, refactor, s );
        iters += GPU_PIPECG( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_t, control->cm_solver_q_err, workspace->d_workspace->t,
                mpi_data, FALSE, s );
#endif
        break;

    case PIPECR_S:
#if defined(DUAL_SOLVER)
        iters = GPU_dual_PIPECR( system, control, data, workspace,
                &workspace->d_workspace->H, workspace->d_workspace->b,
                control->cm_solver_q_err, workspace->d_workspace->x, mpi_data,
                refactor, s );
#else
        iters = GPU_PIPECR( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_s, control->cm_solver_q_err, workspace->d_workspace->s,
                mpi_data, refactor, s );
        iters += GPU_PIPECR( system, control, data, workspace, &workspace->d_workspace->H,
                workspace->d_workspace->b_t, control->cm_solver_q_err, workspace->d_workspace->t,
                mpi_data, FALSE, s );
#endif
        break;

    default:
        fprintf( stderr, "[ERROR] Unrecognized solver selection. Terminating...\n" );
        exit( INVALID_INPUT );
        break;
    }

    Calculate_Charges_QEq( system, control, workspace, mpi_data, s );
    /* mgpu step 153: the chooser of the exchange settings counts the iterations */
    GPU_Halo_Auto_Iters( iters );

#if defined(LOG_PERFORMANCE)
    data->timing.cm_solver_iters += iters;
#endif

#if defined(DUAL_SOLVER)
    /* diagnostic, off by default: PUREMD_QCHECK=<k> compares the charges of every
     * k-th step with those of the same solve continued to the tolerance
     * PUREMD_QCHECK_TOL (default 1e-12); the run itself is not changed */
    {
        static int qcheck = -1;
        static real qcheck_tol = 1.0e-12;

        if ( qcheck < 0 )
        {
            char const * const e = getenv( "PUREMD_QCHECK" );
            char const * const e2 = getenv( "PUREMD_QCHECK_TOL" );

            qcheck = (e != NULL && atoi( e ) > 0) ? atoi( e ) : 0;
            if ( e2 != NULL && atof( e2 ) > 0.0 )
            {
                qcheck_tol = atof( e2 );
            }
        }
        if ( qcheck > 0 && control->cm_solver_type == CG_S && data->step % qcheck == 0 )
        {
            Charge_Check_QEq( system, control, data, workspace, mpi_data, iters, qcheck_tol, s );
        }
    }
#endif
}


void EE( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        output_controls const * const out_control,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    fprintf( stderr, "[ERROR] Unsupported charge model (EE). Terminating...\n" );
    exit( INVALID_INPUT );
}


void ACKS2( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        output_controls const * const out_control,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    fprintf( stderr, "[ERROR] Unsupported charge model (ACKS2). Terminating...\n" );
    exit( INVALID_INPUT );
}


void GPU_Compute_Charges( reax_system const * const system,
        control_params const * const control,
        simulation_data * const data,
        storage * const workspace,
        output_controls const * const out_control,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    switch ( control->charge_method )
    {
    case QEQ_CM:
        QEq( system, control, data, workspace, out_control, mpi_data, s );
        break;

    case EE_CM:
        EE( system, control, data, workspace, out_control, mpi_data, s );
        break;

    case ACKS2_CM:
        ACKS2( system, control, data, workspace, out_control, mpi_data, s );
        break;

    default:
        fprintf( stderr, "[ERROR] Invalid charge method. Terminating...\n" );
        exit( INVALID_INPUT );
        break;
    }
}
