
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "gpu_copy.h"

#include "gpu_acks2.h"
#include "gpu_utils.h"

#include "../list.h"
#include "../vector.h"
#include "../basic_comm.h"
#include "../comm_tools.h"
#include "../tool_box.h"
/* mgpu step 153: the queries of Open MPI for device buffers (MPIX_Query_*_support) */
#if defined(OPEN_MPI) && OPEN_MPI
  #include <mpi-ext.h>
#endif

static void Halo_Auto_Setup_Time( double t );
static void Halo_Auto_Dir_Time( double t );


/* Copy grid info from host to device */
extern "C" void GPU_Copy_Grid_Host_to_Device( control_params const * const control,
        grid const * const host, grid * const device )
{
    int total;

    total = host->ncells[0] * host->ncells[1] * host->ncells[2];

    sCudaMemcpyAsync( device->str, host->str, sizeof(int) * total,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( device->end, host->end, sizeof(int) * total,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( device->cutoff, host->cutoff, sizeof(real) * total,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( device->nbrs_x, host->nbrs_x, sizeof(ivec) * total * host->max_nbrs,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( device->nbrs_cp, host->nbrs_cp, sizeof(rvec) * total * host->max_nbrs,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( device->rel_box, host->rel_box, sizeof(ivec) * total,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    device->total = host->total;
    device->max_atoms = host->max_atoms;
    device->max_nbrs = host->max_nbrs;
    ivec_Copy( device->ncells, host->ncells );
    rvec_Copy( device->cell_len, host->cell_len );
    rvec_Copy( device->inv_len, host->inv_len );
    ivec_Copy( device->bond_span, host->bond_span );
    ivec_Copy( device->nonb_span, host->nonb_span );
    ivec_Copy( device->vlist_span, host->vlist_span );
    ivec_Copy( device->native_cells, host->native_cells );
    ivec_Copy( device->native_str, host->native_str );
    ivec_Copy( device->native_end, host->native_end );
    device->ghost_cut = host->ghost_cut;
    ivec_Copy( device->ghost_span, host->ghost_span );
    ivec_Copy( device->ghost_nonb_span, host->ghost_nonb_span );
    ivec_Copy( device->ghost_hbond_span, host->ghost_hbond_span );
    ivec_Copy( device->ghost_bond_span, host->ghost_bond_span );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy atom info from host to device */
/* mgpu step 151 (PUREMD_QEQ_GHOST_X, gpu_spar_lin_alg.cu): solves whose solution the
 * history of the ghost atoms holds; zero whenever the atoms of the host replace those of
 * the device or the ghost region is set up */
extern int gpu_qeq_gx_cnt;
extern int gpu_qeq_gx_final;


extern "C" void GPU_Copy_Atoms_Host_to_Device( reax_system * const system,
        control_params const * const control )
{
    gpu_qeq_gx_cnt = 0;
    gpu_qeq_gx_final = FALSE;

    sCudaMemcpyAsync( system->d_my_atoms, system->my_atoms, sizeof(reax_atom) * system->N,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy sparse matrix from host to device */
extern "C" void GPU_Copy_Matrix_Host_to_Device( sparse_matrix const * const A,
        sparse_matrix * const d_A, cudaStream_t s )
{
    assert( d_A->n_max >= A->n_max );
    assert( d_A->m >= A->m );

    sCudaMemcpyAsync( d_A->start, A->start, sizeof(int) * A->n_max,
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( d_A->end, A->end, sizeof(int) * A->n_max,
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( d_A->j, A->j, sizeof(int) * A->m,
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( d_A->val, A->val, sizeof(real) * A->m,
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );

    d_A->n = A->n;

    cudaStreamSynchronize( s );
}


/* Copy atomic system info from host to device */
extern "C" void GPU_Copy_System_Host_to_Device( reax_system * const system,
        control_params const * const control )
{
    GPU_Copy_Atoms_Host_to_Device( system, control );

    sCudaMemcpyAsync( system->d_my_box, &system->my_box, sizeof(simulation_box),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    sCudaMemcpyAsync( system->d_my_ext_box, &system->my_ext_box, sizeof(simulation_box),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    sCudaMemcpyAsync( system->reax_param.d_sbp, system->reax_param.sbp,
            sizeof(single_body_parameters) * system->reax_param.num_atom_types,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->reax_param.d_tbp, system->reax_param.tbp,
            sizeof(two_body_parameters) * POW(system->reax_param.num_atom_types, 2),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->reax_param.d_thbp, system->reax_param.thbp,
            sizeof(three_body_header) * POW(system->reax_param.num_atom_types, 3),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->reax_param.d_hbp, system->reax_param.hbp,
            sizeof(hbond_parameters) * POW(system->reax_param.num_atom_types, 3),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->reax_param.d_fbp, system->reax_param.fbp,
            sizeof(four_body_header) * POW(system->reax_param.num_atom_types, 4),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    sCudaMemcpyAsync( system->reax_param.gp.d_l, system->reax_param.gp.l,
            sizeof(real) * system->reax_param.gp.n_global,
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy atom info from device to host */
extern "C" void GPU_Copy_Atoms_Device_to_Host( reax_system * const system,
        control_params const * const control )
{
    sCudaMemcpyAsync( system->my_atoms, system->d_my_atoms,
            sizeof(reax_atom) * system->N,
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy sparse matrix from device to host */
extern "C" void GPU_Copy_Matrix_Device_to_Host( sparse_matrix * const A,
        sparse_matrix const * const d_A, cudaStream_t s )
{
    assert( A->n_max >= d_A->n_max );
    assert( A->m >= d_A->m );

    sCudaMemcpyAsync( A->start, d_A->start, sizeof(int) * d_A->n_max,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( A->end, d_A->end, sizeof(int) * d_A->n_max,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( A->j, d_A->j, sizeof(int) * d_A->m,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    sCudaMemcpyAsync( A->val, d_A->val, sizeof(real) * d_A->m,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );

    A->n = d_A->n;

    cudaStreamSynchronize( s );
}


/* Copy simulation data from device to host */
extern "C" void GPU_Copy_Simulation_Data_Device_to_Host( control_params const * const control,
        simulation_data * const data )
{
    /* the pressure of NPT runs is read by GPU_Compute_Pressure (gpu_system_props.cu) */
    sCudaMemcpyAsync( data->my_en, data->d_my_en, sizeof(real) * (E_N - 3),
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy interaction lists from device to host,
 * with allocation for the host list
 *
 * host_list: list struct of the caller; its storage is allocated here (and freed
 *   first if it holds a list from an earlier call)
 *
 * Bond list and three-body list: the device keeps one array per member
 * (bond_data_gpu, three_body_interaction_data_gpu), the host one struct per entry.
 * Only the members that the host reads from a copied list, for the output of bonds
 * and angles, are copied array by array and then set entry by entry:
 *   bond list: nbr, d, BO, BO_s, BO_pi, BO_pi2
 *   three-body list: thb, pthb, theta
 * The other members of the host entries are not set. */
extern "C" void GPU_Copy_List_Device_to_Host( control_params const * const control,
        reax_list * const host_list, reax_list * const device_list, int type )
{
    int i, m;
    int *t_int;
    real *t_real;

    if ( host_list == NULL || device_list == NULL || device_list->allocated != TRUE )
    {
        fprintf( stderr, "[ERROR] list of type %d cannot be copied from the device (no list)\n",
                type );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    if ( host_list->allocated == TRUE )
    {
        Delete_List( host_list );
    }
    /* the format (half or full) is not kept for the lists on the device and is not
     * read from a copied list */
    Make_List( device_list->n, device_list->max_intrs, type, FULL_LIST, host_list );
    m = device_list->max_intrs;

#if defined(DEBUG_FOCUS)
    fprintf( stderr, " [INFO] trying to copy %d list from device to host\n", type );
#endif

    sCudaMemcpyAsync( host_list->index, device_list->index,
            sizeof(int) * device_list->n,
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( host_list->end_index, device_list->end_index,
            sizeof(int) * device_list->n,
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );

    switch ( type )
    {   
        case TYP_FAR_NEIGHBOR:
            sCudaMemcpyAsync( host_list->far_nbr_list.nbr, device_list->far_nbr_list.nbr,
                    sizeof(int) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            /* v3.6.1: the device list keeps no image offsets, and the distances only
             * when they are not computed on the fly (dist_otf) */
            if ( device_list->far_nbr_list.d != NULL )
            {
                sCudaMemcpyAsync( host_list->far_nbr_list.d, device_list->far_nbr_list.d,
                        sizeof(real) * device_list->max_intrs,
                        cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            }
            if ( device_list->far_nbr_list.dvec != NULL )
            {
                sCudaMemcpyAsync( host_list->far_nbr_list.dvec, device_list->far_nbr_list.dvec,
                        sizeof(rvec) * device_list->max_intrs,
                        cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            }
            break;

        case TYP_BOND:
            t_int = (int *) smalloc( sizeof(int) * m, __FILE__, __LINE__ );
            t_real = (real *) smalloc( sizeof(real) * 5 * m, __FILE__, __LINE__ );

            sCudaMemcpyAsync( t_int, device_list->bond_list_gpu.nbr, sizeof(int) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( t_real, device_list->bond_list_gpu.d, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( &t_real[m], device_list->bond_list_gpu.BO, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( &t_real[2 * m], device_list->bond_list_gpu.BO_s, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( &t_real[3 * m], device_list->bond_list_gpu.BO_pi, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( &t_real[4 * m], device_list->bond_list_gpu.BO_pi2, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            cudaStreamSynchronize( control->gpu_streams[0] );

            for ( i = 0; i < m; ++i )
            {
                host_list->bond_list[i].nbr = t_int[i];
                host_list->bond_list[i].d = t_real[i];
                host_list->bond_list[i].bo_data.BO = t_real[m + i];
                host_list->bond_list[i].bo_data.BO_s = t_real[2 * m + i];
                host_list->bond_list[i].bo_data.BO_pi = t_real[3 * m + i];
                host_list->bond_list[i].bo_data.BO_pi2 = t_real[4 * m + i];
            }

            sfree( t_real, __FILE__, __LINE__ );
            sfree( t_int, __FILE__, __LINE__ );
            break;

        case TYP_HBOND:
            sCudaMemcpyAsync( host_list->hbond_list.nbr, device_list->hbond_list.nbr,
                    sizeof(int) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( host_list->hbond_list.scl, device_list->hbond_list.scl,
                    sizeof(int) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( host_list->hbond_list.ptr, device_list->hbond_list.ptr,
                    sizeof(int) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            break;

        case TYP_THREE_BODY:
            t_int = (int *) smalloc( sizeof(int) * 2 * m, __FILE__, __LINE__ );
            t_real = (real *) smalloc( sizeof(real) * m, __FILE__, __LINE__ );

            sCudaMemcpyAsync( t_int, device_list->three_body_list_gpu.thb, sizeof(int) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( &t_int[m], device_list->three_body_list_gpu.pthb, sizeof(int) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( t_real, device_list->three_body_list_gpu.theta, sizeof(real) * m,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            cudaStreamSynchronize( control->gpu_streams[0] );

            for ( i = 0; i < m; ++i )
            {
                host_list->three_body_list[i].thb = t_int[i];
                host_list->three_body_list[i].pthb = t_int[m + i];
                host_list->three_body_list[i].theta = t_real[i];
            }

            sfree( t_real, __FILE__, __LINE__ );
            sfree( t_int, __FILE__, __LINE__ );
            break;

        default:
            fprintf( stderr, "[ERROR] Unknown list synching from device to host (%d)\n",
                    type );
            MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
            break;
    }  

    cudaStreamSynchronize( control->gpu_streams[0] );
}

/* Copy atom info from device to host */
extern "C" void GPU_Copy_MPI_Data_Host_to_Device( control_params const * const control,
        mpi_datatypes * const mpi_data )
{
    sCudaCheckMalloc( &mpi_data->d_in1_buffer, &mpi_data->d_in1_buffer_size,
            mpi_data->in1_buffer_size, __FILE__, __LINE__ );

    sCudaCheckMalloc( &mpi_data->d_in2_buffer, &mpi_data->d_in2_buffer_size,
            mpi_data->in2_buffer_size, __FILE__, __LINE__ );

    for ( int i = 0; i < MAX_NBRS; ++i )
    {
        mpi_data->d_out_buffers[i].cnt = mpi_data->out_buffers[i].cnt;

        sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[i].index,
                &mpi_data->d_out_buffers[i].index_size,
                mpi_data->out_buffers[i].index_size, __FILE__, __LINE__ );

        sCudaCheckMalloc( &mpi_data->d_out_buffers[i].out_atoms,
                &mpi_data->d_out_buffers[i].out_atoms_size,
                mpi_data->out_buffers[i].out_atoms_size, __FILE__, __LINE__ );

        /* index is set during SendRecv and reused during MPI comms afterward,
         * so copy to device while SendRecv is still done on the host */
        sCudaMemcpyAsync( mpi_data->d_out_buffers[i].index, mpi_data->out_buffers[i].index,
                mpi_data->out_buffers[i].index_size,
                cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    }

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Single MPI rank: native source atom of every atom (identity for native atoms),
 * the composition of the three staged ghost fills. With it the charge matrix
 * can point its columns at native atoms and ghost charges can be set on the
 * device. */
int *gpu_ghost_src = NULL;
size_t gpu_ghost_src_size = 0;
int gpu_ghost_src_ok = FALSE;


/* Single MPI rank with periodic boundaries: every ghost atom is an image of
 * an atom on this rank. Keep the buffer index lists on the device so that
 * ghost entries of solver vectors can be filled there (GPU_Dist_Self).
 * A count of -1 marks the device-side fill as unavailable. */
extern "C" void GPU_Copy_Self_Ghost_Index_Host_to_Device( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data )
{
    int i, self, cnt;

    gpu_qeq_gx_cnt = 0;
    gpu_qeq_gx_final = FALSE;

    self = TRUE;
    for ( i = 0; i < 6; ++i )
    {
        if ( system->my_nbrs[i].rank != system->my_rank )
        {
            self = FALSE;
        }
    }

    for ( i = 0; i < 6; ++i )
    {
        cnt = mpi_data->out_buffers[i].cnt;
        mpi_data->d_out_buffers[i].cnt = (self == TRUE) ? cnt : -1;

        if ( self == TRUE && cnt > 0 )
        {
            sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[i].index,
                    &mpi_data->d_out_buffers[i].index_size,
                    sizeof(int) * cnt, __FILE__, __LINE__ );
            sCudaMemcpyAsync( mpi_data->d_out_buffers[i].index, mpi_data->out_buffers[i].index,
                    sizeof(int) * cnt, cudaMemcpyHostToDevice,
                    control->gpu_streams[0], __FILE__, __LINE__ );
        }
    }

    gpu_ghost_src_ok = FALSE;

    if ( self == TRUE )
    {
        static int *h_src = NULL;
        static int h_src_cap = 0;
        int d, k, t, str, ok;
        int const *idx;

        if ( system->N > h_src_cap )
        {
            h_src_cap = (int) (system->N * 1.2) + 1024;
            h_src = (int *) realloc( h_src, sizeof(int) * h_src_cap );
        }

        for ( i = 0; i < system->N; ++i )
        {
            h_src[i] = i;
        }

        /* same order as the staged fill: later dimensions forward the ghosts
         * of earlier ones, whose sources are already resolved */
        for ( d = 0; d < 3; ++d )
        {
            for ( k = 0; k < 2; ++k )
            {
                str = system->my_nbrs[2 * d + k].atoms_str;
                cnt = mpi_data->out_buffers[2 * d + 1 - k].cnt;
                idx = mpi_data->out_buffers[2 * d + 1 - k].index;

                for ( t = 0; t < cnt; ++t )
                {
                    h_src[str + t] = h_src[idx[t]];
                }
            }
        }

        ok = TRUE;
        for ( i = 0; i < system->N; ++i )
        {
            if ( h_src[i] < 0 || h_src[i] >= system->n )
            {
                ok = FALSE;
            }
        }

        if ( ok == TRUE )
        {
            sCudaCheckMalloc( (void **) &gpu_ghost_src, &gpu_ghost_src_size,
                    sizeof(int) * system->N, __FILE__, __LINE__ );
            sCudaMemcpyAsync( gpu_ghost_src, h_src, sizeof(int) * system->N,
                    cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
            gpu_ghost_src_ok = TRUE;
        }
    }
    else
    {
        const double t_setup = MPI_Wtime( );

        /* several ranks: device halo exchange (mgpu step 2a) */
        GPU_Halo_Setup( system, control, mpi_data );
        /* FSAI pattern through periodic self-images (mgpu step 2b) */
        GPU_Fsai_Src_Setup( system, control, mpi_data );
        Halo_Auto_Setup_Time( MPI_Wtime( ) - t_setup );
    }

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/*****************************************************************************
 * mgpu step 2a: device-resident halo exchange for several MPI ranks.
 *
 * Same staged pattern, buffers, message order and arithmetic as Dist / Coll
 * (basic_comm.c) and the position update of Comm_Atoms (comm_tools.c), but
 * only the boundary entries cross PCIe: per dimension, the egress entries
 * are packed on the device, the small packed buffers are exchanged with MPI
 * (through pinned host buffers, or device buffers with CUDA-aware MPI), and
 * the received entries are unpacked on the device. Neighbors that are this
 * rank itself (periodic images) are filled on the device without MPI.
 *
 * The index lists are refreshed after every rebuild of the ghost region
 * (GPU_Copy_Self_Ghost_Index_Host_to_Device). Environment variables:
 *   PUREMD_GPU_HALO=0          use the host path instead
 *   PUREMD_HALO_CUDA_AWARE=0   pinned host buffers for all neighbors
 *   PUREMD_HALO_CUDA_AWARE=1   device buffers to MPI for neighbors on this node,
 *                              pinned host staging for neighbors on other nodes
 *   PUREMD_HALO_CUDA_AWARE=2   device buffers to MPI for all neighbors
 *   PUREMD_MGPU_AUTO=1         exchange settings chosen by timing in the first steps
 *                              (see the step 153 notes below); also the control
 *                              keyword gpu_exchange_auto 1 (the variable, if set,
 *                              takes precedence)
 * Defaults (step 156), each replaced by its variable when that is set, decided at the
 * first setup of the ghost region from what MPI and the device report:
 *   buffers      device buffers only where MPI says it takes them and a test message of
 *                device memory arrives intact; then to all neighbors if the GPU shares
 *                its memory with the host (integrated, e.g. MI300A), else only to the
 *                neighbors on this node (a discrete GPU: an MPI library without
 *                GPU-direct transport between nodes copies device buffers through the
 *                host itself, which made a step up to 2.3 times slower on A100)
 *   PUREMD_HALO_DIRECT=1       on
 *   PUREMD_HALO_SHM=1          on if the GPU shares its memory with the host
 *   PUREMD_HALO_SHM_WAIT=1, PUREMD_CG_SHM=1   as well, when all ranks share one node
 *****************************************************************************/

int gpu_halo_ok = FALSE;
static int halo_enabled = -1;
static int halo_cuda_aware = 0;
/* mgpu step 151: direct exchange (see Halo_Direct_Setup) */
static int halo_direct = -1;
static int halo_direct_shm = -1;
static int halo_direct_coll = 1;
/* mgpu step 151, PUREMD_HALO_SHM_WAIT=1: see hd_host_wait */
static int hd_host_wait_mode = 0;
static int halo_direct_ok = FALSE;
static int *halo_node_of = NULL;
/* all ranks of the job on one node and exchanging through shared memory */
static int hd_chain_ok = FALSE;
int *gpu_halo_first = NULL;
int gpu_halo_first_ok = FALSE;
static int hs_ok = FALSE;
/* number of ghost region setups so far */
static int halo_setup_epoch = 0;
static void Halo_Direct_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data, int local_ok );
/* egress counts and device index lists (out_buffers[i]) */
static int halo_scnt[6];
static int *halo_idx[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static size_t halo_idx_size[6] = { 0, 0, 0, 0, 0, 0 };
/* ghost ranges received from my_nbrs[i] */
static int halo_rstr[6], halo_rcnt[6], halo_rank[6], halo_self[6];
/* packed buffers */
static void *halo_dsbuf[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static void *halo_drbuf[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static void *halo_hsbuf[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static void *halo_hrbuf[6] = { NULL, NULL, NULL, NULL, NULL, NULL };
static size_t halo_dsbuf_size[6] = { 0, 0, 0, 0, 0, 0 };
static size_t halo_drbuf_size[6] = { 0, 0, 0, 0, 0, 0 };
static size_t halo_hsbuf_size[6] = { 0, 0, 0, 0, 0, 0 };
static size_t halo_hrbuf_size[6] = { 0, 0, 0, 0, 0, 0 };
static cudaEvent_t halo_pos_ev;
static int halo_pos_ev_ok = FALSE;
/* mgpu step 3d: batched halo for the dimensions with device buffers */
static int halo_merge[3] = { FALSE, FALSE, FALSE };
/* mgpu step 3e: 1 if dimension d passes device buffers to MPI */
static int halo_ca_dim[3] = { 0, 0, 0 };
#define HALO_TAG (7000)
#define HALO_KIND_REAL (0)
#define HALO_KIND_RVEC2 (1)
#define HALO_KIND_POS (2)
#define HALO_KIND_SUMS (3)


/*****************************************************************************
 * mgpu step 153: the exchange settings chosen by timing in the first steps of the run
 * (gpu_exchange_auto 1 in the control file or PUREMD_MGPU_AUTO=1, the variable first if
 * set; off by default; never with one rank or with PUREMD_GPU_HALO=0).
 *
 * Settings chosen (each one only if its variable is not set; a variable that is set
 * fixes that setting and its value is used as given):
 *   buffers handed to MPI    PUREMD_HALO_CUDA_AWARE   0 host, 1 device for neighbors on
 *                                                     the node, 2 device for all
 *   exchange path            PUREMD_HALO_DIRECT       0 staged, 1 direct
 *   shared memory of a node  PUREMD_HALO_SHM          (direct only)
 *   who waits for it         PUREMD_HALO_SHM_WAIT     0 a GPU kernel, 1 the host
 *   charge solver queued     PUREMD_CG_SHM            (shared memory, one node only)
 * Device buffers are tried only if the MPI library says it takes them (Open MPI:
 * MPIX_Query_cuda_support / MPIX_Query_rocm_support; MPICH and Cray MPICH:
 * MPIX_GPU_query_support) and a test message of device memory to every neighbor rank
 * arrives intact; all ranks must agree.
 *
 * Every setting computes the same values (the exchanges move the same entries, the
 * queued solver does the iterations of the host-driven one plus at most the ones it
 * queues ahead of the stopping test), so the steps of the trials are valid steps.
 *
 * Course of a run (steps counted on all ranks alike, decisions on values reduced over
 * all ranks, so every rank takes the same decision):
 *   warm-up      PUREMD_MGPU_AUTO_WARM steps (default 100) with a first guess, not timed
 *                (the first steps of a run from a 0 K geometry are not representative)
 *   round 1      with each buffer mode MPI takes (device buffers first) the staged and the
 *                direct exchange, then with ranks sharing a node the shared-memory
 *                variants (wait on the GPU or on the host, solver queued or not)
 *   round 2      candidates within 15% of the best are timed again, in the reverse order;
 *                the value of round 2 counts. A setting with device buffers can start
 *                slow and speed up over the first few hundred steps (seen on A100 with
 *                Open MPI and UCX), so the later round is the better guide.
 *   confirmation PUREMD_MGPU_AUTO_CONFIRM steps after the choice (default 500; 0: none),
 *                the chosen candidate and up to two others within 4% of it are timed
 *                again in short windows that alternate (A B C C B A A B C C B A), and the
 *                lowest mean is kept (some effects show only after a few hundred steps,
 *                e.g. the waiting kernel of the shared-memory exchange next to the other
 *                stream of a rank for large systems on MI300A)
 *   re-check     every PUREMD_MGPU_AUTO_RECHECK steps (default 20000; 0: never) the
 *                chosen candidate and the next best one, if within 15%, are timed again
 *                (A B B A) and the lower is kept: the rate of reneighboring and the cost
 *                of a step change as a run goes on (a run from 0 K heats up)
 * Reneighboring: a step that sets up the ghost region again also builds the lists of the
 * exchange, and the direct exchange costs more there (its lists of the atoms of each
 * neighbor, about 1 ms on A100 and 1 to 2.5 ms on MI300A against about 0.1 ms for the
 * staged exchange). Every window starts with such a setup, so the setup time of each
 * candidate is known (the least over its windows, the largest over the ranks); the value
 * of a candidate is its time per step plus its setup time times the number of
 * reneighborings per step seen so far in the run (since the last re-check once it has
 * run 1000 steps).
 * A window is PUREMD_MGPU_AUTO_WIN timed steps (default 16) of one candidate between two
 * setups of the ghost region: when no reneighboring ends it earlier, the integrators set
 * up the ghost region again from the same lists (GPU_Halo_Auto_Step). Not timed: the
 * step of a setup and the steps that compute and print the energies. A step costs more
 * with every iteration of the charge solver, and the number of iterations of a step
 * varies (1 or 2 in most steps here), which in a window of 16 steps moves the time of a
 * step by up to 10%. So the time of every step is taken back to the same number of
 * iterations: t - b (k - kref), with k the iterations of the step, kref their mean in the
 * warm-up and b the cost of an iteration, measured in the warm-up and in the windows (the
 * median of the differences between the median times of steps with k and with k + 1
 * iterations within a window). The measure of a window is the median of these times, the
 * largest over the ranks. In the first round a window is cut after 2 steps when both
 * took more than twice the best so far (some mixes of host and device buffers make a
 * step 10 to 20 times slower, e.g. with Cray MPICH between nodes, and cost more in a few
 * steps than all other trials together), or after 6 steps when its measure is above
 * 1.15 times the best so far. A candidate that could not run as named
 * (direct lists or queued solver not possible) is marked not available.
 * PUREMD_MGPU_AUTO_VERBOSE=1 prints every window, =2 also the steps of a window.
 *****************************************************************************/
#define HA_MAXC (16)
#define HA_SMP (128)
#define HA_MIN_SMP (6)
#define HA_ABORT_N (6)
#define HA_ABORT_F (1.15)
#define HA_FAST_N (2)
#define HA_FAST_F (2.0)
#define HA_KEEP_F (1.15)
#define HA_CONF_F (1.04)
#define HA_NA (1.0e30)
enum { HA_CA = 0, HA_DIR = 1, HA_SHM = 2, HA_WAIT = 3, HA_Q = 4, HA_NF = 5 };
static int ha_on = -1;
static int ha_verbose = 0;
static int ha_warm = 100;
static int ha_winlen = 16;
static int ha_conf = 500;
static int ha_recheck = 20000;
/* steps to wait in phase 4 (ha_conf for the confirmation, ha_recheck for a re-check) */
static int ha_wait_len = 500;
/* 0 before the first setup, 1 warm-up, 2 trials, 4 chosen and waiting for the
 * confirmation, 5 confirmation, 3 done */
static int ha_phase = 0;
/* value of a setting given by its variable, -1 if chosen here */
static int ha_fix[HA_NF] = { -1, -1, -1, -1, -1 };
/* MPI takes device buffers toward neighbors on the node / on other nodes */
static int ha_dev_on = FALSE, ha_dev_off = FALSE;
static int ha_one_node = FALSE, ha_shared = FALSE, ha_has_on = FALSE, ha_has_off = FALSE;
static int ha_nc = 0;
static int ha_cfg[HA_MAXC][HA_NF];
/* round values (median ms of a window, max over ranks); <0 not timed */
static double ha_v1[HA_MAXC], ha_v2[HA_MAXC], ha_vc[HA_MAXC];
/* confirmation: sum and number of the windows of a candidate */
static double ha_vcs[HA_MAXC];
static int ha_vcn[HA_MAXC];
/* setup time of the ghost region with each candidate (s, least over its windows, largest
 * over the ranks); <0 not known */
static double ha_ts[HA_MAXC];
/* reneighborings (setups the integrators did not do for the trials) and steps, in all and
 * at the start of the last re-check; TRUE: the next setup was asked for by the trials */
static long ha_nreb = 0, ha_nreb0 = 0;
static int ha_steps0 = 0;
static int ha_forced = FALSE;
/* wall time of the last setup of the ghost region and of its direct lists (ms) */
static double ha_tset_last = 0.0, ha_tdir_last = 0.0;
/* candidates to run in turn */
static int ha_sched[2 * HA_MAXC];
static int ha_nsched = 0, ha_pos = 0;
/* 0 buffers and paths, 1 round 2, 2 confirmation */
static int ha_stage = 0;
static int ha_cur = -1, ha_choice = -1;
static int ha_cut = FALSE;
static double ha_smp[HA_SMP];
/* iterations of the charge solver in the step of a sample */
static double ha_kit[HA_SMP];
static int ha_ns = 0;
/* iterations so far (all solves), at the start of the step that runs */
static long ha_it_acc = 0, ha_it_last = 0;
/* the step that runs is not timed (it computes and prints the energies) */
static int ha_skip = TRUE;
/* cost of an iteration (s): median of the differences measured so far; mean iterations of
 * a step in the warm-up */
#define HA_NB (96)
static double ha_bw[HA_NB];
static int ha_nbw = 0;
static double ha_b = 0.0, ha_kref = 0.0;
static double ha_ksum = 0.0;
static int ha_kn = 0;
static double ha_last = -1.0;
static int ha_steps = 0, ha_win_step0 = 0;
static int ha_wait_steps = 0;
static int ha_queue = 0;
static int ha_queue_used = FALSE;
static int ha_queue_try = TRUE;
static int ha_setups = 0, ha_tsetups = 0;
static double ha_tsetup = 0.0;
static int ha_rank = 0;
static MPI_Comm ha_comm = MPI_COMM_NULL;


/* value of the control keyword gpu_exchange_auto (GPU_Halo_Auto_Keyword) */
static int ha_keyword = 0;


static int Halo_Env_Int( char const * const name, int dflt, int * const set )
{
    char const * const e = getenv( name );

    if ( set != NULL )
    {
        *set = (e != NULL && e[0] != '\0') ? TRUE : FALSE;
    }

    return (e != NULL && e[0] != '\0') ? atoi( e ) : dflt;
}


/* the control keyword gpu_exchange_auto, set by GPU_Initialize before the first
 * exchange; the environment variable PUREMD_MGPU_AUTO, if set, takes precedence */
extern "C" void GPU_Halo_Auto_Keyword( int on )
{
    ha_keyword = (on != 0) ? 1 : 0;
}


extern "C" int GPU_Halo_Auto( void )
{
    if ( ha_on < 0 )
    {
        int nr = 1, set, req;

        /* only on request (gpu_exchange_auto 1 or PUREMD_MGPU_AUTO=1), with several
         * ranks and the device exchange (PUREMD_GPU_HALO) */
        MPI_Comm_size( MPI_COMM_WORLD, &nr );
        req = Halo_Env_Int( "PUREMD_MGPU_AUTO", 0, &set );
        if ( set == FALSE )
        {
            req = ha_keyword;
        }
        ha_on = (req != 0 && Halo_Env_Int( "PUREMD_GPU_HALO", 1, NULL ) != 0 && nr > 1) ? 1 : 0;
        ha_verbose = Halo_Env_Int( "PUREMD_MGPU_AUTO_VERBOSE", 0, NULL );
        ha_warm = Halo_Env_Int( "PUREMD_MGPU_AUTO_WARM", 100, NULL );
        ha_winlen = Halo_Env_Int( "PUREMD_MGPU_AUTO_WIN", 16, NULL );
        ha_conf = Halo_Env_Int( "PUREMD_MGPU_AUTO_CONFIRM", 500, NULL );
        ha_recheck = Halo_Env_Int( "PUREMD_MGPU_AUTO_RECHECK", 20000, NULL );
        if ( ha_recheck < 0 )
        {
            ha_recheck = 0;
        }
        if ( ha_warm < 0 )
        {
            ha_warm = 0;
        }
        if ( ha_winlen < HA_MIN_SMP + 2 )
        {
            ha_winlen = HA_MIN_SMP + 2;
        }
        if ( ha_winlen > HA_SMP - 8 )
        {
            ha_winlen = HA_SMP - 8;
        }
        if ( ha_conf < 0 )
        {
            ha_conf = 0;
        }
    }

    return (ha_on == 1) ? TRUE : FALSE;
}


static double Halo_Auto_Median( double const * const v, int n )
{
    double w[HA_SMP], t;
    int k, k2;

    for ( k = 0; k < n; ++k )
    {
        t = v[k];
        for ( k2 = k - 1; k2 >= 0 && w[k2] > t; --k2 )
        {
            w[k2 + 1] = w[k2];
        }
        w[k2 + 1] = t;
    }

    return (n > 0) ? 0.5 * (w[(n - 1) / 2] + w[n / 2]) : 0.0;
}


/* the measure of the samples of the window: the median of the times taken back to kref
 * iterations of the solver */
static double Halo_Auto_Measure( double * const kbar )
{
    double w[HA_SMP];
    int k;

    *kbar = 0.0;
    for ( k = 0; k < ha_ns; ++k )
    {
        w[k] = ha_smp[k] - ha_b * (ha_kit[k] - ha_kref);
        *kbar += ha_kit[k];
    }
    if ( ha_ns > 0 )
    {
        *kbar /= ha_ns;
    }

    return Halo_Auto_Median( w, ha_ns );
}


/* the cost of an iteration from the samples of the window: the differences of the median
 * times of the steps with adjacent numbers of iterations (at least 3 steps of each); the
 * estimate is the median of all differences so far (not below 0) */
static void Halo_Auto_Slope( void )
{
    enum { NK = 8 };
    double g[HA_SMP], ks[NK], md[NK], t;
    int i, j, nk, ng;

    nk = 0;
    for ( i = 0; i < ha_ns; ++i )
    {
        for ( j = 0; j < nk && fabs( ks[j] - ha_kit[i] ) > 0.5; ++j )
        {
        }
        if ( j == nk && nk < NK )
        {
            /* in order */
            for ( j = nk - 1; j >= 0 && ks[j] > ha_kit[i]; --j )
            {
                ks[j + 1] = ks[j];
            }
            ks[j + 1] = ha_kit[i];
            ++nk;
        }
    }
    for ( j = 0; j < nk; ++j )
    {
        ng = 0;
        for ( i = 0; i < ha_ns; ++i )
        {
            if ( fabs( ks[j] - ha_kit[i] ) <= 0.5 )
            {
                g[ng++] = ha_smp[i];
            }
        }
        md[j] = (ng >= 3) ? Halo_Auto_Median( g, ng ) : -1.0;
    }
    for ( j = 0; j + 1 < nk; ++j )
    {
        if ( md[j] >= 0.0 && md[j + 1] >= 0.0 && ha_nbw < HA_NB )
        {
            ha_bw[ha_nbw++] = (md[j + 1] - md[j]) / (ks[j + 1] - ks[j]);
        }
    }
    if ( ha_nbw > 0 )
    {
        t = Halo_Auto_Median( ha_bw, ha_nbw );
        ha_b = (t > 0.0) ? t : 0.0;
    }
}


/* warm-up: the samples so far go into the cost of an iteration and the mean iterations */
static void Halo_Auto_Warm_Take( void )
{
    int k;

    if ( ha_ns >= HA_MIN_SMP )
    {
        Halo_Auto_Slope( );
    }
    for ( k = 0; k < ha_ns; ++k )
    {
        ha_ksum += ha_kit[k];
        ++ha_kn;
    }
    ha_ns = 0;
}


/* reneighborings per step: since the last re-check once 1000 steps have run since, else
 * since the warm-up began */
static double Halo_Auto_Rate( void )
{
    if ( ha_steps - ha_steps0 >= 1000 )
    {
        return (double) (ha_nreb - ha_nreb0) / (ha_steps - ha_steps0);
    }

    return (ha_steps > 0) ? (double) ha_nreb / ha_steps : 0.0;
}


/* time per step t of candidate c with its share of the setups of reneighboring steps */
static double Halo_Auto_Cost( int c, double t )
{
    if ( t < 0.0 || t >= HA_NA || ha_ts[c] < 0.0 )
    {
        return t;
    }

    return t + Halo_Auto_Rate( ) * ha_ts[c];
}


/* best value timed so far in the current stage (HA_NA if none) */
static double Halo_Auto_Ref( void )
{
    double r = HA_NA;
    int c;

    for ( c = 0; c < ha_nc; ++c )
    {
        if ( ha_stage == 2 )
        {
            if ( ha_vc[c] >= 0.0 && ha_vc[c] < r )
            {
                r = ha_vc[c];
            }
        }
        else if ( ha_v1[c] >= 0.0 && ha_v1[c] < r )
        {
            r = ha_v1[c];
        }
    }

    return r;
}


/* the charge solver reports the iterations of a solve (the same number on every rank) */
extern "C" void GPU_Halo_Auto_Iters( int n )
{
    ha_it_acc += n;
}


/* Called by the integrators once per step, before the positions are exchanged: takes
 * the wall time of the step that ended. skip: the step that starts computes and prints
 * the energies (not timed). TRUE: the window has ended (or the warm-up, or the wait
 * before the confirmation); the caller then sets up the ghost region again from the same
 * lists (GPU_Copy_Self_Ghost_Index_Host_to_Device), which moves on to the next candidate.
 * The answer is the same on all ranks. */
static int Halo_Auto_Step_In( int skip )
{
    double now, med, kbar;
    int prev_skip;

    if ( GPU_Halo_Auto( ) == FALSE || ha_phase == 0 || ha_phase == 3 )
    {
        return FALSE;
    }

    ++ha_steps;
    prev_skip = ha_skip;
    ha_skip = skip;
    if ( ha_phase == 4 )
    {
        ++ha_wait_steps;
        return (ha_wait_steps >= ha_wait_len) ? TRUE : FALSE;
    }

    now = MPI_Wtime( );
    if ( ha_last >= 0.0 && prev_skip == FALSE && ha_ns < HA_SMP )
    {
        ha_smp[ha_ns] = now - ha_last;
        ha_kit[ha_ns] = (double) (ha_it_acc - ha_it_last);
        ++ha_ns;
    }
    ha_last = now;
    ha_it_last = ha_it_acc;

    if ( ha_phase == 1 )
    {
        if ( ha_ns >= ha_winlen )
        {
            Halo_Auto_Warm_Take( );
        }
        return (ha_steps >= ha_warm) ? TRUE : FALSE;
    }

    /* first round: a candidate far behind the best so far gives up its window early */
    if ( ha_stage == 0 && ha_ns == HA_FAST_N && ha_cut == FALSE )
    {
        const double ref = Halo_Auto_Ref( );

        if ( ref < HA_NA )
        {
            med = (ha_smp[0] < ha_smp[1]) ? ha_smp[0] : ha_smp[1];
            MPI_Allreduce( MPI_IN_PLACE, &med, 1, MPI_DOUBLE, MPI_MAX, ha_comm );
            if ( med > HA_FAST_F * ref )
            {
                ha_cut = TRUE;
                return TRUE;
            }
        }
    }
    if ( ha_stage == 0 && ha_ns == HA_ABORT_N && ha_cut == FALSE )
    {
        const double ref = Halo_Auto_Ref( );

        if ( ref < HA_NA )
        {
            med = Halo_Auto_Measure( &kbar );
            MPI_Allreduce( MPI_IN_PLACE, &med, 1, MPI_DOUBLE, MPI_MAX, ha_comm );
            if ( med > HA_ABORT_F * ref )
            {
                ha_cut = TRUE;
                return TRUE;
            }
        }
    }

    return (ha_ns >= ha_winlen) ? TRUE : FALSE;
}


extern "C" int GPU_Halo_Auto_Step( int skip )
{
    const int r = Halo_Auto_Step_In( skip );

    /* the setup that follows is one of the trials, not a reneighboring */
    ha_forced = r;

    return r;
}


extern "C" int GPU_Halo_Auto_Queue( void )
{
    return ha_queue;
}


/* the solver reports whether it runs queued (once per setup of the ghost region, the
 * same value on every rank) */
extern "C" void GPU_Halo_Auto_Queue_Used( int used )
{
    ha_queue_used = used;
}


/* TRUE once the exchange settings are set here (the defaults or PUREMD_MGPU_AUTO) */
extern "C" int GPU_Halo_Settings_Set( void )
{
    return (ha_phase != 0) ? TRUE : FALSE;
}


static void Halo_Auto_Name( char * const b, int const * const c )
{
    char const *bm;

    bm = (c[HA_CA] == 0) ? "host buffers" : ((c[HA_CA] == 2) ? "device buffers"
            : "device buffers on the node");
    if ( c[HA_DIR] != 0 && c[HA_SHM] != 0 )
    {
        sprintf( b, "direct, shared memory on the node%s%s%s%s",
                (c[HA_WAIT] != 0) ? ", the host waits" : ", a kernel waits",
                (c[HA_Q] != 0) ? ", solver queued" : "",
                (ha_has_off == TRUE) ? ", between nodes " : "",
                (ha_has_off == TRUE) ? ((c[HA_CA] == 2) ? "device buffers" : "host buffers") : "" );
    }
    else
    {
        sprintf( b, "%s%s, %s", (c[HA_DIR] != 0) ? "direct" : "staged",
                (c[HA_DIR] == 2) ? " (test mode)" : "", bm );
    }
}


static void Halo_Auto_Apply( int const * const c )
{
    halo_cuda_aware = c[HA_CA];
    halo_direct = c[HA_DIR];
    halo_direct_shm = (c[HA_DIR] != 0) ? c[HA_SHM] : 0;
    hd_host_wait_mode = (halo_direct_shm != 0 && c[HA_WAIT] != 0) ? 1 : 0;
    ha_queue = c[HA_Q];
    ha_queue_used = FALSE;
    ha_ns = 0;
    ha_last = -1.0;
    ha_cut = FALSE;
    ha_win_step0 = ha_steps;
}


/* index of the candidate c (added if new; -1 if the list is full) */
static int Halo_Auto_Add( int ca, int dir, int shm, int wait, int q )
{
    int k, v[HA_NF];

    v[HA_CA] = (ha_fix[HA_CA] >= 0) ? ha_fix[HA_CA] : ca;
    v[HA_DIR] = (ha_fix[HA_DIR] >= 0) ? ha_fix[HA_DIR] : dir;
    v[HA_SHM] = (ha_fix[HA_SHM] >= 0) ? ha_fix[HA_SHM] : shm;
    v[HA_WAIT] = (ha_fix[HA_WAIT] >= 0) ? ha_fix[HA_WAIT] : wait;
    v[HA_Q] = (ha_fix[HA_Q] >= 0) ? ha_fix[HA_Q] : q;
    if ( v[HA_DIR] == 0 )
    {
        v[HA_SHM] = 0;
    }
    if ( v[HA_SHM] == 0 )
    {
        v[HA_WAIT] = 0;
        v[HA_Q] = 0;
    }
    for ( k = 0; k < ha_nc; ++k )
    {
        if ( memcmp( ha_cfg[k], v, sizeof(v) ) == 0 )
        {
            return k;
        }
    }
    if ( ha_nc >= HA_MAXC )
    {
        return -1;
    }
    memcpy( ha_cfg[ha_nc], v, sizeof(v) );
    ha_v1[ha_nc] = -1.0;
    ha_v2[ha_nc] = -1.0;
    ha_vc[ha_nc] = -1.0;
    ha_vcs[ha_nc] = 0.0;
    ha_vcn[ha_nc] = 0;
    ha_ts[ha_nc] = -1.0;

    return ha_nc++;
}


static void Halo_Auto_Sched( int c )
{
    int k;

    if ( c < 0 || (ha_stage == 0 && ha_v1[c] >= 0.0) )
    {
        return;
    }
    for ( k = ha_pos; k < ha_nsched; ++k )
    {
        if ( ha_sched[k] == c && ha_stage != 2 )
        {
            return;
        }
    }
    if ( ha_nsched < 2 * HA_MAXC )
    {
        ha_sched[ha_nsched++] = c;
    }
}


/* value of candidate c in the rounds of the trials: round 2 if it was timed again, else
 * round 1; HA_NA if not timed or not available */
static double Halo_Auto_Best( int c )
{
    if ( ha_v1[c] < 0.0 || ha_v1[c] >= HA_NA || ha_v2[c] >= HA_NA )
    {
        return HA_NA;
    }

    return Halo_Auto_Cost( c, (ha_v2[c] >= 0.0) ? ha_v2[c] : ha_v1[c] );
}


/* buffer modes MPI takes here that differ in what they do (0 always) */
static int Halo_Auto_Modes( int * const m )
{
    int n = 0;

    m[n++] = 0;
    if ( ha_has_on == TRUE && ha_dev_on == TRUE )
    {
        m[n++] = 1;
    }
    if ( ha_has_off == TRUE && ha_dev_off == TRUE && (ha_dev_on == TRUE || ha_has_on == FALSE) )
    {
        m[n++] = 2;
    }

    return n;
}


/* the candidates of round 1: with every buffer mode m[0..nm-1] (device buffers first) the
 * staged and the direct exchange, then with ranks sharing a node the shared-memory
 * variants (within the node shared memory, between nodes device buffers only with mode 2) */
static void Halo_Auto_Paths( int const * const m, int nm )
{
    int k, w, q, nw, nq, ws[2], qs[2], shm_ca;

    for ( k = nm - 1; k >= 0; --k )
    {
        Halo_Auto_Sched( Halo_Auto_Add( m[k], 0, 0, 0, 0 ) );
    }
    for ( k = nm - 1; k >= 0; --k )
    {
        Halo_Auto_Sched( Halo_Auto_Add( m[k], 1, 0, 0, 0 ) );
    }
    if ( ha_shared == TRUE && ha_fix[HA_DIR] != 0 && ha_fix[HA_SHM] != 0 )
    {
        nw = 0;
        if ( ha_fix[HA_WAIT] < 0 || ha_fix[HA_WAIT] == 0 )
        {
            ws[nw++] = 0;
        }
        if ( ha_fix[HA_WAIT] != 0 )
        {
            ws[nw++] = 1;
        }
        nq = 0;
        qs[nq++] = 0;
        if ( ha_one_node == TRUE && ha_queue_try == TRUE && ha_fix[HA_Q] != 0 )
        {
            qs[nq++] = 1;
        }
        for ( k = nm - 1; k >= 0; --k )
        {
            shm_ca = (ha_has_off == TRUE) ? ((m[k] == 2) ? 2 : 0)
                : ((ha_dev_on == TRUE) ? 1 : 0);
            for ( q = 0; q < nq; ++q )
            {
                for ( w = 0; w < nw; ++w )
                {
                    Halo_Auto_Sched( Halo_Auto_Add( shm_ca, 1, 1, ws[w], qs[q] ) );
                }
            }
        }
    }
}


static void Halo_Auto_Print_All( char const * const what )
{
    char b[256];
    int c;

    if ( ha_rank != MASTER_NODE )
    {
        return;
    }
    for ( c = 0; c < ha_nc; ++c )
    {
        Halo_Auto_Name( b, ha_cfg[c] );
        if ( ha_v1[c] < 0.0 )
        {
            fprintf( stderr, "[INFO] exchange settings, %s: %s: not timed\n", what, b );
        }
        else if ( Halo_Auto_Best( c ) >= HA_NA )
        {
            fprintf( stderr, "[INFO] exchange settings, %s: %s: not available\n", what, b );
        }
        else
        {
            if ( ha_v2[c] >= 0.0 )
            {
                fprintf( stderr, "[INFO] exchange settings, %s: %s: %.3f ms per step (rounds %.3f, %.3f)\n", what, b,
                        1.0e3 * Halo_Auto_Best( c ), 1.0e3 * ha_v1[c], (ha_v2[c] < HA_NA) ? 1.0e3 * ha_v2[c] : -1.0 );
            }
            else
            {
                fprintf( stderr, "[INFO] exchange settings, %s: %s: %.3f ms per step (first round only)\n", what, b,
                        1.0e3 * ha_v1[c] );
            }
        }
    }
}


/* the test message of device memory to every neighbor rank (all ranks call it) */
static void Halo_Auto_Probe( MPI_Comm comm, int me, int const * const node_of,
        int * const ok_on, int * const ok_off )
{
    enum { L = 256 };
    int nb[6], nn, i, j, k, ret, nreq;
    double *ds = NULL, *dr = NULL, *hs, *hr;
    MPI_Request req[12];

    *ok_on = TRUE;
    *ok_off = TRUE;
    nn = 0;
    for ( i = 0; i < 6; ++i )
    {
        if ( halo_self[i] == FALSE )
        {
            for ( j = 0; j < nn && nb[j] != halo_rank[i]; ++j )
            {
            }
            if ( j == nn )
            {
                nb[nn++] = halo_rank[i];
            }
        }
    }
    if ( nn == 0 )
    {
        return;
    }

    hs = (double *) malloc( sizeof(double) * L );
    hr = (double *) malloc( sizeof(double) * L * nn );
    for ( k = 0; k < L; ++k )
    {
        hs[k] = 1.0e4 * me + k + 0.25;
    }
    if ( cudaMalloc( (void **) &ds, sizeof(double) * L ) != cudaSuccess
            || cudaMalloc( (void **) &dr, sizeof(double) * L * nn ) != cudaSuccess )
    {
        cudaGetLastError( );
        *ok_on = FALSE;
        *ok_off = FALSE;
    }
    if ( ds != NULL && dr != NULL )
    {
        cudaMemcpy( ds, hs, sizeof(double) * L, cudaMemcpyHostToDevice );
        cudaMemset( dr, 0, sizeof(double) * L * nn );
        cudaDeviceSynchronize( );
    }
    nreq = 0;
    for ( j = 0; j < nn; ++j )
    {
        ret = MPI_Irecv( (dr != NULL) ? (void *) (dr + (size_t) L * j) : (void *) (hr + (size_t) L * j),
                L, MPI_DOUBLE, nb[j], HALO_TAG + 90, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    for ( j = 0; j < nn; ++j )
    {
        ret = MPI_Isend( (ds != NULL) ? (void *) ds : (void *) hs, L, MPI_DOUBLE, nb[j],
                HALO_TAG + 90, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    if ( ds != NULL && dr != NULL )
    {
        cudaMemcpy( hr, dr, sizeof(double) * L * nn, cudaMemcpyDeviceToHost );
        cudaCheckError( );
        for ( j = 0; j < nn; ++j )
        {
            for ( k = 0; k < L; ++k )
            {
                if ( hr[(size_t) L * j + k] != 1.0e4 * nb[j] + k + 0.25 )
                {
                    if ( node_of[nb[j]] == node_of[me] )
                    {
                        *ok_on = FALSE;
                    }
                    else
                    {
                        *ok_off = FALSE;
                    }
                    break;
                }
            }
        }
    }
    if ( ds != NULL )
    {
        cudaFree( ds );
    }
    if ( dr != NULL )
    {
        cudaFree( dr );
    }
    free( hs );
    free( hr );
}


/* 1 if the MPI library says that it takes device buffers, 0 if it says not, -1 if it
 * does not say; *how names the query */
static int Halo_Mpi_Device_Query( char const ** const how )
{
    int s;

    s = 0;
#if defined(__HIP_PLATFORM_AMD__)
  #if defined(OMPI_HAVE_MPI_EXT_ROCM) && OMPI_HAVE_MPI_EXT_ROCM
    *how = "MPIX_Query_rocm_support";
    return (MPIX_Query_rocm_support( ) != 0) ? 1 : 0;
  #elif defined(MPICH_NUMVERSION) && defined(MPIX_GPU_SUPPORT_HIP)
    *how = "MPIX_GPU_query_support";
    if ( MPIX_GPU_query_support( MPIX_GPU_SUPPORT_HIP, &s ) == MPI_SUCCESS )
    {
        return (s != 0) ? 1 : 0;
    }
  #endif
#else
  #if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    *how = "MPIX_Query_cuda_support";
    return (MPIX_Query_cuda_support( ) != 0) ? 1 : 0;
  #elif defined(MPICH_NUMVERSION) && defined(MPIX_GPU_SUPPORT_CUDA)
    *how = "MPIX_GPU_query_support";
    if ( MPIX_GPU_query_support( MPIX_GPU_SUPPORT_CUDA, &s ) == MPI_SUCCESS )
    {
        return (s != 0) ? 1 : 0;
    }
  #endif
#endif
    /* MVAPICH2 */
    if ( getenv( "MV2_USE_CUDA" ) != NULL || getenv( "MV2_USE_ROCM" ) != NULL )
    {
        *how = "MV2_USE_CUDA / MV2_USE_ROCM";
        return (Halo_Env_Int( "MV2_USE_CUDA", 0, NULL ) == 1
                || Halo_Env_Int( "MV2_USE_ROCM", 0, NULL ) == 1) ? 1 : 0;
    }
    *how = "no query known for this MPI library";
    (void) s;

    return -1;
}


/* after a choice: the next re-check (A B B A of the choice and the next best candidate,
 * if within HA_KEEP_F of it) in ha_recheck steps, or none (phase 3) */
static void Halo_Auto_Recheck_Plan( int best, int me )
{
    int c, r;
    double t, tb;

    r = -1;
    tb = (ha_vc[best] >= 0.0) ? Halo_Auto_Cost( best, ha_vc[best] ) : Halo_Auto_Best( best );
    for ( c = 0; c < ha_nc && ha_recheck > 0 && tb < HA_NA; ++c )
    {
        /* the latest value of each candidate */
        t = (ha_vc[c] >= 0.0) ? Halo_Auto_Cost( c, ha_vc[c] ) : Halo_Auto_Best( c );
        if ( c != best && t < HA_NA && t <= HA_KEEP_F * tb
                && (r < 0 || t < ((ha_vc[r] >= 0.0) ? Halo_Auto_Cost( r, ha_vc[r] ) : Halo_Auto_Best( r ))) )
        {
            r = c;
        }
    }
    if ( r < 0 )
    {
        ha_phase = 3;
        return;
    }
    if ( ha_verbose != 0 && me == MASTER_NODE )
    {
        char b[256];

        Halo_Auto_Name( b, ha_cfg[r] );
        fprintf( stderr, "[AUTO] re-check in %d steps against: %s\n", ha_recheck, b );
    }
    /* the next values are those of the re-check only */
    for ( c = 0; c < ha_nc; ++c )
    {
        ha_vc[c] = -1.0;
        ha_vcs[c] = 0.0;
        ha_vcn[c] = 0;
    }
    ha_nsched = 0;
    ha_pos = 0;
    ha_sched[ha_nsched++] = best;
    ha_sched[ha_nsched++] = r;
    ha_sched[ha_nsched++] = r;
    ha_sched[ha_nsched++] = best;
    ha_stage = 2;
    ha_wait_steps = 0;
    ha_wait_len = ha_recheck;
    ha_phase = 4;
    /* the rate of reneighboring at the re-check: that of the interval up to it */
    ha_steps0 = ha_steps;
    ha_nreb0 = ha_nreb;
}


/* called by every rank at each setup of the ghost region, after the lists of the new
 * region are read and before the buffers of a dimension and the direct lists are set up;
 * direct_ok: the direct exchange was in use in the interval that ends here (the same
 * value on every rank) */
static void Halo_Auto_Setup( reax_system const * const system,
        control_params const * const control, MPI_Comm comm, int direct_ok,
        int const * const node_of )
{
    int c, k, i, best, prev, nm, m[3], fl[4], q, me;
    double v[3], med, mean, kbar;
    char b[256];
    char const *how;

    ++ha_setups;
    if ( ha_forced == FALSE && ha_phase != 0 )
    {
        ++ha_nreb;
    }
    ha_forced = FALSE;
    me = system->my_rank;

    if ( ha_phase == 3 )
    {
        return;
    }
    if ( ha_phase == 4 )
    {
        /* the confirmation starts at the setup that ends the wait */
        if ( ha_wait_steps >= ha_wait_len )
        {
            ha_phase = 5;
            ha_pos = 0;
            ha_cur = ha_sched[ha_pos++];
            Halo_Auto_Apply( ha_cfg[ha_cur] );
        }
        return;
    }

    if ( ha_phase == 0 )
    {
        int set;
        static int start[HA_NF];

        /* reads PUREMD_MGPU_AUTO and its settings (ha_on) */
        GPU_Halo_Auto( );
        ha_comm = comm;
        ha_rank = me;
        ha_fix[HA_CA] = Halo_Env_Int( "PUREMD_HALO_CUDA_AWARE", 0, &set );
        if ( set == FALSE )
        {
            ha_fix[HA_CA] = -1;
        }
        else if ( ha_fix[HA_CA] < 0 || ha_fix[HA_CA] > 2 )
        {
            ha_fix[HA_CA] = 1;
        }
        ha_fix[HA_DIR] = Halo_Env_Int( "PUREMD_HALO_DIRECT", 0, &set );
        if ( set == FALSE )
        {
            ha_fix[HA_DIR] = -1;
        }
        else if ( ha_fix[HA_DIR] < 0 || ha_fix[HA_DIR] > 2 )
        {
            ha_fix[HA_DIR] = 1;
        }
        ha_fix[HA_SHM] = Halo_Env_Int( "PUREMD_HALO_SHM", 0, &set );
        ha_fix[HA_SHM] = (set == FALSE) ? -1 : ((ha_fix[HA_SHM] != 0) ? 1 : 0);
        ha_fix[HA_WAIT] = Halo_Env_Int( "PUREMD_HALO_SHM_WAIT", 0, &set );
        ha_fix[HA_WAIT] = (set == FALSE) ? -1 : ((ha_fix[HA_WAIT] == 1) ? 1 : 0);
        ha_fix[HA_Q] = Halo_Env_Int( "PUREMD_CG_SHM", 0, &set );
        ha_fix[HA_Q] = (set == FALSE) ? -1 : ((ha_fix[HA_Q] >= 1 && ha_fix[HA_Q] <= 2) ? ha_fix[HA_Q] : 0);
        /* what a setting that is given needs */
        if ( ha_fix[HA_Q] >= 1 && ha_fix[HA_SHM] < 0 )
        {
            ha_fix[HA_SHM] = 1;
        }
        if ( (ha_fix[HA_SHM] == 1 || ha_fix[HA_WAIT] == 1) && ha_fix[HA_DIR] < 0 )
        {
            ha_fix[HA_DIR] = 1;
        }

        /* device buffers: only if MPI says it takes them, and a test message arrives */
        if ( ha_fix[HA_CA] < 0 )
        {
            q = Halo_Mpi_Device_Query( &how );
            fl[0] = (q == 1) ? 1 : 0;
            MPI_Allreduce( MPI_IN_PLACE, fl, 1, MPI_INT, MPI_MIN, comm );
            if ( fl[0] == 1 )
            {
                Halo_Auto_Probe( comm, me, node_of, &fl[0], &fl[1] );
                MPI_Allreduce( MPI_IN_PLACE, fl, 2, MPI_INT, MPI_MIN, comm );
                ha_dev_on = fl[0];
                ha_dev_off = fl[1];
            }
            if ( me == MASTER_NODE )
            {
                if ( q == 1 && ha_dev_on == TRUE && ha_dev_off == TRUE )
                {
                    fprintf( stderr, "[INFO] exchange settings: MPI takes device buffers (%s, test message intact)\n", how );
                }
                else if ( q == 1 )
                {
                    fprintf( stderr, "[INFO] exchange settings: MPI says it takes device buffers (%s), but the test message did not arrive intact (on the node %s, between nodes %s): %s\n",
                            how, ha_dev_on ? "intact" : "damaged", ha_dev_off ? "intact" : "damaged",
                            "device buffers only where intact" );
                }
                else
                {
                    fprintf( stderr, "[INFO] exchange settings: device buffers not tried (%s: %s on rank 0, all ranks must say yes); PUREMD_HALO_CUDA_AWARE=1 or 2 forces them\n",
                            how, (q == 0) ? "no" : "unknown" );
                }
            }
        }

        /* step 156: the GPU shares its memory with the host (on every rank), and all ranks
         * are on one node */
        {
            int dev = 0, nr = 1;

            fl[2] = 0;
            if ( cudaGetDevice( &dev ) != cudaSuccess
                    || cudaDeviceGetAttribute( &fl[2], cudaDevAttrIntegrated, dev ) != cudaSuccess )
            {
                cudaGetLastError( );
                fl[2] = 0;
            }
            fl[2] = (fl[2] != 0) ? 1 : 0;
            MPI_Comm_size( comm, &nr );
            fl[3] = 1;
            for ( k = 0; k < nr; ++k )
            {
                if ( node_of[k] != node_of[0] )
                {
                    fl[3] = 0;
                }
            }
            MPI_Allreduce( MPI_IN_PLACE, fl + 2, 1, MPI_INT, MPI_MIN, comm );
        }

        /* the defaults (step 156), also the first guess of the warm-up of PUREMD_MGPU_AUTO */
        start[HA_CA] = (ha_fix[HA_CA] >= 0) ? ha_fix[HA_CA]
            : ((ha_dev_on == TRUE) ? ((ha_dev_off == TRUE && fl[2] == 1) ? 2 : 1) : 0);
        start[HA_DIR] = (ha_fix[HA_DIR] >= 0) ? ha_fix[HA_DIR] : 1;
        start[HA_SHM] = (ha_fix[HA_SHM] >= 0) ? ha_fix[HA_SHM] : fl[2];
        ha_queue_try = (control->charge_method == QEQ_CM) ? TRUE : FALSE;
        start[HA_WAIT] = (ha_fix[HA_WAIT] >= 0) ? ha_fix[HA_WAIT]
            : ((control->charge_method == ACKS2_CM
                        && GPU_ACKS2_Large_Domains( system, control ) == FALSE) ? 0 : (fl[2] & fl[3]));
        start[HA_Q] = (ha_fix[HA_Q] >= 0) ? ha_fix[HA_Q]
            : ((ha_queue_try == TRUE) ? (fl[2] & fl[3]) : 0);
        if ( start[HA_DIR] == 0 )
        {
            start[HA_SHM] = 0;
        }
        if ( start[HA_SHM] == 0 )
        {
            start[HA_WAIT] = 0;
            start[HA_Q] = 0;
        }
        Halo_Auto_Apply( start );
        ha_phase = 1;
        ha_steps = 0;
        if ( ha_on != 1 || (ha_fix[HA_CA] >= 0 && ha_fix[HA_DIR] >= 0
                && (ha_fix[HA_DIR] == 0 || (ha_fix[HA_SHM] >= 0
                        && (ha_fix[HA_SHM] == 0 || (ha_fix[HA_WAIT] >= 0 && ha_fix[HA_Q] >= 0))))) )
        {
            /* the defaults, or everything given */
            ha_phase = 3;
        }
        if ( me == MASTER_NODE )
        {
            Halo_Auto_Name( b, start );
            if ( ha_on != 1 )
            {
                fprintf( stderr, "[INFO] exchange settings: %s (%s; the GPU %s its memory with the host%s)\n",
                        b, (getenv( "PUREMD_HALO_CUDA_AWARE" ) != NULL || getenv( "PUREMD_HALO_DIRECT" ) != NULL
                            || getenv( "PUREMD_HALO_SHM" ) != NULL || getenv( "PUREMD_HALO_SHM_WAIT" ) != NULL
                            || getenv( "PUREMD_CG_SHM" ) != NULL) ? "defaults and variables" : "defaults",
                        (fl[2] == 1) ? "shares" : "does not share",
                        (fl[3] == 1) ? ", all ranks on one node" : "" );
            }
            else
            {
                fprintf( stderr, "[INFO] exchange settings (gpu_exchange_auto 1 or PUREMD_MGPU_AUTO=1): %s%s\n",
                        (ha_phase == 3) ? "all given by variables: " : "chosen by timing after the first steps; first guess: ", b );
            }
        }
        return;
    }

    if ( ha_phase == 1 )
    {
        if ( ha_steps < ha_warm )
        {
            /* a reneighboring step in the warm-up: not timed */
            ha_last = -1.0;
            return;
        }
        Halo_Auto_Warm_Take( );
        ha_kref = (ha_kn > 0) ? ha_ksum / ha_kn : 0.0;
        /* where the neighbors are */
        fl[0] = TRUE;
        fl[1] = FALSE;
        fl[2] = FALSE;
        fl[3] = FALSE;
        for ( k = 0; k < control->nprocs; ++k )
        {
            if ( node_of[k] != node_of[0] )
            {
                fl[0] = FALSE;
            }
            if ( node_of[k] != k )
            {
                fl[1] = TRUE;
            }
        }
        for ( i = 0; i < 6; ++i )
        {
            if ( halo_self[i] == FALSE )
            {
                if ( node_of[halo_rank[i]] == node_of[me] )
                {
                    fl[2] = TRUE;
                }
                else
                {
                    fl[3] = TRUE;
                }
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, fl + 2, 2, MPI_INT, MPI_MAX, comm );
        ha_one_node = fl[0];
        ha_shared = fl[1];
        ha_has_on = fl[2];
        ha_has_off = fl[3];

        ha_nc = 0;
        ha_nsched = 0;
        ha_pos = 0;
        ha_stage = 0;
        if ( ha_fix[HA_CA] < 0 && ha_fix[HA_SHM] == 1 && ha_has_off == FALSE )
        {
            /* all neighbors through shared memory: the buffer mode does nothing */
            m[0] = (ha_dev_on == TRUE) ? 1 : 0;
            nm = 1;
        }
        else if ( ha_fix[HA_CA] < 0 )
        {
            nm = Halo_Auto_Modes( m );
        }
        else
        {
            m[0] = ha_fix[HA_CA];
            nm = 1;
        }
        Halo_Auto_Paths( m, nm );
        ha_phase = 2;
        ha_cur = ha_sched[0];
        ha_pos = 1;
        Halo_Auto_Apply( ha_cfg[ha_cur] );
        if ( me == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] exchange settings: trials from step %d (%s; %d buffer mode(s)%s%s)\n",
                    ha_steps, (ha_one_node == TRUE) ? "one node" : "several nodes", nm,
                    (ha_shared == TRUE) ? ", ranks share a node" : "",
                    (ha_dev_on == TRUE || ha_dev_off == TRUE || ha_fix[HA_CA] >= 1) ? ", device buffers" : "" );
        }
        return;
    }

    /* the window of candidate ha_cur ends here; with too few steps in it the candidate
     * goes on for another interval (a window cut early ends with fewer) */
    if ( ha_ns < HA_MIN_SMP && ha_cut == FALSE )
    {
        ha_last = -1.0;
        return;
    }

    med = Halo_Auto_Measure( &kbar );
    mean = 0.0;
    for ( k = 0; k < ha_ns; ++k )
    {
        mean += ha_smp[k];
    }
    mean /= ha_ns;
    /* the window adds to the cost of an iteration (for the windows that follow) */
    Halo_Auto_Slope( );
    /* the path was not available: what ran was another candidate */
    if ( (ha_cfg[ha_cur][HA_DIR] != 0 && direct_ok == FALSE)
            || (ha_cfg[ha_cur][HA_Q] != 0 && ha_queue_used == FALSE) )
    {
        med = HA_NA;
    }
    v[0] = med;
    v[1] = mean;
    /* the setup that began the window (with this candidate) */
    v[2] = 1.0e-3 * ha_tset_last;
    MPI_Allreduce( MPI_IN_PLACE, v, 3, MPI_DOUBLE, MPI_MAX, comm );
    med = v[0];
    if ( v[2] > 0.0 && (ha_ts[ha_cur] < 0.0 || v[2] < ha_ts[ha_cur]) )
    {
        ha_ts[ha_cur] = v[2];
    }
    if ( ha_stage == 2 )
    {
        if ( med >= HA_NA || ha_vc[ha_cur] >= HA_NA )
        {
            ha_vc[ha_cur] = HA_NA;
        }
        else
        {
            ha_vcs[ha_cur] += med;
            ++ha_vcn[ha_cur];
            ha_vc[ha_cur] = ha_vcs[ha_cur] / ha_vcn[ha_cur];
        }
    }
    else if ( ha_stage == 1 )
    {
        ha_v2[ha_cur] = med;
    }
    else
    {
        ha_v1[ha_cur] = med;
    }
    if ( ha_verbose != 0 && me == MASTER_NODE )
    {
        Halo_Auto_Name( b, ha_cfg[ha_cur] );
        fprintf( stderr, "[AUTO] stage %d steps %d-%d n=%d iterations %.2f (ref %.2f, %.3f ms each) measure %.3f mean %.3f ms%s, setup %.2f ms (direct lists %.2f): %s\n",
                ha_stage, ha_win_step0, ha_steps, ha_ns, kbar, ha_kref, 1.0e3 * ha_b,
                1.0e3 * med, 1.0e3 * v[1], (ha_cut == TRUE) ? " (cut)" : "",
                ha_tset_last, ha_tdir_last, b );
        if ( ha_verbose >= 2 )
        {
            /* the samples of rank 0: ms and iterations of each step */
            fprintf( stderr, "[AUTO] samples:" );
            for ( k = 0; k < ha_ns; ++k )
            {
                fprintf( stderr, " %.3f/%d", 1.0e3 * ha_smp[k], (int) ha_kit[k] );
            }
            fprintf( stderr, "\n" );
        }
    }

    /* the next candidate */
    while ( ha_pos >= ha_nsched )
    {
        if ( ha_stage == 0 )
        {
            /* round 2: the candidates within HA_KEEP_F of the best, in the reverse order
             * of the first round (the candidates were added in the order they ran) */
            ha_stage = 1;
            ha_nsched = 0;
            ha_pos = 0;
            med = Halo_Auto_Ref( );
            for ( c = ha_nc - 1; c >= 0 && med < HA_NA; --c )
            {
                if ( ha_v1[c] >= 0.0 && ha_v1[c] <= HA_KEEP_F * med )
                {
                    Halo_Auto_Sched( c );
                }
            }
            if ( ha_nsched <= 1 )
            {
                ha_nsched = 0;
                break;
            }
            continue;
        }
        break;
    }

    if ( ha_pos < ha_nsched )
    {
        ha_cur = ha_sched[ha_pos++];
        Halo_Auto_Apply( ha_cfg[ha_cur] );
        return;
    }

    /* choice */
    best = -1;
    for ( c = 0; c < ha_nc; ++c )
    {
        if ( ha_stage == 2 )
        {
            if ( ha_vc[c] >= 0.0 && (best < 0
                        || Halo_Auto_Cost( c, ha_vc[c] ) < Halo_Auto_Cost( best, ha_vc[best] )) )
            {
                best = c;
            }
        }
        else if ( ha_v1[c] >= 0.0 && (best < 0 || Halo_Auto_Best( c ) < Halo_Auto_Best( best )) )
        {
            best = c;
        }
    }
    if ( best < 0 || (ha_stage != 2 && Halo_Auto_Best( best ) >= HA_NA)
            || (ha_stage == 2 && ha_vc[best] >= HA_NA) )
    {
        /* nothing ran as named: the staged exchange with host buffers is always there */
        best = Halo_Auto_Add( (ha_fix[HA_CA] >= 0) ? ha_fix[HA_CA] : 0, 0, 0, 0, 0 );
        if ( best < 0 )
        {
            best = 0;
        }
    }
    prev = ha_choice;
    ha_choice = best;
    Halo_Auto_Apply( ha_cfg[best] );

    if ( ha_stage != 2 )
    {
        Halo_Auto_Print_All( "trial" );
        if ( me == MASTER_NODE )
        {
            Halo_Auto_Name( b, ha_cfg[best] );
            fprintf( stderr, "[INFO] exchange settings chosen at step %d (setup %d of the ghost region; %d setups since the warm-up, %.1f ms on rank 0; %ld reneighborings, %.4f per step): %s\n",
                    ha_steps, ha_setups, ha_tsetups, 1.0e3 * ha_tsetup, ha_nreb, Halo_Auto_Rate( ), b );
        }
        /* the confirmation: the choice and up to two others within HA_CONF_F of it */
        ha_nsched = 0;
        ha_pos = 0;
        ha_sched[ha_nsched++] = best;
        for ( k = 0; k < 2 && ha_conf > 0; ++k )
        {
            i = -1;
            for ( c = 0; c < ha_nc; ++c )
            {
                if ( c != best && (ha_nsched < 2 || c != ha_sched[1])
                        && Halo_Auto_Best( c ) <= HA_CONF_F * Halo_Auto_Best( best )
                        && (i < 0 || Halo_Auto_Best( c ) < Halo_Auto_Best( i )) )
                {
                    i = c;
                }
            }
            if ( i >= 0 )
            {
                ha_sched[ha_nsched++] = i;
            }
        }
        if ( ha_nsched > 1 )
        {
            /* A B C C B A A B C C B A */
            for ( i = ha_nsched - 1; i >= 0; --i )
            {
                ha_sched[ha_nsched + (ha_nsched - 1 - i)] = ha_sched[i];
            }
            ha_nsched *= 2;
            for ( i = 0; i < ha_nsched; ++i )
            {
                ha_sched[ha_nsched + i] = ha_sched[i];
            }
            ha_nsched *= 2;
            ha_stage = 2;
            ha_wait_steps = 0;
            ha_wait_len = ha_conf;
            ha_phase = 4;
        }
        else
        {
            Halo_Auto_Recheck_Plan( best, me );
        }
    }
    else
    {
        if ( me == MASTER_NODE )
        {
            for ( c = 0; c < ha_nc; ++c )
            {
                if ( ha_vc[c] >= 0.0 )
                {
                    Halo_Auto_Name( b, ha_cfg[c] );
                    fprintf( stderr, "[INFO] exchange settings, %s: %s: %.3f ms per step, %.3f with the setups of reneighboring (setup %.2f ms)\n",
                            (ha_steps0 > 0) ? "re-check" : "confirmation", b,
                            (ha_vc[c] < HA_NA) ? 1.0e3 * ha_vc[c] : -1.0,
                            (ha_vc[c] < HA_NA) ? 1.0e3 * Halo_Auto_Cost( c, ha_vc[c] ) : -1.0,
                            1.0e3 * ha_ts[c] );
                }
            }
            Halo_Auto_Name( b, ha_cfg[best] );
            fprintf( stderr, "[INFO] exchange settings %s at step %d (%ld reneighborings so far, %.4f per step): %s\n",
                    (best == prev) ? "kept" : "changed", ha_steps, ha_nreb, Halo_Auto_Rate( ), b );
        }
        Halo_Auto_Recheck_Plan( best, me );
    }
}


/* wall time of a setup of the ghost region while the settings are timed (diagnostic) */
static void Halo_Auto_Setup_Time( double t )
{
    ha_tset_last = 1.0e3 * t;
    if ( ha_on == 1 && ha_phase != 0 && ha_phase != 1 && ha_phase != 3 )
    {
        ++ha_tsetups;
        ha_tsetup += t;
    }
}


/* wall time of the direct lists of a setup (diagnostic) */
static void Halo_Auto_Dir_Time( double t )
{
    ha_tdir_last = 1.0e3 * t;
}



static void Halo_Grow_Device( void ** const p, size_t * const cap, size_t need )
{
    if ( need > *cap )
    {
        if ( *p != NULL )
        {
            cudaFree( *p );
        }
        need = (size_t) (need * 1.2) + 1024;
        cudaMalloc( p, need );
        cudaCheckError( );
        *cap = need;
    }
}


static void Halo_Grow_Host( void ** const p, size_t * const cap, size_t need )
{
    if ( need > *cap )
    {
        if ( *p != NULL )
        {
            cudaFreeHost( *p );
        }
        need = (size_t) (need * 1.2) + 1024;
        cudaHostAlloc( p, need, cudaHostAllocPortable );
        cudaCheckError( );
        *cap = need;
    }
}


GPU_GLOBAL void k_halo_pack_real( real const * const x, real * const buf,
        int const * const index, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        buf[i] = x[index[i]];
    }
}


GPU_GLOBAL void k_halo_pack_rvec2( rvec2 const * const x, rvec2 * const buf,
        int const * const index, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        buf[i][0] = x[index[i]][0];
        buf[i][1] = x[index[i]][1];
    }
}


GPU_GLOBAL void k_halo_pack_pos( reax_atom const * const atoms, rvec * const buf,
        int const * const index, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        buf[i][0] = atoms[index[i]].x[0];
        buf[i][1] = atoms[index[i]].x[1];
        buf[i][2] = atoms[index[i]].x[2];
    }
}


/* Unpack_Position_Updates: copy, then shift along dim (dx = 0 if not periodic) */
GPU_GLOBAL void k_halo_unpack_pos( reax_atom * const atoms, rvec const * const buf,
        int str, int k, int dim, real dx )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        atoms[str + i].x[0] = buf[i][0];
        atoms[str + i].x[1] = buf[i][1];
        atoms[str + i].x[2] = buf[i][2];
        atoms[str + i].x[dim] += dx;
    }
}


GPU_GLOBAL void k_halo_self_real( real * const x, int const * const index,
        int str, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        x[str + i] = x[index[i]];
    }
}


GPU_GLOBAL void k_halo_self_rvec2( rvec2 * const x, int const * const index,
        int str, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        x[str + i][0] = x[index[i]][0];
        x[str + i][1] = x[index[i]][1];
    }
}


GPU_GLOBAL void k_halo_self_pos( reax_atom * const atoms, int const * const index,
        int str, int k, int dim, real dx )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        atoms[str + i].x[0] = atoms[index[i]].x[0];
        atoms[str + i].x[1] = atoms[index[i]].x[1];
        atoms[str + i].x[2] = atoms[index[i]].x[2];
        atoms[str + i].x[dim] += dx;
    }
}


/* rvec_unpacker of Coll: f[index[i]] += buf[i] (entries of one list are distinct) */
GPU_GLOBAL void k_halo_add_rvec( rvec * const f, rvec const * const buf,
        int const * const index, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        f[index[i]][0] += buf[i][0];
        f[index[i]][1] += buf[i][1];
        f[index[i]][2] += buf[i][2];
    }
}


GPU_GLOBAL void k_halo_self_add_rvec( rvec * const f, int const * const index,
        int str, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        f[index[i]][0] += f[str + i][0];
        f[index[i]][1] += f[str + i][1];
        f[index[i]][2] += f[str + i][2];
    }
}


/* Keep the egress index lists and ghost ranges of the current ghost region.
 * Called after each rebuild of the ghost region on the host. */
extern "C" void GPU_Halo_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data )
{
    int i, cnt, ghosts, ok;
    char const *e;
    /* the direct exchange was in use since the last setup (Halo_Auto_Setup) */
    const int direct_was_ok = (gpu_halo_ok == TRUE) ? halo_direct_ok : FALSE;

    gpu_halo_ok = FALSE;
    halo_direct_ok = FALSE;
    hd_chain_ok = FALSE;
    gpu_halo_first_ok = FALSE;
    hs_ok = FALSE;
    ++halo_setup_epoch;

    if ( halo_enabled < 0 )
    {
        e = getenv( "PUREMD_GPU_HALO" );
        halo_enabled = (e == NULL || atoi( e ) != 0) ? 1 : 0;
        e = getenv( "PUREMD_HALO_CUDA_AWARE" );
        halo_cuda_aware = (e != NULL) ? atoi( e ) : 0;
        if ( halo_cuda_aware < 0 || halo_cuda_aware > 2 )
        {
            halo_cuda_aware = 1;
        }
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] device halo exchange: %s%s\n",
                    halo_enabled ? "on" : "off",
                    (halo_enabled && halo_cuda_aware) ? " (CUDA-aware MPI)" : "" );
        }
    }

    if ( halo_enabled == 0 || control->nprocs < 2 )
    {
        return;
    }

    ok = TRUE;
    ghosts = 0;
    for ( i = 0; i < 6; ++i )
    {
        cnt = mpi_data->out_buffers[i].cnt;
        halo_scnt[i] = cnt;
        halo_rstr[i] = system->my_nbrs[i].atoms_str;
        halo_rcnt[i] = system->my_nbrs[i].atoms_cnt;
        halo_rank[i] = system->my_nbrs[i].rank;
        halo_self[i] = (system->my_nbrs[i].rank == system->my_rank) ? TRUE : FALSE;
        ghosts += halo_rcnt[i];

        if ( cnt < 0 || halo_rcnt[i] < 0 || (halo_rcnt[i] > 0
                    && (halo_rstr[i] < system->n || halo_rstr[i] + halo_rcnt[i] > system->N)) )
        {
            ok = FALSE;
        }

        if ( cnt > 0 )
        {
            Halo_Grow_Device( (void **) &halo_idx[i], &halo_idx_size[i], sizeof(int) * cnt );
            cudaMemcpyAsync( halo_idx[i], mpi_data->out_buffers[i].index,
                    sizeof(int) * cnt, cudaMemcpyHostToDevice, control->gpu_streams[0] );
            cudaCheckError( );
        }
    }

    {
        int mg[3];

        for ( i = 0; i < 3; ++i )
        {
            mg[i] = (halo_self[2 * i] == FALSE && halo_rank[2 * i] == halo_rank[2 * i + 1]
                    && halo_rstr[2 * i + 1] == halo_rstr[2 * i] + halo_rcnt[2 * i]) ? 1 : 0;
        }
        MPI_Allreduce( MPI_IN_PLACE, mg, 3, MPI_INT, MPI_MIN, mpi_data->comm_mesh3D );
        for ( i = 0; i < 3; ++i )
        {
            halo_merge[i] = (mg[i] == 1) ? TRUE : FALSE;
        }
    }

    /* mgpu step 3e: device buffers only toward neighbors on this node (=1) */
    {
        static int *node_of = NULL;
        static int printed = FALSE;
        int me, sz, leader, d2, k2, ca;
        MPI_Comm shm;

        MPI_Comm_rank( mpi_data->comm_mesh3D, &me );
        if ( node_of == NULL )
        {
            MPI_Comm_size( mpi_data->comm_mesh3D, &sz );
            MPI_Comm_split_type( mpi_data->comm_mesh3D, MPI_COMM_TYPE_SHARED, me,
                    MPI_INFO_NULL, &shm );
            leader = me;
            MPI_Allreduce( MPI_IN_PLACE, &leader, 1, MPI_INT, MPI_MIN, shm );
            MPI_Comm_free( &shm );
            node_of = (int *) malloc( sizeof(int) * sz );
            MPI_Allgather( &leader, 1, MPI_INT, node_of, 1, MPI_INT, mpi_data->comm_mesh3D );
            halo_node_of = node_of;
        }
        /* mgpu step 153: the exchange settings up to the next setup (PUREMD_MGPU_AUTO);
         * step 156: the defaults at the first setup */
        Halo_Auto_Setup( system, control, mpi_data->comm_mesh3D, direct_was_ok, node_of );
        for ( d2 = 0; d2 < 3; ++d2 )
        {
            ca = (halo_cuda_aware >= 1) ? 1 : 0;
            for ( k2 = 0; k2 < 2; ++k2 )
            {
                if ( halo_cuda_aware == 1 && halo_self[2 * d2 + k2] == FALSE
                        && node_of[halo_rank[2 * d2 + k2]] != node_of[me] )
                {
                    ca = 0;
                }
            }
            halo_ca_dim[d2] = ca;
        }
        if ( printed == FALSE && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] halo buffers per dimension (rank 0): x %s, y %s, z %s\n",
                    halo_self[0] ? "self" : (halo_ca_dim[0] ? "device" : "host"),
                    halo_self[2] ? "self" : (halo_ca_dim[1] ? "device" : "host"),
                    halo_self[4] ? "self" : (halo_ca_dim[2] ? "device" : "host") );
        }
        printed = TRUE;
    }

    /* the two neighbors of a dimension are both this rank or both other ranks */
    for ( i = 0; i < 3; ++i )
    {
        if ( halo_self[2 * i] != halo_self[2 * i + 1] )
        {
            ok = FALSE;
        }
    }
    if ( ghosts != system->N - system->n )
    {
        ok = FALSE;
    }

    cudaStreamSynchronize( control->gpu_streams[0] );

    gpu_halo_ok = ok;

    /* mgpu step 151: the direct lists of this ghost region (PUREMD_HALO_DIRECT=1) */
    {
        const double t_hd = MPI_Wtime( );

        Halo_Direct_Setup( system, control, mpi_data, ok );
        Halo_Auto_Dir_Time( MPI_Wtime( ) - t_hd );
    }
}


static void Halo_Pack( int kind, void * const x, int dir, cudaStream_t s,
        int block_size )
{
    int k = halo_scnt[dir];
    int blocks = (k + block_size - 1) / block_size;
    size_t es = (kind == HALO_KIND_REAL) ? sizeof(real)
        : ((kind == HALO_KIND_RVEC2) ? sizeof(rvec2) : sizeof(rvec));

    Halo_Grow_Device( &halo_dsbuf[dir], &halo_dsbuf_size[dir], es * (k + 1) );

    if ( k == 0 )
    {
        return;
    }

    if ( kind == HALO_KIND_REAL )
    {
        k_halo_pack_real <<< blocks, block_size, 0, s >>>
            ( (real *) x, (real *) halo_dsbuf[dir], halo_idx[dir], k );
    }
    else if ( kind == HALO_KIND_RVEC2 )
    {
        k_halo_pack_rvec2 <<< blocks, block_size, 0, s >>>
            ( (rvec2 *) x, (rvec2 *) halo_dsbuf[dir], halo_idx[dir], k );
    }
    else
    {
        k_halo_pack_pos <<< blocks, block_size, 0, s >>>
            ( (reax_atom *) x, (rvec *) halo_dsbuf[dir], halo_idx[dir], k );
    }
    cudaCheckError( );
}


/* fill the ghosts received from neighbor dir with the entries of egress list src_dir */
static void Halo_Self_Fill( int kind, void * const x, int dir, int src_dir,
        int dim, real dx, cudaStream_t s, int block_size )
{
    int k = halo_scnt[src_dir];
    int blocks = (k + block_size - 1) / block_size;

    if ( k == 0 )
    {
        return;
    }

    if ( kind == HALO_KIND_REAL )
    {
        k_halo_self_real <<< blocks, block_size, 0, s >>>
            ( (real *) x, halo_idx[src_dir], halo_rstr[dir], k );
    }
    else if ( kind == HALO_KIND_RVEC2 )
    {
        k_halo_self_rvec2 <<< blocks, block_size, 0, s >>>
            ( (rvec2 *) x, halo_idx[src_dir], halo_rstr[dir], k );
    }
    else
    {
        k_halo_self_pos <<< blocks, block_size, 0, s >>>
            ( (reax_atom *) x, halo_idx[src_dir], halo_rstr[dir], k, dim, dx );
    }
    cudaCheckError( );
}


GPU_GLOBAL void k_halo_pack2_real( real const * const x, real * const buf,
        int const * const i0, int k0, int const * const i1, int k1 )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k0 )
    {
        buf[i] = x[i0[i]];
    }
    else if ( i < k0 + k1 )
    {
        buf[i] = x[i1[i - k0]];
    }
}


GPU_GLOBAL void k_halo_pack2_rvec2( rvec2 const * const x, rvec2 * const buf,
        int const * const i0, int k0, int const * const i1, int k1 )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j;

    if ( i < k0 + k1 )
    {
        j = (i < k0) ? i0[i] : i1[i - k0];
        buf[i][0] = x[j][0];
        buf[i][1] = x[j][1];
    }
}


GPU_GLOBAL void k_halo_pack2_pos( reax_atom const * const atoms, rvec * const buf,
        int const * const i0, int k0, int const * const i1, int k1 )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j;

    if ( i < k0 + k1 )
    {
        j = (i < k0) ? i0[i] : i1[i - k0];
        buf[i][0] = atoms[j].x[0];
        buf[i][1] = atoms[j].x[1];
        buf[i][2] = atoms[j].x[2];
    }
}


/* two received segments: buf[0, k0) -> atoms[str0 ...] shifted by dx0,
 * buf[k0, k0 + k1) -> atoms[str1 ...] shifted by dx1 */
GPU_GLOBAL void k_halo_unpack_pos2( reax_atom * const atoms, rvec const * const buf,
        int str0, int k0, real dx0, int str1, int k1, real dx1, int dim )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t;
    real dx;

    if ( i < k0 + k1 )
    {
        t = (i < k0) ? str0 + i : str1 + (i - k0);
        dx = (i < k0) ? dx0 : dx1;
        atoms[t].x[0] = buf[i][0];
        atoms[t].x[1] = buf[i][1];
        atoms[t].x[2] = buf[i][2];
        atoms[t].x[dim] += dx;
    }
}


/* one dimension of Dist with other ranks: one pack kernel, and one message each way
 * when both neighbors are the same rank */
static void Halo_Dist_Dim_Batched( MPI_Comm comm, int kind, void * const x, int d,
        real const * const dx, cudaStream_t s, int block_size, size_t es )
{
    int a, b, ka, kb, k, dir, ret, nreq, blocks, r0, r1;
    char * const xb = (char *) x;
    char *sb, *rb;
    MPI_Request req[4];

    /* merged: the neighbor's ghosts of dir 2d (our list 2d+1) come first */
    a = (halo_merge[d] == TRUE) ? 2 * d + 1 : 2 * d;
    b = (halo_merge[d] == TRUE) ? 2 * d : 2 * d + 1;
    ka = halo_scnt[a];
    kb = halo_scnt[b];
    r0 = halo_rcnt[2 * d];
    r1 = halo_rcnt[2 * d + 1];

    Halo_Grow_Device( &halo_dsbuf[2 * d], &halo_dsbuf_size[2 * d], es * (ka + kb + 1) );
    if ( kind == HALO_KIND_POS )
    {
        Halo_Grow_Device( &halo_drbuf[2 * d], &halo_drbuf_size[2 * d], es * (r0 + r1 + 1) );
    }
    sb = (char *) halo_dsbuf[2 * d];

    if ( ka + kb > 0 )
    {
        blocks = (ka + kb + block_size - 1) / block_size;
        if ( kind == HALO_KIND_REAL )
        {
            k_halo_pack2_real <<< blocks, block_size, 0, s >>>
                ( (real *) x, (real *) sb, halo_idx[a], ka, halo_idx[b], kb );
        }
        else if ( kind == HALO_KIND_RVEC2 )
        {
            k_halo_pack2_rvec2 <<< blocks, block_size, 0, s >>>
                ( (rvec2 *) x, (rvec2 *) sb, halo_idx[a], ka, halo_idx[b], kb );
        }
        else
        {
            k_halo_pack2_pos <<< blocks, block_size, 0, s >>>
                ( (reax_atom *) x, (rvec *) sb, halo_idx[a], ka, halo_idx[b], kb );
        }
        cudaCheckError( );
    }
    cudaStreamSynchronize( s );
    cudaCheckError( );

    nreq = 0;
    if ( halo_merge[d] == TRUE )
    {
        rb = (kind == HALO_KIND_POS) ? (char *) halo_drbuf[2 * d] : xb + es * halo_rstr[2 * d];
        ret = MPI_Irecv( rb, (int) (es * (r0 + r1)), MPI_BYTE, halo_rank[2 * d],
                HALO_TAG + 8 + d, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        ret = MPI_Isend( sb, (int) (es * (ka + kb)), MPI_BYTE, halo_rank[2 * d],
                HALO_TAG + 8 + d, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    else
    {
        /* same tags and pairing as Halo_Dist */
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            rb = (kind == HALO_KIND_POS) ? (char *) halo_drbuf[2 * d] + es * ((k == 0) ? 0 : r0)
                : xb + es * halo_rstr[dir];
            ret = MPI_Irecv( rb, (int) (es * halo_rcnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + 2 * d + 1 - k, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Isend( sb + es * ((k == 0) ? 0 : ka), (int) (es * halo_scnt[dir]), MPI_BYTE,
                    halo_rank[dir], HALO_TAG + dir, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
    }
    ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    if ( kind == HALO_KIND_POS && r0 + r1 > 0 )
    {
        blocks = (r0 + r1 + block_size - 1) / block_size;
        k_halo_unpack_pos2 <<< blocks, block_size, 0, s >>>
            ( (reax_atom *) x, (rvec *) halo_drbuf[2 * d], halo_rstr[2 * d], r0, dx[0],
              halo_rstr[2 * d + 1], r1, dx[1], d );
        cudaCheckError( );
    }
}


/*****************************************************************************
 * mgpu step 151: direct halo exchange (PUREMD_HALO_DIRECT=1, default off).
 *
 * The staged exchange fills the ghost region one dimension after the other
 * (up to 3 stages, each with a host round trip; ghosts of edges and corners
 * are forwarded). Here every ghost atom is filled from its owner in ONE round
 * with all neighbor ranks. The setup of the ghost region stays staged, so the
 * order of the ghost atoms and everything built on it is unchanged; after each
 * setup the owner (rank, native index) and the periodic shift of every ghost
 * are sent once through the same staged pattern on the host, and every rank
 * tells the owners which of their atoms it holds. From then on:
 *   pack   one kernel gathers the entries for all neighbor ranks (one segment
 *          per rank) from the list of native indices hd_sidx
 *   move   one message each way per neighbor rank (device or pinned host
 *          buffers as PUREMD_HALO_CUDA_AWARE says), or no message at all for
 *          neighbors on the same node with PUREMD_HALO_SHM=1 (see below)
 *   unpack one kernel scatters all segments to the ghost slots hd_gidx
 * Ghosts that are periodic images of this rank's own atoms are copied on the
 * device (hd_self_*). Positions get the shift of the image: one addition per
 * coordinate with the same operands as in the staged update, so the ghost
 * values of every kind are bit for bit those of the staged exchange.
 * Covered: the solver vectors (GPU_Halo_Dist), the position update
 * (GPU_Halo_Positions) and the force collection (GPU_Halo_Coll_Forces). The
 * collection runs the other way: every rank sends the forces on its ghost atoms
 * to their owners, and one kernel adds, for every native atom, its contributions
 * in a fixed order (neighbor ranks in the order of hd_rank, then this rank's own
 * periodic images), so the result does not depend on timing. The order differs
 * from the staged collection, where the contributions are added dimension by
 * dimension: the forces agree to rounding, not bit for bit.
 * PUREMD_HALO_DIRECT_COLL=0 keeps the staged force collection.
 * PUREMD_HALO_DIRECT=2 does every exchange both ways and compares the ghost
 * entries bit for bit, and the collected forces to rounding (test mode, slow).
 *
 * PUREMD_HALO_SHM=1 (needs PUREMD_HALO_DIRECT=1): hand-over between the GPUs of
 * one node without the host. The ranks of a node share one block of host
 * memory (MPI shared window) that every rank registers with its GPU. A rank
 * packs into its part of the block, a one-thread kernel then publishes the
 * number of the round (flag), a one-thread kernel waits for the flags of the
 * neighbors, and the unpack kernel reads the neighbors' parts. All of it is
 * queued on the caller's stream: no stream synchronization and no MPI call.
 * Two buffers alternate (ring), so a part is written again only after the
 * reader has posted the next round, which it queues after its unpack. The
 * solver vectors, the positions and the forces have a flag, a counter and
 * buffers of their own (channel), because they run on different streams. A wait that sees no
 * flag for a very long time gives up and sets an error word that the host
 * checks at the next exchange (no silent hang on a logic error).
 * PUREMD_HALO_SHM_WAIT=1: the host waits for the flags first (see hd_host_wait).
 * Reductions (GPU_Halo_Shm_Reduce, used by the queued solver of PUREMD_CG_SHM=1 when
 * all ranks of the job are on one node): a one-thread kernel writes the partial
 * sums of this rank into its part of the block, publishes the round, waits for
 * all ranks and adds the partial sums up in the order of the ranks, so every
 * rank gets the same bits; the sums replace the partial sums on the device.
 * Measured stand-alone (dpp.cpp, steps/step151): on MI300A a round with 3
 * neighbors takes 18 us against 85 us for the 2 stages with MPI on device
 * buffers; on A100 with PCIe the shared memory is slower than CUDA-aware MPI.
 *****************************************************************************/
#define HD_MAXP (26)
#define HD_NCH (3)
/* flags, round counters and streams: the HD_NCH channels and the reductions */
#define HD_NFL (4)
#define HD_RED_OFF (2048)
#define HD_RED_MAX (16)
#define HD_PAGE (4096)
#define HD_ERR_OFF (512)
#define HD_TAB_OFF (1024)
#define HD_SPIN_CAP (1u << 28)
#define HD_TR_HOST (0)
#define HD_TR_DEV (1)
#define HD_TR_SHM (2)

static int hd_np = 0, hd_nshm = 0, hd_nself = 0, hd_nhost = 0;
static int hd_rank[HD_MAXP], hd_tr[HD_MAXP], hd_soff[HD_MAXP + 1], hd_roff[HD_MAXP + 1];
static int hd_poff[HD_MAXP], hd_pcoff[HD_MAXP], hd_pnode[HD_MAXP];
static int hd_cm = 0;
static void *hd_ca_atom = NULL, *hd_ca_ptr = NULL, *hd_ca_src = NULL;
static size_t hd_ca_atom_size = 0, hd_ca_ptr_size = 0, hd_ca_src_size = 0;
static void *hd_sidx = NULL, *hd_gidx = NULL, *hd_gsh = NULL;
static void *hd_self_g = NULL, *hd_self_i = NULL, *hd_self_sh = NULL;
static size_t hd_sidx_size = 0, hd_gidx_size = 0, hd_gsh_size = 0;
static size_t hd_self_g_size = 0, hd_self_i_size = 0, hd_self_sh_size = 0;
/* buffers of the MPI transport, one set per channel (0 solver vectors, 1 positions,
 * 2 forces): a kernel queued on the stream of one channel may still read its buffer
 * when the next exchange of another channel starts */
static void *hd_dsbuf_c[3] = { NULL, NULL, NULL }, *hd_drbuf_c[3] = { NULL, NULL, NULL };
static void *hd_hsbuf_c[3] = { NULL, NULL, NULL }, *hd_hrbuf_c[3] = { NULL, NULL, NULL };
static size_t hd_dsbuf_size_c[3] = { 0, 0, 0 }, hd_drbuf_size_c[3] = { 0, 0, 0 };
static size_t hd_hsbuf_size_c[3] = { 0, 0, 0 }, hd_hrbuf_size_c[3] = { 0, 0, 0 };
/* shared memory of the ranks of this node */
static MPI_Comm hd_ncomm = MPI_COMM_NULL;
static MPI_Win hd_win = MPI_WIN_NULL;
static char *hd_base = NULL, *hd_dbase = NULL;
static size_t hd_rsize = 0, hd_bufb = 0;
static int hd_cap = 0, hd_nme = -1, hd_nsz = 0, hd_block_ok = FALSE;
static int hd_seq[HD_NFL];
static cudaStream_t hd_stream[HD_NFL];
static int hd_stream_set[HD_NFL] = { FALSE, FALSE, FALSE, FALSE };

struct hd_lists
{
    int const *soff, *roff, *poff;
    int const *sidx;
};

static int *hd_own = NULL;
static size_t hd_own_size = 0;
static int *hd_first = NULL;
static size_t hd_first_size = 0;
static size_t gpu_halo_first_size = 0;

static int hs_soff[HALO_SUMS_CLASSES][HD_MAXP + 1], hs_roff[HALO_SUMS_CLASSES][HD_MAXP + 1];
static int hs_poff[HALO_SUMS_CLASSES][HD_MAXP], hs_num[HALO_SUMS_CLASSES];
static void *hs_sidx[HALO_SUMS_CLASSES], *hs_row[HALO_SUMS_CLASSES];
static void *hs_ptr[HALO_SUMS_CLASSES], *hs_src[HALO_SUMS_CLASSES];
static size_t hs_sidx_size[HALO_SUMS_CLASSES], hs_row_size[HALO_SUMS_CLASSES];
static size_t hs_ptr_size[HALO_SUMS_CLASSES], hs_src_size[HALO_SUMS_CLASSES];
#define HS_SHIFT (26)
#define HS_MASK ((1 << HS_SHIFT) - 1)

struct hd_segs
{
    char const *src[HD_MAXP];
    int off[HD_MAXP + 1];
    int np;
};

struct hd_flags
{
    volatile int *f[HD_MAXP];
    int np;
};


GPU_GLOBAL void k_hd_unpack_real( real * const x, int const * const gidx, hd_segs sg )
{
    int p;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < sg.off[sg.np] )
    {
        p = 0;
        while ( j >= sg.off[p + 1] )
        {
            ++p;
        }
        x[gidx[j]] = ((real const *) sg.src[p])[j - sg.off[p]];
    }
}


GPU_GLOBAL void k_hd_unpack_rvec2( rvec2 * const x, int const * const gidx, hd_segs sg )
{
    int p;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < sg.off[sg.np] )
    {
        p = 0;
        while ( j >= sg.off[p + 1] )
        {
            ++p;
        }
        real const * const b = ((real const *) sg.src[p]) + 2 * (size_t) (j - sg.off[p]);
        x[gidx[j]][0] = b[0];
        x[gidx[j]][1] = b[1];
    }
}


/* positions: copy, then the shift of the periodic image (gsh: -1, 0 or 1 per
 * dimension; one addition per coordinate, as in the staged update) */
GPU_GLOBAL void k_hd_unpack_pos( reax_atom * const atoms, int const * const gidx,
        int const * const gsh, hd_segs sg, real l0, real l1, real l2 )
{
    int p;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < sg.off[sg.np] )
    {
        p = 0;
        while ( j >= sg.off[p + 1] )
        {
            ++p;
        }
        real const * const b = ((real const *) sg.src[p]) + 3 * (size_t) (j - sg.off[p]);
        const int g = gidx[j];
        atoms[g].x[0] = b[0];
        atoms[g].x[1] = b[1];
        atoms[g].x[2] = b[2];
        if ( gsh[3 * j] != 0 )
        {
            atoms[g].x[0] += gsh[3 * j] * l0;
        }
        if ( gsh[3 * j + 1] != 0 )
        {
            atoms[g].x[1] += gsh[3 * j + 1] * l1;
        }
        if ( gsh[3 * j + 2] != 0 )
        {
            atoms[g].x[2] += gsh[3 * j + 2] * l2;
        }
    }
}


GPU_GLOBAL void k_hd_sums( real * const x, int const * const row, int const * const ptr,
        int const * const src, int k, hd_segs sg )
{
    int q;
    real sum;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < k )
    {
        const int i = row[j];

        sum = 0.0;
        for ( q = ptr[j]; q < ptr[j + 1]; ++q )
        {
            sum += (src[q] < 0) ? x[i]
                : ((real const *) sg.src[src[q] >> HS_SHIFT])[src[q] & HS_MASK];
        }
        x[i] = sum;
    }
}

/* periodic images of this rank's own atoms */
GPU_GLOBAL void k_hd_self_real( real * const x, int const * const sg, int const * const si, int k )
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < k )
    {
        x[sg[j]] = x[si[j]];
    }
}


GPU_GLOBAL void k_hd_self_rvec2( rvec2 * const x, int const * const sg, int const * const si, int k )
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < k )
    {
        x[sg[j]][0] = x[si[j]][0];
        x[sg[j]][1] = x[si[j]][1];
    }
}


GPU_GLOBAL void k_hd_self_pos( reax_atom * const atoms, int const * const sg, int const * const si,
        int const * const sh, int k, real l0, real l1, real l2 )
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < k )
    {
        const int g = sg[j], i = si[j];
        atoms[g].x[0] = atoms[i].x[0];
        atoms[g].x[1] = atoms[i].x[1];
        atoms[g].x[2] = atoms[i].x[2];
        if ( sh[3 * j] != 0 )
        {
            atoms[g].x[0] += sh[3 * j] * l0;
        }
        if ( sh[3 * j + 1] != 0 )
        {
            atoms[g].x[1] += sh[3 * j + 1] * l1;
        }
        if ( sh[3 * j + 2] != 0 )
        {
            atoms[g].x[2] += sh[3 * j + 2] * l2;
        }
    }
}


GPU_GLOBAL void k_hd_pack_rvec( rvec const * const f, rvec * const buf,
        int const * const gidx, int k )
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j < k )
    {
        buf[j][0] = f[gidx[j]][0];
        buf[j][1] = f[gidx[j]][1];
        buf[j][2] = f[gidx[j]][2];
    }
}


/* force collection: native atom ca_atom[i] gets its contributions ca_src[ca_ptr[i]..ca_ptr[i+1])
 * in that order; an entry below the number of received entries is a position in the
 * received segments, others are ghost slots of this rank (own periodic images) */
GPU_GLOBAL void k_hd_coll_rvec( rvec * const f, int const * const ca_atom,
        int const * const ca_ptr, int const * const ca_src, int m, hd_segs sg )
{
    int p, t, c;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < m )
    {
        const int a = ca_atom[i];
        const int ns = sg.off[sg.np];
        real v0 = f[a][0], v1 = f[a][1], v2 = f[a][2];

        for ( t = ca_ptr[i]; t < ca_ptr[i + 1]; ++t )
        {
            c = ca_src[t];
            if ( c < ns )
            {
                p = 0;
                while ( c >= sg.off[p + 1] )
                {
                    ++p;
                }
                real const * const b = ((real const *) sg.src[p]) + 3 * (size_t) (c - sg.off[p]);
                v0 += b[0];
                v1 += b[1];
                v2 += b[2];
            }
            else
            {
                v0 += f[c - ns][0];
                v1 += f[c - ns][1];
                v2 += f[c - ns][2];
            }
        }
        f[a][0] = v0;
        f[a][1] = v1;
        f[a][2] = v2;
    }
}


/* mgpu step 151, PUREMD_HALO_SHM_WAIT=1: the host waits for the flags of the neighbors
 * before it queues the waiting kernel (which then returns at once). A waiting kernel
 * occupies the GPU while it spins: next to kernels of another stream of the same rank
 * (bonded terms next to the charge solver) it takes its share of the device, measured
 * on MI300A as 1 to 3 ms per step for 772,096 atoms on 4 GPUs. A wait on the host
 * leaves the GPU to the other streams, but the kernels after the exchange are then
 * launched only when the neighbors have published: small systems with the queued
 * solver lose 1 to 5% by it, so the default (0) stays the waiting kernel alone.
 * (Waiting on the host only while another stream has work, tried with a stream
 * query, measured the same as waiting on the host always and was not kept.) */
static void hd_host_wait( char const * const base, int const * const pnode, int np,
        size_t rsize, int ch, int seq )
{
    double t0 = -1.0;
    unsigned int spins = 0;
    int p = 0;

    while ( p < np )
    {
        if ( *((volatile int const *) (base + (size_t) pnode[p] * rsize + 64 * ch)) - seq >= 0 )
        {
            ++p;
        }
        else if ( (++spins & 0xFFFFu) == 0 )
        {
            /* a neighbor that never publishes is reported by the waiting kernel */
            if ( t0 < 0.0 )
            {
                t0 = MPI_Wtime( );
            }
            else if ( MPI_Wtime( ) - t0 > 10.0 )
            {
                break;
            }
        }
    }
}


/* shared memory: everything this rank packed before is visible, then the round number */
GPU_GLOBAL void k_hd_post( volatile int * const flag, int v )
{
    if ( blockIdx.x == 0 && threadIdx.x == 0 )
    {
        __threadfence_system( );
        *flag = v;
    }
}


/* shared memory: until every neighbor on the node has published round v */
GPU_GLOBAL void k_hd_wait( hd_flags fl, int v, volatile int * const err )
{
    if ( blockIdx.x == 0 && threadIdx.x == 0 )
    {
        unsigned int spins = 0;
        int p = 0;

        while ( p < fl.np )
        {
            if ( *(fl.f[p]) - v >= 0 )
            {
                ++p;
            }
            else if ( ++spins > HD_SPIN_CAP )
            {
                *err = 1;
                break;
            }
        }
        __threadfence_system( );
    }
}


/* shared memory: vals[0..nv) of this rank -> their sums over all nsz ranks of the node,
 * added in the order of the ranks (the same bits on every rank) */
GPU_GLOBAL void k_hd_reduce( real * const vals, int nv, char * const dbase, size_t rsize,
        int nsz, int me, int seq, volatile int * const err )
{
    if ( blockIdx.x == 0 && threadIdx.x == 0 )
    {
        volatile real * const mine = ((volatile real *) (dbase + (size_t) me * rsize + HD_RED_OFF))
            + (seq & 1) * HD_RED_MAX;
        unsigned int spins = 0;
        int v, r;
        real sum;

        for ( v = 0; v < nv; ++v )
        {
            mine[v] = vals[v];
        }
        __threadfence_system( );
        *((volatile int *) (dbase + (size_t) me * rsize + 64 * HD_NCH)) = seq;

        r = 0;
        while ( r < nsz )
        {
            if ( *((volatile int *) (dbase + (size_t) r * rsize + 64 * HD_NCH)) - seq >= 0 )
            {
                ++r;
            }
            else if ( ++spins > HD_SPIN_CAP )
            {
                *err = 1;
                break;
            }
        }
        __threadfence_system( );

        for ( v = 0; v < nv; ++v )
        {
            sum = 0.0;
            for ( r = 0; r < nsz; ++r )
            {
                sum += ((volatile real *) (dbase + (size_t) r * rsize + HD_RED_OFF))[(seq & 1) * HD_RED_MAX + v];
            }
            vals[v] = sum;
        }
    }
}


/* owner rank, owner's native index and periodic shift (3) of every atom, sent through
 * the staged pattern on the host (5 ints per atom); returns FALSE if the lists do not fit */
static int Halo_Direct_Tags( reax_system const * const system, mpi_datatypes * const mpi_data,
        int * const tag )
{
    int d, k, j, c, dir, src, g, ok, ret, nreq;
    int *sb[2], *rb[2];
    MPI_Request req[4];
    MPI_Comm const comm = mpi_data->comm_mesh3D;

    ok = TRUE;
    for ( j = 0; j < system->N; ++j )
    {
        tag[5 * j] = (j < system->n) ? system->my_rank : -1;
        tag[5 * j + 1] = (j < system->n) ? j : -1;
        tag[5 * j + 2] = 0;
        tag[5 * j + 3] = 0;
        tag[5 * j + 4] = 0;
    }

    for ( d = 0; d < 3; ++d )
    {
        if ( halo_self[2 * d] == TRUE )
        {
            /* as Halo_Self_Fill: ghosts of neighbor 2d+k from egress list 2d+1-k */
            for ( k = 0; k < 2; ++k )
            {
                dir = 2 * d + k;
                src = 2 * d + 1 - k;
                if ( halo_rcnt[dir] != halo_scnt[src] )
                {
                    ok = FALSE;
                    continue;
                }
                for ( j = 0; j < halo_scnt[src]; ++j )
                {
                    g = halo_rstr[dir] + j;
                    for ( c = 0; c < 5; ++c )
                    {
                        tag[5 * g + c] = tag[5 * mpi_data->out_buffers[src].index[j] + c];
                    }
                    tag[5 * g + 2 + d] += system->my_nbrs[dir].prdc[d];
                }
            }
            continue;
        }

        nreq = 0;
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            sb[k] = (int *) malloc( sizeof(int) * 5 * (halo_scnt[dir] + 1) );
            rb[k] = (int *) malloc( sizeof(int) * 5 * (halo_rcnt[dir] + 1) );
            for ( j = 0; j < halo_scnt[dir]; ++j )
            {
                for ( c = 0; c < 5; ++c )
                {
                    sb[k][5 * j + c] = tag[5 * mpi_data->out_buffers[dir].index[j] + c];
                }
            }
            ret = MPI_Irecv( rb[k], 5 * halo_rcnt[dir], MPI_INT, halo_rank[dir],
                    HALO_TAG + 48 + 2 * d + 1 - k, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Isend( sb[k], 5 * halo_scnt[dir], MPI_INT, halo_rank[dir],
                    HALO_TAG + 48 + dir, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            for ( j = 0; j < halo_rcnt[dir]; ++j )
            {
                g = halo_rstr[dir] + j;
                for ( c = 0; c < 5; ++c )
                {
                    tag[5 * g + c] = rb[k][5 * j + c];
                }
                tag[5 * g + 2 + d] += system->my_nbrs[dir].prdc[d];
            }
            free( sb[k] );
            free( rb[k] );
        }
    }

    return ok;
}


/* (re)creates the shared block of the node for cap entries per buffer; returns FALSE
 * if the block cannot be registered with the GPU */
static int Halo_Direct_Shm_Block( int cap )
{
    char *mine;
    MPI_Aint qsz;
    int du;
    size_t total;

    if ( hd_win != MPI_WIN_NULL )
    {
        cudaHostUnregister( hd_base );
        cudaGetLastError( );
        MPI_Win_free( &hd_win );
        hd_win = MPI_WIN_NULL;
    }
    hd_cap = cap;
    hd_bufb = ((sizeof(rvec) * (size_t) cap + HD_PAGE - 1) / HD_PAGE) * HD_PAGE;
    hd_rsize = HD_PAGE + 2 * HD_NCH * hd_bufb;
    total = hd_rsize * hd_nsz;
    MPI_Win_allocate_shared( (hd_nme == 0) ? (MPI_Aint) (total + HD_PAGE) : 0, 1, MPI_INFO_NULL,
            hd_ncomm, &mine, &hd_win );
    MPI_Win_shared_query( hd_win, 0, &qsz, &du, &hd_base );
    hd_base = (char *) (((size_t) hd_base + HD_PAGE - 1) & ~((size_t) HD_PAGE - 1));
    /* first touch by the owner: the pages of a rank on its own NUMA domain */
    memset( hd_base + (size_t) hd_nme * hd_rsize, 0, hd_rsize );
    MPI_Barrier( hd_ncomm );
    memset( hd_seq, 0, sizeof(hd_seq) );
    memset( hd_stream_set, 0, sizeof(hd_stream_set) );
    hd_dbase = NULL;
    if ( cudaHostRegister( hd_base, total, cudaHostRegisterMapped ) != cudaSuccess
            || cudaHostGetDevicePointer( (void **) &hd_dbase, hd_base, 0 ) != cudaSuccess
            || hd_dbase == NULL )
    {
        cudaGetLastError( );
        return FALSE;
    }

    return TRUE;
}


static void Halo_Grow_Ints( int ** const p, size_t * const cap, size_t num )
{
    if ( num > *cap )
    {
        *cap = (size_t) (num * 1.2) + 256;
        free( *p );
        *p = (int *) smalloc( sizeof(int) * *cap, __FILE__, __LINE__ );
    }
}

static void Halo_Direct_First( reax_system const * const system,
        control_params const * const control, int const * const tag )
{
    int g, r, i;
    int *num, *off, *look;
    size_t total;
    const int me = system->my_rank;

    Halo_Grow_Ints( &hd_own, &hd_own_size, 2 * (size_t) system->N + 2 );
    Halo_Grow_Ints( &hd_first, &hd_first_size, (size_t) system->N + 1 );
    num = (int *) scalloc( control->nprocs, sizeof(int), __FILE__, __LINE__ );
    off = (int *) smalloc( sizeof(int) * control->nprocs, __FILE__, __LINE__ );

    for ( g = 0; g < system->N; ++g )
    {
        hd_own[2 * g] = tag[5 * g];
        hd_own[2 * g + 1] = tag[5 * g + 1];
        if ( hd_own[2 * g] != me )
        {
            num[ hd_own[2 * g] ] = MAX( num[ hd_own[2 * g] ], hd_own[2 * g + 1] + 1 );
        }
    }
    total = 0;
    for ( r = 0; r < control->nprocs; ++r )
    {
        off[r] = (int) total;
        total += num[r];
    }
    look = (int *) smalloc( sizeof(int) * (total + 1), __FILE__, __LINE__ );
    for ( i = 0; i < (int) total; ++i )
    {
        look[i] = -1;
    }
    for ( g = 0; g < system->N; ++g )
    {
        r = hd_own[2 * g];
        if ( r == me )
        {
            hd_first[g] = hd_own[2 * g + 1];
        }
        else
        {
            i = off[r] + hd_own[2 * g + 1];
            if ( look[i] < 0 )
            {
                look[i] = g;
            }
            hd_first[g] = look[i];
        }
    }

    Halo_Grow_Device( (void **) &gpu_halo_first, &gpu_halo_first_size, sizeof(int) * (system->N + 1) );
    cudaMemcpy( gpu_halo_first, hd_first, sizeof(int) * system->N, cudaMemcpyHostToDevice );
    cudaCheckError( );
    gpu_halo_first_ok = TRUE;

    sfree( num, __FILE__, __LINE__ );
    sfree( off, __FILE__, __LINE__ );
    sfree( look, __FILE__, __LINE__ );
}

/* direct lists of the current ghost region (called at the end of GPU_Halo_Setup by
 * every rank; local_ok: this rank's staged lists are consistent) */
static void Halo_Direct_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data, int local_ok )
{
    static int printed = FALSE;
    int i, j, p, r, g, ok, gok, ret, nreq, np, nall, S, R, need, gneed, me;
    int *tag, *creq, *csnd, *fill, *hs, *hg, *hsh, *hself, *allp;
    int *ctl;
    MPI_Request *req;
    MPI_Comm const comm = mpi_data->comm_mesh3D;
    char const *e;

    halo_direct_ok = FALSE;
    hd_chain_ok = FALSE;
    gpu_halo_first_ok = FALSE;
    hs_ok = FALSE;
    if ( halo_direct < 0 )
    {
        e = getenv( "PUREMD_HALO_DIRECT" );
        halo_direct = (e != NULL) ? atoi( e ) : 0;
        if ( halo_direct < 0 || halo_direct > 2 )
        {
            halo_direct = 1;
        }
        e = getenv( "PUREMD_HALO_SHM" );
        halo_direct_shm = (halo_direct != 0 && e != NULL && atoi( e ) != 0) ? 1 : 0;
        e = getenv( "PUREMD_HALO_SHM_WAIT" );
        hd_host_wait_mode = (halo_direct_shm != 0 && e != NULL && atoi( e ) == 1) ? 1 : 0;
        if ( hd_host_wait_mode == 1 && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] exchange through shared memory: the host waits for the neighbors (PUREMD_HALO_SHM_WAIT=1)\n" );
        }
    }
    {
        /* read here, not above: with PUREMD_MGPU_AUTO the block above is skipped */
        static int coll_read = FALSE;

        if ( coll_read == FALSE )
        {
            e = getenv( "PUREMD_HALO_DIRECT_COLL" );
            halo_direct_coll = (e == NULL || atoi( e ) != 0) ? 1 : 0;
            coll_read = TRUE;
        }
    }
    if ( halo_direct == 0 )
    {
        return;
    }

    /* kernels queued by earlier exchanges may still read the lists replaced below */
    cudaDeviceSynchronize( );
    cudaCheckError( );

    me = system->my_rank;
    ok = local_ok;
    tag = (int *) malloc( sizeof(int) * 5 * (system->N + 1) );
    creq = (int *) calloc( control->nprocs, sizeof(int) );
    csnd = (int *) calloc( control->nprocs, sizeof(int) );
    fill = (int *) calloc( control->nprocs, sizeof(int) );
    allp = (int *) malloc( sizeof(int) * control->nprocs );

    /* every exchange below is done by all ranks whatever they find, so that no rank waits
     * for a message; the verdict is taken together at the end */
    if ( Halo_Direct_Tags( system, mpi_data, tag ) == FALSE )
    {
        ok = FALSE;
    }
    hd_nself = 0;
    for ( g = system->n; g < system->N; ++g )
    {
        r = tag[5 * g];
        if ( r < 0 || r >= control->nprocs || tag[5 * g + 1] < 0 )
        {
            ok = FALSE;
            tag[5 * g] = me;
            tag[5 * g + 1] = 0;
            r = me;
        }
        if ( r == me )
        {
            ++hd_nself;
        }
        else
        {
            ++creq[r];
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm );
    MPI_Alltoall( creq, 1, MPI_INT, csnd, 1, MPI_INT, comm );

    /* neighbor ranks: those on this node first when they are served through shared memory */
    nall = 0;
    for ( j = 0; j < 2; ++j )
    {
        for ( r = 0; r < control->nprocs; ++r )
        {
            if ( r != me && (creq[r] > 0 || csnd[r] > 0) )
            {
                i = (halo_direct_shm == 1 && halo_node_of != NULL
                        && halo_node_of[r] == halo_node_of[me]) ? 0 : 1;
                if ( i == j )
                {
                    allp[nall++] = r;
                }
            }
        }
        if ( j == 0 )
        {
            hd_nshm = nall;
        }
    }
    np = nall;

    /* my requests to the owners (their native indices, in the order of my ghost slots), and
     * theirs to me: the entries I pack for them */
    S = 0;
    R = 0;
    for ( p = 0; p < np; ++p )
    {
        S += csnd[allp[p]];
        R += creq[allp[p]];
    }
    hs = (int *) malloc( sizeof(int) * (S + 1) );
    hg = (int *) malloc( sizeof(int) * (R + 1) );
    hsh = (int *) malloc( sizeof(int) * 3 * (R + 1) );
    hself = (int *) malloc( sizeof(int) * 5 * (hd_nself + 1) );
    {
        int * const hreq = (int *) malloc( sizeof(int) * (R + 1) );
        int * const so = (int *) malloc( sizeof(int) * (np + 1) );
        int * const ro = (int *) malloc( sizeof(int) * (np + 1) );
        int ns = 0;

        so[0] = 0;
        ro[0] = 0;
        for ( p = 0; p < np; ++p )
        {
            so[p + 1] = so[p] + csnd[allp[p]];
            ro[p + 1] = ro[p] + creq[allp[p]];
            fill[allp[p]] = ro[p];
        }
        for ( g = system->n; g < system->N; ++g )
        {
            r = tag[5 * g];
            if ( r == me )
            {
                hself[ns] = g;
                hself[hd_nself + ns] = tag[5 * g + 1];
                hself[2 * hd_nself + 3 * ns] = tag[5 * g + 2];
                hself[2 * hd_nself + 3 * ns + 1] = tag[5 * g + 3];
                hself[2 * hd_nself + 3 * ns + 2] = tag[5 * g + 4];
                ++ns;
            }
            else
            {
                j = fill[r]++;
                hg[j] = g;
                hreq[j] = tag[5 * g + 1];
                hsh[3 * j] = tag[5 * g + 2];
                hsh[3 * j + 1] = tag[5 * g + 3];
                hsh[3 * j + 2] = tag[5 * g + 4];
            }
        }
        req = (MPI_Request *) malloc( sizeof(MPI_Request) * (2 * np + 1) );
        nreq = 0;
        for ( p = 0; p < np; ++p )
        {
            ret = MPI_Irecv( hs + so[p], so[p + 1] - so[p], MPI_INT, allp[p], HALO_TAG + 60,
                    comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( p = 0; p < np; ++p )
        {
            ret = MPI_Isend( hreq + ro[p], ro[p + 1] - ro[p], MPI_INT, allp[p], HALO_TAG + 60,
                    comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        free( req );
        free( hreq );

        if ( np > HD_MAXP )
        {
            ok = FALSE;
        }
        hd_np = (np > HD_MAXP) ? 0 : np;
        if ( hd_nshm > hd_np )
        {
            hd_nshm = hd_np;
        }
        hd_nhost = 0;
        for ( p = 0; p < hd_np; ++p )
        {
            hd_rank[p] = allp[p];
            hd_soff[p] = so[p];
            hd_roff[p] = ro[p];
            /* transport as for the staged exchange: 0 host buffers, 1 device buffers on
             * the node, 2 device buffers everywhere */
            hd_tr[p] = (p < hd_nshm) ? HD_TR_SHM
                : ((halo_cuda_aware == 2 || (halo_cuda_aware >= 1 && halo_node_of != NULL
                                && halo_node_of[allp[p]] == halo_node_of[me])) ? HD_TR_DEV : HD_TR_HOST);
            if ( hd_tr[p] == HD_TR_HOST )
            {
                ++hd_nhost;
            }
        }
        hd_soff[hd_np] = so[hd_np];
        hd_roff[hd_np] = ro[hd_np];
        free( so );
        free( ro );
    }
    for ( j = 0; j < S && np <= HD_MAXP; ++j )
    {
        if ( hs[j] < 0 || hs[j] >= system->n )
        {
            ok = FALSE;
            hs[j] = 0;
        }
    }

    /* shared memory of the node: all ranks of the node take part */
    if ( halo_direct_shm == 1 )
    {
        if ( hd_ncomm == MPI_COMM_NULL )
        {
            MPI_Comm_split_type( comm, MPI_COMM_TYPE_SHARED, me, MPI_INFO_NULL, &hd_ncomm );
            MPI_Comm_rank( hd_ncomm, &hd_nme );
            MPI_Comm_size( hd_ncomm, &hd_nsz );
        }
        /* every kernel that reads or writes the block has finished on every rank */
        MPI_Barrier( hd_ncomm );
        need = (hd_soff[hd_nshm] > hd_roff[hd_nshm]) ? hd_soff[hd_nshm] : hd_roff[hd_nshm];
        MPI_Allreduce( &need, &gneed, 1, MPI_INT, MPI_MAX, hd_ncomm );
        if ( hd_win == MPI_WIN_NULL || gneed > hd_cap )
        {
            hd_block_ok = Halo_Direct_Shm_Block( (int) (gneed * 1.25) + 1024 );
        }
        MPI_Allreduce( MPI_IN_PLACE, hd_seq, HD_NFL, MPI_INT, MPI_MAX, hd_ncomm );
        gok = hd_block_ok;
        MPI_Allreduce( MPI_IN_PLACE, &gok, 1, MPI_INT, MPI_MIN, hd_ncomm );
        if ( gok == TRUE )
        {
            MPI_Group gc, gn;

            /* where my segment for each neighbor starts, for the neighbors to read */
            ctl = (int *) (hd_base + (size_t) hd_nme * hd_rsize + HD_TAB_OFF);
            ctl[0] = hd_nshm;
            for ( p = 0; p < hd_nshm; ++p )
            {
                ctl[1 + 4 * p] = hd_rank[p];
                ctl[2 + 4 * p] = hd_soff[p];
                ctl[3 + 4 * p] = hd_soff[p + 1] - hd_soff[p];
                ctl[4 + 4 * p] = hd_roff[p];
            }
            MPI_Barrier( hd_ncomm );
            MPI_Comm_group( comm, &gc );
            MPI_Comm_group( hd_ncomm, &gn );
            for ( p = 0; p < hd_nshm; ++p )
            {
                MPI_Group_translate_ranks( gc, 1, &hd_rank[p], gn, &hd_pnode[p] );
                hd_poff[p] = -1;
                hd_pcoff[p] = -1;
                if ( hd_pnode[p] != MPI_UNDEFINED )
                {
                    /* the neighbor's segment for me (Dist) and with my atoms' forces (Coll) */
                    ctl = (int *) (hd_base + (size_t) hd_pnode[p] * hd_rsize + HD_TAB_OFF);
                    for ( j = 0; j < ctl[0] && j < HD_MAXP; ++j )
                    {
                        if ( ctl[1 + 4 * j] == me && ctl[3 + 4 * j] == hd_roff[p + 1] - hd_roff[p] )
                        {
                            hd_poff[p] = ctl[2 + 4 * j];
                            hd_pcoff[p] = ctl[4 + 4 * j];
                        }
                    }
                }
                if ( hd_poff[p] < 0 )
                {
                    gok = FALSE;
                }
            }
            MPI_Group_free( &gc );
            MPI_Group_free( &gn );
        }
        if ( gok == FALSE )
        {
            ok = FALSE;
        }
    }

    /* force collection: the contributions of every native atom, received entries in the
     * order of the neighbor ranks first, then this rank's own periodic images */
    {
        int * const cnt = (int *) calloc( system->n + 1, sizeof(int) );
        int * const slot = (int *) malloc( sizeof(int) * (system->n + 1) );
        int *ca, *cp, *cs, m;

        for ( j = 0; j < hd_nself; ++j )
        {
            if ( hself[hd_nself + j] < 0 || hself[hd_nself + j] >= system->n )
            {
                ok = FALSE;
                hself[hd_nself + j] = 0;
            }
        }
        for ( j = 0; j < S && np <= HD_MAXP; ++j )
        {
            ++cnt[hs[j]];
        }
        for ( j = 0; j < hd_nself; ++j )
        {
            ++cnt[hself[hd_nself + j]];
        }
        m = 0;
        for ( i = 0; i < system->n; ++i )
        {
            if ( cnt[i] > 0 )
            {
                ++m;
            }
        }
        ca = (int *) malloc( sizeof(int) * (m + 1) );
        cp = (int *) malloc( sizeof(int) * (m + 2) );
        cs = (int *) malloc( sizeof(int) * (S + hd_nself + 1) );
        m = 0;
        cp[0] = 0;
        for ( i = 0; i < system->n; ++i )
        {
            if ( cnt[i] > 0 )
            {
                ca[m] = i;
                slot[i] = cp[m];
                cp[m + 1] = cp[m] + cnt[i];
                ++m;
            }
        }
        for ( j = 0; j < S && np <= HD_MAXP; ++j )
        {
            cs[slot[hs[j]]++] = j;
        }
        for ( j = 0; j < hd_nself; ++j )
        {
            cs[slot[hself[hd_nself + j]]++] = ((np <= HD_MAXP) ? S : 0) + hself[j];
        }
        hd_cm = m;
        Halo_Grow_Device( &hd_ca_atom, &hd_ca_atom_size, sizeof(int) * (m + 1) );
        Halo_Grow_Device( &hd_ca_ptr, &hd_ca_ptr_size, sizeof(int) * (m + 2) );
        Halo_Grow_Device( &hd_ca_src, &hd_ca_src_size, sizeof(int) * (S + hd_nself + 1) );
        cudaMemcpy( hd_ca_atom, ca, sizeof(int) * m, cudaMemcpyHostToDevice );
        cudaMemcpy( hd_ca_ptr, cp, sizeof(int) * (m + 1), cudaMemcpyHostToDevice );
        cudaMemcpy( hd_ca_src, cs, sizeof(int) * cp[m], cudaMemcpyHostToDevice );
        cudaCheckError( );
        free( cnt );
        free( slot );
        free( ca );
        free( cp );
        free( cs );
    }

    Halo_Grow_Device( &hd_sidx, &hd_sidx_size, sizeof(int) * (S + 1) );
    Halo_Grow_Device( &hd_gidx, &hd_gidx_size, sizeof(int) * (R + 1) );
    Halo_Grow_Device( &hd_gsh, &hd_gsh_size, sizeof(int) * 3 * (R + 1) );
    Halo_Grow_Device( &hd_self_g, &hd_self_g_size, sizeof(int) * (hd_nself + 1) );
    Halo_Grow_Device( &hd_self_i, &hd_self_i_size, sizeof(int) * (hd_nself + 1) );
    Halo_Grow_Device( &hd_self_sh, &hd_self_sh_size, sizeof(int) * 3 * (hd_nself + 1) );
    cudaMemcpy( hd_sidx, hs, sizeof(int) * S, cudaMemcpyHostToDevice );
    cudaMemcpy( hd_gidx, hg, sizeof(int) * R, cudaMemcpyHostToDevice );
    cudaMemcpy( hd_gsh, hsh, sizeof(int) * 3 * R, cudaMemcpyHostToDevice );
    cudaMemcpy( hd_self_g, hself, sizeof(int) * hd_nself, cudaMemcpyHostToDevice );
    cudaMemcpy( hd_self_i, hself + hd_nself, sizeof(int) * hd_nself, cudaMemcpyHostToDevice );
    cudaMemcpy( hd_self_sh, hself + 2 * hd_nself, sizeof(int) * 3 * hd_nself, cudaMemcpyHostToDevice );
    cudaCheckError( );

    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm );
    halo_direct_ok = ok;
    if ( ok == TRUE && control->charge_method == ACKS2_CM )
    {
        Halo_Direct_First( system, control, tag );
    }
    /* all ranks of the job on this node: exchanges and reductions without the host */
    hd_chain_ok = (ok == TRUE && halo_direct_shm == 1 && hd_nsz == control->nprocs) ? TRUE : FALSE;
    if ( printed == FALSE && me == MASTER_NODE )
    {
        fprintf( stderr, "[INFO] direct halo exchange: %s (rank 0: %d neighbor rank(s), %d of them through shared memory, %d with host buffers)\n",
                (ok == TRUE) ? "on" : "NOT possible, staged exchange used", hd_np, hd_nshm, hd_nhost );
        printed = TRUE;
    }

    free( tag );
    free( creq );
    free( csnd );
    free( fill );
    free( allp );
    free( hs );
    free( hg );
    free( hsh );
    free( hself );
}


static void Halo_Direct_Dist( reax_system const * const system, MPI_Comm comm, int kind,
        hd_lists const * const l, int cls, void * const x, cudaStream_t s, int block_size,
        size_t es )
{
    const int S = l->soff[hd_np], R = l->roff[hd_np];
    const int S0 = l->soff[hd_nshm], R0 = l->roff[hd_nshm];
    const int ch = (kind == HALO_KIND_POS) ? 1 : 0;
    int p, k, seq, ring, nreq, ret;
    char *me_ctl;
    hd_segs sg;
    hd_flags fl;
    MPI_Request req[2 * HD_MAXP];
    real const * const L = system->big_box.box_norms;

    seq = 0;
    ring = 0;

    /* the exchanges of a channel are ordered by their stream (rounds through shared
     * memory are numbered in the order of their kernels, and the buffers of the MPI
     * transport are reused): one stream at a time */
    if ( hd_stream_set[ch] == TRUE && hd_stream[ch] != s )
    {
        cudaStreamSynchronize( hd_stream[ch] );
    }
    hd_stream[ch] = s;
    hd_stream_set[ch] = TRUE;

    if ( hd_nself > 0 && kind != HALO_KIND_SUMS )
    {
        k = (hd_nself + block_size - 1) / block_size;
        if ( kind == HALO_KIND_REAL )
        {
            k_hd_self_real <<< k, block_size, 0, s >>>
                ( (real *) x, (int *) hd_self_g, (int *) hd_self_i, hd_nself );
        }
        else if ( kind == HALO_KIND_RVEC2 )
        {
            k_hd_self_rvec2 <<< k, block_size, 0, s >>>
                ( (rvec2 *) x, (int *) hd_self_g, (int *) hd_self_i, hd_nself );
        }
        else
        {
            k_hd_self_pos <<< k, block_size, 0, s >>>
                ( (reax_atom *) x, (int *) hd_self_g, (int *) hd_self_i, (int *) hd_self_sh,
                  hd_nself, L[0], L[1], L[2] );
        }
        cudaCheckError( );
    }

    if ( hd_nshm > 0 )
    {
        me_ctl = hd_base + (size_t) hd_nme * hd_rsize;
        if ( *((volatile int *) (me_ctl + HD_ERR_OFF)) != 0 )
        {
            fprintf( stderr, "[ERROR] p%d: direct halo exchange through shared memory: a neighbor never published its round\n",
                    system->my_rank );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }
        seq = ++hd_seq[ch];
        ring = seq & 1;
        me_ctl = hd_dbase + (size_t) hd_nme * hd_rsize;
        if ( S0 > 0 )
        {
            char * const sb = me_ctl + HD_PAGE + (size_t) (2 * ch + ring) * hd_bufb;

            k = (S0 + block_size - 1) / block_size;
            if ( kind == HALO_KIND_REAL || kind == HALO_KIND_SUMS )
            {
                k_halo_pack_real <<< k, block_size, 0, s >>>
                    ( (real *) x, (real *) sb, l->sidx, S0 );
            }
            else if ( kind == HALO_KIND_RVEC2 )
            {
                k_halo_pack_rvec2 <<< k, block_size, 0, s >>>
                    ( (rvec2 *) x, (rvec2 *) sb, l->sidx, S0 );
            }
            else
            {
                k_halo_pack_pos <<< k, block_size, 0, s >>>
                    ( (reax_atom *) x, (rvec *) sb, l->sidx, S0 );
            }
        }
        k_hd_post <<< 1, 32, 0, s >>> ( (volatile int *) (me_ctl + 64 * ch), seq );
        cudaCheckError( );
    }

    if ( hd_np > hd_nshm )
    {
        if ( es * (S - S0 + 1) > hd_dsbuf_size_c[ch] || es * (R - R0 + 1) > hd_drbuf_size_c[ch] )
        {
            /* kernels of this channel may still read the buffers that are replaced */
            cudaStreamSynchronize( s );
        }
        Halo_Grow_Device( &hd_dsbuf_c[ch], &hd_dsbuf_size_c[ch], es * (S - S0 + 1) );
        Halo_Grow_Device( &hd_drbuf_c[ch], &hd_drbuf_size_c[ch], es * (R - R0 + 1) );
        if ( S - S0 > 0 )
        {
            k = (S - S0 + block_size - 1) / block_size;
            if ( kind == HALO_KIND_REAL || kind == HALO_KIND_SUMS )
            {
                k_halo_pack_real <<< k, block_size, 0, s >>>
                    ( (real *) x, (real *) hd_dsbuf_c[ch], l->sidx + S0, S - S0 );
            }
            else if ( kind == HALO_KIND_RVEC2 )
            {
                k_halo_pack_rvec2 <<< k, block_size, 0, s >>>
                    ( (rvec2 *) x, (rvec2 *) hd_dsbuf_c[ch], l->sidx + S0, S - S0 );
            }
            else
            {
                k_halo_pack_pos <<< k, block_size, 0, s >>>
                    ( (reax_atom *) x, (rvec *) hd_dsbuf_c[ch], l->sidx + S0, S - S0 );
            }
        }
        if ( hd_nhost > 0 )
        {
            Halo_Grow_Host( &hd_hsbuf_c[ch], &hd_hsbuf_size_c[ch], es * (S - S0 + 1) );
            Halo_Grow_Host( &hd_hrbuf_c[ch], &hd_hrbuf_size_c[ch], es * (R - R0 + 1) );
            for ( p = hd_nshm; p < hd_np; ++p )
            {
                if ( hd_tr[p] == HD_TR_HOST && l->soff[p + 1] > l->soff[p] )
                {
                    cudaMemcpyAsync( (char *) hd_hsbuf_c[ch] + es * (l->soff[p] - S0),
                            (char *) hd_dsbuf_c[ch] + es * (l->soff[p] - S0),
                            es * (l->soff[p + 1] - l->soff[p]), cudaMemcpyDeviceToHost, s );
                }
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        nreq = 0;
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Irecv( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hrbuf_c[ch] : (char *) hd_drbuf_c[ch])
                    + es * (l->roff[p] - R0), (int) (es * (l->roff[p + 1] - l->roff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 40, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Isend( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hsbuf_c[ch] : (char *) hd_dsbuf_c[ch])
                    + es * (l->soff[p] - S0), (int) (es * (l->soff[p + 1] - l->soff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 40, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( p = hd_nshm; p < hd_np; ++p )
        {
            if ( hd_tr[p] == HD_TR_HOST && l->roff[p + 1] > l->roff[p] )
            {
                cudaMemcpyAsync( (char *) hd_drbuf_c[ch] + es * (l->roff[p] - R0),
                        (char *) hd_hrbuf_c[ch] + es * (l->roff[p] - R0),
                        es * (l->roff[p + 1] - l->roff[p]), cudaMemcpyHostToDevice, s );
            }
        }
    }

    if ( hd_nshm > 0 )
    {
        fl.np = hd_nshm;
        for ( p = 0; p < hd_nshm; ++p )
        {
            fl.f[p] = (volatile int *) (hd_dbase + (size_t) hd_pnode[p] * hd_rsize + 64 * ch);
        }
        if ( hd_host_wait_mode == 1 )
        {
            hd_host_wait( hd_base, hd_pnode, hd_nshm, hd_rsize, ch, seq );
        }
        k_hd_wait <<< 1, 32, 0, s >>>
            ( fl, seq, (volatile int *) (hd_dbase + (size_t) hd_nme * hd_rsize + HD_ERR_OFF) );
        cudaCheckError( );
    }

    if ( R > 0 )
    {
        sg.np = hd_np;
        for ( p = 0; p < hd_np; ++p )
        {
            sg.off[p] = l->roff[p];
            sg.src[p] = (p < hd_nshm)
                ? hd_dbase + (size_t) hd_pnode[p] * hd_rsize + HD_PAGE
                    + (size_t) (2 * ch + ring) * hd_bufb + es * l->poff[p]
                : (char *) hd_drbuf_c[ch] + es * (l->roff[p] - R0);
        }
        sg.off[hd_np] = R;
        k = (R + block_size - 1) / block_size;
        if ( kind == HALO_KIND_SUMS )
        {
            if ( hs_num[cls] > 0 )
            {
                k = (hs_num[cls] + block_size - 1) / block_size;
                k_hd_sums <<< k, block_size, 0, s >>>
                    ( (real *) x, (int *) hs_row[cls], (int *) hs_ptr[cls], (int *) hs_src[cls],
                      hs_num[cls], sg );
            }
        }
        else if ( kind == HALO_KIND_REAL )
        {
            k_hd_unpack_real <<< k, block_size, 0, s >>> ( (real *) x, (int *) hd_gidx, sg );
        }
        else if ( kind == HALO_KIND_RVEC2 )
        {
            k_hd_unpack_rvec2 <<< k, block_size, 0, s >>> ( (rvec2 *) x, (int *) hd_gidx, sg );
        }
        else
        {
            k_hd_unpack_pos <<< k, block_size, 0, s >>>
                ( (reax_atom *) x, (int *) hd_gidx, (int *) hd_gsh, sg, L[0], L[1], L[2] );
        }
        cudaCheckError( );
    }
}


/* one direct round the other way: the forces on the ghost atoms to their owners */
static void Halo_Direct_Coll_Forces( reax_system const * const system, MPI_Comm comm,
        rvec * const f, cudaStream_t s, int block_size )
{
    const int S = hd_soff[hd_np], R = hd_roff[hd_np];
    const int S0 = hd_soff[hd_nshm], R0 = hd_roff[hd_nshm];
    const int ch = 2;
    const size_t es = sizeof(rvec);
    int p, k, seq, ring, nreq, ret;
    char *me_ctl;
    hd_segs sg;
    hd_flags fl;
    MPI_Request req[2 * HD_MAXP];

    seq = 0;
    ring = 0;

    if ( hd_stream_set[ch] == TRUE && hd_stream[ch] != s )
    {
        cudaStreamSynchronize( hd_stream[ch] );
    }
    hd_stream[ch] = s;
    hd_stream_set[ch] = TRUE;

    if ( hd_nshm > 0 )
    {
        me_ctl = hd_base + (size_t) hd_nme * hd_rsize;
        if ( *((volatile int *) (me_ctl + HD_ERR_OFF)) != 0 )
        {
            fprintf( stderr, "[ERROR] p%d: direct halo exchange through shared memory: a neighbor never published its round\n",
                    system->my_rank );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }
        seq = ++hd_seq[ch];
        ring = seq & 1;
        me_ctl = hd_dbase + (size_t) hd_nme * hd_rsize;
        if ( R0 > 0 )
        {
            k = (R0 + block_size - 1) / block_size;
            k_hd_pack_rvec <<< k, block_size, 0, s >>>
                ( f, (rvec *) (me_ctl + HD_PAGE + (size_t) (2 * ch + ring) * hd_bufb),
                  (int *) hd_gidx, R0 );
        }
        k_hd_post <<< 1, 32, 0, s >>> ( (volatile int *) (me_ctl + 64 * ch), seq );
        cudaCheckError( );
    }

    if ( hd_np > hd_nshm )
    {
        if ( es * (R - R0 + 1) > hd_dsbuf_size_c[ch] || es * (S - S0 + 1) > hd_drbuf_size_c[ch] )
        {
            cudaStreamSynchronize( s );
        }
        Halo_Grow_Device( &hd_dsbuf_c[ch], &hd_dsbuf_size_c[ch], es * (R - R0 + 1) );
        Halo_Grow_Device( &hd_drbuf_c[ch], &hd_drbuf_size_c[ch], es * (S - S0 + 1) );
        if ( R - R0 > 0 )
        {
            k = (R - R0 + block_size - 1) / block_size;
            k_hd_pack_rvec <<< k, block_size, 0, s >>>
                ( f, (rvec *) hd_dsbuf_c[ch], ((int *) hd_gidx) + R0, R - R0 );
        }
        if ( hd_nhost > 0 )
        {
            Halo_Grow_Host( &hd_hsbuf_c[ch], &hd_hsbuf_size_c[ch], es * (R - R0 + 1) );
            Halo_Grow_Host( &hd_hrbuf_c[ch], &hd_hrbuf_size_c[ch], es * (S - S0 + 1) );
            for ( p = hd_nshm; p < hd_np; ++p )
            {
                if ( hd_tr[p] == HD_TR_HOST && hd_roff[p + 1] > hd_roff[p] )
                {
                    cudaMemcpyAsync( (char *) hd_hsbuf_c[ch] + es * (hd_roff[p] - R0),
                            (char *) hd_dsbuf_c[ch] + es * (hd_roff[p] - R0),
                            es * (hd_roff[p + 1] - hd_roff[p]), cudaMemcpyDeviceToHost, s );
                }
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        nreq = 0;
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Irecv( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hrbuf_c[ch] : (char *) hd_drbuf_c[ch])
                    + es * (hd_soff[p] - S0), (int) (es * (hd_soff[p + 1] - hd_soff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 41, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Isend( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hsbuf_c[ch] : (char *) hd_dsbuf_c[ch])
                    + es * (hd_roff[p] - R0), (int) (es * (hd_roff[p + 1] - hd_roff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 41, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( p = hd_nshm; p < hd_np; ++p )
        {
            if ( hd_tr[p] == HD_TR_HOST && hd_soff[p + 1] > hd_soff[p] )
            {
                cudaMemcpyAsync( (char *) hd_drbuf_c[ch] + es * (hd_soff[p] - S0),
                        (char *) hd_hrbuf_c[ch] + es * (hd_soff[p] - S0),
                        es * (hd_soff[p + 1] - hd_soff[p]), cudaMemcpyHostToDevice, s );
            }
        }
    }

    if ( hd_nshm > 0 )
    {
        fl.np = hd_nshm;
        for ( p = 0; p < hd_nshm; ++p )
        {
            fl.f[p] = (volatile int *) (hd_dbase + (size_t) hd_pnode[p] * hd_rsize + 64 * ch);
        }
        if ( hd_host_wait_mode == 1 )
        {
            hd_host_wait( hd_base, hd_pnode, hd_nshm, hd_rsize, ch, seq );
        }
        k_hd_wait <<< 1, 32, 0, s >>>
            ( fl, seq, (volatile int *) (hd_dbase + (size_t) hd_nme * hd_rsize + HD_ERR_OFF) );
        cudaCheckError( );
    }

    if ( hd_cm > 0 )
    {
        sg.np = hd_np;
        for ( p = 0; p < hd_np; ++p )
        {
            sg.off[p] = hd_soff[p];
            sg.src[p] = (p < hd_nshm)
                ? hd_dbase + (size_t) hd_pnode[p] * hd_rsize + HD_PAGE
                    + (size_t) (2 * ch + ring) * hd_bufb + es * hd_pcoff[p]
                : (char *) hd_drbuf_c[ch] + es * (hd_soff[p] - S0);
        }
        sg.off[hd_np] = S;
        k = (hd_cm + block_size - 1) / block_size;
        k_hd_coll_rvec <<< k, block_size, 0, s >>>
            ( f, (int *) hd_ca_atom, (int *) hd_ca_ptr, (int *) hd_ca_src, hd_cm, sg );
        cudaCheckError( );
    }
}


/* number of ghost region setups so far (the same on every rank) */
extern "C" int GPU_Halo_Setup_Epoch( void )
{
    return halo_setup_epoch;
}


/* TRUE if all ranks of the job are on this node and exchange through shared memory:
 * GPU_Halo_Dist then only queues kernels, and GPU_Halo_Shm_Reduce may be used */
extern "C" int GPU_Halo_Shm_Chain_Ok( void )
{
    return (gpu_halo_ok == TRUE && halo_direct_ok == TRUE) ? hd_chain_ok : FALSE;
}


/* TRUE if a kernel gave up waiting for another rank (the data after it is not valid) */
extern "C" int GPU_Halo_Shm_Error( void )
{
    return (hd_base != NULL
            && *((volatile int *) (hd_base + (size_t) hd_nme * hd_rsize + HD_ERR_OFF)) != 0) ? TRUE : FALSE;
}


/* queues the reduction of vals[0..nv) (device memory of this rank, nv <= HD_RED_MAX) over
 * all ranks: afterwards vals holds the sums, the same bits on every rank. All ranks
 * have to queue the same reductions in the same order (GPU_Halo_Shm_Chain_Ok). */
extern "C" void GPU_Halo_Shm_Reduce( real * const vals, int nv, cudaStream_t s )
{
    const int ch = HD_NCH;
    int seq;

    if ( hd_chain_ok == FALSE || nv > HD_RED_MAX || GPU_Halo_Shm_Error( ) == TRUE )
    {
        fprintf( stderr, "[ERROR] reduction through shared memory: %s\n",
                (hd_chain_ok == FALSE) ? "not set up" : ((nv > HD_RED_MAX) ? "too many values"
                    : "a rank never published its round") );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }
    if ( hd_stream_set[ch] == TRUE && hd_stream[ch] != s )
    {
        cudaStreamSynchronize( hd_stream[ch] );
    }
    hd_stream[ch] = s;
    hd_stream_set[ch] = TRUE;
    seq = ++hd_seq[ch];
    k_hd_reduce <<< 1, 32, 0, s >>>
        ( vals, nv, hd_dbase, hd_rsize, hd_nsz, hd_nme, seq,
          (volatile int *) (hd_dbase + (size_t) hd_nme * hd_rsize + HD_ERR_OFF) );
    cudaCheckError( );
}


/* Dist (and the position update of Comm_Atoms for kind HALO_KIND_POS), one
 * dimension after the other */
static void Halo_Dist_Staged( reax_system const * const system, mpi_datatypes * const mpi_data,
        int kind, void * const x, cudaStream_t s, int block_size )
{
    int d, k, dir, ret, nreq, blocks;
    size_t es;
    real dx[2];
    char *xb;
    MPI_Request req[4];
    MPI_Comm const comm = mpi_data->comm_mesh3D;

    es = (kind == HALO_KIND_REAL) ? sizeof(real)
        : ((kind == HALO_KIND_RVEC2) ? sizeof(rvec2) : sizeof(rvec));
    xb = (char *) x;

    for ( d = 0; d < 3; ++d )
    {
        for ( k = 0; k < 2; ++k )
        {
            dx[k] = system->my_nbrs[2 * d + k].prdc[d] * system->big_box.box_norms[d];
        }

        if ( halo_self[2 * d] == TRUE )
        {
            /* self branch of Dist: ghosts of nbr1 from egress list 2d+1, then
             * ghosts of nbr2 from egress list 2d */
            Halo_Self_Fill( kind, x, 2 * d, 2 * d + 1, d, dx[0], s, block_size );
            Halo_Self_Fill( kind, x, 2 * d + 1, 2 * d, d, dx[1], s, block_size );
            continue;
        }

        if ( halo_ca_dim[d] == 1 )
        {
            Halo_Dist_Dim_Batched( comm, kind, x, d, dx, s, block_size, es );
            continue;
        }

        Halo_Pack( kind, x, 2 * d, s, block_size );
        Halo_Pack( kind, x, 2 * d + 1, s, block_size );

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            if ( halo_ca_dim[d] == 0 )
            {
                Halo_Grow_Host( &halo_hsbuf[dir], &halo_hsbuf_size[dir], es * (halo_scnt[dir] + 1) );
                Halo_Grow_Host( &halo_hrbuf[dir], &halo_hrbuf_size[dir], es * (halo_rcnt[dir] + 1) );
                if ( halo_scnt[dir] > 0 )
                {
                    cudaMemcpyAsync( halo_hsbuf[dir], halo_dsbuf[dir], es * halo_scnt[dir],
                            cudaMemcpyDeviceToHost, s );
                }
            }
            if ( kind == HALO_KIND_POS )
            {
                Halo_Grow_Device( &halo_drbuf[dir], &halo_drbuf_size[dir], es * (halo_rcnt[dir] + 1) );
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        /* nbr1 sends its egress list 2d+1 (tag 2d+1) to us, nbr2 its list 2d (tag 2d) */
        nreq = 0;
        for ( k = 0; k < 2; ++k )
        {
            void *rb;

            dir = 2 * d + k;
            if ( halo_ca_dim[d] == 0 )
            {
                rb = halo_hrbuf[dir];
            }
            else if ( kind == HALO_KIND_POS )
            {
                rb = halo_drbuf[dir];
            }
            else
            {
                rb = xb + es * halo_rstr[dir];
            }
            ret = MPI_Irecv( rb, (int) (es * halo_rcnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + 2 * d + 1 - k, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Isend( (halo_ca_dim[d] == 0) ? halo_hsbuf[dir] : halo_dsbuf[dir],
                    (int) (es * halo_scnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + dir, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            if ( halo_rcnt[dir] == 0 )
            {
                continue;
            }

            if ( kind == HALO_KIND_POS )
            {
                if ( halo_ca_dim[d] == 0 )
                {
                    cudaMemcpyAsync( halo_drbuf[dir], halo_hrbuf[dir], es * halo_rcnt[dir],
                            cudaMemcpyHostToDevice, s );
                }
                blocks = (halo_rcnt[dir] + block_size - 1) / block_size;
                k_halo_unpack_pos <<< blocks, block_size, 0, s >>>
                    ( (reax_atom *) x, (rvec *) halo_drbuf[dir], halo_rstr[dir],
                      halo_rcnt[dir], d, dx[k] );
                cudaCheckError( );
            }
            else if ( halo_ca_dim[d] == 0 )
            {
                cudaMemcpyAsync( xb + es * halo_rstr[dir], halo_hrbuf[dir],
                        es * halo_rcnt[dir], cudaMemcpyHostToDevice, s );
            }
        }
        cudaCheckError( );
    }
}


/* Dist (and the position update of Comm_Atoms for kind HALO_KIND_POS): staged, or in
 * one round with PUREMD_HALO_DIRECT=1. PUREMD_HALO_DIRECT=2 is the test mode: every
 * exchange is done both ways and the ghost entries are compared bit for bit. */
static void Halo_Dist( reax_system const * const system, mpi_datatypes * const mpi_data,
        int kind, void * const x, cudaStream_t s, int block_size )
{
    static long checked[3] = { 0, 0, 0 }, differ = 0;
    static char *h1 = NULL, *h2 = NULL;
    static size_t h_size = 0;
    const size_t es = (kind == HALO_KIND_REAL) ? sizeof(real)
        : ((kind == HALO_KIND_RVEC2) ? sizeof(rvec2) : sizeof(rvec));
    const size_t ex = (kind == HALO_KIND_POS) ? sizeof(reax_atom) : es;
    const int ng = system->N - system->n;
    int j, bad;
    hd_lists l;

    if ( halo_direct_ok == FALSE )
    {
        Halo_Dist_Staged( system, mpi_data, kind, x, s, block_size );
        return;
    }

    l.soff = hd_soff;
    l.roff = hd_roff;
    l.poff = hd_poff;
    l.sidx = (int *) hd_sidx;
    Halo_Direct_Dist( system, mpi_data->comm_mesh3D, kind, &l, 0, x, s, block_size, es );
    if ( halo_direct != 2 )
    {
        return;
    }

    if ( ex * (ng + 1) > h_size )
    {
        h_size = ex * (ng + 1) * 5 / 4;
        h1 = (char *) realloc( h1, h_size );
        h2 = (char *) realloc( h2, h_size );
    }
    /* copies on the stream of the kernels, so that they are ordered with them */
    cudaMemcpyAsync( h1, (char *) x + ex * system->n, ex * ng, cudaMemcpyDeviceToHost, s );
    cudaStreamSynchronize( s );
    Halo_Dist_Staged( system, mpi_data, kind, x, s, block_size );
    cudaMemcpyAsync( h2, (char *) x + ex * system->n, ex * ng, cudaMemcpyDeviceToHost, s );
    cudaStreamSynchronize( s );
    cudaCheckError( );
    bad = 0;
    for ( j = 0; j < ng; ++j )
    {
        if ( memcmp( h1 + ex * j, h2 + ex * j, ex ) != 0 )
        {
            ++bad;
        }
    }
    ++checked[kind];
    if ( bad > 0 )
    {
        if ( differ < 20 )
        {
            fprintf( stderr, "[WARNING] p%d: direct halo exchange: %d of %d ghost entries differ from the staged exchange (kind %d)\n",
                    system->my_rank, bad, ng, kind );
        }
        differ += bad;
    }
    if ( kind == HALO_KIND_POS && (checked[kind] == 1 || checked[kind] % 500 == 0) )
    {
        fprintf( stderr, "[INFO] p%d: direct halo exchange compared with the staged one: %ld solver vector and %ld position exchanges, %ld ghost entries differ\n",
                system->my_rank, checked[HALO_KIND_REAL] + checked[HALO_KIND_RVEC2],
                checked[HALO_KIND_POS], differ );
    }
}


/* Dist of a solver vector (REAL_PTR_TYPE or RVEC2_PTR_TYPE) on the device.
 *
 * returns: TRUE if the ghost entries were filled */
extern "C" int GPU_Halo_Dist( reax_system const * const system,
        mpi_datatypes * const mpi_data, void * const x, int buf_type,
        int block_size, cudaStream_t s )
{
    if ( gpu_halo_ok == FALSE
            || (buf_type != REAL_PTR_TYPE && buf_type != RVEC2_PTR_TYPE) )
    {
        return FALSE;
    }

    Halo_Dist( system, mpi_data,
            (buf_type == REAL_PTR_TYPE) ? HALO_KIND_REAL : HALO_KIND_RVEC2,
            x, s, block_size );

    return TRUE;
}

static void Halo_Sums_Ints( MPI_Comm comm, int tag, int const * const sbuf,
        int const * const soff, int * const rbuf, int const * const roff )
{
    int p, ret, nreq;
    MPI_Request req[2 * HD_MAXP];

    nreq = 0;
    for ( p = 0; p < hd_np; ++p )
    {
        ret = MPI_Irecv( rbuf + roff[p], roff[p + 1] - roff[p], MPI_INT, hd_rank[p],
                HALO_TAG + tag, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    for ( p = 0; p < hd_np; ++p )
    {
        ret = MPI_Isend( sbuf + soff[p], soff[p + 1] - soff[p], MPI_INT, hd_rank[p],
                HALO_TAG + tag, comm, &req[nreq++] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
}

extern "C" int GPU_Halo_Sums_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data,
        int const * const marks, int num_cls, cudaStream_t s )
{
    int c, p, q, r, g, i, j, k, t, me, ok, num, n_req, n_rows, n_look, cnt;
    int *of_rank, *look, *look_off, *req, *req_slot, *rbuf, *sbuf, *slots, *row, *ptr, *src;
    int *all_nbrs, *fill, *order, *target, *num_req;
    unsigned int *from, *to, nbrs[HD_MAXP];
    int one[HD_MAXP + 1], soff[HD_MAXP + 1], roff[HD_MAXP + 1], n_cls[HALO_SUMS_CLASSES];
    int s_num[HD_MAXP * 3 * HALO_SUMS_CLASSES], r_num[HD_MAXP * 3 * HALO_SUMS_CLASSES];
    MPI_Comm const comm = mpi_data->comm_mesh3D;
    const int n = system->n, N = system->N, np = hd_np;

    hs_ok = FALSE;
    if ( gpu_halo_ok == FALSE || halo_direct_ok == FALSE || gpu_halo_first_ok == FALSE
            || num_cls > HALO_SUMS_CLASSES )
    {
        return FALSE;
    }

    me = system->my_rank;
    ok = TRUE;
    n_rows = 0;
    row = NULL;
    ptr = NULL;
    src = NULL;

    cudaStreamSynchronize( s );
    cudaCheckError( );

    of_rank = (int *) malloc( sizeof(int) * control->nprocs );
    look_off = (int *) malloc( sizeof(int) * (np + 1) );
    fill = (int *) calloc( np + 1, sizeof(int) );
    for ( r = 0; r < control->nprocs; ++r )
    {
        of_rank[r] = -1;
    }
    for ( p = 0; p < np; ++p )
    {
        of_rank[ hd_rank[p] ] = p;
    }
    for ( g = n; g < N; ++g )
    {
        if ( hd_own[2 * g] != me )
        {
            p = of_rank[ hd_own[2 * g] ];
            fill[p] = MAX( fill[p], hd_own[2 * g + 1] + 1 );
        }
    }
    look_off[0] = 0;
    for ( p = 0; p < np; ++p )
    {
        look_off[p + 1] = look_off[p] + fill[p];
    }
    n_look = look_off[np];
    look = (int *) malloc( sizeof(int) * (n_look + 1) );
    for ( i = 0; i < n_look; ++i )
    {
        look[i] = -1;
    }
    for ( g = n; g < N; ++g )
    {
        if ( hd_own[2 * g] != me && hd_first[g] == g )
        {
            look[ look_off[ of_rank[ hd_own[2 * g] ] ] + hd_own[2 * g + 1] ] = g;
        }
    }

    n_req = 0;
    for ( c = 0; c < num_cls; ++c )
    {
        n_cls[c] = 0;
        for ( g = n; g < N; ++g )
        {
            n_cls[c] += (hd_first[g] == g && (marks[g] & (HALO_SUMS_NEED << (2 * c)))) ? 1 : 0;
        }
        n_req += n_cls[c];
    }
    req = (int *) malloc( sizeof(int) * 2 * (n_req + 1) );
    req_slot = (int *) malloc( sizeof(int) * (n_req + 1) );
    k = 0;
    for ( c = 0; c < num_cls; ++c )
    {
        for ( g = n; g < N; ++g )
        {
            if ( hd_first[g] == g && (marks[g] & (HALO_SUMS_NEED << (2 * c))) )
            {
                req[2 * k] = hd_own[2 * g];
                req[2 * k + 1] = hd_own[2 * g + 1];
                req_slot[k] = g;
                ++k;
            }
        }
    }
    for ( p = 0; p <= np; ++p )
    {
        one[p] = num_cls * p;
        soff[p] = 0;
    }
    for ( p = 0; p < np; ++p )
    {
        for ( c = 0; c < num_cls; ++c )
        {
            s_num[num_cls * p + c] = n_cls[c];
        }
    }
    Halo_Sums_Ints( comm, 61, s_num, one, r_num, one );
    roff[0] = 0;
    for ( p = 0; p < np; ++p )
    {
        num = 0;
        for ( c = 0; c < num_cls; ++c )
        {
            num += r_num[num_cls * p + c];
        }
        roff[p + 1] = roff[p] + 2 * num;
    }
    rbuf = (int *) malloc( sizeof(int) * (roff[np] + 1) );
    {
        int nreq = 0, ret;
        MPI_Request rq[2 * HD_MAXP];

        for ( p = 0; p < np; ++p )
        {
            ret = MPI_Irecv( rbuf + roff[p], roff[p + 1] - roff[p], MPI_INT, hd_rank[p],
                    HALO_TAG + 62, comm, &rq[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( p = 0; p < np; ++p )
        {
            ret = MPI_Isend( req, 2 * n_req, MPI_INT, hd_rank[p], HALO_TAG + 62, comm,
                    &rq[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, rq, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }

    num = 0;
    for ( p = 0; p < np; ++p )
    {
        num += (roff[p + 1] - roff[p]) / 2;
    }
    slots = (int *) malloc( sizeof(int) * (num + (size_t) (N - n) + 1) );
    sbuf = (int *) malloc( sizeof(int) * (num + (size_t) (N - n) + 1) );
    from = (unsigned int *) calloc( n + 1, sizeof(unsigned int) );
    to = (unsigned int *) calloc( n + 1, sizeof(unsigned int) );
    num_req = (int *) malloc( sizeof(int) * (np * num_cls + 1) );
    memcpy( num_req, r_num, sizeof(int) * np * num_cls );

    cnt = 0;
    for ( p = 0; p < np; ++p )
    {
        int const *rq = rbuf + roff[p];

        soff[p] = cnt;
        for ( c = 0; c < num_cls; ++c )
        {
            num = cnt;
            for ( i = look_off[p]; i < look_off[p + 1]; ++i )
            {
                if ( look[i] >= 0 && (marks[ look[i] ] & (HALO_SUMS_ADD << (2 * c))) )
                {
                    slots[cnt] = look[i];
                    sbuf[cnt++] = i - look_off[p];
                }
            }
            s_num[3 * (num_cls * p + c)] = cnt - num;
            num = cnt;
            for ( k = 0; k < num_req[num_cls * p + c]; ++k )
            {
                r = rq[2 * k];
                i = rq[2 * k + 1];
                g = -1;
                if ( r == me )
                {
                    g = i;
                    to[i] |= 1u << p;
                }
                else if ( r >= 0 && r < control->nprocs && of_rank[r] >= 0
                        && i < look_off[ of_rank[r] + 1 ] - look_off[ of_rank[r] ] )
                {
                    g = look[ look_off[ of_rank[r] ] + i ];
                    if ( g >= 0 && (marks[g] & (HALO_SUMS_ADD << (2 * c))) == 0 )
                    {
                        g = -1;
                    }
                }
                if ( g >= 0 )
                {
                    slots[cnt] = g;
                    sbuf[cnt++] = k;
                }
            }
            rq += 2 * num_req[num_cls * p + c];
            s_num[3 * (num_cls * p + c) + 1] = cnt - num;
        }
    }
    soff[np] = cnt;

    for ( c = 0; c < num_cls; ++c )
    {
        int *sidx;

        sidx = (int *) malloc( sizeof(int) * (cnt + 1) );
        k = 0;
        for ( p = 0; p < np; ++p )
        {
            j = soff[p];
            for ( q = 0; q < c; ++q )
            {
                j += s_num[3 * (num_cls * p + q)] + s_num[3 * (num_cls * p + q) + 1];
            }
            num = s_num[3 * (num_cls * p + c)] + s_num[3 * (num_cls * p + c) + 1];
            hs_soff[c][p] = k;
            s_num[3 * (num_cls * p + c) + 2] = k;
            memcpy( sidx + k, slots + j, sizeof(int) * num );
            k += num;
        }
        hs_soff[c][np] = k;
        if ( sizeof(real) * (size_t) hs_soff[c][hd_nshm] > hd_bufb && hd_nshm > 0 )
        {
            ok = FALSE;
        }
        Halo_Grow_Device( &hs_sidx[c], &hs_sidx_size[c], sizeof(int) * (k + 1) );
        cudaMemcpy( hs_sidx[c], sidx, sizeof(int) * k, cudaMemcpyHostToDevice );
        cudaCheckError( );
        free( sidx );
    }

    for ( p = 0; p <= np; ++p )
    {
        one[p] = 3 * num_cls * p;
    }
    Halo_Sums_Ints( comm, 63, s_num, one, r_num, one );
    roff[0] = 0;
    for ( p = 0; p < np; ++p )
    {
        num = 0;
        for ( c = 0; c < num_cls; ++c )
        {
            num += r_num[3 * (num_cls * p + c)] + r_num[3 * (num_cls * p + c) + 1];
        }
        roff[p + 1] = roff[p] + num;
    }
    rbuf = (int *) realloc( rbuf, sizeof(int) * (roff[np] + 1) );
    Halo_Sums_Ints( comm, 64, sbuf, soff, rbuf, roff );

    order = (int *) malloc( sizeof(int) * (np + 1) );
    num = 0;
    for ( r = 0; r < control->nprocs; ++r )
    {
        if ( r == me || of_rank[r] >= 0 )
        {
            order[num++] = (r == me) ? -1 : of_rank[r];
        }
    }

    target = (int *) malloc( sizeof(int) * (N + 1) );
    k = 0;
    for ( c = 0; c < num_cls; ++c )
    {
        int const * const slot_c = req_slot + k;
        int n_src = 0;

        k += n_cls[c];
        for ( i = 0; i < N; ++i )
        {
            target[i] = 0;
        }
        for ( t = 0; t < 2; ++t )
        {
            if ( t == 1 )
            {
                n_rows = 0;
                n_src = 0;
                for ( i = 0; i < N; ++i )
                {
                    n_rows += (target[i] > 0) ? 1 : 0;
                    n_src += target[i];
                }
                row = (int *) malloc( sizeof(int) * (n_rows + 1) );
                ptr = (int *) malloc( sizeof(int) * (n_rows + 2) );
                src = (int *) malloc( sizeof(int) * (n_src + 1) );
                n_rows = 0;
                ptr[0] = 0;
                for ( i = 0; i < N; ++i )
                {
                    num = target[i];
                    target[i] = -1;
                    if ( num > 0 )
                    {
                        row[n_rows] = i;
                        ptr[n_rows + 1] = ptr[n_rows] + num;
                        target[i] = ptr[n_rows];
                        ++n_rows;
                    }
                }
            }
            for ( q = 0; q <= np; ++q )
            {
                p = order[q];
                if ( p < 0 )
                {
                    if ( t == 1 )
                    {
                        for ( j = 0; j < n_rows; ++j )
                        {
                            if ( row[j] < n || (marks[ row[j] ] & (HALO_SUMS_ADD << (2 * c))) )
                            {
                                src[ target[ row[j] ]++ ] = -1;
                            }
                        }
                    }
                    continue;
                }
                j = roff[p];
                for ( i = 0; i < c; ++i )
                {
                    j += r_num[3 * (num_cls * p + i)] + r_num[3 * (num_cls * p + i) + 1];
                }
                num = r_num[3 * (num_cls * p + c)];
                cnt = num + r_num[3 * (num_cls * p + c) + 1];
                for ( i = 0; i < cnt; ++i )
                {
                    g = rbuf[j + i];
                    if ( i < num && g >= 0 && g < n )
                    {
                        from[g] |= 1u << p;
                    }
                    else if ( i >= num && g >= 0 && g < n_cls[c] )
                    {
                        g = slot_c[g];
                    }
                    else
                    {
                        ok = FALSE;
                        g = 0;
                    }
                    if ( t == 0 )
                    {
                        ++target[g];
                    }
                    else
                    {
                        src[ target[g]++ ] = (p << HS_SHIFT) | i;
                    }
                }
                if ( cnt > HS_MASK )
                {
                    ok = FALSE;
                }
            }
            if ( t == 0 )
            {
                for ( i = 0; i < N; ++i )
                {
                    if ( target[i] > 0
                            && (i < n || (marks[i] & (HALO_SUMS_ADD << (2 * c)))) )
                    {
                        ++target[i];
                    }
                }
            }
        }

        hs_roff[c][0] = 0;
        for ( p = 0; p < np; ++p )
        {
            hs_roff[c][p + 1] = hs_roff[c][p] + r_num[3 * (num_cls * p + c)]
                + r_num[3 * (num_cls * p + c) + 1];
            hs_poff[c][p] = r_num[3 * (num_cls * p + c) + 2];
        }
        hs_num[c] = n_rows;
        Halo_Grow_Device( &hs_row[c], &hs_row_size[c], sizeof(int) * (n_rows + 1) );
        Halo_Grow_Device( &hs_ptr[c], &hs_ptr_size[c], sizeof(int) * (n_rows + 2) );
        Halo_Grow_Device( &hs_src[c], &hs_src_size[c], sizeof(int) * (n_src + 1) );
        cudaMemcpy( hs_row[c], row, sizeof(int) * n_rows, cudaMemcpyHostToDevice );
        cudaMemcpy( hs_ptr[c], ptr, sizeof(int) * (n_rows + 1), cudaMemcpyHostToDevice );
        cudaMemcpy( hs_src[c], src, sizeof(int) * n_src, cudaMemcpyHostToDevice );
        cudaCheckError( );
        free( row );
        free( ptr );
        free( src );
    }

    all_nbrs = (int *) malloc( sizeof(int) * control->nprocs * HD_MAXP );
    {
        int mine[HD_MAXP];

        for ( p = 0; p < HD_MAXP; ++p )
        {
            mine[p] = (p < np) ? hd_rank[p] : -1;
        }
        MPI_Allgather( mine, HD_MAXP, MPI_INT, all_nbrs, HD_MAXP, MPI_INT, comm );
    }
    for ( p = 0; p < np; ++p )
    {
        nbrs[p] = 1u << p;
        for ( q = 0; q < HD_MAXP; ++q )
        {
            r = all_nbrs[HD_MAXP * hd_rank[p] + q];
            if ( r >= 0 && of_rank[r] >= 0 )
            {
                nbrs[p] |= 1u << of_rank[r];
            }
        }
    }
    for ( i = 0; i < n; ++i )
    {
        for ( p = 0; to[i] != 0 && p < np; ++p )
        {
            if ( (to[i] & (1u << p)) && (from[i] & ~nbrs[p]) )
            {
                ok = FALSE;
            }
        }
    }
    MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, comm );
    hs_ok = ok;

    free( of_rank );
    free( look_off );
    free( fill );
    free( look );
    free( req );
    free( req_slot );
    free( rbuf );
    free( slots );
    free( sbuf );
    free( from );
    free( to );
    free( num_req );
    free( order );
    free( target );
    free( all_nbrs );

    return hs_ok;
}

extern "C" void GPU_Halo_Sums( reax_system const * const system,
        mpi_datatypes * const mpi_data, int cls, real * const x, int block_size,
        cudaStream_t s )
{
    hd_lists l;

    if ( hs_ok == FALSE )
    {
        fprintf( stderr, "[ERROR] p%d: sums over ghost atoms: the lists are not set up. Terminating...\n",
                system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    l.soff = hs_soff[cls];
    l.roff = hs_roff[cls];
    l.poff = hs_poff[cls];
    l.sidx = (int *) hs_sidx[cls];
    Halo_Direct_Dist( system, mpi_data->comm_mesh3D, HALO_KIND_SUMS, &l, cls, x, s,
            block_size, sizeof(real) );
}


/* position update of Comm_Atoms on steps without a rebuild, on stream 0;
 * the other streams wait for it on the device
 *
 * returns: TRUE if the ghost positions were updated */
extern "C" int GPU_Halo_Positions( reax_system * const system,
        control_params * const control, mpi_datatypes * const mpi_data )
{
    int i;

    if ( gpu_halo_ok == FALSE )
    {
        return FALSE;
    }

    Halo_Dist( system, mpi_data, HALO_KIND_POS, (void *) system->d_my_atoms,
            control->gpu_streams[0], control->gpu_block_size );

    if ( halo_pos_ev_ok == FALSE )
    {
        cudaEventCreateWithFlags( &halo_pos_ev, cudaEventDisableTiming );
        cudaCheckError( );
        halo_pos_ev_ok = TRUE;
    }
    cudaEventRecord( halo_pos_ev, control->gpu_streams[0] );
    for ( i = 1; i < MAX_GPU_STREAMS; ++i )
    {
        cudaStreamWaitEvent( control->gpu_streams[i], halo_pos_ev, 0 );
    }

    return TRUE;
}


/* Coll of the force vector on the device (same order of additions as Coll)
 *
 * returns: TRUE if the ghost forces were folded into their owners */
static int Halo_Coll_Forces_Staged( reax_system const * const system,
        mpi_datatypes * const mpi_data, rvec * const f, int block_size,
        cudaStream_t s )
{
    int d, k, dir, ret, nreq, blocks;
    size_t const es = sizeof(rvec);
    MPI_Request req[4];
    MPI_Comm const comm = mpi_data->comm_mesh3D;

    for ( d = 2; d >= 0; --d )
    {
        if ( halo_self[2 * d] == TRUE )
        {
            /* self branch of Coll: ghosts of nbr1 into egress list 2d+1, then
             * ghosts of nbr2 into egress list 2d */
            for ( k = 0; k < 2; ++k )
            {
                int src = 2 * d + 1 - k;

                if ( halo_scnt[src] > 0 )
                {
                    blocks = (halo_scnt[src] + block_size - 1) / block_size;
                    k_halo_self_add_rvec <<< blocks, block_size, 0, s >>>
                        ( f, halo_idx[src], halo_rstr[2 * d + k], halo_scnt[src] );
                    cudaCheckError( );
                }
            }
            continue;
        }

        if ( halo_ca_dim[d] == 1 && halo_merge[d] == TRUE )
        {
            int n0 = halo_scnt[2 * d], n1 = halo_scnt[2 * d + 1];

            Halo_Grow_Device( &halo_drbuf[2 * d], &halo_drbuf_size[2 * d], es * (n0 + n1 + 1) );
            cudaStreamSynchronize( s );
            cudaCheckError( );
            /* the neighbor returns [our list 2d+1 | our list 2d] in one message */
            ret = MPI_Irecv( halo_drbuf[2 * d], (int) (es * (n0 + n1)), MPI_BYTE,
                    halo_rank[2 * d], HALO_TAG + 16 + d, comm, &req[0] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Isend( (void *) &f[halo_rstr[2 * d]],
                    (int) (es * (halo_rcnt[2 * d] + halo_rcnt[2 * d + 1])), MPI_BYTE,
                    halo_rank[2 * d], HALO_TAG + 16 + d, comm, &req[1] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Waitall( 2, req, MPI_STATUSES_IGNORE );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            /* list 2d first, then list 2d+1, as Coll does */
            if ( n0 > 0 )
            {
                blocks = (n0 + block_size - 1) / block_size;
                k_halo_add_rvec <<< blocks, block_size, 0, s >>>
                    ( f, ((rvec *) halo_drbuf[2 * d]) + n1, halo_idx[2 * d], n0 );
                cudaCheckError( );
            }
            if ( n1 > 0 )
            {
                blocks = (n1 + block_size - 1) / block_size;
                k_halo_add_rvec <<< blocks, block_size, 0, s >>>
                    ( f, (rvec *) halo_drbuf[2 * d], halo_idx[2 * d + 1], n1 );
                cudaCheckError( );
            }
            continue;
        }

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            Halo_Grow_Device( &halo_drbuf[dir], &halo_drbuf_size[dir], es * (halo_scnt[dir] + 1) );
            if ( halo_ca_dim[d] == 0 )
            {
                Halo_Grow_Host( &halo_hsbuf[dir], &halo_hsbuf_size[dir], es * (halo_rcnt[dir] + 1) );
                Halo_Grow_Host( &halo_hrbuf[dir], &halo_hrbuf_size[dir], es * (halo_scnt[dir] + 1) );
                if ( halo_rcnt[dir] > 0 )
                {
                    cudaMemcpyAsync( halo_hsbuf[dir], &f[halo_rstr[dir]], es * halo_rcnt[dir],
                            cudaMemcpyDeviceToHost, s );
                }
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        /* ghosts of nbr1 go back with tag 2d, of nbr2 with tag 2d+1;
         * nbr1 returns our egress list 2d with tag 2d+1, nbr2 list 2d+1 with tag 2d */
        nreq = 0;
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Irecv( (halo_ca_dim[d] == 0) ? halo_hrbuf[dir] : halo_drbuf[dir],
                    (int) (es * halo_scnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + 2 * d + 1 - k, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Isend( (halo_ca_dim[d] == 0) ? halo_hsbuf[dir] : (void *) &f[halo_rstr[dir]],
                    (int) (es * halo_rcnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + dir, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            if ( halo_scnt[dir] == 0 )
            {
                continue;
            }
            if ( halo_ca_dim[d] == 0 )
            {
                cudaMemcpyAsync( halo_drbuf[dir], halo_hrbuf[dir], es * halo_scnt[dir],
                        cudaMemcpyHostToDevice, s );
            }
            blocks = (halo_scnt[dir] + block_size - 1) / block_size;
            k_halo_add_rvec <<< blocks, block_size, 0, s >>>
                ( f, (rvec *) halo_drbuf[dir], halo_idx[dir], halo_scnt[dir] );
            cudaCheckError( );
        }
    }

    return TRUE;
}


/* Coll of the force vector on the device: staged (same order of additions as Coll), or
 * in one round with PUREMD_HALO_DIRECT=1 (fixed order, see Halo_Direct_Setup). With
 * PUREMD_HALO_DIRECT=2 both are done and the collected forces are compared.
 *
 * returns: TRUE if the ghost forces were folded into their owners */
extern "C" int GPU_Halo_Coll_Forces( reax_system const * const system,
        mpi_datatypes * const mpi_data, rvec * const f, int block_size,
        cudaStream_t s )
{
    static void *dsave = NULL;
    static size_t dsave_size = 0, h_size = 0;
    static real *h1 = NULL, *h2 = NULL;
    static long checked = 0;
    static double worst = 0.0;
    double dmax, fmax, t;
    int j;

    if ( gpu_halo_ok == FALSE )
    {
        return FALSE;
    }
    if ( halo_direct_ok == FALSE || halo_direct_coll == 0 )
    {
        return Halo_Coll_Forces_Staged( system, mpi_data, f, block_size, s );
    }
    if ( halo_direct != 2 )
    {
        Halo_Direct_Coll_Forces( system, mpi_data->comm_mesh3D, f, s, block_size );
        return TRUE;
    }

    /* test mode: direct, then staged from the same input */
    Halo_Grow_Device( &dsave, &dsave_size, sizeof(rvec) * (system->N + 1) );
    if ( sizeof(rvec) * (system->n + 1) > h_size )
    {
        h_size = sizeof(rvec) * (system->n + 1) * 5 / 4;
        h1 = (real *) realloc( h1, h_size );
        h2 = (real *) realloc( h2, h_size );
    }
    /* all copies on the stream of the kernels, so that they are ordered with them (a
     * blocking device to device copy was seen to overlap the kernels launched after it) */
    cudaMemcpyAsync( dsave, f, sizeof(rvec) * system->N, cudaMemcpyDeviceToDevice, s );
    Halo_Direct_Coll_Forces( system, mpi_data->comm_mesh3D, f, s, block_size );
    cudaMemcpyAsync( h1, f, sizeof(rvec) * system->n, cudaMemcpyDeviceToHost, s );
    cudaMemcpyAsync( f, dsave, sizeof(rvec) * system->N, cudaMemcpyDeviceToDevice, s );
    cudaStreamSynchronize( s );
    Halo_Coll_Forces_Staged( system, mpi_data, f, block_size, s );
    cudaMemcpyAsync( h2, f, sizeof(rvec) * system->n, cudaMemcpyDeviceToHost, s );
    cudaStreamSynchronize( s );
    cudaCheckError( );
    dmax = 0.0;
    fmax = 0.0;
    for ( j = 0; j < 3 * system->n; ++j )
    {
        t = fabs( h1[j] - h2[j] );
        if ( !(t <= dmax) )
        {
            dmax = t;
        }
        t = fabs( h2[j] );
        if ( t > fmax )
        {
            fmax = t;
        }
    }
    t = (fmax > 0.0) ? dmax / fmax : dmax;
    if ( !(t <= worst) )
    {
        worst = t;
    }
    ++checked;
    if ( checked == 1 || checked % 500 == 0 || !(t <= 1.0e-10) )
    {
        fprintf( stderr, "[%s] p%d: direct force collection compared with the staged one: %ld collections, largest difference so far %.3e of the largest force component (this one: %.3e)\n",
                (t <= 1.0e-10) ? "INFO" : "WARNING", system->my_rank, checked, worst, t );
    }

    return TRUE;
}


/*****************************************************************************
 * mgpu step 2b: ghost -> native map for the FSAI pattern with several ranks.
 * Ghosts that are periodic images of this rank's own atoms (dimensions with
 * a single rank) map to their native source, as gpu_ghost_src does for one
 * rank; ghosts of other ranks map to themselves (index >= n), which keeps
 * them out of the pattern. PUREMD_FSAI_SELF_IMAGES=0 turns this off.
 *****************************************************************************/
int *gpu_fsai_src = NULL;
static size_t gpu_fsai_src_size = 0;
int gpu_fsai_src_ok = FALSE;


extern "C" void GPU_Fsai_Src_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data )
{
    static int *h = NULL;
    static int h_cap = 0;
    static int enabled = -1;
    int i, d, k, t, str, cnt, any;
    int const *idx;
    char const *e;

    gpu_fsai_src_ok = FALSE;

    if ( enabled < 0 )
    {
        e = getenv( "PUREMD_FSAI_SELF_IMAGES" );
        enabled = (e == NULL || atoi( e ) != 0) ? 1 : 0;
    }
    if ( enabled == 0 || control->nprocs < 2 )
    {
        return;
    }

    any = FALSE;
    for ( i = 0; i < 6; ++i )
    {
        if ( system->my_nbrs[i].rank == system->my_rank )
        {
            any = TRUE;
        }
    }
    if ( any == FALSE )
    {
        return;
    }

    if ( system->N > h_cap )
    {
        h_cap = (int) (system->N * 1.2) + 1024;
        h = (int *) realloc( h, sizeof(int) * h_cap );
    }
    for ( i = 0; i < system->N; ++i )
    {
        h[i] = i;
    }

    /* same order as the staged fill: later dimensions forward the ghosts of
     * earlier ones */
    for ( d = 0; d < 3; ++d )
    {
        for ( k = 0; k < 2; ++k )
        {
            if ( system->my_nbrs[2 * d + k].rank != system->my_rank )
            {
                continue;
            }
            str = system->my_nbrs[2 * d + k].atoms_str;
            cnt = mpi_data->out_buffers[2 * d + 1 - k].cnt;
            idx = mpi_data->out_buffers[2 * d + 1 - k].index;

            for ( t = 0; t < cnt; ++t )
            {
                h[str + t] = h[idx[t]];
            }
        }
    }

    Halo_Grow_Device( (void **) &gpu_fsai_src, &gpu_fsai_src_size, sizeof(int) * system->N );
    cudaMemcpyAsync( gpu_fsai_src, h, sizeof(int) * system->N,
            cudaMemcpyHostToDevice, control->gpu_streams[0] );
    cudaCheckError( );
    cudaStreamSynchronize( control->gpu_streams[0] );

    gpu_fsai_src_ok = TRUE;
}


/*****************************************************************************
 * mgpu step 3a: halo Coll of an rvec2 vector (FSAI across ranks) and the switch.
 *****************************************************************************/
/* mgpu step 151: the FSAI preconditioner across ranks with one halo exchange per
 * application instead of two. The rows of G of the ghost atoms next to the native
 * atoms are built on this rank too (from the positions, like the native rows), so after
 * the Dist of r the products t = G r of those rows are computed here and p = G^T t of the
 * native atoms needs no Coll. A ghost row that reaches a native atom needs atoms up to
 * 2 fsai_rcut outside the domain, which the halo (at least nonb_cut deep) must cover:
 * otherwise Dist of r and Coll of p (mode TRUE).
 * Value of gpu_fsai_xr: FALSE (one rank, or the host exchange: factor of the native
 * block only), TRUE (Dist of r and Coll of p), 2 (ghost rows). */
int gpu_fsai_xr = FALSE;


extern "C" int GPU_Fsai_Cross_Rank( control_params const * const control )
{
    const int mode = (2.0 * control->fsai_rcut > control->nonb_cut) ? TRUE : 2;

    return (control->nprocs > 1 && gpu_halo_ok == TRUE) ? mode : FALSE;
}


GPU_GLOBAL void k_halo_add_rvec2( rvec2 * const p, rvec2 const * const buf,
        int const * const index, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        p[index[i]][0] += buf[i][0];
        p[index[i]][1] += buf[i][1];
    }
}


GPU_GLOBAL void k_halo_self_add_rvec2( rvec2 * const p, int const * const index,
        int str, int k )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < k )
    {
        p[index[i]][0] += p[str + i][0];
        p[index[i]][1] += p[str + i][1];
    }
}


/* Coll of an rvec2 vector on the device (same order as Coll)
 *
 * returns: TRUE if the ghost entries were folded into their owners */
extern "C" int GPU_Halo_Coll_Rvec2( reax_system const * const system,
        mpi_datatypes * const mpi_data, rvec2 * const p, int block_size,
        cudaStream_t s )
{
    int d, k, dir, ret, nreq, blocks;
    size_t const es = sizeof(rvec2);
    MPI_Request req[4];
    MPI_Comm const comm = mpi_data->comm_mesh3D;

    if ( gpu_halo_ok == FALSE )
    {
        return FALSE;
    }

    for ( d = 2; d >= 0; --d )
    {
        if ( halo_self[2 * d] == TRUE )
        {
            for ( k = 0; k < 2; ++k )
            {
                int src = 2 * d + 1 - k;

                if ( halo_scnt[src] > 0 )
                {
                    blocks = (halo_scnt[src] + block_size - 1) / block_size;
                    k_halo_self_add_rvec2 <<< blocks, block_size, 0, s >>>
                        ( p, halo_idx[src], halo_rstr[2 * d + k], halo_scnt[src] );
                    cudaCheckError( );
                }
            }
            continue;
        }

        if ( halo_ca_dim[d] == 1 && halo_merge[d] == TRUE )
        {
            int n0 = halo_scnt[2 * d], n1 = halo_scnt[2 * d + 1];

            Halo_Grow_Device( &halo_drbuf[2 * d], &halo_drbuf_size[2 * d], es * (n0 + n1 + 1) );
            cudaStreamSynchronize( s );
            cudaCheckError( );
            /* the neighbor returns [our list 2d+1 | our list 2d] in one message */
            ret = MPI_Irecv( halo_drbuf[2 * d], (int) (es * (n0 + n1)), MPI_BYTE,
                    halo_rank[2 * d], HALO_TAG + 16 + d, comm, &req[0] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Isend( (void *) &p[halo_rstr[2 * d]],
                    (int) (es * (halo_rcnt[2 * d] + halo_rcnt[2 * d + 1])), MPI_BYTE,
                    halo_rank[2 * d], HALO_TAG + 16 + d, comm, &req[1] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Waitall( 2, req, MPI_STATUSES_IGNORE );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            /* list 2d first, then list 2d+1, as Coll does */
            if ( n0 > 0 )
            {
                blocks = (n0 + block_size - 1) / block_size;
                k_halo_add_rvec2 <<< blocks, block_size, 0, s >>>
                    ( p, ((rvec2 *) halo_drbuf[2 * d]) + n1, halo_idx[2 * d], n0 );
                cudaCheckError( );
            }
            if ( n1 > 0 )
            {
                blocks = (n1 + block_size - 1) / block_size;
                k_halo_add_rvec2 <<< blocks, block_size, 0, s >>>
                    ( p, (rvec2 *) halo_drbuf[2 * d], halo_idx[2 * d + 1], n1 );
                cudaCheckError( );
            }
            continue;
        }

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            Halo_Grow_Device( &halo_drbuf[dir], &halo_drbuf_size[dir], es * (halo_scnt[dir] + 1) );
            if ( halo_ca_dim[d] == 0 )
            {
                Halo_Grow_Host( &halo_hsbuf[dir], &halo_hsbuf_size[dir], es * (halo_rcnt[dir] + 1) );
                Halo_Grow_Host( &halo_hrbuf[dir], &halo_hrbuf_size[dir], es * (halo_scnt[dir] + 1) );
                if ( halo_rcnt[dir] > 0 )
                {
                    cudaMemcpyAsync( halo_hsbuf[dir], &p[halo_rstr[dir]], es * halo_rcnt[dir],
                            cudaMemcpyDeviceToHost, s );
                }
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        nreq = 0;
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Irecv( (halo_ca_dim[d] == 0) ? halo_hrbuf[dir] : halo_drbuf[dir],
                    (int) (es * halo_scnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + 2 * d + 1 - k, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            ret = MPI_Isend( (halo_ca_dim[d] == 0) ? halo_hsbuf[dir] : (void *) &p[halo_rstr[dir]],
                    (int) (es * halo_rcnt[dir]), MPI_BYTE, halo_rank[dir],
                    HALO_TAG + dir, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( k = 0; k < 2; ++k )
        {
            dir = 2 * d + k;
            if ( halo_scnt[dir] == 0 )
            {
                continue;
            }
            if ( halo_ca_dim[d] == 0 )
            {
                cudaMemcpyAsync( halo_drbuf[dir], halo_hrbuf[dir], es * halo_scnt[dir],
                        cudaMemcpyHostToDevice, s );
            }
            blocks = (halo_scnt[dir] + block_size - 1) / block_size;
            k_halo_add_rvec2 <<< blocks, block_size, 0, s >>>
                ( p, (rvec2 *) halo_drbuf[dir], halo_idx[dir], halo_scnt[dir] );
            cudaCheckError( );
        }
    }

    return TRUE;
}
