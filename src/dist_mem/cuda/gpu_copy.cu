
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "gpu_copy.h"

#include "gpu_utils.h"

#include "../list.h"
#include "../vector.h"
#include "../basic_comm.h"
#include "../comm_tools.h"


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
    sCudaMemcpyAsync( data->my_en, data->d_my_en, sizeof(real) * (E_N - 3),
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    if ( control->virial == 1 )
    {
        sCudaMemcpyAsync( data->my_ext_press, data->d_my_ext_press, sizeof(rvec), 
                cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    }

    cudaStreamSynchronize( control->gpu_streams[0] );
}


/* Copy interaction lists from device to host,
 * with allocation for the host list */
extern "C" void GPU_Copy_List_Device_to_Host( control_params const * const control,
        reax_list * const host_list, reax_list * const device_list, int type )
{
    int format;

//    assert( device_list != NULL );
//    assert( device_list->allocated == TRUE );

    format = host_list->format;

    if ( host_list != NULL && host_list->allocated == TRUE )
    {
        Delete_List( host_list );
    }
    Make_List( device_list->n, device_list->max_intrs, type, format, host_list );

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
            sCudaMemcpyAsync( host_list->far_nbr_list.rel_box, device_list->far_nbr_list.rel_box,
                    sizeof(ivec) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( host_list->far_nbr_list.d, device_list->far_nbr_list.d,
                    sizeof(real) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            sCudaMemcpyAsync( host_list->far_nbr_list.dvec, device_list->far_nbr_list.dvec,
                    sizeof(rvec) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            break;

        case TYP_BOND:
            //TODO: update for bond_list_gpu (convert between data struct formats)
            sCudaMemcpyAsync( host_list->bond_list, device_list->bond_list,
                    sizeof(bond_data) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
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
#if (defined(HAVE_CUDA) || defined(HAVE_HIP)) && !defined(GPU_KERNEL_ATOMIC)
//            sCudaMemcpyAsync( host_list->hbond_list.sym_index, device_list->hbond_list.sym_index,
//                    sizeof(int) * device_list->max_intrs,
//                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
//            sCudaMemcpyAsync( host_list->hbond_list.f_hb, device_list->hbond_list.f_hb,
//                    sizeof(int) * device_list->max_intrs,
//                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
#endif
            break;

        case TYP_THREE_BODY:
            //TODO: update for three_body_list_gpu (convert between data struct formats)
            sCudaMemcpyAsync( host_list->three_body_list,
                    device_list->three_body_list,
                    sizeof(three_body_interaction_data ) * device_list->max_intrs,
                    cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
            break;

        default:
            fprintf( stderr, "[ERROR] Unknown list synching from device to host (%d)\n",
                    type );
            exit( INVALID_INPUT );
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
        /* several ranks: device halo exchange (mgpu step 2a) */
        GPU_Halo_Setup( system, control, mpi_data );
        /* FSAI pattern through periodic self-images (mgpu step 2b) */
        GPU_Fsai_Src_Setup( system, control, mpi_data );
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
 *   PUREMD_HALO_CUDA_AWARE=1   device buffers to MPI for neighbors on this node,
 *                              pinned host staging for neighbors on other nodes
 *   PUREMD_HALO_CUDA_AWARE=2   device buffers to MPI for all neighbors
 *   PUREMD_HALO_CUDA_AWARE=3   per dimension, the faster of the two (tuned in the first
 *                              ~210 steps)
 *   PUREMD_HALO_BATCH=0        no batching (one pack kernel and message per list)
 *****************************************************************************/

int gpu_halo_ok = FALSE;
static int halo_enabled = -1;
static int halo_cuda_aware = 0;
/* mgpu step 151: direct exchange (see Halo_Direct_Setup) */
static int halo_direct = -1;
static int halo_direct_shm = -1;
static int halo_direct_coll = 1;
static int halo_direct_ok = FALSE;
static int *halo_node_of = NULL;
/* all ranks of the job on one node and exchanging through shared memory */
static int hd_chain_ok = FALSE;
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
/* mgpu step 3d: batched halo (CUDA-aware MPI only; PUREMD_HALO_BATCH=0 turns it off) */
static int halo_batch = -1;
static int halo_merge[3] = { FALSE, FALSE, FALSE };
/* mgpu step 3e: 1 if dimension d passes device buffers to MPI */
static int halo_ca_dim[3] = { 0, 0, 0 };
/* mgpu step 3g: transport autotuning (PUREMD_HALO_CUDA_AWARE=3) */
#define HALO_TUNE_SKIP (30)
#define HALO_TUNE_STEPS (40)
#define HALO_TRIAL_STEPS (10)
#define HALO_TRIAL_ROUNDS (3)
/* 0 =1 rule, 1 per-dimension timing, 2 trials, 3 done */
static int halo_tune_phase = 0;
static int halo_tune_pos = 0;
static int halo_tune_kc[3] = { 0, 0, 0 };
static int halo_tune_hyb[3] = { 0, 0, 0 };
static int halo_tune_choice[3] = { 0, 0, 0 };
/* [2 * d + mode]: summed seconds and sample counts, mode 0 host, 1 device */
static double halo_tune_t[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
static double halo_tune_n[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
static int halo_trial_ncfg = 0;
static int halo_trial_cfg[4][3];
static int halo_trial_win = 0;
static int halo_trial_wsteps = 0;
/* mgpu step 3h: candidate kind of each trial, best window median, per-step samples */
static int halo_trial_id[4] = { 0, 0, 0, 0 };
static double halo_trial_best[4] = { -1.0, -1.0, -1.0, -1.0 };
static double halo_trial_smp[HALO_TRIAL_STEPS];
static double halo_trial_tlast = 0.0;


static void Halo_Tune_Apply( void )
{
    int d;

    if ( halo_tune_phase == 2 )
    {
        for ( d = 0; d < 3; ++d )
        {
            halo_ca_dim[d] = halo_trial_cfg[halo_trial_win % halo_trial_ncfg][d];
        }
    }
    else if ( halo_tune_phase == 3 )
    {
        for ( d = 0; d < 3; ++d )
        {
            halo_ca_dim[d] = halo_tune_choice[d];
        }
    }
}


static void Halo_Tune_Print_Cfg( char * const b, int const * const c )
{
    sprintf( b, "x %s, y %s, z %s", halo_self[0] ? "self" : (c[0] ? "device" : "host"),
            halo_self[2] ? "self" : (c[1] ? "device" : "host"),
            halo_self[4] ? "self" : (c[2] ? "device" : "host") );
}


/* called at every position halo (once per MD step, on all ranks) */
static void Halo_Tune_Step( MPI_Comm comm, int rank )
{
    int d, c, c2, k, k2, best, cand[4][3], same[16], keep[4];
    double tb[12], mh, md, now, med, t;
    char b[64];
    static char const * const cand_name[4] = { "per-dimension timing", "all host",
        "=1 rule", "all device" };

    ++halo_tune_pos;
    now = MPI_Wtime( );

    if ( halo_tune_phase == 0 && halo_tune_pos > HALO_TUNE_SKIP )
    {
        halo_tune_phase = 1;
    }
    else if ( halo_tune_phase == 1 && halo_tune_pos > HALO_TUNE_SKIP + HALO_TUNE_STEPS )
    {
        for ( d = 0; d < 6; ++d )
        {
            tb[d] = halo_tune_t[d];
            tb[6 + d] = halo_tune_n[d];
        }
        MPI_Allreduce( MPI_IN_PLACE, tb, 12, MPI_DOUBLE, MPI_SUM, comm );
        for ( d = 0; d < 3; ++d )
        {
            mh = (tb[6 + 2 * d] > 0.0) ? tb[2 * d] / tb[6 + 2 * d] : 0.0;
            md = (tb[7 + 2 * d] > 0.0) ? tb[2 * d + 1] / tb[7 + 2 * d] : 0.0;
            halo_tune_choice[d] = (halo_self[2 * d] == FALSE && tb[6 + 2 * d] > 0.0
                    && tb[7 + 2 * d] > 0.0 && md < mh) ? 1 : 0;
            if ( rank == MASTER_NODE && halo_self[2 * d] == FALSE )
            {
                fprintf( stderr, "[INFO] halo transport timing, dimension %c: host %.1f us,"
                        " device %.1f us per exchange\n", 'x' + d, 1.0e6 * mh, 1.0e6 * md );
            }
        }

        /* candidates: per-dimension result, all host, =1 rule (per rank), all device */
        for ( d = 0; d < 3; ++d )
        {
            cand[0][d] = halo_tune_choice[d];
            cand[1][d] = 0;
            cand[2][d] = halo_self[2 * d] ? 0 : halo_tune_hyb[d];
            cand[3][d] = halo_self[2 * d] ? 0 : 1;
        }
        /* a candidate is tried once if it equals an earlier one on every rank (collective,
         * so all ranks hold the same trial list) */
        for ( c = 0; c < 4; ++c )
        {
            for ( c2 = 0; c2 < 4; ++c2 )
            {
                same[4 * c + c2] = (cand[c][0] == cand[c2][0] && cand[c][1] == cand[c2][1]
                        && cand[c][2] == cand[c2][2]) ? 1 : 0;
            }
        }
        MPI_Allreduce( MPI_IN_PLACE, same, 16, MPI_INT, MPI_MIN, comm );
        halo_trial_ncfg = 0;
        for ( c = 0; c < 4; ++c )
        {
            keep[c] = TRUE;
            for ( c2 = 0; c2 < c; ++c2 )
            {
                if ( keep[c2] == TRUE && same[4 * c + c2] == 1 )
                {
                    keep[c] = FALSE;
                }
            }
            if ( keep[c] == TRUE )
            {
                for ( d = 0; d < 3; ++d )
                {
                    halo_trial_cfg[halo_trial_ncfg][d] = cand[c][d];
                }
                halo_trial_id[halo_trial_ncfg] = c;
                halo_trial_best[halo_trial_ncfg] = -1.0;
                ++halo_trial_ncfg;
            }
        }
        halo_trial_win = 0;
        halo_trial_wsteps = 0;
        halo_trial_tlast = now;
        halo_tune_phase = (halo_trial_ncfg > 1) ? 2 : 3;
        Halo_Tune_Apply( );
    }
    else if ( halo_tune_phase == 2 )
    {
        /* wall time of the step that just ended; the first step after a switch is not used */
        if ( halo_trial_wsteps > 0 )
        {
            halo_trial_smp[halo_trial_wsteps - 1] = now - halo_trial_tlast;
        }
        halo_trial_tlast = now;
        ++halo_trial_wsteps;
        if ( halo_trial_wsteps > HALO_TRIAL_STEPS )
        {
            /* median step of the window (drops reneighbor steps), max over ranks */
            for ( k = 1; k < HALO_TRIAL_STEPS; ++k )
            {
                t = halo_trial_smp[k];
                for ( k2 = k - 1; k2 >= 0 && halo_trial_smp[k2] > t; --k2 )
                {
                    halo_trial_smp[k2 + 1] = halo_trial_smp[k2];
                }
                halo_trial_smp[k2 + 1] = t;
            }
            med = 0.5 * (halo_trial_smp[(HALO_TRIAL_STEPS - 1) / 2]
                    + halo_trial_smp[HALO_TRIAL_STEPS / 2]);
            MPI_Allreduce( MPI_IN_PLACE, &med, 1, MPI_DOUBLE, MPI_MAX, comm );
            c = halo_trial_win % halo_trial_ncfg;
            /* best window over the rounds (drops slow phases of the machine) */
            if ( halo_trial_best[c] < 0.0 || med < halo_trial_best[c] )
            {
                halo_trial_best[c] = med;
            }
            ++halo_trial_win;
            if ( halo_trial_win >= HALO_TRIAL_ROUNDS * halo_trial_ncfg )
            {
                best = 0;
                for ( c = 0; c < halo_trial_ncfg; ++c )
                {
                    if ( halo_trial_best[c] < halo_trial_best[best] )
                    {
                        best = c;
                    }
                    if ( rank == MASTER_NODE )
                    {
                        Halo_Tune_Print_Cfg( b, halo_trial_cfg[c] );
                        fprintf( stderr, "[INFO] halo transport trial %s (rank 0: %s): %.3f ms per step\n",
                                cand_name[halo_trial_id[c]], b, 1.0e3 * halo_trial_best[c] );
                    }
                }
                for ( d = 0; d < 3; ++d )
                {
                    halo_tune_choice[d] = halo_trial_cfg[best][d];
                }
                halo_tune_phase = 3;
                if ( rank == MASTER_NODE )
                {
                    Halo_Tune_Print_Cfg( b, halo_tune_choice );
                    fprintf( stderr, "[INFO] halo transport chosen at step %d: %s (rank 0: %s)\n",
                            halo_tune_pos, cand_name[halo_trial_id[best]], b );
                }
            }
            halo_trial_wsteps = 0;
            Halo_Tune_Apply( );
        }
    }
}

/*****************************************************************************
 * mgpu step 151: the exchange path chosen by timing (PUREMD_MGPU_AUTO=1, default off).
 * The candidates are tried in turn, each for the steps between two setups of the
 * ghost region (the lists and the shared memory of a path are set up there), in
 * HA_ROUNDS rounds. The measure of a candidate is the median wall time of a step in
 * its interval, the largest over the ranks, and the smallest over the rounds.
 * Candidates:
 *   staged exchange with host buffers        staged exchange with device buffers
 *   direct exchange with host buffers        direct exchange with device buffers
 *   direct exchange through the shared memory of the node (neighbors on other nodes
 *     with MPI)
 *   the same with the charge solver queued across ranks (all ranks on one node)
 * Device buffers are tried only if PUREMD_HALO_CUDA_AWARE (1, 2 or 3) says that MPI
 * takes them; 3 counts as 1 here. Every candidate computes the same values, so the
 * steps of the trials are valid steps of the run. With this switch PUREMD_FSAI_XRANK=2
 * and PUREMD_HALO_CHARGES=1 are the defaults, and PUREMD_HALO_DIRECT, PUREMD_HALO_SHM
 * and PUREMD_CG_SHM are not read.
 *****************************************************************************/
#define HA_MAXC (6)
#define HA_SMP (64)
#define HA_MIN_SMP (8)
/* steps of a candidate, if the ghost region is not set up anew earlier */
#define HA_WIN (20)
#define HA_ROUNDS (2)
static int ha_on = -1;
/* 0 before the first setup, 1 first steps (not timed), 2 trials, 3 chosen */
static int ha_phase = 0;
static int ha_user_ca = 0;
static int ha_nc = 0;
static int ha_win = 0;
/* per candidate: device buffers, direct, shared memory, queued solver */
static int ha_cfg[HA_MAXC][4];
static double ha_best[HA_MAXC];
/* wall times of the steps of the current interval */
static double ha_smp[HA_SMP];
static int ha_ns = 0;
static double ha_last = -1.0;
static int ha_queue = 0;
static int ha_queue_used = FALSE;
static int ha_setups = 0;


extern "C" int GPU_Halo_Auto( void )
{
    char const *e;

    if ( ha_on < 0 )
    {
        e = getenv( "PUREMD_MGPU_AUTO" );
        ha_on = (e != NULL && atoi( e ) == 1) ? 1 : 0;
    }

    return (ha_on == 1) ? TRUE : FALSE;
}


/* 1 if the charge solver is to run queued across ranks until the next setup of the
 * ghost region */
/* Called by the integrators once per step, before the positions are exchanged: takes
 * the wall time of the step that ended. TRUE: the candidate has had its steps; the
 * caller then repeats the setup of the ghost region (GPU_Copy_Self_Ghost_Index_Host_to_Device,
 * the same lists), which moves on to the next candidate. The count is the same on all
 * ranks. Without this the trials would last as long as the ghost region does, which is
 * hundreds of steps for a solid at low temperature. */
extern "C" int GPU_Halo_Auto_Step( void )
{
    double now;

    if ( GPU_Halo_Auto( ) == FALSE || ha_phase == 0 || ha_phase == 3 )
    {
        return FALSE;
    }

    now = MPI_Wtime( );
    if ( ha_last >= 0.0 && ha_ns < HA_SMP )
    {
        ha_smp[ha_ns++] = now - ha_last;
    }
    ha_last = now;

    return (ha_ns >= HA_WIN) ? TRUE : FALSE;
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


static char const * Halo_Auto_Name( int const * const c )
{
    if ( c[3] != 0 )
    {
        return "direct exchange through shared memory, charge solver queued";
    }
    if ( c[2] != 0 )
    {
        return "direct exchange through shared memory on the node";
    }
    if ( c[1] != 0 )
    {
        return (c[0] != 0) ? "direct exchange, device buffers" : "direct exchange, host buffers";
    }
    return (c[0] != 0) ? "staged exchange, device buffers" : "staged exchange, host buffers";
}


static void Halo_Auto_Apply( int const * const c )
{
    halo_cuda_aware = (c[0] != 0) ? ha_user_ca : 0;
    halo_direct = c[1];
    halo_direct_shm = c[2];
    ha_queue = c[3];
    ha_queue_used = FALSE;
    ha_ns = 0;
    ha_last = -1.0;
}


static void Halo_Auto_Add( int ca, int direct, int shm, int queue )
{
    ha_cfg[ha_nc][0] = ca;
    ha_cfg[ha_nc][1] = direct;
    ha_cfg[ha_nc][2] = shm;
    ha_cfg[ha_nc][3] = queue;
    ha_best[ha_nc] = -1.0;
    ++ha_nc;
}


/* called by every rank at each setup of the ghost region, before the lists of the new
 * region are set up; direct_ok: the direct exchange was in use in the interval that
 * ends here (the same value on every rank) */
static void Halo_Auto_Setup( reax_system const * const system,
        control_params const * const control, MPI_Comm comm, int direct_ok )
{
    static const int first[4] = { 0, 0, 0, 0 };
    int c, k, k2, cur, best, one_node, shared, ca;
    double med, t;

    ++ha_setups;

    if ( ha_phase == 3 )
    {
        return;
    }

    if ( ha_phase == 0 )
    {
        ha_user_ca = (halo_cuda_aware == 3) ? 1 : halo_cuda_aware;
        Halo_Auto_Apply( first );
        ha_phase = 1;
        return;
    }

    if ( ha_phase == 1 )
    {
        /* halo_node_of[r]: lowest rank on the node of rank r (set at the first setup) */
        one_node = (halo_node_of != NULL) ? TRUE : FALSE;
        shared = FALSE;
        for ( k = 0; halo_node_of != NULL && k < control->nprocs; ++k )
        {
            if ( halo_node_of[k] != halo_node_of[0] )
            {
                one_node = FALSE;
            }
            if ( halo_node_of[k] != k )
            {
                shared = TRUE;
            }
        }
        ca = (ha_user_ca >= 1) ? 1 : 0;
        ha_nc = 0;
        Halo_Auto_Add( 0, 0, 0, 0 );
        if ( ca == 1 )
        {
            Halo_Auto_Add( 1, 0, 0, 0 );
        }
        Halo_Auto_Add( 0, 1, 0, 0 );
        if ( ca == 1 )
        {
            Halo_Auto_Add( 1, 1, 0, 0 );
        }
        if ( shared == TRUE )
        {
            Halo_Auto_Add( ca, 1, 1, 0 );
        }
        if ( shared == TRUE && one_node == TRUE )
        {
            Halo_Auto_Add( ca, 1, 1, 1 );
        }
        ha_win = 0;
        ha_phase = 2;
        Halo_Auto_Apply( ha_cfg[0] );
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] exchange path (PUREMD_MGPU_AUTO=1): %d candidates, each timed for up to %d steps, %d rounds\n",
                    ha_nc, HA_WIN, HA_ROUNDS );
        }
        return;
    }

    /* the interval of a candidate ends here; with too few steps in it the candidate
     * goes on for another interval */
    if ( ha_ns < HA_MIN_SMP )
    {
        ha_last = -1.0;
        return;
    }

    cur = ha_win % ha_nc;
    for ( k = 1; k < ha_ns; ++k )
    {
        t = ha_smp[k];
        for ( k2 = k - 1; k2 >= 0 && ha_smp[k2] > t; --k2 )
        {
            ha_smp[k2 + 1] = ha_smp[k2];
        }
        ha_smp[k2 + 1] = t;
    }
    med = 0.5 * (ha_smp[(ha_ns - 1) / 2] + ha_smp[ha_ns / 2]);
    /* the path was not available: what ran was another candidate */
    if ( (ha_cfg[cur][1] != 0 && direct_ok == FALSE)
            || (ha_cfg[cur][3] != 0 && ha_queue_used == FALSE) )
    {
        med = 1.0e30;
    }
    MPI_Allreduce( MPI_IN_PLACE, &med, 1, MPI_DOUBLE, MPI_MAX, comm );
    if ( ha_best[cur] < 0.0 || med < ha_best[cur] )
    {
        ha_best[cur] = med;
    }
    ++ha_win;

    if ( ha_win >= HA_ROUNDS * ha_nc )
    {
        best = 0;
        for ( c = 0; c < ha_nc; ++c )
        {
            if ( ha_best[c] < ha_best[best] )
            {
                best = c;
            }
            if ( system->my_rank == MASTER_NODE )
            {
                if ( ha_best[c] < 1.0e29 )
                {
                    fprintf( stderr, "[INFO] exchange path trial: %s: %.3f ms per step\n",
                            Halo_Auto_Name( ha_cfg[c] ), 1.0e3 * ha_best[c] );
                }
                else
                {
                    fprintf( stderr, "[INFO] exchange path trial: %s: not available\n",
                            Halo_Auto_Name( ha_cfg[c] ) );
                }
            }
        }
        ha_phase = 3;
        Halo_Auto_Apply( ha_cfg[best] );
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] exchange path chosen at setup %d of the ghost region: %s\n",
                    ha_setups, Halo_Auto_Name( ha_cfg[best] ) );
        }
    }
    else
    {
        Halo_Auto_Apply( ha_cfg[ha_win % ha_nc] );
    }
}

#define HALO_TAG (7000)
#define HALO_KIND_REAL (0)
#define HALO_KIND_RVEC2 (1)
#define HALO_KIND_POS (2)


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
    ++halo_setup_epoch;

    if ( halo_enabled < 0 )
    {
        e = getenv( "PUREMD_GPU_HALO" );
        halo_enabled = (e == NULL || atoi( e ) != 0) ? 1 : 0;
        e = getenv( "PUREMD_HALO_CUDA_AWARE" );
        halo_cuda_aware = (e != NULL) ? atoi( e ) : 0;
        if ( halo_cuda_aware < 0 || halo_cuda_aware > 3 )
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

    /* mgpu step 151: the path for the steps up to the next setup (PUREMD_MGPU_AUTO=1) */
    if ( GPU_Halo_Auto( ) == TRUE )
    {
        Halo_Auto_Setup( system, control, mpi_data->comm_mesh3D, direct_was_ok );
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

    if ( halo_batch < 0 )
    {
        e = getenv( "PUREMD_HALO_BATCH" );
        halo_batch = (e == NULL || atoi( e ) != 0) ? 1 : 0;
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] device halo batching: %s\n",
                    (halo_batch == 1 && halo_cuda_aware >= 1) ? "on (dimensions with device buffers)"
                    : ((halo_batch == 1) ? "off (needs PUREMD_HALO_CUDA_AWARE=1)" : "off") );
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
        for ( d2 = 0; d2 < 3; ++d2 )
        {
            ca = (halo_cuda_aware >= 1) ? 1 : 0;
            for ( k2 = 0; k2 < 2; ++k2 )
            {
                if ( (halo_cuda_aware == 1 || halo_cuda_aware == 3) && halo_self[2 * d2 + k2] == FALSE
                        && node_of[halo_rank[2 * d2 + k2]] != node_of[me] )
                {
                    ca = 0;
                }
            }
            halo_ca_dim[d2] = ca;
        }
        if ( halo_cuda_aware == 3 )
        {
            for ( d2 = 0; d2 < 3; ++d2 )
            {
                halo_tune_hyb[d2] = halo_ca_dim[d2];
            }
            Halo_Tune_Apply( );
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
    Halo_Direct_Setup( system, control, mpi_data, ok );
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
static int hd_host_wait_mode = 0;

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
        e = getenv( "PUREMD_HALO_DIRECT_COLL" );
        halo_direct_coll = (e == NULL || atoi( e ) != 0) ? 1 : 0;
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
            /* transport as for the staged exchange: 0 host buffers, 1 and 3 device buffers
             * on the node, 2 device buffers everywhere */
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


/* one direct round: the ghost entries of x (kind as in Halo_Dist) from their owners */
static void Halo_Direct_Dist( reax_system const * const system, MPI_Comm comm, int kind,
        void * const x, cudaStream_t s, int block_size, size_t es )
{
    const int S = hd_soff[hd_np], R = hd_roff[hd_np];
    const int S0 = hd_soff[hd_nshm], R0 = hd_roff[hd_nshm];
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

    if ( hd_nself > 0 )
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
            if ( kind == HALO_KIND_REAL )
            {
                k_halo_pack_real <<< k, block_size, 0, s >>>
                    ( (real *) x, (real *) sb, (int *) hd_sidx, S0 );
            }
            else if ( kind == HALO_KIND_RVEC2 )
            {
                k_halo_pack_rvec2 <<< k, block_size, 0, s >>>
                    ( (rvec2 *) x, (rvec2 *) sb, (int *) hd_sidx, S0 );
            }
            else
            {
                k_halo_pack_pos <<< k, block_size, 0, s >>>
                    ( (reax_atom *) x, (rvec *) sb, (int *) hd_sidx, S0 );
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
            if ( kind == HALO_KIND_REAL )
            {
                k_halo_pack_real <<< k, block_size, 0, s >>>
                    ( (real *) x, (real *) hd_dsbuf_c[ch], ((int *) hd_sidx) + S0, S - S0 );
            }
            else if ( kind == HALO_KIND_RVEC2 )
            {
                k_halo_pack_rvec2 <<< k, block_size, 0, s >>>
                    ( (rvec2 *) x, (rvec2 *) hd_dsbuf_c[ch], ((int *) hd_sidx) + S0, S - S0 );
            }
            else
            {
                k_halo_pack_pos <<< k, block_size, 0, s >>>
                    ( (reax_atom *) x, (rvec *) hd_dsbuf_c[ch], ((int *) hd_sidx) + S0, S - S0 );
            }
        }
        if ( hd_nhost > 0 )
        {
            Halo_Grow_Host( &hd_hsbuf_c[ch], &hd_hsbuf_size_c[ch], es * (S - S0 + 1) );
            Halo_Grow_Host( &hd_hrbuf_c[ch], &hd_hrbuf_size_c[ch], es * (R - R0 + 1) );
            for ( p = hd_nshm; p < hd_np; ++p )
            {
                if ( hd_tr[p] == HD_TR_HOST && hd_soff[p + 1] > hd_soff[p] )
                {
                    cudaMemcpyAsync( (char *) hd_hsbuf_c[ch] + es * (hd_soff[p] - S0),
                            (char *) hd_dsbuf_c[ch] + es * (hd_soff[p] - S0),
                            es * (hd_soff[p + 1] - hd_soff[p]), cudaMemcpyDeviceToHost, s );
                }
            }
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );

        nreq = 0;
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Irecv( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hrbuf_c[ch] : (char *) hd_drbuf_c[ch])
                    + es * (hd_roff[p] - R0), (int) (es * (hd_roff[p + 1] - hd_roff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 40, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        for ( p = hd_nshm; p < hd_np; ++p )
        {
            ret = MPI_Isend( ((hd_tr[p] == HD_TR_HOST) ? (char *) hd_hsbuf_c[ch] : (char *) hd_dsbuf_c[ch])
                    + es * (hd_soff[p] - S0), (int) (es * (hd_soff[p + 1] - hd_soff[p])), MPI_BYTE,
                    hd_rank[p], HALO_TAG + 40, comm, &req[nreq++] );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        ret = MPI_Waitall( nreq, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( p = hd_nshm; p < hd_np; ++p )
        {
            if ( hd_tr[p] == HD_TR_HOST && hd_roff[p + 1] > hd_roff[p] )
            {
                cudaMemcpyAsync( (char *) hd_drbuf_c[ch] + es * (hd_roff[p] - R0),
                        (char *) hd_hrbuf_c[ch] + es * (hd_roff[p] - R0),
                        es * (hd_roff[p + 1] - hd_roff[p]), cudaMemcpyHostToDevice, s );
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
            sg.off[p] = hd_roff[p];
            sg.src[p] = (p < hd_nshm)
                ? hd_dbase + (size_t) hd_pnode[p] * hd_rsize + HD_PAGE
                    + (size_t) (2 * ch + ring) * hd_bufb + es * hd_poff[p]
                : (char *) hd_drbuf_c[ch] + es * (hd_roff[p] - R0);
        }
        sg.off[hd_np] = R;
        k = (R + block_size - 1) / block_size;
        if ( kind == HALO_KIND_REAL )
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
    int tune;
    double tt0;

    es = (kind == HALO_KIND_REAL) ? sizeof(real)
        : ((kind == HALO_KIND_RVEC2) ? sizeof(rvec2) : sizeof(rvec));
    xb = (char *) x;

    /* mgpu step 3g: transport autotuning */
    tune = -1;
    tt0 = 0.0;
    if ( halo_cuda_aware == 3 && halo_tune_phase < 3 )
    {
        if ( kind == HALO_KIND_POS )
        {
            Halo_Tune_Step( comm, system->my_rank );
        }
        if ( halo_tune_phase == 1 )
        {
            tune = (halo_tune_kc[kind]++) & 1;
            for ( d = 0; d < 3; ++d )
            {
                halo_ca_dim[d] = tune;
            }
            cudaStreamSynchronize( s );
        }
    }

    for ( d = 0; d < 3; ++d )
    {
        if ( tune >= 0 )
        {
            tt0 = MPI_Wtime( );
        }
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

        if ( halo_batch == 1 && halo_ca_dim[d] == 1 )
        {
            Halo_Dist_Dim_Batched( comm, kind, x, d, dx, s, block_size, es );
            if ( tune >= 0 )
            {
                cudaStreamSynchronize( s );
                halo_tune_t[2 * d + tune] += MPI_Wtime( ) - tt0;
                halo_tune_n[2 * d + tune] += 1.0;
            }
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
        if ( tune >= 0 )
        {
            cudaStreamSynchronize( s );
            halo_tune_t[2 * d + tune] += MPI_Wtime( ) - tt0;
            halo_tune_n[2 * d + tune] += 1.0;
        }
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

    if ( halo_direct_ok == FALSE )
    {
        Halo_Dist_Staged( system, mpi_data, kind, x, s, block_size );
        return;
    }

    Halo_Direct_Dist( system, mpi_data->comm_mesh3D, kind, x, s, block_size, es );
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

        if ( halo_batch == 1 && halo_ca_dim[d] == 1 && halo_merge[d] == TRUE )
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
/* mgpu step 151: PUREMD_FSAI_XRANK=2 keeps the same preconditioner with one halo exchange
 * per application instead of two. The rows of G of the ghost atoms next to the native
 * atoms are built on this rank too (from the positions, like the native rows), so after
 * the Dist of r the products t = G r of those rows are computed here and p = G^T t of the
 * native atoms needs no Coll. A ghost row that reaches a native atom needs atoms up to
 * 2 fsai_rcut outside the domain, which the halo (at least nonb_cut deep) must cover:
 * otherwise the switch falls back to 1.
 * Value of gpu_fsai_xr: FALSE (factor of the native block only), TRUE (Dist of r and
 * Coll of p), 2 (ghost rows, the default with several ranks). */
int gpu_fsai_xr = FALSE;


extern "C" int GPU_Fsai_Cross_Rank( control_params const * const control )
{
    static int enabled = -1;
    char const *e;

    if ( enabled < 0 )
    {
        e = getenv( "PUREMD_FSAI_XRANK" );
        /* 2 by default where the halo covers it; PUREMD_FSAI_XRANK=1: Dist of r and
         * Coll of p (the default before Dec 10, 2026) */
        enabled = (e == NULL) ? 2 : atoi( e );
        if ( enabled != 0 && enabled != 2 )
        {
            enabled = 1;
        }
        if ( enabled == 2 && 2.0 * control->fsai_rcut > control->nonb_cut )
        {
            if ( e != NULL )
            {
                fprintf( stderr, "[WARNING] PUREMD_FSAI_XRANK=2 needs 2 fsai_rcut <= nonb_cut: using 1\n" );
            }
            enabled = 1;
        }
    }

    return (enabled != 0 && control->nprocs > 1 && gpu_halo_ok == TRUE) ? enabled : FALSE;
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

        if ( halo_batch == 1 && halo_ca_dim[d] == 1 && halo_merge[d] == TRUE )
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
