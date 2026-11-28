
#include <stdlib.h>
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
extern "C" void GPU_Copy_Atoms_Host_to_Device( reax_system * const system,
        control_params const * const control )
{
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

    gpu_halo_ok = FALSE;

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


/* Dist (and the position update of Comm_Atoms for kind HALO_KIND_POS) */
static void Halo_Dist( reax_system const * const system, mpi_datatypes * const mpi_data,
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
extern "C" int GPU_Halo_Coll_Forces( reax_system const * const system,
        mpi_datatypes * const mpi_data, rvec * const f, int block_size,
        cudaStream_t s )
{
    int d, k, dir, ret, nreq, blocks;
    size_t const es = sizeof(rvec);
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
int gpu_fsai_xr = FALSE;


extern "C" int GPU_Fsai_Cross_Rank( control_params const * const control )
{
    static int enabled = -1;
    char const *e;

    if ( enabled < 0 )
    {
        e = getenv( "PUREMD_FSAI_XRANK" );
        enabled = (e == NULL || atoi( e ) != 0) ? 1 : 0;
    }

    return (enabled == 1 && control->nprocs > 1 && gpu_halo_ok == TRUE) ? TRUE : FALSE;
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
