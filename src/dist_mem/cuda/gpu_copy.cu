
#include <stdlib.h>
#include "gpu_copy.h"

#include "gpu_utils.h"

#include "../list.h"
#include "../vector.h"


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

    cudaStreamSynchronize( control->gpu_streams[0] );
}
