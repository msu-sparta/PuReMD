
#include "gpu_reset_tools.h"

#include "gpu_list.h"
#include "gpu_utils.h"

#include "../reset_tools.h"
#include "../vector.h"


GPU_GLOBAL void k_reset_workspace( real * const CdDelta,
        real * const CdDelta_bonds, real * const CdDelta_multi, real * const CdDelta_tor,
        rvec * const f,
        rvec * const f_hb,
        rvec * const f_vdw_clmb,
        rvec * const f_tor,
        int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    CdDelta[i] = 0.0;
    CdDelta_bonds[i] = 0.0;
    CdDelta_multi[i] = 0.0;
    CdDelta_tor[i] = 0.0;
    rvec_MakeZero( f[i] );
    rvec_MakeZero( f_hb[i] );
    rvec_MakeZero( f_vdw_clmb[i] );
    rvec_MakeZero( f_tor[i] );
}


GPU_GLOBAL void k_reset_hindex( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, int * const hindex, int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    my_atoms[i].Hindex = i;

    if ( sbp[ my_atoms[i].type ].p_hbond == H_ATOM
            || sbp[ my_atoms[i].type ].p_hbond == H_BONDING_ATOM ) {
        atomicAdd( hindex, 1 );
    }
}


GPU_GLOBAL void k_reset_atomic_forces( rvec * const f,
        rvec * const f_hb,
        rvec * const f_vdw_clmb,
        rvec * const f_tor,
        int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    rvec_MakeZero( f[i] );
    rvec_MakeZero( f_hb[i] );
    rvec_MakeZero( f_vdw_clmb[i] );
    rvec_MakeZero( f_tor[i] );
}

void GPU_Reset_Workspace( reax_system const * const system,
        control_params const * const control, storage * const workspace, cudaStream_t s )
{
    int blocks;

    blocks = system->total_cap / control->gpu_block_size
        + ((system->total_cap % control->gpu_block_size == 0 ) ? 0 : 1);

    k_reset_workspace <<< blocks, control->gpu_block_size, 0, s >>>
        ( workspace->d_workspace->CdDelta,
          workspace->d_workspace->CdDelta_bonds, workspace->d_workspace->CdDelta_multi,
          workspace->d_workspace->CdDelta_tor,
          workspace->d_workspace->f,
          workspace->d_workspace->f_hb,
          workspace->d_workspace->f_vdw_clmb,
          workspace->d_workspace->f_tor,
          system->total_cap );
    cudaCheckError( );
}


void GPU_Reset_Atoms_HBond_Indices( reax_system * const system,
        control_params const * const control, storage * const workspace )
{
    sCudaMemsetAsync( system->d_num_H_atoms, 0, sizeof(int), 
            control->gpu_streams[0], __FILE__, __LINE__ );

    k_reset_hindex <<< control->blocks_N, control->gpu_block_size,
                   0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, 
          system->d_num_H_atoms,
          system->N );
    cudaCheckError( );


    sCudaMemcpyAsync( &system->num_H_atoms, system->d_num_H_atoms, sizeof(int), 
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );

    cudaStreamSynchronize( control->gpu_streams[0] );
}


static void GPU_Reset_Atomic_Forces( reax_system const * const system,
        control_params const * const control, storage * const workspace )
{
    int blocks;

    blocks = system->total_cap / control->gpu_block_size
        + ((system->total_cap % control->gpu_block_size == 0 ) ? 0 : 1);

    k_reset_atomic_forces <<< blocks, control->gpu_block_size, 0, control->gpu_streams[0] >>>
        ( workspace->d_workspace->f,
          workspace->d_workspace->f_hb,
          workspace->d_workspace->f_vdw_clmb,
          workspace->d_workspace->f_tor,
          system->total_cap );
    cudaCheckError( );
}


extern "C" void GPU_Reset( reax_system * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists, int renbr )
{
    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && renbr == TRUE ) {
        GPU_Reset_Atoms_HBond_Indices( system, control, workspace );
    }

    GPU_Reset_Atomic_Forces( system, control, workspace );

    Reset_Simulation_Data( data );

    if ( control->virial ) {
        Reset_Pressures( data );
    }
}
