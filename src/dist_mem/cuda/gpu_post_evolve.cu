
#include "gpu_post_evolve.h"

#include "gpu_utils.h"

#include "../vector.h"


/* remove translation and rotational terms from center of mass velocities */
GPU_GLOBAL void k_remove_center_of_mass_velocities( reax_atom * const my_atoms, 
        real xcm_x, real xcm_y, real xcm_z, real vcm_x, real vcm_y, real vcm_z,
        real avcm_x, real avcm_y, real avcm_z, int n )
{
    int i;
    rvec diff, cross, xcm, vcm, avcm;

    /* the center of mass data lives in host memory, so it is passed by value */
    xcm[0] = xcm_x;
    xcm[1] = xcm_y;
    xcm[2] = xcm_z;
    vcm[0] = vcm_x;
    vcm[1] = vcm_y;
    vcm[2] = vcm_z;
    avcm[0] = avcm_x;
    avcm[1] = avcm_y;
    avcm[2] = avcm_z;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    /* remove translational term */
    rvec_ScaledAdd( my_atoms[i].v, -1.0, vcm );

    /* remove rotational term */
    rvec_ScaledSum( diff, 1.0, my_atoms[i].x, -1.0, xcm );
    rvec_Cross( cross, avcm, diff );
    rvec_ScaledAdd( my_atoms[i].v, -1.0, cross );
}


extern "C" void GPU_Remove_CoM_Velocities( reax_system * const system,
        control_params const * const control, simulation_data const * const data )
{
    k_remove_center_of_mass_velocities <<< control->blocks_n, control->gpu_block_size,
                                       0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, data->xcm[0], data->xcm[1], data->xcm[2],
          data->vcm[0], data->vcm[1], data->vcm[2],
          data->avcm[0], data->avcm[1], data->avcm[2], system->n );
    cudaCheckError( );
}
