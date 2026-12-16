#include "hip/hip_runtime.h"

#include "gpu_system_props.h"

#include "gpu_copy.h"
#include "gpu_helpers.h"
#include "gpu_random.h"
#include "gpu_reduction.h"
#include "gpu_utils.h"
#include "gpu_vector.h"

#include "../comm_tools.h"
#include "../tool_box.h"
#include "../vector.h"

#include <hipcub/config.hpp>
#include <hipcub/block/block_reduce.hpp>


/* mask used to determine which threads within a warp participate in operations */
#define FULL_WARP_MASK FULL_LANE_MASK


//#if (__CUDACC_VER_MAJOR__ >= 9)
//  #define __SHFL_DOWN(m,v,d) __shfl_down_sync(m,v,d)
//  #define __BALLOT(m,p) __ballot_sync(m,p)
//#else
  #define __SHFL_DOWN(m,v,d) __shfl_down_sync(m,v,d)
  #define __BALLOT(m,p) __ballot_sync(m,p)
//#endif


GPU_GLOBAL void k_center_of_mass_xcm( single_body_parameters const * const sbp,
        reax_atom const * const atoms, rvec * const xcm_g, size_t n )
{
    extern __shared__ hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage temp_block[];
    unsigned int i;
    rvec xcm;
    real m;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_Scale( xcm, m, atoms[i].x );
    }
    else
    {
        rvec_MakeZero( xcm );
    }

    xcm[0] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(xcm[0]);
    __syncthreads( );
    xcm[1] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(xcm[1]);
    __syncthreads( );
    xcm[2] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(xcm[2]);

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
#if defined(GPU_KERNEL_ATOMIC)
        atomicAdd( (double *) &xcm_g[0][0], (double) xcm[0] );
        atomicAdd( (double *) &xcm_g[0][1], (double) xcm[1] );
        atomicAdd( (double *) &xcm_g[0][2], (double) xcm[2] );
#else
        rvec_Copy( xcm_g[blockIdx.x], xcm );
#endif
    }
}


GPU_GLOBAL void k_center_of_mass_vcm( single_body_parameters const * const sbp,
        reax_atom const * const atoms, rvec * const vcm_g, size_t n )
{
    extern __shared__ hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage temp_block[];
    unsigned int i;
    real m;
    rvec vcm;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_Scale( vcm, m, atoms[i].v );
    }
    else
    {
        rvec_MakeZero( vcm );
    }

    vcm[0] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(vcm[0]);
    __syncthreads( );
    vcm[1] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(vcm[1]);
    __syncthreads( );
    vcm[2] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(vcm[2]);

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
#if defined(GPU_KERNEL_ATOMIC)
        atomicAdd( (double *) &vcm_g[0][0], (double) vcm[0] );
        atomicAdd( (double *) &vcm_g[0][1], (double) vcm[1] );
        atomicAdd( (double *) &vcm_g[0][2], (double) vcm[2] );
#else
        rvec_Copy( vcm_g[blockIdx.x], vcm );
#endif
    }
}


GPU_GLOBAL void k_center_of_mass_amcm( single_body_parameters const * const sbp,
        reax_atom const * const atoms, rvec * const amcm_g, size_t n )
{
    extern __shared__ hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage temp_block[];
    unsigned int i;
    real m;
    rvec amcm;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_Cross( amcm, atoms[i].x, atoms [i].v );
        rvec_Scale( amcm, m, amcm );
    }
    else
    {
        rvec_MakeZero( amcm );
    }

    amcm[0] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(amcm[0]);
    __syncthreads( );
    amcm[1] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(amcm[1]);
    __syncthreads( );
    amcm[2] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(amcm[2]);

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
#if defined(GPU_KERNEL_ATOMIC)
        atomicAdd( (double *) &amcm_g[0][0], (double) amcm[0] );
        atomicAdd( (double *) &amcm_g[0][1], (double) amcm[1] );
        atomicAdd( (double *) &amcm_g[0][2], (double) amcm[2] );
#else
        rvec_Copy( amcm_g[blockIdx.x], amcm );
#endif
    }
}


GPU_GLOBAL void k_compute_inertial_tensor_blocks( real const * const input,
        real * const output, size_t n )
{
    extern __shared__ real t_s[];
    unsigned int i, index;
    int offset;
    real a0, a1, a2, a3, a4, a5;

    /* one block (power-of-two size); thread j sums entries j, j + blockDim.x, ... */
    a0 = 0.0;
    a1 = 0.0;
    a2 = 0.0;
    a3 = 0.0;
    a4 = 0.0;
    a5 = 0.0;
    for ( i = threadIdx.x; i < n; i += blockDim.x )
    {
        a0 += input[ i * 6 ];
        a1 += input[ i * 6 + 1 ];
        a2 += input[ i * 6 + 2 ];
        a3 += input[ i * 6 + 3 ];
        a4 += input[ i * 6 + 4 ];
        a5 += input[ i * 6 + 5 ];
    }
    t_s[ 6 * threadIdx.x ] = a0;
    t_s[ 6 * threadIdx.x + 1 ] = a1;
    t_s[ 6 * threadIdx.x + 2 ] = a2;
    t_s[ 6 * threadIdx.x + 3 ] = a3;
    t_s[ 6 * threadIdx.x + 4 ] = a4;
    t_s[ 6 * threadIdx.x + 5 ] = a5;
    __syncthreads( );

    for ( offset = blockDim.x / 2; offset > 0; offset >>= 1 )
    {
        if ( threadIdx.x < offset )
        {
            index = 6 * (threadIdx.x + offset);
            t_s[ 6 * threadIdx.x ] += t_s[ index ];
            t_s[ 6 * threadIdx.x + 1 ] += t_s[ index + 1 ];
            t_s[ 6 * threadIdx.x + 2 ] += t_s[ index + 2 ];
            t_s[ 6 * threadIdx.x + 3 ] += t_s[ index + 3 ];
            t_s[ 6 * threadIdx.x + 4 ] += t_s[ index + 4 ];
            t_s[ 6 * threadIdx.x + 5 ] += t_s[ index + 5 ];
        }
        __syncthreads( );
    }

    if ( threadIdx.x == 0 )
    {
        output[0] = t_s[0];
        output[1] = t_s[1];
        output[2] = t_s[2];
        output[3] = t_s[3];
        output[4] = t_s[4];
        output[5] = t_s[5];
    }
}


GPU_GLOBAL void k_compute_inertial_tensor_xx_xy( single_body_parameters const * const sbp,
        reax_atom const * const atoms, real * const t_g, real xcm0, real xcm1,
        real xcm2, size_t n )
{
    extern __shared__ real xx_xy_s[];
    unsigned int i, index;
    lane_mask_t mask;
    int offset;
    real xx, xy, m;
    rvec diff, xcm;

    i = blockIdx.x * blockDim.x + threadIdx.x;
    mask = __BALLOT( FULL_WARP_MASK, i < n );
    xcm[0] = xcm0;
    xcm[1] = xcm1;
    xcm[2] = xcm2;

    /* a warp without atoms contributes zero */
    if ( threadIdx.x % WARP_SIZE == 0 )
    {
        xx_xy_s[2 * (threadIdx.x / WARP_SIZE)] = 0.0;
        xx_xy_s[2 * (threadIdx.x / WARP_SIZE) + 1] = 0.0;
    }

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_ScaledSum( diff, 1.0, atoms[i].x, -1.0, xcm );
        xx = diff[0] * diff[0] * m;
        xy = diff[0] * diff[1] * m;

        /* warp-level sum using registers within a warp */
        for ( offset = warpSize >> 1; offset > 0; offset /= 2 )
        {
            xx += __SHFL_DOWN( mask, xx, offset );
            xy += __SHFL_DOWN( mask, xy, offset );
        }

        /* first thread within a warp writes warp-level sum to shared memory */
        if ( threadIdx.x % warpSize == 0 )
        {
            xx_xy_s[2 * (threadIdx.x / WARP_SIZE)] = xx;    
            xx_xy_s[2 * (threadIdx.x / WARP_SIZE) + 1] = xy;    
        }
    }
    __syncthreads( );

    /* block-level sum using shared memory */
    for ( offset = (blockDim.x / WARP_SIZE) >> 1; offset > 0; offset >>= 1 )
    {
        if ( threadIdx.x < offset )
        {
            index = 2 * (threadIdx.x + offset);
            xx_xy_s[ 2 * threadIdx.x ] += xx_xy_s[ index ];
            xx_xy_s[ 2 * threadIdx.x + 1 ] += xx_xy_s[ index + 1 ];
        }
        __syncthreads( );
    }

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
        t_g[ blockIdx.x * 6 ] = xx_xy_s[ 0 ];
        t_g[ blockIdx.x * 6 + 1 ] = xx_xy_s[ 1 ];
    }
}


GPU_GLOBAL void k_compute_inertial_tensor_xz_yy( single_body_parameters const * const sbp,
        reax_atom const * const atoms, real * const t_g, real xcm0, real xcm1,
        real xcm2, size_t n )
{
    extern __shared__ real xz_yy_s[];
    unsigned int i, index;
    lane_mask_t mask;
    int offset;
    real xz, yy, m;
    rvec diff, xcm;

    i = blockIdx.x * blockDim.x + threadIdx.x;
    mask = __BALLOT( FULL_WARP_MASK, i < n );
    xcm[0] = xcm0;
    xcm[1] = xcm1;
    xcm[2] = xcm2;

    /* a warp without atoms contributes zero */
    if ( threadIdx.x % WARP_SIZE == 0 )
    {
        xz_yy_s[2 * (threadIdx.x / WARP_SIZE)] = 0.0;
        xz_yy_s[2 * (threadIdx.x / WARP_SIZE) + 1] = 0.0;
    }

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_ScaledSum( diff, 1.0, atoms[i].x, -1.0, xcm );
        xz = diff[0] * diff[2] * m;
        yy = diff[1] * diff[1] * m;

        /* warp-level sum using registers within a warp */
        for ( offset = warpSize >> 1; offset > 0; offset /= 2 )
        {
            xz += __SHFL_DOWN( mask, xz, offset );
            yy += __SHFL_DOWN( mask, yy, offset );
        }

        /* first thread within a warp writes warp-level sum to shared memory */
        if ( threadIdx.x % warpSize == 0 )
        {
            xz_yy_s[2 * (threadIdx.x / WARP_SIZE)] = xz;    
            xz_yy_s[2 * (threadIdx.x / WARP_SIZE) + 1] = yy;    
        }
    }
    __syncthreads( );

    /* block-level sum using shared memory */
    for ( offset = (blockDim.x / WARP_SIZE) >> 1; offset > 0; offset >>= 1 )
    {
        if ( threadIdx.x < offset )
        {
            index = 2 * (threadIdx.x + offset);
            xz_yy_s[ 2 * threadIdx.x ] += xz_yy_s[ index ];
            xz_yy_s[ 2 * threadIdx.x + 1 ] += xz_yy_s[ index + 1 ];
        }
        __syncthreads( );
    }

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
        t_g[ blockIdx.x * 6 + 2 ] = xz_yy_s[ 0 ];
        t_g[ blockIdx.x * 6 + 3 ] = xz_yy_s[ 1 ];
    }
}


GPU_GLOBAL void k_compute_inertial_tensor_yz_zz( single_body_parameters const * const sbp,
        reax_atom const * const atoms, real * const t_g, real xcm0, real xcm1,
        real xcm2, size_t n )
{
    extern __shared__ real yz_zz_s[];
    unsigned int i, index;
    lane_mask_t mask;
    int offset;
    real yz, zz, m;
    rvec diff, xcm;

    i = blockIdx.x * blockDim.x + threadIdx.x;
    mask = __BALLOT( FULL_WARP_MASK, i < n );
    xcm[0] = xcm0;
    xcm[1] = xcm1;
    xcm[2] = xcm2;

    /* a warp without atoms contributes zero */
    if ( threadIdx.x % WARP_SIZE == 0 )
    {
        yz_zz_s[2 * (threadIdx.x / WARP_SIZE)] = 0.0;
        yz_zz_s[2 * (threadIdx.x / WARP_SIZE) + 1] = 0.0;
    }

    if ( i < n )
    {
        m = sbp[ atoms[i].type ].mass;
        rvec_ScaledSum( diff, 1.0, atoms[i].x, -1.0, xcm );
        yz = diff[1] * diff[2] * m;
        zz = diff[2] * diff[2] * m;

        /* warp-level sum using registers within a warp */
        for ( offset = warpSize >> 1; offset > 0; offset /= 2 )
        {
            yz += __SHFL_DOWN( mask, yz, offset );
            zz += __SHFL_DOWN( mask, zz, offset );
        }

        /* first thread within a warp writes warp-level sum to shared memory */
        if ( threadIdx.x % warpSize == 0 )
        {
            yz_zz_s[2 * (threadIdx.x / WARP_SIZE)] = yz;    
            yz_zz_s[2 * (threadIdx.x / WARP_SIZE) + 1] = zz;    
        }
    }
    __syncthreads( );

    /* block-level sum using shared memory */
    for ( offset = (blockDim.x / WARP_SIZE) >> 1; offset > 0; offset >>= 1 )
    {
        if ( threadIdx.x < offset )
        {
            index = 2 * (threadIdx.x + offset);
            yz_zz_s[ 2 * threadIdx.x ] += yz_zz_s[ index ];
            yz_zz_s[ 2 * threadIdx.x + 1 ] += yz_zz_s[ index + 1 ];
        }
        __syncthreads( );
    }

    /* one thread writes the block-level partial sum
     * of the reduction back to global memory */
    if ( threadIdx.x == 0 )
    {
        t_g[ blockIdx.x * 6 + 4 ] = yz_zz_s[ 0 ];
        t_g[ blockIdx.x * 6 + 5 ] = yz_zz_s[ 1 ];
    }
}


/* Copy the atom masses to a contigous array in global memory
 * for later reduction (sum) */
GPU_GLOBAL void k_compute_total_mass( single_body_parameters const * const sbp,
        reax_atom const * const my_atoms, real * const M_g, int n )
{
    unsigned int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    M_g[i] = sbp[ my_atoms[i].type ].mass;
}


GPU_GLOBAL void k_compute_kinetic_energy( single_body_parameters const * const sbp,
        reax_atom const * const my_atoms, real * const e_kin_g, int n )
{
    unsigned int i;
    rvec p;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    rvec_Scale( p, sbp[ my_atoms[i].type ].mass, my_atoms[i].v );
    e_kin_g[i] = rvec_Dot( p, my_atoms[i].v );
}


/* Generate zero atom velocities */
GPU_GLOBAL void k_atom_velocities_zero( reax_atom * const my_atoms, int n )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    rvec_MakeZero( my_atoms[i].v );
}


/* Generate random atom velocities according
 * to the prescribed initial temperature */
GPU_GLOBAL void k_atom_velocities_random( single_body_parameters const * const sbp,
        reax_atom * const my_atoms, real T, int n )
{
    int i;
    real m, scale, norm;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    GPU_rvec_Random( my_atoms[i].v );

    norm = SQR( norm3d( my_atoms[i].v[0], my_atoms[i].v[1], my_atoms[i].v[2] ) );
    m = sbp[ my_atoms[i].type ].mass;
    scale = SQRT( m * norm / (3.0 * K_B * T) );

    rvec_Scale( my_atoms[i].v, 1.0 / scale, my_atoms[i].v );
}


/* Diagonal of the virial of the forces of this rank: sum over its native and ghost
 * atoms of x_i f_i (f is the gradient of the energy), before the forces on the ghost
 * atoms are added to their owners. Every interaction term that a rank evaluates
 * uses the positions of its own copies of the atoms (ghost atoms at their periodic
 * images) and applies its whole gradient to these copies, so the sum over the ranks
 * is the virial of the system, and the image offsets of the neighbor and bond lists
 * are not needed (LAMMPS computes the virial of ReaxFF the same way,
 * virial_fdotr_compute). One block of GPU_BLOCK_SIZE threads sums its atoms. */
GPU_GLOBAL void k_compute_virial( reax_atom const * const my_atoms, rvec const * const f,
        rvec * const virial, int N )
{
    extern __shared__ hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage temp_block[];
    rvec w;
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < N )
    {
        w[0] = my_atoms[i].x[0] * f[i][0];
        w[1] = my_atoms[i].x[1] * f[i][1];
        w[2] = my_atoms[i].x[2] * f[i][2];
    }
    else
    {
        rvec_MakeZero( w );
    }

    w[0] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(w[0]);
    __syncthreads( );
    w[1] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(w[1]);
    __syncthreads( );
    w[2] = hipcub::BlockReduce<double, GPU_BLOCK_SIZE>(*temp_block).Sum(w[2]);

    if ( threadIdx.x == 0 )
    {
        atomicAdd( (double *) &virial[0][0], (double) w[0] );
        atomicAdd( (double *) &virial[0][1], (double) w[1] );
        atomicAdd( (double *) &virial[0][2], (double) w[2] );
    }
}


static void GPU_Compute_Momentum( reax_system * const system,
        control_params const * const control,
        storage * const workspace, rvec xcm, rvec vcm, rvec amcm )
{
    int blocks;
    rvec *spad;

    blocks = system->n / GPU_BLOCK_SIZE
        + (system->n % GPU_BLOCK_SIZE == 0 ? 0 : 1);

    sHipCheckMalloc( &workspace->d_workspace->scratch[0],
            &workspace->d_workspace->scratch_size[0],
#if defined(GPU_KERNEL_ATOMIC)
            sizeof(rvec),
#else
            sizeof(rvec) * (blocks + 1),
#endif
            __FILE__, __LINE__ );
    spad = (rvec *) workspace->d_workspace->scratch[0];

    // xcm
#if defined(GPU_KERNEL_ATOMIC)
    /* the kernel adds into one entry, which must start from zero */
    sHipMemsetAsync( spad, 0, sizeof(rvec), control->gpu_streams[0], __FILE__, __LINE__ );
#endif
    k_center_of_mass_xcm <<< blocks, GPU_BLOCK_SIZE,
                         sizeof(hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage),
                         control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad, system->n );
    hipCheckError( );
    
#if !defined(GPU_KERNEL_ATOMIC)
    GPU_Reduction_Sum( spad, &spad[blocks], blocks, 0, control->gpu_streams[0] );
#endif

    sHipMemcpyAsync( xcm,
#if defined(GPU_KERNEL_ATOMIC)
            spad,
#else
            &spad[blocks],
#endif
            sizeof(rvec), hipMemcpyDeviceToHost, control->gpu_streams[0],
            __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );
    
    // vcm
#if defined(GPU_KERNEL_ATOMIC)
    /* the kernel adds into one entry, which must start from zero */
    sHipMemsetAsync( spad, 0, sizeof(rvec), control->gpu_streams[0], __FILE__, __LINE__ );
#endif
    k_center_of_mass_vcm <<< blocks, GPU_BLOCK_SIZE,
                         sizeof(hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage),
                         control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad, system->n );
    hipCheckError( );
    
#if !defined(GPU_KERNEL_ATOMIC)
    GPU_Reduction_Sum( spad, &spad[blocks], blocks, 0, control->gpu_streams[0] );
#endif

    sHipMemcpyAsync( vcm,
#if defined(GPU_KERNEL_ATOMIC)
            spad,
#else
            &spad[blocks],
#endif
            sizeof(rvec), hipMemcpyDeviceToHost, control->gpu_streams[0],
            __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );
    
    // amcm
#if defined(GPU_KERNEL_ATOMIC)
    /* the kernel adds into one entry, which must start from zero */
    sHipMemsetAsync( spad, 0, sizeof(rvec), control->gpu_streams[0], __FILE__, __LINE__ );
#endif
    k_center_of_mass_amcm <<< blocks, GPU_BLOCK_SIZE,
                          sizeof(hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage),
                          control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad, system->n );
    hipCheckError( );
    
#if !defined(GPU_KERNEL_ATOMIC)
    GPU_Reduction_Sum( spad, &spad[blocks], blocks, 0, control->gpu_streams[0] );
#endif

    sHipMemcpyAsync( amcm, 
#if defined(GPU_KERNEL_ATOMIC)
            spad,
#else
            &spad[blocks],
#endif
            sizeof(rvec), hipMemcpyDeviceToHost, control->gpu_streams[0],
            __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );
}


static void GPU_Compute_Inertial_Tensor( reax_system * const system,
        control_params const * const control, storage * const workspace,
        real * const t, rvec my_xcm )
{
    real *spad;
    int red_threads;

    sHipCheckMalloc( &workspace->d_workspace->scratch[0],
            &workspace->d_workspace->scratch_size[0],
            sizeof(real) * 6 * (control->blocks_n + 1), __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[0];
    sHipMemsetAsync( spad, 0, sizeof(real) * 6 * (control->blocks_n + 1),
            control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

    k_compute_inertial_tensor_xx_xy <<< control->blocks_n, control->gpu_block_size,
                                sizeof(real) * 2 * (control->gpu_block_size / WARP_SIZE),
                                control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad,
          my_xcm[0], my_xcm[1], my_xcm[2], system->n );
    hipCheckError( );

    k_compute_inertial_tensor_xz_yy <<< control->blocks_n, control->gpu_block_size,
                                sizeof(real) * 2 * (control->gpu_block_size / WARP_SIZE),
                                control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad,
          my_xcm[0], my_xcm[1], my_xcm[2], system->n );
    hipCheckError( );

    k_compute_inertial_tensor_yz_zz <<< control->blocks_n, control->gpu_block_size,
                                sizeof(real) * 2 * (control->gpu_block_size / WARP_SIZE),
                                control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad,
          my_xcm[0], my_xcm[1], my_xcm[2], system->n );
    hipCheckError( );

    /* reduction of block-level partial sums for inertial tensor
     * (one block of a power-of-two size <= 1024, mgpu fix) */
    red_threads = 32;
    while ( red_threads < control->blocks_n && red_threads < 1024 )
    {
        red_threads *= 2;
    }
    k_compute_inertial_tensor_blocks <<< 1, red_threads,
                                     sizeof(real) * 6 * red_threads,
                                     control->gpu_streams[0] >>>
        ( spad, &spad[6 * control->blocks_n], control->blocks_n );
    hipCheckError( );

    sHipMemcpyAsync( t, &spad[6 * control->blocks_n],
        sizeof(real) * 6, hipMemcpyDeviceToHost,
        control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );
}


/* Initialize atom velocities according to the prescribed parameters */
void GPU_Generate_Initial_Velocities( reax_system * const system,
        control_params const * const control, real T )
{
    if ( T <= 0.1 || control->random_vel == FALSE ) {
        /* warnings if conflicts between initial temperature and control file parameter */
        if ( control->random_vel == TRUE ) {
            fprintf( stderr, "[ERROR] conflicting control file parameters\n" );
            fprintf( stderr, "[INFO] random_vel = 1 and small initial temperature (t_init = %f)\n", T );
            fprintf( stderr, "[INFO] set random_vel = 0 to resolve this (atom initial velocites set to zero)\n" );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        } else if ( T > 0.1 ) {
            fprintf( stderr, "[ERROR] conflicting control file paramters\n" );
            fprintf( stderr, "[INFO] random_vel = 0 and large initial temperature (t_init = %f)\n", T );
            fprintf( stderr, "[INFO] set random_vel = 1 to resolve this (random atom initial velocites according to t_init)\n" );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        }

        k_atom_velocities_zero <<< control->blocks_n, control->gpu_block_size,
                               0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, system->n );
    } else {
        if ( T <= 0.0 ) {
            fprintf( stderr, "[ERROR] random atom initial velocities specified with invalid temperature (%f). Terminating...\n",
                  T );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        }

        GPU_Randomize( );

        k_atom_velocities_random <<< control->blocks_n, control->gpu_block_size,
                                 0, control->gpu_streams[0] >>>
            ( system->reax_param.d_sbp, system->d_my_atoms, T, system->n );
    }
}


extern "C" void GPU_Compute_Kinetic_Energy( reax_system * const system,
        control_params const * const control, storage * const workspace,
        simulation_data * const data, MPI_Comm comm )
{
    int ret;
    real *kinetic_energy;

    sHipCheckMalloc( &workspace->d_workspace->scratch[0],
            &workspace->d_workspace->scratch_size[0],
            sizeof(real) * (system->n + 1), __FILE__, __LINE__ );
    kinetic_energy = (real *) workspace->d_workspace->scratch[0];

    k_compute_kinetic_energy <<< control->blocks_n, control->gpu_block_size,
                             0, control->gpu_streams[0] >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, kinetic_energy, system->n );
    hipCheckError( );

    GPU_Reduction_Sum( kinetic_energy, &kinetic_energy[system->n], system->n,
            0, control->gpu_streams[0] );

    sHipMemcpyAsync( &data->my_en[E_KIN], &kinetic_energy[system->n],
            sizeof(real), hipMemcpyDeviceToHost, control->gpu_streams[0],
            __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

    data->my_en[E_KIN] *= 0.5 * E_CONV;

    ret = MPI_Allreduce( &data->my_en[E_KIN], &data->sys_en[E_KIN],
            1, MPI_DOUBLE, MPI_SUM, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    data->therm.T = (2.0 * data->sys_en[E_KIN]) / (data->N_f * K_B / F_CONV);

    /* avoid T being an absolute zero, might cause F.P.E! */
    if ( FABS(data->therm.T) < ALMOST_ZERO ) {
        data->therm.T = ALMOST_ZERO;
    }
}


void GPU_Compute_Total_Mass( reax_system * const system,
        control_params const * const control,
        storage * const workspace, simulation_data * const data, MPI_Comm comm )
{
    int ret;
    real my_M, *spad;

    sHipCheckMalloc( &workspace->d_workspace->scratch[0],
            &workspace->d_workspace->scratch_size[0],
            sizeof(real) * (system->n + 1), __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[0];

    k_compute_total_mass <<< control->blocks_n, control->gpu_block_size,
                         0, control->gpu_streams[0]  >>>
        ( system->reax_param.d_sbp, system->d_my_atoms, spad, system->n );
    hipCheckError( );

    GPU_Reduction_Sum( spad, &spad[system->n], system->n, 0, control->gpu_streams[0] );

    sHipMemcpyAsync( &my_M, &spad[system->n], sizeof(real), 
            hipMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

    ret = MPI_Allreduce( &my_M, &data->M, 1, MPI_DOUBLE, MPI_SUM, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    data->inv_M = 1.0 / data->M;
}


extern "C" void GPU_Compute_Center_of_Mass( reax_system * const system,
        control_params const * const control, storage * const workspace,
        simulation_data * const data, mpi_datatypes * const mpi_data,
        MPI_Comm comm )
{
    int ret;
    real det; //xx, xy, xz, yy, yz, zz;
    real tmp_mat[6], tot_mat[6];
    rvec my_xcm, my_vcm, my_amcm, my_avcm;
    rvec tvec;
    rtensor mat, inv;

    rvec_MakeZero( my_xcm );  // position of CoM
    rvec_MakeZero( my_vcm );  // velocity of CoM
    rvec_MakeZero( my_amcm ); // angular momentum of CoM
    rvec_MakeZero( my_avcm ); // angular velocity of CoM

    /* Compute the position, vel. and ang. momentum about the center of mass */
    GPU_Compute_Momentum( system, control, workspace, my_xcm, my_vcm, my_amcm );

    ret = MPI_Allreduce( my_xcm, data->xcm, 3, MPI_DOUBLE, MPI_SUM, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Allreduce( my_vcm, data->vcm, 3, MPI_DOUBLE, MPI_SUM, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Allreduce( my_amcm, data->amcm, 3, MPI_DOUBLE, MPI_SUM, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    rvec_Scale( data->xcm, data->inv_M, data->xcm );
    rvec_Scale( data->vcm, data->inv_M, data->vcm );
    rvec_Cross( tvec, data->xcm, data->vcm );
    rvec_ScaledAdd( data->amcm, -data->M, tvec );
    data->etran_cm = 0.5 * data->M * rvec_Norm_Sqr( data->vcm );

    /* Calculate and then invert the inertial tensor */
    GPU_Compute_Inertial_Tensor( system, control, workspace, tmp_mat, data->xcm );

    ret = MPI_Reduce( tmp_mat, tot_mat, 6, MPI_DOUBLE, MPI_SUM, MASTER_NODE, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    if ( system->my_rank == MASTER_NODE )
    {
        mat[0][0] = tot_mat[3] + tot_mat[5];  // yy + zz;
        mat[0][1] = mat[1][0] = -tot_mat[1];  // -xy;
        mat[0][2] = mat[2][0] = -tot_mat[2];  // -xz;
        mat[1][1] = tot_mat[0] + tot_mat[5];  // xx + zz;
        mat[2][1] = mat[1][2] = -tot_mat[4];  // -yz;
        mat[2][2] = tot_mat[0] + tot_mat[3];  // xx + yy;

        /* invert the inertial tensor */
        det = ( mat[0][0] * mat[1][1] * mat[2][2]
                + mat[0][1] * mat[1][2] * mat[2][0]
                + mat[0][2] * mat[1][0] * mat[2][1] )
            - ( mat[0][0] * mat[1][2] * mat[2][1]
                    + mat[0][1] * mat[1][0] * mat[2][2]
                    + mat[0][2] * mat[1][1] * mat[2][0] );

        inv[0][0] = mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1];
        inv[0][1] = mat[0][2] * mat[2][1] - mat[0][1] * mat[2][2];
        inv[0][2] = mat[0][1] * mat[1][2] - mat[0][2] * mat[1][1];
        inv[1][0] = mat[1][2] * mat[2][0] - mat[1][0] * mat[2][2];
        inv[1][1] = mat[0][0] * mat[2][2] - mat[0][2] * mat[2][0];
        inv[1][2] = mat[0][2] * mat[1][0] - mat[0][0] * mat[1][2];
        inv[2][0] = mat[1][0] * mat[2][1] - mat[2][0] * mat[1][1];
        inv[2][1] = mat[2][0] * mat[0][1] - mat[0][0] * mat[2][1];
        inv[2][2] = mat[0][0] * mat[1][1] - mat[1][0] * mat[0][1];

        if ( det > ALMOST_ZERO )
        {
            rtensor_Scale( inv, 1.0 / det, inv );
        }
        else
        {
            rtensor_MakeZero( inv );
        }

        /* Compute the angular velocity about the centre of mass */
        rtensor_MatVec( data->avcm, inv, data->amcm );
    }

    ret = MPI_Bcast( data->avcm, 3, MPI_DOUBLE, MASTER_NODE, comm );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* Compute the rotational energy */
    data->erot_cm = 0.5 * E_CONV * rvec_Dot( data->avcm, data->amcm );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "xcm:  %24.15e %24.15e %24.15e\n",
             data->xcm[0], data->xcm[1], data->xcm[2] );
    fprintf( stderr, "vcm:  %24.15e %24.15e %24.15e\n",
             data->vcm[0], data->vcm[1], data->vcm[2] );
    fprintf( stderr, "amcm: %24.15e %24.15e %24.15e\n",
             data->amcm[0], data->amcm[1], data->amcm[2] );
    fprintf( stderr, "mat:  %f %f %f\n     %f %f %f\n     %f %f %f\n",
       mat[0][0], mat[0][1], mat[0][2],
       mat[1][0], mat[1][1], mat[1][2],
       mat[2][0], mat[2][1], mat[2][2] );
    fprintf( stderr, "inv:  %g %g %g\n     %g %g %g\n     %g %g %g\n",
       inv[0][0], inv[0][1], inv[0][2],
       inv[1][0], inv[1][1], inv[1][2],
       inv[2][0], inv[2][1], inv[2][2] );
    fprintf( stderr, "avcm: %24.15e %24.15e %24.15e\n",
             data->avcm[0], data->avcm[1], data->avcm[2] );
#endif
}


/* NPT: the virial of the forces of this rank (see k_compute_virial), on stream 0. Call
 * after all forces of the step are in workspace->d_workspace->f (native and ghost
 * atoms) and before the forces on the ghost atoms are added to their owners. */
void GPU_Compute_Virial( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        simulation_data * const data )
{
    int blocks;

    blocks = (system->N + GPU_BLOCK_SIZE - 1) / GPU_BLOCK_SIZE;

    sHipMemsetAsync( data->d_my_virial, 0, sizeof(rvec),
            control->gpu_streams[0], __FILE__, __LINE__ );

    if ( blocks > 0 )
    {
        k_compute_virial <<< blocks, GPU_BLOCK_SIZE,
                         sizeof(hipcub::BlockReduce<double, GPU_BLOCK_SIZE>::TempStorage),
                         control->gpu_streams[0] >>>
            ( system->d_my_atoms, workspace->d_workspace->f, data->d_my_virial,
              system->N );
        hipCheckError( );
    }
}


/* Pressure of the step from the kinetic energy (computed before) and the virial of
 * the forces (GPU_Compute_Virial), in GPa, per direction and averaged. The kinetic
 * part is isotropic and the result is stored in the form of the CPU program
 * (Compute_Pressure in ../system_props.c): int_press holds the virial divided by the
 * box lengths, ext_press (the CPU program's sum over the image offsets of the
 * interactions) is zero, as the virial of all atoms needs no such term.
 *
 * IMPORTANT: In Klein's paper, it is stated that a dU/dV term needs
 *  to be added when there are long-range interactions or long-range
 *  corrections to short-range interactions present.
 *  We may want to add that for more accuracy.
 */
void GPU_Compute_Pressure( reax_system * const system,
        control_params const * const control,
        storage * const workspace, simulation_data * const data,
        mpi_datatypes * const mpi_data )
{
    int d, ret;
    rvec my_virial;
    simulation_box * const big_box = &system->big_box;

    sHipMemcpyAsync( my_virial, data->d_my_virial, sizeof(rvec),
            hipMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

    ret = MPI_Allreduce( my_virial, data->int_press,
            3, MPI_DOUBLE, MPI_SUM, mpi_data->comm_mesh3D );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    for ( d = 0; d < 3; ++d )
    {
        data->int_press[d] /= big_box->box_norms[d];
    }
    rvec_MakeZero( data->my_ext_press );
    rvec_MakeZero( data->ext_press );

    /* kinetic contribution: 2 E_kin / (3 V), with E_kin already in kcal/mol */
    data->kin_press = 2.0 * data->sys_en[E_KIN]
        / (3.0 * big_box->V * P_CONV);

    /* Calculate total pressure in each direction */
    data->tot_press[0] = data->kin_press -
        (data->int_press[0] / (big_box->box_norms[1] * big_box->box_norms[2] * P_CONV));

    data->tot_press[1] = data->kin_press -
        (data->int_press[1] / (big_box->box_norms[0] * big_box->box_norms[2] * P_CONV));

    data->tot_press[2] = data->kin_press -
        (data->int_press[2] / (big_box->box_norms[0] * big_box->box_norms[1] * P_CONV));

    /* Average pressure for the whole box */
    data->iso_bar.P =
        ( data->tot_press[0] + data->tot_press[1] + data->tot_press[2] ) / 3.0;
}
