#ifndef __GPU_HELPERS_H_
#define __GPU_HELPERS_H_

#include "../reax_types.h"


GPU_DEVICE static inline int GPU_strncmp( const char * a,
        const char * b, int len )
{
    int i, ret;
    char *p_a, *p_b;

    ret = 0;
    p_a = (char *) a;
    p_b = (char *) b;

    for ( i = 0; i < len; i++ )
    {
        if ( *p_a != *p_b )
        {
            ret = *p_a > *p_b ? 1 : -1;
            break;
        }
        else if ( *p_b == '\0' )
        {
            break;
        }

        ++p_a;
        ++p_b;
    }

    return ret;
}


#if defined(__HIP_ARCH__) && __HIP_ARCH__ < 600
GPU_DEVICE static inline double atomicAdd( double * address, double val )
{
    unsigned long long int *address_as_ull, old, assumed;

    address_as_ull = (unsigned long long int *) address;
    old = *address_as_ull;

    do
    {
        assumed = old;
        old = atomicCAS( address_as_ull, assumed,
                __double_as_longlong(val + __longlong_as_double(assumed)) );
    }
    while ( assumed != old );

    return __longlong_as_double( old );
}
#endif


GPU_DEVICE static inline void atomic_rvecAdd( rvec ret, rvec v )
{
    atomicAdd( &ret[0], v[0] );
    atomicAdd( &ret[1], v[1] );
    atomicAdd( &ret[2], v[2] );
}


GPU_DEVICE static inline void atomic_rvecScaledAdd( rvec ret, real c, rvec v )
{
    atomicAdd( &ret[0], c * v[0] );
    atomicAdd( &ret[1], c * v[1] );
    atomicAdd( &ret[2], c * v[2] );
}


#if defined(WARP_SIZE)
/* Logical warps
 *
 * A kernel that gives one warp to one atom leaves most lanes idle when the lists
 * of the atom are short: a bond list holds some ten entries, a warp has 32 lanes
 * on NVIDIA GPUs and 64 on AMD GPUs. Such a kernel takes its width LW as a
 * compile-time constant, a power of two that divides WARP_SIZE: LW consecutive
 * lanes work on one atom (a logical warp), and a warp holds WARP_SIZE / LW atoms.
 * The functions below are the warp primitives over the lanes of the logical warp
 * of the calling thread; lanes and lane masks count from its first lane. With
 * LW == WARP_SIZE they are the calls the kernels made before.
 *
 * As for a full warp, all lanes of a logical warp must reach a call together; the
 * other logical warps of the same warp need not (their atoms may have left a loop
 * or the kernel). The block size must be a multiple of WARP_SIZE.
 *
 * AMD backend of HIP: the _sync builtins check that all lanes named in their mask
 * are active, so below WARP_SIZE the builtins without _sync are used, which take
 * the width of the logical warp and make no such check. */

/* lane mask with the LW lanes of a logical warp */
#define LW_LANES(LW) (FULL_LANE_MASK >> (WARP_SIZE - (LW)))

/* number of blocks of bs threads for cnt logical warps of LW lanes */
#define LW_BLOCKS(cnt, LW, bs) (((cnt) * (LW) + (bs) - 1) / (bs))

/* default width of a kernel that walks lists of some ten entries per atom:
 * w lanes on 64 lane warps, full warps otherwise (as before) */
#define LW_SHORT_LIST(w) ((WARP_SIZE == 64) ? (w) : WARP_SIZE)


/* first lane of the logical warp of the calling thread within its warp */
template <int LW>
GPU_DEVICE static inline int lw_first_lane( )
{
    return (int) (threadIdx.x & (WARP_SIZE - 1) & ~(LW - 1));
}


#if !defined(__HIP_PLATFORM_AMD__)
/* lanes of the logical warp of the calling thread within its warp */
template <int LW>
GPU_DEVICE static inline lane_mask_t lw_members( )
{
    return LW_LANES(LW) << lw_first_lane<LW>( );
}
#endif


/* ballot over the logical warp: bit l is the predicate of its lane l */
template <int LW>
GPU_DEVICE static inline lane_mask_t lw_ballot( int pred )
{
    if ( LW == WARP_SIZE )
    {
        return __ballot_sync( FULL_LANE_MASK, pred );
    }

#if defined(__HIP_PLATFORM_AMD__)
    return (__ballot( pred ) >> lw_first_lane<LW>( )) & LW_LANES(LW);
#else
    return __ballot_sync( lw_members<LW>( ), pred ) >> lw_first_lane<LW>( );
#endif
}


/* value of v in lane src (0 <= src < LW) of the logical warp */
template <int LW, typename T>
GPU_DEVICE static inline T lw_shfl( T v, int src )
{
    if ( LW == WARP_SIZE )
    {
        return __shfl_sync( FULL_LANE_MASK, v, src );
    }

#if defined(__HIP_PLATFORM_AMD__)
    return __shfl( v, src, LW );
#else
    return __shfl_sync( lw_members<LW>( ), v, src, LW );
#endif
}


/* value of v in the lane d lanes below; the first d lanes of the logical warp keep
 * their own value */
template <int LW, typename T>
GPU_DEVICE static inline T lw_shfl_up( T v, unsigned int d )
{
    if ( LW == WARP_SIZE )
    {
        return __shfl_up_sync( FULL_LANE_MASK, v, d );
    }

#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_up( v, d, LW );
#else
    return __shfl_up_sync( lw_members<LW>( ), v, d, LW );
#endif
}


/* value of v in the lane whose number differs by the bits of x */
template <int LW, typename T>
GPU_DEVICE static inline T lw_shfl_xor( T v, int x )
{
    if ( LW == WARP_SIZE )
    {
        return __shfl_xor_sync( FULL_LANE_MASK, v, x );
    }

#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor( v, x, LW );
#else
    return __shfl_xor_sync( lw_members<LW>( ), v, x, LW );
#endif
}


/* sum and product of v over the logical warp (every lane gets the result) */
template <int LW>
GPU_DEVICE static inline real lw_sum( real v )
{
    for ( int o = LW / 2; o > 0; o >>= 1 )
    {
        v += lw_shfl_xor<LW>( v, o );
    }

    return v;
}


template <int LW>
GPU_DEVICE static inline real lw_prod( real v )
{
    for ( int o = LW / 2; o > 0; o >>= 1 )
    {
        v *= lw_shfl_xor<LW>( v, o );
    }

    return v;
}


/* Sum and product over the logical warp, valid in its lane 0, and the value of
 * lane 0. At LW == WARP_SIZE these are the cub calls the kernels made before, with
 * TMP the temporary storage of the warp; hipcub::WarpReduce must be declared where the
 * macros are used, and Prod where LW_PROD is used. */
#define LW_SUM(LW, TMP, v) (((LW) == WARP_SIZE) \
        ? hipcub::WarpReduce<double>( TMP ).Sum( v ) : lw_sum<LW>( v ))
#define LW_PROD(LW, TMP, v) (((LW) == WARP_SIZE) \
        ? hipcub::WarpReduce<double>( TMP ).Reduce( v, Prod() ) : lw_prod<LW>( v ))
#define LW_LANE0(LW, v) (((LW) == WARP_SIZE) \
        ? hipcub::ShuffleIndex<WARP_SIZE>( v, 0, FULL_LANE_MASK ) : lw_shfl<LW>( v, 0 ))
#endif


#endif
