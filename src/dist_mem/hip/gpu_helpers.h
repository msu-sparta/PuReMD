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


/* Layout of the force buffer that the angle and torsion energy kernels add to
 * (f_tor of the workspace). GPU_BONDED_F_SOA 0: the torsion kernel writes it as
 * an array of rvec and the angle kernel adds to the main force array. 1: both
 * write it with one array per component (x at [i], y at [N + i], z at
 * [2 N + i]), as the nonbonded kernel does (GPU_NB_F_SOA in gpu_nonbonded.cu):
 * the atoms of an angle or torsion are bonded and mostly have nearby indices,
 * so the lanes of a warp share a cache line among 8 atoms instead of 2.67.
 * That matters on GPUs that serve atomic adds from memory (seen on AMD MI300A).
 * The kernels of the virial path and of the builds without GPU_KERNEL_ATOMIC
 * keep the array of rvec. */
#ifndef GPU_BONDED_F_SOA
  #define GPU_BONDED_F_SOA (1)
#endif
#if !defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM) || defined(GPU_ATOMIC_EV)
  #undef GPU_BONDED_F_SOA
  #define GPU_BONDED_F_SOA (0)
#endif
/* stride of f_tor in this run: 0 for the array of rvec, else N */
#define GPU_BONDED_F_STRIDE( control, system ) \
    (((GPU_BONDED_F_SOA) && (control)->virial == 0) ? (system)->N : 0)
/* 1: the angle and torsion kernels add up their energies on every step (as
 * before), 0: only on the steps that report energies */
#ifndef GPU_BONDED_E_EVERY_STEP
  #define GPU_BONDED_E_EVERY_STEP (0)
#endif


/* Atomic add of c * v to the force on atom i; stride 0: f is an array of rvec,
 * else one array per component with that stride. The address is selected
 * first, so that every component is a single atomic add (two adds in the arms
 * of an if can be merged by the compiler into a compare-and-swap loop). */
GPU_DEVICE static inline void atomic_forceScaledAdd( rvec * const f, int stride,
        int i, real c, real const * const v )
{
    real * const fs = (real *) f;
    const int a = (stride > 0) ? 1 : 3;
    const int b = (stride > 0) ? stride : 1;

    atomicAdd( &fs[a * i], c * v[0] );
    atomicAdd( &fs[a * i + b], c * v[1] );
    atomicAdd( &fs[a * i + 2 * b], c * v[2] );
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
 * w lanes per atom, on any warp size (at most the warp). The width follows the
 * length of the lists, not the vendor: the same widths are the fastest on
 * 64 lane warps (MI300A) and on 32 lane warps (H200, A100, V100). */
#define LW_SHORT_LIST(w) (((w) < WARP_SIZE) ? (w) : WARP_SIZE)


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


/* Record lists
 *
 * The valence and torsion list kernels append one record per angle or torsion
 * that has an energy to packed arrays, and a second kernel computes the records
 * with one thread each. An append reserves its records with an atomic add to a
 * counter. With one counter all appends of a kernel go to one address, and atomic
 * adds to one address are served one after the other (measured: about 9 ns each on
 * MI300A, 3 ns on A100, 1.4 ns on H200), so the appends cap the list kernels.
 *
 * The record arrays are cut into GPU_REC_STRIPES stripes with a
 * counter each, one cache line apart, and block b of a list kernel appends to the
 * stripe b mod GPU_REC_STRIPES. A stripe that is full continues in a spill segment
 * behind the stripes, which has its own counter, so that an uneven load loses no
 * records. The kernel that reads the records runs one group of blocks per stripe
 * and one for the spill segment. GPU_REC_STRIPES must be a power of two, at
 * least 2. The same default on all platforms: 64 stripes are faster or equal on
 * MI300A, H200, A100 and V100 (Dec 2026). */
#ifndef GPU_REC_STRIPES
  #define GPU_REC_STRIPES (64)
#endif
#if (GPU_REC_STRIPES) < 2 || ((GPU_REC_STRIPES) & ((GPU_REC_STRIPES) - 1)) != 0
  #error "GPU_REC_STRIPES must be a power of two, at least 2"
#endif

/* segments of a record list: the stripes and the spill segment */
#define GPU_REC_SEGS ((GPU_REC_STRIPES) + 1)
/* distance of the counters of two segments in ints (one cache line), and the
 * number of ints of a counter array */
#define GPU_REC_CNT_STRIDE (16)
#define GPU_REC_CNT_INTS (GPU_REC_CNT_STRIDE * GPU_REC_SEGS)
/* room of a stripe beyond its largest count of the previous step, in records: the
 * arrays grow when less than 30% + GPU_REC_ROOM_MIN is left, to 50% +
 * GPU_REC_ROOM_NEW; the reading kernel has 10% + GPU_REC_ROOM_MIN threads more */
#define GPU_REC_ROOM_MIN (256)
#define GPU_REC_ROOM_NEW (1024)

/* capacities of the segments of a record list, in records */
typedef struct
{
    /* of every stripe */
    int seg_cap;
    /* of the spill segment (0: none) */
    int ovf_cap;
} rec_layout;

/* records of one thread of the reading kernel: off + q for q = first,
 * first + stride, ... below num */
typedef struct
{
    int first;
    int num;
    int stride;
    int off;
} rec_range;


/* Reserves a record for every lane of the logical warp that has one (en: ballot of
 * these lanes, not empty; hit: the calling lane is one of them). All lanes of the
 * logical warp must call it together. Returns the index of the record of the
 * calling lane, or -1 if it has none or the record does not fit (the counters
 * count it all the same). */
template <int LW>
GPU_DEVICE static inline int rec_append( rec_layout const L, int * const rec_cnt,
        lane_mask_t en, int lane_id, int hit )
{
    const int stripe = blockIdx.x & ((GPU_REC_STRIPES) - 1);
    const int num = LANE_POPC( en );
    int base = 0;
    int obase = 0;

    if ( lane_id == 0 )
    {
        base = atomicAdd( &rec_cnt[GPU_REC_CNT_STRIDE * stripe], num );

        /* the records of this reservation beyond the end of the stripe go to the
         * spill segment: stripe position q is spill position obase + q */
        if ( base + num > L.seg_cap && L.ovf_cap > 0 )
        {
            const int first = (base > L.seg_cap) ? base : L.seg_cap;

            obase = atomicAdd( &rec_cnt[GPU_REC_CNT_STRIDE * (GPU_REC_STRIPES)],
                    base + num - first ) - first;
        }
    }
    base = lw_shfl<LW>( base, 0 );
    if ( base + num > L.seg_cap )
    {
        obase = lw_shfl<LW>( obase, 0 );
    }

    if ( hit == 0 )
    {
        return -1;
    }

    const int q = base + LANE_POPC( en & LANE_LT_MASK( lane_id ) );

    if ( q < L.seg_cap )
    {
        return stripe * L.seg_cap + q;
    }
    if ( obase + q < L.ovf_cap )
    {
        return (GPU_REC_STRIPES) * L.seg_cap + obase + q;
    }

    return -1;
}


/* Records of the calling thread in the kernel that reads a record list: block b
 * reads segment b mod GPU_REC_SEGS, and the threads of the blocks of a segment
 * stride over its records. nthreads is the number of threads of the kernel, a
 * multiple of GPU_REC_SEGS blocks (see Rec_Blocks). */
GPU_DEVICE static inline rec_range rec_thread_range( rec_layout const L,
        int const * const rec_cnt, int nthreads )
{
    rec_range R;
    const int seg = blockIdx.x % GPU_REC_SEGS;
    const int cap = (seg < (GPU_REC_STRIPES)) ? L.seg_cap : L.ovf_cap;
    const int cnt = rec_cnt[GPU_REC_CNT_STRIDE * seg];

    R.first = (blockIdx.x / GPU_REC_SEGS) * blockDim.x + threadIdx.x;
    R.num = (cnt < cap) ? cnt : cap;
    R.stride = nthreads / GPU_REC_SEGS;
    R.off = seg * L.seg_cap;

    return R;
}


/* Host side of the record lists. cnt: the counters of a step, copied from the device. */

/* records that the arrays of a layout hold */
static inline int Rec_Layout_Size( rec_layout L )
{
    return (GPU_REC_STRIPES) * L.seg_cap + L.ovf_cap;
}


/* largest number of records that the blocks of one stripe found */
static inline int Rec_Count_Max( int const * const cnt )
{
    int s, m;

    m = 0;
    for ( s = 0; s < (GPU_REC_STRIPES); ++s )
    {
        if ( cnt[GPU_REC_CNT_STRIDE * s] > m )
        {
            m = cnt[GPU_REC_CNT_STRIDE * s];
        }
    }

    return m;
}


/* number of records found */
static inline int Rec_Count_Sum( int const * const cnt )
{
    int s, sum;

    sum = 0;
    for ( s = 0; s < (GPU_REC_STRIPES); ++s )
    {
        sum += cnt[GPU_REC_CNT_STRIDE * s];
    }

    return sum;
}


/* TRUE if records of the step did not fit into the arrays of layout L */
static inline int Rec_Lost( int const * const cnt, rec_layout L )
{
    if ( L.ovf_cap > 0 )
    {
        return (cnt[GPU_REC_CNT_STRIDE * (GPU_REC_STRIPES)] > L.ovf_cap) ? TRUE : FALSE;
    }

    return (Rec_Count_Max( cnt ) > L.seg_cap) ? TRUE : FALSE;
}


/* Sizes a layout from the counts of a step; with force == FALSE the stripes grow
 * only if their room has become small. The spill segment holds a quarter of all
 * records. */
static inline void Rec_Layout_Fit( rec_layout * const L, int const * const cnt, int force )
{
    const int m = Rec_Count_Max( cnt );

    if ( force == TRUE || (int) (1.3 * (real) m) + GPU_REC_ROOM_MIN > L->seg_cap )
    {
        L->seg_cap = (int) (1.5 * (real) m) + GPU_REC_ROOM_NEW;
    }
    if ( Rec_Count_Sum( cnt ) / 4 + GPU_REC_ROOM_NEW > L->ovf_cap )
    {
        L->ovf_cap = Rec_Count_Sum( cnt ) / 4 + GPU_REC_ROOM_NEW;
    }
}


/* blocks of bs threads of the kernel that reads a record list, for at least per
 * threads in every segment */
static inline int Rec_Blocks_Per( int per, int bs )
{
    return GPU_REC_SEGS * (((per > 0 ? per : 1) + bs - 1) / bs);
}


/* the same from the counts of the previous step: 10% more threads per segment than
 * its largest stripe had records. The threads stride over the records, so any
 * count is covered. */
static inline int Rec_Blocks( int const * const cnt, int bs )
{
    return Rec_Blocks_Per( (int) (1.1 * (real) Rec_Count_Max( cnt )) + GPU_REC_ROOM_MIN, bs );
}
#endif


#endif
