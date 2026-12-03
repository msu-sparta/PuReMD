#!/usr/bin/env python3
"""stripes.py <path to src/dist_mem> [hip|cuda ...]: striped counters for the record lists of the valence and
torsion kernels (k_valence_angles_list_opt / k_valence_angles_pairs, k_torsion_angles_list /
k_torsion_angles_quads) and their host drivers. The edits are written in the HIP dialect and translated for
<dir>/cuda."""
import sys, re, os

def to_cuda(t):
    t = t.replace("hipcub::", "cub::").replace("hipCheckError", "cudaCheckError").replace("sHip", "sCuda")
    t = re.sub(r"\bhip([A-Z])", r"cuda\1", t)
    # the pinned allocation is not a regex image
    t = re.sub(r"cudaHostMalloc\( (.*?), cudaHostMallocNumaUser \| cudaHostMallocPortable \)",
               r"cudaHostAlloc( \1, cudaHostAllocPortable )", t)
    return t

def span(src, name, kind="GPU_GLOBAL void"):
    m = re.search(r"^%s [^\n]*\b%s\(" % (kind, re.escape(name)), src, re.M)
    assert m, "%s not found" % name
    return m.start(), src.index("\n}\n", m.start()) + 3

class Tree:
    def __init__(self, tree, dialect):
        self.tree, self.dialect = tree, dialect
    def tr(self, t):
        return to_cuda(t) if self.dialect == "cuda" else t
    def rd(self, f):
        return open(os.path.join(self.tree, f)).read()
    def wr(self, f, s):
        open(os.path.join(self.tree, f), "w").write(s); print("patched", self.dialect, f)
    def edit(self, src, old, new, cnt=1, what=""):
        old, new = self.tr(old), self.tr(new)
        n = src.count(old)
        assert n == cnt, "%s %s: %r found %d times, expected %d" % (self.dialect, what, old[:70], n, cnt)
        return src.replace(old, new)
    def edit_fn(self, src, name, edits, kind="GPU_GLOBAL void"):
        a, b = span(src, name, kind); k = src[a:b]
        for old, new, cnt in edits:
            k = self.edit(k, old, new, cnt, name)
        return src[:a] + k + src[b:]

HELPERS = r'''

/* Record lists
 *
 * The valence and torsion list kernels append one record per angle or torsion
 * that has an energy to packed arrays, and a second kernel computes the records
 * with one thread each. An append reserves its records with an atomic add to a
 * counter. With one counter all appends of a kernel go to one address, and atomic
 * adds to one address are served one after the other (measured: about 9 ns each on
 * MI300A, 3 ns on A100, 1.4 ns on H200), so the appends cap the list kernels.
 *
 * With GPU_REC_STRIPES > 1 the record arrays are cut into that many stripes with a
 * counter each, one cache line apart, and block b of a list kernel appends to the
 * stripe b mod GPU_REC_STRIPES. A stripe that is full continues in a spill segment
 * behind the stripes, which has its own counter, so that an uneven load loses no
 * records. The kernel that reads the records runs one group of blocks per stripe
 * and one for the spill segment. GPU_REC_STRIPES must be a power of two; with 1
 * there is the one counter and the one segment of before.
 * Default: 64 on the AMD backend of HIP (measured on MI300A only), 1 elsewhere. */
#ifndef GPU_REC_STRIPES
  #if defined(__HIP_PLATFORM_AMD__)
    #define GPU_REC_STRIPES (64)
  #else
    #define GPU_REC_STRIPES (1)
  #endif
#endif
#if (GPU_REC_STRIPES) < 1 || ((GPU_REC_STRIPES) & ((GPU_REC_STRIPES) - 1)) != 0
  #error "GPU_REC_STRIPES must be a power of two"
#endif

/* segments of a record list: the stripes, and the spill segment if there are
 * several stripes */
#if (GPU_REC_STRIPES) > 1
  #define GPU_REC_SEGS ((GPU_REC_STRIPES) + 1)
#else
  #define GPU_REC_SEGS (1)
#endif
/* distance of the counters of two segments in ints (one cache line), and the
 * number of ints of a counter array */
#define GPU_REC_CNT_STRIDE (16)
#define GPU_REC_CNT_INTS (GPU_REC_CNT_STRIDE * GPU_REC_SEGS)
/* room of a stripe beyond its largest count of the previous step, in records: the
 * arrays grow when less than 30% + GPU_REC_ROOM_MIN is left, to 50% +
 * GPU_REC_ROOM_NEW; the reading kernel has 10% + GPU_REC_ROOM_MIN threads more */
#if (GPU_REC_STRIPES) > 1
  #define GPU_REC_ROOM_MIN (256)
  #define GPU_REC_ROOM_NEW (1024)
#else
  #define GPU_REC_ROOM_MIN (1024)
  #define GPU_REC_ROOM_NEW (4096)
#endif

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
#if (GPU_REC_STRIPES) > 1
    int obase = 0;
#endif

    if ( lane_id == 0 )
    {
        base = atomicAdd( &rec_cnt[GPU_REC_CNT_STRIDE * stripe], num );

#if (GPU_REC_STRIPES) > 1
        /* the records of this reservation beyond the end of the stripe go to the
         * spill segment: stripe position q is spill position obase + q */
        if ( base + num > L.seg_cap && L.ovf_cap > 0 )
        {
            const int first = (base > L.seg_cap) ? base : L.seg_cap;

            obase = atomicAdd( &rec_cnt[GPU_REC_CNT_STRIDE * (GPU_REC_STRIPES)],
                    base + num - first ) - first;
        }
#endif
    }
    base = lw_shfl<LW>( base, 0 );
#if (GPU_REC_STRIPES) > 1
    if ( base + num > L.seg_cap )
    {
        obase = lw_shfl<LW>( obase, 0 );
    }
#endif

    if ( hit == 0 )
    {
        return -1;
    }

    const int q = base + LANE_POPC( en & LANE_LT_MASK( lane_id ) );

    if ( q < L.seg_cap )
    {
        return stripe * L.seg_cap + q;
    }
#if (GPU_REC_STRIPES) > 1
    if ( obase + q < L.ovf_cap )
    {
        return (GPU_REC_STRIPES) * L.seg_cap + obase + q;
    }
#endif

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
#if (GPU_REC_STRIPES) > 1
    if ( L.ovf_cap > 0 )
    {
        return (cnt[GPU_REC_CNT_STRIDE * (GPU_REC_STRIPES)] > L.ovf_cap) ? TRUE : FALSE;
    }
#endif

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
#if (GPU_REC_STRIPES) > 1
    if ( Rec_Count_Sum( cnt ) / 4 + GPU_REC_ROOM_NEW > L->ovf_cap )
    {
        L->ovf_cap = Rec_Count_Sum( cnt ) / 4 + GPU_REC_ROOM_NEW;
    }
#endif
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
'''

def patch(tree, dialect):
    T = Tree(tree, dialect)

    # ---------------------------------------------------------------- helpers
    s = T.rd("gpu_helpers.h"); assert "GPU_REC_STRIPES" not in s
    anchor = ("#define LW_LANE0(LW, v) (((LW) == WARP_SIZE) \\\n"
              "        ? hipcub::ShuffleIndex<WARP_SIZE>( v, 0, FULL_LANE_MASK ) : lw_shfl<LW>( v, 0 ))\n")
    s = T.edit(s, anchor, anchor + HELPERS, 1, "helpers")
    T.wr("gpu_helpers.h", s)

    # ---------------------------------------------------------------- valence angles
    s = T.rd("gpu_valence_angles.cu")
    s = T.edit_fn(s, "k_valence_angles_list_opt", [
        ("        real * const rec_theta, int rec_cap,\n", "        real * const rec_theta, rec_layout rec_lay,\n", 1),
        ("            if ( en != 0 )\n"
         "            {\n"
         "                int base = 0;\n"
         "\n"
         "                if ( lane_id == 0 )\n"
         "                {\n"
         "                    base = atomicAdd( rec_cnt, LANE_POPC( en ) );\n"
         "                }\n"
         "                base = lw_shfl<LW_VAL_LIST>( base, 0 );\n"
         "\n"
         "                if ( energy == 1 )\n"
         "                {\n"
         "                    const int r = base + LANE_POPC( en & LANE_LT_MASK( lane_id ) );\n"
         "\n"
         "                    if ( r < rec_cap )\n"
         "                    {\n"
         "                        rec_j[r] = j;\n"
         "                        rec_pi[r] = pi;\n"
         "                        rec_pk[r] = pk;\n"
         "                        rec_theta[r] = theta;\n"
         "                    }\n"
         "                }\n"
         "            }\n",
         "            if ( en != 0 )\n"
         "            {\n"
         "                const int r = rec_append<LW_VAL_LIST>( rec_lay, rec_cnt, en, lane_id, energy == 1 );\n"
         "\n"
         "                if ( r >= 0 )\n"
         "                {\n"
         "                    rec_j[r] = j;\n"
         "                    rec_pi[r] = pi;\n"
         "                    rec_pk[r] = pk;\n"
         "                    rec_theta[r] = theta;\n"
         "                }\n"
         "            }\n", 1)],
        kind=r"GPU_GLOBAL void __launch_bounds__\(GPU_BLOCK_SIZE, LB_VAL_LIST\)")
    s = T.edit_fn(s, "k_valence_angles_pairs", [
        ("        real const * const rec_theta, int rec_cap, int nthreads,\n",
         "        real const * const rec_theta, rec_layout rec_lay, int nthreads,\n", 1),
        ("    const int nrec = (*rec_cnt < rec_cap) ? *rec_cnt : rec_cap;\n",
         "    const rec_range rr = rec_thread_range( rec_lay, rec_cnt, nthreads );\n", 1),
        ("    for ( int r = blockIdx.x * blockDim.x + threadIdx.x; r < nrec; r += nthreads )\n"
         "    {\n",
         "    for ( int q = rr.first; q < rr.num; q += rr.stride )\n"
         "    {\n"
         "        const int r = rr.off + q;\n", 1)],
        kind=r"GPU_GLOBAL void __launch_bounds__\(GPU_BLOCK_SIZE, LB_VAL_PAIRS\)")
    s = T.edit(s,
        "                sHipMalloc( (void **) &d_val_cnt, sizeof(int), __FILE__, __LINE__ );\n"
        "                hipHostMalloc( (void **) &val_cnt_pinned, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );\n"
        "                hipCheckError( );\n"
        "                *val_cnt_pinned = -1;\n",
        "                sHipMalloc( (void **) &d_val_cnt, sizeof(int) * GPU_REC_CNT_INTS, __FILE__, __LINE__ );\n"
        "                hipHostMalloc( (void **) &val_cnt_pinned, sizeof(int) * GPU_REC_CNT_INTS, hipHostMallocNumaUser | hipHostMallocPortable );\n"
        "                hipCheckError( );\n"
        "                val_cnt_pinned[0] = -1;\n", 1, "valence counters")
    s = T.edit(s,
        "                const int rec_cap = lists[THREE_BODIES]->max_intrs;\n"
        "                int nthreads, blocks_rec;\n",
        "                rec_layout val_lay;\n"
        "                int rec_cap, nthreads, blocks_rec;\n"
        "\n"
        "                /* a record goes with an entry of the three-body list, so as many records\n"
        "                 * as the list has entries always fit. With several stripes (see\n"
        "                 * GPU_REC_STRIPES in gpu_helpers.h) each has its share of that, and the\n"
        "                 * spill segment could hold all records */\n"
        "#if (GPU_REC_STRIPES) > 1\n"
        "                val_lay.seg_cap = lists[THREE_BODIES]->max_intrs / (GPU_REC_STRIPES) + 1;\n"
        "                val_lay.ovf_cap = lists[THREE_BODIES]->max_intrs;\n"
        "#else\n"
        "                val_lay.seg_cap = lists[THREE_BODIES]->max_intrs;\n"
        "                val_lay.ovf_cap = 0;\n"
        "#endif\n"
        "                rec_cap = Rec_Layout_Size( val_lay );\n", 1, "valence layout")
    s = T.edit(s,
        "                if ( *val_cnt_pinned > rec_cap )\n"
        "                {\n"
        "                    fprintf( stderr, \"[ERROR] valence angle records overflow (%d records, capacity %d)\\n\",\n"
        "                            *val_cnt_pinned, rec_cap );\n"
        "                    MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );\n"
        "                }\n"
        "                nthreads = (*val_cnt_pinned >= 0)\n"
        "                    ? (int) (1.1 * (real) *val_cnt_pinned) + 1024 : 8 * system->N;\n"
        "                blocks_rec = (nthreads + control->gpu_block_size - 1) / control->gpu_block_size;\n"
        "                nthreads = blocks_rec * control->gpu_block_size;\n"
        "\n"
        "                sHipMemsetAsync( d_val_cnt, 0, sizeof(int),\n",
        "                if ( val_cnt_pinned[0] >= 0 && Rec_Lost( val_cnt_pinned, val_lay ) == TRUE )\n"
        "                {\n"
        "                    fprintf( stderr, \"[ERROR] valence angle records overflow (%d records, capacity %d)\\n\",\n"
        "                            Rec_Count_Sum( val_cnt_pinned ), rec_cap );\n"
        "                    MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );\n"
        "                }\n"
        "                blocks_rec = (val_cnt_pinned[0] >= 0)\n"
        "                    ? Rec_Blocks( val_cnt_pinned, control->gpu_block_size )\n"
        "                    : Rec_Blocks_Per( 8 * system->N / GPU_REC_SEGS, control->gpu_block_size );\n"
        "                nthreads = blocks_rec * control->gpu_block_size;\n"
        "\n"
        "                sHipMemsetAsync( d_val_cnt, 0, sizeof(int) * GPU_REC_CNT_INTS,\n", 1, "valence sizing")
    s = T.edit(s,
        "                      d_val_rec_j, d_val_rec_pi, d_val_rec_pk, d_val_rec_theta, rec_cap, val_ap );\n",
        "                      d_val_rec_j, d_val_rec_pi, d_val_rec_pk, d_val_rec_theta, val_lay, val_ap );\n", 1, "valence list launch")
    s = T.edit(s,
        "                      d_val_rec_theta, rec_cap, nthreads, val_ap );\n",
        "                      d_val_rec_theta, val_lay, nthreads, val_ap );\n", 1, "valence pairs launch")
    s = T.edit(s,
        "                sHipMemcpyAsync( val_cnt_pinned, d_val_cnt, sizeof(int),\n",
        "                sHipMemcpyAsync( val_cnt_pinned, d_val_cnt, sizeof(int) * GPU_REC_CNT_INTS,\n", 1, "valence copy")
    assert s.count("*val_cnt_pinned") == 1     # the declaration
    T.wr("gpu_valence_angles.cu", s)

    # ---------------------------------------------------------------- torsion angles
    s = T.rd("gpu_torsion_angles.cu")
    s = T.edit(s, " * found by Tor_Owner_Lane, step 69). With rec_cap = 0 the kernel only counts. */\n",
                  " * found by Tor_Owner_Lane, step 69). With a layout that has no room (capacities 0)\n"
                  " * the kernel only counts. */\n", 1, "torsion comment")
    s = T.edit_fn(s, "k_torsion_angles_list", [
        ("        int * const rec_pk, int * const rec_pi, int * const rec_pl, int rec_cap )\n",
         "        int * const rec_pk, int * const rec_pi, int * const rec_pl, rec_layout rec_lay )\n", 1),
        ("            if ( en != 0 )\n"
         "            {\n"
         "                int slot = 0;\n"
         "\n"
         "                if ( lane_id == 0 )\n"
         "                {\n"
         "                    slot = atomicAdd( rec_cnt, LANE_POPC( en ) );\n"
         "                }\n"
         "                slot = lw_shfl<LW_TOR_LIST>( slot, 0 );\n"
         "\n"
         "                if ( hit == 1 )\n"
         "                {\n"
         "                    const int r = slot + LANE_POPC( en & LANE_LT_MASK( lane_id ) );\n"
         "\n"
         "                    if ( r < rec_cap )\n"
         "                    {\n"
         "                        rec_j[r] = j;\n"
         "                        rec_pk[r] = o_pk;\n"
         "                        rec_pi[r] = pi;\n"
         "                        rec_pl[r] = pl;\n"
         "                    }\n"
         "                }\n"
         "            }\n",
         "            if ( en != 0 )\n"
         "            {\n"
         "                const int r = rec_append<LW_TOR_LIST>( rec_lay, rec_cnt, en, lane_id, hit == 1 );\n"
         "\n"
         "                if ( r >= 0 )\n"
         "                {\n"
         "                    rec_j[r] = j;\n"
         "                    rec_pk[r] = o_pk;\n"
         "                    rec_pi[r] = pi;\n"
         "                    rec_pl[r] = pl;\n"
         "                }\n"
         "            }\n", 1)])
    s = T.edit_fn(s, "k_torsion_angles_quads", [
        ("        int const * const rec_pi, int const * const rec_pl, int rec_cap, int nthreads )\n",
         "        int const * const rec_pi, int const * const rec_pl, rec_layout rec_lay, int nthreads )\n", 1),
        ("    const int nrec = (*rec_cnt < rec_cap) ? *rec_cnt : rec_cap;\n",
         "    const rec_range rr = rec_thread_range( rec_lay, rec_cnt, nthreads );\n", 1),
        ("    for ( int r = blockIdx.x * blockDim.x + threadIdx.x; r < nrec; r += nthreads )\n"
         "    {\n",
         "    for ( int q = rr.first; q < rr.num; q += rr.stride )\n"
         "    {\n"
         "        const int r = rr.off + q;\n", 1)],
        kind=r"GPU_GLOBAL void __launch_bounds__\(GPU_BLOCK_SIZE, LB_TORQ\)")
    s = T.edit(s, "static int tor_rec_cap = 0;\n", "static rec_layout tor_lay = { 0, 0 };\n", 1, "torsion static")
    s = T.edit(s,
        "            sHipMalloc( (void **) &d_tor_cnt, sizeof(int), __FILE__, __LINE__ );\n"
        "            hipHostMalloc( (void **) &tor_cnt_pinned, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );\n"
        "            hipCheckError( );\n"
        "            *tor_cnt_pinned = -1;\n",
        "            sHipMalloc( (void **) &d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS, __FILE__, __LINE__ );\n"
        "            hipHostMalloc( (void **) &tor_cnt_pinned, sizeof(int) * GPU_REC_CNT_INTS, hipHostMallocNumaUser | hipHostMallocPortable );\n"
        "            hipCheckError( );\n"
        "            tor_cnt_pinned[0] = -1;\n", 1, "torsion counters")
    s = T.edit(s,
        "            /* the number of torsions of this step is known only on the device. The record\n"
        "             * arrays are sized from the count of the previous step (copied back without\n"
        "             * waiting) with 50% room; on the first step, or if the previous step did not\n"
        "             * fit, the list kernel first only counts and the host waits for the count */\n"
        "            need = (*tor_cnt_pinned < 0 || *tor_cnt_pinned > tor_rec_cap) ? 1 : 0;\n"
        "            if ( need == 0 && (int) (1.3 * (real) *tor_cnt_pinned) + 1024 > tor_rec_cap )\n"
        "            {\n"
        "                tor_rec_cap = (int) (1.5 * (real) *tor_cnt_pinned) + 4096;\n"
        "            }\n"
        "\n"
        "            for ( pass = (need == 1) ? 0 : 1; pass < 2; ++pass )\n"
        "            {\n"
        "                if ( pass == 1 )\n"
        "                {\n",
        "            /* the number of torsions of this step is known only on the device. The record\n"
        "             * arrays are sized from the counts of the previous step (copied back without\n"
        "             * waiting) with 50% room; on the first step, or if the previous step did not\n"
        "             * fit, the list kernel first only counts and the host waits for the counts.\n"
        "             * The counts are per stripe of blocks, see GPU_REC_STRIPES in gpu_helpers.h */\n"
        "            need = (tor_cnt_pinned[0] < 0 || Rec_Lost( tor_cnt_pinned, tor_lay ) == TRUE) ? 1 : 0;\n"
        "            if ( need == 0 )\n"
        "            {\n"
        "                Rec_Layout_Fit( &tor_lay, tor_cnt_pinned, FALSE );\n"
        "            }\n"
        "\n"
        "            for ( pass = (need == 1) ? 0 : 1; pass < 2; ++pass )\n"
        "            {\n"
        "                /* the pass that counts has no room for records */\n"
        "                rec_layout lay = tor_lay;\n"
        "                const int tor_rec_cap = Rec_Layout_Size( tor_lay );\n"
        "\n"
        "                if ( pass == 0 )\n"
        "                {\n"
        "                    lay.seg_cap = 0;\n"
        "                    lay.ovf_cap = 0;\n"
        "                }\n"
        "\n"
        "                if ( pass == 1 )\n"
        "                {\n", 1, "torsion sizing")
    s = T.edit(s,
        "                sHipMemsetAsync( d_tor_cnt, 0, sizeof(int),\n",
        "                sHipMemsetAsync( d_tor_cnt, 0, sizeof(int) * GPU_REC_CNT_INTS,\n", 1, "torsion reset")
    s = T.edit(s,
        "                      d_tor_rec_pi, d_tor_rec_pl, (pass == 1) ? tor_rec_cap : 0 );\n",
        "                      d_tor_rec_pi, d_tor_rec_pl, lay );\n", 1, "torsion list launch")
    s = T.edit(s,
        "                    sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int),\n"
        "                            hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );\n"
        "                    hipStreamSynchronize( control->gpu_streams[3] );\n"
        "                    tor_rec_cap = (int) (1.5 * (real) *tor_cnt_pinned) + 4096;\n"
        "                }\n"
        "            }\n"
        "\n"
        "            nthreads = (int) (1.1 * (real) *tor_cnt_pinned) + 1024;\n"
        "            blocks_rec = (nthreads + control->gpu_block_size - 1) / control->gpu_block_size;\n"
        "            nthreads = blocks_rec * control->gpu_block_size;\n",
        "                    sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS,\n"
        "                            hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );\n"
        "                    hipStreamSynchronize( control->gpu_streams[3] );\n"
        "                    Rec_Layout_Fit( &tor_lay, tor_cnt_pinned, TRUE );\n"
        "                }\n"
        "            }\n"
        "\n"
        "            blocks_rec = Rec_Blocks( tor_cnt_pinned, control->gpu_block_size );\n"
        "            nthreads = blocks_rec * control->gpu_block_size;\n", 1, "torsion count pass")
    s = T.edit(s,
        "                  d_tor_cnt, d_tor_rec_j, d_tor_rec_pk, d_tor_rec_pi, d_tor_rec_pl,\n"
        "                  tor_rec_cap, nthreads );\n",
        "                  d_tor_cnt, d_tor_rec_j, d_tor_rec_pk, d_tor_rec_pi, d_tor_rec_pl,\n"
        "                  tor_lay, nthreads );\n", 1, "torsion quads launch")
    s = T.edit(s,
        "            sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int),\n",
        "            sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS,\n", 1, "torsion copy")
    assert s.count("*tor_cnt_pinned") == 1     # the declaration
    T.wr("gpu_torsion_angles.cu", s)

if __name__ == "__main__":
    root = sys.argv[1]
    for d in (sys.argv[2:] or ["hip", "cuda"]):
        patch(os.path.join(root, d), d)
