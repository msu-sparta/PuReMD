#!/usr/bin/env python3
"""Chained dual CG: pairwise block sums, and the sums of the solution returned with the
solver scalars (no separate reduction, copy and wait for the charges); no fill of the
charge scratch array; three-body count from the index scan when the size check is deferred.
Usage: charge_sums.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]

class F:
    def __init__(self, fn):
        self.p = os.path.join(D, fn); self.fn = fn; self.s = open(self.p).read()
    def sub(self, old, new, cnt=1):
        n = self.s.count(old)
        assert n == cnt, "%s: %d matches, expected %d for:\n%s" % (self.fn, n, cnt, old[:300])
        self.s = self.s.replace(old, new)
    def func(self, start, new):
        assert self.s.count(start) == 1, "%s: %d matches for %s" % (self.fn, self.s.count(start), start)
        a = self.s.index(start); b = self.s.index("\n}\n", a) + 3
        self.s = self.s[:a] + new + self.s[b:]
    def save(self):
        open(self.p, "w").write(self.s)

# =========================================================== gpu_spar_lin_alg.cu
f = F("gpu_spar_lin_alg.cu")

f.sub("""/* step 55: out[0..1] += a.b (both components), result stays on the device */
""", """/* Sum of the partial sums of the threads of a block (nv per thread, value v
 * of thread t in sdata[nv * t + v]); afterwards the sums are in
 * sdata[0 .. nv - 1]. All threads of the block call it after a
 * __syncthreads( ). Pairwise over the threads in log2(block size) rounds;
 * GPU_SUM_TREE 0: thread 0 adds them up one after the other. */
#ifndef GPU_SUM_TREE
  #define GPU_SUM_TREE (1)
#endif

GPU_DEVICE static inline void block_sums( real * const sdata, int nv )
{
#if GPU_SUM_TREE
    int w, h, v;

    for ( w = blockDim.x; w > 1; w = h )
    {
        h = (w + 1) / 2;
        if ( (int) threadIdx.x < w / 2 )
        {
            for ( v = 0; v < nv; ++v )
            {
                sdata[nv * threadIdx.x + v] += sdata[nv * (threadIdx.x + h) + v];
            }
        }
        __syncthreads( );
    }
#else
    int j, v;

    if ( threadIdx.x == 0 )
    {
        for ( j = 1; j < (int) blockDim.x; ++j )
        {
            for ( v = 0; v < nv; ++v )
            {
                sdata[v] += sdata[nv * j + v];
            }
        }
    }
#endif
}


/* step 55: out[0..1] += a.b (both components), result stays on the device */
""")

f.func("GPU_GLOBAL void k_dual_dot_dev(", """GPU_GLOBAL void k_dual_dot_dev( rvec2 const * const a, rvec2 const * const b,
        real * const out, int n )
{
    extern __shared__ real sdata[];
    int i;
    real s0, s1;

    /* the threads stride over the entries, so any number of blocks covers
     * them (see GPU_SUM_BLOCKS) */
    s0 = 0.0;
    s1 = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        s0 += a[i][0] * b[i][0];
        s1 += a[i][1] * b[i][1];
    }
    sdata[2 * threadIdx.x] = s0;
    sdata[2 * threadIdx.x + 1] = s1;

    __syncthreads( );

    block_sums( sdata, 2 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &out[0], sdata[0] );
        atomicAdd( &out[1], sdata[1] );
    }
}
""")

f.sub("""/* step 55: k_dual_fsai_update with the step lengths taken from the device:
 * alpha = sc[0..1] / sc[2..3] (r.p of the previous iteration over d.q),
 * rn_out[0..1] += |D^{-1} r|^2 */
""", """/* step 55: k_dual_fsai_update with the step lengths taken from the device:
 * alpha = sc[0..1] / sc[2..3] (r.p of the previous iteration over d.q),
 * rn_out[0..1] += |D^{-1} r|^2, xs_out[0..1] += sum of the entries of x */
""")
f.func("GPU_GLOBAL void k_dual_fsai_update_dev(", """GPU_GLOBAL void k_dual_fsai_update_dev( rvec2 * const x, rvec2 * const r,
        rvec2 const * const q, rvec2 * const p, rvec2 const * const d,
        real const * const Hdia_inv, real const * const sc, int upd,
        real * const rn_out, real * const xs_out, int n )
{
    extern __shared__ real sdata[];
    int i;
    real r0, r1, x0, x1, s0, s1, s2, s3, a0, a1;

    /* the threads stride over the entries, see GPU_SUM_BLOCKS */
    s0 = 0.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    a0 = 0.0;
    a1 = 0.0;
    if ( upd == TRUE )
    {
        a0 = sc[0] / sc[2];
        a1 = sc[1] / sc[3];
    }
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        r0 = r[i][0];
        r1 = r[i][1];
        x0 = x[i][0];
        x1 = x[i][1];
        if ( upd == TRUE )
        {
            x0 += a0 * d[i][0];
            x1 += a1 * d[i][1];
            x[i][0] = x0;
            x[i][1] = x1;
            r0 -= a0 * q[i][0];
            r1 -= a1 * q[i][1];
            r[i][0] = r0;
            r[i][1] = r1;
        }
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        s2 += x0;
        s3 += x1;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s0 += r0 * r0;
        s1 += r1 * r1;
    }
    sdata[4 * threadIdx.x] = s0;
    sdata[4 * threadIdx.x + 1] = s1;
    sdata[4 * threadIdx.x + 2] = s2;
    sdata[4 * threadIdx.x + 3] = s3;

    __syncthreads( );

    block_sums( sdata, 4 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &rn_out[0], sdata[0] );
        atomicAdd( &rn_out[1], sdata[1] );
        atomicAdd( &xs_out[0], sdata[2] );
        atomicAdd( &xs_out[1], sdata[3] );
    }
}
""")

f.sub("""/* start of the chained CG in one kernel: r = b - q (q = A x), p = 0,
 * bb_out[0..1] += b.b, rn_out[0..1] += |D^{-1} r|^2 */
""", """/* start of the chained CG in one kernel: r = b - q (q = A x), p = 0,
 * bb_out[0..1] += b.b, rn_out[0..1] += |D^{-1} r|^2,
 * xs_out[0..1] += sum of the entries of x */
""")
f.func("GPU_GLOBAL void k_dual_cg_init_dev(", """GPU_GLOBAL void k_dual_cg_init_dev( rvec2 const * const b, rvec2 const * const q,
        rvec2 const * const x, rvec2 * const r, rvec2 * const p,
        real const * const Hdia_inv, real * const bb_out, real * const rn_out,
        real * const xs_out, int n )
{
    extern __shared__ real sdata[];
    int i;
    real r0, r1, s0, s1, s2, s3, s4, s5;

    s0 = 0.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    s4 = 0.0;
    s5 = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        r0 = 1.0 * b[i][0] + -1.0 * q[i][0];
        r1 = 1.0 * b[i][1] + -1.0 * q[i][1];
        r[i][0] = r0;
        r[i][1] = r1;
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        s0 += b[i][0] * b[i][0];
        s1 += b[i][1] * b[i][1];
        s4 += x[i][0];
        s5 += x[i][1];
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s2 += r0 * r0;
        s3 += r1 * r1;
    }
    sdata[6 * threadIdx.x] = s0;
    sdata[6 * threadIdx.x + 1] = s1;
    sdata[6 * threadIdx.x + 2] = s2;
    sdata[6 * threadIdx.x + 3] = s3;
    sdata[6 * threadIdx.x + 4] = s4;
    sdata[6 * threadIdx.x + 5] = s5;

    __syncthreads( );

    block_sums( sdata, 6 );

    if ( threadIdx.x == 0 )
    {
        atomicAdd( &bb_out[0], sdata[0] );
        atomicAdd( &bb_out[1], sdata[1] );
        atomicAdd( &rn_out[0], sdata[2] );
        atomicAdd( &rn_out[1], sdata[3] );
        atomicAdd( &xs_out[0], sdata[4] );
        atomicAdd( &xs_out[1], sdata[5] );
    }
}
""")

# ---- chained solver: 8 scalars per iteration, the last two are the sums of x
f.sub("""static int cgs_cap = 0;
""", """static int cgs_cap = 0;
/* scalars per iteration in d_cgs */
#define CGS_W (8)
/* sums of the entries of x after the last chained solve (GPU_Dual_CG_X_Sum) */
static real cg_chain_xsum[2] = { 0.0, 0.0 };
static int cg_chain_xsum_ok = FALSE;
""")
f.sub(""" * cgs[2 + 6 k ...] = { r.p (2), d.q (2), |D^{-1} r|^2 (2) }, cgs[0..1] = b.b.
""", """ * cgs[2 + CGS_W k ...] = { r.p (2), d.q (2), |D^{-1} r|^2 (2), sum of x (2) },
 * cgs[0..1] = b.b.
""")
f.sub("2 + 6 * ", "2 + CGS_W * ", 7)
f.sub("""    k_dual_cg_init_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 4 * bs, s >>>
        ( b, workspace->d_workspace->q2, workspace->d_workspace->r2,
          workspace->d_workspace->p2, workspace->d_workspace->Hdia_inv,
          &d_cgs[0], &slot[4], n );
""", """    k_dual_cg_init_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 6 * bs, s >>>
        ( b, workspace->d_workspace->q2, x, workspace->d_workspace->r2,
          workspace->d_workspace->p2, workspace->d_workspace->Hdia_inv,
          &d_cgs[0], &slot[4], &slot[6], n );
""")
f.sub("""            k_dual_fsai_update_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 2 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE, &slot[10], n );
            k_dual_fsai_gather <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                  workspace->d_workspace->q2, &slot[6], n );
            /* p = G^T t and d = p + beta d */
            Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    workspace->d_workspace->d2, slot, &slot[6], n, bs, s );
""", """            k_dual_fsai_update_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 4 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE,
                  &slot[CGS_W + 4], &slot[CGS_W + 6], n );
            k_dual_fsai_gather <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->r2,
                  workspace->d_workspace->q2, &slot[CGS_W], n );
            /* p = G^T t and d = p + beta d */
            Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    workspace->d_workspace->d2, slot, &slot[CGS_W], n, bs, s );
""")
f.sub("""    cg_chain_pred = (need >= 0) ? need : done;
""", """    cg_chain_pred = (need >= 0) ? need : done;

    /* x after the last queued update */
    cg_chain_xsum[0] = h_cgs[2 + CGS_W * done + 6];
    cg_chain_xsum[1] = h_cgs[2 + CGS_W * done + 7];
    cg_chain_xsum_ok = TRUE;
""")
f.sub("""int GPU_dual_CG( reax_system const * const system,
""", """/* Sums of the entries of the solution of the last GPU_dual_CG call, if that
 * solve returned them with its scalars (chained solver); they are handed out
 * once.
 *
 * returns: TRUE if sum[0..1] was set */
int GPU_Dual_CG_X_Sum( real * const sum )
{
    if ( cg_chain_xsum_ok == FALSE )
    {
        return FALSE;
    }

    sum[0] = cg_chain_xsum[0];
    sum[1] = cg_chain_xsum[1];
    cg_chain_xsum_ok = FALSE;

    return TRUE;
}


int GPU_dual_CG( reax_system const * const system,
""")
f.sub("""    /* step 55: iterations chained on the device (single process, ghost
""", """    cg_chain_xsum_ok = FALSE;

    /* step 55: iterations chained on the device (single process, ghost
""")
f.save()

f = F("gpu_spar_lin_alg.h")
f.sub("""int GPU_dual_CG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );
""", """int GPU_dual_CG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_Dual_CG_X_Sum( real * const );
""")
f.save()

# =========================================================== gpu_charges.cu
f = F("gpu_charges.cu")
f.sub("""    spad = (real *) workspace->d_workspace->scratch[5];
    sCudaMemsetAsync( spad, 0, sizeof(real) * system->n,
            s, __FILE__, __LINE__ );
#endif

    k_extrapolate_charges_qeq_part2 <<<""", """    /* no fill: the kernel writes all n entries */
    spad = (real *) workspace->d_workspace->scratch[5];
#endif

    k_extrapolate_charges_qeq_part2 <<<""")
f.sub("""    int ret;
    real u;
    rvec2 my_sum, all_sum;
""", """    int ret, have_sum;
    real u;
    rvec2 my_sum, all_sum;
""")
f.sub("""#if defined(DUAL_SOLVER)
    sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(rvec2), __FILE__, __LINE__ );
    spad = (rvec2 *) workspace->d_workspace->scratch[5];

    /* compute local sums of pseudo-charges in s and t on device */
    GPU_Reduction_Sum( workspace->d_workspace->x, spad, system->n, 5, s );

    sCudaMemcpyAsync( &my_sum, spad, sizeof(rvec2), cudaMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
#else
""", """    have_sum = FALSE;

#if defined(DUAL_SOLVER)
    /* the chained solver returns the sums of s and t with its scalars:
     * no reduction, copy and wait here */
    have_sum = GPU_Dual_CG_X_Sum( my_sum );

    if ( have_sum == FALSE )
    {
        sCudaCheckMalloc( &workspace->d_workspace->scratch[5],
                &workspace->d_workspace->scratch_size[5],
                sizeof(rvec2), __FILE__, __LINE__ );
        spad = (rvec2 *) workspace->d_workspace->scratch[5];

        /* compute local sums of pseudo-charges in s and t on device */
        GPU_Reduction_Sum( workspace->d_workspace->x, spad, system->n, 5, s );

        sCudaMemcpyAsync( &my_sum, spad, sizeof(rvec2), cudaMemcpyDeviceToHost,
                s, __FILE__, __LINE__ );
    }
#else
""")
f.sub("""#endif

    cudaStreamSynchronize( s );

    /* global reduction on pseudo-charges for s and t */
""", """#endif

    if ( have_sum == FALSE )
    {
        cudaStreamSynchronize( s );
    }

    /* global reduction on pseudo-charges for s and t */
""")
f.save()

# =========================================================== gpu_valence_angles.cu
f = F("gpu_valence_angles.cu")
f.sub("""static int GPU_Estimate_Storage_Three_Body( reax_system * const system,
""", """/* When the size check of the three-body list is deferred, the list is known
 * to have enough rows, so the start indices are scanned right away and the
 * count of the step is read from the end of the scan (start index plus count
 * of the last row) instead of a separate reduction over the same array
 * (GPU_THB_TOTAL_FROM_SCAN 0: reduction as before). */
#ifndef GPU_THB_TOTAL_FROM_SCAN
  #define GPU_THB_TOTAL_FROM_SCAN (1)
#endif

/* TRUE: GPU_Estimate_Storage_Three_Body has scanned the start indices */
static int thb_scan_done = FALSE;

static void GPU_Init_Three_Body_Indices( control_params const * const,
        int * const, int, reax_list ** );


GPU_GLOBAL void k_thb_total_from_scan( int const * const cnt, int const * const index,
        int entries, int * const total )
{
    if ( blockIdx.x == 0 && threadIdx.x == 0 )
    {
        *total = (entries > 0) ? index[entries - 1] + cnt[entries - 1] : 0;
    }
}


static int GPU_Estimate_Storage_Three_Body( reax_system * const system,
""")
f.sub("""    GPU_Reduction_Sum( thbody, system->d_total_thbodies, system->total_bonds,
           3, control->gpu_streams[3] );

    if ( thb_total_pinned == NULL )
""", """    if ( thb_total_pinned == NULL )
""")
f.sub("""        thb_defer_max = lists[THREE_BODIES]->max_intrs;
        sCudaMemcpyAsync( thb_total_pinned, system->d_total_thbodies,
""", """        thb_defer_max = lists[THREE_BODIES]->max_intrs;
#if GPU_THB_TOTAL_FROM_SCAN
        GPU_Init_Three_Body_Indices( control, thbody, system->total_thbodies_indices, lists );
        k_thb_total_from_scan <<< 1, 1, 0, control->gpu_streams[3] >>>
            ( thbody, lists[THREE_BODIES]->index, system->total_bonds,
              system->d_total_thbodies );
        cudaCheckError( );
        thb_scan_done = TRUE;
#else
        GPU_Reduction_Sum( thbody, system->d_total_thbodies, system->total_bonds,
               3, control->gpu_streams[3] );
#endif
        sCudaMemcpyAsync( thb_total_pinned, system->d_total_thbodies,
""")
f.sub("""    sCudaMemcpyAsync( &system->total_thbodies, system->d_total_thbodies,
            sizeof(int), cudaMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
    cudaStreamSynchronize( control->gpu_streams[3] );
""", """    GPU_Reduction_Sum( thbody, system->d_total_thbodies, system->total_bonds,
           3, control->gpu_streams[3] );
    sCudaMemcpyAsync( &system->total_thbodies, system->d_total_thbodies,
            sizeof(int), cudaMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
    cudaStreamSynchronize( control->gpu_streams[3] );
""")
f.sub("""    if ( ret == SUCCESS )
    {
        GPU_Init_Three_Body_Indices( control, thbody, system->total_thbodies_indices, lists );
""", """    if ( ret == SUCCESS )
    {
        if ( thb_scan_done == FALSE )
        {
            GPU_Init_Three_Body_Indices( control, thbody, system->total_thbodies_indices, lists );
        }
        thb_scan_done = FALSE;
""")
f.save()
print("charge_sums.py: ok")
