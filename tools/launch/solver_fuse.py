#!/usr/bin/env python3
"""Chained dual CG (single process): fewer and cheaper small kernels per iteration.
Usage: solver_fuse.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]
p = os.path.join(D, "gpu_spar_lin_alg.cu"); s = open(p).read()
def sub(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, "%d matches, expected %d for:\n%s" % (n, cnt, old[:300])
    s = s.replace(old, new)

# ---- k_dual_dot_dev: threads stride over the entries
sub("""    extern __shared__ real sdata[];
    int i, j;
    real s0, s1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        sdata[2 * threadIdx.x] = a[i][0] * b[i][0];
        sdata[2 * threadIdx.x + 1] = a[i][1] * b[i][1];
    }
    else
    {
        sdata[2 * threadIdx.x] = 0.0;
        sdata[2 * threadIdx.x + 1] = 0.0;
    }

    __syncthreads( );
""", """    extern __shared__ real sdata[];
    int i, j;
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
""")

# ---- k_dual_fsai_update_dev: the same
sub("""    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, s0, s1, a0, a1;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < n )
    {
        r0 = r[i][0];
        r1 = r[i][1];
        if ( upd == TRUE )
        {
            a0 = sc[0] / sc[2];
            a1 = sc[1] / sc[3];
            x[i][0] += a0 * d[i][0];
            x[i][1] += a1 * d[i][1];
            r0 -= a0 * q[i][0];
            r1 -= a1 * q[i][1];
            r[i][0] = r0;
            r[i][1] = r1;
        }
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        sdata[2 * threadIdx.x] = r0 * r0;
        sdata[2 * threadIdx.x + 1] = r1 * r1;
    }
    else
    {
        sdata[2 * threadIdx.x] = 0.0;
        sdata[2 * threadIdx.x + 1] = 0.0;
    }

    __syncthreads( );
""", """    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, s0, s1, a0, a1;

    /* the threads stride over the entries, see GPU_SUM_BLOCKS */
    s0 = 0.0;
    s1 = 0.0;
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
        if ( upd == TRUE )
        {
            x[i][0] += a0 * d[i][0];
            x[i][1] += a1 * d[i][1];
            r0 -= a0 * q[i][0];
            r1 -= a1 * q[i][1];
            r[i][0] = r0;
            r[i][1] = r1;
        }
        p[i][0] = 0.0;
        p[i][1] = 0.0;
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s0 += r0 * r0;
        s1 += r1 * r1;
    }
    sdata[2 * threadIdx.x] = s0;
    sdata[2 * threadIdx.x + 1] = s1;

    __syncthreads( );
""")

# ---- new kernels and the wrapper, before the chained solver
sub("""static int cg_chain_pred = 0;
""", """/* Blocks of the kernels that only stream over vectors and add a sum to one
 * address (k_dual_dot_dev, k_dual_fsai_update_dev, k_dual_cg_init_dev). Every
 * block ends with atomic adds to that address, and adds to one address are
 * served one after the other (about 9 ns each on AMD MI300A, 1 to 3 ns on
 * NVIDIA), so with one block per gpu_block_size entries the adds cost more
 * than the vector work. The threads of these kernels stride over the entries,
 * and at most GPU_SUM_BLOCKS blocks are launched. */
#ifndef GPU_SUM_BLOCKS
  #define GPU_SUM_BLOCKS (64)
#endif
#define SUM_BLOCKS( b ) (((b) < (GPU_SUM_BLOCKS)) ? (b) : (GPU_SUM_BLOCKS))


/* start of the chained CG in one kernel: r = b - q (q = A x), p = 0,
 * bb_out[0..1] += b.b, rn_out[0..1] += |D^{-1} r|^2 */
GPU_GLOBAL void k_dual_cg_init_dev( rvec2 const * const b, rvec2 const * const q,
        rvec2 * const r, rvec2 * const p, real const * const Hdia_inv,
        real * const bb_out, real * const rn_out, int n )
{
    extern __shared__ real sdata[];
    int i, j;
    real r0, r1, s0, s1, s2, s3;

    s0 = 0.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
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
        r0 *= Hdia_inv[i];
        r1 *= Hdia_inv[i];
        s2 += r0 * r0;
        s3 += r1 * r1;
    }
    sdata[4 * threadIdx.x] = s0;
    sdata[4 * threadIdx.x + 1] = s1;
    sdata[4 * threadIdx.x + 2] = s2;
    sdata[4 * threadIdx.x + 3] = s3;

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        s0 = 0.0;
        s1 = 0.0;
        s2 = 0.0;
        s3 = 0.0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            s0 += sdata[4 * j];
            s1 += sdata[4 * j + 1];
            s2 += sdata[4 * j + 2];
            s3 += sdata[4 * j + 3];
        }
        atomicAdd( &bb_out[0], s0 );
        atomicAdd( &bb_out[1], s1 );
        atomicAdd( &rn_out[0], s2 );
        atomicAdd( &rn_out[1], s3 );
    }
}


/* k_dual_fsai_tgather followed by the direction update of the first n rows in
 * the same kernel: p += G^T t, then d = p + beta d with beta = sig_new / sig_old
 * read on the device (sig_old NULL: d = p) */
GPU_GLOBAL void k_dual_fsai_tgather_dir( int const * const tcnt, int const * const tcol,
        real const * const tval, rvec2 const * const t, rvec2 * const p, rvec2 * const d,
        real const * const sig_old, real const * const sig_new, int rows, int n )
{
    int c, i, k, m;
    real v, p0, p1;

    c = blockIdx.x * blockDim.x + threadIdx.x;

    if ( c >= rows )
    {
        return;
    }

    m = tcnt[c];
    p0 = 0.0;
    p1 = 0.0;
    for ( k = 0; k < m; ++k )
    {
        i = tcol[(size_t) k * rows + c];
        v = tval[(size_t) k * rows + c];
        p0 += v * t[i][0];
        p1 += v * t[i][1];
    }

    p0 = p[c][0] + p0;
    p1 = p[c][1] + p1;
    if ( m > 0 )
    {
        p[c][0] = p0;
        p[c][1] = p1;
    }

    if ( c < n )
    {
        if ( sig_old != NULL )
        {
            const real b0 = sig_new[0] / sig_old[0];
            const real b1 = sig_new[1] / sig_old[1];

            d[c][0] = 1.0 * p0 + b0 * d[c][0];
            d[c][1] = 1.0 * p1 + b1 * d[c][1];
        }
        else
        {
            d[c][0] = p0;
            d[c][1] = p1;
        }
    }
}


/* p += G^T t (t: n rows) and the direction update d = p + beta d (sig_old NULL:
 * d = p): one kernel if there is a transposed copy of the factor, else the
 * scatter over the rows of G and k_dual_cg_dir_dev */
static void Dual_FSAI_GT_Dir( rvec2 const * const t, rvec2 * const p, rvec2 * const d,
        real const * const sig_old, real const * const sig_new, int n, int block_size,
        cudaStream_t s )
{
    if ( fsai_t_ok == TRUE && fsai_trows >= n )
    {
        k_dual_fsai_tgather_dir <<< (fsai_trows + block_size - 1) / block_size, block_size, 0, s >>>
            ( fsai_tcnt, fsai_tcol, fsai_tval, t, p, d, sig_old, sig_new, fsai_trows, n );
    }
    else
    {
        Dual_FSAI_GT( t, p, n, block_size, s );
        k_dual_cg_dir_dev <<< (n + block_size - 1) / block_size, block_size, 0, s >>>
            ( d, p, sig_old, sig_new, n );
    }
}


static int cg_chain_pred = 0;
""")

# ---- k_dual_cg_dir_dev: sig_old NULL means d = p
sub("""    b0 = sig_new[0] / sig_old[0];
    b1 = sig_new[1] / sig_old[1];
    d[i][0] = 1.0 * p[i][0] + b0 * d[i][0];
    d[i][1] = 1.0 * p[i][1] + b1 * d[i][1];
""", """    if ( sig_old == NULL )
    {
        d[i][0] = p[i][0];
        d[i][1] = p[i][1];
        return;
    }

    b0 = sig_new[0] / sig_old[0];
    b1 = sig_new[1] / sig_old[1];
    d[i][0] = 1.0 * p[i][0] + b0 * d[i][0];
    d[i][1] = 1.0 * p[i][1] + b1 * d[i][1];
""")

# ---- the chained solver: setup
sub("""    Vector_Sum_rvec2( workspace->d_workspace->r2, 1.0, 1.0, b,
            -1.0, -1.0, workspace->d_workspace->q2, n, GPU_ARG );

    slot = &d_cgs[2];
    k_dual_dot_dev <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
        ( b, b, &d_cgs[0], n );
    k_dual_fsai_update_dev <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
        ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
          workspace->d_workspace->p2, workspace->d_workspace->d2,
          workspace->d_workspace->Hdia_inv, slot, FALSE, &slot[4], n );
""", """    slot = &d_cgs[2];
    /* r = b - A x, p = 0, b.b and |D^{-1} r|^2 */
    k_dual_cg_init_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 4 * bs, s >>>
        ( b, workspace->d_workspace->q2, workspace->d_workspace->r2,
          workspace->d_workspace->p2, workspace->d_workspace->Hdia_inv,
          &d_cgs[0], &slot[4], n );
""")
sub("""    Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2, n, bs, s );
    cudaCheckError( );

    Vector_Sum_rvec2( workspace->d_workspace->d2,
            1.0, 1.0, workspace->d_workspace->p2,
            0.0, 0.0, workspace->d_workspace->p2, n, GPU_ARG );
""", """    /* p = G^T G r and d = p */
    Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
            workspace->d_workspace->d2, NULL, NULL, n, bs, s );
    cudaCheckError( );
""")
# ---- the chained solver: iteration
sub("""            k_dual_dot_dev <<< (H->n + bs - 1) / bs, bs, sizeof(real) * 2 * bs, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->q2, &slot[2], H->n );
""", """            k_dual_dot_dev <<< SUM_BLOCKS( (H->n + bs - 1) / bs ), bs, sizeof(real) * 2 * bs, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->q2, &slot[2], H->n );
""")
sub("""            k_dual_fsai_update_dev <<< blocks, bs, sizeof(real) * 2 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE, &slot[10], n );
""", """            k_dual_fsai_update_dev <<< SUM_BLOCKS( blocks ), bs, sizeof(real) * 2 * bs, s >>>
                ( x, workspace->d_workspace->r2, workspace->d_workspace->q2,
                  workspace->d_workspace->p2, workspace->d_workspace->d2,
                  workspace->d_workspace->Hdia_inv, slot, TRUE, &slot[10], n );
""")
sub("""            Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2, n, bs, s );
            k_dual_cg_dir_dev <<< blocks, bs, 0, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->p2,
                  slot, &slot[6], n );
""", """            /* p = G^T t and d = p + beta d */
            Dual_FSAI_GT_Dir( workspace->d_workspace->q2, workspace->d_workspace->p2,
                    workspace->d_workspace->d2, slot, &slot[6], n, bs, s );
""")
open(p, "w").write(s)
print("solver_fuse.py: ok")
