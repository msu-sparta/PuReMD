#!/usr/bin/env python3
"""fsai.py <path to src/dist_mem> [hip|cuda ...]: FSAI preconditioner of the QEq solver.
 1. k_fsai_build_warp keeps the Cholesky factor of a row as a packed lower triangle in shared memory, and the
    number of rows per block (FSAI_WPB) can be set at compile time.
 2. A transposed copy of the factor (GPU_FSAI_TRANSPOSE) replaces the scatter with atomic adds
    (k_dual_fsai_scatter) by a gather (k_dual_fsai_tgather).
The edits are written in the HIP dialect and translated for <dir>/cuda."""
import sys, re, os

def to_cuda(t):
    t = t.replace("hipcub::", "cub::").replace("hipCheckError", "cudaCheckError").replace("sHip", "sCuda")
    t = re.sub(r"\bhip([A-Z])", r"cuda\1", t)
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

WPB = '''/* Rows (warps) per block, and the storage of the Cholesky factor of a row in shared
 * memory. With FSAI_PACKED the lower triangle is stored row by row,
 * FSAI_KMAX (FSAI_KMAX + 1) / 2 doubles (4.1 KB) per row instead of the
 * FSAI_KMAX (FSAI_KMAX + 1) doubles (8.3 KB) of the rectangle: the shared memory
 * of a block bounds the number of rows that a compute unit works on at a time
 * (AMD GPUs: 64 KB per compute unit, one block of 4 rows with the rectangle).
 * On MI300A the time of a build follows the number of rows per compute unit
 * (78480 rows: 7.7 ms with the rectangle and 4 rows per block, 3.1 ms with the
 * triangle, 2.6 ms with the triangle and one row per block), so the AMD backend
 * of HIP gets one row per block (measured on MI300A only). */
#ifndef FSAI_WPB
  #if defined(__HIP_PLATFORM_AMD__)
    #define FSAI_WPB (1)
  #else
    #define FSAI_WPB (4)
  #endif
#endif
#ifndef FSAI_PACKED
  #define FSAI_PACKED (1)
#endif
#if FSAI_PACKED
  #define FSAI_LDIM ((FSAI_KMAX * (FSAI_KMAX + 1)) / 2)
  #define FSAI_LT(a, b) L[((a) * ((a) + 1)) / 2 + (b)]
#else
  #define FSAI_LDIM (FSAI_KMAX * (FSAI_KMAX + 1))
  #define FSAI_LT(a, b) L[(a) * (FSAI_KMAX + 1) + (b)]
#endif
'''

TNOTE = '''

/* Transposed copy of the FSAI factor
 *
 * k_dual_fsai_scatter computes p += G^T t from the rows of G with two atomic adds
 * per entry, and nearly every one of them goes to a cache line of its own. On GPUs
 * that serve an atomic add from memory (seen on AMD MI300A, see GPU_NB_F_SOA in
 * gpu_nonbonded.cu) the scatter then costs more than twice the product with G.
 * With GPU_FSAI_TRANSPOSE the rows of G^T are stored whenever G is built (after a
 * neighbor rebuild), column-major like G: entry k of row c at [k * rows + c],
 * fsai_tcnt[c] entries, and the product with G^T is a gather without atomic adds
 * (k_dual_fsai_tgather).
 * Default: on for the AMD backend of HIP (measured on MI300A only), off elsewhere. */
#ifndef GPU_FSAI_TRANSPOSE
  #if defined(__HIP_PLATFORM_AMD__)
    #define GPU_FSAI_TRANSPOSE (1)
  #else
    #define GPU_FSAI_TRANSPOSE (0)
  #endif
#endif
static int *fsai_tcnt = NULL;
static int *fsai_tcol = NULL;
static real *fsai_tval = NULL;
static size_t fsai_tcnt_size = 0, fsai_tcol_size = 0, fsai_tval_size = 0;
static int *d_fsai_tmax = NULL;
static int *fsai_tmax_pinned = NULL;
/* rows of the transposed copy, and TRUE if it matches the current factor */
static int fsai_trows = 0;
static int fsai_t_ok = FALSE;


/* number of entries of every column of G: cnt[c] (zeroed before) */
GPU_GLOBAL void k_fsai_t_count( int const * const col, real const * const val,
        int K, int n, int * const cnt )
{
    int i, k;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    for ( k = 0; k < K; ++k )
    {
        if ( val[(size_t) k * n + i] != 0.0 )
        {
            atomicAdd( &cnt[col[(size_t) k * n + i]], 1 );
        }
    }
}


/* largest entry of v[0..n), all at least 0, into *out (zeroed before) */
GPU_GLOBAL void k_fsai_t_max( int const * const v, int n, int * const out )
{
    extern __shared__ int smax[];
    int i, j, m;

    i = blockIdx.x * blockDim.x + threadIdx.x;
    smax[threadIdx.x] = (i < n) ? v[i] : 0;

    __syncthreads( );

    if ( threadIdx.x == 0 )
    {
        m = 0;
        for ( j = 0; j < blockDim.x; ++j )
        {
            if ( smax[j] > m )
            {
                m = smax[j];
            }
        }
        atomicMax( out, m );
    }
}


/* rows of G^T: entry (i, c) of G becomes the next entry of row c (cnt zeroed before;
 * afterwards cnt[c] is the number of entries of row c) */
GPU_GLOBAL void k_fsai_t_fill( int const * const col, real const * const val,
        int K, int n, int * const cnt, int * const tcol, real * const tval, int rows )
{
    int i, k, c, slot;
    real v;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    for ( k = 0; k < K; ++k )
    {
        v = val[(size_t) k * n + i];
        if ( v != 0.0 )
        {
            c = col[(size_t) k * n + i];
            slot = atomicAdd( &cnt[c], 1 );
            tcol[(size_t) slot * rows + c] = i;
            tval[(size_t) slot * rows + c] = v;
        }
    }
}


/* part 3 from the transposed copy: p += G^T t, one thread per row of G^T */
GPU_GLOBAL void k_dual_fsai_tgather( int const * const tcnt, int const * const tcol,
        real const * const tval, rvec2 const * const t, rvec2 * const p, int rows )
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

    if ( m > 0 )
    {
        p[c][0] += p0;
        p[c][1] += p1;
    }
}


/* Builds the transposed copy of the factor that k_fsai_build_warp has just been
 * launched for on stream s (n rows, K entries per row, columns below rows). Waits
 * for the stream: the number of entries per row of G^T sizes the arrays. */
void GPU_Fsai_Transpose( int n, int rows, int K, int block_size, hipStream_t s )
{
    fsai_t_ok = FALSE;

#if GPU_FSAI_TRANSPOSE
    int blocks, tK;

    if ( n <= 0 || rows < n )
    {
        return;
    }

    if ( fsai_tmax_pinned == NULL )
    {
        sHipMalloc( (void **) &d_fsai_tmax, sizeof(int), __FILE__, __LINE__ );
        hipHostMalloc( (void **) &fsai_tmax_pinned, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );
        hipCheckError( );
    }
    sHipCheckMalloc( (void **) &fsai_tcnt, &fsai_tcnt_size, sizeof(int) * rows,
            __FILE__, __LINE__ );

    blocks = (n + block_size - 1) / block_size;

    sHipMemsetAsync( fsai_tcnt, 0, sizeof(int) * rows, s, __FILE__, __LINE__ );
    sHipMemsetAsync( d_fsai_tmax, 0, sizeof(int), s, __FILE__, __LINE__ );
    k_fsai_t_count <<< blocks, block_size, 0, s >>>
        ( gpu_fsai_col, gpu_fsai_val, K, n, fsai_tcnt );
    k_fsai_t_max <<< (rows + block_size - 1) / block_size, block_size,
                 sizeof(int) * block_size, s >>>
        ( fsai_tcnt, rows, d_fsai_tmax );
    hipCheckError( );
    sHipMemcpyAsync( fsai_tmax_pinned, d_fsai_tmax, sizeof(int), hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );
    tK = *fsai_tmax_pinned;

    if ( tK < 1 )
    {
        return;
    }

    sHipCheckMalloc( (void **) &fsai_tcol, &fsai_tcol_size, sizeof(int) * (size_t) tK * rows,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &fsai_tval, &fsai_tval_size, sizeof(real) * (size_t) tK * rows,
            __FILE__, __LINE__ );
    sHipMemsetAsync( fsai_tcnt, 0, sizeof(int) * rows, s, __FILE__, __LINE__ );
    k_fsai_t_fill <<< blocks, block_size, 0, s >>>
        ( gpu_fsai_col, gpu_fsai_val, K, n, fsai_tcnt, fsai_tcol, fsai_tval, rows );
    hipCheckError( );

    fsai_trows = rows;
    fsai_t_ok = TRUE;
#endif
}


/* p += G^T t (t: n rows): the gather over the transposed copy if there is one, else
 * the scatter over the rows of G */
static void Dual_FSAI_GT( rvec2 const * const t, rvec2 * const p, int n, int block_size,
        hipStream_t s )
{
    if ( fsai_t_ok == TRUE )
    {
        k_dual_fsai_tgather <<< (fsai_trows + block_size - 1) / block_size, block_size, 0, s >>>
            ( fsai_tcnt, fsai_tcol, fsai_tval, t, p, fsai_trows );
    }
    else
    {
        k_dual_fsai_scatter <<< (n + block_size - 1) / block_size, block_size, 0, s >>>
            ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, t, p, n );
    }
}
'''

def patch(tree, dialect):
    T = Tree(tree, dialect)

    # ---------------------------------------------------------------- build kernel
    s = T.rd("gpu_forces.cu"); assert "FSAI_PACKED" not in s
    s = T.edit(s, "#define FSAI_WPB (4)\n", WPB, 1, "wpb")
    a, b = span(s, "k_fsai_build_warp", kind=r"GPU_GLOBAL void __launch_bounds__\(WARP_SIZE \* FSAI_WPB\)")
    k = s[a:b]
    k = T.edit(k, "    __shared__ double sL[FSAI_WPB][FSAI_KMAX][FSAI_KMAX + 1];\n",
                  "    __shared__ double sL[FSAI_WPB][FSAI_LDIM];\n", 1, "sL")
    k = T.edit(k, "    double (* const L)[FSAI_KMAX + 1] = sL[w];\n", "    double * const L = sL[w];\n", 1, "L")
    k, n = re.subn(r"\bL\[([^\]\[]+)\]\[([^\]\[]+)\]", r"FSAI_LT(\1, \2)", k)
    assert n == 14, "L accesses: %d" % n
    assert not re.search(r"\bL\[", k)
    s = s[:a] + k + s[b:]
    s = T.edit(s,
        "                      system->n, (gpu_fsai_xr == TRUE) ? 1 : 0 );\n"
        "\n"
        "                gpu_fsai_n = system->n;\n",
        "                      system->n, (gpu_fsai_xr == TRUE) ? 1 : 0 );\n"
        "                hipCheckError( );\n"
        "\n"
        "                /* transposed copy for the product with G^T (gpu_spar_lin_alg.cu) */\n"
        "                GPU_Fsai_Transpose( system->n, (gpu_fsai_xr == TRUE) ? system->N : system->n,\n"
        "                        gpu_fsai_K, control->gpu_block_size, control->gpu_streams[5] );\n"
        "\n"
        "                gpu_fsai_n = system->n;\n", 1, "transpose call")
    T.wr("gpu_forces.cu", s)

    # ---------------------------------------------------------------- solver
    s = T.rd("gpu_spar_lin_alg.cu"); assert "GPU_FSAI_TRANSPOSE" not in s
    a, b = span(s, "k_dual_fsai_scatter")
    s = s[:b] + T.tr(TNOTE) + s[b:]
    for bsname, cnt in (("block_size", 1), ("bs", 1)):
        s = T.edit(s,
            "    k_dual_fsai_scatter <<< blocks, %s, 0, s >>>\n"
            "        ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->q2,\n"
            "          workspace->d_workspace->p2, n );\n" % bsname,
            "    Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2, n, %s, s );\n" % bsname,
            cnt, "site " + bsname)
    s = T.edit(s,
        "            k_dual_fsai_scatter <<< blocks, bs, 0, s >>>\n"
        "                ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, workspace->d_workspace->q2,\n"
        "                  workspace->d_workspace->p2, n );\n",
        "            Dual_FSAI_GT( workspace->d_workspace->q2, workspace->d_workspace->p2, n, bs, s );\n", 1, "site 3")
    s = T.edit(s,
        "    k_dual_fsai_scatter <<< blocks, block_size, 0, s >>>\n"
        "        ( gpu_fsai_col, gpu_fsai_val, gpu_fsai_K, t, out, n );\n",
        "    Dual_FSAI_GT( t, out, n, block_size, s );\n", 1, "site 4")
    assert s.count("k_dual_fsai_scatter <<<") == 1
    T.wr("gpu_spar_lin_alg.cu", s)

    s = T.rd("gpu_spar_lin_alg.h"); assert "GPU_Fsai_Transpose" not in s
    s = T.edit(s, "\n\n#endif\n",
               "\n/* transposed copy of the FSAI factor, built when the factor is (gpu_forces.cu) */\n"
               "void GPU_Fsai_Transpose( int, int, int, int, hipStream_t );\n"
               "\n\n#endif\n", 1, "header")
    T.wr("gpu_spar_lin_alg.h", s)

if __name__ == "__main__":
    root = sys.argv[1]
    for d in (sys.argv[2:] or ["hip", "cuda"]):
        patch(os.path.join(root, d), d)
