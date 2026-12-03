#!/usr/bin/env python3
"""mvdot.py <path to src/dist_mem> [hip|cuda ...]: GPU_MATVEC_DOT_FUSED switch for the charge solver.
With 0 the matrix-vector product and the dot product x.Ax run as two kernels instead of the fused
k_dual_matvec_dot, whose per-block atomic adds to one address are slow on AMD GPUs."""
import sys, re, os

def to_cuda(s):
    s = s.replace("hipcub::", "cub::").replace("hipCheckError", "cudaCheckError")
    return re.sub(r"\bhip([A-Z])", r"cuda\1", s)

def edit(src, old, new, cnt=1, what=""):
    n = src.count(old)
    assert n == cnt, "%s: %r found %d times, expected %d" % (what, old[:70], n, cnt)
    return src.replace(old, new)

NOTE = '''/* GPU_MATVEC_DOT_FUSED: in k_dual_matvec_dot every block adds its part of the
 * dot product to one address with atomic adds (2 adds per block, a block holds
 * gpu_block_size / WARP_SIZE rows). Where atomic adds to one cache line are
 * served one after the other by memory (AMD GPUs: about 9 ns per add on MI300A,
 * against about 1 ns on NVIDIA H200), these adds cost as much as the product
 * itself, and the plain product followed by k_dual_dot_dev (one block per
 * gpu_block_size rows) is faster.
 * Default: fused, except on the AMD backend of HIP (measured on MI300A only). */
#ifndef GPU_MATVEC_DOT_FUSED
  #if defined(__HIP_PLATFORM_AMD__)
    #define GPU_MATVEC_DOT_FUSED (0)
  #else
    #define GPU_MATVEC_DOT_FUSED (1)
  #endif
#endif


'''
OLD = '''            if ( vf != NULL )
            {
                k_dual_matvec_dot<float> <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, vf, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, &slot[2], H->n );
            }
            else
            {
                k_dual_matvec_dot<real> <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, H->val, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, &slot[2], H->n );
            }
'''
NEW = '''#if GPU_MATVEC_DOT_FUSED
''' + OLD + '''#else
            if ( vf != NULL )
            {
                k_dual_sparse_matvec_full_opt_csr_f <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, vf, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            else
            {
                k_dual_sparse_matvec_full_opt_csr <<< blocks_w, bs,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (bs / WARP_SIZE), s >>>
                    ( H->start, H->end, H->j, H->val, workspace->d_workspace->d2,
                      workspace->d_workspace->q2, H->n );
            }
            k_dual_dot_dev <<< (H->n + bs - 1) / bs, bs, sizeof(real) * 2 * bs, s >>>
                ( workspace->d_workspace->d2, workspace->d_workspace->q2, &slot[2], H->n );
#endif
'''

def patch(tree, dialect):
    T = (lambda s: s) if dialect == "hip" else to_cuda
    p = os.path.join(tree, "gpu_spar_lin_alg.cu"); s = open(p).read()
    assert "GPU_MATVEC_DOT_FUSED" not in s
    mark = "/* step 55: matrix-vector product b = A x with the dot product x.b\n"
    s = edit(s, mark, NOTE + mark, 1, "note")
    s = edit(s, T(OLD), T(NEW), 1, "launch")
    open(p, "w").write(s); print("patched", dialect, "gpu_spar_lin_alg.cu")

if __name__ == "__main__":
    root = sys.argv[1]
    for d in (sys.argv[2:] or ["hip", "cuda"]):
        patch(os.path.join(root, d), d)
