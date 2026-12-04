#!/usr/bin/env python3
"""unify.py <src/dist_mem/cuda>: the same defaults of the tuning switches on every platform
(Dec 2026: the settings found on MI300A are also the fastest on H200, A100 and V100).
Apply to the cuda tree, then regenerate the hip tree with tools/cuda2hip/translate.sh."""
import sys, re, os
d = sys.argv[1]
def sub(f, pat, new, cnt=1, flags=re.S):
    p = os.path.join(d, f); s = open(p).read()
    s2, n = re.subn(pat, new, s, flags=flags)
    assert n == cnt, "%s: %r matched %d times, expected %d" % (f, pat[:60], n, cnt)
    open(p, "w").write(s2); print("patched", f, pat[:40].replace("\n", " "))
def default(f, name, val, note):
    sub(f, r"(#ifndef %s\n)  #if defined\(__HIP_PLATFORM_AMD__\)\n    #define %s \(\d+\)\n  #else\n    #define %s \(\d+\)\n  #endif\n(#endif\n)" % (name, name, name),
        r"/* %s */\n\1  #define %s (%s)\n\2" % (note, name, val))
N = "same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026)"
default("gpu_helpers.h", "GPU_REC_STRIPES", 64, N)
default("gpu_forces.cu", "FSAI_WPB", 1, N)
default("gpu_nonbonded.cu", "GPU_NB_F_SOA", 1, N)
default("gpu_spar_lin_alg.cu", "GPU_FSAI_TRANSPOSE", 1, N)
default("gpu_spar_lin_alg.cu", "GPU_MATVEC_DOT_FUSED", 0, N + "; the fused kernel gains at most 0.6% on H200 alone")
sub("gpu_helpers.h",
    r"/\* default width of a kernel that walks lists of some ten entries per atom:\n \* w lanes on 64 lane warps, full warps otherwise \(as before\) \*/\n#define LW_SHORT_LIST\(w\) \(\(WARP_SIZE == 64\) \? \(w\) : WARP_SIZE\)\n",
    "/* default width of a kernel that walks lists of some ten entries per atom:\n"
    " * w lanes per atom, on any warp size (at most the warp). The width follows the\n"
    " * length of the lists, not the vendor: the same widths are the fastest on\n"
    " * 64 lane warps (MI300A) and on 32 lane warps (H200, A100, V100). */\n"
    "#define LW_SHORT_LIST(w) (((w) < WARP_SIZE) ? (w) : WARP_SIZE)\n")
