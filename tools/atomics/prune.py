#!/usr/bin/env python3
"""prune.py <src/dist_mem/cuda>: removes the code paths that the unified defaults no longer use:
the single record counter (GPU_REC_STRIPES == 1) and the square storage of the FSAI build (FSAI_PACKED == 0).
Apply to the cuda tree, then regenerate the hip tree with tools/cuda2hip/translate.sh."""
import sys, re, os
d = sys.argv[1]
def resolve(s, cond, expect):
    """keeps the true branch of every '#if <cond>' block (no nesting inside these blocks)"""
    out = []; lines = s.split("\n"); i = 0; n = 0
    while i < len(lines):
        if lines[i].strip() == "#if " + cond:
            n += 1; i += 1; keep = True
            while lines[i].strip() != "#endif":
                assert not lines[i].lstrip().startswith("#if"), "nested conditional at line %d" % i
                if lines[i].strip() == "#else": keep = False
                elif keep: out.append(lines[i][2:] if lines[i].startswith("  #define") else lines[i])
                i += 1
            i += 1
        else:
            out.append(lines[i]); i += 1
    assert n == expect, "%r: %d blocks, expected %d" % (cond, n, expect)
    return "\n".join(out)
def edit(f, fn):
    p = os.path.join(d, f); s = open(p).read(); s2 = fn(s); assert s2 != s; open(p, "w").write(s2); print("pruned", f)
def rep(s, a, b):
    assert s.count(a) == 1, a[:60]; return s.replace(a, b)
def helpers(s):
    s = resolve(s, "(GPU_REC_STRIPES) > 1", 8)
    s = rep(s, "#if (GPU_REC_STRIPES) < 1 || ((GPU_REC_STRIPES) & ((GPU_REC_STRIPES) - 1)) != 0\n  #error \"GPU_REC_STRIPES must be a power of two\"",
               "#if (GPU_REC_STRIPES) < 2 || ((GPU_REC_STRIPES) & ((GPU_REC_STRIPES) - 1)) != 0\n  #error \"GPU_REC_STRIPES must be a power of two, at least 2\"")
    s = rep(s, " * With GPU_REC_STRIPES > 1 the record arrays are cut into that many stripes with a\n", " * The record arrays are cut into GPU_REC_STRIPES stripes with a\n")
    s = rep(s, " GPU_REC_STRIPES must be a power of two; with 1\n * there is the one counter and the one segment of before.\n * Default: 64 on the AMD backend of HIP (measured on MI300A only), 1 elsewhere. */\n/* same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026) */\n",
               " GPU_REC_STRIPES must be a power of two, at\n * least 2. The same default on all platforms: 64 stripes are faster or equal on\n * MI300A, H200, A100 and V100 (Dec 2026). */\n")
    s = rep(s, "/* segments of a record list: the stripes, and the spill segment if there are\n * several stripes */\n", "/* segments of a record list: the stripes and the spill segment */\n")
    return s
edit("gpu_helpers.h", helpers)
edit("gpu_valence_angles.cu", lambda s: resolve(s, "(GPU_REC_STRIPES) > 1", 1))
def forces(s):
    s = resolve(s, "FSAI_PACKED", 1)
    s = rep(s, "#ifndef FSAI_PACKED\n  #define FSAI_PACKED (1)\n#endif\n", "")
    s = rep(s, " * memory. With FSAI_PACKED the lower triangle is stored row by row,\n", " * memory. The lower triangle is stored row by row,\n")
    return s
edit("gpu_forces.cu", forces)
