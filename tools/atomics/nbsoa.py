#!/usr/bin/env python3
"""nbsoa.py <path to src/dist_mem> [hip|cuda ...]: one array per force component for the accumulator of the
nonbonded stream (f_vdw_clmb), written by k_vdW_coulomb_energy_pack_fast and read by k_reduction_stream_part1.
The same edits go to <dir>/cuda and <dir>/hip (no dialect-specific text is touched)."""
import sys, re, os

def span(src, name, kind="GPU_GLOBAL void"):
    m = re.search(r"^%s [^\n]*\b%s\(" % (kind, re.escape(name)), src, re.M)
    assert m, "%s not found" % name
    return m.start(), src.index("\n}\n", m.start()) + 3

def edit_fn(src, name, edits, kind="GPU_GLOBAL void"):
    a, b = span(src, name, kind); k = src[a:b]
    for old, new, cnt in edits:
        n = k.count(old)
        assert n == cnt, "%s: %r found %d times, expected %d" % (name, old[:70], n, cnt)
        k = k.replace(old, new)
    return src[:a] + k + src[b:]

def edit(src, old, new, cnt=1, what=""):
    n = src.count(old)
    assert n == cnt, "%s: %r found %d times, expected %d" % (what, old[:70], n, cnt)
    return src.replace(old, new)

NOTE = '''/* Layout of the force accumulator of the nonbonded stream (f_vdw_clmb).
 * The pair kernel adds the force on the second atom of every pair with atomic
 * adds. On GPUs that serve atomic adds from memory instead of the cache (seen
 * on AMD MI300A: one 64 byte write to memory per cache line that an atomic
 * instruction touches), the number of lines matters more than the number of
 * adds. The neighbors of an atom mostly have consecutive indices, so with one
 * array per component (x at [j], y at [N + j], z at [2 N + j]) the lanes of a
 * warp share a line among 8 atoms instead of 2.67 with the array of rvec.
 * GPU_NB_F_SOA selects the layout that k_vdW_coulomb_energy_pack_fast writes;
 * the other nonbonded kernels always write the array of rvec.
 * gpu_f_vdw_clmb_soa tells the sum over the streams (k_reduction_stream_part1)
 * what the current step used: 0 for the array of rvec, else the stride N.
 * Default: on for AMD GPUs (measured on MI300A only), off elsewhere. */
#ifndef GPU_NB_F_SOA
  #if defined(__HIP_PLATFORM_AMD__)
    #define GPU_NB_F_SOA (1)
  #else
    #define GPU_NB_F_SOA (0)
  #endif
#endif
int gpu_f_vdw_clmb_soa = 0;
'''

def patch(tree, dialect):
    def rd(f): return open(os.path.join(tree, f)).read()
    def wr(f, s): open(os.path.join(tree, f), "w").write(s); print("patched", dialect, f)

    s = rd("gpu_nonbonded.cu"); assert "GPU_NB_F_SOA" not in s
    s = edit(s, "int gpu_vdw_pack_gen = 0;\nstatic int vdw_pack_gen_seen = 0;\n",
             "int gpu_vdw_pack_gen = 0;\nstatic int vdw_pack_gen_seen = 0;\n" + NOTE, 1, "globals")
    s = edit_fn(s, "vdwf_pair", [
        ("        rvec * const f, rvec f_i, real * e_vdW_, real * e_ele_ )",
         "        rvec * const f, int f_soa, rvec f_i, real * e_vdW_, real * e_ele_ )", 1),
        ("    rvec_Add( f_i, temp );\n    rvec_Scale( temp, -1.0, temp );\n    atomic_rvecAdd( f[j], temp );\n",
         "    rvec_Add( f_i, temp );\n"
         "    if ( f_soa > 0 ) {\n"
         "        /* one array per component, see GPU_NB_F_SOA */\n"
         "        real * const fs = (real *) f;\n\n"
         "        atomicAdd( &fs[j], -temp[0] );\n"
         "        atomicAdd( &fs[f_soa + j], -temp[1] );\n"
         "        atomicAdd( &fs[2 * f_soa + j], -temp[2] );\n"
         "    } else {\n"
         "        rvec_Scale( temp, -1.0, temp );\n"
         "        atomic_rvecAdd( f[j], temp );\n"
         "    }\n", 1)], kind="__device__ __forceinline__ static void")
    K = "k_vdW_coulomb_energy_pack_fast"
    s = edit_fn(s, K, [
        ("        int const * const cand, int const * const cand_end, int upd )",
         "        int const * const cand, int const * const cand_end, int upd, int f_soa )", 1),
        ("                    f, f_i, &e_vdW_, &e_ele_ );", "                    f, f_soa, f_i, &e_vdW_, &e_ele_ );", 1),
        ("                f, f_i, &e_vdW_, &e_ele_ );", "                f, f_soa, f_i, &e_vdW_, &e_ele_ );", 1),
        ("    if ( lane_id == 0 ) {\n        atomic_rvecAdd( f[i], f_i );\n",
         "    if ( lane_id == 0 ) {\n"
         "        if ( f_soa > 0 ) {\n"
         "            real * const fs = (real *) f;\n\n"
         "            atomicAdd( &fs[i], f_i[0] );\n"
         "            atomicAdd( &fs[f_soa + i], f_i[1] );\n"
         "            atomicAdd( &fs[2 * f_soa + i], f_i[2] );\n"
         "        } else {\n"
         "            atomic_rvecAdd( f[i], f_i );\n"
         "        }\n", 1)])
    # launch: the layout of this step is decided where the kernel is chosen
    old_l = "                          , nb_cand, nb_cand_end, update_energy );\n                } else {\n"
    new_l = "                          , nb_cand, nb_cand_end, update_energy, gpu_f_vdw_clmb_soa );\n                } else {\n"
    s = edit(s, old_l, new_l, 1, "launch")
    old_c = ("                if ( control->nonb_single <= 0\n"
             "                        && control->gpu_block_size <= WARP_SIZE * VDWF_MAX_WARPS\n"
             "                        && control->gpu_block_size % WARP_SIZE == 0 ) {\n")
    new_c = old_c + ("#if !defined(GPU_STREAM_SINGLE_ACCUM)\n"
                     "                    gpu_f_vdw_clmb_soa = (GPU_NB_F_SOA) ? system->N : 0;\n"
                     "#endif\n")
    s = edit(s, old_c, new_c, 1, "choice")
    # every step starts with the array of rvec; only the fast kernel switches
    old_p = ("    update_energy = (out_control->energy_update_freq > 0\n"
             "            && data->step % out_control->energy_update_freq == 0) ? TRUE : FALSE;\n")
    a, b = span(s, "GPU_Compute_NonBonded_Forces_Part2", kind="void")
    body = s[a:b]; assert body.count(old_p) == 1
    body = body.replace(old_p, old_p + "    gpu_f_vdw_clmb_soa = 0;\n")
    s = s[:a] + body + s[b:]
    wr("gpu_nonbonded.cu", s)

    s = rd("gpu_bond_orders.cu"); assert "gpu_f_vdw_clmb_soa" not in s
    s = edit(s, "extern int gpu_vdw_pack_gen;\n",
             "extern int gpu_vdw_pack_gen;\n/* layout of f_vdw_clmb in the current step, see gpu_nonbonded.cu */\nextern int gpu_f_vdw_clmb_soa;\n", 1, "extern")
    K = "k_reduction_stream_part1"
    s = edit_fn(s, K, [
        ("        rvec const * const f_tor, rvec * const f, int N )", "        rvec const * const f_tor, rvec * const f, int N, int nb_soa )", 1),
        ("    f[i][0] += f_hb[i][0] + f_vdw_clmb[i][0] + f_tor[i][0];\n"
         "    f[i][1] += f_hb[i][1] + f_vdw_clmb[i][1] + f_tor[i][1];\n"
         "    f[i][2] += f_hb[i][2] + f_vdw_clmb[i][2] + f_tor[i][2];\n",
         "    if ( nb_soa > 0 ) {\n"
         "        /* one array per component, see GPU_NB_F_SOA in gpu_nonbonded.cu */\n"
         "        real const * const fs = (real const *) f_vdw_clmb;\n\n"
         "        f[i][0] += f_hb[i][0] + fs[i] + f_tor[i][0];\n"
         "        f[i][1] += f_hb[i][1] + fs[nb_soa + i] + f_tor[i][1];\n"
         "        f[i][2] += f_hb[i][2] + fs[2 * nb_soa + i] + f_tor[i][2];\n"
         "    } else {\n"
         "        f[i][0] += f_hb[i][0] + f_vdw_clmb[i][0] + f_tor[i][0];\n"
         "        f[i][1] += f_hb[i][1] + f_vdw_clmb[i][1] + f_tor[i][1];\n"
         "        f[i][2] += f_hb[i][2] + f_vdw_clmb[i][2] + f_tor[i][2];\n"
         "    }\n", 1)])
    old = "          workspace->d_workspace->f_tor, workspace->d_workspace->f, system->N );\n"
    new = ("          workspace->d_workspace->f_tor, workspace->d_workspace->f, system->N,\n"
           "#if defined(FUSED_VDW_COULOMB)\n"
           "          (gpu_f_vdw_clmb_soa > 0) ? system->N : 0\n"
           "#else\n"
           "          0\n"
           "#endif\n"
           "        );\n")
    s = edit(s, old, new, 1, "reduction launch")
    wr("gpu_bond_orders.cu", s)

if __name__ == "__main__":
    root = sys.argv[1]
    for d in (sys.argv[2:] or ["hip", "cuda"]):
        patch(os.path.join(root, d), d)
