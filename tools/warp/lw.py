#!/usr/bin/env python3
"""lw.py <dist_mem dir> : logical warps (several atoms per warp) for the kernels that walk short per-atom lists.
Applies the same edits to <dir>/cuda and <dir>/hip (the edits are written in the HIP dialect and translated for cuda).
Usage: lw.py <path to src/dist_mem> [hip|cuda ...]"""
import sys, re, os

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = open(os.path.join(HERE, "lwarp_block.h")).read()      # CUDA dialect

def to_cuda(s):
    s = s.replace("hipcub::", "cub::").replace("hipCheckError", "cudaCheckError")
    s = re.sub(r"\bhip([A-Z])", r"cuda\1", s)
    return s

def span(src, name):
    m = re.search(r"^GPU_GLOBAL void [^\n]*\b%s\(" % re.escape(name), src, re.M)
    assert m, "kernel %s not found" % name
    e = src.index("\n}\n", m.start()) + 3
    return m.start(), e

def edit_kernel(src, name, edits):
    a, b = span(src, name); k = src[a:b]
    for old, new, cnt in edits:
        n = k.count(old)
        assert n == cnt, "%s: %r found %d times, expected %d" % (name, old[:70], n, cnt)
        k = k.replace(old, new)
    return src[:a] + k + src[b:]

def edit(src, old, new, cnt=1, what=""):
    n = src.count(old)
    assert n == cnt, "%s: %r found %d times, expected %d" % (what, old[:70], n, cnt)
    return src.replace(old, new)

def width_def(macro, kernel, w, extra=""):
    return ("/* lanes per atom in %s (logical warps, see gpu_helpers.h)%s */\n"
            "#ifndef %s\n  #define %s LW_SHORT_LIST(%d)\n#endif\n" % (kernel, extra, macro, macro, w))

def before_kernel(src, name, text, marker=None):
    """insert text before the comment block (or the launch-bounds #ifndef) that precedes the kernel"""
    a, _ = span(src, name)
    if marker is not None:
        i = src.rfind(marker, 0, a); assert i >= 0, "%s: marker not found" % name
        return src[:i] + text + src[i:]
    return src[:a] + text + src[a:]

def patch(tree, dialect):
    T = (lambda s: s) if dialect == "hip" else to_cuda
    def rd(f): return open(os.path.join(tree, f)).read()
    def wr(f, s): open(os.path.join(tree, f), "w").write(s); print("patched", dialect, f)

    # ---------------- shared primitives
    s = rd("gpu_helpers.h")
    blk = BLOCK if dialect == "cuda" else re.sub(r"\bcub::", "hipcub::", BLOCK)
    i = s.rindex("#endif"); assert "LW_SHORT_LIST" not in s
    wr("gpu_helpers.h", s[:i].rstrip("\n") + "\n" + blk + "\n\n" + s[i:])

    # ---------------- bond orders, part 2
    s = rd("gpu_bond_orders.cu"); K = "k_bond_order_part2_pack"
    s = before_kernel(s, K, width_def("LW_BO2", K, 8) + "\n\n", marker="/* step 63: k_bond_order_part2_pre with the atom types")
    s = edit_kernel(s, K, [
        ("    /* all threads within a warp are assigned the interactions\n     * for a unique atom */\n    i = thread_id / warpSize;",
         "    /* LW_BO2 lanes of a warp are assigned the interactions of one atom */\n    i = thread_id / LW_BO2;", 1),
        ("    lane_id = thread_id % warpSize;", "    lane_id = thread_id % LW_BO2;", 1),
        ("itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {", "itr < (end_i - start_i + LW_BO2 - 1) / LW_BO2; ++itr ) {", 1),
        ("        pj += warpSize;", "        pj += LW_BO2;", 1),
        (T("total_bond_order_i = hipcub::WarpReduce<double>(temp2[warp_id]).Sum(total_bond_order_i);"),
         "total_bond_order_i = LW_SUM( LW_BO2, temp2[warp_id], total_bond_order_i );", 1)])
    s = edit(s, K + " <<< control->blocks_warp_N, control->gpu_block_size,",
             K + " <<< LW_BLOCKS( system->N, LW_BO2, control->gpu_block_size ), control->gpu_block_size,", 1, K)
    wr("gpu_bond_orders.cu", s)

    # ---------------- bonds from the candidates, charge matrix etc. (gpu_forces.cu)
    s = rd("gpu_forces.cu"); K = "k_init_bonds_cand_pack"
    s = before_kernel(s, K, width_def("LW_BONDS_CAND", K, 16) + "\n", marker="/* step 59: register cap through launch bounds (blocks of at most\n * GPU_BLOCK_SIZE threads, LB_BONDS_CAND blocks per SM) */")
    s = edit_kernel(s, K, [
        ("    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;", "    i = (blockIdx.x * blockDim.x + threadIdx.x) / LW_BONDS_CAND;", 1),
        ("    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;", "    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % LW_BONDS_CAND;", 1),
        ("itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {", "itr < (end_i - start_i + LW_BONDS_CAND - 1) / LW_BONDS_CAND; ++itr ) {", 1),
        ("        const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );", "        const lane_mask_t wmask = lw_ballot<LW_BONDS_CAND>( flag == TRUE );", 1),
        ("        c += warpSize;", "        c += LW_BONDS_CAND;", 1),
        (T("    total_bond_order_i = hipcub::WarpReduce<double>(temp22[warp_id]).Sum(total_bond_order_i);"),
         "    total_bond_order_i = LW_SUM( LW_BONDS_CAND, temp22[warp_id], total_bond_order_i );", 1),
        (T("    dDeltap_self_i[0] = hipcub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[0]);"),
         "    dDeltap_self_i[0] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[0] );", 1),
        (T("    dDeltap_self_i[1] = hipcub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[1]);"),
         "    dDeltap_self_i[1] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[1] );", 1),
        (T("    dDeltap_self_i[2] = hipcub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[2]);"),
         "    dDeltap_self_i[2] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[2] );", 1)])
    s = edit(s, K + " <<< control->blocks_warp_N, control->gpu_block_size,",
             K + " <<< LW_BLOCKS( system->N, LW_BONDS_CAND, control->gpu_block_size ), control->gpu_block_size,", 1, K)
    wr("gpu_forces.cu", s)

    # ---------------- atom energies
    s = rd("gpu_multi_body.cu")
    K = "k_atom_energy_part1_opt"
    s = before_kernel(s, K, width_def("LW_AE", "k_atom_energy_part1_opt and k_atom_energy_part2_opt", 8) + "\n\n", marker="/* Compute lone pair term */")
    for K, tmp, nloop in (("k_atom_energy_part1_opt", "temp1", 1), ("k_atom_energy_part2_opt", "temp2", 2)):
        ed = [
            ("    /* all threads within a warp are assigned the interactions\n     * for a unique atom */\n    i = thread_id / warpSize;",
             "    /* LW_AE lanes of a warp are assigned the interactions of one atom */\n    i = thread_id / LW_AE;", 1),
            ("    lane_id = thread_id % warpSize;", "    lane_id = thread_id % LW_AE;", 1),
            ("itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr )", "itr < (end_i - start_i + LW_AE - 1) / LW_AE; ++itr )", nloop),
            ("pj += warpSize;", "pj += LW_AE;", nloop)]
        a, b = span(s, K); k = s[a:b]
        pat = re.compile(re.escape(T("hipcub::WarpReduce<double>(%s[warp_id]).Sum(" % tmp)) + r"(\w+)\);")
        k2, n = pat.subn(lambda m: "LW_SUM( LW_AE, %s[warp_id], %s );" % (tmp, m.group(1)), k)
        assert n == (2 if K.endswith("part1_opt") else 3), (K, n)
        s = s[:a] + k2 + s[b:]
        s = edit_kernel(s, K, ed)
    s = edit_kernel(s, "k_atom_energy_part2_opt", [
        ("    sum_ovun1 = __shfl_sync( FULL_LANE_MASK, sum_ovun1, 0 );", "    sum_ovun1 = lw_shfl<LW_AE>( sum_ovun1, 0 );", 1),
        ("    sum_ovun2 = __shfl_sync( FULL_LANE_MASK, sum_ovun2, 0 );", "    sum_ovun2 = lw_shfl<LW_AE>( sum_ovun2, 0 );", 1)])
    for K in ("k_atom_energy_part1_opt", "k_atom_energy_part2_opt"):
        s = edit(s, K + " <<< control->blocks_warp_n, control->gpu_block_size,",
                 K + " <<< LW_BLOCKS( system->n, LW_AE, control->gpu_block_size ), control->gpu_block_size,", 1, K)
    wr("gpu_multi_body.cu", s)

    # ---------------- bond energies
    s = rd("gpu_bonds.cu"); K = "k_bonds_opt"
    s = before_kernel(s, K, width_def("LW_BONDS", K, 8) + "\n", marker="/* step 59: register cap through launch bounds (blocks of at most\n * GPU_BLOCK_SIZE threads, LB_BONDS blocks per SM) */")
    s = edit_kernel(s, K, [
        ("    /* all threads within a warp are assigned the interactions\n     * for a unique atom */\n    i = thread_id / warpSize;",
         "    /* LW_BONDS lanes of a warp are assigned the interactions of one atom */\n    i = thread_id / LW_BONDS;", 1),
        ("    lane_id = thread_id % warpSize;", "    lane_id = thread_id % LW_BONDS;", 1),
        ("itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr )", "itr < (end_i - start_i + LW_BONDS - 1) / LW_BONDS; ++itr )", 1),
        ("        pj += warpSize;", "        pj += LW_BONDS;", 1),
        (T("    CdDelta_i = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CdDelta_i);"), "    CdDelta_i = LW_SUM( LW_BONDS, temp_d[warp_id], CdDelta_i );", 1),
        (T("    e_bond_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_bond_);"), "    e_bond_ = LW_SUM( LW_BONDS, temp_d[warp_id], e_bond_ );", 1)])
    s = edit(s, K + " <<< control->blocks_warp_n, control->gpu_block_size,",
             K + " <<< LW_BLOCKS( system->n, LW_BONDS, control->gpu_block_size ), control->gpu_block_size,", 1, K)
    wr("gpu_bonds.cu", s)

    # ---------------- valence angles, list part
    s = rd("gpu_valence_angles.cu"); K = "k_valence_angles_list_opt"; L = "LW_VAL_LIST"
    s = before_kernel(s, K, width_def(L, K, 8) + "\n", marker="/* List part of the valence angle kernel (see k_valence_angles_pairs): bond order")
    s = edit_kernel(s, K, [
        ("    /* all threads within a warp are assigned the interactions\n     * for a unique atom */\n    j = thread_id / warpSize;",
         "    /* %s lanes of a warp are assigned the interactions of one atom */\n    j = thread_id / %s;" % (L, L), 1),
        ("    if ( threadIdx.x % warpSize == 0 )", "    if ( threadIdx.x % " + L + " == 0 )", 1),
        ("        lane_id = thread_id % warpSize;", "        lane_id = thread_id % " + L + ";", 1),
        ("        const int nitr_j = (j < n) ? (end_j - start_j + warpSize - 1) / warpSize : 0;",
         "        const int nitr_j = (j < n) ? (end_j - start_j + %s - 1) / %s : 0;" % (L, L), 1),
        ("            t += warpSize;\n", "            t += " + L + ";\n", 1),
        (T("            SBOp = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(SBOp);"), "            SBOp = LW_SUM( %s, temp_d[warp_id], SBOp );" % L, 1),
        (T("            prod_SBO = hipcub::WarpReduce<double>(temp_d[warp_id]).Reduce(prod_SBO, Prod());"),
         "            prod_SBO = LW_PROD( %s, temp_d[warp_id], prod_SBO );" % L, 1),
        (T("        SBOp = hipcub::ShuffleIndex<WARP_SIZE>( SBOp, 0, FULL_WARP_MASK );"), "        SBOp = LW_LANE0( %s, SBOp );" % L, 1),
        (T("        prod_SBO = hipcub::ShuffleIndex<WARP_SIZE>( prod_SBO, 0, FULL_WARP_MASK );"), "        prod_SBO = LW_LANE0( %s, prod_SBO );" % L, 1),
        # bitmap of the bonds above the cutoff: two words whatever the width
        ("""        vm0 = __ballot_sync( FULL_WARP_MASK, (start_j + lane_id < end_j)
                && (BL.BO[start_j + lane_id] - thb_cut >= 0.0) );
        vm1 = __ballot_sync( FULL_WARP_MASK, (start_j + warpSize + lane_id < end_j)
                && (BL.BO[start_j + warpSize + lane_id] - thb_cut >= 0.0) );
        nvalid = 0;
        for ( itr = 0, t = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, t += warpSize )
        {
            nvalid += LANE_POPC( __ballot_sync( FULL_WARP_MASK, (t < end_j)
                        && (BL.BO[t] - thb_cut >= 0.0) ) );
        }
""",
         """        /* bit q of (vm0, vm1): bond q of atom j is above the cutoff, for the first
         * 2 * WARP_SIZE bonds whatever the width of the logical warp */
        vm0 = 0;
        vm1 = 0;
        nvalid = 0;
        for ( itr = 0, t = start_j + lane_id; itr < (nb + %(L)s - 1) / %(L)s; ++itr, t += %(L)s )
        {
            const lane_mask_t vm = lw_ballot<%(L)s>( (t < end_j)
                    && (BL.BO[t] - thb_cut >= 0.0) );

            if ( itr * %(L)s < WARP_SIZE )
            {
                vm0 |= vm << (itr * %(L)s);
            }
            else if ( itr * %(L)s < 2 * WARP_SIZE )
            {
                vm1 |= vm << (itr * %(L)s - WARP_SIZE);
            }
            nvalid += LANE_POPC( vm );
        }
""" % {"L": L}, 1),
        ("""            if ( nb <= 2 * warpSize )
            {
                rr = (qq < warpSize) ? LANE_POPC( vm0 & LANE_LT_MASK( qq ) )
                    : LANE_POPC( vm0 ) + LANE_POPC( vm1 & LANE_LT_MASK( qq - warpSize ) );
            }""",
         """            if ( nb <= 2 * WARP_SIZE )
            {
                rr = (qq < WARP_SIZE) ? LANE_POPC( vm0 & LANE_LT_MASK( qq ) )
                    : LANE_POPC( vm0 ) + LANE_POPC( vm1 & LANE_LT_MASK( qq - WARP_SIZE ) );
            }""", 1),
        ("        for ( itr = 0, m = lane_id; itr < (npair + warpSize - 1) / warpSize; ++itr, m += warpSize )",
         "        for ( itr = 0, m = lane_id; itr < (npair + %s - 1) / %s; ++itr, m += %s )" % (L, L, L), 1),
        ("            const lane_mask_t en = __ballot_sync( FULL_WARP_MASK, energy == 1 );", "            const lane_mask_t en = lw_ballot<%s>( energy == 1 );" % L, 1),
        ("                base = __shfl_sync( FULL_WARP_MASK, base, 0 );", "                base = lw_shfl<%s>( base, 0 );" % L, 1),
        ("        for ( itr = 0, t = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, t += warpSize )",
         "        for ( itr = 0, t = start_j + lane_id; itr < (nb + %s - 1) / %s; ++itr, t += %s )" % (L, L, L), 1)])
    s = edit(s, K + " <<< control->blocks_warp_N, control->gpu_block_size,",
             K + " <<< LW_BLOCKS( system->N, %s, control->gpu_block_size ), control->gpu_block_size," % L, 1, K)
    wr("gpu_valence_angles.cu", s)

    # ---------------- torsions, list part
    s = rd("gpu_torsion_angles.cu"); K = "k_torsion_angles_list"; L = "LW_TOR_LIST"
    s = edit(s, """GPU_DEVICE static inline int Tor_Owner_Lane( int excl, int t )
{
    int lo, step, e;

    /* largest lane s with excl_s <= t (excl is nondecreasing over the lanes) */
    lo = 0;
    for ( step = WARP_SIZE / 2; step > 0; step >>= 1 )
    {
        e = __shfl_sync( FULL_LANE_MASK, excl, lo + step );
""", width_def(L, K, 32) + """

GPU_DEVICE static inline int Tor_Owner_Lane( int excl, int t )
{
    int lo, step, e;

    /* largest lane s with excl_s <= t (excl is nondecreasing over the lanes) */
    lo = 0;
    for ( step = %(L)s / 2; step > 0; step >>= 1 )
    {
        e = lw_shfl<%(L)s>( excl, lo + step );
""" % {"L": L}, 1, "Tor_Owner_Lane")
    s = edit_kernel(s, K, [
        ("    const int j = thread_id / warpSize;", "    const int j = thread_id / %s;" % L, 1),
        ("    const int lane_id = thread_id % warpSize;", "    const int lane_id = thread_id % " + L + ";", 1),
        ("    for ( int base = 0; base < nb; base += warpSize )", "    for ( int base = 0; base < nb; base += %s )" % L, 1),
        ("        for ( int s = 1; s < WARP_SIZE; s <<= 1 )", "        for ( int s = 1; s < %s; s <<= 1 )" % L, 1),
        ("            const int v = __shfl_up_sync( FULL_LANE_MASK, incl, s );", "            const int v = lw_shfl_up<%s>( incl, s );" % L, 1),
        ("        const int total = __shfl_sync( FULL_LANE_MASK, incl, WARP_SIZE - 1 );", "        const int total = lw_shfl<%s>( incl, %s - 1 );" % (L, L), 1),
        ("        for ( int t0 = 0; t0 < total; t0 += WARP_SIZE )", "        for ( int t0 = 0; t0 < total; t0 += %s )" % L, 1),
        ("            const int o_pk = __shfl_sync( FULL_LANE_MASK, pk, src );", "            const int o_pk = lw_shfl<%s>( pk, src );" % L, 1),
        ("            const int o_np_l = __shfl_sync( FULL_LANE_MASK, np_l, src );", "            const int o_np_l = lw_shfl<%s>( np_l, src );" % L, 1),
        ("            const int o_start_pk = __shfl_sync( FULL_LANE_MASK, start_pk, src );", "            const int o_start_pk = lw_shfl<%s>( start_pk, src );" % L, 1),
        ("            const int o_start_pj = __shfl_sync( FULL_LANE_MASK, start_pj, src );", "            const int o_start_pj = lw_shfl<%s>( start_pj, src );" % L, 1),
        ("            const int o_type_k = __shfl_sync( FULL_LANE_MASK, type_k, src );", "            const int o_type_k = lw_shfl<%s>( type_k, src );" % L, 1),
        ("            const int o_excl = __shfl_sync( FULL_LANE_MASK, excl, src );", "            const int o_excl = lw_shfl<%s>( excl, src );" % L, 1),
        ("            const lane_mask_t en = __ballot_sync( FULL_LANE_MASK, hit == 1 );", "            const lane_mask_t en = lw_ballot<%s>( hit == 1 );" % L, 1),
        ("                slot = __shfl_sync( FULL_LANE_MASK, slot, 0 );", "                slot = lw_shfl<%s>( slot, 0 );" % L, 1)])
    s = edit(s, K + " <<< control->blocks_warp_n, control->gpu_block_size,",
             K + " <<< LW_BLOCKS( system->n, %s, control->gpu_block_size ), control->gpu_block_size," % L, 1, K)
    wr("gpu_torsion_angles.cu", s)

if __name__ == "__main__":
    root = sys.argv[1]
    for d in (sys.argv[2:] or ["hip", "cuda"]):
        patch(os.path.join(root, d), d)
