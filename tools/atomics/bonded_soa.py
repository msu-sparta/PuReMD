#!/usr/bin/env python3
"""Angle and torsion energy kernels: forces into a buffer with one array per
component (GPU_BONDED_F_SOA), energy sums only on the steps that report them.
Usage: soa.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]
def edit(name, subs):
    p = os.path.join(D, name); s = open(p).read()
    for old, new, cnt in subs:
        n = s.count(old)
        assert n == cnt, "%s: %d matches, expected %d for:\n%s" % (name, n, cnt, old[:200])
        s = s.replace(old, new)
    open(p, "w").write(s)

# ---- gpu_helpers.h
edit("gpu_helpers.h", [(
"""    atomicAdd( &ret[2], c * v[2] );
}

""",
"""    atomicAdd( &ret[2], c * v[2] );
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
#define GPU_BONDED_F_STRIDE( control, system ) \\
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

""", 1)])

# ---- gpu_valence_angles.cu
edit("gpu_valence_angles.cu", [
("""        real const * const rec_theta, rec_layout rec_lay, int nthreads,
        vdw_atom const * const ap )
""",
"""        real const * const rec_theta, rec_layout rec_lay, int nthreads,
        vdw_atom const * const ap, int f_soa, int upd )
""", 1),
("""            atomic_rvecScaledAdd( f[i], C8, vdi );
            atomic_rvecScaledAdd( f[j], C8, vdj );
            atomic_rvecScaledAdd( f[k], C8, vdk );
""",
"""            /* f: main force array (f_soa 0) or the buffer with one array per
             * component, see GPU_BONDED_F_SOA in gpu_helpers.h */
            atomic_forceScaledAdd( f, f_soa, i, C8, vdi );
            atomic_forceScaledAdd( f, f_soa, j, C8, vdj );
            atomic_forceScaledAdd( f, f_soa, k, C8, vdk );
""", 1),
("""            atomicAdd( &e_ang_g[j], e_ang_ );
            if ( e_pen_ != 0.0 )
            {
                atomicAdd( &e_pen_g[j], e_pen_ );
            }
            if ( e_coa_ != 0.0 )
            {
                atomicAdd( &e_coa_g[j], e_coa_ );
            }
""",
"""            /* the energies are summed only on the steps that report them */
            if ( upd != 0 )
            {
                atomicAdd( &e_ang_g[j], e_ang_ );
                if ( e_pen_ != 0.0 )
                {
                    atomicAdd( &e_pen_g[j], e_pen_ );
                }
                if ( e_coa_ != 0.0 )
                {
                    atomicAdd( &e_coa_g[j], e_coa_ );
                }
            }
""", 1),
("""                      workspace->d_workspace->CdDelta, workspace->d_workspace->f,
                      *(lists[BONDS]), system->reax_param.num_atom_types,
                      spad, &spad[system->N], &spad[2 * system->N],
                      d_val_vj, d_val_acc, d_val_cnt, d_val_rec_j, d_val_rec_pi, d_val_rec_pk,
                      d_val_rec_theta, val_lay, nthreads, val_ap );
""",
"""                      workspace->d_workspace->CdDelta,
                      (GPU_BONDED_F_STRIDE( control, system ) > 0)
                      ? workspace->d_workspace->f_tor : workspace->d_workspace->f,
                      *(lists[BONDS]), system->reax_param.num_atom_types,
                      spad, &spad[system->N], &spad[2 * system->N],
                      d_val_vj, d_val_acc, d_val_cnt, d_val_rec_j, d_val_rec_pi, d_val_rec_pk,
                      d_val_rec_theta, val_lay, nthreads, val_ap,
                      GPU_BONDED_F_STRIDE( control, system ),
                      (GPU_BONDED_E_EVERY_STEP) ? TRUE : update_energy );
""", 1),
])

# ---- gpu_torsion_angles.cu
edit("gpu_torsion_angles.cu", [
("""        int const * const rec_pi, int const * const rec_pl, rec_layout rec_lay, int nthreads )
""",
"""        int const * const rec_pi, int const * const rec_pl, rec_layout rec_lay, int nthreads,
        int f_soa, int upd )
""", 1),
("""        atomic_rvecAdd( f[i], f_i );
        atomic_rvecAdd( f[j], f_j );
        atomic_rvecAdd( f[k], f_k );
        atomic_rvecAdd( f[l], f_l );
        atomicAdd( &e_tor_g[j], e_tor_ );
        atomicAdd( &e_con_g[j], e_con_ );
""",
"""        /* f as an array of rvec (f_soa 0) or one array per component, see
         * GPU_BONDED_F_SOA in gpu_helpers.h */
        atomic_forceScaledAdd( f, f_soa, i, 1.0, f_i );
        atomic_forceScaledAdd( f, f_soa, j, 1.0, f_j );
        atomic_forceScaledAdd( f, f_soa, k, 1.0, f_k );
        atomic_forceScaledAdd( f, f_soa, l, 1.0, f_l );
        /* the energies are summed only on the steps that report them */
        if ( upd != 0 )
        {
            atomicAdd( &e_tor_g[j], e_tor_ );
            atomicAdd( &e_con_g[j], e_con_ );
        }
""", 1),
("""                  d_tor_cnt, d_tor_rec_j, d_tor_rec_pk, d_tor_rec_pi, d_tor_rec_pl,
                  tor_lay, nthreads );
""",
"""                  d_tor_cnt, d_tor_rec_j, d_tor_rec_pk, d_tor_rec_pi, d_tor_rec_pl,
                  tor_lay, nthreads, GPU_BONDED_F_STRIDE( control, system ),
                  (GPU_BONDED_E_EVERY_STEP) ? TRUE : update_energy );
""", 1),
])

# ---- gpu_bond_orders.cu: sum over the streams
edit("gpu_bond_orders.cu", [
("""        rvec const * const f_tor, rvec * const f, int N, int nb_soa )
""",
"""        rvec const * const f_tor, rvec * const f, int N, int nb_soa, int tor_soa )
""", 1),
("""#if defined(FUSED_VDW_COULOMB)
    if ( nb_soa > 0 ) {
        /* one array per component, see GPU_NB_F_SOA in gpu_nonbonded.cu */
""",
"""    /* f_tor: array of rvec (tor_soa 0) or one array per component, see
     * GPU_BONDED_F_SOA in gpu_helpers.h */
    real const * const ft = (real const *) f_tor;
    const int ta = (tor_soa > 0) ? 1 : 3;
    const int tb = (tor_soa > 0) ? tor_soa : 1;
    const real ft0 = ft[ta * i];
    const real ft1 = ft[ta * i + tb];
    const real ft2 = ft[ta * i + 2 * tb];

#if defined(FUSED_VDW_COULOMB)
    if ( nb_soa > 0 ) {
        /* one array per component, see GPU_NB_F_SOA in gpu_nonbonded.cu */
""", 1),
("f_tor[i][0];", "ft0;", 3),
("f_tor[i][1];", "ft1;", 3),
("f_tor[i][2];", "ft2;", 3),
("""          (gpu_f_vdw_clmb_soa > 0) ? system->N : 0
#else
          0
#endif
""",
"""          (gpu_f_vdw_clmb_soa > 0) ? system->N : 0
#else
          0
#endif
          , GPU_BONDED_F_STRIDE( control, system )
""", 1),
])
print("soa.py: ok")
