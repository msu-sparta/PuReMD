#include "hip/hip_runtime.h"
/*----------------------------------------------------------------------
  PuReMD - Purdue ReaxFF Molecular Dynamics Program

  Copyright (2010) Purdue University
  Hasan Metin Aktulga, haktulga@cs.purdue.edu
  Joseph Fogarty, jcfogart@mail.usf.edu
  Sagar Pandit, pandit@usf.edu
  Ananth Y Grama, ayg@cs.purdue.edu

  This program is free software; you can redistribute it and/or
  modify it under the terms of the GNU General Public License as
  published by the Free Software Foundation; either version 2 of 
  the License, or (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  
  See the GNU General Public License for more details:
  <http://www.gnu.org/licenses/>.
  ----------------------------------------------------------------------*/

#include "gpu_nonbonded.h"

#include "gpu_helpers.h"
#include "gpu_list.h"
#if !defined(GPU_ATOMIC_EV)
  #include "gpu_reduction.h"
#endif
#include "gpu_utils.h"

#include "../index_utils.h"
#include "../vector.h"
#include "../smooth.h"

#include <hipcub/warp/warp_reduce.hpp>

#include <math.h>
#include <stdlib.h>


/* half list of nonbonded pairs (see k_build_vdw_cand), control keyword vdw_cand */
static int *d_vdw_cand = NULL, *d_vdw_cand_end = NULL;
static size_t vdw_cand_size = 0, vdw_cand_end_size = 0;
/* (1 / gamma_w)^p_vdW1 for each pair of atom types */
static real *d_vdw_powgi = NULL;
/* compact atom record of the nonbonded kernel (step 48) */
typedef struct
{
    double x[3];
    double q;
    int type;
    int orig_id;
} vdw_atom;
/* shared with the charge matrix build in gpu_forces.cu (step 49) */
vdw_atom *d_vdw_pack = NULL;
size_t vdw_pack_size = 0;
/* incremented by gpu_forces.cu each time it packed positions, types and ids */
int gpu_vdw_pack_gen = 0;
static int vdw_pack_gen_seen = 0;
/* Layout of the force accumulator of the nonbonded stream (f_vdw_clmb).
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
/* same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026) */
#ifndef GPU_NB_F_SOA
  #define GPU_NB_F_SOA (1)
#endif
int gpu_f_vdw_clmb_soa = 0;
/* step 51: pairs within the cutoff plus the bond candidate skin */
extern int gpu_bond_cand_gen;
extern real gpu_bond_cand_tight_skin;
static int *d_vdw_tight = NULL, *d_vdw_tight_end = NULL;
static size_t vdw_tight_size = 0, vdw_tight_end_size = 0;
static int vdw_tight_gen_seen = -1;
/* memfix: far list capacity of the native atom rows (gpu_forces.cu) */
extern int gpu_far_local_cap;
static int Far_Local_Cap_NB( reax_list const * const far )
{
    return (gpu_far_local_cap > 0 && gpu_far_local_cap <= far->max_intrs)
        ? gpu_far_local_cap : far->max_intrs;
}
/* step 58: per pair-of-types constants of the nonbonded kernel, so that the
 * pair loop needs no divisions by parameters */
typedef struct
{
    double ha;     /* 0.5 * alpha */
    double hb;     /* 0.5 * alpha / r_vdW */
    double dar;    /* D * alpha / r_vdW */
    double D;
    double gam;    /* gamma term of the shielded Coulomb potential */
    double ecore;
    double acore;
    double acr;    /* acore / rcore */
    double powgi;  /* (1 / gamma_w)^p_vdW1 */
    double pad;
} vdw_pp;
static vdw_pp *d_vdw_pp = NULL;
#define VDWF_MAX_WARPS (8)


GPU_GLOBAL void k_compute_polarization_energy( reax_atom const * const my_atoms, 
        single_body_parameters const * const sbp, int n, real * const e_pol_g, real scale )
{
    int i, type_i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    type_i = my_atoms[i].type;

#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_pol_g, (double) (scale * KCALpMOL_to_EV * (sbp[type_i].chi
                    * my_atoms[i].q + (sbp[type_i].eta / 2.0) * SQR(my_atoms[i].q))) );
#else
    e_pol_g[i] = scale * KCALpMOL_to_EV * (sbp[type_i].chi * my_atoms[i].q
            + (sbp[type_i].eta / 2.0) * SQR(my_atoms[i].q));
#endif
}


/* Compute energies and forces due to van der Waals and Coulomb interactions
 * where the far neighbors list is in full format
 *
 * This implementation assigns one thread per atom */
GPU_GLOBAL void k_vdW_coulomb_energy_full( reax_atom const * const my_atoms,
        two_body_parameters const * const tbp, real const * const gp_l, int vdw_type,
        real cutoff, double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g )
{
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, dfn13, CEvd, CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_ele_, e_vdW_, e_core, de_core, e_clb, de_clb;
    rvec temp, f_i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = start_i; pj < end_i; ++pj ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef[7] * r_ij
                + tap_coef[6];
            tap = tap * r_ij + tap_coef[5];
            tap = tap * r_ij + tap_coef[4];
            tap = tap * r_ij + tap_coef[3];
            tap = tap * r_ij + tap_coef[2];
            tap = tap * r_ij + tap_coef[1];
            tap = tap * r_ij + tap_coef[0];

            dtap = dtap_coef[6] * r_ij
                + dtap_coef[5];
            dtap = dtap * r_ij + dtap_coef[4];
            dtap = dtap * r_ij + dtap_coef[3];
            dtap = dtap * r_ij + dtap_coef[2];
            dtap = dtap * r_ij + dtap_coef[1];
            dtap = dtap * r_ij + dtap_coef[0];

            /* vdWaals Calculations */
            if ( vdw_type == 1 || vdw_type == 3 ) {
                /* shielding */
                powr_vdW1 = POW( r_ij, p_vdW1 );
                powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

                fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                dfn13 = POW( r_ij, p_vdW1 - 1.0 )
                    * POW( powr_vdW1 + powgi_vdW1, p_vdW1i - 1.0 );
                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;
            }
            /* no shielding */
            else {
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);
            }

            /* calculate inner core repulsion */
            if ( vdw_type == 2 || vdw_type == 3 ) {
                e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
                e_vdW_ += self_coef * (e_core * tap);

                de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;
            } else {
                e_core = 0.0;
                de_core = 0.0;
            }

            CEvd = self_coef * ( (de_base + de_core) * tap
                    + (e_base + e_core) * dtap );

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (my_atoms[i].q * my_atoms[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (my_atoms[i].q * my_atoms[j].q)
                    * (r_ij * r_ij) / POW( dr3gamij_1, 4.0 / 3.0 );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            rvec_Scale( temp, -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }
    }

    atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
    atomicAdd( (double *) e_ele_g, (double) e_ele_ );
#else
    e_vdW_g[i] = e_vdW_;
    e_ele_g[i] = e_ele_;
#endif
}


/* Compute virial terms, energies, and forces due to van der Waals and Coulomb interactions
 * where the far neighbors list is in full format
 *
 * This implementation assigns one thread per atom */
GPU_GLOBAL void k_vdW_coulomb_energy_virial_full( reax_atom const * const my_atoms,
        two_body_parameters const * const tbp, real const * const gp_l, int vdw_type,
        real cutoff, double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g, rvec * const ext_press_g )
{
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, dfn13, CEvd, CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_ele_, e_vdW_, e_core, de_core, e_clb, de_clb;
    rvec temp, f_i, ext_press_;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );
    rvec_MakeZero( ext_press_ );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = start_i; pj < end_i; ++pj ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef[7] * r_ij
                + tap_coef[6];
            tap = tap * r_ij + tap_coef[5];
            tap = tap * r_ij + tap_coef[4];
            tap = tap * r_ij + tap_coef[3];
            tap = tap * r_ij + tap_coef[2];
            tap = tap * r_ij + tap_coef[1];
            tap = tap * r_ij + tap_coef[0];

            dtap = dtap_coef[6] * r_ij
                + dtap_coef[5];
            dtap = dtap * r_ij + dtap_coef[4];
            dtap = dtap * r_ij + dtap_coef[3];
            dtap = dtap * r_ij + dtap_coef[2];
            dtap = dtap * r_ij + dtap_coef[1];
            dtap = dtap * r_ij + dtap_coef[0];

            /* vdWaals Calculations */
            if ( vdw_type == 1 || vdw_type == 3 ) {
                /* shielding */
                powr_vdW1 = POW( r_ij, p_vdW1 );
                powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

                fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                dfn13 = POW( r_ij, p_vdW1 - 1.0 )
                    * POW( powr_vdW1 + powgi_vdW1, p_vdW1i - 1.0 );
                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;
            }
            /* no shielding */
            else {
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);
            }

            /* calculate inner core repulsion */
            if ( vdw_type == 2 || vdw_type == 3 ) {
                e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
                e_vdW_ += self_coef * (e_core * tap);

                de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;
            } else {
                e_core = 0.0;
                de_core = 0.0;
            }

            CEvd = self_coef * ( (de_base + de_core) * tap
                    + (e_base + e_core) * dtap );

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (my_atoms[i].q * my_atoms[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (my_atoms[i].q * my_atoms[j].q)
                    * (r_ij * r_ij) / POW( dr3gamij_1, 4.0 / 3.0 );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            /* for pressure coupling, terms not related to bond order 
               derivatives are added directly into pressure vector/tensor */
            rvec_Scale( temp,
                    -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );

            rvec_iMultiply( temp,
                    far_nbr_list.far_nbr_list.rel_box[pj], temp );
            rvec_Add( ext_press_, temp );
        }
    }

    atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
    atomicAdd( (double *) e_ele_g, (double) e_ele_ );
    atomic_rvecAdd( *ext_press_g, ext_press_ );
#else
    e_vdW_g[i] = e_vdW_;
    e_ele_g[i] = e_ele_;
    rvec_Copy( ext_press_g[j], ext_press_ );
#endif
}


/* Compute energies and forces due to van der Waals and Coulomb interactions
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_vdW_coulomb_energy_full_opt( reax_atom const * const my_atoms, 
        two_body_parameters const * const tbp, real const * const gp_l, int vdw_type,
        real cutoff, double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, dfn13, CEvd, CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_vdW_, e_ele_, e_core, de_core, e_clb, de_clb;
    rvec temp, f_i;
    int thread_id, warp_id, lane_id;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize; 
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef[7] * r_ij
                + tap_coef[6];
            tap = tap * r_ij + tap_coef[5];
            tap = tap * r_ij + tap_coef[4];
            tap = tap * r_ij + tap_coef[3];
            tap = tap * r_ij + tap_coef[2];
            tap = tap * r_ij + tap_coef[1];
            tap = tap * r_ij + tap_coef[0];

            dtap = dtap_coef[6] * r_ij
                + dtap_coef[5];
            dtap = dtap * r_ij + dtap_coef[4];
            dtap = dtap * r_ij + dtap_coef[3];
            dtap = dtap * r_ij + dtap_coef[2];
            dtap = dtap * r_ij + dtap_coef[1];
            dtap = dtap * r_ij + dtap_coef[0];

            /* vdWaals Calculations */
            if ( vdw_type == 1 || vdw_type == 3 ) {
                /* shielding */
                powr_vdW1 = POW( r_ij, p_vdW1 );
                powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

                fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                /* exp1 = exp2^2 */
                exp1 = exp2 * exp2;
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                /* r^(p-1) = r^p / r and (..)^(1/p-1) = fn13 / (..) */
                dfn13 = (powr_vdW1 / r_ij) * (fn13 / (powr_vdW1 + powgi_vdW1));
                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;
            }
            /* no shielding */
            else {
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                exp1 = exp2 * exp2;
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);
            }

            /* calculate inner core repulsion */
            if ( vdw_type == 2 || vdw_type == 3 ) {
                e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
                e_vdW_ += self_coef * (e_core * tap);

                de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;
            } else {
                e_core = 0.0;
                de_core = 0.0;
            }

            CEvd = self_coef * ( (de_base + de_core) * tap
                    + (e_base + e_core) * dtap );

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (my_atoms[i].q * my_atoms[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (my_atoms[i].q * my_atoms[j].q)
                    /* dr3gamij_3 = dr3gamij_1^(-1/3), so dr3gamij_1^(-4/3) = dr3gamij_3^4 */
                    * (r_ij * r_ij) * SQR( SQR( dr3gamij_3 ) );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            rvec_Scale( temp, -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        pj += warpSize;
    }

    e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
    e_ele_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_ele_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
        atomicAdd( (double *) e_ele_g, (double) e_ele_ );
#else
        e_vdW_g[i] = e_vdW_;
        e_ele_g[i] = e_ele_;
#endif
    }
}


/* Collect, for each native atom i, the far neighbor list positions of the
 * pairs with orig_i < orig_j (the pairs the nonbonded kernel computes).
 * The positions are stored compactly from Start_Index(i); the list stays
 * valid until the far neighbor list is rebuilt. One warp per atom. */
GPU_GLOBAL void k_build_vdw_cand( reax_atom const * const my_atoms,
        reax_list far_nbr_list, int n, int * const cand, int * const cand_end )
{
    int i, pj, start_i, end_i, orig_i, base, cnt, keep;
    lane_mask_t mask;
    int thread_id, warp_id, lane_id;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize;
    i = warp_id;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;
    cnt = 0;

    for ( base = start_i; base < end_i; base += warpSize ) {
        pj = base + lane_id;
        keep = 0;
        if ( pj < end_i ) {
            keep = (orig_i < my_atoms[far_nbr_list.far_nbr_list.nbr[pj]].orig_id) ? 1 : 0;
        }
        mask = __ballot_sync( FULL_LANE_MASK, keep );
        if ( keep ) {
            cand[start_i + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = pj;
        }
        cnt += LANE_POPC( mask );
    }

    if ( lane_id == 0 ) {
        cand_end[i] = start_i + cnt;
    }
}


/* pow, exp and cbrt of the nonbonded kernel: single precision when sp is set
 * (the arguments, the results and all sums stay in double precision) */
#define VDW_POW(x, y) ((sp) ? (real) powf( (float) (x), (float) (y) ) : POW( (x), (y) ))
#define VDW_EXP(x) ((sp) ? (real) expf( (float) (x) ) : EXP( (x) ))
#define VDW_RCBRT(x) ((sp) ? (real) rcbrtf( (float) (x) ) : RCBRT( (x) ))


/* Copy what the nonbonded kernel needs of each atom (natives and ghosts)
 * into a compact record */
GPU_GLOBAL void k_vdw_pack_atoms( reax_atom const * const my_atoms,
        vdw_atom * const pk, int N )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    pk[i].x[0] = my_atoms[i].x[0];
    pk[i].x[1] = my_atoms[i].x[1];
    pk[i].x[2] = my_atoms[i].x[2];
    pk[i].q = my_atoms[i].q;
    pk[i].type = my_atoms[i].type;
    pk[i].orig_id = my_atoms[i].orig_id;
}


/* Refresh the charges in the compact records */
GPU_GLOBAL void k_vdw_pack_q( reax_atom const * const my_atoms,
        vdw_atom * const pk, int N )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    pk[i].q = my_atoms[i].q;
}


/* Replace the far neighbor list positions in the candidate list
 * by the atom indices they point to */
GPU_GLOBAL void k_vdw_cand_to_j( reax_list far_nbr_list, int n,
        int * const cand, int const * const cand_end )
{
    int c;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / warpSize;

    if ( i >= n ) {
        return;
    }

    for ( c = Start_Index( i, &far_nbr_list ) + (thread_id % warpSize);
            c < cand_end[i]; c += warpSize ) {
        cand[c] = far_nbr_list.far_nbr_list.nbr[cand[c]];
    }
}


/* Keep, of the half list of pairs of atom i (atom indices), the pairs within
 * sqrt(cut2) = cutoff plus the bond candidate skin. Called whenever the bond
 * candidates are collected again, that is before an atom has moved more than
 * half that skin, so no pair inside the cutoff is missed. One warp per atom. */
GPU_GLOBAL void k_build_vdw_tight( vdw_atom const * const pk, reax_list far_nbr_list,
        int n, int const * const cand, int const * const cand_end,
        int * const tight, int * const tight_end, real cut2 )
{
    int j, c, base, cnt, keep;
    lane_mask_t mask;
    real dx, dy, dz;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / warpSize;

    if ( i >= n ) {
        return;
    }

    const int lane_id = thread_id % warpSize;
    const int start_i = Start_Index( i, &far_nbr_list );
    const int end_i = cand_end[i];
    const real xi = pk[i].x[0];
    const real yi = pk[i].x[1];
    const real zi = pk[i].x[2];
    cnt = 0;

    for ( base = start_i; base < end_i; base += warpSize ) {
        c = base + lane_id;
        keep = 0;
        j = 0;
        if ( c < end_i ) {
            j = cand[c];
            dx = pk[j].x[0] - xi;
            dy = pk[j].x[1] - yi;
            dz = pk[j].x[2] - zi;
            keep = (dx * dx + dy * dy + dz * dz <= cut2) ? 1 : 0;
        }
        mask = __ballot_sync( FULL_LANE_MASK, keep );
        if ( keep ) {
            tight[start_i + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = j;
        }
        cnt += LANE_POPC( mask );
    }

    if ( lane_id == 0 ) {
        tight_end[i] = start_i + cnt;
    }
}


/* Compute energies and forces due to van der Waals and Coulomb interactions
 * from the half list of candidate pairs (orig_i < orig_j) built by
 * k_build_vdw_cand, one warp of threads per atom. The atom data come from the
 * compact records of k_vdw_pack_atoms, the candidate list holds atom indices,
 * and the energy sums are only formed when upd is set. With sp set the pair
 * math runs in single precision (nonb_single); otherwise pow( x, y ) is
 * evaluated as exp( y * log( x ) ) (step 53) */
GPU_GLOBAL void k_vdW_coulomb_energy_pack_opt( vdw_atom const * const pk, 
        two_body_parameters const * const tbp, real const * const gp_l, int vdw_type,
        real cutoff, double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g,
        int const * const cand, int const * const cand_end,
        real const * const powgi_tab, int sp, int upd )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj, c;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, dfn13, CEvd, CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_vdW_, e_ele_, e_core, de_core, e_clb, de_clb;
    rvec temp, f_i, x_i, dv;
    int thread_id, warp_id, lane_id;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize; 
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = cand_end[i];
    orig_i = pk[i].orig_id;
    const int type_i = pk[i].type;
    const real q_i = pk[i].q;
    x_i[0] = pk[i].x[0];
    x_i[1] = pk[i].x[1];
    x_i[2] = pk[i].x[2];

    c = start_i + lane_id;
    while ( c < end_i ) {
        /* the candidate list holds the atom index (k_vdw_cand_to_j) */
        j = cand[c];
        orig_j = pk[j].orig_id;
        /* distance and displacement from the positions */
        dv[0] = pk[j].x[0] - x_i[0];
        dv[1] = pk[j].x[1] - x_i[1];
        dv[2] = pk[j].x[2] - x_i[2];
        r_ij = norm3d( dv[0], dv[1], dv[2] );

        if ( r_ij <= cutoff ) {
            tbp_ij = index_tbp(type_i, pk[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef[7] * r_ij
                + tap_coef[6];
            tap = tap * r_ij + tap_coef[5];
            tap = tap * r_ij + tap_coef[4];
            tap = tap * r_ij + tap_coef[3];
            tap = tap * r_ij + tap_coef[2];
            tap = tap * r_ij + tap_coef[1];
            tap = tap * r_ij + tap_coef[0];

            dtap = dtap_coef[6] * r_ij
                + dtap_coef[5];
            dtap = dtap * r_ij + dtap_coef[4];
            dtap = dtap * r_ij + dtap_coef[3];
            dtap = dtap * r_ij + dtap_coef[2];
            dtap = dtap * r_ij + dtap_coef[1];
            dtap = dtap * r_ij + dtap_coef[0];

            /* vdWaals Calculations */
            if ( vdw_type == 1 || vdw_type == 3 ) {
                /* shielding */
                powr_vdW1 = (!sp) ? exp( p_vdW1 * log( r_ij ) ) : VDW_POW( r_ij, p_vdW1 );
                /* (1 / gamma_w)^p_vdW1 depends on the pair of atom types only */
                powgi_vdW1 = powgi_tab[tbp_ij];

                fn13 = (!sp) ? exp( p_vdW1i * log( powr_vdW1 + powgi_vdW1 ) )
                    : VDW_POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
                exp2 = VDW_EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                /* exp1 = exp2^2 */
                exp1 = exp2 * exp2;
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                /* r^(p-1) = r^p / r and (..)^(1/p-1) = fn13 / (..) */
                dfn13 = (powr_vdW1 / r_ij) * (fn13 / (powr_vdW1 + powgi_vdW1));
                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;
            }
            /* no shielding */
            else {
                exp2 = VDW_EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                exp1 = exp2 * exp2;
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);
            }

            /* calculate inner core repulsion */
            if ( vdw_type == 2 || vdw_type == 3 ) {
                e_core = tbp[tbp_ij].ecore * VDW_EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
                e_vdW_ += self_coef * (e_core * tap);

                de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;
            } else {
                e_core = 0.0;
                de_core = 0.0;
            }

            CEvd = self_coef * ( (de_base + de_core) * tap
                    + (e_base + e_core) * dtap );

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = VDW_RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (q_i * pk[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (q_i * pk[j].q)
                    /* dr3gamij_3 = dr3gamij_1^(-1/3), so dr3gamij_1^(-4/3) = dr3gamij_3^4 */
                    * (r_ij * r_ij) * SQR( SQR( dr3gamij_3 ) );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            rvec_Scale( temp, -(CEvd + CEclmb) / r_ij, dv );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        c += warpSize;
    }

    if ( upd ) {
        e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
        e_ele_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_ele_);
    }
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        if ( upd ) {
            atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
            atomicAdd( (double *) e_ele_g, (double) e_ele_ );
        }
#else
        if ( upd ) {
            e_vdW_g[i] = e_vdW_;
            e_ele_g[i] = e_ele_;
        }
#endif
    }
}


/* step 58: k_vdW_coulomb_energy_pack_opt (double precision, pow through log)
 * with (1) the pair constants from the vdw_pp table, one reciprocal of r and
 * one of the shielding sum instead of seven divisions, and (2) warp compaction:
 * the lanes first test their candidates against the cutoff, the pairs inside
 * are queued in shared memory and evaluated one warp at a time, so lanes are not
 * left idle on candidates of the skin, and (3) at most 80 registers per thread
 * (launch bounds 256 threads, 3 blocks per SM) for higher occupancy.
 * Block size at most WARP_SIZE * VDWF_MAX_WARPS. */
__device__ __forceinline__ static void vdwf_pair( vdw_atom const * const pk, vdw_pp const * const pp,
        int j, real r_ij, rvec x_i, real q_i, int orig_i, int type_i, int num_atom_types,
        int vdw_type, real p_vdW1, real p_vdW1i,
        double const * const tap_coef, double const * const dtap_coef,
        rvec * const f, int f_soa, rvec f_i, real * e_vdW_, real * e_ele_ )
{
    rvec dv, temp;
    real tap, dtap, inv_r, self_coef, exp1, exp2, e_base, de_base, e_core, de_core;
    real CEvd, CEclmb, d1, d3, qq, e_clb, de_clb;

    dv[0] = pk[j].x[0] - x_i[0];
    dv[1] = pk[j].x[1] - x_i[1];
    dv[2] = pk[j].x[2] - x_i[2];
    vdw_pp const P = pp[index_tbp(type_i, pk[j].type, num_atom_types)];
    self_coef = (orig_i == pk[j].orig_id) ? 0.5 : 1.0;
    inv_r = 1.0 / r_ij;

    tap = tap_coef[7] * r_ij + tap_coef[6];
    tap = tap * r_ij + tap_coef[5];
    tap = tap * r_ij + tap_coef[4];
    tap = tap * r_ij + tap_coef[3];
    tap = tap * r_ij + tap_coef[2];
    tap = tap * r_ij + tap_coef[1];
    tap = tap * r_ij + tap_coef[0];

    dtap = dtap_coef[6] * r_ij + dtap_coef[5];
    dtap = dtap * r_ij + dtap_coef[4];
    dtap = dtap * r_ij + dtap_coef[3];
    dtap = dtap * r_ij + dtap_coef[2];
    dtap = dtap * r_ij + dtap_coef[1];
    dtap = dtap * r_ij + dtap_coef[0];

    if ( vdw_type == 1 || vdw_type == 3 ) {
        const real powr = exp( p_vdW1 * log( r_ij ) );
        const real sum = powr + P.powgi;
        const real fn13 = exp( p_vdW1i * log( sum ) );
        exp2 = exp( P.ha - P.hb * fn13 );
        exp1 = exp2 * exp2;
        e_base = P.D * (exp1 - 2.0 * exp2);
        de_base = P.dar * (exp2 - exp1) * ((powr * inv_r) * (fn13 / sum));
    } else {
        exp2 = exp( P.ha - P.hb * r_ij );
        exp1 = exp2 * exp2;
        e_base = P.D * (exp1 - 2.0 * exp2);
        de_base = P.dar * (exp2 - exp1);
    }

    if ( vdw_type == 2 || vdw_type == 3 ) {
        e_core = P.ecore * exp( P.acore - P.acr * r_ij );
        de_core = -P.acr * e_core;
    } else {
        e_core = 0.0;
        de_core = 0.0;
    }

    *e_vdW_ += self_coef * ((e_base + e_core) * tap);
    CEvd = self_coef * ( (de_base + de_core) * tap + (e_base + e_core) * dtap );

    d1 = r_ij * r_ij * r_ij + P.gam;
    d3 = rcbrt( d1 );
    qq = C_ELE * (q_i * pk[j].q);
    e_clb = qq * d3;
    *e_ele_ += self_coef * (e_clb * tap);
    de_clb = -qq * (r_ij * r_ij) * SQR( SQR( d3 ) );
    CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

    rvec_Scale( temp, -(CEvd + CEclmb) * inv_r, dv );
    rvec_Add( f_i, temp );
    if ( f_soa > 0 ) {
        /* one array per component, see GPU_NB_F_SOA */
        real * const fs = (real *) f;

        atomicAdd( &fs[j], -temp[0] );
        atomicAdd( &fs[f_soa + j], -temp[1] );
        atomicAdd( &fs[2 * f_soa + j], -temp[2] );
    } else {
        rvec_Scale( temp, -1.0, temp );
        atomic_rvecAdd( f[j], temp );
    }
}


#ifndef LB_NB
#define LB_NB (3)
#endif
GPU_GLOBAL void __launch_bounds__(256, LB_NB) k_vdW_coulomb_energy_pack_fast( vdw_atom const * const pk,
        vdw_pp const * const pp, real const * const gp_l, int vdw_type,
        real cutoff, double const * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types,
        real * const e_vdW_g, real * const e_ele_g,
        int const * const cand, int const * const cand_end, int upd, int f_soa )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    __shared__ int q_j[VDWF_MAX_WARPS][2 * WARP_SIZE];
    __shared__ double q_r[VDWF_MAX_WARPS][2 * WARP_SIZE];
    int i, c, base, start_i, end_i, orig_i, qn, pos;
    lane_mask_t m;
    real e_vdW_, e_ele_;
    rvec f_i, x_i;
    int thread_id, warp_id, lane_id, wb;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize;
    wb = threadIdx.x / warpSize;
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = cand_end[i];
    orig_i = pk[i].orig_id;
    const int type_i = pk[i].type;
    const real q_i = pk[i].q;
    x_i[0] = pk[i].x[0];
    x_i[1] = pk[i].x[1];
    x_i[2] = pk[i].x[2];
    qn = 0;

    for ( base = start_i; base < end_i; base += warpSize ) {
        int ok = 0, j = 0;
        real r_ij = 0.0;

        c = base + lane_id;
        if ( c < end_i ) {
            j = cand[c];
            r_ij = norm3d( pk[j].x[0] - x_i[0], pk[j].x[1] - x_i[1], pk[j].x[2] - x_i[2] );
            ok = (r_ij <= cutoff) ? 1 : 0;
        }

        m = __ballot_sync( FULL_LANE_MASK, ok );
        pos = qn + LANE_POPC( m & LANE_LT_MASK( lane_id ) );
        if ( ok ) {
            q_j[wb][pos] = j;
            q_r[wb][pos] = r_ij;
        }
        qn += LANE_POPC( m );
        __syncwarp( );

        if ( qn >= WARP_SIZE ) {
            vdwf_pair( pk, pp, q_j[wb][lane_id], q_r[wb][lane_id], x_i, q_i, orig_i, type_i,
                    num_atom_types, vdw_type, p_vdW1, p_vdW1i, tap_coef, dtap_coef,
                    f, f_soa, f_i, &e_vdW_, &e_ele_ );
            __syncwarp( );
            if ( lane_id < qn - WARP_SIZE ) {
                q_j[wb][lane_id] = q_j[wb][WARP_SIZE + lane_id];
                q_r[wb][lane_id] = q_r[wb][WARP_SIZE + lane_id];
            }
            qn -= WARP_SIZE;
            __syncwarp( );
        }
    }

    if ( lane_id < qn ) {
        vdwf_pair( pk, pp, q_j[wb][lane_id], q_r[wb][lane_id], x_i, q_i, orig_i, type_i,
                num_atom_types, vdw_type, p_vdW1, p_vdW1i, tap_coef, dtap_coef,
                f, f_soa, f_i, &e_vdW_, &e_ele_ );
    }

    if ( upd ) {
        e_vdW_ = hipcub::WarpReduce<double>(temp_storage[wb]).Sum(e_vdW_);
        e_ele_ = hipcub::WarpReduce<double>(temp_storage[wb]).Sum(e_ele_);
    }
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[wb]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[wb]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[wb]).Sum(f_i[2]);

    if ( lane_id == 0 ) {
        if ( f_soa > 0 ) {
            real * const fs = (real *) f;

            atomicAdd( &fs[i], f_i[0] );
            atomicAdd( &fs[f_soa + i], f_i[1] );
            atomicAdd( &fs[2 * f_soa + i], f_i[2] );
        } else {
            atomic_rvecAdd( f[i], f_i );
        }
#if defined(GPU_ATOMIC_EV)
        if ( upd ) {
            atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
            atomicAdd( (double *) e_ele_g, (double) e_ele_ );
        }
#else
        if ( upd ) {
            e_vdW_g[i] = e_vdW_;
            e_ele_g[i] = e_ele_;
        }
#endif
    }
}


/* Compute energies and forces due to type 1 van der Waals
 * interactions (shielding, no inner core repulsion) 
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_vdW_energy_type1_full_opt( reax_atom const * const my_atoms, 
        two_body_parameters const * const tbp, real const * const gp_l,
        real cutoff, double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, tap_coef_[TAPER_COEF_SIZE], dtap_coef_[DTAPER_COEF_SIZE], dfn13, CEvd;
    real e_vdW_;
    rvec temp, f_i;
    int warp_id, lane_id;

    warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
        tap_coef_[pj] = tap_coef[pj];
    }

    for ( pj = 0; pj < DTAPER_COEF_SIZE; ++pj ) {
        dtap_coef_[pj] = dtap_coef[pj];
    }

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef_[7] * r_ij + tap_coef_[6];
            tap = tap * r_ij + tap_coef_[5];
            tap = tap * r_ij + tap_coef_[4];
            tap = tap * r_ij + tap_coef_[3];
            tap = tap * r_ij + tap_coef_[2];
            tap = tap * r_ij + tap_coef_[1];
            tap = tap * r_ij + tap_coef_[0];

            dtap = dtap_coef_[6] * r_ij + dtap_coef_[5];
            dtap = dtap * r_ij + dtap_coef_[4];
            dtap = dtap * r_ij + dtap_coef_[3];
            dtap = dtap * r_ij + dtap_coef_[2];
            dtap = dtap * r_ij + dtap_coef_[1];
            dtap = dtap * r_ij + dtap_coef_[0];

            /* vdWaals Calculations */
            /* shielding */
            powr_vdW1 = POW( r_ij, p_vdW1 );
            powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

            fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
            exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
            exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
            e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

            e_vdW_ += self_coef * (e_base * tap);

            dfn13 = POW( r_ij, p_vdW1 - 1.0 )
                * POW( powr_vdW1 + powgi_vdW1, p_vdW1i - 1.0 );
            de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;

            CEvd = self_coef * (de_base * tap + e_base * dtap);

            rvec_Scale( temp, -CEvd / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        pj += warpSize;
    }

    e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
#else
        e_vdW_g[i] = e_vdW_;
#endif
    }
}


/* Compute energies and forces due to type 2 van der Waals
 * interactions (no shielding, inner core repulsion) 
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_vdW_energy_type2_full_opt( reax_atom const * const my_atoms, 
        two_body_parameters const * const tbp, real cutoff,
        double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real r_ij, exp1, exp2, e_base, de_base;
    real tap, dtap, tap_coef_[TAPER_COEF_SIZE], dtap_coef_[DTAPER_COEF_SIZE], CEvd;
    real e_vdW_, e_core, de_core;
    rvec temp, f_i;
    int warp_id, lane_id;

    warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    i = warp_id;
    e_vdW_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
        tap_coef_[pj] = tap_coef[pj];
    }

    for ( pj = 0; pj < DTAPER_COEF_SIZE; ++pj ) {
        dtap_coef_[pj] = dtap_coef[pj];
    }

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j )
        {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef_[7] * r_ij + tap_coef_[6];
            tap = tap * r_ij + tap_coef_[5];
            tap = tap * r_ij + tap_coef_[4];
            tap = tap * r_ij + tap_coef_[3];
            tap = tap * r_ij + tap_coef_[2];
            tap = tap * r_ij + tap_coef_[1];
            tap = tap * r_ij + tap_coef_[0];

            dtap = dtap_coef_[6] * r_ij + dtap_coef_[5];
            dtap = dtap * r_ij + dtap_coef_[4];
            dtap = dtap * r_ij + dtap_coef_[3];
            dtap = dtap * r_ij + dtap_coef_[2];
            dtap = dtap * r_ij + dtap_coef_[1];
            dtap = dtap * r_ij + dtap_coef_[0];

            /* vdWaals Calculations */
            /* no shielding */
            exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
            exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
            e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

            e_vdW_ += self_coef * (e_base * tap);

            de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);

            /* calculate inner core repulsion */
            e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
            e_vdW_ += self_coef * (e_core * tap);

            de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;

            CEvd = self_coef * ((de_base + de_core) * tap
                    + (e_base + e_core) * dtap);

            rvec_Scale( temp, -CEvd / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        pj += warpSize;
    }

    e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
#else
        e_vdW_g[i] = e_vdW_;
#endif
    }
}


/* Compute energies and forces due to type 3 van der Waals
 * interactions (shielding, inner core repulsion) 
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_vdW_energy_type3_full_opt( reax_atom const * const my_atoms, 
        two_body_parameters const * const tbp, real const * const gp_l, real cutoff,
        double * const tap_coef, double const * const dtap_coef, rvec * const f,
        reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, tap_coef_[TAPER_COEF_SIZE], dtap_coef_[DTAPER_COEF_SIZE], dfn13, CEvd;
    real e_vdW_, e_core, de_core;
    rvec temp, f_i;
    int warp_id, lane_id;

    warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
        tap_coef_[pj] = tap_coef[pj];
    }

    for ( pj = 0; pj < DTAPER_COEF_SIZE; ++pj ) {
        dtap_coef_[pj] = dtap_coef[pj];
    }

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef_[7] * r_ij + tap_coef_[6];
            tap = tap * r_ij + tap_coef_[5];
            tap = tap * r_ij + tap_coef_[4];
            tap = tap * r_ij + tap_coef_[3];
            tap = tap * r_ij + tap_coef_[2];
            tap = tap * r_ij + tap_coef_[1];
            tap = tap * r_ij + tap_coef_[0];

            dtap = dtap_coef_[6] * r_ij + dtap_coef_[5];
            dtap = dtap * r_ij + dtap_coef_[4];
            dtap = dtap * r_ij + dtap_coef_[3];
            dtap = dtap * r_ij + dtap_coef_[2];
            dtap = dtap * r_ij + dtap_coef_[1];
            dtap = dtap * r_ij + dtap_coef_[0];

            /* vdWaals Calculations */
            /* shielding */
            powr_vdW1 = POW( r_ij, p_vdW1 );
            powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

            fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
            exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
            exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
            e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

            e_vdW_ += self_coef * (e_base * tap);

            dfn13 = POW( r_ij, p_vdW1 - 1.0 )
                * POW( powr_vdW1 + powgi_vdW1, p_vdW1i - 1.0 );
            de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;

            /* calculate inner core repulsion */
            e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
            e_vdW_ += self_coef * (e_core * tap);

            de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;

            CEvd = self_coef * ((de_base + de_core) * tap
                    + (e_base + e_core) * dtap);

            rvec_Scale( temp, -CEvd / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        pj += warpSize;
    }

    e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
#else
        e_vdW_g[i] = e_vdW_;
#endif
    }
}


/* Compute energies and forces due to Coulomb interactions
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_coulomb_energy_full_opt( reax_atom const * const my_atoms, 
        two_body_parameters const * const tbp,
        real cutoff, double * const tap_coef, double const * const dtap_coef,
        rvec * const f, reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_ele_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real r_ij;
    real tap, dtap, tap_coef_[8], dtap_coef_[7], CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_ele_, e_clb, de_clb;
    rvec temp, f_i;
    int thread_id, warp_id, lane_id;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize; 
    i = warp_id;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    tap_coef_[0] = tap_coef[0];
    tap_coef_[1] = tap_coef[1];
    tap_coef_[2] = tap_coef[2];
    tap_coef_[3] = tap_coef[3];
    tap_coef_[4] = tap_coef[4];
    tap_coef_[5] = tap_coef[5];
    tap_coef_[6] = tap_coef[6];
    tap_coef_[7] = tap_coef[7];

    dtap_coef_[0] = dtap_coef[0];
    dtap_coef_[1] = dtap_coef[1];
    dtap_coef_[2] = dtap_coef[2];
    dtap_coef_[3] = dtap_coef[3];
    dtap_coef_[4] = dtap_coef[4];
    dtap_coef_[5] = dtap_coef[5];
    dtap_coef_[6] = dtap_coef[6];

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef_[7] * r_ij + tap_coef_[6];
            tap = tap * r_ij + tap_coef_[5];
            tap = tap * r_ij + tap_coef_[4];
            tap = tap * r_ij + tap_coef_[3];
            tap = tap * r_ij + tap_coef_[2];
            tap = tap * r_ij + tap_coef_[1];
            tap = tap * r_ij + tap_coef_[0];

            dtap = dtap_coef_[6] * r_ij + dtap_coef_[5];
            dtap = dtap * r_ij + dtap_coef_[4];
            dtap = dtap * r_ij + dtap_coef_[3];
            dtap = dtap * r_ij + dtap_coef_[2];
            dtap = dtap * r_ij + dtap_coef_[1];
            dtap = dtap * r_ij + dtap_coef_[0];

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (my_atoms[i].q * my_atoms[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (my_atoms[i].q * my_atoms[j].q)
                    * (r_ij * r_ij) / POW( dr3gamij_1, 4.0 / 3.0 );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            rvec_Scale( temp, -CEclmb / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );
        }

        pj += warpSize;
    }

    e_ele_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_ele_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_ele_g, (double) e_ele_ );
#else
        e_ele_g[i] = e_ele_;
#endif
    }
}


/* Compute virial terms, energies, and forces due to van der Waals and Coulomb interactions
 * where the far neighbors list is in full format
 *
 * This implementation assigns one warp of threads per atom */
GPU_GLOBAL void k_vdW_coulomb_energy_virial_full_opt( reax_atom const * const my_atoms,
        two_body_parameters const * const tbp, real const * const gp_l, int vdw_type,
        real cutoff, double * const tap_coef, double const * const dtap_coef,
        rvec * const f, reax_list far_nbr_list, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g, rvec * const ext_press_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj;
    int start_i, end_i, orig_i, orig_j, tbp_ij;
    real self_coef;
    real powr_vdW1, powgi_vdW1;
    real r_ij, fn13, exp1, exp2, e_base, de_base;
    real tap, dtap, dfn13, CEvd, CEclmb;
    real dr3gamij_1, dr3gamij_3;
    real e_vdW_, e_ele_, e_core, de_core, e_clb, de_clb;
    rvec temp, f_i, ext_press_;
    int thread_id, warp_id, lane_id;

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    warp_id = thread_id / warpSize;

    if ( warp_id >= n ) {
        return;
    }

    lane_id = thread_id % warpSize; 
    i = warp_id;
    const real p_vdW1 = gp_l[28];
    const real p_vdW1i = 1.0 / p_vdW1;
    e_vdW_ = 0.0;
    e_ele_ = 0.0;
    rvec_MakeZero( f_i );
    rvec_MakeZero( ext_press_ );

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    pj = start_i + lane_id;
    while ( pj < end_i ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            /* i == j: self-interaction from periodic image,
             * important for supporting small boxes! */
            self_coef = (orig_i == orig_j) ? 0.5 : 1.0;

            /* Calculate Taper and its derivative */
            tap = tap_coef[7] * r_ij
                + tap_coef[6];
            tap = tap * r_ij + tap_coef[5];
            tap = tap * r_ij + tap_coef[4];
            tap = tap * r_ij + tap_coef[3];
            tap = tap * r_ij + tap_coef[2];
            tap = tap * r_ij + tap_coef[1];
            tap = tap * r_ij + tap_coef[0];

            dtap = dtap_coef[6] * r_ij
                + dtap_coef[5];
            dtap = dtap * r_ij + dtap_coef[4];
            dtap = dtap * r_ij + dtap_coef[3];
            dtap = dtap * r_ij + dtap_coef[2];
            dtap = dtap * r_ij + dtap_coef[1];
            dtap = dtap * r_ij + dtap_coef[0];

            /* vdWaals Calculations */
            if ( vdw_type == 1 || vdw_type == 3 ) {
                /* shielding */
                powr_vdW1 = POW( r_ij, p_vdW1 );
                powgi_vdW1 = POW( 1.0 / tbp[tbp_ij].gamma_w, p_vdW1 );

                fn13 = POW( powr_vdW1 + powgi_vdW1, p_vdW1i );
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - fn13 / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                dfn13 = POW( r_ij, p_vdW1 - 1.0 )
                    * POW( powr_vdW1 + powgi_vdW1, p_vdW1i - 1.0 );
                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1) * dfn13;
            }
            /* no shielding */
            else {
                exp1 = EXP( tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                exp2 = EXP( 0.5 * tbp[tbp_ij].alpha * (1.0 - r_ij / tbp[tbp_ij].r_vdW) );
                e_base = tbp[tbp_ij].D * (exp1 - 2.0 * exp2);

                e_vdW_ += self_coef * (e_base * tap);

                de_base = (tbp[tbp_ij].D * tbp[tbp_ij].alpha / tbp[tbp_ij].r_vdW) * (exp2 - exp1);
            }

            /* calculate inner core repulsion */
            if ( vdw_type == 2 || vdw_type == 3 ) {
                e_core = tbp[tbp_ij].ecore * EXP( tbp[tbp_ij].acore * (1.0 - (r_ij / tbp[tbp_ij].rcore)) );
                e_vdW_ += self_coef * (e_core * tap);

                de_core = -(tbp[tbp_ij].acore / tbp[tbp_ij].rcore) * e_core;
            } else {
                e_core = 0.0;
                de_core = 0.0;
            }

            CEvd = self_coef * ( (de_base + de_core) * tap
                    + (e_base + e_core) * dtap );

            /* Coulomb Calculations */
            dr3gamij_1 = r_ij * r_ij * r_ij + tbp[tbp_ij].gamma;
            dr3gamij_3 = RCBRT( dr3gamij_1 );
            e_clb = C_ELE * (my_atoms[i].q * my_atoms[j].q) * dr3gamij_3;
            e_ele_ += self_coef * (e_clb * tap);

            de_clb = -C_ELE * (my_atoms[i].q * my_atoms[j].q)
                    * (r_ij * r_ij) / POW( dr3gamij_1, 4.0 / 3.0 );
            CEclmb = self_coef * (de_clb * tap + e_clb * dtap);

            /* for pressure coupling, terms not related to bond order 
               derivatives are added directly into pressure vector/tensor */
            rvec_Scale( temp,
                    -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
            rvec_Add( f_i, temp );
            rvec_Scale( temp, -1.0, temp );
            atomic_rvecAdd( f[j], temp );

            rvec_iMultiply( temp,
                    far_nbr_list.far_nbr_list.rel_box[pj], temp );
            rvec_Add( ext_press_, temp );
        }

        pj += warpSize;
    }

    e_vdW_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_vdW_);
    e_ele_ = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(e_ele_);
    f_i[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[0]);
    f_i[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[1]);
    f_i[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_i[2]);

    /* first thread within a warp writes warp-level sum to global memory */
    if ( lane_id == 0 ) {
        atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
        atomicAdd( (double *) e_ele_g, (double) e_ele_ );
        atomic_rvecAdd( *ext_press_g, ext_press_ );
#else
        e_vdW_g[i] = e_vdW_;
        e_ele_g[i] = e_ele_;
        rvec_Copy( ext_press_g[j], ext_press_ );
#endif
    }
}


/* one thread per atom implementation */
GPU_GLOBAL void k_vdW_coulomb_energy_tab_full( reax_atom const * const my_atoms, 
        real cutoff, int virial, rvec * const f, reax_list far_nbr_list, 
        LR_lookup_table * const t_LR, int n, int num_atom_types, 
        real * const e_vdW_g, real * const e_ele_g, rvec * const ext_press_g )
{
    int i, j, pj, r;
    int type_i, type_j;
    int start_i, end_i, orig_i, orig_j;
    real r_ij, self_coef, base, dif;
    real e_vdW_, e_ele_;
    real CEvd, CEclmb;
    rvec temp, f_i, ext_press_;
    LR_lookup_table *t;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    e_ele_ = 0.0;
    e_vdW_ = 0.0;
    rvec_MakeZero( f_i );
    rvec_MakeZero( ext_press_ );

    type_i = my_atoms[i].type;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    orig_i = my_atoms[i].orig_id;

    for ( pj = start_i; pj < end_i; ++pj ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];
        orig_j = my_atoms[j].orig_id;

        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff && orig_i < orig_j ) {
            type_j = my_atoms[j].type;
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            self_coef = (i == j) ? 0.5 : 1.0;
            t = &t_LR[ index_lr(min(type_i, type_j), max(type_i, type_j), num_atom_types) ];

            /* Cubic Spline Interpolation */
            r = (int) (r_ij * t->inv_dx);
            if ( r == 0 ) {
                ++r;
            }
            base = (real) (r + 1) * t->dx;
            dif = r_ij - base;

            e_vdW_ += self_coef * (((t->vdW[r].d * dif + t->vdW[r].c) * dif + t->vdW[r].b)
                * dif + t->vdW[r].a);

            e_ele_ += (((t->ele[r].d * dif + t->ele[r].c) * dif + t->ele[r].b)
                * dif + t->ele[r].a) * self_coef * my_atoms[i].q * my_atoms[j].q;

            CEvd = (((t->CEvd[r].d * dif + t->CEvd[r].c) * dif + t->CEvd[r].b)
                * dif + t->CEvd[r].a) * self_coef;

            CEclmb = (((t->CEclmb[r].d * dif + t->CEclmb[r].c) * dif + t->CEclmb[r].b)
                * dif + t->CEclmb[r].a) * self_coef * my_atoms[i].q * my_atoms[j].q;

            if ( virial == 0 ) {
                rvec_Scale( temp,
                        -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
                rvec_Add( f_i, temp );
                rvec_Scale( temp, -1.0, temp );
                atomic_rvecAdd( f[j], temp );
            }
            /* NPT, iNPT or sNPT */
            else {
                /* for pressure coupling, terms not related to bond order derivatives
                   are added directly into pressure vector/tensor */
                rvec_Scale( temp,
                        -(CEvd + CEclmb) / r_ij, far_nbr_list.far_nbr_list.dvec[pj] );
                rvec_Add( f_i, temp );
                rvec_Scale( temp, -1.0, temp );
                atomic_rvecAdd( f[j], temp );

                rvec_iMultiply( temp, far_nbr_list.far_nbr_list.rel_box[pj], temp );
                rvec_Add( ext_press_, temp );
            }
        }
    }

    atomic_rvecAdd( f[i], f_i );
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_vdW_g, (double) e_vdW_ );
    atomicAdd( (double *) e_ele_g, (double) e_ele_ );
    if ( virial == 1 ) {
        atomic_rvecAdd( *ext_press_g, ext_press_ );
    }
#else
    e_vdW_g[i] = e_vdW_;
    e_ele_g[i] = e_ele_;
    if ( virial == 1 ) {
        rvec_Copy( ext_press_g[j], ext_press_ );
    }
#endif
}


static void GPU_Compute_Polarization_Energy( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        simulation_data * const data )
{
#if defined(GPU_ATOMIC_EV)
    sHipMemsetAsync( &data->d_my_en[E_POL], 0, sizeof(real),
            control->gpu_streams[5], __FILE__, __LINE__ );
#else
    real *spad;

    sHipCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            sizeof(real) * system->n, __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[5];
#endif

    k_compute_polarization_energy <<< control->blocks_n, control->gpu_block_size,
                                  0, control->gpu_streams[5] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, system->n,
#if defined(GPU_ATOMIC_EV)
          &data->d_my_en[E_POL],
#else
          spad,
#endif
          /* smooth variants: the energy that the dynamics conserve (smooth.h) */
          (control->reaxff_smooth > 0) ? SMOOTH_EPOL_SCALE : 1.0 );
    hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
    GPU_Reduction_Sum( spad, &data->d_my_en[E_POL], system->n, 5,
            control->gpu_streams[5] );
#endif
}


void GPU_Compute_NonBonded_Forces_Part1( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list **lists,
        output_controls const * const out_control )
{
#if !defined(FUSED_VDW_COULOMB)
#if !defined(GPU_ATOMIC_EV)
    int update_energy;
    size_t s;
    real *spad;
    rvec *spad_rvec;

    if ( control->tabulate <= 0 ) {
        update_energy = IS_ENERGY_STEP( out_control, data );
#endif

#if defined(LOG_PERFORMANCE)
        hipEventRecord( control->gpu_time_events[TE_VDW_START], control->gpu_streams[4] );
#endif

#if defined(GPU_ATOMIC_EV)
        sHipMemsetAsync( &data->d_my_en[E_VDW], 0, sizeof(real),
                control->gpu_streams[4], __FILE__, __LINE__ );
        if ( control->virial == 1 ) {
            sHipMemsetAsync( &data->d_my_ext_press, 0, sizeof(rvec),
                    control->gpu_streams[4], __FILE__, __LINE__ );
        }
#else
        if ( control->virial == 1 ) {
            s = (sizeof(real) + sizeof(rvec)) * system->n + sizeof(rvec) * control->blocks_n;
        } else {
            s = sizeof(real) * system->n;
        }
        sHipCheckMalloc( &workspace->d_workspace->scratch[4],
                &workspace->d_workspace->scratch_size[4],
                s, __FILE__, __LINE__ );
        spad = (real *) workspace->d_workspace->scratch[4];
#endif

        hipStreamWaitEvent( control->gpu_streams[4],
                control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );

        if ( control->virial == 0 ) {
            if ( system->reax_param.gp.vdw_type == 1 ) {
                k_vdW_energy_type1_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                         sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                         control->gpu_streams[4] >>>
                    ( system->d_my_atoms, system->reax_param.d_tbp,
                      system->reax_param.gp.d_l, control->nonb_cut,
                      workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                      workspace->d_workspace->f,
#else
                      workspace->d_workspace->f_vdw,
#endif
                      *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                      &data->d_my_en[E_VDW]
#else
                      spad
#endif
                    );
            } else if ( system->reax_param.gp.vdw_type == 2 ) {
                k_vdW_energy_type2_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                         sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                         control->gpu_streams[4] >>>
                    ( system->d_my_atoms, system->reax_param.d_tbp, control->nonb_cut,
                      workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                      workspace->d_workspace->f,
#else
                      workspace->d_workspace->f_vdw,
#endif
                      *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                      &data->d_my_en[E_VDW]
#else
                      spad
#endif
                    );
            } else if ( system->reax_param.gp.vdw_type == 3 ) {
                k_vdW_energy_type3_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                         sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                         control->gpu_streams[4] >>>
                    ( system->d_my_atoms, system->reax_param.d_tbp, 
                      system->reax_param.gp.d_l, control->nonb_cut,
                      workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                      workspace->d_workspace->f,
#else
                      workspace->d_workspace->f_vdw,
#endif
                      *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                      &data->d_my_en[E_VDW]
#else
                      spad
#endif
                    );
            }
        } else if ( control->virial == 1 ) {
            k_vdW_coulomb_energy_virial_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                                 sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                                 control->gpu_streams[4] >>>
                ( system->d_my_atoms, system->reax_param.d_tbp, system->reax_param.gp.d_l,
                  system->reax_param.gp.vdw_type, control->nonb_cut,
                  workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->f,
#else
                  workspace->d_workspace->f_vdw_clmb,
#endif
                  *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_VDW], &data->d_my_en[E_ELE],
                  &data->d_my_ext_press
#else
                  spad, &spad[system->n], (rvec *) (&spad[2 * system->n])
#endif
                );
        }
        hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
        if ( update_energy == TRUE ) {
            /* reduction for vdw */
            GPU_Reduction_Sum( spad, &data->d_my_en[E_VDW], system->n,
                    4, control->gpu_streams[4] );
        }

        if ( control->virial == 1 ) {
            spad_rvec = (rvec *) (&spad[system->n]);

            GPU_Reduction_Sum( spad_rvec, &data->d_my_ext_press,
                    system->n, 4, control->gpu_streams[4] );
        }
#endif

#if defined(LOG_PERFORMANCE)
        hipEventRecord( control->gpu_time_events[TE_VDW_STOP], control->gpu_streams[4] );
#endif
    }
#endif
}


void GPU_Compute_NonBonded_Forces_Part2( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list **lists,
        output_controls const * const out_control )
{
    int update_energy;
#if !defined(GPU_ATOMIC_EV)
    size_t s;
    real *spad;
    rvec *spad_rvec;
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_COULOMB_START], control->gpu_streams[5] );
#endif

    update_energy = IS_ENERGY_STEP( out_control, data );
    gpu_f_vdw_clmb_soa = 0;

#if defined(GPU_ATOMIC_EV)
#if defined(FUSED_VDW_COULOMB)
    sHipMemsetAsync( &data->d_my_en[E_VDW], 0, sizeof(real) * 2,
            control->gpu_streams[5], __FILE__, __LINE__ );
#else
    sHipMemsetAsync( &data->d_my_en[E_VDW], 0, sizeof(real),
            control->gpu_streams[5], __FILE__, __LINE__ );
#endif
    if ( control->virial == 1 ) {
        sHipMemsetAsync( &data->d_my_ext_press, 0, sizeof(rvec),
                control->gpu_streams[5], __FILE__, __LINE__ );
    }
#else
    if ( control->virial == 1 ) {
#if defined(FUSED_VDW_COULOMB)
        s = (sizeof(real) * 2 + sizeof(rvec)) * system->n + sizeof(rvec) * control->blocks_n;
#else
        s = (sizeof(real) + sizeof(rvec)) * system->n + sizeof(rvec) * control->blocks_n;
#endif
    } else {
#if defined(FUSED_VDW_COULOMB)
        s = sizeof(real) * 2 * system->n;
#else
        s = sizeof(real) * system->n;
#endif
    }
    sHipCheckMalloc( &workspace->d_workspace->scratch[5],
            &workspace->d_workspace->scratch_size[5],
            s, __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[5];
#endif

    if ( control->tabulate <= 0 && control->virial == 0 ) {
#if defined(FUSED_VDW_COULOMB)
//           k_vdW_coulomb_energy_full <<< control->blocks_n, control->gpu_block_size,
//                                     0, control->gpu_streams[5] >>>
//               ( system->d_my_atoms, system->reax_param.d_tbp, system->reax_param.gp.d_l,
//                 system->reax_param.gp.vdw_type, control->nonb_cut, workspace->d_workspace->tap_coef,
//                 workspace->d_workspace->dtap_coef,
//    #if defined(GPU_STREAM_SINGLE_ACCUM)
//                 workspace->d_workspace->f,
//    #else
//                 workspace->d_workspace->f_vdw_clmb,
//    #endif
//                 *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
//    #if defined(GPU_ATOMIC_EV)
//                  &data->d_my_en[E_VDW], &data->d_my_en[E_ELE]
//    #else
//                  spad, &spad[system->n]
//    #endif
//                    );

        if ( control->vdw_cand > 0 ) {
            if ( d_vdw_powgi == NULL ) {
                const int nt2 = system->reax_param.num_atom_types * system->reax_param.num_atom_types;
                real * const h_powgi = (real *) malloc( sizeof(real) * nt2 );

                for ( int tt = 0; tt < nt2; ++tt ) {
                    h_powgi[tt] = pow( 1.0 / system->reax_param.tbp[tt].gamma_w,
                            system->reax_param.gp.l[28] );
                }
                sHipMalloc( (void **) &d_vdw_powgi, sizeof(real) * nt2, __FILE__, __LINE__ );
                hipMemcpy( d_vdw_powgi, h_powgi, sizeof(real) * nt2, hipMemcpyHostToDevice );
                hipCheckError( );
                free( h_powgi );
            }

            int vdw_outer_rebuilt = FALSE;

            if ( IS_RENBR_STEP( control, data ) == TRUE || d_vdw_cand == NULL ) {
                vdw_outer_rebuilt = TRUE;
                /* new neighbor list: collect the half list of pairs again */
                sHipCheckMalloc( (void **) &d_vdw_cand, &vdw_cand_size,
                        sizeof(int) * Far_Local_Cap_NB( lists[FAR_NBRS] ), __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_vdw_cand_end, &vdw_cand_end_size,
                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );

                k_build_vdw_cand <<< control->blocks_warp_n, control->gpu_block_size,
                                 0, control->gpu_streams[5] >>>
                    ( system->d_my_atoms, *(lists[FAR_NBRS]), system->n,
                      d_vdw_cand, d_vdw_cand_end );
                hipCheckError( );

                k_vdw_cand_to_j <<< control->blocks_warp_n, control->gpu_block_size,
                                0, control->gpu_streams[5] >>>
                    ( *(lists[FAR_NBRS]), system->n, d_vdw_cand, d_vdw_cand_end );
                hipCheckError( );
            }

            /* compact atom records (step 48) */
            {
                sHipCheckMalloc( (void **) &d_vdw_pack, &vdw_pack_size,
                        sizeof(vdw_atom) * system->total_cap, __FILE__, __LINE__ );

                if ( gpu_vdw_pack_gen != vdw_pack_gen_seen ) {
                    /* positions, types and ids were packed for the charge matrix
                     * build of this step: only the charges are new */
                    vdw_pack_gen_seen = gpu_vdw_pack_gen;
                    k_vdw_pack_q <<< (system->N + control->gpu_block_size - 1) / control->gpu_block_size,
                                 control->gpu_block_size, 0, control->gpu_streams[5] >>>
                        ( system->d_my_atoms, d_vdw_pack, system->N );
                } else {
                    k_vdw_pack_atoms <<< (system->N + control->gpu_block_size - 1) / control->gpu_block_size,
                                     control->gpu_block_size, 0, control->gpu_streams[5] >>>
                        ( system->d_my_atoms, d_vdw_pack, system->N );
                }
                hipCheckError( );

                int const *nb_cand = d_vdw_cand;
                int const *nb_cand_end = d_vdw_cand_end;

                if ( gpu_bond_cand_tight_skin > 0.0 ) {
                    if ( vdw_outer_rebuilt == TRUE || d_vdw_tight == NULL
                            || vdw_tight_gen_seen != gpu_bond_cand_gen ) {
                        sHipCheckMalloc( (void **) &d_vdw_tight, &vdw_tight_size,
                                sizeof(int) * Far_Local_Cap_NB( lists[FAR_NBRS] ), __FILE__, __LINE__ );
                        sHipCheckMalloc( (void **) &d_vdw_tight_end, &vdw_tight_end_size,
                                sizeof(int) * system->total_cap, __FILE__, __LINE__ );

                        k_build_vdw_tight <<< control->blocks_warp_n, control->gpu_block_size,
                                          0, control->gpu_streams[5] >>>
                            ( d_vdw_pack, *(lists[FAR_NBRS]), system->n,
                              d_vdw_cand, d_vdw_cand_end, d_vdw_tight, d_vdw_tight_end,
                              SQR( control->nonb_cut + gpu_bond_cand_tight_skin ) );
                        hipCheckError( );
                        vdw_tight_gen_seen = gpu_bond_cand_gen;
                    }

                    nb_cand = d_vdw_tight;
                    nb_cand_end = d_vdw_tight_end;
                }

                if ( d_vdw_pp == NULL ) {
                    const int nt2 = system->reax_param.num_atom_types * system->reax_param.num_atom_types;
                    vdw_pp * const h_pp = (vdw_pp *) malloc( sizeof(vdw_pp) * nt2 );

                    for ( int tt = 0; tt < nt2; ++tt ) {
                        two_body_parameters const * const t = &system->reax_param.tbp[tt];
                        h_pp[tt].ha = 0.5 * t->alpha;
                        h_pp[tt].hb = 0.5 * t->alpha / t->r_vdW;
                        h_pp[tt].dar = t->D * t->alpha / t->r_vdW;
                        h_pp[tt].D = t->D;
                        h_pp[tt].gam = t->gamma;
                        h_pp[tt].ecore = t->ecore;
                        h_pp[tt].acore = t->acore;
                        h_pp[tt].acr = t->acore / t->rcore;
                        h_pp[tt].powgi = pow( 1.0 / t->gamma_w, system->reax_param.gp.l[28] );
                        h_pp[tt].pad = 0.0;
                    }
                    sHipMalloc( (void **) &d_vdw_pp, sizeof(vdw_pp) * nt2, __FILE__, __LINE__ );
                    hipMemcpy( d_vdw_pp, h_pp, sizeof(vdw_pp) * nt2, hipMemcpyHostToDevice );
                    hipCheckError( );
                    free( h_pp );
                }

                if ( control->nonb_single <= 0
                        && control->gpu_block_size <= WARP_SIZE * VDWF_MAX_WARPS
                        && control->gpu_block_size % WARP_SIZE == 0 ) {
#if !defined(GPU_STREAM_SINGLE_ACCUM)
                    gpu_f_vdw_clmb_soa = (GPU_NB_F_SOA) ? system->N : 0;
#endif
                    k_vdW_coulomb_energy_pack_fast <<< control->blocks_warp_n, control->gpu_block_size,
                                                  sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                                  control->gpu_streams[5] >>>
                        ( d_vdw_pack, d_vdw_pp, system->reax_param.gp.d_l,
                          system->reax_param.gp.vdw_type, control->nonb_cut,
                          workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                          workspace->d_workspace->f,
#else
                          workspace->d_workspace->f_vdw_clmb,
#endif
                          *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
                          &data->d_my_en[E_VDW], &data->d_my_en[E_ELE]
#else
                          spad, &spad[system->n]
#endif
                          , nb_cand, nb_cand_end, update_energy, gpu_f_vdw_clmb_soa );
                } else {
                    /* single precision pair math, or blocks too large for the fast kernel */
                    k_vdW_coulomb_energy_pack_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                                  sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                                  control->gpu_streams[5] >>>
                        ( d_vdw_pack, system->reax_param.d_tbp, system->reax_param.gp.d_l,
                          system->reax_param.gp.vdw_type, control->nonb_cut,
                          workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                          workspace->d_workspace->f,
#else
                          workspace->d_workspace->f_vdw_clmb,
#endif
                          *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                          &data->d_my_en[E_VDW], &data->d_my_en[E_ELE]
#else
                          spad, &spad[system->n]
#endif
                          , nb_cand, nb_cand_end, d_vdw_powgi, control->nonb_single, update_energy );
                }
            }
        } else {
            k_vdW_coulomb_energy_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                          sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                          control->gpu_streams[5] >>>
                ( system->d_my_atoms, system->reax_param.d_tbp, system->reax_param.gp.d_l,
                  system->reax_param.gp.vdw_type, control->nonb_cut,
                  workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->f,
#else
                  workspace->d_workspace->f_vdw_clmb,
#endif
                  *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_VDW], &data->d_my_en[E_ELE]
#else
                  spad, &spad[system->n]
#endif
                );
        }

#else
        k_coulomb_energy_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                  sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                  control->gpu_streams[5] >>>
            ( system->d_my_atoms, system->reax_param.d_tbp, control->nonb_cut,
              workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
              workspace->d_workspace->f,
#else
              workspace->d_workspace->f_clmb,
#endif
              *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
              &data->d_my_en[E_ELE]
#else
              spad
#endif
            );
#endif
    } else if ( control->tabulate <= 0 && control->virial == 1 ) {
//            k_vdW_coulomb_energy_virial_full <<< control->blocks_n, control->gpu_block_size,
//                                             0, control->gpu_streams[5] >>>
//                ( system->d_my_atoms, system->reax_param.d_tbp, system->reax_param.gp.d_l,
//                  system->reax_param.gp.vdw_type, control->nonb_cut,
//                  workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
//    #if defined(GPU_STREAM_SINGLE_ACCUM)
//                  workspace->d_workspace->f,
//    #else
//                  workspace->d_workspace->f_vdw_clmb,
//    #endif
//                  *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
//    #if defined(GPU_ATOMIC_EV)
//                  &data->d_my_en[E_VDW], &data->d_my_en[E_ELE],
//                  &data->d_my_ext_press
//    #else
//                  spad, &spad[system->n], (rvec *) (&spad[2 * system->n])
//    #endif
//            );

        k_vdW_coulomb_energy_virial_full_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                             sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                             control->gpu_streams[5] >>>
            ( system->d_my_atoms, system->reax_param.d_tbp, system->reax_param.gp.d_l,
              system->reax_param.gp.vdw_type, control->nonb_cut,
              workspace->d_workspace->tap_coef, workspace->d_workspace->dtap_coef,
#if defined(GPU_STREAM_SINGLE_ACCUM)
              workspace->d_workspace->f,
#else
              workspace->d_workspace->f_vdw_clmb,
#endif
              *(lists[FAR_NBRS]), system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
              &data->d_my_en[E_VDW], &data->d_my_en[E_ELE],
              &data->d_my_ext_press
#else
              spad, &spad[system->n], (rvec *) (&spad[2 * system->n])
#endif
            );
    } else if ( control->tabulate > 0 ) {
        k_vdW_coulomb_energy_tab_full <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[5] >>>
            ( system->d_my_atoms, control->nonb_cut, control->virial,
#if defined(GPU_STREAM_SINGLE_ACCUM)
              workspace->d_workspace->f,
#else
              workspace->d_workspace->f_vdw_clmb,
#endif
              *(lists[FAR_NBRS]), workspace->d_workspace->LR, system->n,
              system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
              &data->d_my_en[E_VDW], &data->d_my_en[E_ELE],
              &data->d_my_ext_press
#else
              spad, &spad[system->n], (rvec *) (&spad[2 * system->n])
#endif
            );
    }
    hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
    if ( update_energy == TRUE ) {
#if defined(FUSED_VDW_COULOMB)
        /* reduction for vdw */
        GPU_Reduction_Sum( spad, &data->d_my_en[E_VDW], system->n, 5,
                control->gpu_streams[5] );
#endif

        /* reduction for ele */
        GPU_Reduction_Sum(
#if defined(FUSED_VDW_COULOMB)
                &spad[system->n],
#else
                spad,
#endif
                &data->d_my_en[E_ELE], system->n, 5, control->gpu_streams[5] );
    }

    if ( control->virial == 1 ) {
#if defined(FUSED_VDW_COULOMB)
        spad_rvec = (rvec *) (&spad[2 * system->n]);
#else
        spad_rvec = (rvec *) (&spad[system->n]);
#endif

        GPU_Reduction_Sum( spad_rvec, &data->d_my_ext_press,
                system->n, 5, control->gpu_streams[5] );
    }
#endif

    if ( update_energy == TRUE && control->polarization_energy_enabled == TRUE ) {
        GPU_Compute_Polarization_Energy( system, control, workspace, data );
    }

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_COULOMB_STOP], control->gpu_streams[5] );
#endif
}
