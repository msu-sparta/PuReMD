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

/* eReaxFF on GPUs: ReaxFF with explicit electrons and holes
 *
 *   M. M. Islam, G. Kolesov, T. Verstraelen, E. Kaxiras, A. C. T. van Duin,
 *   "eReaxFF: A Pseudoclassical Treatment of Explicit Electrons within
 *   Reactive Force Field Simulations", J. Chem. Theory Comput. 12 (2016) 3463
 *
 * The electrons (element El) and holes (element Ho) are particles without bonds. They
 * take part in the van der Waals and Coulomb interactions like atoms. This file has the
 * terms which are theirs only (same energies as shared_mem/ereaxff.c):
 *
 *  - The share exp( -a r^2 ) of an electron (hole) on an atom changes the valency and the
 *    number of valence electrons of the atom in the lone pair, over- and undercoordination
 *    energies, which are computed here instead of in gpu_multi_body.cu.
 *  - The energy between an electron (hole), a Gaussian charge distribution, and the core
 *    of an atom, and the energy between two electrons.
 *
 * The over- and undercoordination energies of an atom depend on two quantities of its
 * bonded neighbors: the deviation from the valency (dov) and from the optimal number of
 * lone pairs (dlp). Each depends on the electrons near the neighbor. A rank computes them
 * for its own atoms, sends them to the ranks where the atoms are ghosts, and gets back the
 * derivatives of the energy with respect to them. So each rank applies the chain rule to
 * the total bond order and to the shares for its own atoms only, and the forces on the
 * ghost atoms go back to their owners with all other forces.
 *
 * The kernels use one thread for each atom: the lists of the electrons near an atom are
 * short. They run on stream 0, after the bond orders. */

#include "gpu_ereaxff.h"

#include "gpu_forces.h"
#include "gpu_helpers.h"
#include "gpu_list.h"
#include "gpu_reduction.h"
#include "gpu_spar_lin_alg.h"
#include "gpu_utils.h"

#include "../index_utils.h"
#include "../init_md.h"
#include "../vector.h"


#if defined(GPU_KERNEL_ATOMIC) && !defined(GPU_ATOMIC_EV) && !defined(GPU_STREAM_SINGLE_ACCUM)

/* shares below exp( -SHARE_EXP_MAX ) = 1.0e-12 are zero (as in shared_mem/ereaxff.c) */
#define SHARE_EXP_MAX (27.631021)


/* compact atom record (gpu_nonbonded.cu), packed on stream 0 in every step by GPU_Init_Forces */
typedef struct
{
    double x[3];
    double q;
    int type;
    int orig_id;
} vdw_atom;
extern vdw_atom *d_vdw_pack;

/* owner of each ghost atom on one rank (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;

/* far list capacity of the native atom rows (gpu_forces.cu) */
extern int gpu_far_local_cap;


/* parameters of all atoms */
typedef struct
{
    /* lone pair energy: exponents, and prefactor of the C2 correction */
    real p_lp1;
    real p_lp3;
    real p_lp4;
    /* over- and undercoordination */
    real p_ovun3;
    real p_ovun4;
    real p_ovun6;
    real p_ovun7;
    real p_ovun8;
    /* upper taper radius of the electron energy, taper function and its derivative */
    real r_cut;
    real tap[TAPER_COEF_SIZE];
    real dtap[DTAPER_COEF_SIZE];
    /* cutoff of the shares */
    real r_share;
    /* atom type of carbon for the C2 correction, -1 if there is none */
    int type_c;
    int num_atom_types;
} el_params;


/* quantities of an atom of this rank */
typedef struct
{
    /* sum of the shares of electrons and holes */
    real el_share;
    real ho_share;
    /* corrected valency, and its derivative with respect to el_share */
    real val;
    real dval_e;
    /* derivative of dlp with respect to the total bond order */
    real ddlp;
    /* damping factor, and (sum of p_el_ovun * BO) / (total bond order) */
    real damp;
    real sum_damp;
    /* derivative of the energy with respect to the corrected valency */
    real Cval;
} el_atom;


/* pairs of the atoms of this rank with electrons and holes */
static int *d_el_cand = NULL, *d_el_cand_end = NULL;
static size_t el_cand_size = 0, el_cand_end_size = 0;
static el_atom *d_el_atoms = NULL;
static size_t el_atoms_size = 0;
/* dov and dlp of the native and ghost atoms */
static rvec2 *d_el_dev = NULL;
static size_t el_dev_size = 0;
/* derivatives of the energy with respect to dov and dlp (entries 0 and 1; three
 * entries for each atom, so that the exchange of the forces can be used) */
static rvec *d_el_Cdev = NULL;
static size_t el_Cdev_size = 0;
/* derivatives of the energy with respect to el_share and ho_share */
static rvec2 *d_el_Cshare = NULL;
static size_t el_Cshare_size = 0;


/* Collect the pairs of an atom of this rank with electrons and holes, and the
 * pairs between electrons
 *
 * cut2: square of the cutoff, which includes the skin of the far neighbor list */
GPU_GLOBAL void k_ereaxff_pairs( vdw_atom const * const pk,
        single_body_parameters const * const sbp, reax_list far_nbr_list, int n,
        real cut2, int * const cand, int * const cand_end )
{
    int j, pj, top, kind_i, kind_j;
    real dx, dy, dz;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    kind_i = sbp[ pk[i].type ].el_particle;
    top = Start_Index( i, &far_nbr_list );

    if ( kind_i != HOLE_P )
    {
        for ( pj = Start_Index( i, &far_nbr_list ); pj < End_Index( i, &far_nbr_list ); ++pj )
        {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            kind_j = sbp[ pk[j].type ].el_particle;

            if ( kind_j == ELECTRON_P || (kind_i == ATOM_P && kind_j == HOLE_P) )
            {
                dx = pk[j].x[0] - pk[i].x[0];
                dy = pk[j].x[1] - pk[i].x[1];
                dz = pk[j].x[2] - pk[i].x[2];

                if ( dx * dx + dy * dy + dz * dz <= cut2 )
                {
                    cand[top] = j;
                    ++top;
                }
            }
        }
    }

    cand_end[i] = top;
}


/* Sum of the shares of electrons and holes on every atom of this rank */
GPU_GLOBAL void k_ereaxff_shares( vdw_atom const * const pk,
        single_body_parameters const * const sbp, reax_list far_nbr_list, int n,
        int const * const cand, int const * const cand_end, real r_share,
        el_atom * const el )
{
    int j, pj;
    real a, r2, share, el_share, ho_share;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    el_share = 0.0;
    ho_share = 0.0;
    a = sbp[ pk[i].type ].p_el_share;

    if ( sbp[ pk[i].type ].el_particle == ATOM_P && a > 0.0 )
    {
        for ( pj = Start_Index( i, &far_nbr_list ); pj < cand_end[i]; ++pj )
        {
            j = cand[pj];
            r2 = SQR( pk[j].x[0] - pk[i].x[0] ) + SQR( pk[j].x[1] - pk[i].x[1] )
                + SQR( pk[j].x[2] - pk[i].x[2] );

            if ( a * r2 < SHARE_EXP_MAX && r2 <= SQR( r_share ) )
            {
                share = EXP( -1.0 * a * r2 );

                if ( sbp[ pk[j].type ].el_particle == ELECTRON_P )
                {
                    el_share += share;
                }
                else
                {
                    ho_share += share;
                }
            }
        }
    }

    el[i].el_share = el_share;
    el[i].ho_share = ho_share;
}


/* Deviations from the valency and from the optimal number of lone pairs, lone pair
 * energy, and correction for C2 of the atoms of this rank */
GPU_GLOBAL void k_ereaxff_lone_pair( vdw_atom const * const pk,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real const * const total_bond_order, real const * const Delta,
        reax_list bond_list, int n, el_params p, el_atom * const el,
        rvec2 * const dev, rvec * const Cdev, real * const CdDelta, real * const e_lp_g )
{
    int pj, half;
    real bo_i, val, dval_e, val_e, vlpex, explp1, dlp, sum_damp, damp;
    real expvd2, inv_expvd2, e_lp, Di, vov3, dDi;
#define BL (bond_list.bond_list_gpu)

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const int type_i = pk[i].type;
    single_body_parameters const * const sbp_i = &sbp[type_i];
    bo_i = total_bond_order[i];

    /* valency and number of valence electrons with electrons and holes */
    val = sbp_i->valency + sbp_i->el_valency_e * el[i].el_share;
    dval_e = sbp_i->el_valency_e;
    if ( sbp_i->el_valency_max > 0.0 && val > sbp_i->el_valency_max )
    {
        val = 2.0 * sbp_i->el_valency_max - val;
        dval_e = -1.0 * sbp_i->el_valency_e;
    }
    val += sbp_i->el_valency_h * el[i].ho_share;
    val_e = sbp_i->valency_e + sbp_i->el_lp_e * el[i].el_share
        + sbp_i->el_lp_h * el[i].ho_share;

    /* deviation of the number of lone pairs from its optimum */
    half = (int) ((bo_i - val_e) / 2.0);
    vlpex = (bo_i - val_e) - 2.0 * half;
    explp1 = EXP( -1.0 * p.p_lp1 * SQR( 2.0 + vlpex ) );
    dlp = 0.5 * (val_e - val) - (explp1 - half);

    /* damping of the deviation from the valency */
    sum_damp = 0.0;
    if ( bo_i > 0.0 )
    {
        for ( pj = Start_Index( i, &bond_list ); pj < End_Index( i, &bond_list ); ++pj )
        {
            sum_damp += tbp[ index_tbp( type_i, pk[ BL.nbr[pj] ].type, p.num_atom_types ) ].p_el_ovun
                * BL.BO[pj];
        }
        sum_damp /= bo_i;
    }
    damp = EXP( -1.0 * sbp_i->p_el_ovun * sum_damp * (el[i].el_share + el[i].ho_share) );

    el[i].val = val;
    el[i].dval_e = dval_e;
    el[i].ddlp = 2.0 * p.p_lp1 * (2.0 + vlpex) * explp1;
    el[i].damp = damp;
    el[i].sum_damp = sum_damp;
    dev[i][0] = damp * (bo_i - val);
    dev[i][1] = dlp;

    /* lone pair energy */
    expvd2 = EXP( -1.0 * p.p_lp4 * dlp );
    inv_expvd2 = 1.0 / (1.0 + expvd2);
    e_lp = sbp_i->p_lp2 * dlp * inv_expvd2;
    Cdev[i][1] = sbp_i->p_lp2 * inv_expvd2
        + p.p_lp4 * sbp_i->p_lp2 * dlp * expvd2 * SQR( inv_expvd2 );

    /* correction for C2 */
    if ( p.p_lp3 > 0.001 && type_i == p.type_c )
    {
        Di = Delta[i];
        dDi = 0.0;

        for ( pj = Start_Index( i, &bond_list ); pj < End_Index( i, &bond_list ); ++pj )
        {
            if ( pk[ BL.nbr[pj] ].type == type_i )
            {
                vov3 = BL.BO[pj] - Di - 0.04 * FOURTH( Di );

                if ( vov3 > 3.0 )
                {
                    e_lp += p.p_lp3 * SQR( vov3 - 3.0 );
                    atomicAdd( &BL.Cdbo[pj], 2.0 * p.p_lp3 * (vov3 - 3.0) );
                    dDi += 2.0 * p.p_lp3 * (vov3 - 3.0) * (-1.0 - 0.16 * CUBE( Di ));
                }
            }
        }

        CdDelta[i] += dDi;
    }

    e_lp_g[i] = e_lp;

#undef BL
}


/* Over- and undercoordination energies of the atoms of this rank, and their derivatives
 * with respect to the bond orders and to the deviations dov and dlp
 *
 * ghost_src: owners of the ghost atoms on one rank, NULL if the deviations of
 *   the ghost atoms are in dev */
GPU_GLOBAL void k_ereaxff_coordination( vdw_atom const * const pk,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        reax_list bond_list, int n, int const * const ghost_src, el_params p,
        el_atom * const el, rvec2 const * const dev, rvec * const Cdev,
        real * const e_ov_g, real * const e_un_g )
{
    int j, pj;
    real dfvl, dfvl_j, bo_pi, vov1, sum_ovun1, sum_ovun2;
    real exp_ovun1, inv_exp_ovun1, exp_ovun2, inv_exp_ovun2, DlpVi;
    real exp_ovun2n, exp_ovun6, exp_ovun8, inv_exp_ovun2n, inv_exp_ovun8;
    real e_un, CEover1, CEvov1, CEsum2, CEbo;
#define BL (bond_list.bond_list_gpu)

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const int type_i = pk[i].type;
    single_body_parameters const * const sbp_i = &sbp[type_i];
    const real dov = dev[i][0];
    const real dlp = dev[i][1];

    /* lone pairs only for elements of the first rows */
    dfvl = (sbp_i->mass > 31.0) ? 0.0 : 1.0;

    sum_ovun1 = 0.0;
    sum_ovun2 = 0.0;
    for ( pj = Start_Index( i, &bond_list ); pj < End_Index( i, &bond_list ); ++pj )
    {
        j = BL.nbr[pj];
        two_body_parameters const * const tbp_ij
            = &tbp[ index_tbp( type_i, pk[j].type, p.num_atom_types ) ];
        dfvl_j = (sbp[ pk[j].type ].mass > 31.0) ? 0.0 : dfvl;
        if ( j >= n && ghost_src != NULL )
        {
            j = ghost_src[j];
        }

        sum_ovun1 += tbp_ij->p_ovun1 * tbp_ij->De_s * BL.BO[pj];
        sum_ovun2 += (dev[j][0] - dfvl_j * dev[j][1]) * (BL.BO_pi[pj] + BL.BO_pi2[pj]);
    }

    exp_ovun1 = p.p_ovun3 * EXP( p.p_ovun4 * sum_ovun2 );
    inv_exp_ovun1 = 1.0 / (1.0 + exp_ovun1);
    vov1 = dov - dfvl * dlp * inv_exp_ovun1;

    /* overcoordination */
    exp_ovun2 = EXP( sbp_i->p_ovun2 * vov1 );
    inv_exp_ovun2 = 1.0 / (1.0 + exp_ovun2);
    DlpVi = 1.0 / (vov1 + el[i].val + 1.0e-8);
    CEover1 = vov1 * DlpVi * inv_exp_ovun2;
    CEvov1 = sum_ovun1 * DlpVi * inv_exp_ovun2
        * (1.0 - vov1 * (DlpVi + sbp_i->p_ovun2 * exp_ovun2 * inv_exp_ovun2));
    CEsum2 = 0.0;
    e_un = 0.0;

    /* undercoordination */
    if ( sbp_i->p_ovun5 >= 0.0 )
    {
        exp_ovun2n = 1.0 / exp_ovun2;
        exp_ovun6 = EXP( p.p_ovun6 * vov1 );
        exp_ovun8 = p.p_ovun7 * EXP( p.p_ovun8 * sum_ovun2 );
        inv_exp_ovun2n = 1.0 / (1.0 + exp_ovun2n);
        inv_exp_ovun8 = 1.0 / (1.0 + exp_ovun8);

        e_un = -1.0 * sbp_i->p_ovun5 * (1.0 - exp_ovun6) * inv_exp_ovun2n * inv_exp_ovun8;

        CEvov1 += inv_exp_ovun2n * (sbp_i->p_ovun5 * p.p_ovun6 * exp_ovun6 * inv_exp_ovun8
                + sbp_i->p_ovun2 * e_un * exp_ovun2n);
        CEsum2 -= e_un * p.p_ovun8 * exp_ovun8 * inv_exp_ovun8;
    }

    CEsum2 += CEvov1 * dfvl * dlp * p.p_ovun4 * exp_ovun1 * SQR( inv_exp_ovun1 );

    e_ov_g[i] = sum_ovun1 * CEover1;
    e_un_g[i] = e_un;
    el[i].Cval = -1.0 * sum_ovun1 * CEover1 * DlpVi;

    /* derivatives with respect to the deviations of atom i ... */
    atomicAdd( &Cdev[i][0], CEvov1 );
    atomicAdd( &Cdev[i][1], -1.0 * CEvov1 * dfvl * inv_exp_ovun1 );

    /* ... of its neighbors, and with respect to the bond orders */
    for ( pj = Start_Index( i, &bond_list ); pj < End_Index( i, &bond_list ); ++pj )
    {
        j = BL.nbr[pj];
        two_body_parameters const * const tbp_ij
            = &tbp[ index_tbp( type_i, pk[j].type, p.num_atom_types ) ];
        dfvl_j = (sbp[ pk[j].type ].mass > 31.0) ? 0.0 : dfvl;
        if ( j >= n && ghost_src != NULL )
        {
            j = ghost_src[j];
        }

        atomicAdd( &BL.Cdbo[pj], CEover1 * tbp_ij->p_ovun1 * tbp_ij->De_s );
        CEbo = CEsum2 * (dev[j][0] - dfvl_j * dev[j][1]);
        BL.Cdbopi_multi[pj] = CEbo;
        BL.Cdbopi2_multi[pj] = CEbo;

        bo_pi = BL.BO_pi[pj] + BL.BO_pi2[pj];
        if ( bo_pi != 0.0 )
        {
            atomicAdd( &Cdev[j][0], CEsum2 * bo_pi );
            atomicAdd( &Cdev[j][1], -1.0 * CEsum2 * dfvl_j * bo_pi );
        }
    }

#undef BL
}


/* Derivatives with respect to the total bond orders, to the bond orders in the damping
 * factor, and to the shares of the atoms of this rank */
GPU_GLOBAL void k_ereaxff_chain( vdw_atom const * const pk,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real const * const total_bond_order, reax_list bond_list, int n,
        el_params p, el_atom const * const el, rvec2 const * const dev,
        rvec const * const Cdev, real * const CdDelta, rvec2 * const Cshare )
{
    int pj;
    real bo_i, CEn, CEsum_damp, CEval, CEval_e, dDelta;
#define BL (bond_list.bond_list_gpu)

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const int type_i = pk[i].type;
    single_body_parameters const * const sbp_i = &sbp[type_i];
    const real Cdov = Cdev[i][0];
    const real Cdlp = Cdev[i][1];
    bo_i = total_bond_order[i];

    CEn = -1.0 * Cdov * dev[i][0] * sbp_i->p_el_ovun;
    CEsum_damp = CEn * (el[i].el_share + el[i].ho_share);
    CEn *= el[i].sum_damp;
    CEval = el[i].Cval - Cdov * el[i].damp - 0.5 * Cdlp;
    CEval_e = Cdlp * (0.5 - el[i].ddlp);

    dDelta = Cdov * el[i].damp + Cdlp * el[i].ddlp;

    if ( bo_i > 0.0 && CEsum_damp != 0.0 )
    {
        dDelta -= CEsum_damp * el[i].sum_damp / bo_i;

        for ( pj = Start_Index( i, &bond_list ); pj < End_Index( i, &bond_list ); ++pj )
        {
            atomicAdd( &BL.Cdbo[pj], CEsum_damp
                    * tbp[ index_tbp( type_i, pk[ BL.nbr[pj] ].type, p.num_atom_types ) ].p_el_ovun
                    / bo_i );
        }
    }

    CdDelta[i] += dDelta;
    Cshare[i][0] = CEval * el[i].dval_e + CEval_e * sbp_i->el_lp_e + CEn;
    Cshare[i][1] = CEval * sbp_i->el_valency_h + CEval_e * sbp_i->el_lp_h + CEn;

#undef BL
}


/* Energy between electrons (holes) and the cores of the atoms and between electrons,
 * and the forces from this energy and from the shares
 *
 * An atom of this rank computes the pairs with all electrons and holes, and an electron of
 * this rank the pairs with all other electrons (half of the energy and of the forces on both,
 * as the virial needs the force on the ghost at the position of the ghost). */
GPU_GLOBAL void k_ereaxff_forces( vdw_atom const * const pk,
        single_body_parameters const * const sbp, reax_list far_nbr_list, int n,
        int const * const cand, int const * const cand_end, el_params p,
        rvec2 const * const Cshare, rvec * const f, real * const e_el_g )
{
    int j, k, pj;
    real r2, r, CEel, coef, a, a_share, e_base, de_base, tap, dtap, e_el;
    rvec dvec, f_i;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    single_body_parameters const * const sbp_i = &sbp[ pk[i].type ];
    const int is_atom = (sbp_i->el_particle == ATOM_P) ? TRUE : FALSE;

    /* coef: prefactor, a: square root of the Gaussian exponent */
    if ( is_atom == TRUE )
    {
        coef = -1.0 * C_ELE * sbp_i->p_el_beta * sbp_i->el_core_charge;
        a = SQRT( 2.0 * sbp_i->p_el_alpha );
        a_share = sbp_i->p_el_share;
    }
    else
    {
        coef = C_ELE * sbp_i->p_el_beta;
        a = SQRT( sbp_i->p_el_alpha );
        a_share = 0.0;
    }

    e_el = 0.0;
    rvec_MakeZero( f_i );

    for ( pj = Start_Index( i, &far_nbr_list ); pj < cand_end[i]; ++pj )
    {
        j = cand[pj];
        dvec[0] = pk[j].x[0] - pk[i].x[0];
        dvec[1] = pk[j].x[1] - pk[i].x[1];
        dvec[2] = pk[j].x[2] - pk[i].x[2];
        r2 = rvec_Norm_Sqr( dvec );
        r = SQRT( r2 );
        CEel = 0.0;

        /* force from the share of the electron (hole) on the atom */
        if ( a_share > 0.0 && a_share * r2 < SHARE_EXP_MAX && r <= p.r_share )
        {
            CEel += ((sbp[ pk[j].type ].el_particle == ELECTRON_P) ? Cshare[i][0] : Cshare[i][1])
                * -2.0 * a_share * r * EXP( -1.0 * a_share * r2 );
        }

        if ( r <= p.r_cut && coef != 0.0 )
        {
            tap = p.tap[7];
            for ( k = 7; k > 0; --k )
            {
                tap = tap * r + p.tap[k - 1];
            }
            dtap = p.dtap[6];
            for ( k = 6; k > 0; --k )
            {
                dtap = dtap * r + p.dtap[k - 1];
            }

            e_base = coef * erf( a * r ) / r;
            de_base = (coef * 2.0 * a / SQRT( PI ) * EXP( -1.0 * SQR( a * r ) ) - e_base) / r;

            e_el += e_base * tap;
            CEel += de_base * tap + e_base * dtap;
        }

        if ( CEel != 0.0 )
        {
            if ( is_atom == FALSE )
            {
                CEel *= 0.5;
            }

            rvec_ScaledAdd( f_i, -1.0 * CEel / r, dvec );
            atomic_rvecScaledAdd( f[j], CEel / r, dvec );
        }
    }

    if ( Start_Index( i, &far_nbr_list ) < cand_end[i] )
    {
        atomic_rvecAdd( f[i], f_i );
    }
    e_el_g[i] = (is_atom == TRUE) ? e_el : 0.5 * e_el;
}


/* Parameters which the kernels take by value */
static void Set_Parameters( reax_system const * const system,
        control_params const * const control, el_params * const p )
{
    int i;
    real a_min;
    real const * const l = system->reax_param.gp.l;
    single_body_parameters const *sbp;

    p->p_lp1 = l[15];
    p->p_lp3 = l[5];
    p->p_lp4 = l[13];
    p->p_ovun3 = l[32];
    p->p_ovun4 = l[31];
    p->p_ovun6 = l[6];
    p->p_ovun7 = l[8];
    p->p_ovun8 = l[9];
    p->r_cut = l[37];
    Set_Taper_Coefficients( l[11], l[37], p->tap, p->dtap );
    p->num_atom_types = system->reax_param.num_atom_types;
    p->type_c = -1;

    /* the element with the smallest exponent has the longest range of the shares */
    a_min = 0.0;
    for ( i = 0; i < system->reax_param.num_atom_types; ++i )
    {
        sbp = &system->reax_param.sbp[i];

        if ( strncmp( sbp->name, "C", sizeof(sbp->name) ) == 0 )
        {
            p->type_c = i;
        }
        if ( sbp->el_particle == ATOM_P && sbp->p_el_share > 0.0
                && (a_min == 0.0 || sbp->p_el_share < a_min) )
        {
            a_min = sbp->p_el_share;
        }
    }
    p->r_share = (a_min > 0.0) ? MIN( SQRT( SHARE_EXP_MAX / a_min ), control->nonb_cut ) : 0.0;
}


/* Lone pair, over- and undercoordination energies with valencies changed by electrons and
 * holes, energy between electrons and cores and between electrons, and forces from the
 * electrons and holes
 *
 * Replaces the kernels for the first three energies in GPU_Compute_Atom_Energy.
 *
 * NOTE: with several ranks, all ranks must call this function in each force
 * computation (exchange of data of the ghost atoms) */
void GPU_Compute_eReaxFF_Energy( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list ** lists,
        output_controls const * const out_control, mpi_datatypes * const mpi_data )
{
    int far_cap;
    int const *ghost_src;
    real skin, *spad;
    el_params p;
    const int n = system->n;
    cudaStream_t s = control->gpu_streams[0];
    reax_list const * const far_nbrs = lists[FAR_NBRS];
    storage * const d_workspace = workspace->d_workspace;

    Set_Parameters( system, control, &p );
    ghost_src = (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src : NULL;

    sCudaCheckMalloc( &d_workspace->scratch[0], &d_workspace->scratch_size[0],
            sizeof(real) * 4 * MAX( n, 1 ), __FILE__, __LINE__ );
    spad = (real *) d_workspace->scratch[0];

    sCudaCheckMalloc( (void **) &d_el_atoms, &el_atoms_size,
            sizeof(el_atom) * MAX( system->local_cap, n ), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_el_Cshare, &el_Cshare_size,
            sizeof(rvec2) * MAX( system->local_cap, n ), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_el_dev, &el_dev_size,
            sizeof(rvec2) * MAX( system->total_cap, system->N ), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_el_Cdev, &el_Cdev_size,
            sizeof(rvec) * MAX( system->total_cap, system->N ), __FILE__, __LINE__ );
    sCudaMemsetAsync( d_el_Cdev, 0, sizeof(rvec) * system->N, s, __FILE__, __LINE__ );

    if ( n > 0 )
    {
        if ( IS_RENBR_STEP( control, data ) == TRUE || d_el_cand == NULL )
        {
            far_cap = (gpu_far_local_cap > 0 && gpu_far_local_cap <= far_nbrs->max_intrs)
                ? gpu_far_local_cap : far_nbrs->max_intrs;
            sCudaCheckMalloc( (void **) &d_el_cand, &el_cand_size,
                    sizeof(int) * far_cap, __FILE__, __LINE__ );
            sCudaCheckMalloc( (void **) &d_el_cand_end, &el_cand_end_size,
                    sizeof(int) * MAX( system->local_cap, n ), __FILE__, __LINE__ );

            skin = control->vlist_cut - control->nonb_cut;

            k_ereaxff_pairs <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_vdw_pack, system->reax_param.d_sbp, *far_nbrs, n,
                  SQR( MAX( p.r_cut, p.r_share ) + skin ), d_el_cand, d_el_cand_end );
            cudaCheckError( );
        }

        k_ereaxff_shares <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_vdw_pack, system->reax_param.d_sbp, *far_nbrs, n,
              d_el_cand, d_el_cand_end, p.r_share, d_el_atoms );
        cudaCheckError( );

        k_ereaxff_lone_pair <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_vdw_pack, system->reax_param.d_sbp, system->reax_param.d_tbp,
              d_workspace->total_bond_order, d_workspace->Delta, *(lists[BONDS]), n, p,
              d_el_atoms, d_el_dev, d_el_Cdev, d_workspace->CdDelta_multi, spad );
        cudaCheckError( );
    }

    /* deviations of the ghost atoms from their owners
     * (nothing to do if the kernels read them from the owners on this rank) */
    if ( ghost_src == NULL )
    {
        GPU_Dist_Rvec2( system, control, workspace, mpi_data, d_el_dev, s );
    }

    if ( n > 0 )
    {
        k_ereaxff_coordination <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_vdw_pack, system->reax_param.d_sbp, system->reax_param.d_tbp,
              *(lists[BONDS]), n, ghost_src, p, d_el_atoms, d_el_dev, d_el_Cdev,
              &spad[n], &spad[2 * n] );
        cudaCheckError( );
    }

    /* derivatives with respect to the deviations of the ghost atoms to their owners */
    if ( ghost_src == NULL )
    {
        GPU_Coll_Rvec( system, control, workspace, mpi_data, d_el_Cdev );

        /* the exchanges of the charge solver, on another stream, use the same buffers */
        cudaStreamSynchronize( s );
        cudaCheckError( );
    }

    if ( n > 0 )
    {
        k_ereaxff_chain <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_vdw_pack, system->reax_param.d_sbp, system->reax_param.d_tbp,
              d_workspace->total_bond_order, *(lists[BONDS]), n, p, d_el_atoms, d_el_dev,
              d_el_Cdev, d_workspace->CdDelta_multi, d_el_Cshare );
        cudaCheckError( );

        k_ereaxff_forces <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_vdw_pack, system->reax_param.d_sbp, *far_nbrs, n, d_el_cand, d_el_cand_end,
              p, d_el_Cshare, d_workspace->f, &spad[3 * n] );
        cudaCheckError( );
    }

    if ( IS_ENERGY_STEP( out_control, data ) == TRUE )
    {
        GPU_Reduction_Sum( spad, &data->d_my_en[E_LP], n, 0, s );
        GPU_Reduction_Sum( &spad[n], &data->d_my_en[E_OV], n, 0, s );
        GPU_Reduction_Sum( &spad[2 * n], &data->d_my_en[E_UN], n, 0, s );
        GPU_Reduction_Sum( &spad[3 * n], &data->d_my_en[E_ELEC], n, 0, s );
    }
}


#else
/* eReaxFF needs the default build of the kernels (GPU_Initialize ends the run) */
void GPU_Compute_eReaxFF_Energy( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list ** lists,
        output_controls const * const out_control, mpi_datatypes * const mpi_data )
{
}
#endif
