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

#include "gpu_torsion_angles.h"

#include "gpu_list.h"
#include "gpu_helpers.h"
#if !defined(GPU_ATOMIC_EV)
  #include "gpu_reduction.h"
#endif
#include "gpu_valence_angles.h"
#include "gpu_utils.h"

#include "../index_utils.h"
#include "../vector.h"
#include "../smooth.h"

#include <hipcub/warp/warp_reduce.hpp>
#include <cstdlib>
#include <cstdio>


#define MIN_SINE (1.0e-10)


GPU_DEVICE static inline real Calculate_Omega( const rvec dvec_ij, real r_ij,
        const rvec dvec_jk, real r_jk, const rvec dvec_kl, real r_kl,
        const rvec dvec_li, real r_li, real ijk_theta,
        const rvec ijk_dcos_di, const rvec ijk_dcos_dj, const rvec ijk_dcos_dk,
        real jkl_theta, const rvec jkl_dcos_di, const rvec jkl_dcos_dj, const rvec jkl_dcos_dk,
        rvec dcos_omega_di, rvec dcos_omega_dj, rvec dcos_omega_dk, rvec dcos_omega_dl )
{
    real unnorm_cos_omega, unnorm_sin_omega, omega;
    real sin_ijk, cos_ijk, sin_jkl, cos_jkl;
    real htra, htrb, htrc, hthd, hthe, hnra, hnrc, hnhd, hnhe;
    real arg, poem, tel;
    rvec cross_jk_kl;

    assert( r_ij > 0.0 );
    assert( r_jk > 0.0 );
    assert( r_kl > 0.0 );
    assert( r_li > 0.0 );

    sin_ijk = SIN( ijk_theta );
    cos_ijk = COS( ijk_theta );
    sin_jkl = SIN( jkl_theta );
    cos_jkl = COS( jkl_theta );

    /* omega */
    unnorm_cos_omega = -1.0 * rvec_Dot( dvec_ij, dvec_jk )
        * rvec_Dot( dvec_jk, dvec_kl ) + SQR( r_jk )
        * rvec_Dot( dvec_ij, dvec_kl );

    rvec_Cross( cross_jk_kl, dvec_jk, dvec_kl );
    unnorm_sin_omega = -1.0 * r_jk * rvec_Dot( dvec_ij, cross_jk_kl );

    omega = ATAN2( unnorm_sin_omega, unnorm_cos_omega ); 

    /* derivatives */
    /* coef for adjusments to cos_theta's */
    /* rla = r_ij, rlb = r_jk, rlc = r_kl, r4 = r_li;
     * coshd = cos_ijk, coshe = cos_jkl;
     * sinhd = sin_ijk, sinhe = sin_jkl; */
    htra = r_ij + cos_ijk * ( r_kl * cos_jkl - r_jk );
    htrb = r_jk - r_ij * cos_ijk - r_kl * cos_jkl;
    htrc = r_kl + cos_jkl * ( r_ij * cos_ijk - r_jk );
    hthd = r_ij * sin_ijk * ( r_jk - r_kl * cos_jkl );
    hthe = r_kl * sin_jkl * ( r_jk - r_ij * cos_ijk );
    hnra = r_kl * sin_ijk * sin_jkl;
    hnrc = r_ij * sin_ijk * sin_jkl;
    hnhd = r_ij * r_kl * cos_ijk * sin_jkl;
    hnhe = r_ij * r_kl * sin_ijk * cos_jkl;

    poem = 2.0 * r_ij * r_kl * sin_ijk * sin_jkl;
    if ( poem < 1.0e-20 )
    {
        poem = 1.0e-20;
    }

    tel = SQR( r_ij ) + SQR( r_jk ) + SQR( r_kl ) - SQR( r_li )
        - 2.0 * ( r_ij * r_jk * cos_ijk - r_ij * r_kl * cos_ijk
                * cos_jkl + r_jk * r_kl * cos_jkl );

    arg  = tel / poem;
    if ( arg >  1.0 )
    {
        arg =  1.0;
    }
    if ( arg < -1.0 )
    {
        arg = -1.0;
    }

    if ( sin_ijk >= 0.0 && sin_ijk <= MIN_SINE )
    {
        sin_ijk = MIN_SINE;
    }
    else if ( sin_ijk <= 0.0 && sin_ijk >= -MIN_SINE )
    {
        sin_ijk = -MIN_SINE;
    }
    if ( sin_jkl >= 0.0 && sin_jkl <= MIN_SINE )
    {
        sin_jkl = MIN_SINE;
    }
    else if ( sin_jkl <= 0.0 && sin_jkl >= -MIN_SINE )
    {
        sin_jkl = -MIN_SINE;
    }

    /* dcos_omega_di */
    rvec_ScaledSum( dcos_omega_di, (htra - arg * hnra) / r_ij, dvec_ij, -1.0, dvec_li );
    rvec_ScaledAdd( dcos_omega_di, -(hthd - arg * hnhd) / sin_ijk, ijk_dcos_dk );
    rvec_Scale( dcos_omega_di, 2.0 / poem, dcos_omega_di );

    /* dcos_omega_dj */
    rvec_ScaledSum( dcos_omega_dj, -(htra - arg * hnra) / r_ij, dvec_ij,
            -htrb / r_jk, dvec_jk );
    rvec_ScaledAdd( dcos_omega_dj, -(hthd - arg * hnhd) / sin_ijk, ijk_dcos_dj );
    rvec_ScaledAdd( dcos_omega_dj, -(hthe - arg * hnhe) / sin_jkl, jkl_dcos_di );
    rvec_Scale( dcos_omega_dj, 2.0 / poem, dcos_omega_dj );

    /* dcos_omega_dk */
    rvec_ScaledSum( dcos_omega_dk, -(htrc - arg * hnrc) / r_kl, dvec_kl,
            htrb / r_jk, dvec_jk );
    rvec_ScaledAdd( dcos_omega_dk, -(hthd - arg * hnhd) / sin_ijk, ijk_dcos_di );
    rvec_ScaledAdd( dcos_omega_dk, -(hthe - arg * hnhe) / sin_jkl, jkl_dcos_dj );
    rvec_Scale( dcos_omega_dk, 2.0 / poem, dcos_omega_dk );

    /* dcos_omega_dl */
    rvec_ScaledSum( dcos_omega_dl, (htrc - arg * hnrc) / r_kl, dvec_kl, 1.0, dvec_li );
    rvec_ScaledAdd( dcos_omega_dl, -(hthe - arg * hnhe) / sin_jkl, jkl_dcos_dk );
    rvec_Scale( dcos_omega_dl, 2.0 / poem, dcos_omega_dl );

    return omega;  
}


GPU_GLOBAL void k_torsion_angles_part1( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        four_body_header const * const fbph, real thb_cut, const reax_list bond_list,
        const reax_list thb_list, real const * const Delta_boc, real * const CdDelta,
        rvec * const f, int n, int num_atom_types, real * const e_tor_g,
        real * const e_con_g )
{
    int i, j, k, l, pi, pj, pk, pl, pij, plk;
    int type_i, type_j, type_k, type_l;
    int start_j, end_j;
    int start_pj, end_pj, start_pk, end_pk;
    real Delta_j, Delta_k;
    real r_ij, r_jk, r_kl, r_li;
    real BOA_ij, BOA_jk, BOA_kl;
    real exp_tor2_ij, exp_tor2_jk, exp_tor2_kl;
    real exp_tor1, exp_tor3_DjDk, exp_tor4_DjDk, exp_tor34_inv;
    real exp_cot2_jk, exp_cot2_ij, exp_cot2_kl;
    real fn10, f11_DjDk, dfn11, fn12;
    real theta_ijk, theta_jkl;
    real sin_ijk, sin_jkl;
    real cos_ijk, cos_jkl;
    real tan_ijk_i, tan_jkl_i;
    real omega, cos_omega, cos2omega, cos3omega;
    rvec dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl;
    real CV, cmn, CEtors1, CEtors2, CEtors3, CEtors4;
    real CEtors5, CEtors6, CEtors7, CEtors8, CEtors9;
    real Cconj, CEconj1, CEconj2, CEconj3;
    real CEconj4, CEconj5, CEconj6, e_tor_, e_con_;
    real CdDelta_j, CdDelta_k, Cdbopi_jk, Cdbo_ij, Cdbo_jk;
    rvec dvec_li, f_i, f_j, f_k;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    type_j = my_atoms[j].type;

    if ( sbp[type_j].fbp_cnt_j > 0 )
    {
        const real p_tor2 = gp_l[23];
        const real p_tor3 = gp_l[24];
        const real p_tor4 = gp_l[25];
        const real p_cot2 = gp_l[27];
        e_tor_ = 0.0;
        e_con_ = 0.0;
        CdDelta_j = 0.0;
        rvec_MakeZero( f_j );

        Delta_j = Delta_boc[j];
        start_j = Start_Index(j, &bond_list);
        end_j = End_Index(j, &bond_list);

        for ( pk = start_j; pk < end_j; ++pk )
        {
            k = BL.nbr[pk];
            type_k = my_atoms[k].type;

            if ( tbp[index_tbp(type_j, type_k, num_atom_types)].fbp_cnt_jk > 0 )
            {
                BOA_jk = BL.BO[pk] - thb_cut;

                /* see if there are any 3-body interactions involving j and k
                 * where j is the central atom. Otherwise there is no point in
                 * trying to form a 4-body interaction out of this neighborhood */
                if ( my_atoms[j].orig_id < my_atoms[k].orig_id
                        && BL.BO[pk] > thb_cut
                        && Num_Entries(pk, &thb_list) > 0 )
                {
                    /* pj points to j on k's list */
                    pj = BL.sym_index[pk];

                    /* do the same check as above:
                     * are there any 3-body interactions
                     * involving k and j where k is the central atom */
                    if ( Num_Entries(pj, &thb_list) > 0 )
                    {
                        Delta_k = Delta_boc[k];
                        r_jk = BL.d[pk];
                        CdDelta_k = 0.0;
                        Cdbopi_jk = 0.0;
                        Cdbo_jk = 0.0;
                        rvec_MakeZero( f_k );

                        start_pk = Start_Index( pk, &thb_list );
                        end_pk = End_Index( pk, &thb_list );
                        start_pj = Start_Index( pj, &thb_list );
                        end_pj = End_Index( pj, &thb_list );        

                        exp_tor2_jk = EXP( -p_tor2 * BOA_jk );
                        exp_cot2_jk = EXP( -p_cot2 * SQR(BOA_jk - 1.5) );
                        exp_tor3_DjDk = EXP( -p_tor3 * (Delta_j + Delta_k) );
                        exp_tor4_DjDk = EXP( p_tor4  * (Delta_j + Delta_k) );
                        exp_tor34_inv = 1.0 / (1.0 + exp_tor3_DjDk + exp_tor4_DjDk);
                        f11_DjDk = (2.0 + exp_tor3_DjDk) * exp_tor34_inv;

                        /* pick i up from j-k interaction where j is the central atom */
                        for ( pi = start_pk; pi < end_pk; ++pi )
                        {
                            i = TBL.thb[pi];
                            type_i = my_atoms[i].type;

                            if ( thbh[index_thbp(type_i, type_j, type_k, num_atom_types)].fbp_cnt_ijk > 0 )
                            {
                                /* pij is pointer to i on j's bond_list */
                                pij = TBL.pthb[pi];

                                if ( BL.BO[pij] > thb_cut )
                                {
                                    r_ij = BL.d[pij];
                                    BOA_ij = BL.BO[pij] - thb_cut;
                                    Cdbo_ij = 0.0;
                                    rvec_MakeZero( f_i );

                                    theta_ijk = TBL.theta[pi];
                                    sin_ijk = SIN( theta_ijk );
                                    cos_ijk = COS( theta_ijk );
//                                    tan_ijk_i = 1.0 / TAN( theta_ijk );
                                    if ( sin_ijk >= 0.0 && sin_ijk <= MIN_SINE )
                                    {
                                        tan_ijk_i = cos_ijk / MIN_SINE;
                                    }
                                    else if ( sin_ijk <= 0.0 && sin_ijk >= -MIN_SINE )
                                    {
                                        tan_ijk_i = cos_ijk / -MIN_SINE;
                                    }
                                    else
                                    {
                                        tan_ijk_i = cos_ijk / sin_ijk;
                                    }

                                    exp_tor2_ij = EXP( -p_tor2 * BOA_ij );
                                    exp_cot2_ij = EXP( -p_cot2 * SQR(BOA_ij -1.5) );

                                    /* pick l up from j-k interaction where k is the central atom */
                                    for ( pl = start_pj; pl < end_pj; ++pl )
                                    {
                                        l = TBL.thb[pl];
                                        /* a pointer to l on k's bond_list! */
                                        plk = TBL.pthb[pl];
                                        type_l = my_atoms[l].type;
                                        four_body_parameters const * const fbp = &fbph[
                                            index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].prm[0];

                                        if ( i != l
                                                && fbph[ index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].cnt > 0
                                                && BL.BO[plk] > thb_cut
                                                && BL.BO[pij] * BL.BO[pk] * BL.BO[plk] > thb_cut )
                                        {
                                            r_kl = BL.d[plk];
                                            BOA_kl = BL.BO[plk] - thb_cut;

                                            theta_jkl = TBL.theta[pl];
                                            sin_jkl = SIN( theta_jkl );
                                            cos_jkl = COS( theta_jkl );
//                                            tan_jkl_i = 1.0 / TAN( theta_jkl );
                                            if ( sin_jkl >= 0.0 && sin_jkl <= MIN_SINE )
                                            {
                                                tan_jkl_i = cos_jkl / MIN_SINE;
                                            }
                                            else if ( sin_jkl <= 0.0 && sin_jkl >= -MIN_SINE )
                                            {
                                                tan_jkl_i = cos_jkl / -MIN_SINE;
                                            }
                                            else
                                            {
                                                tan_jkl_i = cos_jkl / sin_jkl;
                                            }

                                            rvec_ScaledSum( dvec_li, 1.0, my_atoms[i].x, 
                                                    -1.0, my_atoms[l].x );
                                            r_li = norm3d( dvec_li[0], dvec_li[1], dvec_li[2] );                 

                                            /* omega and its derivative */
//                                            cos_omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk],
                                            omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk], r_jk,
                                                    BL.dvec[plk], r_kl, dvec_li, r_li, TBL.theta[pi],
                                                    TBL.dcos_di[pi], TBL.dcos_dj[pi], TBL.dcos_dk[pi],
                                                    TBL.theta[pl], TBL.dcos_di[pl], TBL.dcos_dj[pl], TBL.dcos_dk[pl],
                                                    dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl );

                                            cos_omega = COS( omega );
                                            cos2omega = COS( 2.0 * omega );
                                            cos3omega = COS( 3.0 * omega );
                                            /* end omega calculations */

                                            /* torsion energy */
                                            exp_tor1 = EXP( fbp->p_tor1
                                                    * SQR(2.0 - BL.BO_pi[pk] - f11_DjDk) );
                                            exp_tor2_kl = EXP( -p_tor2 * BOA_kl );
                                            exp_cot2_kl = EXP( -p_cot2 * SQR(BOA_kl - 1.5) );
                                            fn10 = (1.0 - exp_tor2_ij) * (1.0 - exp_tor2_jk) * 
                                                (1.0 - exp_tor2_kl);

                                            CV = 0.5 * ( fbp->V1 * (1.0 + cos_omega)
                                                    + fbp->V2 * exp_tor1 * (1.0 - cos2omega)
                                                    + fbp->V3 * (1.0 + cos3omega) );
//                                            CV = 0.5 * fbp->V1 * (1.0 + cos_omega)
//                                                + fbp->V2 * exp_tor1 * (1.0 - SQR(cos_omega))
//                                                + fbp->V3 * (0.5 + 2.0 * CUBE(cos_omega) - 1.5 * cos_omega);

                                            e_tor_ += fn10 * sin_ijk * sin_jkl * CV;

                                            dfn11 = (-p_tor3 * exp_tor3_DjDk
                                                    + (p_tor3 * exp_tor3_DjDk - p_tor4 * exp_tor4_DjDk)
                                                    * (2.0 + exp_tor3_DjDk) * exp_tor34_inv) * exp_tor34_inv;

                                            CEtors1 = sin_ijk * sin_jkl * CV;

                                            CEtors2 = -fn10 * 2.0 * fbp->p_tor1 * fbp->V2 * exp_tor1
                                                * (2.0 - BL.BO_pi[pk] - f11_DjDk)
                                                * (1.0 - SQR(cos_omega)) * sin_ijk * sin_jkl; 
                                            CEtors3 = CEtors2 * dfn11;

                                            CEtors4 = CEtors1 * p_tor2 * exp_tor2_ij
                                                * (1.0 - exp_tor2_jk) * (1.0 - exp_tor2_kl);
                                            CEtors5 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                                * exp_tor2_jk * (1.0 - exp_tor2_kl);
                                            CEtors6 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                                * (1.0 - exp_tor2_jk) * exp_tor2_kl;

                                            cmn = -fn10 * CV;
                                            CEtors7 = cmn * sin_jkl * tan_ijk_i;
                                            CEtors8 = cmn * sin_ijk * tan_jkl_i;

                                            CEtors9 = fn10 * sin_ijk * sin_jkl
                                                * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
                                                        + 1.5 * fbp->V3 * (cos2omega + 2.0 * SQR(cos_omega)));
//                                            CEtors7 = cmn * sin_jkl * cos_ijk;
//                                            CEtors8 = cmn * sin_ijk * cos_jkl;
//                                            CEtors9 = fn10 * sin_ijk * sin_jkl
//                                                * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
//                                                        + fbp->V3 * (6.0 * SQR(cos_omega) - 1.50));
                                            /* end  of torsion energy */

                                            /* 4-body conjugation energy */
                                            fn12 = exp_cot2_ij * exp_cot2_jk * exp_cot2_kl;
                                            e_con_ += fbp->p_cot1 * fn12
                                                * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                            Cconj = -2.0 * fn12 * fbp->p_cot1 * p_cot2
                                                * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                            CEconj1 = Cconj * (BOA_ij - 1.5);
                                            CEconj2 = Cconj * (BOA_jk - 1.5);
                                            CEconj3 = Cconj * (BOA_kl - 1.5);

                                            CEconj4 = -fbp->p_cot1 * fn12
                                                * (SQR(cos_omega) - 1.0) * sin_jkl * tan_ijk_i;
                                            CEconj5 = -fbp->p_cot1 * fn12
                                                * (SQR(cos_omega) - 1.0) * sin_ijk * tan_jkl_i;
//                                            CEconj4 = -fbp->p_cot1 * fn12
//                                                * (SQR(cos_omega) - 1.0) * sin_jkl * cos_ijk;
//                                            CEconj5 = -fbp->p_cot1 * fn12
//                                                * (SQR(cos_omega) - 1.0) * sin_ijk * cos_jkl;
                                            CEconj6 = 2.0 * fbp->p_cot1 * fn12
                                                * cos_omega * sin_ijk * sin_jkl;
                                            /* end 4-body conjugation energy */

                                            /* forces */
                                            Cdbopi_jk += CEtors2;
                                            CdDelta_j += CEtors3;
                                            CdDelta_k += CEtors3;
                                            Cdbo_ij += (CEtors4 + CEconj1);
                                            Cdbo_jk += (CEtors5 + CEconj2);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                            atomicAdd( &BL.Cdbo[plk], CEtors6 + CEconj3 );
#else
                                            atomicAdd( &BL.Cdbo_tor[plk], CEtors6 + CEconj3 );
#endif

                                            /* dcos_theta_ijk */
                                            rvec_ScaledAdd( f_i, CEtors7 + CEconj4, TBL.dcos_dk[pi] );
                                            rvec_ScaledAdd( f_j, CEtors7 + CEconj4, TBL.dcos_dj[pi] );
                                            rvec_ScaledAdd( f_k, CEtors7 + CEconj4, TBL.dcos_di[pi] );

                                            /* dcos_theta_jkl */
                                            rvec_ScaledAdd( f_j, CEtors8 + CEconj5, TBL.dcos_di[pl] );
                                            rvec_ScaledAdd( f_k, CEtors8 + CEconj5, TBL.dcos_dj[pl] );
#if defined(GPU_KERNEL_ATOMIC)
                                            atomic_rvecScaledAdd( f[l], CEtors8 + CEconj5, TBL.dcos_dk[pl] );
#else
                                            atomic_rvecScaledAdd( BL.f_tor[plk], CEtors8 + CEconj5, TBL.dcos_dk[pl] );
#endif

                                            /* dcos_omega */
                                            rvec_ScaledAdd( f_i, CEtors9 + CEconj6, dcos_omega_di );
                                            rvec_ScaledAdd( f_j, CEtors9 + CEconj6, dcos_omega_dj );
                                            rvec_ScaledAdd( f_k, CEtors9 + CEconj6, dcos_omega_dk );
#if defined(GPU_KERNEL_ATOMIC)
                                            atomic_rvecScaledAdd( f[l], CEtors9 + CEconj6, dcos_omega_dl );
#else
                                            atomic_rvecScaledAdd( BL.f_tor[plk], CEtors9 + CEconj6, dcos_omega_dl );
#endif
                                        } // pl check ends
                                    } // pl loop ends

#if defined(GPU_STREAM_SINGLE_ACCUM)
                                atomicAdd( &BL.Cdbo[pij], Cdbo_ij );
#else
                                atomicAdd( &BL.Cdbo_tor[pij], Cdbo_ij );
#endif
#if defined(GPU_KERNEL_ATOMIC)
                                atomic_rvecAdd( f[i], f_i );
#else
                                atomic_rvecAdd( BL.f_tor[pij], f_i );
#endif
                                } // pi check ends
                            }
                        } // pi loop ends

#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbo[pk], Cdbo_jk );
#else
                        atomicAdd( &BL.Cdbo_tor[pk], Cdbo_jk );
#endif
#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbopi[pk], Cdbopi_jk );
#else
                        BL.Cdbopi_tor[pk] = Cdbopi_jk;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                        atomicAdd( &CdDelta[k], CdDelta_k );
                        atomic_rvecAdd( f[k], f_k );
#else
                        atomicAdd( &BL.CdDelta_tor[pk], CdDelta_k );
                        atomic_rvecAdd( BL.f_tor[pk], f_k );
#endif
                    } // k-j neighbor check ends
                } // j<k && j-k neighbor check ends
            } 
        } // pk loop ends

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
        atomicAdd( &CdDelta[j], CdDelta_j );
        atomic_rvecAdd( f[j], f_j );
#else
        CdDelta[j] += CdDelta_j;
        rvec_Add( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_tor_g, (double) e_tor_ );
        atomicAdd( (double *) e_con_g, (double) e_con_ );
#else
        e_tor_g[j] = e_tor_;
        e_con_g[j] = e_con_;
#endif
    }

#undef BL
#undef TBL
}


GPU_GLOBAL void k_torsion_angles_part1_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        four_body_header const * const fbph, real thb_cut,
        const reax_list bond_list, const reax_list thb_list,
        real const * const Delta_boc, real * const CdDelta,
        rvec * const f, int n, int num_atom_types, 
        real * const e_tor_g, real * const e_con_g,
        int const * const thb_total )
{
    /* three-body list too small (deferred size check): do nothing,
     * all ranks compute the step again with a larger list (Repeat_Step) */
    if ( *thb_total > thb_list.max_intrs )
    {
        return;
    }

    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_d[];
    int i, j, k, l, pi, pj, pk, pl, pij, plk, thread_id, warp_id, lane_id, itr, m, num_pi, num_pl;
    int type_i, type_j, type_k, type_l;
    int start_j, end_j;
    int start_pj, end_pj, start_pk, end_pk;
    int nb, base, cnt, pre, tmp, total, nbc, bsel, off, b, eb, cb, sh;
    real Delta_j, Delta_k;
    real r_ij, r_jk, r_kl, r_li;
    real BOA_ij, BOA_jk, BOA_kl;
    real exp_tor2_ij, exp_tor2_jk, exp_tor2_kl;
    real exp_tor1, exp_tor3_DjDk, exp_tor4_DjDk, exp_tor34_inv;
    real exp_cot2_jk, exp_cot2_ij, exp_cot2_kl;
    real fn10, f11_DjDk, dfn11, fn12;
    real theta_ijk, theta_jkl;
    real sin_ijk, sin_jkl;
    real cos_ijk, cos_jkl;
    real tan_ijk_i, tan_jkl_i;
    real omega, cos_omega, cos2omega, cos3omega;
    rvec dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl;
    real CV, cmn, CEtors1, CEtors2, CEtors3, CEtors4;
    real CEtors5, CEtors6, CEtors7, CEtors8, CEtors9;
    real Cconj, CEconj1, CEconj2, CEconj3;
    real CEconj4, CEconj5, CEconj6, e_tor_, e_con_;
    real CdDelta_j, CdDelta_k, Cdbopi_jk, Cdbo_ij, Cdbo_jk;
    rvec dvec_li, f_i, f_j, f_k;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* all threads within a warp are assigned the interactions
     * for a unique atom */
    j = thread_id / warpSize;

    if ( j >= n )
    {
        return;
    }

    type_j = my_atoms[j].type;

    if ( sbp[type_j].fbp_cnt_j > 0 )
    {
        warp_id = threadIdx.x / warpSize;
        lane_id = thread_id % warpSize;
        real const p_tor2 = gp_l[23];
        real const p_tor3 = gp_l[24];
        real const p_tor4 = gp_l[25];
        real const p_cot2 = gp_l[27];
        e_tor_ = 0.0;
        e_con_ = 0.0;
        CdDelta_j = 0.0;
        rvec_MakeZero( f_j );

        Delta_j = Delta_boc[j];
        start_j = Start_Index(j, &bond_list);
        end_j = End_Index(j, &bond_list);

        nb = end_j - start_j;

        /* the bonds of atom j in chunks of one warp: lane b first counts the
         * (i, l) pairs of bond pk = start_j + base + b, then the lanes are
         * spread over all pairs of all these bonds, so a lane is idle only
         * in the last pass */
        for ( base = 0; base < nb; base += warpSize )
        {
            cnt = 0;

            if ( base + lane_id < nb )
            {
                pk = start_j + base + lane_id;
                k = BL.nbr[pk];
                type_k = my_atoms[k].type;

                /* j < k, and 3-body interactions exist with j and with k
                 * as the central atom */
                if ( tbp[index_tbp(type_j, type_k, num_atom_types)].fbp_cnt_jk > 0
                        && my_atoms[j].orig_id < my_atoms[k].orig_id
                        && BL.BO[pk] > thb_cut )
                {
                    cnt = Num_Entries( pk, &thb_list )
                        * Num_Entries( BL.sym_index[pk], &thb_list );
                }
            }

            /* prefix sum of the pair counts over the lanes */
            pre = cnt;
            for ( sh = 1; sh < warpSize; sh <<= 1 )
            {
                tmp = __shfl_up_sync( FULL_LANE_MASK, pre, sh );
                if ( lane_id >= sh )
                {
                    pre += tmp;
                }
            }
            total = __shfl_sync( FULL_LANE_MASK, pre, warpSize - 1 );
            pre -= cnt;
            nbc = (nb - base < warpSize) ? nb - base : warpSize;

            for ( itr = 0, m = lane_id; itr < (total + warpSize - 1) / warpSize;
                    ++itr, m += warpSize )
            {
                /* the bond this lane's pair m belongs to */
                bsel = -1;
                off = 0;
                for ( b = 0; b < nbc; ++b )
                {
                    eb = __shfl_sync( FULL_LANE_MASK, pre, b );
                    cb = __shfl_sync( FULL_LANE_MASK, cnt, b );
                    if ( m >= eb && m < eb + cb )
                    {
                        bsel = b;
                        off = m - eb;
                    }
                }

                if ( bsel < 0 )
                {
                    continue;
                }

                pk = start_j + base + bsel;
                k = BL.nbr[pk];
                type_k = my_atoms[k].type;
                /* pj points to j on k's list */
                pj = BL.sym_index[pk];
                BOA_jk = BL.BO[pk] - thb_cut;
                Delta_k = Delta_boc[k];
                r_jk = BL.d[pk];
                rvec_MakeZero( f_k );

                start_pk = Start_Index( pk, &thb_list );
                start_pj = Start_Index( pj, &thb_list );
                end_pj = End_Index( pj, &thb_list );
                num_pl = end_pj - start_pj;

                exp_tor2_jk = EXP( -p_tor2 * BOA_jk );
                exp_cot2_jk = EXP( -p_cot2 * SQR(BOA_jk - 1.5) );
                exp_tor3_DjDk = EXP( -p_tor3 * (Delta_j + Delta_k) );
                exp_tor4_DjDk = EXP( p_tor4  * (Delta_j + Delta_k) );
                exp_tor34_inv = 1.0 / (1.0 + exp_tor3_DjDk + exp_tor4_DjDk);
                f11_DjDk = (2.0 + exp_tor3_DjDk) * exp_tor34_inv;

                /* i from the j-k interaction where j is the central atom,
                 * l from the j-k interaction where k is the central atom */
                pi = start_pk + off / num_pl;
                pl = start_pj + off % num_pl;

                            /* pij is pointer to i on j's bond_list */
                            pij = TBL.pthb[pi];
                            i = TBL.thb[pi];
                            type_i = my_atoms[i].type;

                            if ( thbh[index_thbp(type_i, type_j, type_k, num_atom_types)].fbp_cnt_ijk > 0 )
                            {

                                if ( BL.BO[pij] > thb_cut )
                                {
                                    r_ij = BL.d[pij];
                                    BOA_ij = BL.BO[pij] - thb_cut;
                                    Cdbo_ij = 0.0;
                                    rvec_MakeZero( f_i );

                                    theta_ijk = TBL.theta[pi];
                                    sin_ijk = SIN( theta_ijk );
                                    cos_ijk = COS( theta_ijk );
//                                    tan_ijk_i = 1.0 / TAN( theta_ijk );
                                    if ( sin_ijk >= 0.0 && sin_ijk <= MIN_SINE )
                                    {
                                        tan_ijk_i = cos_ijk / MIN_SINE;
                                    }
                                    else if ( sin_ijk <= 0.0 && sin_ijk >= -MIN_SINE )
                                    {
                                        tan_ijk_i = cos_ijk / -MIN_SINE;
                                    }
                                    else
                                    {
                                        tan_ijk_i = cos_ijk / sin_ijk;
                                    }

                                    exp_tor2_ij = EXP( -p_tor2 * BOA_ij );
                                    exp_cot2_ij = EXP( -p_cot2 * SQR(BOA_ij -1.5) );

                                    /* pick l up from j-k interaction where k is the central atom */
                                    /* l is fixed by this lane's (i, l) pair */
                                    {
                                        if ( pl < end_pj )
                                        {
                                            l = TBL.thb[pl];
                                            /* a pointer to l on k's bond_list! */
                                            plk = TBL.pthb[pl];
                                            type_l = my_atoms[l].type;
                                            four_body_parameters const * const fbp = &fbph[
                                                index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].prm[0];

                                            if ( i != l
                                                    && fbph[ index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].cnt > 0
                                                    && BL.BO[plk] > thb_cut
                                                    && BL.BO[pij] * BL.BO[pk] * BL.BO[plk] > thb_cut )
                                            {
                                                r_kl = BL.d[plk];
                                                BOA_kl = BL.BO[plk] - thb_cut;

                                                theta_jkl = TBL.theta[pl];
                                                sin_jkl = SIN( theta_jkl );
                                                cos_jkl = COS( theta_jkl );
                                                //tan_jkl_i = 1.0 / TAN( theta_jkl );
                                                if ( sin_jkl >= 0.0 && sin_jkl <= MIN_SINE )
                                                {
                                                    tan_jkl_i = cos_jkl / MIN_SINE;
                                                }
                                                else if ( sin_jkl <= 0.0 && sin_jkl >= -MIN_SINE )
                                                {
                                                    tan_jkl_i = cos_jkl / -MIN_SINE;
                                                }
                                                else
                                                {
                                                    tan_jkl_i = cos_jkl / sin_jkl;
                                                }

                                                rvec_ScaledSum( dvec_li, 1.0, my_atoms[i].x, 
                                                        -1.0, my_atoms[l].x );
                                                r_li = norm3d( dvec_li[0], dvec_li[1], dvec_li[2] );                 

                                                /* omega and its derivative */
//                                                cos_omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk],
                                                /* angle derivatives of i-j-k (j central) and j-k-l (k central),
                                                 * recomputed here instead of read from the three-body list */
                                                rvec tdi, tdj, tdk, udi, udj, udk;
                                                Calculate_dCos_Theta( BL.dvec[pk], BL.d[pk], BL.dvec[pij], BL.d[pij],
                                                        &tdi, &tdj, &tdk );
                                                Calculate_dCos_Theta( BL.dvec[pj], BL.d[pj], BL.dvec[plk], BL.d[plk],
                                                        &udi, &udj, &udk );

                                                omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk], r_jk,
                                                        BL.dvec[plk], r_kl, dvec_li, r_li, TBL.theta[pi],
                                                        tdi, tdj, tdk,
                                                        TBL.theta[pl], udi, udj, udk,
                                                        dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl );

                                                cos_omega = COS( omega );
                                                cos2omega = COS( 2.0 * omega );
                                                cos3omega = COS( 3.0 * omega );
                                                /* end omega calculations */

                                                /* torsion energy */
                                                exp_tor1 = EXP( fbp->p_tor1
                                                        * SQR(2.0 - BL.BO_pi[pk] - f11_DjDk) );
                                                exp_tor2_kl = EXP( -p_tor2 * BOA_kl );
                                                exp_cot2_kl = EXP( -p_cot2 * SQR(BOA_kl - 1.5) );
                                                fn10 = (1.0 - exp_tor2_ij) * (1.0 - exp_tor2_jk) * 
                                                    (1.0 - exp_tor2_kl);

                                                CV = 0.5 * ( fbp->V1 * (1.0 + cos_omega)
                                                        + fbp->V2 * exp_tor1 * (1.0 - cos2omega)
                                                        + fbp->V3 * (1.0 + cos3omega) );
//                                                CV = 0.5 * fbp->V1 * (1.0 + cos_omega)
//                                                    + fbp->V2 * exp_tor1 * (1.0 - SQR(cos_omega))
//                                                    + fbp->V3 * (0.5 + 2.0 * CUBE(cos_omega) - 1.5 * cos_omega);

                                                e_tor_ += fn10 * sin_ijk * sin_jkl * CV;

                                                dfn11 = (-p_tor3 * exp_tor3_DjDk
                                                        + (p_tor3 * exp_tor3_DjDk - p_tor4 * exp_tor4_DjDk)
                                                        * (2.0 + exp_tor3_DjDk) * exp_tor34_inv) * exp_tor34_inv;

                                                CEtors1 = sin_ijk * sin_jkl * CV;

                                                CEtors2 = -fn10 * 2.0 * fbp->p_tor1 * fbp->V2 * exp_tor1
                                                    * (2.0 - BL.BO_pi[pk] - f11_DjDk)
                                                    * (1.0 - SQR(cos_omega)) * sin_ijk * sin_jkl; 
                                                CEtors3 = CEtors2 * dfn11;

                                                CEtors4 = CEtors1 * p_tor2 * exp_tor2_ij
                                                    * (1.0 - exp_tor2_jk) * (1.0 - exp_tor2_kl);
                                                CEtors5 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                                    * exp_tor2_jk * (1.0 - exp_tor2_kl);
                                                CEtors6 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                                    * (1.0 - exp_tor2_jk) * exp_tor2_kl;

                                                cmn = -fn10 * CV;
                                                CEtors7 = cmn * sin_jkl * tan_ijk_i;
                                                CEtors8 = cmn * sin_ijk * tan_jkl_i;

                                                CEtors9 = fn10 * sin_ijk * sin_jkl
                                                    * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
                                                            + 1.5 * fbp->V3 * (cos2omega + 2.0 * SQR(cos_omega)));
//                                                CEtors7 = cmn * sin_jkl * cos_ijk;
//                                                CEtors8 = cmn * sin_ijk * cos_jkl;
//                                                CEtors9 = fn10 * sin_ijk * sin_jkl
//                                                    * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
//                                                            + fbp->V3 * (6.0 * SQR(cos_omega) - 1.50));
                                                /* end  of torsion energy */

                                                /* 4-body conjugation energy */
                                                fn12 = exp_cot2_ij * exp_cot2_jk * exp_cot2_kl;
                                                e_con_ += fbp->p_cot1 * fn12
                                                    * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                                Cconj = -2.0 * fn12 * fbp->p_cot1 * p_cot2
                                                    * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                                CEconj1 = Cconj * (BOA_ij - 1.5);
                                                CEconj2 = Cconj * (BOA_jk - 1.5);
                                                CEconj3 = Cconj * (BOA_kl - 1.5);

                                                CEconj4 = -fbp->p_cot1 * fn12
                                                    * (SQR(cos_omega) - 1.0) * sin_jkl * tan_ijk_i;
                                                CEconj5 = -fbp->p_cot1 * fn12
                                                    * (SQR(cos_omega) - 1.0) * sin_ijk * tan_jkl_i;
//                                                CEconj4 = -fbp->p_cot1 * fn12
//                                                    * (SQR(cos_omega) - 1.0) * sin_jkl * cos_ijk;
//                                                CEconj5 = -fbp->p_cot1 * fn12
//                                                    * (SQR(cos_omega) - 1.0) * sin_ijk * cos_jkl;
                                                CEconj6 = 2.0 * fbp->p_cot1 * fn12
                                                    * cos_omega * sin_ijk * sin_jkl;
                                                /* end 4-body conjugation energy */

                                                /* forces */
                                                Cdbopi_jk = CEtors2;
                                                CdDelta_j += CEtors3;
                                                CdDelta_k = CEtors3;
                                                Cdbo_ij += (CEtors4 + CEconj1);
                                                Cdbo_jk = (CEtors5 + CEconj2);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                                atomicAdd( &BL.Cdbo[plk], CEtors6 + CEconj3 );
#else
                                                atomicAdd( &BL.Cdbo_tor[plk], CEtors6 + CEconj3 );
#endif

                                                /* dcos_theta_ijk */
                                                rvec_ScaledAdd( f_i, CEtors7 + CEconj4, tdk );
                                                rvec_ScaledAdd( f_j, CEtors7 + CEconj4, tdj );
                                                rvec_ScaledAdd( f_k, CEtors7 + CEconj4, tdi );

                                                /* dcos_theta_jkl */
                                                rvec_ScaledAdd( f_j, CEtors8 + CEconj5, udi );
                                                rvec_ScaledAdd( f_k, CEtors8 + CEconj5, udj );
#if defined(GPU_KERNEL_ATOMIC)
                                                atomic_rvecScaledAdd( f[l], CEtors8 + CEconj5, udk );
#else
                                                atomic_rvecScaledAdd( BL.f_tor[plk], CEtors8 + CEconj5, udk );
#endif

                                                /* dcos_omega */
                                                rvec_ScaledAdd( f_i, CEtors9 + CEconj6, dcos_omega_di );
                                                rvec_ScaledAdd( f_j, CEtors9 + CEconj6, dcos_omega_dj );
                                                rvec_ScaledAdd( f_k, CEtors9 + CEconj6, dcos_omega_dk );
#if defined(GPU_KERNEL_ATOMIC)
                                                atomic_rvecScaledAdd( f[l], CEtors9 + CEconj6, dcos_omega_dl );
#else
                                                atomic_rvecScaledAdd( BL.f_tor[plk], CEtors9 + CEconj6, dcos_omega_dl );
#endif

#if defined(GPU_STREAM_SINGLE_ACCUM)
                                                atomicAdd( &BL.Cdbo[pij], Cdbo_ij );
#else
                                                atomicAdd( &BL.Cdbo_tor[pij], Cdbo_ij );
#endif
#if defined(GPU_KERNEL_ATOMIC)
                                                atomic_rvecAdd( f[i], f_i );
#else
                                                atomic_rvecAdd( BL.f_tor[pij], f_i );
#endif
                                                /* bond j-k and atom k: one lane per torsion, so add directly */
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                                atomicAdd( &BL.Cdbo[pk], Cdbo_jk );
                                                atomicAdd( &BL.Cdbopi[pk], Cdbopi_jk );
#else
                                                atomicAdd( &BL.Cdbo_tor[pk], Cdbo_jk );
                                                atomicAdd( &BL.Cdbopi_tor[pk], Cdbopi_jk );
#endif
#if defined(GPU_KERNEL_ATOMIC)
                                                atomicAdd( &CdDelta[k], CdDelta_k );
                                                atomic_rvecAdd( f[k], f_k );
#else
                                                atomicAdd( &BL.CdDelta_tor[pk], CdDelta_k );
                                                atomic_rvecAdd( BL.f_tor[pk], f_k );
#endif
                                            } // pl check ends
                                        }

                                    } // pl loop ends

                                } // pi check ends
                            }
                        } // pi loop ends
        } // bond chunk loop ends

        CdDelta_j = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CdDelta_j);
        f_j[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[0]);
        f_j[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[1]);
        f_j[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[2]);
        e_tor_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_tor_);
        e_con_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_con_);

        if ( lane_id == 0 )
        {
#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
            atomicAdd( &CdDelta[j], CdDelta_j );
            atomic_rvecAdd( f[j], f_j );
#else
            CdDelta[j] += CdDelta_j;
            rvec_Add( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
            atomicAdd( (double *) e_tor_g, (double) e_tor_ );
            atomicAdd( (double *) e_con_g, (double) e_con_ );
#else
            e_tor_g[j] = e_tor_;
            e_con_g[j] = e_con_;
#endif
        }
    }

#undef BL
}


#if defined(GPU_KERNEL_ATOMIC) && !defined(GPU_STREAM_SINGLE_ACCUM) && !defined(GPU_ATOMIC_EV)
/* lanes per atom in k_torsion_angles_list (logical warps, see gpu_helpers.h) */
#ifndef LW_TOR_LIST
  #define LW_TOR_LIST LW_SHORT_LIST(32)
#endif


GPU_DEVICE static inline int Tor_Owner_Lane( int excl, int t )
{
    int lo, step, e;

    /* largest lane s with excl_s <= t (excl is nondecreasing over the lanes) */
    lo = 0;
    for ( step = LW_TOR_LIST / 2; step > 0; step >>= 1 )
    {
        e = lw_shfl<LW_TOR_LIST>( excl, lo + step );
        if ( e <= t )
        {
            lo += step;
        }
    }

    return lo;
}


/* List part of the packed torsion kernels: one warp per atom j. The torsions that
 * pass all cutoffs are appended to a packed record array (j, pk, pi, pl);
 * k_torsion_angles_quads then computes them with one thread per torsion, so that
 * no lane idles through the torsion math. The warp walks the (bond j-k, row i,
 * column l) triples of atom j with all lanes busy: the pair counts of the bonds
 * are joined by a warp scan and each lane takes one triple per round (owner bond
 * found by Tor_Owner_Lane, step 69). With a layout that has no room (capacities 0)
 * the kernel only counts. */
GPU_GLOBAL void k_torsion_angles_list( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        three_body_header const * const thbh, four_body_header const * const fbph,
        real thb_cut, const reax_list bond_list, const reax_list thb_list,
        int n, int num_atom_types, real * const e_tor_g, real * const e_con_g,
        int const * const thb_total, int * const rec_cnt, int * const rec_j,
        int * const rec_pk, int * const rec_pi, int * const rec_pl, rec_layout rec_lay,
        int smooth )
{
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)
    /* three-body list too small (deferred size check): do nothing,
     * all ranks compute the step again with a larger list (Repeat_Step) */
    if ( *thb_total > thb_list.max_intrs )
    {
        return;
    }

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = thread_id / LW_TOR_LIST;

    if ( j >= n )
    {
        return;
    }

    const int lane_id = thread_id % LW_TOR_LIST;

    /* per-atom energies are summed by the torsion kernel with atomic adds */
    if ( lane_id == 0 )
    {
        e_tor_g[j] = 0.0;
        e_con_g[j] = 0.0;
    }

    const int type_j = my_atoms[j].type;

    if ( sbp[type_j].fbp_cnt_j <= 0 )
    {
        return;
    }

    const int start_j = Start_Index( j, &bond_list );
    const int nb = End_Index( j, &bond_list ) - start_j;

    for ( int base = 0; base < nb; base += LW_TOR_LIST )
    {
        int pk = 0, np_i = 0, np_l = 0, start_pk = 0, start_pj = 0, type_k = 0;

        if ( base + lane_id < nb )
        {
            pk = start_j + base + lane_id;
            const int k = BL.nbr[pk];
            type_k = my_atoms[k].type;

            /* j < k, and 3-body interactions exist with j and with k
             * as the central atom */
            if ( tbp[index_tbp(type_j, type_k, num_atom_types)].fbp_cnt_jk > 0
                    && my_atoms[j].orig_id < my_atoms[k].orig_id
                    && BL.BO[pk] > thb_cut )
            {
                const int pj = BL.sym_index[pk];

                start_pk = Start_Index( pk, &thb_list );
                np_i = Num_Entries( pk, &thb_list );
                start_pj = Start_Index( pj, &thb_list );
                np_l = Num_Entries( pj, &thb_list );
                if ( np_l <= 0 )
                {
                    np_i = 0;
                }
            }
        }

        /* join the pair counts of the bonds of this round */
        const int cnt = np_i * np_l;
        int incl = cnt;
        for ( int s = 1; s < LW_TOR_LIST; s <<= 1 )
        {
            const int v = lw_shfl_up<LW_TOR_LIST>( incl, s );
            if ( lane_id >= s )
            {
                incl += v;
            }
        }
        const int excl = incl - cnt;
        const int total = lw_shfl<LW_TOR_LIST>( incl, LW_TOR_LIST - 1 );

        for ( int t0 = 0; t0 < total; t0 += LW_TOR_LIST )
        {
            const int t = t0 + lane_id;
            const int src = Tor_Owner_Lane( excl, t );
            const int o_pk = lw_shfl<LW_TOR_LIST>( pk, src );
            const int o_np_l = lw_shfl<LW_TOR_LIST>( np_l, src );
            const int o_start_pk = lw_shfl<LW_TOR_LIST>( start_pk, src );
            const int o_start_pj = lw_shfl<LW_TOR_LIST>( start_pj, src );
            const int o_type_k = lw_shfl<LW_TOR_LIST>( type_k, src );
            const int o_excl = lw_shfl<LW_TOR_LIST>( excl, src );
            int hit = 0, pi = 0, pl = 0;

            if ( t < total )
            {
                const int r = t - o_excl;
                const int ci = r / o_np_l;
                const int cl = r - ci * o_np_l;

                pi = o_start_pk + ci;
                /* pij is pointer to i on j's bond_list */
                const int pij = TBL.pthb[pi];
                const int i = TBL.thb[pi];
                const int type_i = my_atoms[i].type;

                if ( thbh[index_thbp(type_i, type_j, o_type_k, num_atom_types)].fbp_cnt_ijk > 0
                        && BL.BO[pij] > thb_cut )
                {
                    pl = o_start_pj + cl;
                    const int l = TBL.thb[pl];
                    /* a pointer to l on k's bond_list! */
                    const int plk = TBL.pthb[pl];
                    const int type_l = my_atoms[l].type;

                    if ( i != l
                            && fbph[ index_fbp(type_i, type_j, o_type_k, type_l, num_atom_types) ].cnt > 0
                            && BL.BO[plk] > thb_cut
                            && (smooth > 0 || BL.BO[pij] * BL.BO[o_pk] * BL.BO[plk] > thb_cut) )
                    {
                        hit = 1;
                    }
                }
            }

            const lane_mask_t en = lw_ballot<LW_TOR_LIST>( hit == 1 );

            if ( en != 0 )
            {
                const int r = rec_append<LW_TOR_LIST>( rec_lay, rec_cnt, en, lane_id, hit == 1 );

                if ( r >= 0 )
                {
                    rec_j[r] = j;
                    rec_pk[r] = o_pk;
                    rec_pi[r] = pi;
                    rec_pl[r] = pl;
                }
            }
        }
    }
#undef BL
}


/* Energy and forces of the torsions recorded by k_torsion_angles_list, one thread
 * per torsion; all sums go through atomic adds. */
#ifndef LB_TORQ
#define LB_TORQ (2)
#endif

GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_TORQ) k_torsion_angles_quads( reax_atom const * const my_atoms,
        real const * const gp_l, four_body_header const * const fbph, real thb_cut,
        const reax_list bond_list, const reax_list thb_list,
        real const * const Delta_boc, real * const CdDelta, rvec * const f,
        int num_atom_types, real * const e_tor_g, real * const e_con_g,
        int const * const rec_cnt, int const * const rec_j, int const * const rec_pk,
        int const * const rec_pi, int const * const rec_pl, rec_layout rec_lay, int nthreads,
        int f_soa, int upd, int smooth )
{
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)
    const rec_range rr = rec_thread_range( rec_lay, rec_cnt, nthreads );
    real const p_tor2 = gp_l[23];
    real const p_tor3 = gp_l[24];
    real const p_tor4 = gp_l[25];
    real const p_cot2 = gp_l[27];

    for ( int q = rr.first; q < rr.num; q += rr.stride )
    {
        const int r = rr.off + q;
        const int j = rec_j[r];
        const int pk = rec_pk[r];
        const int pi = rec_pi[r];
        const int pl = rec_pl[r];
        const int k = BL.nbr[pk];
        /* pj points to j on k's list */
        const int pj = BL.sym_index[pk];
        /* pij is pointer to i on j's bond_list, plk to l on k's bond_list */
        const int pij = TBL.pthb[pi];
        const int i = TBL.thb[pi];
        const int plk = TBL.pthb[pl];
        const int l = TBL.thb[pl];
        const int type_i = my_atoms[i].type;
        const int type_j = my_atoms[j].type;
        const int type_k = my_atoms[k].type;
        const int type_l = my_atoms[l].type;
        four_body_parameters const * const fbp = &fbph[
            index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].prm[0];
        const real BOA_jk = BL.BO[pk] - thb_cut;
        const real BOA_ij = BL.BO[pij] - thb_cut;
        const real BOA_kl = BL.BO[plk] - thb_cut;
        const real Delta_j = Delta_boc[j];
        const real Delta_k = Delta_boc[k];
        const real r_jk = BL.d[pk];
        const real r_ij = BL.d[pij];
        const real r_kl = BL.d[plk];
        real tan_ijk_i, tan_jkl_i;
        rvec dvec_li, f_i, f_j, f_k, f_l;
        rvec dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl;

        const real exp_tor2_jk = EXP( -p_tor2 * BOA_jk );
        const real exp_cot2_jk = EXP( -p_cot2 * SQR(BOA_jk - 1.5) );
        const real exp_tor3_DjDk = EXP( -p_tor3 * (Delta_j + Delta_k) );
        const real exp_tor4_DjDk = EXP( p_tor4  * (Delta_j + Delta_k) );
        const real exp_tor34_inv = 1.0 / (1.0 + exp_tor3_DjDk + exp_tor4_DjDk);
        const real f11_DjDk = (2.0 + exp_tor3_DjDk) * exp_tor34_inv;

        const real theta_ijk = TBL.theta[pi];
        const real sin_ijk = SIN( theta_ijk );
        const real cos_ijk = COS( theta_ijk );
        if ( sin_ijk >= 0.0 && sin_ijk <= MIN_SINE )
        {
            tan_ijk_i = cos_ijk / MIN_SINE;
        }
        else if ( sin_ijk <= 0.0 && sin_ijk >= -MIN_SINE )
        {
            tan_ijk_i = cos_ijk / -MIN_SINE;
        }
        else
        {
            tan_ijk_i = cos_ijk / sin_ijk;
        }

        const real exp_tor2_ij = EXP( -p_tor2 * BOA_ij );
        const real exp_cot2_ij = EXP( -p_cot2 * SQR(BOA_ij -1.5) );

        const real theta_jkl = TBL.theta[pl];
        const real sin_jkl = SIN( theta_jkl );
        const real cos_jkl = COS( theta_jkl );
        if ( sin_jkl >= 0.0 && sin_jkl <= MIN_SINE )
        {
            tan_jkl_i = cos_jkl / MIN_SINE;
        }
        else if ( sin_jkl <= 0.0 && sin_jkl >= -MIN_SINE )
        {
            tan_jkl_i = cos_jkl / -MIN_SINE;
        }
        else
        {
            tan_jkl_i = cos_jkl / sin_jkl;
        }

        rvec_ScaledSum( dvec_li, 1.0, my_atoms[i].x,
                -1.0, my_atoms[l].x );
        const real r_li = norm3d( dvec_li[0], dvec_li[1], dvec_li[2] );

        /* omega and its derivative; the angle derivatives of i-j-k (j central) and
         * j-k-l (k central) are recomputed here instead of read from the three-body list */
        rvec tdi, tdj, tdk, udi, udj, udk;
        Calculate_dCos_Theta( BL.dvec[pk], BL.d[pk], BL.dvec[pij], BL.d[pij],
                &tdi, &tdj, &tdk );
        Calculate_dCos_Theta( BL.dvec[pj], BL.d[pj], BL.dvec[plk], BL.d[plk],
                &udi, &udj, &udk );
        const real omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk], r_jk,
                BL.dvec[plk], r_kl, dvec_li, r_li, theta_ijk,
                tdi, tdj, tdk,
                theta_jkl, udi, udj, udk,
                dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl );
        const real cos_omega = COS( omega );
        const real cos2omega = COS( 2.0 * omega );
        const real cos3omega = COS( 3.0 * omega );

        /* torsion energy */
        const real exp_tor1 = EXP( fbp->p_tor1
                * SQR(2.0 - BL.BO_pi[pk] - f11_DjDk) );
        const real exp_tor2_kl = EXP( -p_tor2 * BOA_kl );
        const real exp_cot2_kl = EXP( -p_cot2 * SQR(BOA_kl - 1.5) );
        const real fn10 = (1.0 - exp_tor2_ij) * (1.0 - exp_tor2_jk) *
            (1.0 - exp_tor2_kl);

        const real CV = 0.5 * ( fbp->V1 * (1.0 + cos_omega)
                + fbp->V2 * exp_tor1 * (1.0 - cos2omega)
                + fbp->V3 * (1.0 + cos3omega) );

        /* 2020 paper: the product of the bending sines enters to the third power */
        real hs1, hs2, s3_ijk, s3_jkl;
        if ( smooth >= REAXFF_SMOOTH_TAPER_2020 )
        {
            s3_ijk = sin_ijk * sin_ijk * sin_ijk;
            s3_jkl = sin_jkl * sin_jkl * sin_jkl;
            hs1 = s3_ijk;
            hs2 = s3_jkl;
        }
        else
        {
            s3_ijk = 0.0;
            s3_jkl = 0.0;
            hs1 = sin_ijk;
            hs2 = sin_jkl;
        }

        /* two separate factors: options 0 and 1 keep the v3.3 order of operations */
        real e_tor_ = fn10 * hs1 * hs2 * CV;

        const real dfn11 = (-p_tor3 * exp_tor3_DjDk
                + (p_tor3 * exp_tor3_DjDk - p_tor4 * exp_tor4_DjDk)
                * (2.0 + exp_tor3_DjDk) * exp_tor34_inv) * exp_tor34_inv;

        const real CEtors1 = hs1 * hs2 * CV;

        real CEtors2 = -fn10 * 2.0 * fbp->p_tor1 * fbp->V2 * exp_tor1
            * (2.0 - BL.BO_pi[pk] - f11_DjDk)
            * (1.0 - SQR(cos_omega)) * hs1 * hs2;
        real CEtors3 = CEtors2 * dfn11;

        real CEtors4 = CEtors1 * p_tor2 * exp_tor2_ij
            * (1.0 - exp_tor2_jk) * (1.0 - exp_tor2_kl);
        real CEtors5 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
            * exp_tor2_jk * (1.0 - exp_tor2_kl);
        real CEtors6 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
            * (1.0 - exp_tor2_jk) * exp_tor2_kl;

        const real cmn = -fn10 * CV;
        real CEtors7, CEtors8;
        if ( smooth >= REAXFF_SMOOTH_TAPER_2020 )
        {
            /* d (s1 s2)^3 / d cos1 = -3 s1 s2^3 cos1 */
            CEtors7 = 3.0 * cmn * sin_ijk * s3_jkl * cos_ijk;
            CEtors8 = 3.0 * cmn * s3_ijk * sin_jkl * cos_jkl;
        }
        else
        {
            CEtors7 = cmn * sin_jkl * tan_ijk_i;
            CEtors8 = cmn * sin_ijk * tan_jkl_i;
        }
        real CEtors9 = fn10 * hs1 * hs2
            * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
                    + 1.5 * fbp->V3 * (cos2omega + 2.0 * SQR(cos_omega)));

        /* 4-body conjugation energy */
        const real fn12 = exp_cot2_ij * exp_cot2_jk * exp_cot2_kl;
        real e_con_ = fbp->p_cot1 * fn12
            * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

        const real Cconj = -2.0 * fn12 * fbp->p_cot1 * p_cot2
            * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

        real CEconj1 = Cconj * (BOA_ij - 1.5);
        real CEconj2 = Cconj * (BOA_jk - 1.5);
        real CEconj3 = Cconj * (BOA_kl - 1.5);

        real CEconj4 = -fbp->p_cot1 * fn12
            * (SQR(cos_omega) - 1.0) * sin_jkl * tan_ijk_i;
        real CEconj5 = -fbp->p_cot1 * fn12
            * (SQR(cos_omega) - 1.0) * sin_ijk * tan_jkl_i;
        real CEconj6 = 2.0 * fbp->p_cot1 * fn12
            * cos_omega * sin_ijk * sin_jkl;

        /* smooth variants: torsion and conjugation terms times
         * S(BO_ij) S(BO_jk) S(BO_kl), S rising from thb_cut to 4 thb_cut */
        if ( smooth > 0 )
        {
            real dS_ij, dS_jk, dS_kl;
            const real S_ij = Smooth_BO_Taper( BL.BO[pij], thb_cut, &dS_ij );
            const real S_jk = Smooth_BO_Taper( BL.BO[pk], thb_cut, &dS_jk );
            const real S_kl = Smooth_BO_Taper( BL.BO[plk], thb_cut, &dS_kl );
            const real T = S_ij * S_jk * S_kl;
            const real e_sum = e_tor_ + e_con_;

            e_tor_ *= T;
            e_con_ *= T;
            CEtors2 *= T;
            CEtors3 *= T;
            CEtors4 = CEtors4 * T + e_sum * dS_ij * S_jk * S_kl;
            CEtors5 = CEtors5 * T + e_sum * S_ij * dS_jk * S_kl;
            CEtors6 = CEtors6 * T + e_sum * S_ij * S_jk * dS_kl;
            CEtors7 *= T;
            CEtors8 *= T;
            CEtors9 *= T;
            CEconj1 *= T;
            CEconj2 *= T;
            CEconj3 *= T;
            CEconj4 *= T;
            CEconj5 *= T;
            CEconj6 *= T;
        }

        /* forces */
        rvec_MakeZero( f_i );
        rvec_MakeZero( f_j );
        rvec_MakeZero( f_k );
        rvec_MakeZero( f_l );

        /* dcos_theta_ijk */
        rvec_ScaledAdd( f_i, CEtors7 + CEconj4, tdk );
        rvec_ScaledAdd( f_j, CEtors7 + CEconj4, tdj );
        rvec_ScaledAdd( f_k, CEtors7 + CEconj4, tdi );

        /* dcos_theta_jkl */
        rvec_ScaledAdd( f_j, CEtors8 + CEconj5, udi );
        rvec_ScaledAdd( f_k, CEtors8 + CEconj5, udj );
        rvec_ScaledAdd( f_l, CEtors8 + CEconj5, udk );

        /* dcos_omega */
        rvec_ScaledAdd( f_i, CEtors9 + CEconj6, dcos_omega_di );
        rvec_ScaledAdd( f_j, CEtors9 + CEconj6, dcos_omega_dj );
        rvec_ScaledAdd( f_k, CEtors9 + CEconj6, dcos_omega_dk );
        rvec_ScaledAdd( f_l, CEtors9 + CEconj6, dcos_omega_dl );

        atomicAdd( &BL.Cdbopi_tor[pk], CEtors2 );
        atomicAdd( &CdDelta[j], CEtors3 );
        atomicAdd( &CdDelta[k], CEtors3 );
        atomicAdd( &BL.Cdbo_tor[pij], CEtors4 + CEconj1 );
        atomicAdd( &BL.Cdbo_tor[pk], CEtors5 + CEconj2 );
        atomicAdd( &BL.Cdbo_tor[plk], CEtors6 + CEconj3 );
        /* f as an array of rvec (f_soa 0) or one array per component, see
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
    }
#undef BL
}
#endif


GPU_GLOBAL void k_torsion_angles_virial_part1( reax_atom const * const my_atoms,
        real const * const gp_l, four_body_header const * const fbph,
        real thb_cut, const reax_list bond_list, const reax_list thb_list,
        real const * const Delta_boc, real * const CdDelta,
        rvec * const f, int n, int num_atom_types, real * const e_tor_g,
        real * const e_con_g, rvec * const ext_press_g )
{
    int i, j, k, l, pi, pj, pk, pl, pij, plk;
    int type_i, type_j, type_k, type_l;
    int start_j, end_j;
    int start_pj, end_pj, start_pk, end_pk;
    real Delta_j, Delta_k;
    real r_ij, r_jk, r_kl, r_li;
    real BOA_ij, BOA_jk, BOA_kl;
    real exp_tor2_ij, exp_tor2_jk, exp_tor2_kl;
    real exp_tor1, exp_tor3_DjDk, exp_tor4_DjDk, exp_tor34_inv;
    real exp_cot2_jk, exp_cot2_ij, exp_cot2_kl;
    real fn10, f11_DjDk, dfn11, fn12;
    real theta_ijk, theta_jkl;
    real sin_ijk, sin_jkl;
    real cos_ijk, cos_jkl;
    real tan_ijk_i, tan_jkl_i;
    real omega, cos_omega, cos2omega, cos3omega;
    rvec dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl;
    real CV, cmn, CEtors1, CEtors2, CEtors3, CEtors4;
    real CEtors5, CEtors6, CEtors7, CEtors8, CEtors9;
    real Cconj, CEconj1, CEconj2, CEconj3;
    real CEconj4, CEconj5, CEconj6, e_tor_, e_con_;
    real CdDelta_j, CdDelta_k, Cdbopi_jk, Cdbo_ij, Cdbo_jk;
    rvec dvec_li, temp, f_i, f_j, f_k, ext_press_;
    ivec rel_box_jl;
#define BL (bond_list.bond_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    real const p_tor2 = gp_l[23];
    real const p_tor3 = gp_l[24];
    real const p_tor4 = gp_l[25];
    real const p_cot2 = gp_l[27];
    e_tor_ = 0.0;
    e_con_ = 0.0;
    CdDelta_j = 0.0;
    rvec_MakeZero( f_j );
    rvec_MakeZero( ext_press_ );

    type_j = my_atoms[j].type;
    Delta_j = Delta_boc[j];
    start_j = Start_Index(j, &bond_list);
    end_j = End_Index(j, &bond_list);

    for ( pk = start_j; pk < end_j; ++pk )
    {
        k = BL.nbr[pk];
        BOA_jk = BL.BO[pk] - thb_cut;

        /* see if there are any 3-body interactions involving j and k
         * where j is the central atom. Otherwise there is no point in
         * trying to form a 4-body interaction out of this neighborhood */
        if ( my_atoms[j].orig_id < my_atoms[k].orig_id
                && BL.BO[pk] > thb_cut
                && Num_Entries(pk, &thb_list) )
        {
            /* pj points to j on k's list */
            pj = BL.sym_index[pk];

            /* do the same check as above:
             * are there any 3-body interactions
             * involving k and j where k is the central atom */
            if ( Num_Entries(pj, &thb_list) > 0 )
            {
                type_k = my_atoms[k].type;
                Delta_k = Delta_boc[k];
                r_jk = BL.d[pk];
                CdDelta_k = 0.0;
                Cdbopi_jk = 0.0;
                Cdbo_jk = 0.0;
                rvec_MakeZero( f_k );

                start_pk = Start_Index( pk, &thb_list );
                end_pk = End_Index( pk, &thb_list );
                start_pj = Start_Index( pj, &thb_list );
                end_pj = End_Index( pj, &thb_list );        

                exp_tor2_jk = EXP( -p_tor2 * BOA_jk );
                exp_cot2_jk = EXP( -p_cot2 * SQR(BOA_jk - 1.5) );
                exp_tor3_DjDk = EXP( -p_tor3 * (Delta_j + Delta_k) );
                exp_tor4_DjDk = EXP( p_tor4  * (Delta_j + Delta_k) );
                exp_tor34_inv = 1.0 / (1.0 + exp_tor3_DjDk + exp_tor4_DjDk);
                f11_DjDk = (2.0 + exp_tor3_DjDk) * exp_tor34_inv;

                /* pick i up from j-k interaction where j is the central atom */
                for ( pi = start_pk; pi < end_pk; ++pi )
                {
                    /* pij is pointer to i on j's bond_list */
                    pij = TBL.pthb[pi];

                    if ( BL.BO[pij] > thb_cut )
                    {
                        i = TBL.thb[pi];
                        type_i = my_atoms[i].type;
                        r_ij = BL.d[pij];
                        BOA_ij = BL.BO[pij] - thb_cut;
                        Cdbo_ij = 0.0;
                        rvec_MakeZero( f_i );

                        theta_ijk = TBL.theta[pi];
                        sin_ijk = SIN( theta_ijk );
                        cos_ijk = COS( theta_ijk );
//                        tan_ijk_i = 1.0 / TAN( theta_ijk );
                        if ( sin_ijk >= 0.0 && sin_ijk <= MIN_SINE )
                        {
                            tan_ijk_i = cos_ijk / MIN_SINE;
                        }
                        else if ( sin_ijk <= 0.0 && sin_ijk >= -MIN_SINE )
                        {
                            tan_ijk_i = cos_ijk / -MIN_SINE;
                        }
                        else
                        {
                            tan_ijk_i = cos_ijk / sin_ijk;
                        }

                        exp_tor2_ij = EXP( -p_tor2 * BOA_ij );
                        exp_cot2_ij = EXP( -p_cot2 * SQR(BOA_ij -1.5) );

                        /* pick l up from j-k interaction where k is the central atom */
                        for ( pl = start_pj; pl < end_pj; ++pl )
                        {
                            l = TBL.thb[pl];
                            /* a pointer to l on k's bond_list! */
                            plk = TBL.pthb[pl];
                            type_l = my_atoms[l].type;
                            four_body_parameters const * const fbp = &fbph[
                                index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].prm[0];

                            if ( i != l
                                    && fbph[ index_fbp(type_i, type_j, type_k, type_l, num_atom_types) ].cnt > 0
                                    && BL.BO[plk] > thb_cut
                                    && BL.BO[pij] * BL.BO[pk] * BL.BO[plk] > thb_cut )
                            {
                                r_kl = BL.d[plk];
                                BOA_kl = BL.BO[plk] - thb_cut;

                                theta_jkl = TBL.theta[pl];
                                sin_jkl = SIN( theta_jkl );
                                cos_jkl = COS( theta_jkl );
//                                tan_jkl_i = 1.0 / TAN( theta_jkl );
                                if ( sin_jkl >= 0.0 && sin_jkl <= MIN_SINE )
                                {
                                    tan_jkl_i = cos_jkl / MIN_SINE;
                                }
                                else if ( sin_jkl <= 0.0 && sin_jkl >= -MIN_SINE )
                                {
                                    tan_jkl_i = cos_jkl / -MIN_SINE;
                                }
                                else
                                {
                                    tan_jkl_i = cos_jkl / sin_jkl;
                                }

                                rvec_ScaledSum( dvec_li, 1.0, my_atoms[i].x, 
                                        -1.0, my_atoms[l].x );
                                r_li = norm3d( dvec_li[0], dvec_li[1], dvec_li[2] );                 

                                /* omega and its derivative */
//                                cos_omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk],
                                omega = Calculate_Omega( BL.dvec[pij], r_ij, BL.dvec[pk], r_jk,
                                        BL.dvec[plk], r_kl, dvec_li, r_li, TBL.theta[pi],
                                        TBL.dcos_di[pi], TBL.dcos_dj[pi], TBL.dcos_dk[pi],
                                        TBL.theta[pl], TBL.dcos_di[pl], TBL.dcos_dj[pl], TBL.dcos_dk[pl],
                                        dcos_omega_di, dcos_omega_dj, dcos_omega_dk, dcos_omega_dl );

                                cos_omega = COS( omega );
                                cos2omega = COS( 2.0 * omega );
                                cos3omega = COS( 3.0 * omega );
                                /* end omega calculations */

                                /* torsion energy */
                                exp_tor1 = EXP( fbp->p_tor1
                                        * SQR(2.0 - BL.BO_pi[pk] - f11_DjDk) );
                                exp_tor2_kl = EXP( -p_tor2 * BOA_kl );
                                exp_cot2_kl = EXP( -p_cot2 * SQR(BOA_kl - 1.5) );
                                fn10 = (1.0 - exp_tor2_ij) * (1.0 - exp_tor2_jk) * 
                                    (1.0 - exp_tor2_kl);

                                CV = 0.5 * ( fbp->V1 * (1.0 + cos_omega)
                                        + fbp->V2 * exp_tor1 * (1.0 - cos2omega)
                                        + fbp->V3 * (1.0 + cos3omega) );
//                                CV = 0.5 * fbp->V1 * (1.0 + cos_omega)
//                                    + fbp->V2 * exp_tor1 * (1.0 - SQR(cos_omega))
//                                    + fbp->V3 * (0.5 + 2.0 * CUBE(cos_omega) - 1.5 * cos_omega);

                                e_tor_ += fn10 * sin_ijk * sin_jkl * CV;

                                dfn11 = (-p_tor3 * exp_tor3_DjDk
                                        + (p_tor3 * exp_tor3_DjDk - p_tor4 * exp_tor4_DjDk)
                                        * (2.0 + exp_tor3_DjDk) * exp_tor34_inv) * exp_tor34_inv;

                                CEtors1 = sin_ijk * sin_jkl * CV;

                                CEtors2 = -fn10 * 2.0 * fbp->p_tor1 * fbp->V2 * exp_tor1
                                    * (2.0 - BL.BO_pi[pk] - f11_DjDk)
                                    * (1.0 - SQR(cos_omega)) * sin_ijk * sin_jkl; 
                                CEtors3 = CEtors2 * dfn11;

                                CEtors4 = CEtors1 * p_tor2 * exp_tor2_ij
                                    * (1.0 - exp_tor2_jk) * (1.0 - exp_tor2_kl);
                                CEtors5 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                    * exp_tor2_jk * (1.0 - exp_tor2_kl);
                                CEtors6 = CEtors1 * p_tor2 * (1.0 - exp_tor2_ij)
                                    * (1.0 - exp_tor2_jk) * exp_tor2_kl;

                                cmn = -fn10 * CV;
                                CEtors7 = cmn * sin_jkl * tan_ijk_i;
                                CEtors8 = cmn * sin_ijk * tan_jkl_i;

                                CEtors9 = fn10 * sin_ijk * sin_jkl
                                    * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
                                            + 1.5 * fbp->V3 * (cos2omega + 2.0 * SQR(cos_omega)));
//                                CEtors7 = cmn * sin_jkl * cos_ijk;
//                                CEtors8 = cmn * sin_ijk * cos_jkl;
//                                CEtors9 = fn10 * sin_ijk * sin_jkl
//                                    * (0.5 * fbp->V1 - 2.0 * fbp->V2 * exp_tor1 * cos_omega
//                                            + fbp->V3 * (6.0 * SQR(cos_omega) - 1.50));
                                /* end  of torsion energy */

                                /* 4-body conjugation energy */
                                fn12 = exp_cot2_ij * exp_cot2_jk * exp_cot2_kl;
                                e_con_ += fbp->p_cot1 * fn12
                                    * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                Cconj = -2.0 * fn12 * fbp->p_cot1 * p_cot2
                                    * (1.0 + (SQR(cos_omega) - 1.0) * sin_ijk * sin_jkl);

                                CEconj1 = Cconj * (BOA_ij - 1.5);
                                CEconj2 = Cconj * (BOA_jk - 1.5);
                                CEconj3 = Cconj * (BOA_kl - 1.5);

                                CEconj4 = -fbp->p_cot1 * fn12
                                    * (SQR(cos_omega) - 1.0) * sin_jkl * tan_ijk_i;
                                CEconj5 = -fbp->p_cot1 * fn12
                                    * (SQR(cos_omega) - 1.0) * sin_ijk * tan_jkl_i;
//                                CEconj4 = -fbp->p_cot1 * fn12
//                                    * (SQR(cos_omega) - 1.0) * sin_jkl * cos_ijk;
//                                CEconj5 = -fbp->p_cot1 * fn12
//                                    * (SQR(cos_omega) - 1.0) * sin_ijk * cos_jkl;
                                CEconj6 = 2.0 * fbp->p_cot1 * fn12
                                    * cos_omega * sin_ijk * sin_jkl;
                                /* end 4-body conjugation energy */

                                /* forces */
                                Cdbopi_jk += CEtors2;
                                CdDelta_j += CEtors3;
                                CdDelta_k += CEtors3;
                                Cdbo_ij += (CEtors4 + CEconj1);
                                Cdbo_jk += (CEtors5 + CEconj2);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                atomicAdd( &BL.Cdbo[plk], CEtors6 + CEconj3 );
#else
                                atomicAdd( &BL.Cdbo_tor[plk], CEtors6 + CEconj3 );
#endif

                                ivec_Sum( rel_box_jl, BL.rel_box[pk], BL.rel_box[plk] );

                                /* dcos_theta_ijk */
                                rvec_Scale( temp, CEtors7 + CEconj4, TBL.dcos_dk[pi] );
                                rvec_Add( f_i, temp );
                                rvec_iMultiply( temp, BL.rel_box[pij], temp );
                                rvec_Add( ext_press_, temp );

                                rvec_ScaledAdd( f_j, CEtors7 + CEconj4, TBL.dcos_dj[pi] );

                                rvec_Scale( temp, CEtors7 + CEconj4, TBL.dcos_di[pi] );
                                rvec_Add( f_k, temp );
                                rvec_iMultiply( temp, BL.rel_box[pk], temp );
                                rvec_Add( ext_press_, temp );

                                /* dcos_theta_jkl */
                                rvec_ScaledAdd( f_j, CEtors8 + CEconj5, TBL.dcos_di[pl] );

                                rvec_Scale( temp, CEtors8 + CEconj5, TBL.dcos_dj[pl] );
                                rvec_Add( f_k, temp );
                                rvec_iMultiply( temp, BL.rel_box[pk], temp );
                                rvec_Add( ext_press_, temp );

                                rvec_Scale( temp, CEtors8 + CEconj5, TBL.dcos_dk[pl] );
#if defined(GPU_KERNEL_ATOMIC)
                                atomic_rvecAdd( f[l], temp );
#else
                                atomic_rvecAdd( BL.f_tor[plk], temp );
#endif
                                rvec_iMultiply( temp, rel_box_jl, temp );
                                rvec_Add( ext_press_, temp );

                                /* dcos_omega */                      
                                rvec_Scale( temp, CEtors9 + CEconj6, dcos_omega_di );
                                rvec_Add( f_i, temp );
                                rvec_iMultiply( temp, BL.rel_box[pij], temp );
                                rvec_Add( ext_press_, temp );

                                rvec_ScaledAdd( f_j, CEtors9 + CEconj6, dcos_omega_dj );

                                rvec_Scale( temp, CEtors9 + CEconj6, dcos_omega_dk );
                                rvec_Add( f_k, temp );
                                rvec_iMultiply( temp, BL.rel_box[pk], temp );
                                rvec_Add( ext_press_, temp );

                                rvec_Scale( temp, CEtors9 + CEconj6, dcos_omega_dl );
#if defined(GPU_KERNEL_ATOMIC)
                                atomic_rvecAdd( f[l], temp );
#else
                                atomic_rvecAdd( BL.f_tor[plk], temp );
#endif
                                rvec_iMultiply( temp, rel_box_jl, temp );
                                rvec_Add( ext_press_, temp );
                            } // pl check ends
                        } // pl loop ends

#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbo[pij], Cdbo_ij );
#else
                        atomicAdd( &BL.Cdbo_tor[pij], Cdbo_ij );
#endif
#if defined(GPU_KERNEL_ATOMIC)
                        atomic_rvecAdd( f[i], f_i );
#else
                        atomic_rvecAdd( BL.f_tor[pij], f_i );
#endif
                    } // pi check ends
                } // pi loop ends

#if defined(GPU_STREAM_SINGLE_ACCUM)
                atomicAdd( &BL.Cdbo[pk], Cdbo_jk );
#else
                atomicAdd( &BL.Cdbo_tor[pk], Cdbo_jk );
#endif
#if defined(GPU_STREAM_SINGLE_ACCUM)
                atomicAdd( &BL.Cdbopi[pk], Cdbopi_jk );
#else
                BL.Cdbopi_tor[pk] = Cdbopi_jk;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                atomicAdd( &CdDelta[k], CdDelta_k );
                atomic_rvecAdd( f[k], f_k );
#else
                BL.CdDelta_tor[pk] += CdDelta_k;
                atomic_rvecAdd( BL.f_tor[pk], f_k );
#endif
            } // k-j neighbor check ends
        } // j<k && j-k neighbor check ends
    } // pk loop ends

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
    atomicAdd( &CdDelta[j], CdDelta_j );
    atomic_rvecAdd( f[j], f_j );
#else
    CdDelta[j] += CdDelta_j;
    rvec_Add( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_tor_g, (double) e_tor_ );
    atomicAdd( (double *) e_con_g, (double) e_con_ );
    atomic_rvecAdd( *ext_press_g, ext_press_ );
#else
    e_tor_g[j] = e_tor_;
    e_con_g[j] = e_con_;
    rvec_Copy( ext_press_g[j], ext_press_ );
#endif

#undef BL
}


#if !defined(GPU_KERNEL_ATOMIC)
GPU_GLOBAL void k_torsion_angles_part2( real * const CdDelta, rvec * const f,
        reax_list bond_list, int N )
{
    int i, pj;
    real CdDelta_i;
    rvec f_i;
#define BL (bond_list.bond_list_gpu)

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    CdDelta_i = 0.0;
    rvec_MakeZero( f_i );

    for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj )
    {
        CdDelta_i += BL.CdDelta_tor[BL.sym_index[pj]];
        rvec_Add( f_i, BL.f_tor[BL.sym_index[pj]] ); 
    }

#if defined(GPU_STREAM_SINGLE_ACCUM)
    atomicAdd( &CdDelta[i], CdDelta_i );
    atomic_rvecAdd( f[i], f_i ); 
#else
    CdDelta[i] += CdDelta_i;
    rvec_Add( f[i], f_i ); 
#endif

#undef BL
}
#endif


/* packed torsion kernels (atomic-accumulation builds) */
static rec_layout tor_lay = { 0, 0 };
static int *d_tor_cnt = NULL;
static int *tor_cnt_pinned = NULL;
static int *d_tor_rec_j = NULL;
static size_t tor_rec_j_size = 0;
static int *d_tor_rec_pk = NULL;
static size_t tor_rec_pk_size = 0;
static int *d_tor_rec_pi = NULL;
static size_t tor_rec_pi_size = 0;
static int *d_tor_rec_pl = NULL;
static size_t tor_rec_pl_size = 0;


/* TRUE if torsion records of the step that was just computed did not fit into the
 * record arrays, so that these torsions were not evaluated. Call after all streams
 * have been synchronized (the counts of the step are copied back asynchronously). */
int GPU_Torsion_Records_Lost( void )
{
#if defined(GPU_KERNEL_ATOMIC) && !defined(GPU_STREAM_SINGLE_ACCUM) && !defined(GPU_ATOMIC_EV)
    return (tor_cnt_pinned != NULL && tor_cnt_pinned[0] >= 0
            && Rec_Lost( tor_cnt_pinned, tor_lay ) == TRUE) ? TRUE : FALSE;
#else
    return FALSE;
#endif
}


void GPU_Compute_Torsion_Angles( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list **lists,
        output_controls const * const out_control )
{
#if !defined(GPU_ATOMIC_EV)
    int update_energy;
    size_t s;
    real *spad;
    rvec *rvec_spad;
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_TORSION_START], control->gpu_streams[3] );
#endif

#if defined(GPU_ATOMIC_EV)
    sHipMemsetAsync( &data->d_my_en[E_TOR], 0, sizeof(real) * 2,
            control->gpu_streams[3], __FILE__, __LINE__ );
    if ( control->virial == 1 )
    {
        sHipMemsetAsync( &data->d_my_ext_press,
                0, sizeof(rvec), control->gpu_streams[3], __FILE__, __LINE__ );
    }
#else
    if ( control->virial == 1 )
    {
        s = (sizeof(real) * 2 + sizeof(rvec)) * system->n;
    }
    else
    {
        s = (sizeof(real) * 2) * system->n;
    }
    sHipCheckMalloc( &workspace->d_workspace->scratch[3],
            &workspace->d_workspace->scratch_size[3], s, __FILE__, __LINE__ );

    spad = (real *) workspace->d_workspace->scratch[3];
    update_energy = IS_ENERGY_STEP( out_control, data );
#endif

    if ( control->virial == 0 )
    {
//        k_torsion_angles_part1 <<< control->blocks_n, control->gpu_block_size,
//                               0, control->gpu_streams[3] >>>
//            ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
//              system->reax_param.d_tbp, system->reax_param.d_thbp, system->reax_param.d_fbp,
//              control->thb_cut, *(lists[BONDS]), *(lists[THREE_BODIES]),
//              workspace->d_workspace->Delta_boc,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//              workspace->d_workspace->CdDelta, workspace->d_workspace->f,
//#else
//              workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
//#endif
//              system->n, system->reax_param.num_atom_types, 
//#if defined(GPU_ATOMIC_EV)
//              &data->d_my_en[E_TOR], &data->d_my_en[E_CON]
//#else
//              spad, &spad[system->n]
//#endif
//            );

#if defined(GPU_KERNEL_ATOMIC) && !defined(GPU_STREAM_SINGLE_ACCUM) && !defined(GPU_ATOMIC_EV)
        if ( d_tor_cnt == NULL )
        {
            sHipMalloc( (void **) &d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS, __FILE__, __LINE__ );
            hipHostMalloc( (void **) &tor_cnt_pinned, sizeof(int) * GPU_REC_CNT_INTS, hipHostMallocNumaUser | hipHostMallocPortable );
            hipCheckError( );
            tor_cnt_pinned[0] = -1;
        }

        {
            /* packed torsion kernels: the list kernel records the torsions that pass all
             * cutoffs, the second kernel computes them with one thread per torsion */
            int nthreads, blocks_rec, pass, need;

            /* the number of torsions of this step is known only on the device. The record
             * arrays are sized from the counts of the previous step (copied back without
             * waiting) with 50% room; on the first step, or if the previous step did not
             * fit, the list kernel first only counts and the host waits for the counts.
             * The counts are per stripe of blocks, see GPU_REC_STRIPES in gpu_helpers.h */
            need = (tor_cnt_pinned[0] < 0 || Rec_Lost( tor_cnt_pinned, tor_lay ) == TRUE) ? 1 : 0;
            if ( need == 0 )
            {
                Rec_Layout_Fit( &tor_lay, tor_cnt_pinned, FALSE );
            }

            for ( pass = (need == 1) ? 0 : 1; pass < 2; ++pass )
            {
                /* the pass that counts has no room for records */
                rec_layout lay = tor_lay;
                const int tor_rec_cap = Rec_Layout_Size( tor_lay );

                if ( pass == 0 )
                {
                    lay.seg_cap = 0;
                    lay.ovf_cap = 0;
                }

                if ( pass == 1 )
                {
                    sHipCheckMalloc( (void **) &d_tor_rec_j, &tor_rec_j_size,
                            sizeof(int) * tor_rec_cap, __FILE__, __LINE__ );
                    sHipCheckMalloc( (void **) &d_tor_rec_pk, &tor_rec_pk_size,
                            sizeof(int) * tor_rec_cap, __FILE__, __LINE__ );
                    sHipCheckMalloc( (void **) &d_tor_rec_pi, &tor_rec_pi_size,
                            sizeof(int) * tor_rec_cap, __FILE__, __LINE__ );
                    sHipCheckMalloc( (void **) &d_tor_rec_pl, &tor_rec_pl_size,
                            sizeof(int) * tor_rec_cap, __FILE__, __LINE__ );
                }

                sHipMemsetAsync( d_tor_cnt, 0, sizeof(int) * GPU_REC_CNT_INTS,
                        control->gpu_streams[3], __FILE__, __LINE__ );

                k_torsion_angles_list <<< LW_BLOCKS( system->n, LW_TOR_LIST, control->gpu_block_size ), control->gpu_block_size,
                                        0, control->gpu_streams[3] >>>
                    ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp,
                      system->reax_param.d_thbp, system->reax_param.d_fbp,
                      control->thb_cut, *(lists[BONDS]), *(lists[THREE_BODIES]),
                      system->n, system->reax_param.num_atom_types, spad, &spad[system->n],
                      system->d_total_thbodies, d_tor_cnt, d_tor_rec_j, d_tor_rec_pk,
                      d_tor_rec_pi, d_tor_rec_pl, lay, control->reaxff_smooth );
                hipCheckError( );

                if ( pass == 0 )
                {
                    sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS,
                            hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
                    hipStreamSynchronize( control->gpu_streams[3] );
                    Rec_Layout_Fit( &tor_lay, tor_cnt_pinned, TRUE );
                }
            }

            blocks_rec = Rec_Blocks( tor_cnt_pinned, control->gpu_block_size );
            nthreads = blocks_rec * control->gpu_block_size;

            k_torsion_angles_quads <<< blocks_rec, control->gpu_block_size,
                                   0, control->gpu_streams[3] >>>
                ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_fbp,
                  control->thb_cut, *(lists[BONDS]), *(lists[THREE_BODIES]),
                  workspace->d_workspace->Delta_boc,
                  workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
                  system->reax_param.num_atom_types, spad, &spad[system->n],
                  d_tor_cnt, d_tor_rec_j, d_tor_rec_pk, d_tor_rec_pi, d_tor_rec_pl,
                  tor_lay, nthreads, GPU_BONDED_F_STRIDE( control, system ),
                  (GPU_BONDED_E_EVERY_STEP) ? TRUE : update_energy, control->reaxff_smooth );
            hipCheckError( );

            sHipMemcpyAsync( tor_cnt_pinned, d_tor_cnt, sizeof(int) * GPU_REC_CNT_INTS,
                    hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
        }
#else
        {
            k_torsion_angles_part1_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                       sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                       control->gpu_streams[3] >>>
                ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
                  system->reax_param.d_tbp, system->reax_param.d_thbp, system->reax_param.d_fbp,
                  control->thb_cut, *(lists[BONDS]), *(lists[THREE_BODIES]),
                  workspace->d_workspace->Delta_boc,
    #if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->CdDelta, workspace->d_workspace->f,
    #else
                  workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
    #endif
                  system->n, system->reax_param.num_atom_types, 
    #if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_TOR], &data->d_my_en[E_CON]
    #else
                  spad, &spad[system->n]
    #endif
                  , system->d_total_thbodies );
        }
#endif

//        k_torsion_angles_part1_no_cache_opt <<< control->blocks_warp_n, control->gpu_block_size,
//                                   sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
//                                   control->gpu_streams[3] >>>
//            ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
//              system->reax_param.d_tbp, system->reax_param.d_thbp, system->reax_param.d_fbp,
//              control->thb_cut, *(lists[BONDS]), workspace->d_workspace->Delta_boc,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//              workspace->d_workspace->CdDelta, workspace->d_workspace->f,
//#else
//              workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
//#endif
//              system->n, system->reax_param.num_atom_types, 
//#if defined(GPU_ATOMIC_EV)
//              &data->d_my_en[E_TOR], &data->d_my_en[E_CON]
//#else
//              spad, &spad[system->n]
//#endif
//            );
    }
    else if ( control->virial == 1 )
    {
        k_torsion_angles_virial_part1 <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[3] >>>
            ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_fbp,
              control->thb_cut, *(lists[BONDS]), *(lists[THREE_BODIES]),
              workspace->d_workspace->Delta_boc,
#if defined(GPU_STREAM_SINGLE_ACCUM)
              workspace->d_workspace->CdDelta, workspace->d_workspace->f,
#else
              workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
#endif
              system->n, system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
              &data->d_my_en[E_TOR], &data->d_my_en[E_CON],
              &data->d_my_ext_press
#else
              spad, &spad[system->n], (rvec *) (&spad[2 * system->n])
#endif
            );
    }
    hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
    if ( update_energy == TRUE )
    {
        GPU_Reduction_Sum( spad, &data->d_my_en[E_TOR], system->n, 3,
                control->gpu_streams[3] );

        GPU_Reduction_Sum( &spad[system->n], &data->d_my_en[E_CON], system->n, 3,
                control->gpu_streams[3] );
    }

    if ( control->virial == 1 )
    {
        rvec_spad = (rvec *) (&spad[2 * system->n]);

        GPU_Reduction_Sum( rvec_spad, &data->d_my_ext_press,
                system->n, 3, control->gpu_streams[3] );
    }
#endif

#if !defined(GPU_KERNEL_ATOMIC)
    k_torsion_angles_part2 <<< control->blocks_N, control->gpu_block_size,
                           0, control->gpu_streams[3] >>>
#if defined(GPU_STREAM_SINGLE_ACCUM)
            ( workspace->d_workspace->CdDelta, workspace->d_workspace->f,
#else
            ( workspace->d_workspace->CdDelta_tor, workspace->d_workspace->f_tor,
#endif
              *(lists[BONDS]), system->N );
    hipCheckError( );
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_TORSION_STOP], control->gpu_streams[3] );
#endif
}
