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

#include "gpu_valence_angles.h"

#include "gpu_helpers.h"
#include "gpu_list.h"
#include "gpu_reduction.h"
#include "gpu_utils.h"

#include "../index_utils.h"
#include "../vector.h"
#include "../smooth.h"

#include <hipcub/util_ptx.hpp>
#include <hipcub/warp/warp_scan.hpp>
#include <hipcub/warp/warp_reduce.hpp>
#include <cstdlib>
#include <cstdio>


/* step 57: compact atom records of gpu_forces.cu / gpu_nonbonded.cu (steps 48, 50) */
typedef struct
{
    double x[3];
    double q;
    int type;
    int orig_id;
} vdw_atom;
extern vdw_atom *d_vdw_pack;
extern hipEvent_t pack_ev;

/* atom type from the compact records when they are passed (ap != NULL) */
#define VTYPE(x) ((ap != NULL) ? ap[(x)].type : my_atoms[(x)].type)


#define FULL_WARP_MASK FULL_LANE_MASK


/**
 * Default product (multiplication) functor
 */
struct Prod
{
    template <typename T>
    GPU_HOST_DEVICE __forceinline__ T operator()(const T &a, const T &b) const
    {
        return a * b;
    }
};


/* Compute 3-body interactions, in which the main role is played by
   atom j, which sits in the middle of the other two atoms i and k. */
GPU_GLOBAL void k_valence_angles_part1( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        real thb_cut, real const * const total_bond_order, real const * const Delta_boc,
        real const * const Delta, real const * const dDelta_lp, real const * const nlp,
        real const * const vlpex, real * const CdDelta, rvec * const f,
        const reax_list bond_list, reax_list thb_list, int n, int N, int num_atom_types,
        real * const e_ang_g, real * const e_pen_g, real * const e_coa_g )
{
    int i, j, pi, k, pk, t;
    int type_i, type_j, type_k;
    int start_j, end_j;
    int cnt, num_thb_intrs, thbh_ijk;
    real temp, temp_bo_jt, pBOjt7;
    real trm8, expval6, expval7, expval2theta, expval12theta, exp3ij, exp3jk;
    real exp_pen2ij, exp_pen2jk, exp_pen3, exp_pen4, trm_pen34, exp_coa2;
    real dSBO1, dSBO2, SBO, SBO2, CSBO2, SBOp, prod_SBO, vlpadj;
    real CEval1, CEval2, CEval3, CEval4, CEval5, CEval6, CEval7, CEval8;
    real CEpen1, CEpen2, CEpen3;
    real e_ang_, e_coa, e_coa_, e_pen, e_pen_;
    real CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
    real Cf7ij, Cf7jk, Cf8j, Cf9j;
    real f7_ij, f7_jk, f8_Dj, f9_Dj;
    real Ctheta_0, theta_0, theta_00, theta, cos_theta, sin_theta;
    real BOA_ij, BOA_jk;
    real Cdbo_ij, CdDelta_i, CdDelta_j;
    rvec f_i, f_j;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= N )
    {
        return;
    }

    type_j = my_atoms[j].type;

    if ( sbp[type_j].thbp_cnt_j > 0 )
    {
        const real p_pen2 = gp_l[19];
        const real p_pen3 = gp_l[20];
        const real p_pen4 = gp_l[21];
        const real p_coa2 = gp_l[2];
        const real p_coa3 = gp_l[38];
        const real p_coa4 = gp_l[30];
        const real p_val6 = gp_l[14];
        const real p_val8 = gp_l[33];
        const real p_val9 = gp_l[16];
        const real p_val10 = gp_l[17];
        e_ang_ = 0.0;
        e_coa_ = 0.0;
        e_pen_ = 0.0;
        const real Delta_boc_j = Delta_boc[j];
        const real Delta_j = Delta[j];
        const real dDelta_lp_j = dDelta_lp[j];
        const real nlp_j = nlp[j];
        const real vlpex_j = vlpex[j];
        CdDelta_j = 0.0;
        rvec_MakeZero( f_j );

        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        const real p_val3 = sbp[type_j].p_val3;
        const real p_val5 = sbp[type_j].p_val5;

        /* sum of pi and pi-pi BO terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        SBOp = 0.0;
        /* product of e^{-BO_j^8} terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        prod_SBO = 1.0;

        for ( t = start_j; t < end_j; ++t )
        {
            SBOp += BL.BO_pi[t] + BL.BO_pi2[t];
            temp = SQR( BL.BO[t] );
            temp *= temp;
            temp *= temp;
            prod_SBO *= EXP( -temp );
        }

        /* modifications to match Adri's code - 09/01/09 */
        if ( vlpex_j >= 0.0 )
        {
            vlpadj = 0.0;
            dSBO2 = prod_SBO - 1.0;
        }
        else
        {
            vlpadj = nlp_j;
            dSBO2 = (prod_SBO - 1.0) * (1.0 - p_val8 * dDelta_lp_j);
        }

        SBO = SBOp + (1.0 - prod_SBO) * (-Delta_boc_j - p_val8 * vlpadj);
        dSBO1 = -8.0 * prod_SBO * ( Delta_boc_j + p_val8 * vlpadj );

        if ( SBO <= 0.0 )
        {
            SBO2 = 0.0;
            CSBO2 = 0.0;
        }
        else if ( SBO > 0.0 && SBO <= 1.0 )
        {
            SBO2 = POW( SBO, p_val9 );
            CSBO2 = p_val9 * POW( SBO, p_val9 - 1.0 );
        }
        else if( SBO > 1.0 && SBO < 2.0 )
        {
            SBO2 = 2.0 - POW( 2.0 - SBO, p_val9 );
            CSBO2 = p_val9 * POW( 2.0 - SBO, p_val9 - 1.0 );
        }
        else
        {
            SBO2 = 2.0;
            CSBO2 = 0.0;
        }

        expval6 = EXP( p_val6 * Delta_boc_j );

        for ( pi = start_j; pi < end_j; ++pi )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;
            num_thb_intrs = Start_Index( pi, &thb_list );

            if ( tbp[index_tbp(type_i, type_j, num_atom_types)].thbp_cnt_ij > 0 )
            {
                BOA_ij = BL.BO[pi] - thb_cut;

                if ( BOA_ij >= 0.0 && (j < n || i < n) )
                {
                    const real total_bond_order_i = total_bond_order[i];
                    Cdbo_ij = 0.0;
                    CdDelta_i = 0.0;
                    rvec_MakeZero( f_i );

                    /* compute _ALL_ 3-body intrs */
                    for ( pk = start_j; pk < end_j; ++pk )
                    {
                        if ( pk == pi )
                        {
                            continue;
                        }

                        BOA_jk = BL.BO[pk] - thb_cut;

                        if ( BOA_jk < 0.0 )
                        {
                            continue;
                        }

                        k = BL.nbr[pk];
                        type_k = my_atoms[k].type;

                        Calculate_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                &theta, &cos_theta );

                        Calculate_dCos_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                &TBL.dcos_di[num_thb_intrs], &TBL.dcos_dj[num_thb_intrs],
                                &TBL.dcos_dk[num_thb_intrs] );

                        TBL.thb[num_thb_intrs] = k;
                        TBL.pthb[num_thb_intrs] = pk;
                        TBL.theta[num_thb_intrs] = theta;

                        sin_theta = SIN( theta );
                        if ( sin_theta < 1.0e-5 )
                        {
                            sin_theta = 1.0e-5;
                        }

                        ++num_thb_intrs;

                        /* Fortran ReaxFF code hard-codes the constant below
                         * as of 2019-02-27, so use that for now */
                        if ( j >= n || BOA_jk < 0.0 || BL.BO[pi] * BL.BO[pk] < 0.00001 )
//                        if ( j >= n || BOA_jk < 0.0 || BL.BO[pi] * BL.BO[pk] < SQR(thb_cut) )
                        {
                            continue;
                        }

                        thbh_ijk = index_thbp(type_i, type_j, type_k, num_atom_types);

                        for ( cnt = 0; cnt < thbh[thbh_ijk].cnt; ++cnt )
                        {
                            /* valence angle does not exist in the force field */
                            if ( FABS(thbh[thbh_ijk].prm[cnt].p_val1) < 0.001 )
                            {
                                continue;
                            }

                            three_body_parameters const * const thbp = &thbh[thbh_ijk].prm[cnt];

                            /* calculate valence angle energy */
                            const real p_val1 = thbp->p_val1;
                            const real p_val2 = thbp->p_val2;
                            const real p_val4 = thbp->p_val4;
                            const real p_val7 = thbp->p_val7;
                            theta_00 = thbp->theta_00;

                            exp3ij = EXP( -p_val3 * POW( BOA_ij, p_val4 ) );
                            f7_ij = 1.0 - exp3ij;
                            Cf7ij = p_val3 * p_val4
                                * POW( BOA_ij, p_val4 - 1.0 ) * exp3ij;

                            exp3jk = EXP( -p_val3 * POW( BOA_jk, p_val4 ) );
                            f7_jk = 1.0 - exp3jk;
                            Cf7jk = p_val3 * p_val4
                                * POW( BOA_jk, p_val4 - 1.0 ) * exp3jk;

                            expval7 = EXP( -p_val7 * Delta_boc_j );
                            trm8 = 1.0 + expval6 + expval7;
                            f8_Dj = p_val5 - (p_val5 - 1.0) * (2.0 + expval6) / trm8;
                            Cf8j = ( (1.0 - p_val5) / SQR(trm8) )
                                * (p_val6 * expval6 * trm8
                                        - (2.0 + expval6) * (p_val6 * expval6 - p_val7 * expval7) );

                            theta_0 = 180.0 - theta_00 * (1.0 - EXP(-p_val10 * (2.0 - SBO2)));
                            theta_0 = DEG2RAD( theta_0 );

                            expval2theta = p_val1 * EXP(-p_val2 * SQR(theta_0 - theta));
                            if ( p_val1 >= 0.0 )
                            {
                                expval12theta = p_val1 - expval2theta;
                            }
                            /* to avoid linear Me-H-Me angles (6/6/06) */
                            else
                            {
                                expval12theta = -expval2theta;
                            }

                            CEval1 = Cf7ij * f7_jk * f8_Dj * expval12theta;
                            CEval2 = Cf7jk * f7_ij * f8_Dj * expval12theta;
                            CEval3 = Cf8j * f7_ij * f7_jk * expval12theta;
                            CEval4 = 2.0 * p_val2 * f7_ij * f7_jk * f8_Dj
                                * expval2theta * (theta_0 - theta);

                            Ctheta_0 = p_val10 * DEG2RAD(theta_00)
                                * EXP( -p_val10 * (2.0 - SBO2) );

                            CEval5 = CEval4 * Ctheta_0 * CSBO2;
                            CEval6 = CEval5 * dSBO1;
                            CEval7 = CEval5 * dSBO2;
                            CEval8 = CEval4 / sin_theta;

                            if ( pk < pi )
                            {
                                e_ang_ += f7_ij * f7_jk * f8_Dj * expval12theta;
                            }

                            /* calculate penalty for double bonds in valency angles */
                            const real p_pen1 = thbp->p_pen1;

                            exp_pen2ij = EXP( -p_pen2 * SQR( BOA_ij - 2.0 ) );
                            exp_pen2jk = EXP( -p_pen2 * SQR( BOA_jk - 2.0 ) );
                            exp_pen3 = EXP( -p_pen3 * Delta_j );
                            exp_pen4 = EXP(  p_pen4 * Delta_j );
                            trm_pen34 = 1.0 + exp_pen3 + exp_pen4;
                            f9_Dj = ( 2.0 + exp_pen3 ) / trm_pen34;
                            Cf9j = (-p_pen3 * exp_pen3 * trm_pen34
                                    - (2.0 + exp_pen3) * ( -p_pen3 * exp_pen3
                                        + p_pen4 * exp_pen4 )) / SQR( trm_pen34 );

                            e_pen = p_pen1 * f9_Dj * exp_pen2ij * exp_pen2jk;
                            if ( pk < pi )
                            {
                                e_pen_ += e_pen;
                            }

                            CEpen1 = e_pen * Cf9j / f9_Dj;
                            temp = -2.0 * p_pen2 * e_pen;
                            CEpen2 = temp * (BOA_ij - 2.0);
                            CEpen3 = temp * (BOA_jk - 2.0);

                            /* calculate valency angle conjugation energy */
                            const real p_coa1 = thbp->p_coa1;

                            exp_coa2 = EXP( p_coa2 * Delta_boc_j );
                            e_coa = p_coa1
                                * EXP( -p_coa4 * SQR(BOA_ij - 1.5) )
                                * EXP( -p_coa4 * SQR(BOA_jk - 1.5) )
                                * EXP( -p_coa3 * SQR(total_bond_order_i - BOA_ij) )
                                * EXP( -p_coa3 * SQR(total_bond_order[k] - BOA_jk) )
                                / (1.0 + exp_coa2);

                            if ( pk < pi )
                            {
                                e_coa_ += e_coa;
                            }

                            CEcoa1 = -2.0 * p_coa4 * (BOA_ij - 1.5) * e_coa;
                            CEcoa2 = -2.0 * p_coa4 * (BOA_jk - 1.5) * e_coa;
                            CEcoa3 = -p_coa2 * exp_coa2 * e_coa / (1.0 + exp_coa2);
                            CEcoa4 = -2.0 * p_coa3 * (total_bond_order_i - BOA_ij) * e_coa;
                            CEcoa5 = -2.0 * p_coa3 * (total_bond_order[k] - BOA_jk) * e_coa;

                            /* calculate force contributions */
                            if ( pk < pi )
                            {
                                Cdbo_ij += CEval1 + CEpen2 + (CEcoa1 - CEcoa4);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                atomicAdd( &BL.Cdbo[pk], CEval2 + CEpen3 + (CEcoa2 - CEcoa5) );
#else
                                BL.Cdbo[pk] += CEval2 + CEpen3 + (CEcoa2 - CEcoa5);
#endif
                                CdDelta_j += (CEval3 + CEval7) + CEpen1 + CEcoa3;
                                CdDelta_i += CEcoa4;
#if defined(GPU_KERNEL_ATOMIC)
                                atomicAdd( &CdDelta[k], CEcoa5 );
#else
                                BL.CdDelta_val[pk] += CEcoa5;
#endif

                                for ( t = start_j; t < end_j; ++t )
                                {
                                    temp_bo_jt = BL.BO[t];
                                    temp = CUBE( temp_bo_jt );
                                    pBOjt7 = temp * temp * temp_bo_jt;

#if defined(GPU_STREAM_SINGLE_ACCUM)
                                    atomicAdd( &BL.Cdbo[t], CEval6 * pBOjt7 );
                                    atomicAdd( &BL.Cdbopi[t], CEval5 );
                                    atomicAdd( &BL.Cdbopi2[t], CEval5 );
#else
                                    BL.Cdbo[t] += CEval6 * pBOjt7;
                                    BL.Cdbopi[t] = CEval5;
                                    BL.Cdbopi2[t] = CEval5;
#endif
                                }

                                rvec_ScaledAdd( f_i, CEval8, TBL.dcos_di[num_thb_intrs] );
                                rvec_ScaledAdd( f_j, CEval8, TBL.dcos_dj[num_thb_intrs] );
#if defined(GPU_KERNEL_ATOMIC)
                                atomic_rvecScaledAdd( f[k], CEval8, TBL.dcos_dk[num_thb_intrs] );
#else
                                rvec_ScaledAdd( BL.f_val[pk], CEval8, TBL.dcos_dk[num_thb_intrs] );
#endif
                            }
                        }
                    }

#if defined(GPU_STREAM_SINGLE_ACCUM)
                    atomicAdd( &BL.Cdbo[pi], Cdbo_ij );
#else
                    BL.Cdbo[pi] += Cdbo_ij;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                    atomicAdd( &CdDelta[i], CdDelta_i );
                    atomic_rvecAdd( f[i], f_i );
#else
                    BL.CdDelta_val[pi] += CdDelta_i;
                    rvec_Add( BL.f_val[pi], f_i );
#endif
                }
            }

            Set_End_Index( pi, num_thb_intrs, &thb_list );
        }

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
        atomic_rvecAdd( f[j], f_j );
        atomicAdd( &CdDelta[j], CdDelta_j );
#else
        rvec_Add( f[j], f_j );
        CdDelta[j] += CdDelta_j;
#endif
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_ang_g, (double) e_ang_ );
        atomicAdd( (double *) e_coa_g, (double) e_coa_ );
        atomicAdd( (double *) e_pen_g, (double) e_pen_ );
#else
        e_ang_g[j] = e_ang_;
        e_coa_g[j] = e_coa_;
        e_pen_g[j] = e_pen_;
#endif
    }

#undef BL
#undef TBL
}


/* Compute 3-body interactions, in which the main role is played by
   atom j, which sits in the middle of the other two atoms i and k. */
GPU_GLOBAL void k_valence_angles_part1_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        real thb_cut, real const * const total_bond_order, real const * const Delta_boc,
        real const * const Delta, real const * const dDelta_lp, real const * const nlp,
        real const * const vlpex, real * const CdDelta, rvec * const f,
        const reax_list bond_list, reax_list thb_list, int n, int N,
        int num_atom_types, real * const e_ang_g, real * const e_pen_g, real * const e_coa_g,
        int const * const thb_total )
{
    /* three-body list too small (deferred size check): do nothing,
     * all ranks compute the step again with a larger list (Repeat_Step) */
    if ( *thb_total > thb_list.max_intrs )
    {
        return;
    }

    extern __shared__ hipcub::WarpScan<int>::TempStorage temp_i[];
    hipcub::WarpReduce<double>::TempStorage *temp_d;
    int i, j, pi, k, pk, t, thread_id, warp_id, lane_id, itr;
    int type_i, type_j, type_k;
    int start_j, end_j;
    int cnt, num_thb_intrs, offset, flag, thbh_ijk;
    real temp, temp_bo_jt, pBOjt7;
    real trm8, expval6, expval7, expval2theta, expval12theta, exp3ij, exp3jk;
    real exp_pen2ij, exp_pen2jk, exp_pen3, exp_pen4, trm_pen34, exp_coa2;
    real dSBO1, dSBO2, SBO, SBO2, CSBO2, SBOp, prod_SBO, vlpadj;
    real CEval1, CEval2, CEval3, CEval4, CEval5, CEval6, CEval7, CEval8;
    real CEpen1, CEpen2, CEpen3;
    real e_ang_, e_coa, e_coa_, e_pen, e_pen_;
    real CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
    real Cf7ij, Cf7jk, Cf8j, Cf9j;
    real f7_ij, f7_jk, f8_Dj, f9_Dj;
    real Ctheta_0, theta_0, theta_00, theta, cos_theta, sin_theta;
    real BOA_ij, BOA_jk;
    real Cdbo_ij, CdDelta_i, CdDelta_j, CEval5_sum, CEval6_sum;
    rvec f_i, f_j;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* all threads within a warp are assigned the interactions
     * for a unique atom */
    j = thread_id / warpSize;

    if ( j >= N )
    {
        return;
    }

    type_j = my_atoms[j].type;

    if ( sbp[type_j].thbp_cnt_j > 0 )
    {
        temp_d = (hipcub::WarpReduce<double>::TempStorage *) &temp_i[blockDim.x / warpSize];
        warp_id = threadIdx.x / warpSize;
        lane_id = thread_id % warpSize;
        const real p_pen2 = gp_l[19];
        const real p_pen3 = gp_l[20];
        const real p_pen4 = gp_l[21];
        const real p_coa2 = gp_l[2];
        const real p_coa3 = gp_l[38];
        const real p_coa4 = gp_l[30];
        const real p_val6 = gp_l[14];
        const real p_val8 = gp_l[33];
        const real p_val9 = gp_l[16];
        const real p_val10 = gp_l[17];
        e_ang_ = 0.0;
        e_coa_ = 0.0;
        e_pen_ = 0.0;
        const real Delta_boc_j = Delta_boc[j];
        const real Delta_j = Delta[j];
        const real dDelta_lp_j = dDelta_lp[j];
        const real nlp_j = nlp[j];
        const real vlpex_j = vlpex[j];
        CdDelta_j = 0.0;
        CEval5_sum = 0.0;
        CEval6_sum = 0.0;
        rvec_MakeZero( f_j );

        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        /* a ghost atom j only needs its angles stored for the torsions: energies and
         * forces are computed for native j, so skip the per-atom terms, the
         * reductions and the per-bond derivative terms for ghosts */
        const int nitr_j = (j < n) ? (end_j - start_j + warpSize - 1) / warpSize : 0;
        const real p_val3 = sbp[type_j].p_val3;
        const real p_val5 = sbp[type_j].p_val5;

        /* sum of pi and pi-pi BO terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        SBOp = 0.0;
        /* product of e^{-BO_j^8} terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        prod_SBO = 1.0;

        for ( itr = 0, t = start_j + lane_id; itr < nitr_j; ++itr )
        {
            if ( t < end_j )
            {
                SBOp += BL.BO_pi[t] + BL.BO_pi2[t];
                temp = SQR( BL.BO[t] );
                temp *= temp;
                temp *= temp;
                prod_SBO *= EXP( -temp );
            }

            t += warpSize;
        }

        if ( j < n )
        {
            SBOp = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(SBOp);
            prod_SBO = hipcub::WarpReduce<double>(temp_d[warp_id]).Reduce(prod_SBO, Prod());
        }

        /* broadcast redux results from lane 0 */
        SBOp = hipcub::ShuffleIndex<WARP_SIZE>( SBOp, 0, FULL_WARP_MASK );
        prod_SBO = hipcub::ShuffleIndex<WARP_SIZE>( prod_SBO, 0, FULL_WARP_MASK );

        /* modifications to match Adri's code - 09/01/09 */
        if ( vlpex_j >= 0.0 )
        {
            vlpadj = 0.0;
            dSBO2 = prod_SBO - 1.0;
        }
        else
        {
            vlpadj = nlp_j;
            dSBO2 = (prod_SBO - 1.0) * (1.0 - p_val8 * dDelta_lp_j);
        }

        SBO = SBOp + (1.0 - prod_SBO) * (-Delta_boc_j - p_val8 * vlpadj);
        dSBO1 = -8.0 * prod_SBO * ( Delta_boc_j + p_val8 * vlpadj );

        if ( SBO <= 0.0 )
        {
            SBO2 = 0.0;
            CSBO2 = 0.0;
        }
        else if ( SBO > 0.0 && SBO <= 1.0 )
        {
            SBO2 = POW( SBO, p_val9 );
            CSBO2 = p_val9 * POW( SBO, p_val9 - 1.0 );
        }
        else if( SBO > 1.0 && SBO < 2.0 )
        {
            SBO2 = 2.0 - POW( 2.0 - SBO, p_val9 );
            CSBO2 = p_val9 * POW( 2.0 - SBO, p_val9 - 1.0 );
        }
        else
        {
            SBO2 = 2.0;
            CSBO2 = 0.0;
        }

        expval6 = (j < n) ? EXP( p_val6 * Delta_boc_j ) : 0.0;

        /* factors that depend only on atom j */
        const real exp_pen3_j = (j < n) ? EXP( -p_pen3 * Delta_j ) : 0.0;
        const real exp_pen4_j = (j < n) ? EXP(  p_pen4 * Delta_j ) : 0.0;
        const real exp_coa2_j = (j < n) ? EXP( p_coa2 * Delta_boc_j ) : 0.0;
        const real exp_val10_j = (j < n) ? EXP( -p_val10 * (2.0 - SBO2) ) : 0.0;

        /* One lane per ordered pair of bonds (pi, pk) of atom j, instead of a serial
         * loop over pi with the lanes spread over pk. The position of each angle in
         * the three-body list of bond pi is its rank among the bonds of j above the
         * cutoff, which keeps the list layout of the previous version. */
        int m, e, nvalid;
        lane_mask_t vm0, vm1;
        const int nb = end_j - start_j;

        vm0 = __ballot_sync( FULL_WARP_MASK, (start_j + lane_id < end_j)
                && (BL.BO[start_j + lane_id] - thb_cut >= 0.0) );
        vm1 = __ballot_sync( FULL_WARP_MASK, (start_j + warpSize + lane_id < end_j)
                && (BL.BO[start_j + warpSize + lane_id] - thb_cut >= 0.0) );
        nvalid = 0;
        for ( itr = 0, t = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, t += warpSize )
        {
            nvalid += LANE_POPC( __ballot_sync( FULL_WARP_MASK, (t < end_j)
                        && (BL.BO[t] - thb_cut >= 0.0) ) );
        }

        /* One lane per unordered pair of bonds (pi > pk) of atom j: the angle is
         * computed once and stored in the three-body lists of both bonds, and the
         * lane computes the energy and forces of the angle. */
        const int npair = nb * (nb - 1) / 2;
        auto rank_of = [&]( int qq ) -> int
        {
            int rr;
            if ( nb <= 2 * warpSize )
            {
                rr = (qq < warpSize) ? LANE_POPC( vm0 & LANE_LT_MASK( qq ) )
                    : LANE_POPC( vm0 ) + LANE_POPC( vm1 & LANE_LT_MASK( qq - warpSize ) );
            }
            else
            {
                rr = 0;
                for ( int tt = start_j; tt < start_j + qq; ++tt )
                {
                    if ( BL.BO[tt] - thb_cut >= 0.0 )
                    {
                        ++rr;
                    }
                }
            }
            return rr;
        };

        for ( itr = 0, m = lane_id; itr < (npair + warpSize - 1) / warpSize; ++itr, m += warpSize )
        {
            if ( m >= npair )
            {
                continue;
            }

            /* m = a (a - 1) / 2 + c with 0 <= c < a */
            int a = (int) ((1.0 + sqrt( 1.0 + 8.0 * (double) m )) * 0.5);
            while ( a * (a - 1) / 2 > m )
            {
                --a;
            }
            while ( (a + 1) * a / 2 <= m )
            {
                ++a;
            }
            pi = start_j + a;
            pk = start_j + (m - a * (a - 1) / 2);

            BOA_ij = BL.BO[pi] - thb_cut;
            BOA_jk = BL.BO[pk] - thb_cut;

            if ( BOA_ij < 0.0 || BOA_jk < 0.0 )
            {
                continue;
            }

            i = BL.nbr[pi];
            type_i = my_atoms[i].type;
            k = BL.nbr[pk];
            type_k = my_atoms[k].type;
            const int ok_i = (tbp[index_tbp(type_i, type_j, num_atom_types)].thbp_cnt_ij > 0
                    && (j < n || i < n)) ? 1 : 0;
            const int ok_k = (tbp[index_tbp(type_k, type_j, num_atom_types)].thbp_cnt_ij > 0
                    && (j < n || k < n)) ? 1 : 0;

            if ( ok_i == 0 && ok_k == 0 )
            {
                continue;
            }

            Calculate_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                    &theta, &cos_theta );

            if ( ok_k == 1 )
            {
                /* entry for bond pi in the list of bond pk (pk < pi, so the
                 * rank of pi counts pk itself, which is not in its own list) */
                e = Start_Index( pk, &thb_list ) + rank_of( pi - start_j ) - 1;
                TBL.thb[e] = i;
                TBL.pthb[e] = pi;
                TBL.theta[e] = theta;
            }

            if ( ok_i == 1 )
            {
                e = Start_Index( pi, &thb_list ) + rank_of( pk - start_j );

                Cdbo_ij = 0.0;
                CdDelta_i = 0.0;
                rvec_MakeZero( f_i );

                            TBL.thb[e] = k;
                            TBL.pthb[e] = pk;
                            TBL.theta[e] = theta;

                            sin_theta = SIN( theta );
                            if ( sin_theta < 1.0e-5 )
                            {
                                sin_theta = 1.0e-5;
                            }

                            /* Fortran ReaxFF code hard-codes the constant below
                             * as of 2019-02-27, so use that for now */
                            /* every angle is visited as (pi, pk) and (pk, pi), but energies and
                             * forces are accumulated only for pk < pi, so skip the other one */
                            if ( pk < pi && j < n && BOA_jk >= 0.0 && BL.BO[pi] * BL.BO[pk] >= 0.00001 )
//                            if ( j < n && BOA_jk >= 0.0 && BL.BO[pi] * BL.BO[pk] >= SQR(thb_cut) )
                            {
                                /* derivatives of the angle, needed only for the angles whose
                                 * forces are computed here (torsions recompute their own) */
                                rvec vdi, vdj, vdk;
                                Calculate_dCos_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                        &vdi, &vdj, &vdk );

                                /* factors that depend only on bond i-j */
                                const real total_bond_order_i = total_bond_order[i];
                                thbh_ijk = index_thbp(type_i, type_j, type_k, num_atom_types);

                                for ( cnt = 0; cnt < thbh[thbh_ijk].cnt; ++cnt )
                                {
                                    /* valence angle does not exist in the force field */
                                    if ( FABS(thbh[thbh_ijk].prm[cnt].p_val1) < 0.001 )
                                    {
                                        continue;
                                    }

                                    three_body_parameters const * const thbp = &thbh[thbh_ijk].prm[cnt];

                                    /* calculate valence angle energy */
                                    const real p_val1 = thbp->p_val1;
                                    const real p_val2 = thbp->p_val2;
                                    const real p_val4 = thbp->p_val4;
                                    const real p_val7 = thbp->p_val7;
                                    theta_00 = thbp->theta_00;

                                    /* one POW per bond: BOA^(p-1) = BOA^p / BOA */
                                    const real pow_ij = POW( BOA_ij, p_val4 );
                                    exp3ij = EXP( -p_val3 * pow_ij );
                                    f7_ij = 1.0 - exp3ij;
                                    Cf7ij = p_val3 * p_val4 * exp3ij
                                        * ((BOA_ij > 0.0) ? pow_ij / BOA_ij : POW( BOA_ij, p_val4 - 1.0 ));

                                    /* one POW per bond: BOA^(p-1) = BOA^p / BOA */
                                    const real pow_jk = POW( BOA_jk, p_val4 );
                                    exp3jk = EXP( -p_val3 * pow_jk );
                                    f7_jk = 1.0 - exp3jk;
                                    Cf7jk = p_val3 * p_val4 * exp3jk
                                        * ((BOA_jk > 0.0) ? pow_jk / BOA_jk : POW( BOA_jk, p_val4 - 1.0 ));

                                    expval7 = EXP( -p_val7 * Delta_boc_j );
                                    trm8 = 1.0 + expval6 + expval7;
                                    f8_Dj = p_val5 - (p_val5 - 1.0) * (2.0 + expval6) / trm8;
                                    Cf8j = ( (1.0 - p_val5) / SQR(trm8) )
                                        * (p_val6 * expval6 * trm8
                                                - (2.0 + expval6) * ( p_val6 * expval6 - p_val7 * expval7) );

                                    theta_0 = 180.0 - theta_00 * (1.0 - exp_val10_j);
                                    theta_0 = DEG2RAD( theta_0 );

                                    expval2theta = p_val1 * EXP(-p_val2 * SQR(theta_0 - theta));
                                    if ( p_val1 >= 0.0 )
                                    {
                                        expval12theta = p_val1 - expval2theta;
                                    }
                                    /* to avoid linear Me-H-Me angles (6/6/06) */
                                    else
                                    {
                                        expval12theta = -expval2theta;
                                    }

                                    CEval1 = Cf7ij * f7_jk * f8_Dj * expval12theta;
                                    CEval2 = Cf7jk * f7_ij * f8_Dj * expval12theta;
                                    CEval3 = Cf8j * f7_ij * f7_jk * expval12theta;
                                    CEval4 = 2.0 * p_val2 * f7_ij * f7_jk * f8_Dj
                                        * expval2theta * (theta_0 - theta);

                                    Ctheta_0 = p_val10 * DEG2RAD(theta_00)
                                        * exp_val10_j;

                                    CEval5 = CEval4 * Ctheta_0 * CSBO2;
                                    CEval6 = CEval5 * dSBO1;
                                    CEval7 = CEval5 * dSBO2;
                                    CEval8 = CEval4 / sin_theta;

                                    if ( pk < pi )
                                    {
                                        e_ang_ += f7_ij * f7_jk * f8_Dj * expval12theta;
                                    }

                                    /* calculate penalty for double bonds in valency angles; the
                                     * coefficient is zero for most angle types, and then none of
                                     * the terms (and none of their exponentials) is needed */
                                    const real p_pen1 = thbp->p_pen1;

                                    if ( p_pen1 != 0.0 )
                                    {
                                        exp_pen2ij = EXP( -p_pen2 * SQR( BOA_ij - 2.0 ) );
                                        exp_pen2jk = EXP( -p_pen2 * SQR( BOA_jk - 2.0 ) );
                                        exp_pen3 = exp_pen3_j;
                                        exp_pen4 = exp_pen4_j;
                                        trm_pen34 = 1.0 + exp_pen3 + exp_pen4;
                                        f9_Dj = ( 2.0 + exp_pen3 ) / trm_pen34;
                                        Cf9j = (-p_pen3 * exp_pen3 * trm_pen34
                                                - (2.0 + exp_pen3) * ( -p_pen3 * exp_pen3
                                                    + p_pen4 * exp_pen4 )) / SQR( trm_pen34 );

                                        e_pen = p_pen1 * f9_Dj * exp_pen2ij * exp_pen2jk;
                                        if ( pk < pi )
                                        {
                                            e_pen_ += e_pen;
                                        }

                                        CEpen1 = e_pen * Cf9j / f9_Dj;
                                        temp = -2.0 * p_pen2 * e_pen;
                                        CEpen2 = temp * (BOA_ij - 2.0);
                                        CEpen3 = temp * (BOA_jk - 2.0);
                                    }
                                    else
                                    {
                                        CEpen1 = 0.0;
                                        CEpen2 = 0.0;
                                        CEpen3 = 0.0;
                                    }

                                    /* calculate valency angle conjugation energy; the coefficient
                                     * is zero for most angle types as well */
                                    const real p_coa1 = thbp->p_coa1;

                                    if ( p_coa1 != 0.0 )
                                    {
                                        const real exp_coa_ij = EXP( -p_coa4 * SQR(BOA_ij - 1.5) )
                                            * EXP( -p_coa3 * SQR(total_bond_order_i - BOA_ij) );

                                        exp_coa2 = exp_coa2_j;
                                        e_coa = p_coa1
                                            * exp_coa_ij
                                            * EXP( -p_coa4 * SQR(BOA_jk - 1.5) )
                                            * EXP( -p_coa3 * SQR(total_bond_order[k] - BOA_jk) )
                                            / (1.0 + exp_coa2);

                                        if ( pk < pi )
                                        {
                                            e_coa_ += e_coa;
                                        }

                                        CEcoa1 = -2.0 * p_coa4 * (BOA_ij - 1.5) * e_coa;
                                        CEcoa2 = -2.0 * p_coa4 * (BOA_jk - 1.5) * e_coa;
                                        CEcoa3 = -p_coa2 * exp_coa2 * e_coa / (1.0 + exp_coa2);
                                        CEcoa4 = -2.0 * p_coa3 * (total_bond_order_i - BOA_ij) * e_coa;
                                        CEcoa5 = -2.0 * p_coa3 * (total_bond_order[k] - BOA_jk) * e_coa;
                                    }
                                    else
                                    {
                                        CEcoa1 = 0.0;
                                        CEcoa2 = 0.0;
                                        CEcoa3 = 0.0;
                                        CEcoa4 = 0.0;
                                        CEcoa5 = 0.0;
                                    }

                                    /* calculate force contributions */
                                    if ( pk < pi )
                                    {
                                        Cdbo_ij += CEval1 + CEpen2 + (CEcoa1 - CEcoa4);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                        atomicAdd( &BL.Cdbo[pk], CEval2 + CEpen3 + (CEcoa2 - CEcoa5) );
#else
                                        atomicAdd( &BL.Cdbo[pk], CEval2 + CEpen3 + (CEcoa2 - CEcoa5) );
#endif
                                        CdDelta_j += (CEval3 + CEval7) + CEpen1 + CEcoa3;
                                        CdDelta_i += CEcoa4;
#if defined(GPU_KERNEL_ATOMIC)
                                        if ( CEcoa5 != 0.0 )
                                        {
                                            atomicAdd( &CdDelta[k], CEcoa5 );
                                        }
#else
                                        BL.CdDelta_val[pk] += CEcoa5;
#endif

                                        /* the SBO derivative terms are the same for every bond t of atom j
                                         * up to a per-bond factor, so sum them here and apply them once
                                         * per bond after the loops over the angles */
                                        CEval5_sum += CEval5;
                                        CEval6_sum += CEval6;

                                        rvec_ScaledAdd( f_i, CEval8, vdi );
                                        rvec_ScaledAdd( f_j, CEval8, vdj );
#if defined(GPU_KERNEL_ATOMIC)
                                        atomic_rvecScaledAdd( f[k], CEval8, vdk );
#else
                                        rvec_ScaledAdd( BL.f_val[pk], CEval8, vdk );
#endif
                                    }
                                }
                            }

                if ( Cdbo_ij != 0.0 || CdDelta_i != 0.0
                        || f_i[0] != 0.0 || f_i[1] != 0.0 || f_i[2] != 0.0 )
                {
                    atomicAdd( &BL.Cdbo[pi], Cdbo_ij );
                    atomicAdd( &CdDelta[i], CdDelta_i );
                    atomic_rvecAdd( f[i], f_i );
                }
            }
        }

        /* end of the three-body list of every bond of atom j, one bond per lane */
        for ( itr = 0, t = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, t += warpSize )
        {
            if ( t < end_j )
            {
                i = BL.nbr[t];
                e = Start_Index( t, &thb_list );

                if ( tbp[index_tbp(my_atoms[i].type, type_j, num_atom_types)].thbp_cnt_ij > 0
                        && BL.BO[t] - thb_cut >= 0.0 && (j < n || i < n) )
                {
                    e += nvalid - 1;
                }

                Set_End_Index( t, e, &thb_list );
            }
        }

        if ( j < n )
        {
            CdDelta_j = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CdDelta_j);
            f_j[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[0]);
            f_j[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[1]);
            f_j[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[2]);
            e_ang_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_ang_);
            e_coa_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_coa_);
            e_pen_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_pen_);

            CEval5_sum = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CEval5_sum);
            CEval6_sum = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CEval6_sum);
        }

        /* broadcast redux results from lane 0 */
        CEval5_sum = hipcub::ShuffleIndex<WARP_SIZE>( CEval5_sum, 0, FULL_WARP_MASK );
        CEval6_sum = hipcub::ShuffleIndex<WARP_SIZE>( CEval6_sum, 0, FULL_WARP_MASK );

        /* SBO derivative terms for all bonds of atom j, one bond per lane */
        for ( itr = 0, t = start_j + lane_id; itr < nitr_j; ++itr )
        {
            if ( t < end_j )
            {
                temp_bo_jt = BL.BO[t];
                temp = CUBE( temp_bo_jt );
                pBOjt7 = temp * temp * temp_bo_jt;

                atomicAdd( &BL.Cdbo[t], CEval6_sum * pBOjt7 );
                atomicAdd( &BL.Cdbopi[t], CEval5_sum );
                atomicAdd( &BL.Cdbopi2[t], CEval5_sum );
            }

            t += warpSize;
        }

        if ( lane_id == 0 )
        {
#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
            atomic_rvecAdd( f[j], f_j );
            atomicAdd( &CdDelta[j], CdDelta_j );
#else
            rvec_Add( f[j], f_j );
            CdDelta[j] += CdDelta_j;
#endif
#if defined(GPU_ATOMIC_EV)
            atomicAdd( (double *) e_ang_g, (double) e_ang_ );
            atomicAdd( (double *) e_coa_g, (double) e_coa_ );
            atomicAdd( (double *) e_pen_g, (double) e_pen_ );
#else
            e_ang_g[j] = e_ang_;
            e_coa_g[j] = e_coa_;
            e_pen_g[j] = e_pen_;
#endif
        }
    }

#undef BL
#undef TBL
}


/* lanes per atom in k_valence_angles_list_opt (logical warps, see gpu_helpers.h) */
#ifndef LW_VAL_LIST
  #define LW_VAL_LIST LW_SHORT_LIST(8)
#endif

/* List part of the valence angle kernel (see k_valence_angles_pairs): bond order
 * sums of atom j, the three-body lists, and the records of the angles with energy */
/* step 66: register cap through launch bounds */
#ifndef LB_VAL_LIST
#define LB_VAL_LIST (5)
#endif
GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_VAL_LIST) k_valence_angles_list_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        real thb_cut, real const * const total_bond_order, real const * const Delta_boc,
        real const * const Delta, real const * const dDelta_lp, real const * const nlp,
        real const * const vlpex, real * const CdDelta, rvec * const f,
        const reax_list bond_list, reax_list thb_list, int n, int N,
        int num_atom_types, real * const e_ang_g, real * const e_pen_g, real * const e_coa_g,
        int const * const thb_total, real * const vj, real * const acc56,
        int * const rec_cnt, int * const rec_j, int * const rec_pi, int * const rec_pk,
        real * const rec_theta, rec_layout rec_lay,
        vdw_atom const * const ap, int smooth )
{
    /* three-body list too small (deferred size check): do nothing,
     * all ranks compute the step again with a larger list (Repeat_Step) */
    if ( *thb_total > thb_list.max_intrs )
    {
        return;
    }

    extern __shared__ hipcub::WarpScan<int>::TempStorage temp_i[];
    hipcub::WarpReduce<double>::TempStorage *temp_d;
    int i, j, pi, k, pk, t, thread_id, warp_id, lane_id, itr;
    int type_i, type_j, type_k;
    int start_j, end_j;
    int cnt, num_thb_intrs, offset, flag, thbh_ijk;
    real temp, temp_bo_jt, pBOjt7;
    real trm8, expval6, expval7, expval2theta, expval12theta, exp3ij, exp3jk;
    real exp_pen2ij, exp_pen2jk, exp_pen3, exp_pen4, trm_pen34, exp_coa2;
    real dSBO1, dSBO2, SBO, SBO2, CSBO2, SBOp, prod_SBO, vlpadj;
    real CEval1, CEval2, CEval3, CEval4, CEval5, CEval6, CEval7, CEval8;
    real CEpen1, CEpen2, CEpen3;
    real e_ang_, e_coa, e_coa_, e_pen, e_pen_;
    real CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
    real Cf7ij, Cf7jk, Cf8j, Cf9j;
    real f7_ij, f7_jk, f8_Dj, f9_Dj;
    real Ctheta_0, theta_0, theta_00, theta, cos_theta, sin_theta;
    real BOA_ij, BOA_jk;
    real Cdbo_ij, CdDelta_i, CdDelta_j, CEval5_sum, CEval6_sum;
    rvec f_i, f_j;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* LW_VAL_LIST lanes of a warp are assigned the interactions of one atom */
    j = thread_id / LW_VAL_LIST;

    if ( j >= N )
    {
        return;
    }

    /* per-atom outputs of the pair kernel start from zero */
    if ( threadIdx.x % LW_VAL_LIST == 0 )
    {
        e_ang_g[j] = 0.0;
        e_pen_g[j] = 0.0;
        e_coa_g[j] = 0.0;
        acc56[2 * j] = 0.0;
        acc56[2 * j + 1] = 0.0;
    }

    type_j = VTYPE(j);

    if ( sbp[type_j].thbp_cnt_j > 0 )
    {
        temp_d = (hipcub::WarpReduce<double>::TempStorage *) &temp_i[blockDim.x / warpSize];
        warp_id = threadIdx.x / warpSize;
        lane_id = thread_id % LW_VAL_LIST;
        const real p_pen2 = gp_l[19];
        const real p_pen3 = gp_l[20];
        const real p_pen4 = gp_l[21];
        const real p_coa2 = gp_l[2];
        const real p_coa3 = gp_l[38];
        const real p_coa4 = gp_l[30];
        const real p_val6 = gp_l[14];
        const real p_val8 = gp_l[33];
        const real p_val9 = gp_l[16];
        const real p_val10 = gp_l[17];
        e_ang_ = 0.0;
        e_coa_ = 0.0;
        e_pen_ = 0.0;
        const real Delta_boc_j = Delta_boc[j];
        const real Delta_j = Delta[j];
        const real dDelta_lp_j = dDelta_lp[j];
        const real nlp_j = nlp[j];
        const real vlpex_j = vlpex[j];
        CdDelta_j = 0.0;
        CEval5_sum = 0.0;
        CEval6_sum = 0.0;
        rvec_MakeZero( f_j );

        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        /* a ghost atom j only needs its angles stored for the torsions: energies and
         * forces are computed for native j, so skip the per-atom terms, the
         * reductions and the per-bond derivative terms for ghosts */
        const int nitr_j = (j < n) ? (end_j - start_j + LW_VAL_LIST - 1) / LW_VAL_LIST : 0;
        const real p_val3 = sbp[type_j].p_val3;
        const real p_val5 = sbp[type_j].p_val5;

        /* sum of pi and pi-pi BO terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        SBOp = 0.0;
        /* product of e^{-BO_j^8} terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        prod_SBO = 1.0;

        for ( itr = 0, t = start_j + lane_id; itr < nitr_j; ++itr )
        {
            if ( t < end_j )
            {
                SBOp += BL.BO_pi[t] + BL.BO_pi2[t];
                temp = SQR( BL.BO[t] );
                temp *= temp;
                temp *= temp;
                prod_SBO *= EXP( -temp );
            }

            t += LW_VAL_LIST;
        }

        if ( j < n )
        {
            SBOp = LW_SUM( LW_VAL_LIST, temp_d[warp_id], SBOp );
            prod_SBO = LW_PROD( LW_VAL_LIST, temp_d[warp_id], prod_SBO );
        }

        /* broadcast redux results from lane 0 */
        SBOp = LW_LANE0( LW_VAL_LIST, SBOp );
        prod_SBO = LW_LANE0( LW_VAL_LIST, prod_SBO );

        /* modifications to match Adri's code - 09/01/09 */
        if ( vlpex_j >= 0.0 )
        {
            vlpadj = 0.0;
            dSBO2 = prod_SBO - 1.0;
        }
        else
        {
            vlpadj = nlp_j;
            dSBO2 = (prod_SBO - 1.0) * (1.0 - p_val8 * dDelta_lp_j);
        }

        SBO = SBOp + (1.0 - prod_SBO) * (-Delta_boc_j - p_val8 * vlpadj);
        dSBO1 = -8.0 * prod_SBO * ( Delta_boc_j + p_val8 * vlpadj );

        if ( smooth >= REAXFF_SMOOTH_TAPER_2020 )
        {
            /* fifth order switch of the 2020 paper */
            SBO2 = Smooth_SBO2( SBO, &CSBO2 );
        }
        else if ( SBO <= 0.0 )
        {
            SBO2 = 0.0;
            CSBO2 = 0.0;
        }
        else if ( SBO > 0.0 && SBO <= 1.0 )
        {
            SBO2 = POW( SBO, p_val9 );
            CSBO2 = p_val9 * POW( SBO, p_val9 - 1.0 );
        }
        else if( SBO > 1.0 && SBO < 2.0 )
        {
            SBO2 = 2.0 - POW( 2.0 - SBO, p_val9 );
            CSBO2 = p_val9 * POW( 2.0 - SBO, p_val9 - 1.0 );
        }
        else
        {
            SBO2 = 2.0;
            CSBO2 = 0.0;
        }

        expval6 = (j < n) ? EXP( p_val6 * Delta_boc_j ) : 0.0;

        /* factors that depend only on atom j */
        const real exp_pen3_j = (j < n) ? EXP( -p_pen3 * Delta_j ) : 0.0;
        const real exp_pen4_j = (j < n) ? EXP(  p_pen4 * Delta_j ) : 0.0;
        const real exp_coa2_j = (j < n) ? EXP( p_coa2 * Delta_boc_j ) : 0.0;
        const real exp_val10_j = (j < n) ? EXP( -p_val10 * (2.0 - SBO2) ) : 0.0;

        /* One lane per ordered pair of bonds (pi, pk) of atom j, instead of a serial
         * loop over pi with the lanes spread over pk. The position of each angle in
         * the three-body list of bond pi is its rank among the bonds of j above the
         * cutoff, which keeps the list layout of the previous version. */
        int m, e, nvalid;
        lane_mask_t vm0, vm1;
        const int nb = end_j - start_j;

        /* bit q of (vm0, vm1): bond q of atom j is above the cutoff, for the first
         * 2 * WARP_SIZE bonds whatever the width of the logical warp */
        vm0 = 0;
        vm1 = 0;
        nvalid = 0;
        for ( itr = 0, t = start_j + lane_id; itr < (nb + LW_VAL_LIST - 1) / LW_VAL_LIST; ++itr, t += LW_VAL_LIST )
        {
            const lane_mask_t vm = lw_ballot<LW_VAL_LIST>( (t < end_j)
                    && (BL.BO[t] - thb_cut >= 0.0) );

            if ( itr * LW_VAL_LIST < WARP_SIZE )
            {
                vm0 |= vm << (itr * LW_VAL_LIST);
            }
            else if ( itr * LW_VAL_LIST < 2 * WARP_SIZE )
            {
                vm1 |= vm << (itr * LW_VAL_LIST - WARP_SIZE);
            }
            nvalid += LANE_POPC( vm );
        }

        /* One lane per unordered pair of bonds (pi > pk) of atom j: the angle is
         * computed once and stored in the three-body lists of both bonds, and the
         * lane computes the energy and forces of the angle. */
        const int npair = nb * (nb - 1) / 2;
        auto rank_of = [&]( int qq ) -> int
        {
            int rr;
            if ( nb <= 2 * WARP_SIZE )
            {
                rr = (qq < WARP_SIZE) ? LANE_POPC( vm0 & LANE_LT_MASK( qq ) )
                    : LANE_POPC( vm0 ) + LANE_POPC( vm1 & LANE_LT_MASK( qq - WARP_SIZE ) );
            }
            else
            {
                rr = 0;
                for ( int tt = start_j; tt < start_j + qq; ++tt )
                {
                    if ( BL.BO[tt] - thb_cut >= 0.0 )
                    {
                        ++rr;
                    }
                }
            }
            return rr;
        };

        /* factors of atom j for the pair kernel */
        if ( lane_id == 0 && j < n )
        {
            real * const v = &vj[8 * j];
            v[0] = expval6;
            v[1] = exp_pen3_j;
            v[2] = exp_pen4_j;
            v[3] = exp_coa2_j;
            v[4] = exp_val10_j;
            v[5] = CSBO2;
            v[6] = dSBO1;
            v[7] = dSBO2;
        }

        /* One lane per unordered pair of bonds of atom j: compute the angle and store it
         * in the three-body lists of both bonds. The pairs whose energy and forces are
         * needed are appended to a packed record array, and k_valence_angles_pairs
         * computes them with one thread per record, so that no lane idles through the
         * angle math. */
        for ( itr = 0, m = lane_id; itr < (npair + LW_VAL_LIST - 1) / LW_VAL_LIST; ++itr, m += LW_VAL_LIST )
        {
            int energy = 0;

            pi = 0;
            pk = 0;
            theta = 0.0;

            if ( m < npair )
            {
                /* m = a (a - 1) / 2 + c with 0 <= c < a */
                int a = (int) ((1.0 + sqrt( 1.0 + 8.0 * (double) m )) * 0.5);
                while ( a * (a - 1) / 2 > m )
                {
                    --a;
                }
                while ( (a + 1) * a / 2 <= m )
                {
                    ++a;
                }
                pi = start_j + a;
                pk = start_j + (m - a * (a - 1) / 2);

                BOA_ij = BL.BO[pi] - thb_cut;
                BOA_jk = BL.BO[pk] - thb_cut;

                if ( BOA_ij >= 0.0 && BOA_jk >= 0.0 )
                {
                    i = BL.nbr[pi];
                    type_i = VTYPE(i);
                    k = BL.nbr[pk];
                    type_k = VTYPE(k);
                    const int ok_i = (tbp[index_tbp(type_i, type_j, num_atom_types)].thbp_cnt_ij > 0
                            && (j < n || i < n)) ? 1 : 0;
                    const int ok_k = (tbp[index_tbp(type_k, type_j, num_atom_types)].thbp_cnt_ij > 0
                            && (j < n || k < n)) ? 1 : 0;

                    if ( ok_i == 1 || ok_k == 1 )
                    {
                        Calculate_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                &theta, &cos_theta );

                        if ( ok_k == 1 )
                        {
                            /* entry for bond pi in the list of bond pk (pk < pi, so the
                             * rank of pi counts pk itself, which is not in its own list) */
                            e = Start_Index( pk, &thb_list ) + rank_of( pi - start_j ) - 1;
                            TBL.thb[e] = i;
                            TBL.pthb[e] = pi;
                            TBL.theta[e] = theta;
                        }

                        if ( ok_i == 1 )
                        {
                            e = Start_Index( pi, &thb_list ) + rank_of( pk - start_j );
                            TBL.thb[e] = k;
                            TBL.pthb[e] = pk;
                            TBL.theta[e] = theta;

                            /* Fortran ReaxFF code hard-codes the constant below
                             * as of 2019-02-27, so use that for now */
                            if ( j < n && (smooth > 0 || BL.BO[pi] * BL.BO[pk] >= 0.00001) )
                            {
                                energy = 1;
                            }
                        }
                    }
                }
            }

            const lane_mask_t en = lw_ballot<LW_VAL_LIST>( energy == 1 );

            if ( en != 0 )
            {
                const int r = rec_append<LW_VAL_LIST>( rec_lay, rec_cnt, en, lane_id, energy == 1 );

                if ( r >= 0 )
                {
                    rec_j[r] = j;
                    rec_pi[r] = pi;
                    rec_pk[r] = pk;
                    rec_theta[r] = theta;
                }
            }
        }

        /* end of the three-body list of every bond of atom j, one bond per lane */
        for ( itr = 0, t = start_j + lane_id; itr < (nb + LW_VAL_LIST - 1) / LW_VAL_LIST; ++itr, t += LW_VAL_LIST )
        {
            if ( t < end_j )
            {
                i = BL.nbr[t];
                e = Start_Index( t, &thb_list );
                if ( tbp[index_tbp(VTYPE(i), type_j, num_atom_types)].thbp_cnt_ij > 0
                        && BL.BO[t] - thb_cut >= 0.0 && (j < n || i < n) )
                {
                    e += nvalid - 1;
                }
                Set_End_Index( t, e, &thb_list );
            }
        }
    }

#undef BL
#undef TBL
}


/* Energy and forces of the valence angles recorded by k_valence_angles_list_opt,
 * one thread per angle. Sums over an atom or a bond go through atomic adds. */
/* step 59: register cap through launch bounds (blocks of at most
 * GPU_BLOCK_SIZE threads, LB_VAL_PAIRS blocks per SM) */
#ifndef LB_VAL_PAIRS
#define LB_VAL_PAIRS (2)
#endif
GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_VAL_PAIRS) k_valence_angles_pairs( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        three_body_header const * const thbh, real thb_cut,
        real const * const total_bond_order, real const * const Delta_boc,
        real * const CdDelta, rvec * const f, const reax_list bond_list,
        int num_atom_types, real * const e_ang_g, real * const e_pen_g, real * const e_coa_g,
        real const * const vj, real * const acc56, int const * const rec_cnt,
        int const * const rec_j, int const * const rec_pi, int const * const rec_pk,
        real const * const rec_theta, rec_layout rec_lay, int nthreads,
        vdw_atom const * const ap, int f_soa, int upd, int smooth )
{
#define BL (bond_list.bond_list_gpu)
    const rec_range rr = rec_thread_range( rec_lay, rec_cnt, nthreads );
    const real p_pen2 = gp_l[19];
    const real p_pen3 = gp_l[20];
    const real p_pen4 = gp_l[21];
    const real p_coa2 = gp_l[2];
    const real p_coa3 = gp_l[38];
    const real p_coa4 = gp_l[30];
    const real p_val6 = gp_l[14];
    const real p_val10 = gp_l[17];

    for ( int q = rr.first; q < rr.num; q += rr.stride )
    {
        const int r = rr.off + q;
        const int j = rec_j[r];
        const int pi = rec_pi[r];
        const int pk = rec_pk[r];
        const real theta = rec_theta[r];
        const int i = BL.nbr[pi];
        const int k = BL.nbr[pk];
        const int type_i = VTYPE(i);
        const int type_j = VTYPE(j);
        const int type_k = VTYPE(k);
        const real BOA_ij = BL.BO[pi] - thb_cut;
        const real BOA_jk = BL.BO[pk] - thb_cut;
        real const * const v = &vj[8 * j];
        const real expval6 = v[0];
        const real exp_pen3_j = v[1];
        const real exp_pen4_j = v[2];
        const real exp_coa2_j = v[3];
        const real exp_val10_j = v[4];
        const real CSBO2 = v[5];
        const real dSBO1 = v[6];
        const real dSBO2 = v[7];
        const real Delta_boc_j = Delta_boc[j];
        const real p_val3 = sbp[type_j].p_val3;
        const real p_val5 = sbp[type_j].p_val5;
        const real total_bond_order_i = total_bond_order[i];
        const int thbh_ijk = index_thbp(type_i, type_j, type_k, num_atom_types);
        real sin_theta, Cdbo_ij, Cdbo_jk, CdDelta_i, CdDelta_j, CdDelta_k;
        real C5, C6, C8, e_ang_, e_pen_, e_coa_;
        int any;

        rvec dv_ij, dv_jk;
        rvec_Copy( dv_ij, BL.dvec[pi] );
        rvec_Copy( dv_jk, BL.dvec[pk] );
        const real d_ij = BL.d[pi];
        const real d_jk = BL.d[pk];

        if ( ap != NULL )
        {
            /* theta = acos(c) lies in [0, pi], so sin(theta) = sqrt(1 - c^2) */
            real c = rvec_Dot( dv_ij, dv_jk ) / ( d_ij * d_jk );
            if ( c > 1.0 )
            {
                c = 1.0;
            }
            if ( c < -1.0 )
            {
                c = -1.0;
            }
            sin_theta = SQRT( 1.0 - c * c );
        }
        else
        {
            sin_theta = SIN( theta );
        }
        if ( sin_theta < 1.0e-5 )
        {
            sin_theta = 1.0e-5;
        }

        Cdbo_ij = 0.0;
        Cdbo_jk = 0.0;
        CdDelta_i = 0.0;
        CdDelta_j = 0.0;
        CdDelta_k = 0.0;
        C5 = 0.0;
        C6 = 0.0;
        C8 = 0.0;
        e_ang_ = 0.0;
        e_pen_ = 0.0;
        e_coa_ = 0.0;
        any = 0;

        for ( int cnt = 0; cnt < thbh[thbh_ijk].cnt; ++cnt )
        {
            /* valence angle does not exist in the force field */
            if ( FABS(thbh[thbh_ijk].prm[cnt].p_val1) < 0.001 )
            {
                continue;
            }

            three_body_parameters const * const thbp = &thbh[thbh_ijk].prm[cnt];
            real CEpen1, CEpen2, CEpen3, CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
            real expval12theta;

            any = 1;

            /* calculate valence angle energy */
            const real p_val1 = thbp->p_val1;
            const real p_val2 = thbp->p_val2;
            const real p_val4 = thbp->p_val4;
            const real p_val7 = thbp->p_val7;
            const real theta_00 = thbp->theta_00;

            /* one POW per bond: BOA^(p-1) = BOA^p / BOA */
            const real pow_ij = POW( BOA_ij, p_val4 );
            const real exp3ij = EXP( -p_val3 * pow_ij );
            const real f7_ij = 1.0 - exp3ij;
            const real Cf7ij = p_val3 * p_val4 * exp3ij
                * ((BOA_ij > 0.0) ? pow_ij / BOA_ij : POW( BOA_ij, p_val4 - 1.0 ));

            const real pow_jk = POW( BOA_jk, p_val4 );
            const real exp3jk = EXP( -p_val3 * pow_jk );
            const real f7_jk = 1.0 - exp3jk;
            const real Cf7jk = p_val3 * p_val4 * exp3jk
                * ((BOA_jk > 0.0) ? pow_jk / BOA_jk : POW( BOA_jk, p_val4 - 1.0 ));

            const real expval7 = EXP( -p_val7 * Delta_boc_j );
            const real trm8 = 1.0 + expval6 + expval7;
            const real f8_Dj = p_val5 - (p_val5 - 1.0) * (2.0 + expval6) / trm8;
            const real Cf8j = ( (1.0 - p_val5) / SQR(trm8) )
                * (p_val6 * expval6 * trm8
                        - (2.0 + expval6) * ( p_val6 * expval6 - p_val7 * expval7) );

            real theta_0 = 180.0 - theta_00 * (1.0 - exp_val10_j);
            theta_0 = DEG2RAD( theta_0 );

            const real expval2theta = p_val1 * EXP(-p_val2 * SQR(theta_0 - theta));
            if ( p_val1 >= 0.0 )
            {
                expval12theta = p_val1 - expval2theta;
            }
            /* to avoid linear Me-H-Me angles (6/6/06) */
            else
            {
                expval12theta = -expval2theta;
            }

            const real CEval1 = Cf7ij * f7_jk * f8_Dj * expval12theta;
            const real CEval2 = Cf7jk * f7_ij * f8_Dj * expval12theta;
            const real CEval3 = Cf8j * f7_ij * f7_jk * expval12theta;
            const real CEval4 = 2.0 * p_val2 * f7_ij * f7_jk * f8_Dj
                * expval2theta * (theta_0 - theta);
            const real Ctheta_0 = p_val10 * DEG2RAD(theta_00)
                * exp_val10_j;
            const real CEval5 = CEval4 * Ctheta_0 * CSBO2;
            const real CEval6 = CEval5 * dSBO1;
            const real CEval7 = CEval5 * dSBO2;
            const real CEval8 = CEval4 / sin_theta;

            e_ang_ += f7_ij * f7_jk * f8_Dj * expval12theta;

            /* penalty for double bonds in valency angles; the coefficient is zero
             * for most angle types */
            const real p_pen1 = thbp->p_pen1;
            if ( p_pen1 != 0.0 )
            {
                const real exp_pen2ij = EXP( -p_pen2 * SQR( BOA_ij - 2.0 ) );
                const real exp_pen2jk = EXP( -p_pen2 * SQR( BOA_jk - 2.0 ) );
                const real exp_pen3 = exp_pen3_j;
                const real exp_pen4 = exp_pen4_j;
                const real trm_pen34 = 1.0 + exp_pen3 + exp_pen4;
                const real f9_Dj = ( 2.0 + exp_pen3 ) / trm_pen34;
                const real Cf9j = (-p_pen3 * exp_pen3 * trm_pen34
                        - (2.0 + exp_pen3) * ( -p_pen3 * exp_pen3
                            + p_pen4 * exp_pen4 )) / SQR( trm_pen34 );
                const real e_pen = p_pen1 * f9_Dj * exp_pen2ij * exp_pen2jk;
                const real temp = -2.0 * p_pen2 * e_pen;

                e_pen_ += e_pen;
                CEpen1 = e_pen * Cf9j / f9_Dj;
                CEpen2 = temp * (BOA_ij - 2.0);
                CEpen3 = temp * (BOA_jk - 2.0);
            }
            else
            {
                CEpen1 = 0.0;
                CEpen2 = 0.0;
                CEpen3 = 0.0;
            }

            /* valency angle conjugation energy; the coefficient is zero for most
             * angle types as well */
            const real p_coa1 = thbp->p_coa1;
            if ( p_coa1 != 0.0 )
            {
                const real exp_coa_ij = EXP( -p_coa4 * SQR(BOA_ij - 1.5) )
                    * EXP( -p_coa3 * SQR(total_bond_order_i - BOA_ij) );
                const real exp_coa2 = exp_coa2_j;
                const real e_coa = p_coa1
                    * exp_coa_ij
                    * EXP( -p_coa4 * SQR(BOA_jk - 1.5) )
                    * EXP( -p_coa3 * SQR(total_bond_order[k] - BOA_jk) )
                    / (1.0 + exp_coa2);

                e_coa_ += e_coa;
                CEcoa1 = -2.0 * p_coa4 * (BOA_ij - 1.5) * e_coa;
                CEcoa2 = -2.0 * p_coa4 * (BOA_jk - 1.5) * e_coa;
                CEcoa3 = -p_coa2 * exp_coa2 * e_coa / (1.0 + exp_coa2);
                CEcoa4 = -2.0 * p_coa3 * (total_bond_order_i - BOA_ij) * e_coa;
                CEcoa5 = -2.0 * p_coa3 * (total_bond_order[k] - BOA_jk) * e_coa;
            }
            else
            {
                CEcoa1 = 0.0;
                CEcoa2 = 0.0;
                CEcoa3 = 0.0;
                CEcoa4 = 0.0;
                CEcoa5 = 0.0;
            }

            /* force contributions */
            Cdbo_ij += CEval1 + CEpen2 + (CEcoa1 - CEcoa4);
            Cdbo_jk += CEval2 + CEpen3 + (CEcoa2 - CEcoa5);
            CdDelta_j += (CEval3 + CEval7) + CEpen1 + CEcoa3;
            CdDelta_i += CEcoa4;
            CdDelta_k += CEcoa5;
            C5 += CEval5;
            C6 += CEval6;
            C8 += CEval8;
        }

        if ( any == 1 && smooth > 0 )
        {
            /* smooth variants: the angle, penalty and coalition terms times
             * S(BO_ij) S(BO_jk), S rising from thb_cut to 4 thb_cut (2019 paper) */
            real dS_ij, dS_jk;
            const real S_ij = Smooth_BO_Taper( BL.BO[pi], thb_cut, &dS_ij );
            const real S_jk = Smooth_BO_Taper( BL.BO[pk], thb_cut, &dS_jk );
            const real T = S_ij * S_jk;
            const real e_sum = e_ang_ + e_pen_ + e_coa_;

            Cdbo_ij = Cdbo_ij * T + e_sum * dS_ij * S_jk;
            Cdbo_jk = Cdbo_jk * T + e_sum * S_ij * dS_jk;
            CdDelta_i *= T;
            CdDelta_j *= T;
            CdDelta_k *= T;
            C5 *= T;
            C6 *= T;
            C8 *= T;
            e_ang_ *= T;
            e_pen_ *= T;
            e_coa_ *= T;
        }

        if ( any == 1 )
        {
            rvec vdi, vdj, vdk;

            Calculate_dCos_Theta( dv_ij, d_ij, dv_jk, d_jk,
                    &vdi, &vdj, &vdk );

            atomicAdd( &BL.Cdbo[pi], Cdbo_ij );
            atomicAdd( &BL.Cdbo[pk], Cdbo_jk );
            atomicAdd( &CdDelta[j], CdDelta_j );
            if ( CdDelta_i != 0.0 )
            {
                atomicAdd( &CdDelta[i], CdDelta_i );
            }
            if ( CdDelta_k != 0.0 )
            {
                atomicAdd( &CdDelta[k], CdDelta_k );
            }
            /* f: main force array (f_soa 0) or the buffer with one array per
             * component, see GPU_BONDED_F_SOA in gpu_helpers.h */
            atomic_forceScaledAdd( f, f_soa, i, C8, vdi );
            atomic_forceScaledAdd( f, f_soa, j, C8, vdj );
            atomic_forceScaledAdd( f, f_soa, k, C8, vdk );
            /* the SBO derivative terms are the same for every bond of atom j up to a
             * per-bond factor: sum them per atom, k_valence_angles_sbo applies them */
            atomicAdd( &acc56[2 * j], C5 );
            atomicAdd( &acc56[2 * j + 1], C6 );
            /* the energies are summed only on the steps that report them */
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
        }
    }
#undef BL
}


/* SBO derivative terms of the valence angles for all bonds of atom j */
GPU_GLOBAL void k_valence_angles_sbo( real const * const acc56,
        const reax_list bond_list, int n )
{
#define BL (bond_list.bond_list_gpu)
    const int j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    const real C5 = acc56[2 * j];
    const real C6 = acc56[2 * j + 1];

    if ( C5 == 0.0 && C6 == 0.0 )
    {
        return;
    }

    const int end_j = End_Index( j, &bond_list );

    for ( int t = Start_Index( j, &bond_list ); t < end_j; ++t )
    {
        const real bo = BL.BO[t];
        const real bo3 = CUBE( bo );

        atomicAdd( &BL.Cdbo[t], C6 * (bo3 * bo3 * bo) );
        atomicAdd( &BL.Cdbopi[t], C5 );
        atomicAdd( &BL.Cdbopi2[t], C5 );
    }
#undef BL
}


/* Compute 3-body interactions (no caching), in which the main role is played by
   atom j, which sits in the middle of the other two atoms i and k. */
GPU_GLOBAL void k_valence_angles_part1_no_cache_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp, three_body_header const * const thbh,
        real thb_cut, real const * const total_bond_order, real const * const Delta_boc,
        real const * const Delta, real const * const dDelta_lp, real const * const nlp,
        real const * const vlpex, real * const CdDelta, rvec * const f,
        reax_list bond_list, int n, int N, int num_atom_types, real * const e_ang_g,
        real * const e_pen_g, real * const e_coa_g )
{
    extern __shared__ hipcub::WarpScan<int>::TempStorage temp_i[];
    hipcub::WarpReduce<double>::TempStorage *temp_d;
    int i, j, pi, k, pk, t, thread_id, warp_id, lane_id, itr;
    int type_i, type_j, type_k;
    int start_j, end_j;
    int cnt, offset, flag, thbh_ijk;
    real temp, temp_bo_jt, pBOjt7;
    real trm8, expval6, expval7, expval2theta, expval12theta, exp3ij, exp3jk;
    real exp_pen2ij, exp_pen2jk, exp_pen3, exp_pen4, trm_pen34, exp_coa2;
    real dSBO1, dSBO2, SBO, SBO2, CSBO2, SBOp, prod_SBO, vlpadj;
    real CEval1, CEval2, CEval3, CEval4, CEval5, CEval6, CEval7, CEval8;
    real CEpen1, CEpen2, CEpen3;
    real e_ang_, e_coa, e_coa_, e_pen, e_pen_;
    real CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
    real Cf7ij, Cf7jk, Cf8j, Cf9j;
    real f7_ij, f7_jk, f8_Dj, f9_Dj;
    real Ctheta_0, theta_0, theta_00, theta, cos_theta, sin_theta;
    real BOA_ij, BOA_jk;
    real Cdbo_ij, CdDelta_i, CdDelta_j;
    rvec f_i, f_j, dcos_di, dcos_dj, dcos_dk;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* all threads within a warp are assigned the interactions
     * for a unique atom */
    j = thread_id / warpSize;

    if ( j >= N )
    {
        return;
    }

    type_j = my_atoms[j].type;

    if ( sbp[type_j].thbp_cnt_j > 0 )
    {
        temp_d = (hipcub::WarpReduce<double>::TempStorage *) &temp_i[blockDim.x / warpSize];
        warp_id = threadIdx.x / warpSize;
        lane_id = thread_id % warpSize;
        const real p_pen2 = gp_l[19];
        const real p_pen3 = gp_l[20];
        const real p_pen4 = gp_l[21];
        const real p_coa2 = gp_l[2];
        const real p_coa3 = gp_l[38];
        const real p_coa4 = gp_l[30];
        const real p_val6 = gp_l[14];
        const real p_val8 = gp_l[33];
        const real p_val9 = gp_l[16];
        const real p_val10 = gp_l[17];
        e_ang_ = 0.0;
        e_coa_ = 0.0;
        e_pen_ = 0.0;
        const real Delta_boc_j = Delta_boc[j];
        const real Delta_j = Delta[j];
        const real dDelta_lp_j = dDelta_lp[j];
        const real nlp_j = nlp[j];
        const real vlpex_j = vlpex[j];
        CdDelta_j = 0.0;
        rvec_MakeZero( f_j );

        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        const real p_val3 = sbp[type_j].p_val3;
        const real p_val5 = sbp[type_j].p_val5;

        /* sum of pi and pi-pi BO terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        SBOp = 0.0;
        /* product of e^{-BO_j^8} terms for all neighbors of atom j,
         * used in determining the equilibrium angle between i-j-k */
        prod_SBO = 1.0;

        for ( itr = 0, t = start_j + lane_id; itr < (end_j - start_j + warpSize - 1) / warpSize; ++itr )
        {
            if ( t < end_j )
            {
                SBOp += BL.BO_pi[t] + BL.BO_pi2[t];
                temp = SQR( BL.BO[t] );
                temp *= temp;
                temp *= temp;
                prod_SBO *= EXP( -temp );
            }

            t += warpSize;
        }

        SBOp = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(SBOp);
        prod_SBO = hipcub::WarpReduce<double>(temp_d[warp_id]).Reduce(prod_SBO, Prod());

        /* broadcast redux results from lane 0 */
        SBOp = hipcub::ShuffleIndex<WARP_SIZE>( SBOp, 0, FULL_WARP_MASK );
        prod_SBO = hipcub::ShuffleIndex<WARP_SIZE>( prod_SBO, 0, FULL_WARP_MASK );

        /* modifications to match Adri's code - 09/01/09 */
        if ( vlpex_j >= 0.0 )
        {
            vlpadj = 0.0;
            dSBO2 = prod_SBO - 1.0;
        }
        else
        {
            vlpadj = nlp_j;
            dSBO2 = (prod_SBO - 1.0) * (1.0 - p_val8 * dDelta_lp_j);
        }

        SBO = SBOp + (1.0 - prod_SBO) * (-Delta_boc_j - p_val8 * vlpadj);
        dSBO1 = -8.0 * prod_SBO * ( Delta_boc_j + p_val8 * vlpadj );

        if ( SBO <= 0.0 )
        {
            SBO2 = 0.0;
            CSBO2 = 0.0;
        }
        else if ( SBO > 0.0 && SBO <= 1.0 )
        {
            SBO2 = POW( SBO, p_val9 );
            CSBO2 = p_val9 * POW( SBO, p_val9 - 1.0 );
        }
        else if( SBO > 1.0 && SBO < 2.0 )
        {
            SBO2 = 2.0 - POW( 2.0 - SBO, p_val9 );
            CSBO2 = p_val9 * POW( 2.0 - SBO, p_val9 - 1.0 );
        }
        else
        {
            SBO2 = 2.0;
            CSBO2 = 0.0;
        }

        expval6 = EXP( p_val6 * Delta_boc_j );

        for ( pi = start_j; pi < end_j; ++pi )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;

            if ( tbp[index_tbp(type_i, type_j, num_atom_types)].thbp_cnt_ij > 0 )
            {
                BOA_ij = BL.BO[pi] - thb_cut;

                if ( BOA_ij >= 0.0 && (j < n || i < n) )
                {
                    const real total_bond_order_i = total_bond_order[i];
                    Cdbo_ij = 0.0;
                    CdDelta_i = 0.0;
                    rvec_MakeZero( f_i );

                    /* compute _ALL_ 3-body intrs */
                    for ( itr = 0, pk = start_j + lane_id; itr < (end_j - start_j + warpSize - 1) / warpSize; ++itr )
                    {
                        if ( pk != pi && pk < end_j )
                        {
                            BOA_jk = BL.BO[pk] - thb_cut;
            
                            offset = (BOA_jk >= 0.0) ? 1 : 0;
                        }
                        else
                        {
                            offset = 0;
                        }

                        flag = (offset == 1) ? TRUE : FALSE;
                        hipcub::WarpScan<int>(temp_i[warp_id]).ExclusiveSum(offset, offset);

                        if ( flag == TRUE )
                        {
                            k = BL.nbr[pk];
                            type_k = my_atoms[k].type;

                            Calculate_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                    &theta, &cos_theta );

                            Calculate_dCos_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                                    &dcos_di, &dcos_dj, &dcos_dk );

                            sin_theta = SIN( theta );
                            if ( sin_theta < 1.0e-5 )
                            {
                                sin_theta = 1.0e-5;
                            }

                            /* Fortran ReaxFF code hard-codes the constant below
                             * as of 2019-02-27, so use that for now */
                            if ( j < n && BOA_jk >= 0.0 && BL.BO[pi] * BL.BO[pk] >= 0.00001 )
//                            if ( j < n && BOA_jk >= 0.0 && BL.BO[pi] * BL.BO[pk] >= SQR(thb_cut) )
                            {
                                thbh_ijk = index_thbp(type_i, type_j, type_k, num_atom_types);

                                for ( cnt = 0; cnt < thbh[thbh_ijk].cnt; ++cnt )
                                {
                                    /* valence angle does not exist in the force field */
                                    if ( FABS(thbh[thbh_ijk].prm[cnt].p_val1) < 0.001 )
                                    {
                                        continue;
                                    }

                                    three_body_parameters const * const thbp = &thbh[thbh_ijk].prm[cnt];

                                    /* calculate valence angle energy */
                                    const real p_val1 = thbp->p_val1;
                                    const real p_val2 = thbp->p_val2;
                                    const real p_val4 = thbp->p_val4;
                                    const real p_val7 = thbp->p_val7;
                                    theta_00 = thbp->theta_00;

                                    exp3ij = EXP( -p_val3 * POW( BOA_ij, p_val4 ) );
                                    f7_ij = 1.0 - exp3ij;
                                    Cf7ij = p_val3 * p_val4
                                        * POW( BOA_ij, p_val4 - 1.0 ) * exp3ij;

                                    exp3jk = EXP( -p_val3 * POW( BOA_jk, p_val4 ) );
                                    f7_jk = 1.0 - exp3jk;
                                    Cf7jk = p_val3 * p_val4
                                        * POW( BOA_jk, p_val4 - 1.0 ) * exp3jk;

                                    expval7 = EXP( -p_val7 * Delta_boc_j );
                                    trm8 = 1.0 + expval6 + expval7;
                                    f8_Dj = p_val5 - (p_val5 - 1.0) * (2.0 + expval6) / trm8;
                                    Cf8j = ( (1.0 - p_val5) / SQR(trm8) )
                                        * (p_val6 * expval6 * trm8
                                                - (2.0 + expval6) * ( p_val6 * expval6 - p_val7 * expval7) );

                                    theta_0 = 180.0 - theta_00 * (1.0 - EXP(-p_val10 * (2.0 - SBO2)));
                                    theta_0 = DEG2RAD( theta_0 );

                                    expval2theta = p_val1 * EXP(-p_val2 * SQR(theta_0 - theta));
                                    if ( p_val1 >= 0.0 )
                                    {
                                        expval12theta = p_val1 - expval2theta;
                                    }
                                    /* to avoid linear Me-H-Me angles (6/6/06) */
                                    else
                                    {
                                        expval12theta = -expval2theta;
                                    }

                                    CEval1 = Cf7ij * f7_jk * f8_Dj * expval12theta;
                                    CEval2 = Cf7jk * f7_ij * f8_Dj * expval12theta;
                                    CEval3 = Cf8j * f7_ij * f7_jk * expval12theta;
                                    CEval4 = 2.0 * p_val2 * f7_ij * f7_jk * f8_Dj
                                        * expval2theta * (theta_0 - theta);

                                    Ctheta_0 = p_val10 * DEG2RAD(theta_00)
                                        * EXP( -p_val10 * (2.0 - SBO2) );

                                    CEval5 = CEval4 * Ctheta_0 * CSBO2;
                                    CEval6 = CEval5 * dSBO1;
                                    CEval7 = CEval5 * dSBO2;
                                    CEval8 = CEval4 / sin_theta;

                                    if ( pk < pi )
                                    {
                                        e_ang_ += f7_ij * f7_jk * f8_Dj * expval12theta;
                                    }

                                    /* calculate penalty for double bonds in valency angles */
                                    const real p_pen1 = thbp->p_pen1;

                                    exp_pen2ij = EXP( -p_pen2 * SQR( BOA_ij - 2.0 ) );
                                    exp_pen2jk = EXP( -p_pen2 * SQR( BOA_jk - 2.0 ) );
                                    exp_pen3 = EXP( -p_pen3 * Delta_j );
                                    exp_pen4 = EXP(  p_pen4 * Delta_j );
                                    trm_pen34 = 1.0 + exp_pen3 + exp_pen4;
                                    f9_Dj = ( 2.0 + exp_pen3 ) / trm_pen34;
                                    Cf9j = (-p_pen3 * exp_pen3 * trm_pen34
                                            - (2.0 + exp_pen3) * ( -p_pen3 * exp_pen3
                                                + p_pen4 * exp_pen4 )) / SQR( trm_pen34 );

                                    e_pen = p_pen1 * f9_Dj * exp_pen2ij * exp_pen2jk;
                                    if ( pk < pi )
                                    {
                                        e_pen_ += e_pen;
                                    }

                                    CEpen1 = e_pen * Cf9j / f9_Dj;
                                    temp = -2.0 * p_pen2 * e_pen;
                                    CEpen2 = temp * (BOA_ij - 2.0);
                                    CEpen3 = temp * (BOA_jk - 2.0);

                                    /* calculate valency angle conjugation energy */
                                    const real p_coa1 = thbp->p_coa1;

                                    exp_coa2 = EXP( p_coa2 * Delta_boc_j );
                                    e_coa = p_coa1
                                        * EXP( -p_coa4 * SQR(BOA_ij - 1.5) )
                                        * EXP( -p_coa4 * SQR(BOA_jk - 1.5) )
                                        * EXP( -p_coa3 * SQR(total_bond_order_i - BOA_ij) )
                                        * EXP( -p_coa3 * SQR(total_bond_order[k] - BOA_jk) )
                                        / (1.0 + exp_coa2);

                                    if ( pk < pi )
                                    {
                                        e_coa_ += e_coa;
                                    }

                                    CEcoa1 = -2.0 * p_coa4 * (BOA_ij - 1.5) * e_coa;
                                    CEcoa2 = -2.0 * p_coa4 * (BOA_jk - 1.5) * e_coa;
                                    CEcoa3 = -p_coa2 * exp_coa2 * e_coa / (1.0 + exp_coa2);
                                    CEcoa4 = -2.0 * p_coa3 * (total_bond_order_i - BOA_ij) * e_coa;
                                    CEcoa5 = -2.0 * p_coa3 * (total_bond_order[k] - BOA_jk) * e_coa;

                                    /* calculate force contributions */
                                    if ( pk < pi )
                                    {
                                        Cdbo_ij += CEval1 + CEpen2 + (CEcoa1 - CEcoa4);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                                        atomicAdd( &BL.Cdbo[pk], CEval2 + CEpen3 + (CEcoa2 - CEcoa5) );
#else
                                        BL.Cdbo[pk] += CEval2 + CEpen3 + (CEcoa2 - CEcoa5);
#endif
                                        CdDelta_j += (CEval3 + CEval7) + CEpen1 + CEcoa3;
                                        CdDelta_i += CEcoa4;
#if defined(GPU_KERNEL_ATOMIC)
                                        atomicAdd( &CdDelta[k], CEcoa5 );
#else
                                        BL.CdDelta_val[pk] += CEcoa5;
#endif

                                        for ( t = start_j; t < end_j; ++t )
                                        {
                                            temp_bo_jt = BL.BO[t];
                                            temp = CUBE( temp_bo_jt );
                                            pBOjt7 = temp * temp * temp_bo_jt;

#if defined(GPU_STREAM_SINGLE_ACCUM)
                                            atomicAdd( &BL.Cdbo[t], CEval6 * pBOjt7 );
                                            atomicAdd( &BL.Cdbopi[t], CEval5 );
                                            atomicAdd( &BL.Cdbopi2[t], CEval5 );
#else
                                            BL.Cdbo[t] += CEval6 * pBOjt7;
                                            BL.Cdbopi[t] = CEval5;
                                            BL.Cdbopi2[t] = CEval5;
#endif
                                        }

                                        rvec_ScaledAdd( f_i, CEval8, dcos_di );
                                        rvec_ScaledAdd( f_j, CEval8, dcos_dj );
#if defined(GPU_KERNEL_ATOMIC)
                                        atomic_rvecScaledAdd( f[k], CEval8, dcos_dk );
#else
                                        rvec_ScaledAdd( BL.f_val[pk], CEval8, dcos_dk );
#endif
                                    }
                                }
                            }
                        }

                        pk += warpSize;
                    }

                    Cdbo_ij = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(Cdbo_ij);
                    CdDelta_i = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CdDelta_i);
                    f_i[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[0]);
                    f_i[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[1]);
                    f_i[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[2]);

                    if ( lane_id == 0 )
                    {
#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbo[pi], Cdbo_ij );
#else
                        BL.Cdbo[pi] += Cdbo_ij;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                        atomicAdd( &CdDelta[i], CdDelta_i );
                        atomic_rvecAdd( f[i], f_i );
#else
                        BL.CdDelta_val[pi] += CdDelta_i;
                        rvec_Add( BL.f_val[pi], f_i );
#endif
                    }
                }
            }
        }

        CdDelta_j = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(CdDelta_j);
        f_j[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[0]);
        f_j[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[1]);
        f_j[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[2]);
        e_ang_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_ang_);
        e_coa_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_coa_);
        e_pen_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_pen_);

        if ( lane_id == 0 )
        {
#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
            atomic_rvecAdd( f[j], f_j );
            atomicAdd( &CdDelta[j], CdDelta_j );
#else
            rvec_Add( f[j], f_j );
            CdDelta[j] += CdDelta_j;
#endif
#if defined(GPU_ATOMIC_EV)
            atomicAdd( (double *) e_ang_g, (double) e_ang_ );
            atomicAdd( (double *) e_coa_g, (double) e_coa_ );
            atomicAdd( (double *) e_pen_g, (double) e_pen_ );
#else
            e_ang_g[j] = e_ang_;
            e_coa_g[j] = e_coa_;
            e_pen_g[j] = e_pen_;
#endif
        }
    }

#undef BL
}


/* Compute 3-body interactions, in which the main role is played by
   atom j, which sits in the middle of the other two atoms i and k. */
GPU_GLOBAL void k_valence_angles_virial_part1( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        three_body_header const * const thbh, real thb_cut,
        real const * const total_bond_order, real const * const Delta_boc, real const * const Delta,
        real const * const dDelta_lp, real const * const nlp, real const * const vlpex,
        real * const CdDelta, rvec * const f, const reax_list bond_list,
        reax_list thb_list, int n, int N, int num_atom_types, real * const e_ang_g,
        real * const e_pen_g, real * const e_coa_g, rvec * const ext_press_g )
{
    int i, j, pi, k, pk, t;
    int type_i, type_j, type_k;
    int start_j, end_j;
    int cnt, num_thb_intrs, thbh_ijk;
    real temp, temp_bo_jt, pBOjt7;
    real trm8, expval6, expval7, expval2theta, expval12theta, exp3ij, exp3jk;
    real exp_pen2ij, exp_pen2jk, exp_pen3, exp_pen4, trm_pen34, exp_coa2;
    real dSBO1, dSBO2, SBO, SBO2, CSBO2, SBOp, prod_SBO, vlpadj;
    real CEval1, CEval2, CEval3, CEval4, CEval5, CEval6, CEval7, CEval8;
    real CEpen1, CEpen2, CEpen3;
    real e_ang_, e_coa, e_coa_, e_pen, e_pen_;
    real CEcoa1, CEcoa2, CEcoa3, CEcoa4, CEcoa5;
    real Cf7ij, Cf7jk, Cf8j, Cf9j;
    real f7_ij, f7_jk, f8_Dj, f9_Dj;
    real Ctheta_0, theta_0, theta_00, theta, cos_theta, sin_theta;
    real BOA_ij, BOA_jk;
    real Cdbo_ij, CdDelta_i, CdDelta_j;
    rvec rvec_temp, f_i, f_j, ext_press;
#define BL (bond_list.bond_list_gpu)
#define TBL (thb_list.three_body_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= N )
    {
        return;
    }

    const real p_pen2 = gp_l[19];
    const real p_pen3 = gp_l[20];
    const real p_pen4 = gp_l[21];
    const real p_coa2 = gp_l[2];
    const real p_coa3 = gp_l[38];
    const real p_coa4 = gp_l[30];
    const real p_val6 = gp_l[14];
    const real p_val8 = gp_l[33];
    const real p_val9 = gp_l[16];
    const real p_val10 = gp_l[17];
    e_ang_ = 0.0;
    e_coa_ = 0.0;
    e_pen_ = 0.0;
    const real Delta_boc_j = Delta_boc[j];
    const real Delta_j = Delta[j];
    const real dDelta_lp_j = dDelta_lp[j];
    const real nlp_j = nlp[j];
    const real vlpex_j = vlpex[j];
    CdDelta_j = 0.0;
    rvec_MakeZero( f_j );
    rvec_MakeZero( ext_press );

    type_j = my_atoms[j].type;
    start_j = Start_Index( j, &bond_list );
    end_j = End_Index( j, &bond_list );
    const real p_val3 = sbp[type_j].p_val3;
    const real p_val5 = sbp[type_j].p_val5;

    /* sum of pi and pi-pi BO terms for all neighbors of atom j,
     * used in determining the equilibrium angle between i-j-k */
    SBOp = 0.0;
    /* product of e^{-BO_j^8} terms for all neighbors of atom j,
     * used in determining the equilibrium angle between i-j-k */
    prod_SBO = 1.0;

    for ( t = start_j; t < end_j; ++t )
    {
        SBOp += BL.BO_pi[t] + BL.BO_pi2[t];
        temp = SQR( BL.BO[t] );
        temp *= temp;
        temp *= temp;
        prod_SBO *= EXP( -temp );
    }

    /* modifications to match Adri's code - 09/01/09 */
    if ( vlpex_j >= 0.0 )
    {
        vlpadj = 0.0;
        dSBO2 = prod_SBO - 1.0;
    }
    else
    {
        vlpadj = nlp_j;
        dSBO2 = (prod_SBO - 1.0) * (1.0 - p_val8 * dDelta_lp_j);
    }

    SBO = SBOp + (1.0 - prod_SBO) * (-Delta_boc_j - p_val8 * vlpadj);
    dSBO1 = -8.0 * prod_SBO * ( Delta_boc_j + p_val8 * vlpadj );

    if ( SBO <= 0.0 )
    {
        SBO2 = 0.0;
        CSBO2 = 0.0;
    }
    else if ( SBO > 0.0 && SBO <= 1.0 )
    {
        SBO2 = POW( SBO, p_val9 );
        CSBO2 = p_val9 * POW( SBO, p_val9 - 1.0 );
    }
    else if( SBO > 1.0 && SBO < 2.0 )
    {
        SBO2 = 2.0 - POW( 2.0 - SBO, p_val9 );
        CSBO2 = p_val9 * POW( 2.0 - SBO, p_val9 - 1.0 );
    }
    else
    {
        SBO2 = 2.0;
        CSBO2 = 0.0;
    }

    expval6 = EXP( p_val6 * Delta_boc_j );

    for ( pi = start_j; pi < end_j; ++pi )
    {
        num_thb_intrs = Start_Index( pi, &thb_list );
        BOA_ij = BL.BO[pi] - thb_cut;

        if ( BOA_ij >= 0.0 && (j < n || BL.nbr[pi] < n) )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;
            const real total_bond_order_i = total_bond_order[i];
            Cdbo_ij = 0.0;
            CdDelta_i = 0.0;
            rvec_MakeZero( f_i );

            /* compute _ALL_ 3-body intrs */
            for ( pk = start_j; pk < end_j; ++pk )
            {
                if ( pk == pi )
                {
                    continue;
                }

                BOA_jk = BL.BO[pk] - thb_cut;

                if ( BOA_jk < 0.0 )
                {
                    continue;
                }

                k = BL.nbr[pk];
                type_k = my_atoms[k].type;

                Calculate_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                        &theta, &cos_theta );

                Calculate_dCos_Theta( BL.dvec[pi], BL.d[pi], BL.dvec[pk], BL.d[pk],
                        &TBL.dcos_di[num_thb_intrs], &TBL.dcos_dj[num_thb_intrs],
                        &TBL.dcos_dk[num_thb_intrs] );

                TBL.thb[num_thb_intrs] = k;
                TBL.pthb[num_thb_intrs] = pk;
                TBL.theta[num_thb_intrs] = theta;

                sin_theta = SIN( theta );
                if ( sin_theta < 1.0e-5 )
                {
                    sin_theta = 1.0e-5;
                }

                ++num_thb_intrs;

                /* Fortran ReaxFF code hard-codes the constant below
                 * as of 2019-02-27, so use that for now */
                if ( j >= n || BOA_jk < 0.0 || (BL.BO[pi] * BL.BO[pk]) < 0.00001 )
//                if ( j >= n || BOA_jk < 0.0 || (BL.BO[pi] * BL.BO[pk]) < SQR(thb_cut) )
                {
                    continue;
                }

                thbh_ijk = index_thbp(type_i, type_j, type_k, num_atom_types);

                for ( cnt = 0; cnt < thbh[thbh_ijk].cnt; ++cnt )
                {
                    /* valence angle does not exist in the force field */
                    if ( FABS(thbh[thbh_ijk].prm[cnt].p_val1) < 0.001 )
                    {
                        continue;
                    }

                    three_body_parameters const * const thbp = &thbh[thbh_ijk].prm[cnt];

                    /* calculate valence angle energy */
                    const real p_val1 = thbp->p_val1;
                    const real p_val2 = thbp->p_val2;
                    const real p_val4 = thbp->p_val4;
                    const real p_val7 = thbp->p_val7;
                    theta_00 = thbp->theta_00;

                    exp3ij = EXP( -p_val3 * POW( BOA_ij, p_val4 ) );
                    f7_ij = 1.0 - exp3ij;
                    Cf7ij = p_val3 * p_val4
                        * POW( BOA_ij, p_val4 - 1.0 ) * exp3ij;

                    exp3jk = EXP( -p_val3 * POW( BOA_jk, p_val4 ) );
                    f7_jk = 1.0 - exp3jk;
                    Cf7jk = p_val3 * p_val4
                        * POW( BOA_jk, p_val4 - 1.0 ) * exp3jk;

                    expval7 = EXP( -p_val7 * Delta_boc_j );
                    trm8 = 1.0 + expval6 + expval7;
                    f8_Dj = p_val5 - (p_val5 - 1.0) * (2.0 + expval6) / trm8;
                    Cf8j = ( (1.0 - p_val5) / SQR(trm8) )
                        * (p_val6 * expval6 * trm8
                                - (2.0 + expval6) * ( p_val6 * expval6 - p_val7 * expval7) );

                    theta_0 = 180.0 - theta_00 * (1.0 - EXP(-p_val10 * (2.0 - SBO2)));
                    theta_0 = DEG2RAD( theta_0 );

                    expval2theta = p_val1 * EXP(-p_val2 * SQR(theta_0 - theta));
                    if ( p_val1 >= 0.0 )
                    {
                        expval12theta = p_val1 - expval2theta;
                    }
                    /* to avoid linear Me-H-Me angles (6/6/06) */
                    else
                    {
                        expval12theta = -expval2theta;
                    }

                    CEval1 = Cf7ij * f7_jk * f8_Dj * expval12theta;
                    CEval2 = Cf7jk * f7_ij * f8_Dj * expval12theta;
                    CEval3 = Cf8j * f7_ij * f7_jk * expval12theta;
                    CEval4 = 2.0 * p_val2 * f7_ij * f7_jk * f8_Dj
                        * expval2theta * (theta_0 - theta);

                    Ctheta_0 = p_val10 * DEG2RAD(theta_00)
                        * EXP( -p_val10 * (2.0 - SBO2) );

                    CEval5 = CEval4 * Ctheta_0 * CSBO2;
                    CEval6 = CEval5 * dSBO1;
                    CEval7 = CEval5 * dSBO2;
                    CEval8 = CEval4 / sin_theta;

                    if ( pk < pi )
                    {
                        e_ang_ += f7_ij * f7_jk * f8_Dj * expval12theta;
                    }

                    /* calculate penalty for double bonds in valency angles */
                    const real p_pen1 = thbp->p_pen1;

                    exp_pen2ij = EXP( -p_pen2 * SQR( BOA_ij - 2.0 ) );
                    exp_pen2jk = EXP( -p_pen2 * SQR( BOA_jk - 2.0 ) );
                    exp_pen3 = EXP( -p_pen3 * Delta_j );
                    exp_pen4 = EXP(  p_pen4 * Delta_j );
                    trm_pen34 = 1.0 + exp_pen3 + exp_pen4;
                    f9_Dj = ( 2.0 + exp_pen3 ) / trm_pen34;
                    Cf9j = (-p_pen3 * exp_pen3 * trm_pen34
                            - (2.0 + exp_pen3) * ( -p_pen3 * exp_pen3
                                + p_pen4 * exp_pen4 )) / SQR( trm_pen34 );

                    e_pen = p_pen1 * f9_Dj * exp_pen2ij * exp_pen2jk;
                    if ( pk < pi )
                    {
                        e_pen_ += e_pen;
                    }

                    CEpen1 = e_pen * Cf9j / f9_Dj;
                    temp = -2.0 * p_pen2 * e_pen;
                    CEpen2 = temp * (BOA_ij - 2.0);
                    CEpen3 = temp * (BOA_jk - 2.0);

                    /* calculate valency angle conjugation energy */
                    const real p_coa1 = thbp->p_coa1;

                    exp_coa2 = EXP( p_coa2 * Delta_boc_j );
                    e_coa = p_coa1
                        * EXP( -p_coa4 * SQR(BOA_ij - 1.5) )
                        * EXP( -p_coa4 * SQR(BOA_jk - 1.5) )
                        * EXP( -p_coa3 * SQR(total_bond_order_i - BOA_ij) )
                        * EXP( -p_coa3 * SQR(total_bond_order[k] - BOA_jk) )
                        / (1.0 + exp_coa2);

                    if ( pk < pi )
                    {
                        e_coa_ += e_coa;
                    }

                    CEcoa1 = -2.0 * p_coa4 * (BOA_ij - 1.5) * e_coa;
                    CEcoa2 = -2.0 * p_coa4 * (BOA_jk - 1.5) * e_coa;
                    CEcoa3 = -p_coa2 * exp_coa2 * e_coa / (1.0 + exp_coa2);
                    CEcoa4 = -2.0 * p_coa3 * (total_bond_order_i - BOA_ij) * e_coa;
                    CEcoa5 = -2.0 * p_coa3 * (total_bond_order[k] - BOA_jk) * e_coa;

                    /* calculate force contributions */
                    if ( pk < pi )
                    {
                        Cdbo_ij += CEval1 + CEpen2 + (CEcoa1 - CEcoa4);
#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbo[pk], CEval2 + CEpen3 + (CEcoa2 - CEcoa5) );
#else
                        BL.Cdbo[pk] += CEval2 + CEpen3 + (CEcoa2 - CEcoa5);
#endif
                        CdDelta_j += (CEval3 + CEval7) + CEpen1 + CEcoa3;
                        CdDelta_i += CEcoa4;
#if defined(GPU_KERNEL_ATOMIC)
                        atomicAdd( &CdDelta[k], CEcoa5 );
#else
                        BL.CdDelta_val[pk] += CEcoa5;
#endif

                        for ( t = start_j; t < end_j; ++t )
                        {
                            temp_bo_jt = BL.BO[t];
                            temp = CUBE( temp_bo_jt );
                            pBOjt7 = temp * temp * temp_bo_jt;

#if defined(GPU_STREAM_SINGLE_ACCUM)
                            atomicAdd( &BL.Cdbo[t], CEval6 * pBOjt7 );
                            atomicAdd( &BL.Cdbopi[t], CEval5 );
                            atomicAdd( &BL.Cdbopi2[t], CEval5 );
#else
                            BL.Cdbo[t] += CEval6 * pBOjt7;
                            BL.Cdbopi[t] = CEval5;
                            BL.Cdbopi2[t] = CEval5;
#endif
                        }

                        /* terms not related to bond order derivatives are
                         * added directly into forces and pressure vector/tensor */
                        rvec_Scale( rvec_temp, CEval8, TBL.dcos_di[num_thb_intrs] );
                        rvec_Add( f_i, rvec_temp );
                        rvec_iMultiply( rvec_temp, BL.rel_box[pi], rvec_temp );
                        rvec_Add( ext_press, rvec_temp );

                        rvec_ScaledAdd( f_j, CEval8, TBL.dcos_dj[num_thb_intrs] );

                        rvec_Scale( rvec_temp, CEval8, TBL.dcos_dk[num_thb_intrs] );
#if defined(GPU_KERNEL_ATOMIC)
                        atomic_rvecAdd( f[k], rvec_temp );
#else
                        rvec_Add( BL.f_val[pk], rvec_temp );
#endif
                        rvec_iMultiply( rvec_temp, BL.rel_box[pk], rvec_temp );
                        rvec_Add( ext_press, rvec_temp );
                    }
                }
            }

#if defined(GPU_STREAM_SINGLE_ACCUM)
            atomicAdd( &BL.Cdbo[pi], Cdbo_ij );
#else
            BL.Cdbo[pi] += Cdbo_ij;
#endif
#if defined(GPU_KERNEL_ATOMIC)
            atomicAdd( &CdDelta[i], CdDelta_i );
            atomic_rvecAdd( f[i], f_i );
#else
            BL.CdDelta_val[pi] += CdDelta_i;
            rvec_Add( BL.f_val[pi], f_i );
#endif
        }

        Set_End_Index( pi, num_thb_intrs, &thb_list );
    }

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
    atomic_rvecAdd( f[j], f_j );
    atomicAdd( &CdDelta[j], CdDelta_j );
#else
    rvec_Add( f[j], f_j );
    CdDelta[j] += CdDelta_j;
#endif
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_ang_g, (double) e_ang_ );
    atomicAdd( (double *) e_coa_g, (double) e_coa_ );
    atomicAdd( (double *) e_pen_g, (double) e_pen_ );
    atomic_rvecAdd( *ext_press_g, ext_press );
#else
    e_ang_g[j] = e_ang_;
    e_coa_g[j] = e_coa_;
    e_pen_g[j] = e_pen_;
    rvec_Copy( ext_press_g[j], ext_press );
#endif

#undef BL
#undef TBL
}


#if !defined(GPU_KERNEL_ATOMIC)
GPU_GLOBAL void k_valence_angles_part2( real * const CdDelta, rvec * const f,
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
        CdDelta_i += BL.CdDelta_val[BL.sym_index[pj]];
        rvec_Add( f_i, BL.f_val[BL.sym_index[pj]] );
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


/* Estimate the num. of three-body interactions */
GPU_GLOBAL void k_estimate_valence_angles( reax_atom const * const my_atoms,
        real thb_cut, reax_list bond_list, int n, int N, int * const count )
{
    int j, pi, pk, start_j, end_j, num_thb_intrs;
    real BOA_ij, BOA_jk;
#define BL (bond_list.bond_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= N )
    {
        return;
    }

    start_j = Start_Index( j, &bond_list );
    end_j = End_Index( j, &bond_list );

    for ( pi = start_j; pi < end_j; ++pi )
    {
        num_thb_intrs = 0;

        BOA_ij = BL.BO[pi] - thb_cut;

        if ( BOA_ij >= 0.0 && (j < n || BL.nbr[pi] < n) )
        {
            for ( pk = start_j; pk < end_j; ++pk )
            {
                if ( pk == pi )
                {
                    continue;
                }

                BOA_jk = BL.BO[pk] - thb_cut;

                if ( BOA_jk < 0.0 )
                {
                    continue;
                }

                ++num_thb_intrs;
            }
        }

        /* round up to the nearest multiple of warp size to ensure that reads along
         * rows can be coalesced */
        count[pi] = (num_thb_intrs + 7) / 8 * 8;
    }

#undef BL
}


/* Estimate the num. of three-body interactions */
GPU_GLOBAL void k_estimate_valence_angles_opt( reax_atom const * const my_atoms,
        real thb_cut, reax_list bond_list, int n, int N, int * const count )
{
    extern __shared__ hipcub::WarpReduce<int>::TempStorage temp_i2[];
    int j, pi, pk, start_j, end_j, thread_id, warp_id, lane_id, itr;
    int num_thb_intrs;
    real BOA_ij, BOA_jk;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* all threads within a warp are assigned the interactions
     * for a unique atom */
    j = thread_id / warpSize;

    if ( j >= N )
    {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = thread_id % warpSize;
    start_j = Start_Index( j, &bond_list );
    end_j = End_Index( j, &bond_list );

    /* The number of angles of a bond of atom j is the number of bonds of j above the
     * cutoff, which is the same for every bond of j: count it once per atom instead of
     * once per bond. */
    const int nb = end_j - start_j;
    int nvalid = 0;

    for ( itr = 0, pk = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, pk += warpSize )
    {
        nvalid += LANE_POPC( __ballot_sync( FULL_WARP_MASK, (pk < end_j)
                    && (BL.BO[pk] - thb_cut >= 0.0) ) );
    }

    /* round up to the nearest multiple of warp size to ensure that reads along
     * rows can be coalesced */
    const int cnt_j = (nvalid + 7) / 8 * 8;

    for ( itr = 0, pi = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, pi += warpSize )
    {
        if ( pi < end_j )
        {
            count[pi] = (BL.BO[pi] - thb_cut >= 0.0 && (j < n || BL.nbr[pi] < n)) ? cnt_j : 0;
        }
    }

#undef BL
}


static int thb_defer_pending = FALSE;
static int thb_defer_max = 0;
/* pinned host copy of the three-body count, filled asynchronously */
static int *thb_total_pinned = NULL;


/* Deferred three-body list size check (see GPU_Estimate_Storage_Three_Body);
 * call after all streams have been synchronized.
 *
 * test: TRUE to handle the step as if the list had been too small (diagnostic,
 *   see Repeat_Step in gpu_forces.cu)
 *
 * returns: TRUE if the list was large enough. FALSE if not: the valence angle and
 *   torsion kernels of this step have done nothing (they test the count against
 *   the size of the list), a larger list is requested from GPU_Reallocate_Part2,
 *   and the step has to be computed again */
int GPU_Valence_Deferred_Check( reax_system * const system, storage * const workspace,
        reax_list ** const lists, int step, int test )
{
    int too_small;

    too_small = FALSE;

    if ( thb_defer_pending == TRUE )
    {
        thb_defer_pending = FALSE;
        system->total_thbodies = *thb_total_pinned;

        if ( *thb_total_pinned > thb_defer_max )
        {
            too_small = TRUE;
        }
    }

    if ( too_small == TRUE || test == TRUE )
    {
        fprintf( stderr, "[INFO] p%d: three-body list too small at step %d (%d entries, capacity %d), found by the deferred size check: step computed again\n",
                system->my_rank, step, system->total_thbodies,
                lists[THREE_BODIES]->max_intrs );

        /* as in GPU_Estimate_Storage_Three_Body for a list that is too small */
        system->total_thbodies = MAX( (int) (lists[THREE_BODIES]->max_intrs * SAFE_ZONE),
                (int) (system->total_thbodies * SAFE_ZONE) );
        workspace->realloc[RE_THBODY] = TRUE;

        return FALSE;
    }

    return TRUE;
}


/* When the size check of the three-body list is deferred, the list is known
 * to have enough rows, so the start indices are scanned right away and the
 * count of the step is read from the end of the scan (start index plus count
 * of the last row) instead of a separate reduction over the same array
 * (GPU_THB_TOTAL_FROM_SCAN 0: reduction as before). */
#ifndef GPU_THB_TOTAL_FROM_SCAN
  #define GPU_THB_TOTAL_FROM_SCAN (1)
#endif

/* TRUE: GPU_Estimate_Storage_Three_Body has scanned the start indices */
static int thb_scan_done = FALSE;

static void GPU_Init_Three_Body_Indices( control_params const * const,
        int * const, int, reax_list ** );


GPU_GLOBAL void k_thb_total_from_scan( int const * const cnt, int const * const index,
        int entries, int * const total )
{
    if ( blockIdx.x == 0 && threadIdx.x == 0 )
    {
        *total = (entries > 0) ? index[entries - 1] + cnt[entries - 1] : 0;
    }
}


static int GPU_Estimate_Storage_Three_Body( reax_system * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list **lists, int * const thbody )
{
    int ret;

    ret = SUCCESS;

    sHipMemsetAsync( thbody, 0, sizeof(int) * system->total_bonds,
            control->gpu_streams[3], __FILE__, __LINE__ );

//    k_estimate_valence_angles <<< control->blocks_N, control->gpu_block_size,
//                              0, control->gpu_streams[3] >>>
//        ( system->d_my_atoms, control->thb_cut, *(lists[BONDS]), system->n, system->N, thbody );
//    hipCheckError( );

    k_estimate_valence_angles_opt <<< control->blocks_warp_N, control->gpu_block_size,
                              sizeof(hipcub::WarpReduce<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                              control->gpu_streams[3] >>>
        ( system->d_my_atoms, control->thb_cut, *(lists[BONDS]), system->n, system->N, thbody );
    hipCheckError( );

    if ( thb_total_pinned == NULL )
    {
        hipHostMalloc( (void **) &thb_total_pinned, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );
        hipCheckError( );
    }

    /* deferred size check: if the count of the previous step leaves at least
     * 5% room in the list, do not wait for this step's count here (the wait
     * blocks the host until the bond order kernels are done and delays the
     * charge solver). The count arrives in pinned memory and is checked in
     * GPU_Valence_Deferred_Check once all streams are synchronized; the
     * valence and torsion kernels do nothing if the list is too small */
    if ( data->step - data->prev_steps > 0
            && thb_defer_pending == FALSE
            && (real) system->total_thbodies * 1.05 + 1000.0 <= (real) lists[THREE_BODIES]->max_intrs
            && system->total_bonds <= lists[THREE_BODIES]->n )
    {
        thb_defer_max = lists[THREE_BODIES]->max_intrs;
#if GPU_THB_TOTAL_FROM_SCAN
        GPU_Init_Three_Body_Indices( control, thbody, system->total_thbodies_indices, lists );
        k_thb_total_from_scan <<< 1, 1, 0, control->gpu_streams[3] >>>
            ( thbody, lists[THREE_BODIES]->index, system->total_bonds,
              system->d_total_thbodies );
        hipCheckError( );
        thb_scan_done = TRUE;
#else
        GPU_Reduction_Sum( thbody, system->d_total_thbodies, system->total_bonds,
               3, control->gpu_streams[3] );
#endif
        sHipMemcpyAsync( thb_total_pinned, system->d_total_thbodies,
                sizeof(int), hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
        thb_defer_pending = TRUE;

        return SUCCESS;
    }

    GPU_Reduction_Sum( thbody, system->d_total_thbodies, system->total_bonds,
           3, control->gpu_streams[3] );
    sHipMemcpyAsync( &system->total_thbodies, system->d_total_thbodies,
            sizeof(int), hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[3] );

    if ( data->step - data->prev_steps == 0 )
    {
        system->total_thbodies = MAX( (int) (system->total_thbodies * SAFE_ZONE), MIN_3BODIES );
        system->total_thbodies_indices = system->total_bonds;

        GPU_Make_List( system->total_thbodies_indices, system->total_thbodies,
                TYP_THREE_BODY, lists[THREE_BODIES] );
    }

    if ( system->total_thbodies > lists[THREE_BODIES]->max_intrs
            || system->total_bonds > lists[THREE_BODIES]->n )
    {
        if ( system->total_thbodies > lists[THREE_BODIES]->max_intrs )
        {
            system->total_thbodies = MAX( (int) (lists[THREE_BODIES]->max_intrs * SAFE_ZONE),
                    system->total_thbodies );
        }
        if ( system->total_bonds > lists[THREE_BODIES]->n )
        {
            system->total_thbodies_indices = MAX( (int) (lists[THREE_BODIES]->n * SAFE_ZONE),
                    system->total_bonds );
        }

        workspace->realloc[RE_THBODY] = TRUE;
        ret = FAILURE;
    }

    return ret;
}


/* Initialize indices for three body list post reallocation
 *
 * indices: list indices
 * entries: num. of entries in list */
static void GPU_Init_Three_Body_Indices( control_params const * const control,
        int * const indices, int entries, reax_list **lists )
{
    reax_list *thbody;

    thbody = lists[THREE_BODIES];

    GPU_Scan_Excl_Sum( indices, thbody->index, entries, 3, control->gpu_streams[3] );
}


/* packed valence angle kernels (atomic-accumulation builds) */
static int *d_val_cnt = NULL;
static int *val_cnt_pinned = NULL;
static real *d_val_vj = NULL;
static size_t val_vj_size = 0;
static real *d_val_acc = NULL;
static size_t val_acc_size = 0;
static int *d_val_rec_j = NULL;
static size_t val_rec_j_size = 0;
static int *d_val_rec_pi = NULL;
static size_t val_rec_pi_size = 0;
static int *d_val_rec_pk = NULL;
static size_t val_rec_pk_size = 0;
static int *d_val_rec_theta_unused = NULL;
static real *d_val_rec_theta = NULL;
static size_t val_rec_theta_size = 0;


int GPU_Compute_Valence_Angles( reax_system * const system,
        control_params const * const control, 
        simulation_data * const data, storage * const workspace, 
        reax_list **lists, output_controls const * const out_control )
{
    int ret, *thbody;
    size_t s;
#if !defined(GPU_ATOMIC_EV)
    int update_energy;
    real *spad;
    rvec *rvec_spad;
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_VALENCE_START], control->gpu_streams[3] );
#endif

#if defined(GPU_ATOMIC_EV)
    s = sizeof(int) * system->total_bonds;
#else
    s = MAX( sizeof(int) * system->total_bonds,
            (sizeof(real) * 3 + sizeof(rvec)) * system->N ),
#endif

    sHipCheckMalloc( &workspace->d_workspace->scratch[3],
            &workspace->d_workspace->scratch_size[3], s, __FILE__, __LINE__ );

    thbody = (int *) workspace->d_workspace->scratch[3];
#if !defined(GPU_ATOMIC_EV)
    spad = (real *) workspace->d_workspace->scratch[3];
    update_energy = IS_ENERGY_STEP( out_control, data );
#endif

    hipStreamWaitEvent( control->gpu_streams[3], control->gpu_stream_events[SE_BOND_ORDER_DONE], 0 );

    ret = GPU_Estimate_Storage_Three_Body( system, control, data, workspace,
            lists, thbody );

    if ( ret == SUCCESS )
    {
        if ( thb_scan_done == FALSE )
        {
            GPU_Init_Three_Body_Indices( control, thbody, system->total_thbodies_indices, lists );
        }
        thb_scan_done = FALSE;

#if defined(GPU_ATOMIC_EV)
        sHipMemsetAsync( &data->d_my_en[E_ANG], 0, sizeof(real) * 3,
                control->gpu_streams[3], __FILE__, __LINE__ );
        if ( control->virial == 1 )
        {
            sHipMemsetAsync( &data->d_my_ext_press,
                    0, sizeof(rvec), control->gpu_streams[3], __FILE__, __LINE__ );
        }
#endif

        if ( control->virial == 0 )
        {
//            k_valence_angles_part1 <<< control->blocks_N, control->gpu_block_size,
//                                   0, control->gpu_streams[3] >>>
//                ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
//                  system->reax_param.d_tbp, system->reax_param.d_thbp, control->thb_cut,
//                  workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
//                  workspace->d_workspace->Delta, workspace->d_workspace->dDelta_lp,
//                  workspace->d_workspace->nlp, workspace->d_workspace->vlpex,
//                  workspace->d_workspace->CdDelta, workspace->d_workspace->f,
//                  *(lists[BONDS]), *(lists[THREE_BODIES]),
//                  system->n, system->N, system->reax_param.num_atom_types, 
//#if defined(GPU_ATOMIC_EV)
//                  &data->d_my_en[E_ANG], &data->d_my_en[E_PEN], &data->d_my_en[E_COA]
//#else
//                  spad, &spad[system->N], &spad[2 * system->N]
//#endif
//                );

#if defined(GPU_KERNEL_ATOMIC) && !defined(GPU_ATOMIC_EV)
            if ( d_val_cnt == NULL )
            {
                sHipMalloc( (void **) &d_val_cnt, sizeof(int) * GPU_REC_CNT_INTS, __FILE__, __LINE__ );
                hipHostMalloc( (void **) &val_cnt_pinned, sizeof(int) * GPU_REC_CNT_INTS, hipHostMallocNumaUser | hipHostMallocPortable );
                hipCheckError( );
                val_cnt_pinned[0] = -1;
            }

            {
                /* packed valence angle kernels: the list kernel records the angles that
                 * have an energy, the pair kernel computes them with one thread each */
                rec_layout val_lay;
                int rec_cap, nthreads, blocks_rec;

                /* a record goes with an entry of the three-body list, so as many records
                 * as the list has entries always fit. With several stripes (see
                 * GPU_REC_STRIPES in gpu_helpers.h) each has its share of that, and the
                 * spill segment could hold all records */
                val_lay.seg_cap = lists[THREE_BODIES]->max_intrs / (GPU_REC_STRIPES) + 1;
                val_lay.ovf_cap = lists[THREE_BODIES]->max_intrs;
                rec_cap = Rec_Layout_Size( val_lay );

                sHipCheckMalloc( (void **) &d_val_vj, &val_vj_size,
                        sizeof(real) * 8 * system->total_cap, __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_val_acc, &val_acc_size,
                        sizeof(real) * 2 * system->total_cap, __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_val_rec_j, &val_rec_j_size,
                        sizeof(int) * rec_cap, __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_val_rec_pi, &val_rec_pi_size,
                        sizeof(int) * rec_cap, __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_val_rec_pk, &val_rec_pk_size,
                        sizeof(int) * rec_cap, __FILE__, __LINE__ );
                sHipCheckMalloc( (void **) &d_val_rec_theta, &val_rec_theta_size,
                        sizeof(real) * rec_cap, __FILE__, __LINE__ );

                /* the number of records of this step is known only on the device: size
                 * the pair kernel from the count of the previous step (copied back without
                 * waiting); its threads stride over the records, so any count is covered */
                if ( val_cnt_pinned[0] >= 0 && Rec_Lost( val_cnt_pinned, val_lay ) == TRUE )
                {
                    fprintf( stderr, "[ERROR] valence angle records overflow (%d records, capacity %d)\n",
                            Rec_Count_Sum( val_cnt_pinned ), rec_cap );
                    MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
                }
                blocks_rec = (val_cnt_pinned[0] >= 0)
                    ? Rec_Blocks( val_cnt_pinned, control->gpu_block_size )
                    : Rec_Blocks_Per( 8 * system->N / GPU_REC_SEGS, control->gpu_block_size );
                nthreads = blocks_rec * control->gpu_block_size;

                sHipMemsetAsync( d_val_cnt, 0, sizeof(int) * GPU_REC_CNT_INTS,
                        control->gpu_streams[3], __FILE__, __LINE__ );

                /* atom types from the compact records when they exist (step 57) */
                vdw_atom const * val_ap = NULL;
                if ( d_vdw_pack != NULL )
                {
                    hipStreamWaitEvent( control->gpu_streams[3], pack_ev, 0 );
                    val_ap = d_vdw_pack;
                }

                k_valence_angles_list_opt <<< LW_BLOCKS( system->N, LW_VAL_LIST, control->gpu_block_size ), control->gpu_block_size,
                                           (sizeof(hipcub::WarpScan<int>::TempStorage)
                                            + sizeof(hipcub::WarpReduce<double>::TempStorage)) * (control->gpu_block_size / WARP_SIZE),
                                           control->gpu_streams[3] >>>
                    ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
                      system->reax_param.d_tbp, system->reax_param.d_thbp, control->thb_cut,
                      workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
                      workspace->d_workspace->Delta, workspace->d_workspace->dDelta_lp,
                      workspace->d_workspace->nlp, workspace->d_workspace->vlpex,
                      workspace->d_workspace->CdDelta, workspace->d_workspace->f,
                      *(lists[BONDS]), *(lists[THREE_BODIES]), system->n, system->N,
                      system->reax_param.num_atom_types,
                      spad, &spad[system->N], &spad[2 * system->N],
                      system->d_total_thbodies, d_val_vj, d_val_acc, d_val_cnt,
                      d_val_rec_j, d_val_rec_pi, d_val_rec_pk, d_val_rec_theta, val_lay, val_ap,
                      control->reaxff_smooth );
                hipCheckError( );

                k_valence_angles_pairs <<< blocks_rec, control->gpu_block_size,
                                       0, control->gpu_streams[3] >>>
                    ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
                      system->reax_param.d_thbp, control->thb_cut,
                      workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
                      workspace->d_workspace->CdDelta,
                      (GPU_BONDED_F_STRIDE( control, system ) > 0)
                      ? workspace->d_workspace->f_tor : workspace->d_workspace->f,
                      *(lists[BONDS]), system->reax_param.num_atom_types,
                      spad, &spad[system->N], &spad[2 * system->N],
                      d_val_vj, d_val_acc, d_val_cnt, d_val_rec_j, d_val_rec_pi, d_val_rec_pk,
                      d_val_rec_theta, val_lay, nthreads, val_ap,
                      GPU_BONDED_F_STRIDE( control, system ),
                      (GPU_BONDED_E_EVERY_STEP) ? TRUE : update_energy,
                      control->reaxff_smooth );
                hipCheckError( );

                k_valence_angles_sbo <<< control->blocks_n, control->gpu_block_size,
                                     0, control->gpu_streams[3] >>>
                    ( d_val_acc, *(lists[BONDS]), system->n );
                hipCheckError( );

                sHipMemcpyAsync( val_cnt_pinned, d_val_cnt, sizeof(int) * GPU_REC_CNT_INTS,
                        hipMemcpyDeviceToHost, control->gpu_streams[3], __FILE__, __LINE__ );
            }
#else
            {
                k_valence_angles_part1_opt <<< control->blocks_warp_N, control->gpu_block_size,
                                           (sizeof(hipcub::WarpScan<int>::TempStorage)
                                            + sizeof(hipcub::WarpReduce<double>::TempStorage)) * (control->gpu_block_size / WARP_SIZE),
                                           control->gpu_streams[3] >>>
                    ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
                      system->reax_param.d_tbp, system->reax_param.d_thbp, control->thb_cut,
                      workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
                      workspace->d_workspace->Delta, workspace->d_workspace->dDelta_lp,
                      workspace->d_workspace->nlp, workspace->d_workspace->vlpex,
                      workspace->d_workspace->CdDelta, workspace->d_workspace->f,
                      *(lists[BONDS]), *(lists[THREE_BODIES]), system->n, system->N,
                      system->reax_param.num_atom_types, 
    #if defined(GPU_ATOMIC_EV)
                      &data->d_my_en[E_ANG], &data->d_my_en[E_PEN], &data->d_my_en[E_COA]
    #else
                      spad, &spad[system->N], &spad[2 * system->N]
    #endif
                      , system->d_total_thbodies );
            }
#endif

//            k_valence_angles_part1_no_cache_opt <<< control->blocks_warp_N, control->gpu_block_size,
//                                       (sizeof(hipcub::WarpScan<int>::TempStorage)
//                                        + sizeof(hipcub::WarpReduce<double>::TempStorage)) * (control->gpu_block_size / WARP_SIZE),
//                                       control->gpu_streams[3] >>>
//                ( system->d_my_atoms, system->reax_param.gp.d_l, system->reax_param.d_sbp,
//                  system->reax_param.d_tbp, system->reax_param.d_thbp, control->thb_cut,
//                  workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
//                  workspace->d_workspace->Delta, workspace->d_workspace->dDelta_lp,
//                  workspace->d_workspace->nlp, workspace->d_workspace->vlpex,
//                  workspace->d_workspace->CdDelta, workspace->d_workspace->f,
//                  *(lists[BONDS]), system->n, system->N,
//                  system->reax_param.num_atom_types, 
//#if defined(GPU_ATOMIC_EV)
//                  &data->d_my_en[E_ANG], &data->d_my_en[E_PEN], &data->d_my_en[E_COA]
//#else
//                  spad, &spad[system->N], &spad[2 * system->N]
//#endif
//                );
        }
        else if ( control->virial == 1 )
        {
            k_valence_angles_virial_part1 <<< control->blocks_N, control->gpu_block_size,
                                          0, control->gpu_streams[3] >>>
                ( system->d_my_atoms, system->reax_param.gp.d_l,
                  system->reax_param.d_sbp, system->reax_param.d_thbp, control->thb_cut,
                  workspace->d_workspace->total_bond_order, workspace->d_workspace->Delta_boc,
                  workspace->d_workspace->Delta, workspace->d_workspace->dDelta_lp,
                  workspace->d_workspace->nlp, workspace->d_workspace->vlpex,
                  workspace->d_workspace->CdDelta, workspace->d_workspace->f,
                  *(lists[BONDS]), *(lists[THREE_BODIES]), system->n, system->N,
                  system->reax_param.num_atom_types, 
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_ANG], &data->d_my_en[E_PEN], &data->d_my_en[E_COA],
                  &data->d_my_ext_press
#else
                  spad, &spad[system->N], &spad[2 * system->N], (rvec *) (&spad[3 * system->N])
#endif
                );
        }
        hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
        if ( update_energy == TRUE )
        {
            GPU_Reduction_Sum( spad, &data->d_my_en[E_ANG], system->N, 3,
                    control->gpu_streams[3] );

            GPU_Reduction_Sum( &spad[system->N], &data->d_my_en[E_PEN], system->N, 3,
                    control->gpu_streams[3] );

            GPU_Reduction_Sum( &spad[2 * system->N], &data->d_my_en[E_COA], system->N, 3,
                    control->gpu_streams[3] );

            if ( control->virial == 1 )
            {
                rvec_spad = (rvec *) (&spad[3 * system->N]);

                GPU_Reduction_Sum( rvec_spad, &data->d_my_ext_press,
                        system->N, 3, control->gpu_streams[3] );
            }
        }
#endif

#if !defined(GPU_KERNEL_ATOMIC)
        k_valence_angles_part2 <<< control->blocks_N, control->gpu_block_size,
                               0, control->gpu_streams[3] >>>
            ( workspace->d_workspace->CdDelta, workspace->d_workspace->f,
              *(lists[BONDS]), system->N );
        hipCheckError( );
#endif
    }

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_VALENCE_STOP], control->gpu_streams[3] );
#endif

    return ret;
}
