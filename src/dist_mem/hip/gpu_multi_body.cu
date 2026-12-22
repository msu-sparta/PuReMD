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

#include "gpu_multi_body.h"

#include "gpu_ereaxff.h"
#include "gpu_helpers.h"
#include "gpu_list.h"
#if !defined(GPU_ATOMIC_EV)
  #include "gpu_reduction.h"
#endif
#include "gpu_utils.h"

#include "../index_utils.h"

#include <hipcub/warp/warp_reduce.hpp>


/* Compute lone pair term */
GPU_GLOBAL void k_atom_energy_part1( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        real const * const Delta, real const * const Delta_lp,
        real const * const dDelta_lp, real * const CdDelta,
        reax_list bond_list, int n, int num_atom_types, real * const e_lp_g )
{
    int i, j, pj, type_i, type_j;
    real expvd2, inv_expvd2, dElp, CElp;
    real Di, vov3, deahu2dbo, deahu2dsbo;
    real e_lp;
    real CdDelta_i;
#define BL (bond_list.bond_list_gpu)

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const real p_lp3 = gp_l[5];
    type_i = my_atoms[i].type;

    /* lone-pair Energy */
    const real p_lp2 = sbp[type_i].p_lp2;      
    expvd2 = EXP( -75.0 * Delta_lp[i] );
    inv_expvd2 = 1.0 / ( 1.0 + expvd2 );

    /* calculate the energy */
    e_lp = p_lp2 * Delta_lp[i] * inv_expvd2;

    dElp = p_lp2 * inv_expvd2 + 75.0 * p_lp2 * Delta_lp[i]
        * expvd2 * SQR(inv_expvd2);
    CElp = dElp * dDelta_lp[i];

    // lp - 1st term  
    CdDelta_i = CElp;

    /* correction for C2 */
    if ( gp_l[5] > 0.001
            && GPU_strncmp( sbp[type_i].name, "C", sizeof(sbp[type_i].name) ) == 0 )
    {
        for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj )
        {
            if ( my_atoms[i].orig_id < 
                    my_atoms[BL.nbr[pj]].orig_id )
            {
                j = BL.nbr[pj];
                type_j = my_atoms[j].type;

                if ( GPU_strncmp( sbp[type_j].name, "C", sizeof(sbp[type_j].name) ) == 0 )
                {
                    Di = Delta[i];
                    vov3 = BL.BO[pj] - Di - 0.04 * FOURTH( Di );

                    if ( vov3 > 3.0 )
                    {
                        e_lp += p_lp3 * SQR( vov3 - 3.0 );

                        deahu2dbo = 2.0 * p_lp3 * (vov3 - 3.0);
                        deahu2dsbo = 2.0 * p_lp3 * (vov3 - 3.0)
                            * (-1.0 - 0.16 * CUBE( Di ));

                        atomicAdd( &BL.Cdbo[pj], deahu2dbo );
                        CdDelta_i += deahu2dsbo;
                    }
                }    
            }
        }
    }

#if defined(GPU_STREAM_SINGLE_ACCUM)
    atomicAdd( &CdDelta[i], CdDelta_i );
#else
    CdDelta[i] += CdDelta_i;
#endif
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_lp_g, (double) e_lp );
#else
    e_lp_g[i] = e_lp;
#endif

#undef BL
}


/* lanes per atom in k_atom_energy_part1_opt and k_atom_energy_part2_opt (logical warps, see gpu_helpers.h) */
#ifndef LW_AE
  #define LW_AE LW_SHORT_LIST(8)
#endif


/* Compute lone pair term */
GPU_GLOBAL void k_atom_energy_part1_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        real const * const Delta, real const * const Delta_lp,
        real const * const dDelta_lp, real * const CdDelta,
        reax_list bond_list, int n, int num_atom_types, real * const e_lp_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp1[];
    int i, j, pj, type_i, type_j, thread_id, warp_id, lane_id, itr;
    int start_i, end_i;
    real expvd2, inv_expvd2, dElp, CElp;
    real Di, vov3, deahu2dbo, deahu2dsbo;
    real e_lp;
    real p_lp2, p_lp3;
    real CdDelta_i;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* LW_AE lanes of a warp are assigned the interactions of one atom */
    i = thread_id / LW_AE;

    if ( i >= n )
    {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = thread_id % LW_AE;
    p_lp3 = gp_l[5];
    type_i = my_atoms[i].type;
    start_i = Start_Index( i, &bond_list );
    end_i = End_Index( i, &bond_list );

    if ( lane_id == 0 )
    {
        /* lone-pair Energy */
        p_lp2 = sbp[type_i].p_lp2;      
        expvd2 = EXP( -75.0 * Delta_lp[i] );
        inv_expvd2 = 1.0 / ( 1.0 + expvd2 );

        /* calculate the energy */
        e_lp = p_lp2 * Delta_lp[i] * inv_expvd2;

        dElp = p_lp2 * inv_expvd2 + 75.0 * p_lp2 * Delta_lp[i]
            * expvd2 * SQR(inv_expvd2);
        CElp = dElp * dDelta_lp[i];

        // lp - 1st term  
        CdDelta_i = CElp;
    }
    else
    {
        e_lp = 0.0;
        CdDelta_i = 0.0;
    }

    /* correction for C2 */
    if ( gp_l[5] > 0.001
            && GPU_strncmp( sbp[type_i].name, "C", sizeof(sbp[type_i].name) ) == 0 )
    {
        for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + LW_AE - 1) / LW_AE; ++itr )
        {
            if ( pj < end_i && my_atoms[i].orig_id < 
                    my_atoms[BL.nbr[pj]].orig_id )
            {
                j = BL.nbr[pj];
                type_j = my_atoms[j].type;

                if ( GPU_strncmp( sbp[type_j].name, "C", sizeof(sbp[type_j].name) ) == 0 )
                {
                    Di = Delta[i];
                    vov3 = BL.BO[pj] - Di - 0.04 * FOURTH( Di );

                    if ( vov3 > 3.0 )
                    {
                        e_lp += p_lp3 * SQR( vov3 - 3.0 );

                        deahu2dbo = 2.0 * p_lp3 * (vov3 - 3.0);
                        deahu2dsbo = 2.0 * p_lp3 * (vov3 - 3.0)
                            * (-1.0 - 0.16 * CUBE( Di ));

                        atomicAdd( &BL.Cdbo[pj], deahu2dbo );
                        CdDelta_i += deahu2dsbo;
                    }
                }    
            }

            pj += LW_AE;
        }
    }

    CdDelta_i = LW_SUM( LW_AE, temp1[warp_id], CdDelta_i );
    e_lp = LW_SUM( LW_AE, temp1[warp_id], e_lp );

    if ( lane_id == 0 )
    {
#if defined(GPU_STREAM_SINGLE_ACCUM)
        atomicAdd( &CdDelta[i], CdDelta_i );
#else
        CdDelta[i] += CdDelta_i;
#endif
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_lp_g, (double) e_lp );
#else
        e_lp_g[i] = e_lp;
#endif
    }

#undef BL
}


/* Compute over- and under-coordination terms */
GPU_GLOBAL void k_atom_energy_part2( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp,
        real const * const Delta, real const * const Delta_lp_temp,
        real const * const dDelta_lp, real * const CdDelta,
        reax_list bond_list, int n, int num_atom_types,
        real * const e_ov_g, real * const e_un_g )
{
    int i, j, pj, type_i, type_j, tbp_ij;
    real Delta_lpcorr, dfvl;
    real DlpVi;
    real CEover1, CEover2, CEover3, CEover4;
    real exp_ovun1, exp_ovun2, sum_ovun1, sum_ovun2;
    real exp_ovun2n, exp_ovun6, exp_ovun8;
    real inv_exp_ovun1, inv_exp_ovun2, inv_exp_ovun2n, inv_exp_ovun8;
    real e_un, CEunder1, CEunder2, CEunder3, CEunder4;
#define BL (bond_list.bond_list_gpu)

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const real p_ovun3 = gp_l[32];
    const real p_ovun4 = gp_l[31];
    const real p_ovun6 = gp_l[6];
    const real p_ovun7 = gp_l[8];
    const real p_ovun8 = gp_l[9];
    sum_ovun1 = 0.0;
    sum_ovun2 = 0.0;
    type_i = my_atoms[i].type;
    const real p_ovun2 = sbp[type_i].p_ovun2;
    const real p_ovun5 = sbp[type_i].p_ovun5;

    /* over-coordination energy */
    if ( sbp[type_i].mass > 21.0 ) 
    {
        dfvl = 0.0;
    }
    else
    {
        /* only for 1st-row elements */
        dfvl = 1.0;
    }

    for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj )
    {
        j = BL.nbr[pj];
        type_j = my_atoms[j].type;
        tbp_ij = index_tbp(type_i, type_j, num_atom_types);

        sum_ovun1 += tbp[tbp_ij].p_ovun1 * tbp[tbp_ij].De_s * BL.BO[pj];
        sum_ovun2 += (Delta[j] - dfvl * Delta_lp_temp[j])
            * (BL.BO_pi[pj] + BL.BO_pi2[pj]);
    }

    exp_ovun1 = p_ovun3 * EXP( p_ovun4 * sum_ovun2 );
    inv_exp_ovun1 = 1.0 / (1.0 + exp_ovun1);
    Delta_lpcorr = Delta[i] - (dfvl * Delta_lp_temp[i]) * inv_exp_ovun1;

    exp_ovun2 = EXP( p_ovun2 * Delta_lpcorr );
    inv_exp_ovun2 = 1.0 / (1.0 + exp_ovun2);

    DlpVi = 1.0 / (Delta_lpcorr + sbp[type_i].valency + 1.0e-8);
    CEover1 = Delta_lpcorr * DlpVi * inv_exp_ovun2;

#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_ov_g, (double) (sum_ovun1 * CEover1) );
#else
    e_ov_g[i] = sum_ovun1 * CEover1;
#endif

    CEover2 = sum_ovun1 * DlpVi * inv_exp_ovun2 * (1.0 - Delta_lpcorr
            * ( DlpVi + p_ovun2 * exp_ovun2 * inv_exp_ovun2 ));

    CEover3 = CEover2 * (1.0 - dfvl * dDelta_lp[i] * inv_exp_ovun1 );

    CEover4 = CEover2 * (dfvl * Delta_lp_temp[i])
        * p_ovun4 * exp_ovun1 * SQR(inv_exp_ovun1);

    /* under-coordination potential */
    exp_ovun2n = 1.0 / exp_ovun2;
    exp_ovun6 = EXP( p_ovun6 * Delta_lpcorr );
    exp_ovun8 = p_ovun7 * EXP(p_ovun8 * sum_ovun2);
    inv_exp_ovun2n = 1.0 / (1.0 + exp_ovun2n);
    inv_exp_ovun8 = 1.0 / (1.0 + exp_ovun8);

    e_un = -p_ovun5 * (1.0 - exp_ovun6) * inv_exp_ovun2n * inv_exp_ovun8;
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_un_g, (double) e_un );
#else
    e_un_g[i] = e_un;
#endif

    CEunder1 = inv_exp_ovun2n * ( p_ovun5 * p_ovun6 * exp_ovun6 * inv_exp_ovun8
            + p_ovun2 * e_un * exp_ovun2n );
    CEunder2 = -e_un * p_ovun8 * exp_ovun8 * inv_exp_ovun8;
    CEunder3 = CEunder1 * (1.0 - dfvl * dDelta_lp[i] * inv_exp_ovun1);
    CEunder4 = CEunder1 * (dfvl * Delta_lp_temp[i])
        * p_ovun4 * exp_ovun1 * SQR(inv_exp_ovun1) + CEunder2;

    /* forces */
    // OvCoor - 2nd term, UnCoor - 1st term
#if defined(GPU_KERNEL_ATOMIC)
    atomicAdd( &CdDelta[i], CEover3 + CEunder3 );
#else
    CdDelta[i] += CEover3 + CEunder3;
#endif

    for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj )
    {
        j = BL.nbr[pj];
        tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

        // OvCoor-1st 
        atomicAdd( &BL.Cdbo[pj], CEover1 * tbp[tbp_ij].p_ovun1 * tbp[tbp_ij].De_s );
        // OvCoor-3a, UnCoor - 2a
#if defined(GPU_KERNEL_ATOMIC)
        atomicAdd( &CdDelta[j], (CEover4 + CEunder4) * (1.0 - dfvl * dDelta_lp[j])
            * (BL.BO_pi[pj] + BL.BO_pi2[pj]) );
#else
        BL.CdDelta_multi[pj] = (CEover4 + CEunder4) * (1.0 - dfvl * dDelta_lp[j])
            * (BL.BO_pi[pj] + BL.BO_pi2[pj]);
#endif
        // OvCoor-3b, UnCoor-2b
#if defined(GPU_STREAM_SINGLE_ACCUM)
        atomicAdd( &BL.Cdbopi[pj], (CEover4 + CEunder4) * (Delta[j] - dfvl
                * Delta_lp_temp[j]) );
        atomicAdd( &BL.Cdbopi2[pj], (CEover4 + CEunder4) * (Delta[j] - dfvl
                * Delta_lp_temp[j]) );
#else
        BL.Cdbopi_multi[pj] = (CEover4 + CEunder4) * (Delta[j] - dfvl
                * Delta_lp_temp[j]);
        BL.Cdbopi2_multi[pj] = (CEover4 + CEunder4) * (Delta[j] - dfvl
                * Delta_lp_temp[j]);
#endif
    }

#undef BL
}


/* Compute over- and under-coordination terms */
/* step 66: register cap through launch bounds */
#ifndef LB_AE2
#define LB_AE2 (5)
#endif
GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_AE2) k_atom_energy_part2_opt( reax_atom const * const my_atoms,
        real const * const gp_l, single_body_parameters const * const sbp,
        two_body_parameters const * const tbp,
        real const * const Delta, real const * const Delta_lp_temp,
        real const * const dDelta_lp, real * const CdDelta,
        reax_list bond_list, int n, int num_atom_types,
        real * const e_ov_g, real * const e_un_g )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp2[];
    int i, j, pj, type_i, type_j, tbp_ij, thread_id, warp_id, lane_id, itr;
    int start_i, end_i;
    real Delta_lpcorr, dfvl;
    real DlpVi;
    real CEover1, CEover2, CEover3, CEover4;
    real exp_ovun1, exp_ovun2, sum_ovun1, sum_ovun2;
    real exp_ovun2n, exp_ovun6, exp_ovun8;
    real inv_exp_ovun1, inv_exp_ovun2, inv_exp_ovun2n, inv_exp_ovun8;
    real e_un, CEunder1, CEunder2, CEunder3, CEunder4;
    real CdDelta_i;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    /* LW_AE lanes of a warp are assigned the interactions of one atom */
    i = thread_id / LW_AE;

    if ( i >= n )
    {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = thread_id % LW_AE;
    const real p_ovun3 = gp_l[32];
    const real p_ovun4 = gp_l[31];
    const real p_ovun6 = gp_l[6];
    const real p_ovun7 = gp_l[8];
    const real p_ovun8 = gp_l[9];
    sum_ovun1 = 0.0;
    sum_ovun2 = 0.0;
    e_un = 0.0;
    CdDelta_i = 0.0;
    type_i = my_atoms[i].type;
    const real p_ovun2 = sbp[type_i].p_ovun2;
    const real p_ovun5 = sbp[type_i].p_ovun5;
    start_i = Start_Index( i, &bond_list );
    end_i = End_Index( i, &bond_list );

    /* over-coordination energy */
    if ( sbp[type_i].mass > 21.0 ) 
    {
        dfvl = 0.0;
    }
    else
    {
        /* only for 1st-row elements */
        dfvl = 1.0;
    }

    for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + LW_AE - 1) / LW_AE; ++itr )
    {
        if ( pj < end_i )
        {
            j = BL.nbr[pj];
            type_j = my_atoms[j].type;
            tbp_ij = index_tbp(type_i, type_j, num_atom_types);

            sum_ovun1 += tbp[tbp_ij].p_ovun1 * tbp[tbp_ij].De_s * BL.BO[pj];
            sum_ovun2 += (Delta[j] - dfvl * Delta_lp_temp[j])
                * ( BL.BO_pi[pj] + BL.BO_pi2[pj] );
        }

        pj += LW_AE;
    }

    sum_ovun1 = LW_SUM( LW_AE, temp2[warp_id], sum_ovun1 );
    sum_ovun2 = LW_SUM( LW_AE, temp2[warp_id], sum_ovun2 );
    /* WarpReduce returns the sum in lane 0 only, and every lane uses these
     * sums for the per-bond coefficients below, so broadcast them */
    sum_ovun1 = lw_shfl<LW_AE>( sum_ovun1, 0 );
    sum_ovun2 = lw_shfl<LW_AE>( sum_ovun2, 0 );

    exp_ovun1 = p_ovun3 * EXP( p_ovun4 * sum_ovun2 );
    inv_exp_ovun1 = 1.0 / (1.0 + exp_ovun1);
    Delta_lpcorr = Delta[i] - (dfvl * Delta_lp_temp[i]) * inv_exp_ovun1;

    exp_ovun2 = EXP( p_ovun2 * Delta_lpcorr );
    inv_exp_ovun2 = 1.0 / (1.0 + exp_ovun2);

    DlpVi = 1.0 / (Delta_lpcorr + sbp[type_i].valency + 1.0e-8);
    CEover1 = Delta_lpcorr * DlpVi * inv_exp_ovun2;

    if ( lane_id == 0 )
    {
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_ov_g, (double) (sum_ovun1 * CEover1) );
#else
        e_ov_g[i] = sum_ovun1 * CEover1;
#endif
    }

    CEover2 = sum_ovun1 * DlpVi * inv_exp_ovun2 * (1.0 - Delta_lpcorr
            * ( DlpVi + p_ovun2 * exp_ovun2 * inv_exp_ovun2 ));

    CEover3 = CEover2 * (1.0 - dfvl * dDelta_lp[i] * inv_exp_ovun1 );

    CEover4 = CEover2 * (dfvl * Delta_lp_temp[i])
        * p_ovun4 * exp_ovun1 * SQR(inv_exp_ovun1);

    /* under-coordination potential */
    exp_ovun2n = 1.0 / exp_ovun2;
    exp_ovun6 = EXP( p_ovun6 * Delta_lpcorr );
    exp_ovun8 = p_ovun7 * EXP(p_ovun8 * sum_ovun2);
    inv_exp_ovun2n = 1.0 / (1.0 + exp_ovun2n);
    inv_exp_ovun8 = 1.0 / (1.0 + exp_ovun8);

    e_un = -p_ovun5 * (1.0 - exp_ovun6) * inv_exp_ovun2n * inv_exp_ovun8;
    if ( lane_id == 0 )
    {
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_un_g, (double) e_un );
#else
        e_un_g[i] = e_un;
#endif
    }

    CEunder1 = inv_exp_ovun2n * ( p_ovun5 * p_ovun6 * exp_ovun6 * inv_exp_ovun8
            + p_ovun2 * e_un * exp_ovun2n );
    CEunder2 = -e_un * p_ovun8 * exp_ovun8 * inv_exp_ovun8;
    CEunder3 = CEunder1 * (1.0 - dfvl * dDelta_lp[i] * inv_exp_ovun1);
    CEunder4 = CEunder1 * (dfvl * Delta_lp_temp[i])
        * p_ovun4 * exp_ovun1 * SQR(inv_exp_ovun1) + CEunder2;

    /* forces */
    if ( lane_id == 0 )
    {
        // OvCoor - 2nd term, UnCoor - 1st term
        CdDelta_i += CEover3 + CEunder3;
    }

    CdDelta_i = LW_SUM( LW_AE, temp2[warp_id], CdDelta_i );

    if ( lane_id == 0 )
    {
#if defined(GPU_KERNEL_ATOMIC)
        atomicAdd( &CdDelta[i], CdDelta_i );
#else
        CdDelta[i] += CdDelta_i;
#endif
    }

    for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + LW_AE - 1) / LW_AE; ++itr )
    {
        if ( pj < end_i )
        {
            j = BL.nbr[pj];
            tbp_ij = index_tbp(my_atoms[i].type, my_atoms[j].type, num_atom_types);

            // OvCoor-1st 
            atomicAdd( &BL.Cdbo[pj], CEover1 * tbp[tbp_ij].p_ovun1 * tbp[tbp_ij].De_s );
            // OvCoor-3a, UnCoor - 2a
#if defined(GPU_KERNEL_ATOMIC)
            atomicAdd( &CdDelta[j], (CEover4 + CEunder4) * (1.0 - dfvl * dDelta_lp[j])
                * (BL.BO_pi[pj] + BL.BO_pi2[pj]) );
#else
            BL.CdDelta_multi[pj] = (CEover4 + CEunder4) * (1.0 - dfvl * dDelta_lp[j])
                * (BL.BO_pi[pj] + BL.BO_pi2[pj]);
#endif
            // OvCoor-3b, UnCoor-2b
#if defined(GPU_STREAM_SINGLE_ACCUM)
            atomicAdd( &BL.Cdbopi[pj], (CEover4 + CEunder4) * (Delta[j] - dfvl
                    * Delta_lp_temp[j]) );
            atomicAdd( &BL.Cdbopi2[pj], (CEover4 + CEunder4) * (Delta[j] - dfvl
                    * Delta_lp_temp[j]) );
#else
            BL.Cdbopi_multi[pj] = (CEover4 + CEunder4) * (Delta[j] - dfvl
                    * Delta_lp_temp[j]);
            BL.Cdbopi2_multi[pj] = (CEover4 + CEunder4) * (Delta[j] - dfvl
                    * Delta_lp_temp[j]);
#endif
        }

        pj += LW_AE;
    }

#undef BL
}


#if !defined(GPU_KERNEL_ATOMIC)
/* Traverse bond list and accumulate lone pair contributions from bonded neighbors */
GPU_GLOBAL void k_atom_energy_part3( reax_list bond_list, real * const CdDelta, int n )
{
    int i, pj;
    real CdDelta_i;
#define BL (bond_list.bond_list_gpu)

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    CdDelta_i = 0.0;

    for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj )
    {
        CdDelta_i += BL.CdDelta_multi[BL.sym_index[pj]];
    }

#if defined(GPU_STREAM_SINGLE_ACCUM)
    atomicAdd( &CdDelta[i], CdDelta_i );
#else
    CdDelta[i] += CdDelta_i;
#endif

#undef BL
}
#endif


void GPU_Compute_Atom_Energy( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list ** lists,
        output_controls const * const out_control, mpi_datatypes * const mpi_data )
{
#if !defined(GPU_ATOMIC_EV)
    int update_energy;
    real *spad;
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_LPOVUN_START], control->gpu_streams[0] );
#endif

    if ( control->ereaxff == TRUE )
    {
        /* the same energies with valencies changed by electrons and holes,
         * and the energy of the electrons */
        GPU_Compute_eReaxFF_Energy( system, control, data, workspace, lists,
                out_control, mpi_data );

#if defined(LOG_PERFORMANCE)
        hipEventRecord( control->gpu_time_events[TE_LPOVUN_STOP], control->gpu_streams[0] );
#endif

        return;
    }

#if defined(GPU_ATOMIC_EV)
    sHipMemsetAsync( &data->d_my_en[E_OV], 0, sizeof(real) * 3,
            control->gpu_streams[0], __FILE__, __LINE__ );
#else
    sHipCheckMalloc( &workspace->d_workspace->scratch[0],
            &workspace->d_workspace->scratch_size[0],
            sizeof(real) * 3 * system->n, __FILE__, __LINE__ );

    spad = (real *) workspace->d_workspace->scratch[0];
    update_energy = IS_ENERGY_STEP( out_control, data );
#endif

//    k_atom_energy_part1 <<< control->blocks_n, control->gpu_block_size,
//                        0, control->gpu_streams[0] >>>
//        ( system->d_my_atoms, system->reax_param.gp.d_l,
//          system->reax_param.d_sbp, workspace->d_workspace->Delta,
//          workspace->d_workspace->Delta_lp, workspace->d_workspace->dDelta_lp,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//          workspace->d_workspace->CdDelta,
//#else
//          workspace->d_workspace->CdDelta_multi,
//#endif
//          *(lists[BONDS]), system->n, system->reax_param.num_atom_types,
//#if defined(GPU_ATOMIC_EV)
//          &data->d_my_en[E_LP]
//#else
//          spad
//#endif
//         );
//    hipCheckError( );

    k_atom_energy_part1_opt <<< LW_BLOCKS( system->n, LW_AE, control->gpu_block_size ), control->gpu_block_size,
                            sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                            control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.gp.d_l,
          system->reax_param.d_sbp, workspace->d_workspace->Delta,
          workspace->d_workspace->Delta_lp, workspace->d_workspace->dDelta_lp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
          workspace->d_workspace->CdDelta,
#else
          workspace->d_workspace->CdDelta_multi,
#endif
          *(lists[BONDS]), system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
          &data->d_my_en[E_LP]
#else
          spad
#endif
         );
    hipCheckError( );

//    k_atom_energy_part2 <<< control->blocks_n, control->gpu_block_size,
//                        0, control->gpu_streams[0] >>>
//        ( system->d_my_atoms, system->reax_param.gp.d_l,
//          system->reax_param.d_sbp, system->reax_param.d_tbp, workspace->d_workspace->Delta,
//          workspace->d_workspace->Delta_lp_temp,
//          (control->reaxff_smooth > 0) ? workspace->d_workspace->dDelta_lp_temp : workspace->d_workspace->dDelta_lp,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//          workspace->d_workspace->CdDelta,
//#else
//          workspace->d_workspace->CdDelta_multi,
//#endif
//          *(lists[BONDS]), system->n, system->reax_param.num_atom_types,
//#if defined(GPU_ATOMIC_EV)
//          &data->d_my_en[E_OV], &data->d_my_en[E_UN]
//#else
//          &spad[system->n], &spad[2 * system->n]
//#endif
//         );
//    hipCheckError( );

    k_atom_energy_part2_opt <<< LW_BLOCKS( system->n, LW_AE, control->gpu_block_size ), control->gpu_block_size,
                            sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                            control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.gp.d_l,
          system->reax_param.d_sbp, system->reax_param.d_tbp, workspace->d_workspace->Delta,
          workspace->d_workspace->Delta_lp_temp,
          /* smooth variants: derivative that matches Delta_lp_temp (see multi_body.c) */
          (control->reaxff_smooth > 0) ? workspace->d_workspace->dDelta_lp_temp : workspace->d_workspace->dDelta_lp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
          workspace->d_workspace->CdDelta,
#else
          workspace->d_workspace->CdDelta_multi,
#endif
          *(lists[BONDS]), system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
          &data->d_my_en[E_OV], &data->d_my_en[E_UN]
#else
          &spad[system->n], &spad[2 * system->n]
#endif
         );
    hipCheckError( );

#if !defined(GPU_KERNEL_ATOMIC)
    k_atom_energy_part3 <<< control->blocks_n, control->gpu_block_size,
                        0, control->gpu_streams[0] >>>
        ( *(lists[BONDS]),
#if defined(GPU_STREAM_SINGLE_ACCUM)
          workspace->d_workspace->CdDelta,
#else
          workspace->d_workspace->CdDelta_multi,
#endif
          system->n );
    hipCheckError( );
#endif

#if !defined(GPU_ATOMIC_EV)
    if ( update_energy == TRUE )
    {
        GPU_Reduction_Sum( spad, &data->d_my_en[E_LP], system->n, 0,
                control->gpu_streams[0] );

        GPU_Reduction_Sum( &spad[system->n], &data->d_my_en[E_OV], system->n, 0,
                control->gpu_streams[0] );

        GPU_Reduction_Sum( &spad[2 * system->n], &data->d_my_en[E_UN], system->n, 0,
                control->gpu_streams[0] );
    }
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_LPOVUN_STOP], control->gpu_streams[0] );
#endif
}
