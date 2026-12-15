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

#include "gpu_hydrogen_bonds.h"

#include "gpu_valence_angles.h"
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
#include <cstdlib>


/* one thread per atom implementation */
GPU_GLOBAL void k_hydrogen_bonds_part1( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        hbond_parameters const * const hbp,
        rvec * const f, reax_list far_nbr_list,
        reax_list bond_list, reax_list hbond_list, int n, 
        int num_atom_types, real * const e_hb_g )
{
    int i, j, k, pi, pk;
    int type_i, type_j, type_k;
    int start_j, end_j, hb_start_j, hb_end_j;
    int *hblist, hblist_size;
    int itr, top;
    int nbr_jk, hbp_ijk;
    real r_ij, r_jk, theta, cos_theta, sin_xhz4, cos_xhz1, sin_theta2;
    real e_hb, e_hb_, exp_hb2, exp_hb3, CEhb1, CEhb2, CEhb3;
    rvec dcos_theta_di, dcos_theta_dj, dcos_theta_dk;
    rvec dvec_jk;
    rvec f_j, f_k;
#define BL (bond_list.bond_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    e_hb_ = 0.0;

    /* discover the Hydrogen bonds between i-j-k triplets.
     * here j is H atom and there has to be some bond between i and j.
     * Hydrogen bond is between j and k.
     * so in this function i->X, j->H, k->Z when we map 
     * variables onto the ones in the handout. */

    /* j must be a hydrogen atom */
    if ( sbp[ my_atoms[j].type ].p_hbond == H_ATOM )
    {
        hblist = NULL;
        hblist_size = 0;
        type_j = my_atoms[j].type;
        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        hb_start_j = Start_Index( my_atoms[j].Hindex, &hbond_list );
        hb_end_j = End_Index( my_atoms[j].Hindex, &hbond_list );
        top = 0;
        rvec_MakeZero( f_j );

        if ( Num_Entries( j, &bond_list ) > hblist_size )
        {
            hblist_size = Num_Entries( j, &bond_list );
            hblist = (int *) malloc( sizeof(int) * hblist_size );
        }

        /* search bonded atoms i to atom j (hydrogen atom) for potential hydrogen bonding */
        for ( pi = start_j; pi < end_j; ++pi )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;

            if ( sbp[type_i].p_hbond == H_BONDING_ATOM
                    && BL.BO[pi] >= HB_THRESHOLD )
            {
                hblist[top] = pi;
                ++top;
            }
        }

        /* for each hbond of atom j */
        for ( pk = hb_start_j; pk < hb_end_j; ++pk )
        {
            k = hbond_list.hbond_list.nbr[pk];
            type_k = my_atoms[k].type;
            nbr_jk = hbond_list.hbond_list.ptr[pk];
            r_jk = far_nbr_list.far_nbr_list.d[nbr_jk];

            rvec_MakeZero( f_k );

            rvec_Scale( dvec_jk, hbond_list.hbond_list.scl[pk],
                    far_nbr_list.far_nbr_list.dvec[nbr_jk] );

            /* find matching hbond to atoms j and k */
            for ( itr = 0; itr < top; ++itr )
            {
                pi = hblist[itr];
                i = BL.nbr[pi];

                if ( my_atoms[i].orig_id != my_atoms[k].orig_id
                        && hbp[ index_hbp(my_atoms[i].type, type_j, type_k, num_atom_types) ].is_valid == TRUE )
                {
                    type_i = my_atoms[i].type;
                    r_ij = BL.d[pi];
                    hbp_ijk = index_hbp(type_i, type_j, type_k, num_atom_types);

                    Calculate_Theta( BL.dvec[pi], r_ij, dvec_jk, r_jk,
                            &theta, &cos_theta );

                    /* the derivative of cos(theta) */
                    Calculate_dCos_Theta( BL.dvec[pi], r_ij, dvec_jk, r_jk,
                            &dcos_theta_di, &dcos_theta_dj, &dcos_theta_dk );

                    /* hydrogen bond energy */
                    sin_theta2 = SIN( theta / 2.0 );
                    sin_xhz4 = SQR( sin_theta2 );
                    sin_xhz4 *= sin_xhz4;
                    cos_xhz1 = ( 1.0 - cos_theta );
                    exp_hb2 = EXP( -1.0 * hbp[hbp_ijk].p_hb2 * BL.BO[pi] );
                    exp_hb3 = EXP( -1.0 * hbp[hbp_ijk].p_hb3 * ( hbp[hbp_ijk].r0_hb / r_jk
                                + r_jk / hbp[hbp_ijk].r0_hb - 2.0 ) );

                    e_hb = hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * sin_xhz4;
                    e_hb_ += e_hb;

                    CEhb1 = hbp[hbp_ijk].p_hb1 * hbp[hbp_ijk].p_hb2 * exp_hb2 * exp_hb3 * sin_xhz4;
                    CEhb2 = -0.5 * hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * cos_xhz1;
                    CEhb3 = hbp[hbp_ijk].p_hb3 * e_hb * (hbp[hbp_ijk].r0_hb / SQR( r_jk )
                            + -1.0 / hbp[hbp_ijk].r0_hb);

                    /* hydrogen bond forces */
                    /* dbo term */
#if defined(GPU_STREAM_SINGLE_ACCUM)
                    atomicAdd( &BL.Cdbo[pi], CEhb1 );
#else
                    BL.Cdbo_hbonds[pi] += CEhb1;
#endif

                    /* dcos terms */
#if defined(GPU_KERNEL_ATOMIC)
                    atomic_rvecScaledAdd( f[i], CEhb2, dcos_theta_di );
#else
                    rvec_ScaledAdd( BL.f_hb[pi], CEhb2, dcos_theta_di ); 
#endif
                    rvec_ScaledAdd( f_j, CEhb2, dcos_theta_dj );
                    rvec_ScaledAdd( f_k, CEhb2, dcos_theta_dk );

                    /* dr terms */
                    rvec_ScaledAdd( f_j, -1.0 * CEhb3 / r_jk, dvec_jk ); 
                    rvec_ScaledAdd( f_k, CEhb3 / r_jk, dvec_jk );
                }
            }

//#if defined(GPU_KERNEL_ATOMIC)
            atomic_rvecAdd( f[k], f_k );
//#else
//            rvec_Copy( hbond_list.hbond_list.f_hb[pk], f_k );
//#endif
        }

        if ( hblist != NULL )
        {
            free( hblist );
        }

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
        atomic_rvecAdd( f[j], f_j );
#else
        rvec_Copy( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_hb_g, (double) e_hb_ );
    }
#else
    }

    e_hb_g[j] = e_hb_;
#endif

#undef BL
}


/* one thread per atom implementation */
GPU_GLOBAL void k_hydrogen_bonds_part1_opt( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        hbond_parameters const * const hbp,
        rvec * const f, reax_list far_nbr_list,
        reax_list bond_list, reax_list hbond_list, int n, 
        int num_atom_types, real * const e_hb_g, real hb_rcut, int smooth )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_d[];
    int i, j, k, pi, pk, thread_id, warp_id, lane_id, itr;
    int type_i, type_j, type_k;
    int start_j, end_j, hb_start_j, hb_end_j;
    int hbp_ijk;
    real r_jk, theta, cos_theta, sin_xhz4, cos_xhz1, sin_theta2;
    real e_hb, e_hb_, exp_hb2, exp_hb3, CEhb1, CEhb2, CEhb3;
    rvec dcos_theta_di, dcos_theta_dj, dcos_theta_dk;
    rvec dvec_jk;
    rvec f_j, f_k;
    int orig_i;
    real bo_pi, d_pi, cdbo;
    rvec dvec_pi, f_i, x_j;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    j = thread_id / warpSize;

    if ( j >= n )
    {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = thread_id % warpSize; 
    e_hb_ = 0.0;

    /* discover the Hydrogen bonds between i-j-k triplets.
     * here j is H atom and there has to be some bond between i and j.
     * Hydrogen bond is between j and k.
     * so in this function i->X, j->H, k->Z when we map 
     * variables onto the ones in the handout. */

    /* j must be a hydrogen atom */
    if ( sbp[ my_atoms[j].type ].p_hbond == H_ATOM )
    {
        type_j = my_atoms[j].type;
        rvec_Copy( x_j, my_atoms[j].x );
        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        hb_start_j = Start_Index( my_atoms[j].Hindex, &hbond_list );
        hb_end_j = End_Index( my_atoms[j].Hindex, &hbond_list );
        rvec_MakeZero( f_j );

        /* each bond of atom j in turn (a hydrogen atom has few), with the
         * hbonds of atom j spread over the lanes of the warp */
        for ( pi = start_j; pi < end_j; ++pi )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;

            /* same decision in all lanes */
            if ( sbp[type_i].p_hbond != H_BONDING_ATOM || BL.BO[pi] < HB_THRESHOLD )
            {
                continue;
            }

            orig_i = my_atoms[i].orig_id;
            bo_pi = BL.BO[pi];
            d_pi = BL.d[pi];
            rvec_Copy( dvec_pi, BL.dvec[pi] );
            cdbo = 0.0;
            rvec_MakeZero( f_i );

            for ( itr = 0, pk = hb_start_j + lane_id; itr < (hb_end_j - hb_start_j + warpSize - 1) / warpSize; ++itr )
            {
                if ( pk < hb_end_j )
                {
                    k = hbond_list.hbond_list.nbr[pk];

                    if ( orig_i != my_atoms[k].orig_id )
                    {
                        type_k = my_atoms[k].type;
                        /* distance and displacement from the positions */
                        dvec_jk[0] = my_atoms[k].x[0] - x_j[0];
                        dvec_jk[1] = my_atoms[k].x[1] - x_j[1];
                        dvec_jk[2] = my_atoms[k].x[2] - x_j[2];
                        r_jk = norm3d( dvec_jk[0], dvec_jk[1], dvec_jk[2] );
                        rvec_Scale( dvec_jk, hbond_list.hbond_list.scl[pk], dvec_jk );
                        hbp_ijk = index_hbp(type_i, type_j, type_k, num_atom_types);

                        Calculate_Theta( dvec_pi, d_pi, dvec_jk, r_jk,
                                &theta, &cos_theta );

                        /* the derivative of cos(theta) */
                        Calculate_dCos_Theta( dvec_pi, d_pi, dvec_jk, r_jk,
                                &dcos_theta_di, &dcos_theta_dj, &dcos_theta_dk );

                        /* hydrogen bond energy */
                        sin_theta2 = SIN( theta / 2.0 );
                        sin_xhz4 = SQR( sin_theta2 );
                        sin_xhz4 *= sin_xhz4;
                        cos_xhz1 = ( 1.0 - cos_theta );
                        exp_hb2 = EXP( -1.0 * hbp[hbp_ijk].p_hb2 * bo_pi );
                        exp_hb3 = EXP( -1.0 * hbp[hbp_ijk].p_hb3 * ( hbp[hbp_ijk].r0_hb / r_jk
                                    + r_jk / hbp[hbp_ijk].r0_hb - 2.0 ) );

                        e_hb = hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * sin_xhz4;

                        CEhb1 = hbp[hbp_ijk].p_hb1 * hbp[hbp_ijk].p_hb2 * exp_hb2 * exp_hb3 * sin_xhz4;
                        CEhb2 = -0.5 * hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * cos_xhz1;
                        CEhb3 = hbp[hbp_ijk].p_hb3 * e_hb * (hbp[hbp_ijk].r0_hb / SQR( r_jk )
                                + -1.0 / hbp[hbp_ijk].r0_hb);

                        /* smooth variants: times S(BO_ij), rising from 0.01 to 0.04, and
                         * S(r_jk), falling from 0.9 hb_rcut to hb_rcut (2019 paper) */
                        if ( smooth > 0 )
                        {
                            real dS_bo, dS_r;
                            const real S_bo = Smooth_BO_Taper( bo_pi, HB_THRESHOLD, &dS_bo );
                            const real S_r = Smooth_R_Taper( r_jk, hb_rcut, &dS_r );

                            CEhb1 = CEhb1 * S_bo * S_r + e_hb * dS_bo * S_r;
                            CEhb2 *= S_bo * S_r;
                            CEhb3 = CEhb3 * S_bo * S_r + e_hb * S_bo * dS_r;
                            e_hb *= S_bo * S_r;
                        }

                        e_hb_ += e_hb;

                        /* dbo term and force on atom i, summed over the warp below */
                        cdbo += CEhb1;
                        rvec_ScaledAdd( f_i, CEhb2, dcos_theta_di );

                        rvec_ScaledAdd( f_j, CEhb2, dcos_theta_dj );
                        rvec_ScaledAdd( f_j, -1.0 * CEhb3 / r_jk, dvec_jk );

                        rvec_Scale( f_k, CEhb2, dcos_theta_dk );
                        rvec_ScaledAdd( f_k, CEhb3 / r_jk, dvec_jk );
                        atomic_rvecAdd( f[k], f_k );
                    }
                }

                pk += warpSize;
            }

            cdbo = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(cdbo);
            f_i[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[0]);
            f_i[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[1]);
            f_i[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_i[2]);

            if ( lane_id == 0 )
            {
#if defined(GPU_STREAM_SINGLE_ACCUM)
                atomicAdd( &BL.Cdbo[pi], cdbo );
#else
                BL.Cdbo_hbonds[pi] += cdbo;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                atomic_rvecAdd( f[i], f_i );
#else
                rvec_ScaledAdd( BL.f_hb[pi], 1.0, f_i );
#endif
            }
        }

        f_j[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[0]);
        f_j[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[1]);
        f_j[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[2]);
        e_hb_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_hb_);

        if ( lane_id == 0 )
        {
#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
            atomic_rvecAdd( f[j], f_j );
#else
            rvec_Copy( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
            atomicAdd( (double *) e_hb_g, (double) e_hb_ );
        }
    }
#else
        }
    }

    if ( lane_id == 0 )
    {
        e_hb_g[j] = e_hb_;
    }
#endif

#undef BL
}


/* step 56: compact atom records of gpu_forces.cu / gpu_nonbonded.cu (step 48, 50) */
typedef struct
{
    double x[3];
    double q;
    int type;
    int orig_id;
} vdw_atom;
extern vdw_atom *d_vdw_pack;
extern int gpu_vdw_pack_gen;
extern hipEvent_t pack_ev;
static int hb_pack_gen_seen = -1;


/* step 61: the step 56 kernel on the compact records, with the hydrogen bond list of atom j walked
 * once for up to two bonds i-j at a time (before: once per bond). Atom k, r_jk and
 * the exponential of the distance term are loaded or computed once per atom k, and one
 * atomic force update on atom k covers both bonds. */
struct hb2_bond
{
    int pi;
    int type_i;
    int orig_i;
    int hbp_last;
    real exp_hb2;
    real d;
    rvec dvec;
    real cdbo;
    rvec f_i;
};


#ifndef LB_HB2
#define LB_HB2 (3)
#endif

GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_HB2) k_hydrogen_bonds_part1_pack2( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        hbond_parameters const * const hbp,
        rvec * const f, reax_list far_nbr_list,
        reax_list bond_list, reax_list hbond_list, int n,
        int num_atom_types, real * const e_hb_g, vdw_atom const * const ap,
        real hb_rcut, int smooth )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_d[];
    int i, j, k, b, nb, pi, pk, thread_id, warp_id, lane_id, itr, any;
    int type_j, type_k, orig_k, hbp_ijk, hbp_prev;
    int start_j, end_j, hb_start_j, hb_end_j;
    real r_jk, e_hb_, e_hb, exp_hb3, cos_theta, cos_xhz1, sin_xhz4;
    real p_hb1, p_hb2, p_hb3, r0_hb, CEhb1, CEhb2, CEhb3, cdbo;
    rvec dvec_jk, f_j, f_k, x_j, f_i;
    rvec dcos_theta_di, dcos_theta_dj, dcos_theta_dk;
    hb2_bond B[2];
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    j = thread_id / warpSize;

    if ( j >= n )
    {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = thread_id % warpSize;
    e_hb_ = 0.0;

    /* j must be a hydrogen atom */
    if ( sbp[ my_atoms[j].type ].p_hbond == H_ATOM )
    {
        type_j = my_atoms[j].type;
        rvec_Copy( x_j, my_atoms[j].x );
        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        hb_start_j = Start_Index( my_atoms[j].Hindex, &hbond_list );
        hb_end_j = End_Index( my_atoms[j].Hindex, &hbond_list );
        rvec_MakeZero( f_j );

        pi = start_j;
        while ( pi < end_j )
        {
            /* the next (up to) two bonds of atom j that can form hydrogen bonds,
             * the same in all lanes */
            nb = 0;
            for ( ; pi < end_j && nb < 2; ++pi )
            {
                i = BL.nbr[pi];

                if ( sbp[ my_atoms[i].type ].p_hbond == H_BONDING_ATOM
                        && BL.BO[pi] >= HB_THRESHOLD )
                {
                    if ( nb == 0 )
                    {
                        B[0].pi = pi;
                        B[0].type_i = my_atoms[i].type;
                        B[0].orig_i = my_atoms[i].orig_id;
                    }
                    else
                    {
                        B[1].pi = pi;
                        B[1].type_i = my_atoms[i].type;
                        B[1].orig_i = my_atoms[i].orig_id;
                    }
                    ++nb;
                }
            }

            if ( nb == 0 )
            {
                break;
            }

#pragma unroll
            for ( b = 0; b < 2; ++b )
            {
                B[b].hbp_last = -1;
                B[b].exp_hb2 = 0.0;
                B[b].cdbo = 0.0;
                rvec_MakeZero( B[b].f_i );
                if ( b < nb )
                {
                    B[b].d = BL.d[B[b].pi];
                    rvec_Copy( B[b].dvec, BL.dvec[B[b].pi] );
                }
                else
                {
                    B[b].pi = -1;
                    B[b].type_i = 0;
                    B[b].orig_i = -1;
                    B[b].d = 1.0;
                    rvec_MakeZero( B[b].dvec );
                }
            }

            for ( itr = 0, pk = hb_start_j + lane_id; itr < (hb_end_j - hb_start_j + warpSize - 1) / warpSize; ++itr )
            {
                if ( pk < hb_end_j )
                {
                    k = hbond_list.hbond_list.nbr[pk];
                    orig_k = ap[k].orig_id;
                    type_k = ap[k].type;
                    dvec_jk[0] = ap[k].x[0] - x_j[0];
                    dvec_jk[1] = ap[k].x[1] - x_j[1];
                    dvec_jk[2] = ap[k].x[2] - x_j[2];
                    r_jk = norm3d( dvec_jk[0], dvec_jk[1], dvec_jk[2] );
                    rvec_Scale( dvec_jk, hbond_list.hbond_list.scl[pk], dvec_jk );
                    rvec_MakeZero( f_k );
                    hbp_prev = -1;
                    exp_hb3 = 0.0;
                    any = 0;

#pragma unroll
                    for ( b = 0; b < 2; ++b )
                    {
                        if ( b < nb && B[b].orig_i != orig_k )
                        {
                            any = 1;
                            hbp_ijk = index_hbp( B[b].type_i, type_j, type_k, num_atom_types );
                            p_hb1 = hbp[hbp_ijk].p_hb1;
                            p_hb2 = hbp[hbp_ijk].p_hb2;
                            p_hb3 = hbp[hbp_ijk].p_hb3;
                            r0_hb = hbp[hbp_ijk].r0_hb;

                            if ( hbp_ijk != B[b].hbp_last )
                            {
                                B[b].exp_hb2 = EXP( -1.0 * p_hb2 * BL.BO[B[b].pi] );
                                B[b].hbp_last = hbp_ijk;
                            }

                            if ( hbp_ijk != hbp_prev )
                            {
                                exp_hb3 = EXP( -1.0 * p_hb3 * ( r0_hb / r_jk + r_jk / r0_hb - 2.0 ) );
                                hbp_prev = hbp_ijk;
                            }

                            cos_theta = rvec_Dot( B[b].dvec, dvec_jk ) / ( B[b].d * r_jk );
                            if ( cos_theta > 1.0 )
                            {
                                cos_theta = 1.0;
                            }
                            if ( cos_theta < -1.0 )
                            {
                                cos_theta = -1.0;
                            }

                            Calculate_dCos_Theta( B[b].dvec, B[b].d, dvec_jk, r_jk,
                                    &dcos_theta_di, &dcos_theta_dj, &dcos_theta_dk );

                            cos_xhz1 = ( 1.0 - cos_theta );
                            sin_xhz4 = SQR( 0.5 * cos_xhz1 );

                            e_hb = p_hb1 * (1.0 - B[b].exp_hb2) * exp_hb3 * sin_xhz4;

                            CEhb1 = p_hb1 * p_hb2 * B[b].exp_hb2 * exp_hb3 * sin_xhz4;
                            CEhb2 = -0.5 * p_hb1 * (1.0 - B[b].exp_hb2) * exp_hb3 * cos_xhz1;
                            CEhb3 = p_hb3 * e_hb * (r0_hb / SQR( r_jk ) + -1.0 / r0_hb);

                            /* smooth variants: times S(BO_ij), rising from 0.01 to 0.04, and
                             * S(r_jk), falling from 0.9 hb_rcut to hb_rcut (2019 paper) */
                            if ( smooth > 0 )
                            {
                                real dS_bo, dS_r;
                                const real S_bo = Smooth_BO_Taper( BL.BO[B[b].pi], HB_THRESHOLD, &dS_bo );
                                const real S_r = Smooth_R_Taper( r_jk, hb_rcut, &dS_r );

                                CEhb1 = CEhb1 * S_bo * S_r + e_hb * dS_bo * S_r;
                                CEhb2 *= S_bo * S_r;
                                CEhb3 = CEhb3 * S_bo * S_r + e_hb * S_bo * dS_r;
                                e_hb *= S_bo * S_r;
                            }

                            e_hb_ += e_hb;

                            B[b].cdbo += CEhb1;
                            rvec_ScaledAdd( B[b].f_i, CEhb2, dcos_theta_di );

                            rvec_ScaledAdd( f_j, CEhb2, dcos_theta_dj );
                            rvec_ScaledAdd( f_j, -1.0 * CEhb3 / r_jk, dvec_jk );

                            rvec_ScaledAdd( f_k, CEhb2, dcos_theta_dk );
                            rvec_ScaledAdd( f_k, CEhb3 / r_jk, dvec_jk );
                        }
                    }

                    if ( any )
                    {
                        atomic_rvecAdd( f[k], f_k );
                    }
                }

                pk += warpSize;
            }

            /* dbo term and force on atom i of each bond, summed over the warp */
#pragma unroll
            for ( b = 0; b < 2; ++b )
            {
                if ( b < nb )
                {
                    cdbo = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(B[b].cdbo);
                    f_i[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(B[b].f_i[0]);
                    f_i[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(B[b].f_i[1]);
                    f_i[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(B[b].f_i[2]);

                    if ( lane_id == 0 )
                    {
#if defined(GPU_STREAM_SINGLE_ACCUM)
                        atomicAdd( &BL.Cdbo[B[b].pi], cdbo );
#else
                        BL.Cdbo_hbonds[B[b].pi] += cdbo;
#endif
#if defined(GPU_KERNEL_ATOMIC)
                        atomic_rvecAdd( f[BL.nbr[B[b].pi]], f_i );
#else
                        rvec_ScaledAdd( BL.f_hb[B[b].pi], 1.0, f_i );
#endif
                    }
                }
            }
        }

        f_j[0] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[0]);
        f_j[1] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[1]);
        f_j[2] = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(f_j[2]);
        e_hb_ = hipcub::WarpReduce<double>(temp_d[warp_id]).Sum(e_hb_);

        if ( lane_id == 0 )
        {
#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
            atomic_rvecAdd( f[j], f_j );
#else
            rvec_Copy( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
            atomicAdd( (double *) e_hb_g, (double) e_hb_ );
        }
    }
#else
        }
    }

    if ( lane_id == 0 )
    {
        e_hb_g[j] = e_hb_;
    }
#endif

#undef BL
}


/* one thread per atom implementation */
GPU_GLOBAL void k_hydrogen_bonds_virial_part1( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        hbond_parameters const * const hbp, rvec * const f, reax_list far_nbr_list,
        reax_list bond_list, reax_list hbond_list, int n, 
        int num_atom_types, real * const e_hb_g, rvec * const ext_press_g )
{
    int i, j, k, pi, pk;
    int type_i, type_j, type_k;
    int start_j, end_j, hb_start_j, hb_end_j;
    int *hblist, hblist_size;
    int itr, top;
    int nbr_jk, hbp_ijk;
    ivec rel_jk;
    real r_ij, r_jk, theta, cos_theta, sin_xhz4, cos_xhz1, sin_theta2;
    real e_hb, e_hb_, exp_hb2, exp_hb3, CEhb1, CEhb2, CEhb3;
    rvec dcos_theta_di, dcos_theta_dj, dcos_theta_dk;
    rvec dvec_jk, temp, ext_press_l, f_j;
#define BL (bond_list.bond_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    e_hb_ = 0.0;
    rvec_MakeZero( ext_press_l );
    rvec_MakeZero( f_j );

    /* discover the Hydrogen bonds between i-j-k triplets.
     * here j is H atom and there has to be some bond between i and j.
     * Hydrogen bond is between j and k.
     * so in this function i->X, j->H, k->Z when we map 
     * variables onto the ones in the handout. */

    /* j must be a hydrogen atom */
    if ( sbp[ my_atoms[j].type ].p_hbond == H_ATOM )
    {
        hblist = NULL;
        hblist_size = 0;
        type_j = my_atoms[j].type;
        start_j = Start_Index( j, &bond_list );
        end_j = End_Index( j, &bond_list );
        hb_start_j = Start_Index( my_atoms[j].Hindex, &hbond_list );
        hb_end_j = End_Index( my_atoms[j].Hindex, &hbond_list );
        top = 0;

        if ( Num_Entries( j, &bond_list ) > hblist_size )
        {
            hblist_size = Num_Entries( j, &bond_list );
            hblist = (int *) malloc( sizeof(int) * hblist_size );
        }

        /* search bonded atoms i to atom j (hydrogen atom) for potential hydrogen bonding */
        for ( pi = start_j; pi < end_j; ++pi )
        {
            i = BL.nbr[pi];
            type_i = my_atoms[i].type;

            if ( sbp[type_i].p_hbond == H_BONDING_ATOM
                    && BL.BO[pi] >= HB_THRESHOLD )
            {
                hblist[top] = pi;
                ++top;
            }
        }

        /* for each hbond of atom j */
        for ( pk = hb_start_j; pk < hb_end_j; ++pk )
        {
            k = hbond_list.hbond_list.nbr[pk];
            type_k = my_atoms[k].type;
            nbr_jk = hbond_list.hbond_list.ptr[pk];
            r_jk = far_nbr_list.far_nbr_list.d[nbr_jk];

            rvec_Scale( dvec_jk, hbond_list.hbond_list.scl[pk],
                    far_nbr_list.far_nbr_list.dvec[nbr_jk] );

            /* find matching hbond to atoms j and k */
            for ( itr = 0; itr < top; ++itr )
            {
                pi = hblist[itr];
                i = BL.nbr[pi];

                if ( my_atoms[i].orig_id != my_atoms[k].orig_id
                        && hbp[ index_hbp(my_atoms[i].type, type_j, type_k, num_atom_types) ].is_valid == TRUE )
                {
                    type_i = my_atoms[i].type;
                    r_ij = BL.d[pi];
                    hbp_ijk = index_hbp(type_i, type_j, type_k, num_atom_types);

                    Calculate_Theta( BL.dvec[pi], r_ij, dvec_jk, r_jk,
                            &theta, &cos_theta );

                    /* the derivative of cos(theta) */
                    Calculate_dCos_Theta( BL.dvec[pi], r_ij, dvec_jk, r_jk,
                            &dcos_theta_di, &dcos_theta_dj, &dcos_theta_dk );

                    /* hydrogen bond energy */
                    sin_theta2 = SIN( theta / 2.0 );
                    sin_xhz4 = SQR( sin_theta2 );
                    sin_xhz4 *= sin_xhz4;
                    cos_xhz1 = ( 1.0 - cos_theta );
                    exp_hb2 = EXP( -1.0 * hbp[hbp_ijk].p_hb2 * BL.BO[pi] );
                    exp_hb3 = EXP( -1.0 * hbp[hbp_ijk].p_hb3 * ( hbp[hbp_ijk].r0_hb / r_jk
                                + r_jk / hbp[hbp_ijk].r0_hb - 2.0 ) );

                    e_hb = hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * sin_xhz4;
                    e_hb_ += e_hb;

                    CEhb1 = hbp[hbp_ijk].p_hb1 * hbp[hbp_ijk].p_hb2 * exp_hb2 * exp_hb3 * sin_xhz4;
                    CEhb2 = -0.5 * hbp[hbp_ijk].p_hb1 * (1.0 - exp_hb2) * exp_hb3 * cos_xhz1;
                    CEhb3 = hbp[hbp_ijk].p_hb3 * e_hb * (hbp[hbp_ijk].r0_hb / SQR( r_jk )
                            + -1.0 / hbp[hbp_ijk].r0_hb);

                    /* hydrogen bond forces */
                    /* dbo term */
#if defined(GPU_STREAM_SINGLE_ACCUM)
                    atomicAdd( &BL.Cdbo[pi], CEhb1 );
#else
                    BL.Cdbo_hbonds[pi] += CEhb1;
#endif

                    /* for pressure coupling, terms that are not related to bond order
                     * derivatives are added directly into pressure vector/tensor */
                    /* dcos terms */
                    rvec_Scale( temp, CEhb2, dcos_theta_di );
#if defined(GPU_KERNEL_ATOMIC)
                    atomic_rvecAdd( f[i], temp );
#else
                    rvec_Add( BL.f_hb[pi], temp );
#endif
                    rvec_iMultiply( temp, BL.rel_box[pi], temp );
                    rvec_Add( ext_press_l, temp );

                    rvec_ScaledAdd( f_j, CEhb2, dcos_theta_dj );

                    ivec_Scale( rel_jk, hbond_list.hbond_list.scl[pk],
                            far_nbr_list.far_nbr_list.rel_box[nbr_jk] );
                    rvec_Scale( temp, CEhb2, dcos_theta_dk );
//#if defined(GPU_KERNEL_ATOMIC)
                    atomic_rvecAdd( f[k], temp );
//#else
//                    rvec_Add( hbond_list.hbond_list.f_hb[pk], temp );
//#endif
                    rvec_iMultiply( temp, rel_jk, temp );
                    rvec_Add( ext_press_l, temp );

                    /* dr terms */
                    rvec_ScaledAdd( f_j, -1.0 * CEhb3 / r_jk, dvec_jk ); 

                    rvec_Scale( temp, CEhb3 / r_jk, dvec_jk );
//#if defined(GPU_KERNEL_ATOMIC)
                    atomic_rvecAdd( f[k], temp );
//#else
//                    rvec_Add( hbond_list.hbond_list.f_hb[pk], temp );
//#endif
                    rvec_iMultiply( temp, rel_jk, temp );
                    rvec_Add( ext_press_l, temp );
                }
            }
        }

        if ( hblist != NULL )
        {
            free( hblist );
        }
    }

#if defined(GPU_KERNEL_ATOMIC) || defined(GPU_STREAM_SINGLE_ACCUM)
    atomic_rvecAdd( f[j], f_j );
#else
    rvec_Add( f[j], f_j );
#endif
#if defined(GPU_ATOMIC_EV)
    atomicAdd( (double *) e_hb_g, (double) e_hb_ );
    atomic_rvecAdd( *ext_press_g, ext_press_l );
#else
    e_hb_g[j] = e_hb_;
    rvec_Copy( ext_press_g[j], ext_press_l );
#endif

#undef BL
}


#if !defined(GPU_KERNEL_ATOMIC)
/* Accumulate forces stored in the bond list
 * using a one thread per atom implementation */
GPU_GLOBAL void k_hydrogen_bonds_part2( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, rvec * const f,
        reax_list bond_list, int n )
{
    int j, pj;
#define BL (bond_list.bond_list_gpu)

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= n )
    {
        return;
    }

    if ( sbp[my_atoms[j].type].p_hbond == H_ATOM )
    {
        for ( pj = Start_Index(j, &bond_list); pj < End_Index(j, &bond_list); ++pj )
        {
            if ( sbp[my_atoms[BL.nbr[pj]].type].p_hbond == H_BONDING_ATOM )
            {
                atomic_rvecAdd( f[BL.nbr[pj]], BL.f_hb[pj] );
            }
        }
    }

#undef BL
}


/* Accumulate forces stored in the bond list
 * using a one warp threads per atom implementation */
GPU_GLOBAL void k_hydrogen_bonds_part2_opt( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, rvec * const f,
        reax_list bond_list, int n )
{
    int j, pj, start, end, thread_id, lane_id;
#define BL (bond_list.bond_list_gpu)

    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    j = thread_id / warpSize;

    if ( j >= n )
    {
        return;
    }

    if ( sbp[my_atoms[j].type].p_hbond == H_ATOM )
    {
        lane_id = thread_id % warpSize; 
        start = Start_Index( j, &bond_list );
        end = End_Index( j, &bond_list );
        pj = start + lane_id;

        while ( pj < end )
        {
            if ( sbp[my_atoms[BL.nbr[pj]].type].p_hbond == H_BONDING_ATOM )
            {
                atomic_rvecAdd( f[BL.nbr[pj]], BL.f_hb[pj] );
            }

            pj += warpSize;
        }
    }

#undef BL
}


///* Accumulate forces stored in the hbond list
// * using a one thread per atom implementation */
//GPU_GLOBAL void k_hydrogen_bonds_part3( reax_atom const * const my_atoms,
//        single_body_parameters const * const sbp, rvec * const f,
//        reax_list hbond_list, int n )
//{
//    int j, pj;
//    rvec f_hb;
//#define HBL (hbond_list.hbond_list)
//
//    j = blockIdx.x * blockDim.x + threadIdx.x;
//
//    if ( j >= n )
//    {
//        return;
//    }
//
//    if ( sbp[ my_atoms[j].type ].p_hbond == H_ATOM )
//    {
//        rvec_MakeZero( f_hb );
//
//        for ( pj = Start_Index(my_atoms[j].Hindex, &hbond_list);
//                pj < End_Index(my_atoms[j].Hindex, &hbond_list); ++pj )
//        {
//            rvec_Add( f_hb, HBL.f_hb[HBL.sym_index[pj]] );
//        }
//
//        rvec_Add( f[j], f_hb );
//    }
//
//#undef HBL
//}
//
//
///* Accumulate forces stored in the hbond list
// * using a one warp of threads per atom implementation */
//GPU_GLOBAL void k_hydrogen_bonds_part3_opt( reax_atom const * const my_atoms,
//        rvec * const f, reax_list hbond_list, int n )
//{
//    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
//    int j, pj, start, end;
//    /* thread-local variables */
//    int thread_id, warp_id, lane_id;
//    rvec f_hb;
//#define HBL (hbond_list.hbond_list)
//
//    thread_id = blockIdx.x * blockDim.x + threadIdx.x;
//    j = thread_id / warpSize;
//
//    if ( j >= n )
//    {
//        return;
//    }
//
//    warp_id = threadIdx.x / warpSize;
//    lane_id = thread_id % warpSize; 
//    start = Start_Index( my_atoms[j].Hindex, &hbond_list );
//    end = End_Index( my_atoms[j].Hindex, &hbond_list );
//    pj = start + lane_id;
//    rvec_MakeZero( f_hb );
//
//    while ( pj < end )
//    {
//        rvec_Add( f_hb, HBL.f_hb[HBL.sym_index[pj]] );
//
//        pj += warpSize;
//    }
//
//    f_hb[0] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_hb[0]);
//    f_hb[1] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_hb[1]);
//    f_hb[2] = hipcub::WarpReduce<double>(temp_storage[warp_id]).Sum(f_hb[2]);
//
//    /* first thread within a warp writes warp-level sums to global memory */
//    if ( lane_id == 0 )
//    {
//        rvec_Add( f[j], f_hb );
//    }
//
//#undef HBL
//}
#endif



void GPU_Compute_Hydrogen_Bonds( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list ** lists,
        output_controls const * const out_control )
{
//    int hbs, hnbrs_blocks;
#if !defined(GPU_ATOMIC_EV)
    int update_energy;
    real *spad;
    rvec *rvec_spad;
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_HBONDS_START], control->gpu_streams[2] );
#endif

#if defined(GPU_ATOMIC_EV)
    sHipMemsetAsync( &data->d_my_en[E_HB], 0, sizeof(real),
            control->gpu_streams[2], __FILE__, __LINE__ );
    if ( control->virial == 1 )
    {
        sHipMemsetAsync( &data->d_my_ext_press, 0, sizeof(rvec),
                control->gpu_streams[2], __FILE__, __LINE__ );
    }
#else
    sHipCheckMalloc( &workspace->d_workspace->scratch[2],
            &workspace->d_workspace->scratch_size[2],
            (sizeof(real) * 3 + sizeof(rvec)) * system->N + sizeof(rvec) * control->blocks_N,
            __FILE__, __LINE__ );
    spad = (real *) workspace->d_workspace->scratch[2];
    update_energy = IS_ENERGY_STEP( out_control, data );
#endif

    hipStreamWaitEvent( control->gpu_streams[2], control->gpu_stream_events[SE_BOND_ORDER_DONE], 0 );

    if ( control->virial == 0 )
    {
//        k_hydrogen_bonds_part1 <<< control->blocks_n, control->gpu_block_size, 0, control->gpu_streams[2] >>>
//                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_hbp,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//                  workspace->d_workspace->f,
//#else
//                  workspace->d_workspace->f_hb,
//#endif
//                  *(lists[FAR_NBRS]), *(lists[BONDS]), *(lists[HBONDS]),
//                  system->n, system->reax_param.num_atom_types,
//#if defined(GPU_ATOMIC_EV)
//                  &data->d_my_en[E_HB]
//#else
//                  spad
//#endif
//                );
        
        /* hydrogen bond kernel on the compact records (steps 56, 61); the
         * atom-array kernel below serves calls where the records were not
         * packed again since the last call */
        if ( d_vdw_pack != NULL && gpu_vdw_pack_gen != hb_pack_gen_seen )
        {
            /* the records were packed in this step (GPU_Init_Forces, stream 0) */
            hb_pack_gen_seen = gpu_vdw_pack_gen;
            hipStreamWaitEvent( control->gpu_streams[2], pack_ev, 0 );

        k_hydrogen_bonds_part1_pack2 <<< control->blocks_warp_n, control->gpu_block_size,
                                   sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                   control->gpu_streams[2] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_hbp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->f,
#else
                  workspace->d_workspace->f_hb,
#endif
                  *(lists[FAR_NBRS]), *(lists[BONDS]), *(lists[HBONDS]),
                  system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_HB]
#else
                  spad
#endif
                  , d_vdw_pack, MIN( control->nonb_cut, control->hbond_cut ), control->reaxff_smooth );
        }
        else
        {
        k_hydrogen_bonds_part1_opt <<< control->blocks_warp_n, control->gpu_block_size,
                                   sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                   control->gpu_streams[2] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_hbp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->f,
#else
                  workspace->d_workspace->f_hb,
#endif
                  *(lists[FAR_NBRS]), *(lists[BONDS]), *(lists[HBONDS]),
                  system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_HB]
#else
                  spad
#endif
                  , MIN( control->nonb_cut, control->hbond_cut ), control->reaxff_smooth
                );
        }
    }
    else if ( control->virial == 1 )
    {
        k_hydrogen_bonds_virial_part1 <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[2] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_hbp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
                  workspace->d_workspace->f,
#else
                  workspace->d_workspace->f_hb,
#endif
                  *(lists[FAR_NBRS]), *(lists[BONDS]), *(lists[HBONDS]),
                  system->n, system->reax_param.num_atom_types,
#if defined(GPU_ATOMIC_EV)
                  &data->d_my_en[E_HB], &data->d_my_ext_press
#else
                  spad, (rvec *) (&spad[system->n])
#endif
                );
    }
    hipCheckError( );

#if !defined(GPU_ATOMIC_EV)
    if ( update_energy == TRUE )
    {
        GPU_Reduction_Sum( spad, &data->d_my_en[E_HB], system->n, 2,
                control->gpu_streams[2] );
    }

    if ( control->virial == 1 )
    {
        rvec_spad = (rvec *) (&spad[system->n]);

        GPU_Reduction_Sum( rvec_spad, &data->d_my_ext_press, system->n, 2,
                control->gpu_streams[2] );
    }
#endif

#if !defined(GPU_KERNEL_ATOMIC)
//    k_hydrogen_bonds_part2 <<< control->blocks_n, control->gpu_block_size,
//                           0, control->gpu_streams[2] >>>
//        ( system->d_my_atoms, system->reax_param.d_sbp,
//#if defined(GPU_STREAM_SINGLE_ACCUM)
//          workspace->d_workspace->f,
//#else
//          workspace->d_workspace->f_hb,
//#endif
//          *(lists[BONDS]), system->n );
//    hipCheckError( );

    k_hydrogen_bonds_part2_opt <<< control->blocks_warp_n, control->gpu_block_size,
                           0, control->gpu_streams[2] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp,
#if defined(GPU_STREAM_SINGLE_ACCUM)
          workspace->d_workspace->f,
#else
          workspace->d_workspace->f_hb,
#endif
          *(lists[BONDS]), system->n );
    hipCheckError( );

////    k_hydrogen_bonds_part3 <<< control->blocks_n, control->gpu_block_size,
////                           0, control->gpu_streams[2] >>>
////        ( system->d_my_atoms, system->reax_param.d_sbp,
////#if defined(GPU_STREAM_SINGLE_ACCUM)
////          workspace->d_workspace->f,
////#else
////          workspace->d_workspace->f_hb,
////#endif
////          *(lists[HBONDS]), system->n );
////
//////    k_hydrogen_bonds_part3_opt <<< control->blocks_warp_n, control->gpu_block_size, 
//////                               sizeof(rvec) * (control->gpu_block_size / WARP_SIZE),
//////                               control->gpu_streams[2] >>>
//////        ( system->d_my_atoms,
//////#if defined(GPU_STREAM_SINGLE_ACCUM)
//////          workspace->d_workspace->f,
//////#else
//////          workspace->d_workspace->f_hb,
//////#endif
//////          *(lists[HBONDS]), system->n );
////    hipCheckError( );
#endif

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_HBONDS_STOP], control->gpu_streams[2] );
#endif
}
