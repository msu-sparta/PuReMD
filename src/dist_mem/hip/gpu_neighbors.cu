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

#include "gpu_neighbors.h"

#include "gpu_list.h"
#include "gpu_utils.h"
#include "gpu_reduction.h"

#include "../index_utils.h"
#include "../tool_box.h"
#include "../vector.h"

#include <hipcub/util_ptx.hpp>
#include <hipcub/warp/warp_reduce.hpp>
#include <hipcub/warp/warp_scan.hpp>

#include <stdio.h>
#include <stdlib.h>


#define FULL_WARP_MASK FULL_LANE_MASK


GPU_DEVICE static inline real GPU_DistSqr_to_Special_Point( rvec cp, rvec x ) 
{
    int i;  
    real d_sqr = 0.0;

    for ( i = 0; i < 3; ++i )
    {
        if ( cp[i] > NEG_INF )
        {
            d_sqr += SQR( cp[i] - x[i] );
        }
    }

    return d_sqr;
}


/* Generate far neighbor lists in full format
 * by scanning the atoms list and applying cutoffs */
GPU_GLOBAL void k_generate_neighbor_lists_full( reax_atom const * const my_atoms, 
        simulation_box my_ext_box, grid g, reax_list far_nbr_list,
        int n, int N, int * const far_nbrs, int * const max_far_nbrs,
        int * const realloc, real cutoff2 )
{
    int i, j, k, l, m, itr, num_far, my_num_far, flag;
    real d, cutoff;
    ivec c, nbrs_x, rel_box, rel_box2;
    rvec x, dvec;

    l = blockIdx.x * blockDim.x  + threadIdx.x;

    if ( l >= N )
    {
        return;
    }

    rvec_Copy( x, my_atoms[l].x );
    num_far = Start_Index( l, &far_nbr_list );

    /* map this atom to its grid cell indices */
    if ( l < n )
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);   

            if ( c[i] >= g.native_end[i] )
            {
                c[i] = g.native_end[i] - 1;
            }
            else if ( c[i] < g.native_str[i] )
            {
                c[i] = g.native_str[i];
            }
        }
    }
    else
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);

            if ( c[i] < 0 )
            {
                c[i] = 0;
            }
            else if ( c[i] >= g.ncells[i] )
            {
                c[i] = g.ncells[i] - 1;
            }
        }
    }

    i = c[0];
    j = c[1];
    k = c[2];
    ivec_Copy( rel_box, g.rel_box[index_grid_3d(i, j, k, &g)] );
    cutoff = SQR( g.cutoff[index_grid_3d(i, j, k, &g)] );

    /* scan neighboring grid cells within cutoff */
    itr = 0;
    while ( g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)][0] >= 0 )
    { 
        ivec_Copy( nbrs_x, g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)] );

        /* if neighboring grid cell is within cutoff */
        if ( GPU_DistSqr_to_Special_Point(g.nbrs_cp[index_grid_nbrs(i, j, k, itr, &g)], x) <= cutoff )
        {
            ivec_Copy( rel_box2, g.rel_box[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)] );

            /* pick up another atom from the neighbor cell */
            for ( m = g.str[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)]; 
                    m < g.end[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)]; ++m )
            {
                /* prevent recounting same pairs within a gcell */
                if ( l != m )
                {
                    dvec[0] = my_atoms[m].x[0] - x[0];
                    dvec[1] = my_atoms[m].x[1] - x[1];
                    dvec[2] = my_atoms[m].x[2] - x[2];
                    d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );

                    /* further restrict ghost-ghost atom interactions
                     * to bond cut-off distance */
                    if ( l >= N && m >= N )
                    {
                        flag = (d <= cutoff2 ? TRUE : FALSE);
                    }
                    else
                    {
                        flag = TRUE;
                    }

                    if ( d <= cutoff && flag == TRUE )
                    { 
                        /* commit far neighbor to list */
                        far_nbr_list.far_nbr_list.nbr[num_far] = m;
                        if ( far_nbr_list.far_nbr_list.d != NULL )
                        {
                            far_nbr_list.far_nbr_list.d[num_far] = SQRT( d );
                            rvec_Copy( far_nbr_list.far_nbr_list.dvec[num_far], dvec );
                        }

                        ++num_far;
                    }
                }
            }
        }

        ++itr;
    }   

    Set_End_Index( l, num_far, &far_nbr_list );

    my_num_far = num_far - Start_Index( l, &far_nbr_list );

    /* reallocation check */
    if ( my_num_far > max_far_nbrs[l] )
    {
        *realloc = TRUE;
    }
}


/* Generate far neighbor lists in full format
 * by scanning the atoms list and applying cutoffs */
GPU_GLOBAL void k_generate_neighbor_lists_full_opt( reax_atom const * const my_atoms, 
        simulation_box my_ext_box, grid g, reax_list far_nbr_list,
        int n, int N, int * const far_nbrs, int * const max_far_nbrs,
        int * const realloc, real cutoff2 )
{
    extern __shared__ hipcub::WarpScan<int>::TempStorage temp1[];
    int i, j, k, l, m, itr, num_far, my_num_far, lane_id, itr2;
    int start, end, offset, flag;
    real d, cutoff;
    ivec c, nbrs_x, rel_box, rel_box2;
    rvec x, dvec;

    l = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( l >= N )
    {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 

    rvec_Copy( x, my_atoms[l].x );
    num_far = Start_Index( l, &far_nbr_list );

    /* map this atom to its grid cell indices */
    if ( l < n )
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);   

            if ( c[i] >= g.native_end[i] )
            {
                c[i] = g.native_end[i] - 1;
            }
            else if ( c[i] < g.native_str[i] )
            {
                c[i] = g.native_str[i];
            }
        }
    }
    else
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);

            if ( c[i] < 0 )
            {
                c[i] = 0;
            }
            else if ( c[i] >= g.ncells[i] )
            {
                c[i] = g.ncells[i] - 1;
            }
        }
    }

    i = c[0];
    j = c[1];
    k = c[2];
    ivec_Copy( rel_box, g.rel_box[index_grid_3d(i, j, k, &g)] );
    cutoff = SQR( g.cutoff[index_grid_3d(i, j, k, &g)] );

    /* scan neighboring grid cells within cutoff */
    itr = 0;
    while ( g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)][0] >= 0 )
    { 
        ivec_Copy( nbrs_x, g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)] );

        /* if neighboring grid cell is within cutoff */
        if ( GPU_DistSqr_to_Special_Point(g.nbrs_cp[index_grid_nbrs(i, j, k, itr, &g)], x) <= cutoff )
        {
            start = g.str[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)];
            end = g.end[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)];
            ivec_Copy( rel_box2, g.rel_box[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)] );

            /* pick up another atom from the neighbor cell */
            for ( itr2 = 0, m = start + lane_id;
                    itr2 < (end - start + warpSize - 1) / warpSize; ++itr2 )
            {
                /* prevent recounting same pairs within a gcell */
                if ( m < end && l != m )
                {
                    dvec[0] = my_atoms[m].x[0] - x[0];
                    dvec[1] = my_atoms[m].x[1] - x[1];
                    dvec[2] = my_atoms[m].x[2] - x[2];
                    d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );
                }

                /* further restrict ghost-ghost atom interactions
                 * to bond cut-off distance */
                if ( l >= N && m >= N )
                {
                    flag = (d <= cutoff2 ? TRUE : FALSE);
                }
                else
                {
                    flag = TRUE;
                }

                offset = (m < end && l != m && d <= cutoff && flag == TRUE) ? 1 : 0;
                flag = (offset == 1) ? TRUE : FALSE;
                hipcub::WarpScan<int>(temp1[threadIdx.x / warpSize]).ExclusiveSum(offset, offset);

                if ( flag == TRUE )
                { 
                    /* commit far neighbor to list */
                    far_nbr_list.far_nbr_list.nbr[num_far + offset] = m;
                    if ( far_nbr_list.far_nbr_list.d != NULL )
                    {
                        far_nbr_list.far_nbr_list.d[num_far + offset] = SQRT( d );
                        rvec_Copy( far_nbr_list.far_nbr_list.dvec[num_far + offset], dvec );
                    }
                }

                /* get num_far from thread in last lane */
                num_far = num_far + offset + (flag == TRUE ? 1 : 0);
                num_far = hipcub::ShuffleIndex<WARP_SIZE>( num_far, warpSize - 1, FULL_WARP_MASK );

                m += warpSize;
            }
        }

        ++itr;
    }   

    if ( lane_id == 0 )
    {
        Set_End_Index( l, num_far, &far_nbr_list );

        my_num_far = num_far - Start_Index( l, &far_nbr_list );

        /* reallocation check */
        if ( my_num_far > max_far_nbrs[l] )
        {
            *realloc = TRUE;
        }
    }
}


/* Estimate the number of entries in the far neighbors list in full format
 * using one thread per atom */
GPU_GLOBAL void k_estimate_neighbors_full( reax_atom const * const my_atoms, 
        simulation_box my_ext_box, grid g, int n, int N, int total_cap,
        int * const far_nbrs, int * const max_far_nbrs, real cutoff2 )
{
    int i, j, k, l, m, itr, num_far, flag;
    real d, cutoff;
    ivec c, nbrs_x;
    rvec dvec, x;

    l = blockIdx.x * blockDim.x  + threadIdx.x;

    if ( l >= total_cap )
    {
        return;
    }

    if ( l < N )
    {
        num_far = 0;
        rvec_Copy( x, my_atoms[l].x );

        /* get the coordinates of the atom and compute the grid cell
         * if atom is locally owned by processor AND not ghost atom */
        if ( l < n )
        {
            for ( i = 0; i < 3; i++ )
            {
                c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);   

                if ( c[i] >= g.native_end[i] )
                {
                    c[i] = g.native_end[i] - 1;
                }
                else if ( c[i] < g.native_str[i] )
                {
                    c[i] = g.native_str[i];
                }
            }
        }
        /* same as above, but for ghost atoms */
        else
        {
            for ( i = 0; i < 3; i++ )
            {
                c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);

                if ( c[i] < 0 )
                {
                    c[i] = 0;
                }
                else if ( c[i] >= g.ncells[i] )
                {
                    c[i] = g.ncells[i] - 1;
                }
            }
        }

        i = c[0];
        j = c[1];
        k = c[2];

        cutoff = SQR( g.cutoff[ index_grid_3d(i, j, k, &g) ] );

        itr = 0;
        while ( g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)][0] >= 0 )
        { 
            ivec_Copy( nbrs_x, g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)] );

            if ( GPU_DistSqr_to_Special_Point(g.nbrs_cp[index_grid_nbrs(i, j, k, itr, &g)], x) <= cutoff ) 
            {
                /* pick up another atom from the neighbor cell */
                for ( m = g.str[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)]; 
                        m < g.end[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)]; ++m )
                {
                    /* prevent recounting same pairs within a gcell */
                    if ( l != m )
                    {
                        dvec[0] = my_atoms[m].x[0] - x[0];
                        dvec[1] = my_atoms[m].x[1] - x[1];
                        dvec[2] = my_atoms[m].x[2] - x[2];
                        d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );

                        /* further restrict ghost-ghost atom interactions
                         * to bond cut-off distance */
                        if ( l >= N && m >= N )
                        {
                            flag = (d <= cutoff2 ? TRUE : FALSE);
                        }
                        else
                        {
                            flag = TRUE;
                        }

                        if ( d <= cutoff && flag == TRUE )
                        { 
                            num_far++;
                        }
                    }   
                }
            }
            ++itr;

        }   
    }
    else
    {
        /* used to trigger assignment of max_far_nbrs below */
        num_far = MIN_NBRS;
    }

    far_nbrs[l] = num_far;
    /* round up to the nearest multiple of WARP_SIZE to ensure that reads along
     * rows can be coalesced */
    max_far_nbrs[l] = max( ((int) CEIL( num_far * SAFE_ZONE )
                + warpSize - 1) / warpSize * warpSize, MIN_NBRS );
}


/* Estimate the number of entries in the far neighbors list in full format
 * using one warp of threads per atom */
GPU_GLOBAL void k_estimate_neighbors_full_opt( reax_atom const * const my_atoms, 
        simulation_box my_ext_box, grid g, int n, int N, int total_cap,
        int * const far_nbrs, int * const max_far_nbrs, real cutoff2 )
{
    extern __shared__ hipcub::WarpReduce<int>::TempStorage temp2[];
    int i, j, k, l, m, itr, num_far, lane_id, flag;
    real d, cutoff;
    ivec c, nbrs_x;
    rvec dvec, x;

    l = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( l >= total_cap )
    {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 

    if ( l < N )
    {
        num_far = 0;
        rvec_Copy( x, my_atoms[l].x );

        /* get the coordinates of the atom and compute the grid cell
         * if atom is locally owned by processor AND not ghost atom */
        if ( l < n )
        {
            for ( i = 0; i < 3; i++ )
            {
                c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);   

                if ( c[i] >= g.native_end[i] )
                {
                    c[i] = g.native_end[i] - 1;
                }
                else if ( c[i] < g.native_str[i] )
                {
                    c[i] = g.native_str[i];
                }
            }
        }
        /* same as above, but for ghost atoms */
        else
        {
            for ( i = 0; i < 3; i++ )
            {
                c[i] = (int) ((x[i] - my_ext_box.min[i]) * g.inv_len[i]);

                if ( c[i] < 0 )
                {
                    c[i] = 0;
                }
                else if ( c[i] >= g.ncells[i] )
                {
                    c[i] = g.ncells[i] - 1;
                }
            }
        }

        i = c[0];
        j = c[1];
        k = c[2];

        cutoff = SQR( g.cutoff[index_grid_3d(i, j, k, &g)] );

        itr = 0;
        while ( g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)][0] >= 0 )
        { 
            ivec_Copy( nbrs_x, g.nbrs_x[index_grid_nbrs(i, j, k, itr, &g)] );

            if ( GPU_DistSqr_to_Special_Point(g.nbrs_cp[index_grid_nbrs(i, j, k, itr, &g)], x) <= cutoff ) 
            {
                /* pick up another atom from the neighbor cell */
                for ( m = g.str[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)] + lane_id; 
                        m < g.end[index_grid_3d(nbrs_x[0], nbrs_x[1], nbrs_x[2], &g)]; m += warpSize )
                {
                    /* prevent recounting same pairs within a gcell */
                    if ( l != m )
                    {
                        dvec[0] = my_atoms[m].x[0] - x[0];
                        dvec[1] = my_atoms[m].x[1] - x[1];
                        dvec[2] = my_atoms[m].x[2] - x[2];
                        d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );

                        /* further restrict ghost-ghost atom interactions
                         * to bond cut-off distance */
                        if ( l >= N && m >= N )
                        {
                            flag = (d <= cutoff2 ? TRUE : FALSE);
                        }
                        else
                        {
                            flag = TRUE;
                        }

                        if ( d <= cutoff && flag == TRUE )
                        { 
                            num_far++;
                        }
                    }   
                }
            }

            ++itr;
        }

        num_far = hipcub::WarpReduce<int>(temp2[threadIdx.x / warpSize]).Sum(num_far);
    }
    else
    {
        /* used to trigger assignment of max_far_nbrs below */
        num_far = MIN_NBRS;
    }

    if ( lane_id == 0 )
    {
        far_nbrs[l] = num_far;
        /* round up to the nearest multiple of WARP_SIZE to ensure that reads along
         * rows can be coalesced */
        max_far_nbrs[l] = max( ((int) CEIL( num_far * SAFE_ZONE )
                    + warpSize - 1) / warpSize * warpSize, MIN_NBRS );
    }
}


/* Step 67: flattened cell scan.
 * The per-cell loop above gives each neighbor cell its own pass of the warp,
 * so on cells with fewer than 32 atoms most lanes idle, and the chain of
 * dependent loads (cell list, cell test, cell range, atoms) repeats per cell.
 * Here each lane first takes one of the next 32 neighbor cells of atom l
 * (cell test and atom range), a warp scan concatenates the ranges, and the
 * warp walks the concatenated range with all lanes busy. Entries are committed
 * in the same order as before (cell order, then atom order). */
GPU_DEVICE static inline void Flat_Atom_Cell( rvec x, simulation_box const * const my_ext_box,
        grid const * const g, int l, int n, ivec c )
{
    int i;

    if ( l < n )
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box->min[i]) * g->inv_len[i]);

            if ( c[i] >= g->native_end[i] )
            {
                c[i] = g->native_end[i] - 1;
            }
            else if ( c[i] < g->native_str[i] )
            {
                c[i] = g->native_str[i];
            }
        }
    }
    else
    {
        for ( i = 0; i < 3; ++i )
        {
            c[i] = (int) ((x[i] - my_ext_box->min[i]) * g->inv_len[i]);

            if ( c[i] < 0 )
            {
                c[i] = 0;
            }
            else if ( c[i] >= g->ncells[i] )
            {
                c[i] = g->ncells[i] - 1;
            }
        }
    }
}


/* one neighbor cell per lane: atom range of the cell if it passes the cell
 * cutoff test (count 0 otherwise); returns FALSE past the end of the cell list */
GPU_DEVICE static inline int Flat_Cell_Gather( grid const * const g, int base, int itr,
        rvec x, real cutoff, int * const cnt, int * const cstart, ivec rb2 )
{
    int gi, valid;
    ivec nbrs_x;

    *cnt = 0;
    *cstart = 0;
    rb2[0] = 0;
    rb2[1] = 0;
    rb2[2] = 0;
    valid = FALSE;

    if ( itr < g->max_nbrs )
    {
        ivec_Copy( nbrs_x, g->nbrs_x[base + itr] );

        if ( nbrs_x[0] >= 0 )
        {
            valid = TRUE;

            if ( GPU_DistSqr_to_Special_Point( g->nbrs_cp[base + itr], x ) <= cutoff )
            {
                gi = index_grid_3d( nbrs_x[0], nbrs_x[1], nbrs_x[2], g );
                *cstart = g->str[gi];
                *cnt = g->end[gi] - *cstart;
                ivec_Copy( rb2, g->rel_box[gi] );
            }
        }
    }

    return valid;
}


/* warp scan of the per-lane cell counts; cells after the first invalid lane
 * are dropped (the scalar loop stopped at the first unused cell entry);
 * returns the total and sets *done when the cell list ended in this chunk */
GPU_DEVICE static inline int Flat_Scan( int valid, int lane_id, int * const cnt,
        int * const excl, int * const done )
{
    int s, t, incl;
    lane_mask_t inv;

    inv = __ballot_sync( FULL_WARP_MASK, valid == FALSE );
    if ( inv != 0 )
    {
        if ( lane_id >= LANE_FFS( inv ) - 1 )
        {
            *cnt = 0;
        }
        *done = TRUE;
    }

    incl = *cnt;
    for ( s = 1; s < WARP_SIZE; s <<= 1 )
    {
        t = __shfl_up_sync( FULL_WARP_MASK, incl, s );
        if ( lane_id >= s )
        {
            incl += t;
        }
    }
    *excl = incl - *cnt;

    return __shfl_sync( FULL_WARP_MASK, incl, WARP_SIZE - 1 );
}


/* largest lane s with excl_s <= t (excl is nondecreasing over the lanes) */
GPU_DEVICE static inline int Flat_Owner_Lane( int excl, int t )
{
    int lo, step, e;

    lo = 0;
    for ( step = WARP_SIZE / 2; step > 0; step >>= 1 )
    {
        e = __shfl_sync( FULL_WARP_MASK, excl, lo + step );
        if ( e <= t )
        {
            lo += step;
        }
    }

    return lo;
}


GPU_GLOBAL void k_generate_neighbor_lists_full_flat( reax_atom const * const my_atoms,
        rvec const * const pos,
        simulation_box my_ext_box, grid g, reax_list far_nbr_list,
        int n, int N, int * const far_nbrs, int * const max_far_nbrs,
        int * const realloc, real cutoff2, int write_dist, real gg2, int * const gg_end )
{
    int l, m, num_far, my_num_far, lane_id, c0, base, flag, offset, done, scan;
    int cnt, cstart, valid, excl, total, t, t0, src, s_start, s_excl, gi;
    lane_mask_t mask;
    real d, cutoff;
    ivec c, rb2;
    rvec x, dvec;

    l = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( l >= N )
    {
        return;
    }

    lane_id = threadIdx.x % warpSize;

    if ( pos != NULL )

    {

        x[0] = pos[l][0];

        x[1] = pos[l][1];

        x[2] = pos[l][2];

    }

    else

    {

        rvec_Copy( x, my_atoms[l].x );

    }
    num_far = Start_Index( l, &far_nbr_list );

    Flat_Atom_Cell( x, &my_ext_box, &g, l, n, c );
    gi = index_grid_3d( c[0], c[1], c[2], &g );
    cutoff = SQR( g.cutoff[gi] );
    base = index_grid_nbrs( c[0], c[1], c[2], 0, &g );

    /* step 152 (PUREMD_GHOST_TRIM): gg2 > 0 limits the pairs of two ghost atoms to
     * that squared distance (GPU_Ghost_Pair_Cutoff). Compare mode (gg_end given): all
     * pairs are kept, a second scan appends the pairs beyond the limit to the row of a
     * ghost atom and gg_end marks where they start, so that a reader can tell them */
    const int nscan = (gg_end != NULL && l >= n) ? 2 : 1;

    for ( scan = 0; scan < nscan; ++scan )
    {
    done = FALSE;
    for ( c0 = 0; done == FALSE; c0 += WARP_SIZE )
    {
        valid = Flat_Cell_Gather( &g, base, c0 + lane_id, x, cutoff, &cnt, &cstart, rb2 );
        total = Flat_Scan( valid, lane_id, &cnt, &excl, &done );

        for ( t0 = 0; t0 < total; t0 += WARP_SIZE )
        {
            t = t0 + lane_id;
            src = Flat_Owner_Lane( excl, t );
            s_start = __shfl_sync( FULL_WARP_MASK, cstart, src );
            s_excl = __shfl_sync( FULL_WARP_MASK, excl, src );
            m = s_start + (t - s_excl);

            flag = FALSE;
            if ( t < total && m != l )
            {
                real const * const xm = (pos != NULL) ? pos[m] : my_atoms[m].x;

                dvec[0] = xm[0] - x[0];
                dvec[1] = xm[1] - x[1];
                dvec[2] = xm[2] - x[2];
                d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );

                /* the old restriction of the ghost-ghost pairs to the bond cutoff never
                 * applied (l and m are always below N), so every pair within the list
                 * cutoff was kept; with gg2 > 0 the pairs of two ghost atoms end at gg2 */
                const int in_gg = (l < n || m < n || gg2 < 0.0 || d <= gg2) ? 1 : 0;
                flag = (d <= cutoff && (l < N || m < N || d <= cutoff2)
                        && in_gg == 1 - scan) ? TRUE : FALSE;
            }

            mask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );

            if ( flag == TRUE )
            {
                offset = num_far + LANE_POPC( mask & LANE_LT_MASK( lane_id ) );
                far_nbr_list.far_nbr_list.nbr[offset] = m;
                if ( write_dist == TRUE )
                {
                    far_nbr_list.far_nbr_list.d[offset] = SQRT( d );
                    rvec_Copy( far_nbr_list.far_nbr_list.dvec[offset], dvec );
                }
            }

            num_far += LANE_POPC( mask );
        }
    }

    if ( scan == 0 && gg_end != NULL && lane_id == 0 )
    {
        gg_end[l] = num_far;
    }
    }

    if ( lane_id == 0 )
    {
        Set_End_Index( l, num_far, &far_nbr_list );

        my_num_far = num_far - Start_Index( l, &far_nbr_list );

        /* reallocation check */
        if ( my_num_far > max_far_nbrs[l] )
        {
            *realloc = TRUE;
        }
    }
}


GPU_GLOBAL void k_estimate_neighbors_full_flat( reax_atom const * const my_atoms,
        rvec const * const pos,
        simulation_box my_ext_box, grid g, int n, int N, int total_cap,
        int * const far_nbrs, int * const max_far_nbrs, real cutoff2, real gg2 )
{
    int l, m, num_far, lane_id, c0, base, flag, done;
    int cnt, cstart, valid, excl, total, t, t0, src, s_start, s_excl;
    real d, cutoff;
    ivec c, rb2;
    rvec x, dvec;

    l = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( l >= total_cap )
    {
        return;
    }

    lane_id = threadIdx.x % warpSize;

    if ( l < N )
    {
        num_far = 0;
        if ( pos != NULL )
        {
            x[0] = pos[l][0];
            x[1] = pos[l][1];
            x[2] = pos[l][2];
        }
        else
        {
            rvec_Copy( x, my_atoms[l].x );
        }

        Flat_Atom_Cell( x, &my_ext_box, &g, l, n, c );
        cutoff = SQR( g.cutoff[index_grid_3d( c[0], c[1], c[2], &g )] );
        base = index_grid_nbrs( c[0], c[1], c[2], 0, &g );

        done = FALSE;
        for ( c0 = 0; done == FALSE; c0 += WARP_SIZE )
        {
            valid = Flat_Cell_Gather( &g, base, c0 + lane_id, x, cutoff, &cnt, &cstart, rb2 );
            total = Flat_Scan( valid, lane_id, &cnt, &excl, &done );

            for ( t0 = 0; t0 < total; t0 += WARP_SIZE )
            {
                t = t0 + lane_id;
                src = Flat_Owner_Lane( excl, t );
                s_start = __shfl_sync( FULL_WARP_MASK, cstart, src );
                s_excl = __shfl_sync( FULL_WARP_MASK, excl, src );
                m = s_start + (t - s_excl);

                flag = FALSE;
                if ( t < total && m != l )
                {
                    real const * const xm = (pos != NULL) ? pos[m] : my_atoms[m].x;

                    dvec[0] = xm[0] - x[0];
                    dvec[1] = xm[1] - x[1];
                    dvec[2] = xm[2] - x[2];
                    d = SQR( norm3d( dvec[0], dvec[1], dvec[2] ) );

                    /* step 152: pairs of two ghost atoms up to gg2 only (gg2 > 0), as in
                     * k_generate_neighbor_lists_full_flat */
                    flag = (d <= cutoff && (l < N || m < N || d <= cutoff2)
                            && (l < n || m < n || gg2 < 0.0 || d <= gg2)) ? TRUE : FALSE;
                }

                num_far += LANE_POPC( __ballot_sync( FULL_WARP_MASK, flag == TRUE ) );
            }
        }
    }
    else
    {
        /* used to trigger assignment of max_far_nbrs below */
        num_far = MIN_NBRS;
    }

    if ( lane_id == 0 )
    {
        far_nbrs[l] = num_far;
        /* round up to the nearest multiple of WARP_SIZE to ensure that reads along
         * rows can be coalesced */
        max_far_nbrs[l] = max( ((int) CEIL( num_far * SAFE_ZONE )
                    + warpSize - 1) / warpSize * warpSize, MIN_NBRS );
    }
}


/* Step 68: the flattened kernels read positions from a compact array
 * (24 B per atom, contiguous along a cell) instead of the 200+ B atom records */
static rvec *d_nbr_pos = NULL;
static int nbr_pos_cap = 0;


GPU_GLOBAL void k_nbr_pack_pos( reax_atom const * const my_atoms, rvec * const pos, int N )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i < N )
    {
        pos[i][0] = my_atoms[i].x[0];
        pos[i][1] = my_atoms[i].x[1];
        pos[i][2] = my_atoms[i].x[2];
    }
}


static rvec const * Nbr_Pack_Positions( reax_system const * const system,
        control_params const * const control )
{
    if ( system->N <= 0 )
    {
        return NULL;
    }

    if ( system->N > nbr_pos_cap )
    {
        if ( d_nbr_pos != NULL )
        {
            sHipFree( d_nbr_pos, __FILE__, __LINE__ );
        }
        nbr_pos_cap = MAX( system->N, system->total_cap );
        sHipMalloc( (void **) &d_nbr_pos, sizeof(rvec) * nbr_pos_cap, __FILE__, __LINE__ );
    }

    k_nbr_pack_pos <<< (system->N + control->gpu_block_size - 1) / control->gpu_block_size,
                   control->gpu_block_size, 0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, d_nbr_pos, system->N );
    hipCheckError( );

    return d_nbr_pos;
}


/* v3.6.2: for the storage estimates (gpu_forces.cu), which compute the pair distances
 * from the positions when the far list stores none */
extern "C" rvec const * GPU_Nbr_Pack_Positions( reax_system const * const system,
        control_params const * const control )
{
    return Nbr_Pack_Positions( system, control );
}


extern "C" int GPU_Dist_OTF_Active( control_params const * const control );
/* step 152, PUREMD_GHOST_TRIM (gpu_forces.cu) */
int GPU_Ghost_Trim_Mode( control_params const * const control );
real GPU_Ghost_Pair_Cutoff( control_params const * const control );
extern int *gpu_far_gg_end;
static size_t far_gg_end_size = 0;

/* The far list distances (d, dvec) are read only by the bonded and nonbonded paths
 * that are off when distances are computed on the fly (dist_otf), where they would be
 * stale between rebuilds anyway. With dist_otf on, the list stores neither (v3.6.1:
 * dvec, v3.6.2: d; GPU_Set_Far_List_Storage), so there is nothing to write. */
static int Nbr_Write_Dist( control_params const * const control )
{
    return (GPU_Dist_OTF_Active( control ) == TRUE) ? FALSE : TRUE;
}


extern "C" int GPU_Generate_Neighbor_Lists( reax_system * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, reax_list ** const lists )
{
    int ret;
#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_NBRS_START], control->gpu_streams[0] );
#endif

    /* reset reallocation flag on device */
    /* careful: this wrapper around hipMemset(...) performs a byte-wide assignment
     * to the provided literal */
    sHipMemsetAsync( &workspace->d_workspace->realloc[RE_FAR_NBRS], FALSE, sizeof(int), 
            control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

//    k_generate_neighbor_lists_full <<< control->blocks_N, control->gpu_block_size,
//                                       0, control->gpu_streams[0] >>>
//        ( system->d_my_atoms, system->my_ext_box, system->d_my_grid,
//          *(lists[FAR_NBRS]), system->n, system->N,
//          system->d_far_nbrs, system->d_max_far_nbrs,
//          &workspace->d_workspace->realloc[RE_FAR_NBRS], SQR( control->bond_cut ) );
    /* flattened neighbor search kernel */
    {
        const int write_dist = Nbr_Write_Dist( control );
        rvec const * const pos = Nbr_Pack_Positions( system, control );
        /* step 152 (PUREMD_GHOST_TRIM): range of the ghost-ghost pairs; compare mode
         * keeps all pairs and marks the end of the pairs within the range */
        const real gg = GPU_Ghost_Pair_Cutoff( control );
        const int gg_cmp = (GPU_Ghost_Trim_Mode( control ) >= 2) ? TRUE : FALSE;

        if ( gg_cmp == TRUE ) {
            sHipCheckMalloc( (void **) &gpu_far_gg_end, &far_gg_end_size,
                    sizeof(int) * system->total_cap, __FILE__, __LINE__ );
        }

        k_generate_neighbor_lists_full_flat <<< control->blocks_warp_N, control->gpu_block_size,
                                            0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, pos, system->my_ext_box, system->d_my_grid,
              *(lists[FAR_NBRS]), system->n, system->N,
              system->d_far_nbrs, system->d_max_far_nbrs,
              &workspace->d_workspace->realloc[RE_FAR_NBRS], SQR( control->bond_cut ),
              write_dist, (gg > 0.0) ? SQR( gg ) : -1.0, (gg_cmp == TRUE) ? gpu_far_gg_end : NULL );
    }
    hipCheckError( );

    /* check reallocation flag on device */
    sHipMemcpyAsync( &workspace->realloc[RE_FAR_NBRS],
            &workspace->d_workspace->realloc[RE_FAR_NBRS], sizeof(int), 
            hipMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    hipStreamSynchronize( control->gpu_streams[0] );

    ret = (workspace->realloc[RE_FAR_NBRS] == FALSE) ? SUCCESS : FAILURE;

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_NBRS_STOP], control->gpu_streams[0] );
#endif

    return ret;
}


/* Estimate the number of far neighbors for each atoms 
 *
 * system: atomic system info */
void GPU_Estimate_Num_Neighbors( reax_system * const system,
        control_params const * const control, simulation_data * const data )
{
    int blocks;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;

    hipEventRecord( control->gpu_time_events[TE_NBRS_START], control->gpu_streams[0] );
#endif

//    blocks = system->total_cap / control->gpu_block_size
//        + (system->total_cap % control->gpu_block_size == 0 ? 0 : 1);
    blocks = system->total_cap * WARP_SIZE / control->gpu_block_size
        + (system->total_cap * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

//    k_estimate_neighbors_full <<< blocks, control->gpu_block_size, 0, control->gpu_streams[0] >>>
//        ( system->d_my_atoms, system->my_ext_box, system->d_my_grid,
//          system->n, system->N, system->total_cap,
//          system->d_far_nbrs, system->d_max_far_nbrs, SQR( control->bond_cut ) );
    {
        rvec const * const pos = Nbr_Pack_Positions( system, control );

        k_estimate_neighbors_full_flat <<< blocks, control->gpu_block_size,
                                       0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, pos, system->my_ext_box, system->d_my_grid,
              system->n, system->N, system->total_cap,
              system->d_far_nbrs, system->d_max_far_nbrs, SQR( control->bond_cut ),
              /* step 152: the trimmed list holds fewer ghost-ghost pairs; the compare
               * mode keeps all of them */
              (GPU_Ghost_Trim_Mode( control ) == 1) ? SQR( GPU_Ghost_Pair_Cutoff( control ) ) : -1.0 );
    }
    hipCheckError( );

    GPU_Reduction_Sum( system->d_max_far_nbrs, system->d_total_far_nbrs,
            system->total_cap, 0, control->gpu_streams[0] );
    sHipMemcpyAsync( &system->total_far_nbrs, system->d_total_far_nbrs, sizeof(int), 
            hipMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
    hipEventRecord( control->gpu_time_events[TE_NBRS_STOP], control->gpu_streams[0] );
#endif

    hipStreamSynchronize( control->gpu_streams[0] );

#if defined(LOG_PERFORMANCE)
    hipEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_NBRS_START],
            control->gpu_time_events[TE_NBRS_STOP] ); 
    data->timing.nbrs += (real) (time_elapsed / 1000.0);
#endif
}
