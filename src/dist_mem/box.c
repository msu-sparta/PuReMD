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

#if (defined(HAVE_CONFIG_H) && !defined(__CONFIG_H_))
  #define __CONFIG_H_
  #include "../common/include/config.h"
#endif

  #include "box.h"
  
  #include "comm_tools.h"
  #include "io_tools.h"
  #include "system_props.h"
  #include "vector.h"


void Make_Consistent( simulation_box * const box )
{
    real one_vol;

    box->V =
        box->box[0][0] * (box->box[1][1] * box->box[2][2] -
                          box->box[2][1] * box->box[2][1]) +
        box->box[0][1] * (box->box[2][0] * box->box[1][2] -
                          box->box[1][0] * box->box[2][2]) +
        box->box[0][2] * (box->box[1][0] * box->box[2][1] -
                          box->box[2][0] * box->box[1][1]);

    one_vol = 1.0 / box->V;
    box->box_inv[0][0] = (box->box[1][1] * box->box[2][2] -
                          box->box[1][2] * box->box[2][1]) * one_vol;
    box->box_inv[0][1] = (box->box[0][2] * box->box[2][1] -
                          box->box[0][1] * box->box[2][2]) * one_vol;
    box->box_inv[0][2] = (box->box[0][1] * box->box[1][2] -
                          box->box[0][2] * box->box[1][1]) * one_vol;

    box->box_inv[1][0] = (box->box[1][2] * box->box[2][0] -
                          box->box[1][0] * box->box[2][2]) * one_vol;
    box->box_inv[1][1] = (box->box[0][0] * box->box[2][2] -
                          box->box[0][2] * box->box[2][0]) * one_vol;
    box->box_inv[1][2] = (box->box[0][2] * box->box[1][0] -
                          box->box[0][0] * box->box[1][2]) * one_vol;

    box->box_inv[2][0] = (box->box[1][0] * box->box[2][1] -
                          box->box[1][1] * box->box[2][0]) * one_vol;
    box->box_inv[2][1] = (box->box[0][1] * box->box[2][0] -
                          box->box[0][0] * box->box[2][1]) * one_vol;
    box->box_inv[2][2] = (box->box[0][0] * box->box[1][1] -
                          box->box[0][1] * box->box[1][0]) * one_vol;


    box->box_norms[0] = SQRT( SQR(box->box[0][0]) + SQR(box->box[0][1]) +
                              SQR(box->box[0][2]) );
    box->box_norms[1] = SQRT( SQR(box->box[1][0]) + SQR(box->box[1][1]) +
                              SQR(box->box[1][2]) );
    box->box_norms[2] = SQRT( SQR(box->box[2][0]) + SQR(box->box[2][1]) +
                              SQR(box->box[2][2]) );

    box->max[0] = box->min[0] + box->box_norms[0];
    box->max[1] = box->min[1] + box->box_norms[1];
    box->max[2] = box->min[2] + box->box_norms[2];


    box->trans[0][0] = box->box[0][0] / box->box_norms[0];
    box->trans[0][1] = box->box[1][0] / box->box_norms[0];
    box->trans[0][2] = box->box[2][0] / box->box_norms[0];

    box->trans[1][0] = box->box[0][1] / box->box_norms[1];
    box->trans[1][1] = box->box[1][1] / box->box_norms[1];
    box->trans[1][2] = box->box[2][1] / box->box_norms[1];

    box->trans[2][0] = box->box[0][2] / box->box_norms[2];
    box->trans[2][1] = box->box[1][2] / box->box_norms[2];
    box->trans[2][2] = box->box[2][2] / box->box_norms[2];


    one_vol = box->box_norms[0] * box->box_norms[1] * box->box_norms[2] * one_vol;
    box->trans_inv[0][0] = (box->trans[1][1] * box->trans[2][2] -
                            box->trans[1][2] * box->trans[2][1]) * one_vol;
    box->trans_inv[0][1] = (box->trans[0][2] * box->trans[2][1] -
                            box->trans[0][1] * box->trans[2][2]) * one_vol;
    box->trans_inv[0][2] = (box->trans[0][1] * box->trans[1][2] -
                            box->trans[0][2] * box->trans[1][1]) * one_vol;

    box->trans_inv[1][0] = (box->trans[1][2] * box->trans[2][0] -
                            box->trans[1][0] * box->trans[2][2]) * one_vol;
    box->trans_inv[1][1] = (box->trans[0][0] * box->trans[2][2] -
                            box->trans[0][2] * box->trans[2][0]) * one_vol;
    box->trans_inv[1][2] = (box->trans[0][2] * box->trans[1][0] -
                            box->trans[0][0] * box->trans[1][2]) * one_vol;

    box->trans_inv[2][0] = (box->trans[1][0] * box->trans[2][1] -
                            box->trans[1][1] * box->trans[2][0]) * one_vol;
    box->trans_inv[2][1] = (box->trans[0][1] * box->trans[2][0] -
                            box->trans[0][0] * box->trans[2][1]) * one_vol;
    box->trans_inv[2][2] = (box->trans[0][0] * box->trans[1][1] -
                            box->trans[0][1] * box->trans[1][0]) * one_vol;


    box->g[0][0] = box->box[0][0] * box->box[0][0] +
                   box->box[0][1] * box->box[0][1] +
                   box->box[0][2] * box->box[0][2];
    box->g[1][0] =
        box->g[0][1] = box->box[0][0] * box->box[1][0] +
                       box->box[0][1] * box->box[1][1] +
                       box->box[0][2] * box->box[1][2];
    box->g[2][0] =
        box->g[0][2] = box->box[0][0] * box->box[2][0] +
                       box->box[0][1] * box->box[2][1] +
                       box->box[0][2] * box->box[2][2];

    box->g[1][1] = box->box[1][0] * box->box[1][0] +
                   box->box[1][1] * box->box[1][1] +
                   box->box[1][2] * box->box[1][2];
    box->g[1][2] =
        box->g[2][1] = box->box[1][0] * box->box[2][0] +
                       box->box[1][1] * box->box[2][1] +
                       box->box[1][2] * box->box[2][2];

    box->g[2][2] = box->box[2][0] * box->box[2][0] +
                   box->box[2][1] * box->box[2][1] +
                   box->box[2][2] * box->box[2][2];
}


/* setup the entire simulation box */
void Setup_Big_Box( real a, real b, real c, real alpha, real beta, real gamma,
        simulation_box * const box )
{
    double c_alpha, c_beta, c_gamma, s_gamma, zi;

    if ( !isfinite(a) || !isfinite(b) || !isfinite(c)
            || !isfinite(alpha) || !isfinite(beta) || !isfinite(gamma) )
    {
        fprintf( stderr, "[ERROR] Invalid simulation box boundaries for big box (NaN or infinite). Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    c_alpha = COS(DEG2RAD(alpha));
    c_beta  = COS(DEG2RAD(beta));
    c_gamma = COS(DEG2RAD(gamma));
    s_gamma = SIN(DEG2RAD(gamma));
    zi = (c_alpha - c_beta * c_gamma) / s_gamma;

    rvec_MakeZero( box->min );

    box->box[0][0] = a;
    box->box[0][1] = 0.0;
    box->box[0][2] = 0.0;
    box->box[1][0] = b * c_gamma;
    box->box[1][1] = b * s_gamma;
    box->box[1][2] = 0.0;
    box->box[2][0] = c * c_beta;
    box->box[2][1] = c * zi;
    box->box[2][2] = c * SQRT(1.0 - SQR(c_beta) - SQR(zi));

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "[INFO] box = (%8.4f, %8.4f, %8.4f)\n",
            box->box[0][0], box->box[1][1], box->box[2][2] );
#endif

    Make_Consistent( box );
}


void Init_Box( rtensor box_tensor, simulation_box * const box )
{
    rvec_MakeZero( box->min );
    rtensor_Copy( box->box, box_tensor );
    Make_Consistent( box );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "box is %8.2f x %8.2f x %8.2f\n",
             box->box[0][0], box->box[1][1], box->box[2][2] );
#endif
}


/* setup my simulation box -- only the region that I own */
void Setup_My_Box( reax_system * const system, control_params * const control )
{
    int d;
    simulation_box * const big_box = &system->big_box;
    simulation_box * const my_box = &system->my_box;

    rtensor_MakeZero( my_box->box );

    for ( d = 0; d < 3; ++d )
    {
        my_box->min[d] = big_box->box_norms[d] * system->my_coords[d] /
            control->procs_by_dim[d];
        my_box->box[d][d] = big_box->box_norms[d] / control->procs_by_dim[d];
        //my_box->max[d] = big_box->box_norms[d] * (system->my_coords[d] + 1) /
        //control->procs_by_dim[d];
        //my_box->box_norms[d] = my_box->max[d] - my_box->min[d];
    }

    Make_Consistent( my_box );
}


/* setup my extended box -- my box together with the ghost regions */
void Setup_My_Ext_Box( reax_system * const system, control_params * const control )
{
    int d;
    ivec native_gcells, ghost_gcells;
    rvec gcell_len;
    boundary_cutoff * const bc = &system->bndry_cuts;
    simulation_box * const my_box = &system->my_box;
    simulation_box * const my_ext_box = &system->my_ext_box;
#if defined(DEBUG_FOCUS)
    simulation_box * const big_box = &system->big_box;
#endif

    rtensor_MakeZero( my_ext_box->box );

    for ( d = 0; d < 3; ++d )
    {
        /* estimate the number of native cells */
        native_gcells[d] = (int) (my_box->box_norms[d] / (control->vlist_cut / 2.0));
        if ( native_gcells[d] == 0 )
        {
            native_gcells[d] = 1;
        }

        gcell_len[d] = my_box->box_norms[d] / native_gcells[d];
        ghost_gcells[d] = (int) CEIL( bc->ghost_cutoff / gcell_len[d] );

        /* extend my box with the ghost regions */
        my_ext_box->min[d] = my_box->min[d] - ghost_gcells[d] * gcell_len[d];
        my_ext_box->box[d][d] = my_box->box_norms[d] + 2 * ghost_gcells[d] * gcell_len[d];
        //my_ext_box->max[d] = my_box->max[d] + ghost_gcells[d] * gcell_len[d];
        //my_ext_box->box_norms[d] = my_ext_box->max[d] - my_ext_box->min[d];
    }

    Make_Consistent( my_ext_box );
}


/******************** initialize parallel environment ***********************/

void Setup_Boundary_Cutoffs( reax_system * const system, control_params * const control )
{
    boundary_cutoff * const bc = &system->bndry_cuts;

    bc->ghost_nonb = control->nonb_cut;
    bc->ghost_hbond = control->hbond_cut;
    bc->ghost_bond = 2.0 * control->bond_cut;
    bc->ghost_cutoff = MAX( control->vlist_cut, bc->ghost_bond );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "ghost_nonb: %8.3f\n", bc->ghost_nonb );
    fprintf( stderr, "ghost_hbond: %8.3f\n", bc->ghost_hbond );
    fprintf( stderr, "ghost_bond: %8.3f\n", bc->ghost_bond );
    fprintf( stderr, "ghost_cutoff: %8.3f\n", bc->ghost_cutoff );
#endif
}


/* mgpu step 2d: per-axis atom histograms (fractional coordinates) filled by the
 * geometry readers before Setup_Environment */
#define GRID_HIST_BINS (8192)
static double *grid_hist = NULL;
static int grid_hist_n = 0;


void Grid_Hist_Reset( void )
{
    int i;

    if ( grid_hist == NULL )
    {
        grid_hist = (double *) malloc( sizeof(double) * 3 * GRID_HIST_BINS );
    }
    for ( i = 0; i < 3 * GRID_HIST_BINS; ++i )
    {
        grid_hist[i] = 0.0;
    }
    grid_hist_n = 0;
}


/* x: position already fitted into the periodic box */
void Grid_Hist_Add( simulation_box const * const box, rvec x )
{
    int d, b;
    real f;

    if ( grid_hist == NULL )
    {
        return;
    }
    for ( d = 0; d < 3; ++d )
    {
        f = (x[d] - box->min[d]) / box->box_norms[d];
        b = (int) (f * GRID_HIST_BINS);
        if ( b < 0 )
        {
            b = 0;
        }
        else if ( b >= GRID_HIST_BINS )
        {
            b = GRID_HIST_BINS - 1;
        }
        grid_hist[d * GRID_HIST_BINS + b] += 1.0;
    }
    ++grid_hist_n;
}


/* load of p equal slabs along d: returns p * (max slab fraction); *empty set if a slab
 * holds no atom */
static real Grid_Slab_Imbalance( int d, int p, int * const empty )
{
    int b, k, kb;
    real mx, cnt;

    if ( grid_hist == NULL || grid_hist_n == 0 || p <= 1 )
    {
        return 1.0;
    }
    mx = 0.0;
    for ( k = 0; k < p; ++k )
    {
        cnt = 0.0;
        for ( b = 0; b < GRID_HIST_BINS; ++b )
        {
            kb = (int) (((long) b * p) / GRID_HIST_BINS);
            if ( kb == k )
            {
                cnt += grid_hist[d * GRID_HIST_BINS + b];
            }
        }
        if ( cnt == 0.0 )
        {
            *empty = TRUE;
        }
        if ( cnt > mx )
        {
            mx = cnt;
        }
    }
    return p * mx / grid_hist_n;
}


/* The ghost atoms of a rank come from its nearest neighbors only; with one rank in a
 * dimension, they are the nearest periodic images of its own atoms. A local box that
 * is shorter than the nonbonded cutoff loses interactions without any warning. Stop
 * with a message instead, at the start and, in NPT, when the box has shrunk too far
 * (Update_Grid).
 *
 * Between this limit and the full range of the ghost atoms the forces are right, but
 * the lists hold no pairs beyond the length of the local box, so less of the buffer of
 * the lists is left (several ranks), or bonds longer than half of the box and hydrogen
 * bonds beyond the nonbonded cutoff would be missed (one rank): print a warning once.
 * At the start, Setup_Process_Grid does not accept such a box for several ranks. */
void Check_Local_Box( reax_system const * const system, control_params const * const control )
{
    static int warned = FALSE;
    int d, my_rank;
    real len, full;
    boundary_cutoff const * const bc = &system->bndry_cuts;

    MPI_Comm_rank( MPI_COMM_WORLD, &my_rank );

    for ( d = 0; d < 3; ++d )
    {
        len = system->big_box.box_norms[d] / control->procs_by_dim[d];
        full = control->procs_by_dim[d] > 1 ? bc->ghost_cutoff
            : MAX( bc->ghost_hbond, bc->ghost_bond );

        if ( len < bc->ghost_nonb )
        {
            if ( my_rank == MASTER_NODE )
            {
                fprintf( stderr, "[ERROR] the box is too small: with %d rank(s) along %c, the"
                        " local box is %.3f A long there, less than the nonbonded cutoff of"
                        " %.3f A. Use %s. Terminating...\n",
                        control->procs_by_dim[d], "xyz"[d], len, bc->ghost_nonb,
                        control->procs_by_dim[d] > 1 ? "fewer ranks in this direction"
                        : "a larger box" );
            }
            /* every rank has the same box and gets here: first the output of all of them */
            fflush( NULL );
            MPI_Barrier( MPI_COMM_WORLD );
            MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
        }
        else if ( len < full && warned == FALSE )
        {
            warned = TRUE;
            if ( my_rank == MASTER_NODE )
            {
                if ( control->procs_by_dim[d] > 1 )
                {
                    fprintf( stderr, "[WARNING] with %d ranks along %c, the local box is %.3f A"
                            " long there, less than the range of the ghost atoms (%.3f A).",
                            control->procs_by_dim[d], "xyz"[d], len, full );
                    if ( len < control->vlist_cut )
                    {
                        fprintf( stderr, " Only %.3f A of vlist_buffer have an effect now.",
                                len - bc->ghost_nonb );
                    }
                    fprintf( stderr, " The run stops below %.3f A. Consider fewer ranks in this"
                            " direction.\n", bc->ghost_nonb );
                }
                else
                {
                    fprintf( stderr, "[WARNING] the box is %.3f A long along %c, less than"
                            " hbond_cutoff or twice nbrhood_cutoff (%.3f A).\n",
                            len, "xyz"[d], full );
                }
            }
        }
    }
}


/* mgpu step 2c: choose or check the process grid (see Setup_Environment) */
static void Setup_Process_Grid( reax_system * const system, control_params * const control )
{
    int d, px, py, pz, auto_grid, ok, empty, pass;
    int best[3];
    real gc, cost, best_cost, len, imb, best_imb;
    int np, my_rank;

    MPI_Comm_rank( MPI_COMM_WORLD, &my_rank );
    MPI_Comm_size( MPI_COMM_WORLD, &np );
    control->nprocs = np;
    gc = system->bndry_cuts.ghost_cutoff;

    auto_grid = FALSE;
    if ( control->procs_by_dim[0] <= 0 || control->procs_by_dim[1] <= 0
            || control->procs_by_dim[2] <= 0
            || control->procs_by_dim[0] * control->procs_by_dim[1]
            * control->procs_by_dim[2] != np )
    {
        auto_grid = TRUE;
    }

    if ( auto_grid == TRUE )
    {
        best_cost = -1.0;
        best_imb = 1.0;
        best[0] = best[1] = best[2] = 0;

        /* pass 0: grids without an empty slab; pass 1 (only if none): any grid */
        for ( pass = 0; pass < 2 && best_cost < 0.0; ++pass )
        for ( px = 1; px <= np; ++px )
        {
            if ( np % px != 0 )
            {
                continue;
            }
            for ( py = 1; py <= np / px; ++py )
            {
                if ( (np / px) % py != 0 )
                {
                    continue;
                }
                pz = np / px / py;

                ok = TRUE;
                cost = 1.0;
                imb = 1.0;
                empty = FALSE;
                for ( d = 0; d < 3; ++d )
                {
                    int const pd = (d == 0) ? px : ((d == 1) ? py : pz);

                    len = system->big_box.box_norms[d] / pd;
                    if ( pd > 1 && len < gc )
                    {
                        ok = FALSE;
                    }
                    cost *= len + 2.0 * gc;
                    imb *= Grid_Slab_Imbalance( d, pd, &empty );
                }
                if ( pass == 0 && empty == TRUE )
                {
                    ok = FALSE;
                }
                cost *= imb;

                if ( ok == TRUE && (best_cost < 0.0 || cost < best_cost * (1.0 - 1.0e-12)) )
                {
                    best_cost = cost;
                    best_imb = imb;
                    best[0] = px;
                    best[1] = py;
                    best[2] = pz;
                }
            }
        }

        if ( best_cost < 0.0 )
        {
            if ( my_rank == MASTER_NODE )
            {
                fprintf( stderr, "[ERROR] no process grid for %d ranks keeps every local box"
                        " at least the ghost cutoff (%.3f A) for box %.3f x %.3f x %.3f A."
                        " Use fewer ranks. Terminating...\n", np, gc,
                        system->big_box.box_norms[0], system->big_box.box_norms[1],
                        system->big_box.box_norms[2] );
            }
            MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
        }

        if ( my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] proc_by_dim %d %d %d chosen automatically for %d ranks"
                    " (was %d %d %d; local box %.2f x %.2f x %.2f A, ghost cutoff %.2f A)\n",
                    best[0], best[1], best[2], np, control->procs_by_dim[0],
                    control->procs_by_dim[1], control->procs_by_dim[2],
                    system->big_box.box_norms[0] / best[0],
                    system->big_box.box_norms[1] / best[1],
                    system->big_box.box_norms[2] / best[2], gc );
            if ( grid_hist_n > 0 )
            {
                fprintf( stderr, "[INFO] grid chosen from %d atom positions: estimated load"
                        " imbalance %.3f%s\n", grid_hist_n, best_imb,
                        (pass > 1) ? " (every grid has an empty slab)" : "" );
            }
        }

        for ( d = 0; d < 3; ++d )
        {
            control->procs_by_dim[d] = best[d];
        }
    }
    else
    {
        for ( d = 0; d < 3; ++d )
        {
            len = system->big_box.box_norms[d] / control->procs_by_dim[d];
            if ( control->procs_by_dim[d] > 1 && len < gc )
            {
                if ( my_rank == MASTER_NODE )
                {
                    fprintf( stderr, "[ERROR] proc_by_dim %d %d %d: the local box along dimension %d"
                            " (%.3f A) is thinner than the ghost cutoff (%.3f A), which would need"
                            " ghost atoms from beyond the nearest neighbor rank. Use proc_by_dim 0 0 0"
                            " for an automatic grid. Terminating...\n",
                            control->procs_by_dim[0], control->procs_by_dim[1],
                            control->procs_by_dim[2], d, len, gc );
                }
                MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
            }
        }
    }
}


void Setup_Environment( reax_system * const system, control_params * const control,
        mpi_datatypes * const mpi_data )
{
    int ret;
    ivec periodic = {1, 1, 1};
#if defined(DEBUG_FOCUS)
    char temp[MAX_STR];
#endif

    /* mgpu step 2c: automatic process grid / domain-size check */
    Setup_Boundary_Cutoffs( system, control );
    Setup_Process_Grid( system, control );
    Check_Local_Box( system, control );

    /* initialize communicator - 3D mesh with wrap-arounds = 3D torus
     *
     * reorder = 0: every process keeps the rank it has in MPI_COMM_WORLD. The code
     * uses the two communicators side by side (sums over the ranks are collected on
     * rank 0 of MPI_COMM_WORLD, and the rank that prints and writes is rank 0 of the
     * process grid), which is right only if the ranks are the same in both. With
     * reorder = 1 the MPI library may number the grid differently, and then the
     * energies were printed by a rank that never received them. */
    ret = MPI_Cart_create( MPI_COMM_WORLD, 3, control->procs_by_dim, periodic, 0,
            &mpi_data->comm_mesh3D );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Comm_rank( mpi_data->comm_mesh3D, &system->my_rank );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Cart_coords( mpi_data->comm_mesh3D, system->my_rank, 3,
            system->my_coords );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    Setup_Boundary_Cutoffs( system, control );
    Setup_My_Box( system, control );
    Setup_My_Ext_Box( system, control );
    Setup_Comm( system, control, mpi_data );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "p%d coord: %d %d %d\n",
             system->my_rank, system->my_coords[0],
             system->my_coords[1], system->my_coords[2] );

    snprintf( temp, sizeof(temp), "p%d big_box", system->my_rank );
    temp[sizeof(temp) - 1] = '\0';
    Print_Box( &system->big_box, temp, stderr );

    snprintf( temp, sizeof(temp), "p%d my_box", system->my_rank );
    temp[sizeof(temp) - 1] = '\0';
    Print_Box( &system->my_box, temp, stderr );

    snprintf( temp, sizeof(temp), "p%d ext_box", system->my_rank );
    temp[sizeof(temp) - 1] = '\0';
    Print_Box( &system->my_ext_box, temp, stderr );

    fprintf( stderr, "p%d: parallel environment initialized\n",
            system->my_rank );
#endif
}


void Scale_Box( reax_system * const system, control_params * const control,
        simulation_data * const data, mpi_datatypes * const mpi_data )
{
    int i, d;
    real dt, lambda;
    rvec mu = {0.0, 0.0, 0.0};
    reax_atom *atom;

    dt = control->dt;

    /* pressure scaler */
    if ( control->ensemble == iNPT )
    {
        mu[0] = POW( 1.0 + (dt / control->Tau_P[0]) * (data->iso_bar.P - control->P[0]),
                1.0 / 3.0 );

        /* NaN (a target far above the pressure) also gives the lower limit */
        if ( !(mu[0] >= MIN_dV) )
        {
            mu[0] = MIN_dV;
        }
        else if ( mu[0] > MAX_dV )
        {
            mu[0] = MAX_dV;
        }

        mu[1] = mu[0];
        mu[2] = mu[1];
    }
    else if ( control->ensemble == sNPT )
    {
        for ( d = 0; d < 3; ++d )
        {
            mu[d] = POW( 1.0 + (dt / control->Tau_P[d]) * (data->tot_press[d] - control->P[d]),
                        1.0 / 3.0 );

            if ( !(mu[d] >= MIN_dV) )
            {
                mu[d] = MIN_dV;
            }
            else if ( mu[d] > MAX_dV )
            {
                mu[d] = MAX_dV;
            }
        }
    }

    /* temperature scaler */
    lambda = 1.0 + ((dt * 1.0e-12) / control->Tau_T)
        * (control->T / data->therm.T - 1.0);

    if ( lambda < MIN_dT )
    {
        lambda = MIN_dT;
    }

    lambda = SQRT( lambda );

    if ( lambda > MAX_dT )
    {
        lambda = MAX_dT;
    }

    /* Scale velocities and positions at t+dt */
    for ( i = 0; i < system->n; ++i )
    {
        atom = &system->my_atoms[i];

        rvec_Scale( atom->v, lambda, atom->v );

        atom->x[0] = mu[0] * atom->x[0];
        atom->x[1] = mu[1] * atom->x[1];
        atom->x[2] = mu[2] * atom->x[2];
    }

    /* update kinetic energy and temperature based on new positions and velocities */
    Compute_Kinetic_Energy( system, data, mpi_data->comm_mesh3D );

    /* update box & grid */
    system->big_box.box[0][0] *= mu[0];
    system->big_box.box[1][1] *= mu[1];
    system->big_box.box[2][2] *= mu[2];

    Make_Consistent( &system->big_box );
    Setup_My_Box( system, control );
    Setup_My_Ext_Box( system, control );
    Update_Comm( system );
}


real Metric_Product( rvec x1, rvec x2, simulation_box * const box )
{
    int i, j;
    real dist = 0.0, tmp;

    for ( i = 0; i < 3; i++ )
    {
        tmp = 0.0;
        for ( j = 0; j < 3; j++ )
        {
            tmp += box->g[i][j] * x2[j];
        }
        dist += x1[i] * tmp;
    }

    return dist;
}
