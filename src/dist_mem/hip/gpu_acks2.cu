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

/* ACKS2 charge model on GPUs (version 3.7).
 *
 * The linear system of ACKS2 has 2 N + 2 unknowns: the charges q, the potentials u of
 * the kinetic energy term, and two Lagrange multipliers, mu for the sum of the
 * potentials and lambda for the total charge (shared memory code, init_md.c and
 * forces.c):
 *
 *   [ H    I    0   1 ] [ q      ]   [ -chi        ]
 *   [ I    X    1   0 ] [ u      ] = [ q_net / N   ]
 *   [ 0    1^T  0   0 ] [ mu     ]   [ 0           ]
 *   [ 1^T  0    0   0 ] [ lambda ]   [ q_net       ]
 *
 * H is the charge matrix of QEq (built by the QEq kernels, rows of the native atoms,
 * columns of the native and ghost atoms). X holds the bond softness of the pairs
 * closer than the mean of the two ACKS2 bond softness radii (atom parameter b_s_acks2,
 * general parameter 35), and minus the sum of its row on its diagonal; it is built
 * here in rows of fixed width. q and u of an atom are the two entries of an rvec2, so
 * that the ghost entries of a vector are exchanged as those of the QEq solver vectors.
 * mu and lambda are kept on the host, with the same value on every rank: their columns
 * add a number to every row, and their rows are sums over all atoms, which the solver
 * takes from the sums it keeps of every basis vector.
 *
 * The solver is restarted GMRES with left preconditioning, as cm_solver_type 0 in the
 * shared memory code: classical Gram-Schmidt done twice, one reduction over the ranks
 * per pass; cm_solver_restart is the length of a cycle and cm_solver_max_iters limits
 * the cycles. BiCGStab (cm_solver_type 4) is the other choice, with the same
 * preconditioner and stopping test; cm_solver_max_iters then limits its iterations
 * (two products with the matrix each). Both stop when the norm of the preconditioned
 * residual is below cm_solver_q_err times the norm of the right-hand side.
 *
 * The Jacobi preconditioner (cm_solver_pre_comp_type 1) divides the charge rows by
 * H_ii and the potential rows by X_ii - 1 / H_ii, the diagonal of the Schur complement
 * X - H^{-1} with H^{-1} replaced by its diagonal; the rows of the multipliers are
 * left as they are. Negative and never zero, the divisor of the potential rows turns
 * them around, so that the eigenvalues of the preconditioned matrix lie on one side of
 * zero: water needs about 12 times fewer iterations than with the charge rows scaled
 * only. */

#include "gpu_acks2.h"

#include "gpu_list.h"
#include "gpu_spar_lin_alg.h"
#include "gpu_utils.h"

#include "../comm_tools.h"
#include "../tool_box.h"

#include <hipcub/block/block_reduce.hpp>
#include <hipcub/warp/warp_reduce.hpp>

#include <math.h>
#include <stdlib.h>


/* single rank: ghost atom -> native source atom (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;

/* threads per block of the reduction kernels */
#define ACKS2_RBS (256)
/* blocks of the reduction kernels at most */
#define ACKS2_RMAXB (240)
/* GMRES cycle length at most */
#define ACKS2_KMAX (400)
/* BiCGStab restarts after a breakdown at most */
#define ACKS2_BICG_RESTARTS (10)

/* X block: rows of the native atoms with x_cap entries each */
static int x_cap = 0;
static int x_rows = 0;
static int *d_xj = NULL;
static int *d_xjp = NULL;
static real *d_xv = NULL;
static int *d_xcnt = NULL;
static real *d_xdiag = NULL;
static int *d_xmax = NULL;
static int *h_xmax = NULL;
static size_t xj_size = 0, xjp_size = 0, xv_size = 0, xcnt_size = 0, xdiag_size = 0;
/* the far neighbor list of the last build, for a second build after an overflow */
static reax_list x_far;
static int x_far_ok = FALSE;

/* solver storage */
static rvec2 *d_V = NULL, *d_w = NULL, *d_x = NULL;
static size_t V_size = 0, w_size = 0, x_size = 0;
static real *d_part = NULL, *d_out = NULL, *d_coef = NULL;
static size_t part_size = 0, out_size = 0, coef_size = 0;
static real *h_out = NULL, *h_coef = NULL;
static int h_cap = 0;

/* mu and lambda of the last four solutions */
static real hist_mu[4] = { 0.0, 0.0, 0.0, 0.0 };
static real hist_lam[4] = { 0.0, 0.0, 0.0, 0.0 };


/* X entries of the row of native atom i (one warp per row) */
GPU_GLOBAL void k_acks2_build_x( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real l34, reax_list far_nbr_list,
        int n, int const * const ghost_src, int cap,
        int * const xj, int * const xjp, real * const xv, int * const xcnt,
        real * const xdiag, int * const xmax )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int j, pj, base, cnt, keep, pos;
    lane_mask_t mask;
    real dx, dy, dz, r, xcut, d, bs, sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    const int start_i = Start_Index( i, &far_nbr_list );
    const int end_i = End_Index( i, &far_nbr_list );
    const real xi = my_atoms[i].x[0];
    const real yi = my_atoms[i].x[1];
    const real zi = my_atoms[i].x[2];
    const real bsi = sbp[ my_atoms[i].type ].b_s_acks2;
    const size_t row = (size_t) i * cap;

    cnt = 0;
    sum = 0.0;

    for ( base = start_i; base < end_i; base += WARP_SIZE )
    {
        pj = base + lane;
        keep = 0;
        j = 0;
        bs = 0.0;

        if ( pj < end_i )
        {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            dx = my_atoms[j].x[0] - xi;
            dy = my_atoms[j].x[1] - yi;
            dz = my_atoms[j].x[2] - zi;
            r = SQRT( dx * dx + dy * dy + dz * dz );
            xcut = 0.5 * (bsi + sbp[ my_atoms[j].type ].b_s_acks2);

            if ( r < xcut )
            {
                d = r / xcut;
                bs = l34 * CUBE( d ) * SIXTH( 1.0 - d );
                keep = (bs > 0.0) ? 1 : 0;
            }
        }

        mask = __ballot_sync( FULL_LANE_MASK, keep );

        if ( keep )
        {
            pos = cnt + LANE_POPC( mask & LANE_LT_MASK( lane ) );

            if ( pos < cap )
            {
                xjp[row + pos] = j;
                xj[row + pos] = (ghost_src != NULL && j >= n) ? ghost_src[j] : j;
                xv[row + pos] = bs;
            }

            sum += bs;
        }

        cnt += LANE_POPC( mask );
    }

    sum = hipcub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        xcnt[i] = MIN( cnt, cap );
        xdiag[i] = -sum;
        atomicMax( xmax, cnt );
    }
}


/* w = M^-1 A v (resid == 0) or w = M^-1 (b - A v) (resid == 1) for the rows of the
 * native atoms; v_mu and v_lam are the multiplier entries of v (one warp per row) */
GPU_GLOBAL void k_acks2_matvec( int const * const h_start, int const * const h_end,
        int const * const h_j, real const * const h_val,
        int const * const xj, real const * const xv, int const * const xcnt,
        real const * const xdiag, int cap,
        reax_atom const * const my_atoms, single_body_parameters const * const sbp,
        rvec2 const * const v, real v_mu, real v_lam, int resid, real b_u, int jacobi,
        rvec2 * const w, int n )
{
    extern __shared__ hipcub::WarpReduce<double>::TempStorage temp_storage[];
    int pj, k, type_i;
    real sq, su, aq, au;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    sq = 0.0;
    for ( pj = h_start[i] + lane; pj < h_end[i]; pj += WARP_SIZE )
    {
        sq += h_val[pj] * v[ h_j[pj] ][0];
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];
    su = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        su += xv[row + k] * v[ xj[row + k] ][1];
    }

    sq = hipcub::WarpReduce<double>(temp_storage[wb]).Sum( sq );
    su = hipcub::WarpReduce<double>(temp_storage[wb]).Sum( su );

    if ( lane == 0 )
    {
        type_i = my_atoms[i].type;
        aq = sq + v[i][1] + v_lam;
        au = v[i][0] + xdiag[i] * v[i][1] + su + v_mu;

        if ( resid == 1 )
        {
            aq = -sbp[type_i].chi - aq;
            au = b_u - au;
        }

        if ( jacobi == 1 )
        {
            /* 1 / H_ii and 1 / (X_ii - 1 / H_ii), as in the shared memory code */
            w[i][0] = aq / sbp[type_i].eta;
            w[i][1] = au / (xdiag[i] - 1.0 / sbp[type_i].eta);
        }
        else
        {
            w[i][0] = aq;
            w[i][1] = au;
        }
    }
}


/* w = b (right-hand side of the native rows) */
GPU_GLOBAL void k_acks2_rhs( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real b_u, rvec2 * const w, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    w[i][0] = -sbp[ my_atoms[i].type ].chi;
    w[i][1] = b_u;
}


/* partial sums over the native rows, one row of part for each sum y:
 * y < nv: <V_y, w>; y = nv: sum of the charge entries of w; y = nv + 1: sum of the
 * potential entries of w; y = nv + 2: <w, w> */
GPU_GLOBAL void k_acks2_sums( rvec2 const * const V, size_t ldv, int nv,
        rvec2 const * const w, int n, real * const part )
{
    typedef hipcub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int i;
    real acc;
    const int y = blockIdx.y;

    acc = 0.0;

    if ( y < nv )
    {
        rvec2 const * const v = &V[(size_t) y * ldv];

        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += v[i][0] * w[i][0] + v[i][1] * w[i][1];
        }
    }
    else if ( y == nv )
    {
        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += w[i][0];
        }
    }
    else if ( y == nv + 1 )
    {
        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += w[i][1];
        }
    }
    else
    {
        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += w[i][0] * w[i][0] + w[i][1] * w[i][1];
        }
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}


/* out[y] = sum of the nb partial sums of row y (one block per row, fixed order) */
GPU_GLOBAL void k_acks2_sums_final( real const * const part, int nb, real * const out )
{
    typedef hipcub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int k;
    real acc;
    const int y = blockIdx.x;

    acc = 0.0;
    for ( k = threadIdx.x; k < nb; k += blockDim.x )
    {
        acc += part[(size_t) y * nb + k];
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        out[y] = acc;
    }
}


/* w += alpha * sum_k c[k] V_k */
GPU_GLOBAL void k_acks2_combine( rvec2 * const w, rvec2 const * const V, size_t ldv,
        real const * const c, int nv, real alpha, int n )
{
    int k;
    real s0, s1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    s0 = 0.0;
    s1 = 0.0;
    for ( k = 0; k < nv; ++k )
    {
        s0 += c[k] * V[(size_t) k * ldv + i][0];
        s1 += c[k] * V[(size_t) k * ldv + i][1];
    }

    w[i][0] += alpha * s0;
    w[i][1] += alpha * s1;
}


/* dst = alpha * src */
GPU_GLOBAL void k_acks2_scale( rvec2 * const dst, rvec2 const * const src, real alpha, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    dst[i][0] = alpha * src[i][0];
    dst[i][1] = alpha * src[i][1];
}


/* dst = a A + b B + c C (dst may be one of A, B, C) */
GPU_GLOBAL void k_acks2_lin3( rvec2 * const dst, real a, rvec2 const * const A,
        real b, rvec2 const * const B, real c, rvec2 const * const C, int n )
{
    real d0, d1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    d0 = a * A[i][0] + b * B[i][0] + c * C[i][0];
    d1 = a * A[i][1] + b * B[i][1] + c * C[i][1];
    dst[i][0] = d0;
    dst[i][1] = d1;
}


GPU_DEVICE static inline real acks2_extrap( real const * const h, int order )
{
    real r;

    if ( order == 0 )
    {
        r = h[0];
    }
    else if ( order == 1 )
    {
        r = 2.0 * h[0] - h[1];
    }
    else if ( order == 2 )
    {
        r = h[2] + 3.0 * (h[0] - h[1]);
    }
    else if ( order == 3 )
    {
        r = 4.0 * (h[0] + h[2]) - (6.0 * h[1] + h[3]);
    }
    else
    {
        r = 0.0;
    }

    return r;
}


/* initial guess of the native rows from the last solutions (charges in s, potentials
 * in t of the atom records) */
GPU_GLOBAL void k_acks2_guess( reax_atom const * const my_atoms, int order,
        rvec2 * const x, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = acks2_extrap( my_atoms[i].s, order );
    x[i][1] = acks2_extrap( my_atoms[i].t, order );
}


/* charges and potentials of the native atoms, and the history of the solutions */
GPU_GLOBAL void k_acks2_store( reax_atom * const my_atoms, rvec2 const * const x, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    my_atoms[i].q = x[i][0];

    my_atoms[i].s[3] = my_atoms[i].s[2];
    my_atoms[i].s[2] = my_atoms[i].s[1];
    my_atoms[i].s[1] = my_atoms[i].s[0];
    my_atoms[i].s[0] = x[i][0];

    my_atoms[i].t[3] = my_atoms[i].t[2];
    my_atoms[i].t[2] = my_atoms[i].t[1];
    my_atoms[i].t[1] = my_atoms[i].t[0];
    my_atoms[i].t[0] = x[i][1];
}


/* charge and potential of the ghost atoms from the exchanged solution */
GPU_GLOBAL void k_acks2_ghosts( reax_atom * const my_atoms, rvec2 const * const x,
        int n, int N )
{
    const int i = n + blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    my_atoms[i].q = x[i][0];
    my_atoms[i].t[0] = x[i][1];
}


/* single rank: charge and potential of the ghost atoms from their native source */
GPU_GLOBAL void k_acks2_ghosts_self( reax_atom * const my_atoms,
        int const * const ghost_src, int n, int N )
{
    const int i = n + blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    my_atoms[i].q = my_atoms[ ghost_src[i] ].q;
    my_atoms[i].t[0] = my_atoms[ ghost_src[i] ].t[0];
}


/* Energy and forces of the kinetic energy term of ACKS2, -1/2 b_s(r) (u_i - u_j)^2 for
 * every pair once (orig_id of i below that of j), as Coulomb_Energy_ACKS2 of the shared
 * memory code. f holds the gradient of the energy (as in the Coulomb kernels); the
 * partner's part is added to its entry (ghost entries are folded back to their owners
 * with the other forces). f_soa > 0: f holds the components as
 * three arrays of stride f_soa (layout of the nonbonded accumulator, gpu_nonbonded.cu).
 * One thread per native atom (the rows hold a few entries). */
GPU_GLOBAL void k_acks2_forces( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real l34,
        int const * const xjp, int const * const xcnt, int cap,
        rvec * const f, int f_soa, real * const e_ele, int upd, int n )
{
    int k, j;
    real dx, dy, dz, r, xcut, d, bs, dbs, du, e, ce;
    rvec f_i;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];
    const int orig_i = my_atoms[i].orig_id;
    const real bsi = sbp[ my_atoms[i].type ].b_s_acks2;
    const real ui = my_atoms[i].t[0];
    real * const fs = (real *) f;

    e = 0.0;
    f_i[0] = 0.0;
    f_i[1] = 0.0;
    f_i[2] = 0.0;

    for ( k = 0; k < cnt; ++k )
    {
        j = xjp[row + k];

        if ( orig_i >= my_atoms[j].orig_id )
        {
            continue;
        }

        dx = my_atoms[i].x[0] - my_atoms[j].x[0];
        dy = my_atoms[i].x[1] - my_atoms[j].x[1];
        dz = my_atoms[i].x[2] - my_atoms[j].x[2];
        r = SQRT( dx * dx + dy * dy + dz * dz );
        xcut = 0.5 * (bsi + sbp[ my_atoms[j].type ].b_s_acks2);
        d = r / xcut;
        bs = l34 * CUBE( d ) * SIXTH( 1.0 - d );
        dbs = l34 * 3.0 / xcut * SQR( d ) * FIFTH( 1.0 - d ) * (1.0 - 3.0 * d);
        du = ui - my_atoms[j].t[0];

        e += -0.5 * KCALpMOL_to_EV * bs * SQR( du );
        /* dE/dr / r */
        ce = -0.5 * KCALpMOL_to_EV * dbs * SQR( du ) / r;

        /* f holds the gradient dE/dx, as in the Coulomb kernels (the integrator
         * moves against it): dE/dx_i = dE/dr (x_i - x_j) / r = -dE/dx_j */
        f_i[0] += ce * dx;
        f_i[1] += ce * dy;
        f_i[2] += ce * dz;

        if ( f_soa > 0 )
        {
            atomicAdd( &fs[j], -ce * dx );
            atomicAdd( &fs[f_soa + j], -ce * dy );
            atomicAdd( &fs[2 * f_soa + j], -ce * dz );
        }
        else
        {
            atomicAdd( &f[j][0], -ce * dx );
            atomicAdd( &f[j][1], -ce * dy );
            atomicAdd( &f[j][2], -ce * dz );
        }
    }

    if ( cnt > 0 )
    {
        if ( f_soa > 0 )
        {
            atomicAdd( &fs[i], f_i[0] );
            atomicAdd( &fs[f_soa + i], f_i[1] );
            atomicAdd( &fs[2 * f_soa + i], f_i[2] );
        }
        else
        {
            atomicAdd( &f[i][0], f_i[0] );
            atomicAdd( &f[i][1], f_i[1] );
            atomicAdd( &f[i][2], f_i[2] );
        }
    }

    if ( upd )
    {
#if defined(GPU_ATOMIC_EV)
        atomicAdd( (double *) e_ele, (double) e );
#else
        e_ele[i] += e;
#endif
    }
}


/* the ghost entries of an rvec2 vector from their owners; on one rank with the
 * columns of the matrices pointing at native atoms nothing is to be done */
static void ACKS2_Dist( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, rvec2 * const v, hipStream_t s )
{
    if ( gpu_ghost_src_ok == TRUE || system->N <= system->n )
    {
        return;
    }

    GPU_Dist_Rvec2( system, control, workspace, mpi_data, v, s );
}


static void ACKS2_Launch_Build_X( reax_system const * const system,
        control_params const * const control, hipStream_t s )
{
    int blocks;
    const size_t rows = (size_t) MAX( system->n, 1 );

    if ( x_cap <= 0 )
    {
        x_cap = 32;
    }

    sHipCheckMalloc( (void **) &d_xj, &xj_size, sizeof(int) * rows * x_cap,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_xjp, &xjp_size, sizeof(int) * rows * x_cap,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_xv, &xv_size, sizeof(real) * rows * x_cap,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_xcnt, &xcnt_size, sizeof(int) * rows,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_xdiag, &xdiag_size, sizeof(real) * rows,
            __FILE__, __LINE__ );
    if ( d_xmax == NULL )
    {
        sHipMalloc( (void **) &d_xmax, sizeof(int), __FILE__, __LINE__ );
        hipHostMalloc( (void **) &h_xmax, sizeof(int), hipHostMallocNumaUser | hipHostMallocPortable );
        hipCheckError( );
    }

    sHipMemsetAsync( d_xmax, 0, sizeof(int), s, __FILE__, __LINE__ );

    if ( system->n > 0 )
    {
        blocks = (system->n * WARP_SIZE + control->gpu_block_size - 1) / control->gpu_block_size;

        k_acks2_build_x <<< blocks, control->gpu_block_size,
                        sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.gp.l[34],
              x_far, system->n, (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src : NULL, x_cap,
              d_xj, d_xjp, d_xv, d_xcnt, d_xdiag, d_xmax );
        hipCheckError( );
    }

    sHipMemcpyAsync( h_xmax, d_xmax, sizeof(int), hipMemcpyDeviceToHost, s,
            __FILE__, __LINE__ );

    x_rows = system->n;
}


/* X block for this step, after the charge matrix on the same stream; the largest row
 * is checked by GPU_ACKS2_Check_X once the stream is done */
void GPU_ACKS2_Build_X( reax_system const * const system,
        control_params const * const control, reax_list const * const far_nbr_list,
        hipStream_t s )
{
    x_far = *far_nbr_list;
    x_far_ok = TRUE;

    ACKS2_Launch_Build_X( system, control, s );
}


/* after the stream of GPU_ACKS2_Build_X is done: rows that did not fit are built again
 * with room for the largest row and a margin */
void GPU_ACKS2_Check_X( reax_system const * const system,
        control_params const * const control, hipStream_t s )
{
    if ( x_far_ok == FALSE || h_xmax == NULL )
    {
        return;
    }

    while ( *h_xmax > x_cap )
    {
        x_cap = (int) (1.25 * (*h_xmax)) + 8;

        ACKS2_Launch_Build_X( system, control, s );
        hipStreamSynchronize( s );
        hipCheckError( );
    }
}


/* sums over the native rows of w (and of <V_k, w> for k < nv), over all ranks;
 * on return h_out holds nv + 3 numbers */
static void ACKS2_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        rvec2 const * const V, size_t ldv, int nv, rvec2 const * const w, hipStream_t s )
{
    int nb, ret;
    dim3 grid;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    nb = (system->n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = nv + 3;
    grid.z = 1;

    k_acks2_sums <<< grid, ACKS2_RBS, 0, s >>>
        ( V, ldv, nv, w, system->n, d_part );
    hipCheckError( );

    k_acks2_sums_final <<< nv + 3, ACKS2_RBS, 0, s >>>
        ( d_part, nb, d_out );
    hipCheckError( );

    sHipMemcpyAsync( h_out, d_out, sizeof(real) * (nv + 3), hipMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    hipStreamSynchronize( s );
    hipCheckError( );

    if ( control->nprocs > 1 )
    {
#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, h_out, nv + 3, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }
}


/* w += alpha * sum_k c[k] V_k over the native rows (c from h_coef) */
static void ACKS2_Combine( reax_system const * const system,
        control_params const * const control, rvec2 * const w,
        rvec2 const * const V, size_t ldv, int nv, real alpha, hipStream_t s )
{
    if ( system->n <= 0 || nv <= 0 )
    {
        return;
    }

    sHipMemcpyAsync( d_coef, h_coef, sizeof(real) * nv, hipMemcpyHostToDevice,
            s, __FILE__, __LINE__ );

    k_acks2_combine <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( w, V, ldv, d_coef, nv, alpha, system->n );
    hipCheckError( );
}


static void ACKS2_Matvec( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        rvec2 const * const v, real v_mu, real v_lam, int resid, real b_u, int jacobi,
        rvec2 * const w, hipStream_t s )
{
    sparse_matrix const * const H = &workspace->d_workspace->H;

    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2_matvec <<< control->blocks_warp_n, control->gpu_block_size,
                   sizeof(hipcub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
        ( H->start, H->end, H->j, H->val, d_xj, d_xv, d_xcnt, d_xdiag, x_cap,
          system->d_my_atoms, system->reax_param.d_sbp, v, v_mu, v_lam, resid, b_u, jacobi,
          w, system->n );
    hipCheckError( );
}


/* solver storage: nv vectors of ldv entries in d_V, one more in d_w, and room for
 * nsum sums */
static void ACKS2_Alloc( size_t ldv, int nv, int nsum )
{
    sHipCheckMalloc( (void **) &d_V, &V_size, sizeof(rvec2) * ldv * nv,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_w, &w_size, sizeof(rvec2) * ldv,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_part, &part_size, sizeof(real) * ACKS2_RMAXB * nsum,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_out, &out_size, sizeof(real) * nsum,
            __FILE__, __LINE__ );
    sHipCheckMalloc( (void **) &d_coef, &coef_size, sizeof(real) * nsum,
            __FILE__, __LINE__ );
    if ( h_cap < nsum )
    {
        if ( h_out != NULL )
        {
            hipHostFree( h_out );
            hipHostFree( h_coef );
        }
        hipHostMalloc( (void **) &h_out, sizeof(real) * nsum, hipHostMallocNumaUser | hipHostMallocPortable );
        hipHostMalloc( (void **) &h_coef, sizeof(real) * nsum, hipHostMallocNumaUser | hipHostMallocPortable );
        hipCheckError( );
        h_cap = nsum;
    }
}


/* dst = a A + b B + c C over the native rows */
static void ACKS2_Lin3( reax_system const * const system,
        control_params const * const control, rvec2 * const dst,
        real a, rvec2 const * const A, real b, rvec2 const * const B,
        real c, rvec2 const * const C, hipStream_t s )
{
    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2_lin3 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( dst, a, A, b, B, c, C, system->n );
    hipCheckError( );
}


/* norm of the right-hand side (not preconditioned, as the shared memory code) */
static real ACKS2_Bnorm( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        size_t ldv, real b_u, real b_lam, hipStream_t s )
{
    real bnorm;

    if ( system->n > 0 )
    {
        k_acks2_rhs <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, b_u, d_w, system->n );
        hipCheckError( );
    }
    ACKS2_Sums( system, control, data, d_V, ldv, 0, d_w, s );
    bnorm = SQRT( h_out[2] + b_lam * b_lam );

    return (bnorm == 0.0) ? 1.0 : bnorm;
}


/* restarted GMRES for the ACKS2 system, initial guess in x (native rows) and xm
 * (mu, lambda); returns the number of products with the matrix */
static int ACKS2_GMRES( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        rvec2 * const x, real * const xm, real tol, hipStream_t s )
{
    int i, j, k, outer, max_outer, iters, done, conv, jacobi;
    size_t ldv;
    real bnorm, beta, b_u, b_lam, tmp, nrm2, w2, ws[2], tw[2];
    real *hh, *g, *cs, *sn, *yy, *va, *vs, *h1;
    static int warned = 0;

    k = (int) control->cm_solver_restart;
    k = MAX( MIN( k, ACKS2_KMAX ), 1 );
    max_outer = MAX( (int) control->cm_solver_max_iters, 1 );
    jacobi = (control->cm_solver_pre_comp_type == JACOBI_PC) ? 1 : 0;
    ldv = (size_t) MAX( system->total_cap, system->N );
    b_u = control->cm_q_net / system->bigN;
    b_lam = control->cm_q_net;

    /* device and pinned storage */
    ACKS2_Alloc( ldv, k + 1, k + 4 );

    hh = (real *) smalloc( sizeof(real) * (k + 1) * k, __FILE__, __LINE__ );
    g = (real *) smalloc( sizeof(real) * (k + 1), __FILE__, __LINE__ );
    cs = (real *) smalloc( sizeof(real) * k, __FILE__, __LINE__ );
    sn = (real *) smalloc( sizeof(real) * k, __FILE__, __LINE__ );
    yy = (real *) smalloc( sizeof(real) * k, __FILE__, __LINE__ );
    va = (real *) smalloc( sizeof(real) * 2 * (k + 1), __FILE__, __LINE__ );
    vs = (real *) smalloc( sizeof(real) * 2 * (k + 1), __FILE__, __LINE__ );
    h1 = (real *) smalloc( sizeof(real) * (k + 1), __FILE__, __LINE__ );

#define HH(r, c) hh[(size_t) (r) * k + (c)]

    bnorm = ACKS2_Bnorm( system, control, data, ldv, b_u, b_lam, s );

    iters = 0;
    done = FALSE;
    conv = FALSE;
    beta = 0.0;

    for ( outer = 0; outer < max_outer && done == FALSE; ++outer )
    {
        /* r = M^-1 (b - A x); the multiplier rows of A x are the sums of x */
        ACKS2_Sums( system, control, data, d_V, ldv, 0, x, s );
        ws[0] = 0.0 - h_out[1];
        ws[1] = b_lam - h_out[0];

        ACKS2_Dist( system, control, workspace, mpi_data, x, s );
        ACKS2_Matvec( system, control, workspace, x, xm[0], xm[1], 1, b_u, jacobi, d_w, s );
        ++iters;

        ACKS2_Sums( system, control, data, d_V, ldv, 0, d_w, s );
        beta = SQRT( h_out[2] + ws[0] * ws[0] + ws[1] * ws[1] );

        if ( beta / bnorm <= tol )
        {
            conv = TRUE;
            break;
        }

        /* V_0 = r / beta */
        if ( system->n > 0 )
        {
            k_acks2_scale <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_V, d_w, 1.0 / beta, system->n );
            hipCheckError( );
        }
        va[0] = ws[0] / beta;
        va[1] = ws[1] / beta;
        vs[0] = h_out[0] / beta;
        vs[1] = h_out[1] / beta;
        g[0] = beta;
        for ( i = 1; i <= k; ++i )
        {
            g[i] = 0.0;
        }

        for ( j = 0; j < k; ++j )
        {
            rvec2 * const Vj = &d_V[(size_t) j * ldv];
            rvec2 * const Vj1 = &d_V[(size_t) (j + 1) * ldv];

            /* w = M^-1 A V_j */
            ACKS2_Dist( system, control, workspace, mpi_data, Vj, s );
            ACKS2_Matvec( system, control, workspace, Vj, va[2 * j], va[2 * j + 1], 0, 0.0,
                    jacobi, d_w, s );
            ++iters;
            /* multiplier rows: sum of the potentials, sum of the charges of V_j */
            ws[0] = vs[2 * j + 1];
            ws[1] = vs[2 * j];

            /* first pass of classical Gram-Schmidt */
            ACKS2_Sums( system, control, data, d_V, ldv, j + 1, d_w, s );
            for ( i = 0; i <= j; ++i )
            {
                h1[i] = h_out[i] + va[2 * i] * ws[0] + va[2 * i + 1] * ws[1];
                h_coef[i] = h1[i];
            }
            for ( i = 0; i <= j; ++i )
            {
                ws[0] -= h1[i] * va[2 * i];
                ws[1] -= h1[i] * va[2 * i + 1];
            }
            ACKS2_Combine( system, control, d_w, d_V, ldv, j + 1, -1.0, s );

            /* second pass, with the sums and the norm of w before it */
            ACKS2_Sums( system, control, data, d_V, ldv, j + 1, d_w, s );
            w2 = h_out[j + 3] + ws[0] * ws[0] + ws[1] * ws[1];
            tw[0] = h_out[j + 1];
            tw[1] = h_out[j + 2];
            nrm2 = w2;
            for ( i = 0; i <= j; ++i )
            {
                h_coef[i] = h_out[i] + va[2 * i] * ws[0] + va[2 * i + 1] * ws[1];
                nrm2 -= h_coef[i] * h_coef[i];
                HH(i, j) = h1[i] + h_coef[i];
            }
            for ( i = 0; i <= j; ++i )
            {
                ws[0] -= h_coef[i] * va[2 * i];
                ws[1] -= h_coef[i] * va[2 * i + 1];
                tw[0] -= h_coef[i] * vs[2 * i];
                tw[1] -= h_coef[i] * vs[2 * i + 1];
            }
            ACKS2_Combine( system, control, d_w, d_V, ldv, j + 1, -1.0, s );

            if ( nrm2 <= 1.0e-4 * w2 )
            {
                /* the norm from the difference is not accurate: compute it */
                ACKS2_Sums( system, control, data, d_V, ldv, 0, d_w, s );
                nrm2 = h_out[2] + ws[0] * ws[0] + ws[1] * ws[1];
                tw[0] = h_out[0];
                tw[1] = h_out[1];
            }
            HH(j + 1, j) = SQRT( MAX( nrm2, 0.0 ) );

            /* V_{j+1} */
            if ( HH(j + 1, j) > 0.0 )
            {
                tmp = 1.0 / HH(j + 1, j);
                if ( system->n > 0 )
                {
                    k_acks2_scale <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                        ( Vj1, d_w, tmp, system->n );
                    hipCheckError( );
                }
                va[2 * (j + 1)] = ws[0] * tmp;
                va[2 * (j + 1) + 1] = ws[1] * tmp;
                vs[2 * (j + 1)] = tw[0] * tmp;
                vs[2 * (j + 1) + 1] = tw[1] * tmp;
            }

            /* Givens rotations on the new column of the Hessenberg matrix */
            for ( i = 0; i < j; ++i )
            {
                tmp = cs[i] * HH(i, j) + sn[i] * HH(i + 1, j);
                HH(i + 1, j) = -sn[i] * HH(i, j) + cs[i] * HH(i + 1, j);
                HH(i, j) = tmp;
            }
            tmp = SQRT( SQR( HH(j, j) ) + SQR( HH(j + 1, j) ) );
            if ( tmp == 0.0 )
            {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            else
            {
                cs[j] = HH(j, j) / tmp;
                sn[j] = HH(j + 1, j) / tmp;
            }
            HH(j, j) = tmp;
            HH(j + 1, j) = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];

            if ( FABS( g[j + 1] ) / bnorm <= tol || nrm2 <= 0.0 )
            {
                done = TRUE;
                conv = TRUE;
                ++j;
                break;
            }
        }

        if ( j > k )
        {
            j = k;
        }

        /* y = R^-1 g, x = x + V y */
        for ( i = j - 1; i >= 0; --i )
        {
            tmp = g[i];
            for ( int c = i + 1; c < j; ++c )
            {
                tmp -= HH(i, c) * yy[c];
            }
            yy[i] = (HH(i, i) != 0.0) ? tmp / HH(i, i) : 0.0;
        }
        for ( i = 0; i < j; ++i )
        {
            h_coef[i] = yy[i];
            xm[0] += yy[i] * va[2 * i];
            xm[1] += yy[i] * va[2 * i + 1];
        }
        ACKS2_Combine( system, control, x, d_V, ldv, j, 1.0, s );
    }

#undef HH

    if ( conv == FALSE )
    {
        if ( system->my_rank == MASTER_NODE && (warned < 10 || warned % 1000 == 0) )
        {
            fprintf( stderr, "[WARNING] ACKS2: GMRES did not converge in %d cycles of %d (step %d, preconditioned residual %.3e of the right-hand side at the last restart)\n",
                    max_outer, k, data->step, beta / bnorm );
        }
        ++warned;
    }

    sfree( h1, __FILE__, __LINE__ );
    sfree( vs, __FILE__, __LINE__ );
    sfree( va, __FILE__, __LINE__ );
    sfree( yy, __FILE__, __LINE__ );
    sfree( sn, __FILE__, __LINE__ );
    sfree( cs, __FILE__, __LINE__ );
    sfree( g, __FILE__, __LINE__ );
    sfree( hh, __FILE__, __LINE__ );

    return iters;
}


/* BiCGStab for the ACKS2 system (cm_solver_type 4), with the preconditioner and the
 * stopping test of ACKS2_GMRES; cm_solver_max_iters limits the iterations of two
 * products with the matrix each, as in the shared memory code. After a breakdown
 * (rho or <r_hat, v> zero, or omega zero) it starts again from the current solution,
 * at most ACKS2_BICG_RESTARTS times. Vectors: r_hat, s, r, p, v, t in d_V (r_hat
 * and s first, so that one pass of ACKS2_Sums gives both products with t). Returns
 * the number of products with the matrix. */
static int ACKS2_BiCGStab( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        rvec2 * const x, real * const xm, real tol, hipStream_t s )
{
    int i, it, max_it, iters, conv, jacobi, restarts, fresh;
    size_t ldv;
    real bnorm, b_u, b_lam, rnorm, snorm, rho, rho_old, alpha, omega, beta, rv, ts, tt;
    real r_m[2], rh_m[2], p_m[2], v_m[2], s_m[2], t_m[2];
    real sr[2], sp[2], sv[2], ss[2];
    rvec2 *vrh, *vs, *vr, *vp, *vv, *vt;
    static int warned = 0;

    max_it = MAX( (int) control->cm_solver_max_iters, 1 );
    jacobi = (control->cm_solver_pre_comp_type == JACOBI_PC) ? 1 : 0;
    ldv = (size_t) MAX( system->total_cap, system->N );
    b_u = control->cm_q_net / system->bigN;
    b_lam = control->cm_q_net;

    ACKS2_Alloc( ldv, 6, 5 );
    vrh = &d_V[0];
    vs = &d_V[ldv];
    vr = &d_V[2 * ldv];
    vp = &d_V[3 * ldv];
    vv = &d_V[4 * ldv];
    vt = &d_V[5 * ldv];

    bnorm = ACKS2_Bnorm( system, control, data, ldv, b_u, b_lam, s );

    iters = 0;
    conv = FALSE;
    it = 0;
    restarts = 0;
    rnorm = 0.0;
    rho = 1.0;
    alpha = 1.0;
    omega = 1.0;
    for ( i = 0; i < 2; ++i )
    {
        p_m[i] = 0.0;
        v_m[i] = 0.0;
        sp[i] = 0.0;
        sv[i] = 0.0;
    }

    while ( conv == FALSE && it < max_it && restarts <= ACKS2_BICG_RESTARTS )
    {
        /* r = M^-1 (b - A x); the multiplier rows of A x are the sums of x */
        ACKS2_Sums( system, control, data, d_V, ldv, 0, x, s );
        r_m[0] = 0.0 - h_out[1];
        r_m[1] = b_lam - h_out[0];

        ACKS2_Dist( system, control, workspace, mpi_data, x, s );
        ACKS2_Matvec( system, control, workspace, x, xm[0], xm[1], 1, b_u, jacobi, vr, s );
        ++iters;

        ACKS2_Sums( system, control, data, d_V, ldv, 0, vr, s );
        sr[0] = h_out[0];
        sr[1] = h_out[1];
        rnorm = SQRT( h_out[2] + r_m[0] * r_m[0] + r_m[1] * r_m[1] );

        if ( rnorm / bnorm <= tol )
        {
            conv = TRUE;
            break;
        }

        /* r_hat = r */
        ACKS2_Lin3( system, control, vrh, 1.0, vr, 0.0, vr, 0.0, vr, s );
        rh_m[0] = r_m[0];
        rh_m[1] = r_m[1];
        rho = rnorm * rnorm;
        fresh = TRUE;

        for ( ; it < max_it; ++it )
        {
            /* p = r + beta (p - omega v) */
            if ( fresh == TRUE )
            {
                ACKS2_Lin3( system, control, vp, 1.0, vr, 0.0, vr, 0.0, vr, s );
                for ( i = 0; i < 2; ++i )
                {
                    p_m[i] = r_m[i];
                    sp[i] = sr[i];
                }
                fresh = FALSE;
            }
            else
            {
                beta = (rho / rho_old) * (alpha / omega);
                ACKS2_Lin3( system, control, vp, 1.0, vr, beta, vp, -beta * omega, vv, s );
                for ( i = 0; i < 2; ++i )
                {
                    p_m[i] = r_m[i] + beta * (p_m[i] - omega * v_m[i]);
                    sp[i] = sr[i] + beta * (sp[i] - omega * sv[i]);
                }
            }

            /* v = M^-1 A p; multiplier rows: sum of the potentials, of the charges of p */
            ACKS2_Dist( system, control, workspace, mpi_data, vp, s );
            ACKS2_Matvec( system, control, workspace, vp, p_m[0], p_m[1], 0, 0.0,
                    jacobi, vv, s );
            ++iters;
            v_m[0] = sp[1];
            v_m[1] = sp[0];

            ACKS2_Sums( system, control, data, d_V, ldv, 1, vv, s );
            rv = h_out[0] + rh_m[0] * v_m[0] + rh_m[1] * v_m[1];
            sv[0] = h_out[1];
            sv[1] = h_out[2];

            if ( rv == 0.0 )
            {
                break;
            }
            alpha = rho / rv;

            /* s = r - alpha v */
            ACKS2_Lin3( system, control, vs, 1.0, vr, -alpha, vv, 0.0, vv, s );
            for ( i = 0; i < 2; ++i )
            {
                s_m[i] = r_m[i] - alpha * v_m[i];
            }

            ACKS2_Sums( system, control, data, d_V, ldv, 0, vs, s );
            ss[0] = h_out[0];
            ss[1] = h_out[1];
            snorm = SQRT( h_out[2] + s_m[0] * s_m[0] + s_m[1] * s_m[1] );

            if ( snorm / bnorm <= tol )
            {
                ACKS2_Lin3( system, control, x, 1.0, x, alpha, vp, 0.0, vp, s );
                xm[0] += alpha * p_m[0];
                xm[1] += alpha * p_m[1];
                rnorm = snorm;
                conv = TRUE;
                ++it;
                break;
            }

            /* t = M^-1 A s */
            ACKS2_Dist( system, control, workspace, mpi_data, vs, s );
            ACKS2_Matvec( system, control, workspace, vs, s_m[0], s_m[1], 0, 0.0,
                    jacobi, vt, s );
            ++iters;
            t_m[0] = ss[1];
            t_m[1] = ss[0];

            /* <r_hat, t>, <s, t>, sums of t, <t, t> */
            ACKS2_Sums( system, control, data, d_V, ldv, 2, vt, s );
            ts = h_out[1] + s_m[0] * t_m[0] + s_m[1] * t_m[1];
            tt = h_out[4] + t_m[0] * t_m[0] + t_m[1] * t_m[1];

            if ( tt == 0.0 )
            {
                /* half step, then start again */
                ACKS2_Lin3( system, control, x, 1.0, x, alpha, vp, 0.0, vp, s );
                xm[0] += alpha * p_m[0];
                xm[1] += alpha * p_m[1];
                ++it;
                break;
            }
            omega = ts / tt;

            /* x += alpha p + omega s, r = s - omega t */
            ACKS2_Lin3( system, control, x, 1.0, x, alpha, vp, omega, vs, s );
            ACKS2_Lin3( system, control, vr, 1.0, vs, -omega, vt, 0.0, vt, s );
            for ( i = 0; i < 2; ++i )
            {
                xm[i] += alpha * p_m[i] + omega * s_m[i];
                r_m[i] = s_m[i] - omega * t_m[i];
            }

            ACKS2_Sums( system, control, data, d_V, ldv, 1, vr, s );
            rho_old = rho;
            rho = h_out[0] + rh_m[0] * r_m[0] + rh_m[1] * r_m[1];
            sr[0] = h_out[1];
            sr[1] = h_out[2];
            rnorm = SQRT( h_out[3] + r_m[0] * r_m[0] + r_m[1] * r_m[1] );

            if ( rnorm / bnorm <= tol )
            {
                conv = TRUE;
                ++it;
                break;
            }
            if ( omega == 0.0 || rho == 0.0 )
            {
                ++it;
                break;
            }
        }

        ++restarts;
    }

    if ( conv == FALSE )
    {
        if ( system->my_rank == MASTER_NODE && (warned < 10 || warned % 1000 == 0) )
        {
            fprintf( stderr, "[WARNING] ACKS2: BiCGStab did not converge in %d iterations (step %d, %d restarts, preconditioned residual %.3e of the right-hand side)\n",
                    it, data->step, restarts, rnorm / bnorm );
        }
        ++warned;
    }

    return iters;
}


static real ACKS2_Extrap_Host( real const * const h, int order )
{
    if ( order == 0 )
    {
        return h[0];
    }
    else if ( order == 1 )
    {
        return 2.0 * h[0] - h[1];
    }
    else if ( order == 2 )
    {
        return h[2] + 3.0 * (h[0] - h[1]);
    }
    else if ( order == 3 )
    {
        return 4.0 * (h[0] + h[2]) - (6.0 * h[1] + h[3]);
    }

    return 0.0;
}


static void ACKS2_Check_Settings( reax_system const * const system,
        control_params const * const control )
{
    if ( control->cm_solver_type != GMRES_S && control->cm_solver_type != GMRES_H_S
            && control->cm_solver_type != BiCGStab_S )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[ERROR] ACKS2 on GPUs: the linear system is indefinite; set cm_solver_type 0 (GMRES) or 4 (BiCGStab). Terminating...\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }
    if ( control->cm_solver_pre_comp_type != NONE_PC
            && control->cm_solver_pre_comp_type != JACOBI_PC )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[ERROR] ACKS2 on GPUs: cm_solver_pre_comp_type must be 0 (none) or 1 (Jacobi). Terminating...\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }
    if ( control->cm_solver_type != BiCGStab_S && control->cm_solver_restart > ACKS2_KMAX
            && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[INFO] ACKS2 on GPUs: cm_solver_restart %u is reduced to %d\n",
                control->cm_solver_restart, ACKS2_KMAX );
    }
}


/* ACKS2 charges of the native and ghost atoms; the potentials go to t[0] of the atom
 * records (used by GPU_ACKS2_Forces and the polarization energy) */
void GPU_ACKS2( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes * const mpi_data, hipStream_t s )
{
    int i, iters, order, blocks;
    real xm[2];
    size_t ldv;
    static int checked = FALSE;

    if ( checked == FALSE )
    {
        ACKS2_Check_Settings( system, control );
        checked = TRUE;
    }

    if ( x_rows != system->n || x_far_ok == FALSE )
    {
        fprintf( stderr, "[ERROR] p%d: ACKS2: the X block was not built for this step. Terminating...\n",
                system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    ldv = (size_t) MAX( system->total_cap, system->N );
    sHipCheckMalloc( (void **) &d_x, &x_size, sizeof(rvec2) * ldv, __FILE__, __LINE__ );

    /* initial guess from the last solutions */
    order = MIN( (int) control->cm_init_guess_extrap1, 3 );
    if ( system->n > 0 )
    {
        k_acks2_guess <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, order, d_x, system->n );
        hipCheckError( );
    }
    xm[0] = ACKS2_Extrap_Host( hist_mu, order );
    xm[1] = ACKS2_Extrap_Host( hist_lam, order );

    if ( control->cm_solver_type == BiCGStab_S )
    {
        iters = ACKS2_BiCGStab( system, control, data, workspace, mpi_data, d_x, xm,
                control->cm_solver_q_err, s );
    }
    else
    {
        iters = ACKS2_GMRES( system, control, data, workspace, mpi_data, d_x, xm,
                control->cm_solver_q_err, s );
    }

    /* charges, potentials and their history */
    if ( system->n > 0 )
    {
        k_acks2_store <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, d_x, system->n );
        hipCheckError( );
    }
    for ( i = 3; i > 0; --i )
    {
        hist_mu[i] = hist_mu[i - 1];
        hist_lam[i] = hist_lam[i - 1];
    }
    hist_mu[0] = xm[0];
    hist_lam[0] = xm[1];

    /* ghost atoms */
    if ( system->N > system->n )
    {
        blocks = (system->N - system->n + control->gpu_block_size - 1) / control->gpu_block_size;

        if ( gpu_ghost_src_ok == TRUE )
        {
            k_acks2_ghosts_self <<< blocks, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, gpu_ghost_src, system->n, system->N );
        }
        else
        {
            GPU_Dist_Rvec2( system, control, workspace, mpi_data, d_x, s );

            k_acks2_ghosts <<< blocks, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, d_x, system->n, system->N );
        }
        hipCheckError( );
    }

#if defined(LOG_PERFORMANCE)
    data->timing.cm_solver_iters += iters;
#endif
}


/* energy and forces of the kinetic energy term (see k_acks2_forces) */
void GPU_ACKS2_Forces( reax_system const * const system,
        control_params const * const control, rvec * const f, int f_soa,
        real * const e_ele, int upd, hipStream_t s )
{
    if ( system->n <= 0 || x_rows != system->n )
    {
        return;
    }

    k_acks2_forces <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.gp.l[34],
          d_xjp, d_xcnt, x_cap, f, f_soa, e_ele, upd, system->n );
    hipCheckError( );
}
