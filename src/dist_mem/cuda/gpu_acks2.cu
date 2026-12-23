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
 * only.
 *
 * Version 3.7.3: CG with the potentials eliminated (cm_solver_type 2, ACKS2_CG). The
 * coupling block is the identity, so the potentials follow from the charges exactly and
 * the charges solve (I - X H) q = q_net / N + X chi, which is symmetric positive definite
 * in the H inner product: CG with H as the preconditioner, one product with H and one
 * with X per iteration, vectors of the native atoms only, and no multipliers to carry.
 * On water_6540 (step 0, zero initial guess, 1e-8) it takes 46 iterations, where GMRES
 * with the Jacobi preconditioner takes 382 products.
 *
 * Groups of atoms with a constant total charge (charge_groups.c), for example electrons
 * (eReaxFF): one multiplier lambda for each group, and q_net / N becomes the charge of
 * the group divided by the number of its atoms. Only the CG solver has them
 * (ACKS2_CG_Groups).
 *
 * Version 3.8.3: a faster solver for the usual case of eReaxFF, electrons with a constant
 * charge and one group of all other atoms (ACKS2_CG_Reduced).
 *
 * Version 3.8.4: with several ranks, ACKS2_CG and ACKS2_CG_Reduced add the products with
 * H (and of the electron rows of X) also into the rows of ghost atoms, and one exchange
 * completes these sums (GPU_Halo_Sums): one exchange per iteration in place of two, and two
 * in place of four with electrons. */

#include "gpu_acks2.h"

#include "gpu_copy.h"
#include "gpu_helpers.h"
#include "gpu_list.h"
#include "gpu_spar_lin_alg.h"
#include "gpu_utils.h"

#include "../comm_tools.h"
#include "../tool_box.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/warp/warp_reduce.cuh>

#include <math.h>
#include <stdlib.h>


/* single rank: ghost atom -> native source atom (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;
extern int const *gpu_cm_first;

/* threads per block of the reduction kernels */
#define ACKS2_RBS (256)
/* blocks of the reduction kernels at most */
#define ACKS2_RMAXB (240)
/* GMRES cycle length at most */
#define ACKS2_KMAX (400)
/* BiCGStab restarts after a breakdown at most */
#define ACKS2_BICG_RESTARTS (10)

#define ACKS2R_HIST (7)
#define ACKS2R_CUT (0.8)
#define ACKS2_WEAK (0.1)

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
static int xf_cap = 0;
static int *d_xfj = NULL;
static float *d_xf = NULL;
static int2 *d_xfcnt = NULL;
static real *d_xfdiag = NULL, *d_xfsum = NULL;
static size_t xfj_size = 0, xf_size = 0, xfcnt_size = 0, xfdiag_size = 0, xfsum_size = 0;
static int xf_num_a = 0, xf_num_e = 0;
static int *d_rows_a = NULL, *d_rows_e = NULL, *d_rows_pos = NULL, *d_hcnt = NULL;
static void *d_rows_temp = NULL;
static size_t rows_a_size = 0, rows_e_size = 0, rows_pos_size = 0, rows_temp_size = 0;
static size_t hcnt_size = 0;
static int xf_h_full = FALSE;
static int *d_grp = NULL;
static real *d_q0 = NULL;
static size_t grp_size = 0, q0_size = 0;
static int *d_marks = NULL, *h_marks = NULL;
static size_t marks_size = 0, h_marks_size = 0;
static int sums_epoch = -1;
static int sums_ok = FALSE;

typedef struct
{
    int num;
    int *row;
    int *of;
    int *start;
    int *end;
    int *j;
    real *val;
} acks2_ghost_rows;

static acks2_ghost_rows d_gr[HALO_SUMS_CLASSES];
static size_t gr_row_size[HALO_SUMS_CLASSES], gr_start_size[HALO_SUMS_CLASSES];
static size_t gr_end_size[HALO_SUMS_CLASSES], gr_j_size[HALO_SUMS_CLASSES];
static size_t gr_val_size[HALO_SUMS_CLASSES], gr_of_size = 0;
#define ACKS2_MARKS_BUFFER (0.5)
#define ACKS2_SUMS_MAX_ATOMS (200000)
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
static int hist_n = 0;


static void ACKS2G_Set_Groups( reax_system const * const,
        control_params const * const, cudaStream_t );

static int ACKS2R_Used( reax_system const * const );

GPU_DEVICE static inline int acks2_mark_x( int const * const grp, int i, int j )
{
    if ( grp == NULL || grp[j] >= 0 )
    {
        return HALO_SUMS_NEED;
    }

    return (grp[i] >= 0) ? (HALO_SUMS_NEED << 2) : (HALO_SUMS_ADD << 2);
}

GPU_GLOBAL void k_acks2_marks( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, reax_list far_nbr_list, int n,
        int const * const first, int const * const grp, real buffer, int * const marks,
        int * const counts )
{
    int j, pj, mark;
    real dx, dy, dz, r, xcut;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    const int end_i = End_Index( i, &far_nbr_list );
    const real bsi = sbp[ my_atoms[i].type ].b_s_acks2;

    for ( pj = Start_Index( i, &far_nbr_list ) + lane; pj < end_i; pj += WARP_SIZE )
    {
        j = far_nbr_list.far_nbr_list.nbr[pj];

        if ( j < n || first[j] < n )
        {
            continue;
        }

        mark = (grp == NULL || (grp[i] >= 0 && grp[j] >= 0)) ? HALO_SUMS_ADD : 0;
        dx = my_atoms[j].x[0] - my_atoms[i].x[0];
        dy = my_atoms[j].x[1] - my_atoms[i].x[1];
        dz = my_atoms[j].x[2] - my_atoms[i].x[2];
        r = SQRT( dx * dx + dy * dy + dz * dz );
        xcut = 0.5 * (bsi + sbp[ my_atoms[j].type ].b_s_acks2);
        if ( grp != NULL && (grp[i] < 0 || grp[j] < 0) )
        {
            xcut *= ACKS2R_CUT;
        }
        if ( r < xcut + buffer )
        {
            mark |= acks2_mark_x( grp, i, j );
        }

        if ( (marks[ first[j] ] & mark) != mark )
        {
            atomicOr( &marks[ first[j] ], mark );
        }
        if ( grp == NULL || (grp[i] >= 0) == (grp[j] >= 0) )
        {
            atomicAdd( &counts[ first[j] ], 1 );
        }
    }
}

GPU_DEVICE static inline void acks2_ghost_append( acks2_ghost_rows const R, int single,
        int j, int i, real v )
{
    const int pos = atomicAdd( &R.end[ R.of[j] ], 1 );

    R.j[pos] = i;
    if ( single == TRUE )
    {
        ((float *) R.val)[pos] = (float) v;
    }
    else
    {
        R.val[pos] = v;
    }
}

#define ACKS2_LW_GHOST LW_SHORT_LIST(8)

GPU_DEVICE static inline void acks2_ghost_product( acks2_ghost_rows const R, int num,
        int single, int t, real const * const weight, real const * const r, real * const z )
{
    int pj;
    real sum;
    const int g = t / ACKS2_LW_GHOST;
    const int lane = t % ACKS2_LW_GHOST;

    if ( g >= num )
    {
        return;
    }

    const int end = R.end[g];

    sum = 0.0;
    if ( single == TRUE )
    {
        float const * const val = (float const *) R.val;

        for ( pj = R.start[g] + lane; pj < end; pj += ACKS2_LW_GHOST )
        {
            sum += (double) val[pj] * r[ R.j[pj] ];
        }
    }
    else
    {
        for ( pj = R.start[g] + lane; pj < end; pj += ACKS2_LW_GHOST )
        {
            sum += R.val[pj] * r[ R.j[pj] ];
        }
    }

    sum = lw_sum<ACKS2_LW_GHOST>( sum );

    if ( lane == 0 )
    {
        const int j = R.row[g];

        z[j] = (weight != NULL) ? weight[j] * sum : sum;
    }
}

GPU_GLOBAL void k_acks2_build_x( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real l34, reax_list far_nbr_list,
        int n, int const * const ghost_src, int cap,
        int * const xj, int * const xjp, real * const xv, int * const xcnt,
        real * const xdiag, int * const xmax, int const * const grp, int f_cap,
        int * const xfj, float * const xf, int2 * const xfcnt, real * const xfdiag,
        real * const xfsum, int const * const marks )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int j, pj, base, cnt, cnt_f, cnt_b, keep, keep_f, keep_b, pos, mark;
    lane_mask_t mask, mask_f, mask_b;
    real sum_f, sum_b;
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
    const size_t row_f = (size_t) i * f_cap;
    const int grp_i = (grp != NULL) ? grp[i] : 0;

    cnt = 0;
    cnt_f = 0;
    cnt_b = 0;
    sum = 0.0;
    sum_f = 0.0;
    sum_b = 0.0;

    for ( base = start_i; base < end_i; base += WARP_SIZE )
    {
        pj = base + lane;
        keep = 0;
        keep_f = 0;
        keep_b = 0;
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

                if ( grp != NULL && keep
                        && (d < ACKS2R_CUT || (grp_i >= 0 && grp[j] >= 0)) )
                {
                    keep_b = (grp_i < 0 && grp[j] >= 0) ? 1 : 0;
                    keep_f = 1 - keep_b;
                }

                if ( marks != NULL && j >= n
                        && ((xfcnt == NULL) ? keep : (keep_f + keep_b))
                        && ghost_src[j] >= n )
                {
                    mark = acks2_mark_x( (xfcnt == NULL) ? NULL : grp, i, j );
                    if ( (marks[ ghost_src[j] ] & mark) == 0 )
                    {
                        atomicMax( &xmax[2], 1 );
                    }
                }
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

        if ( grp != NULL )
        {
            mask_f = __ballot_sync( FULL_LANE_MASK, keep_f );
            mask_b = __ballot_sync( FULL_LANE_MASK, keep_b );

            if ( keep_f || keep_b )
            {
                pos = (keep_f) ? cnt_f + LANE_POPC( mask_f & LANE_LT_MASK( lane ) )
                    : cnt_b + LANE_POPC( mask_b & LANE_LT_MASK( lane ) );

                if ( pos < f_cap )
                {
                    pos = (keep_f) ? pos : f_cap - 1 - pos;
                    xfj[row_f + pos] = (ghost_src != NULL && j >= n) ? ghost_src[j] : j;
                    xf[row_f + pos] = (float) bs;
                }

                sum_f += bs;
                sum_b += (keep_b) ? bs : 0.0;
            }

            cnt_f += LANE_POPC( mask_f );
            cnt_b += LANE_POPC( mask_b );
        }
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( grp != NULL )
    {
        sum_f = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum_f );
        sum_b = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum_b );
    }

    if ( lane == 0 )
    {
        xcnt[i] = MIN( cnt, cap );
        xdiag[i] = -sum;
        atomicMax( &xmax[0], cnt );

        if ( grp != NULL )
        {
            xfsum[i] = sum_b;
        }
        if ( xfcnt != NULL )
        {
            xfdiag[i] = (sum_f > 0.5 * sum) ? -sum_f : -sum;
            xfcnt[i].x = MIN( cnt_f, f_cap );
            xfcnt[i].y = MIN( cnt_b, f_cap );
            atomicMax( &xmax[1], cnt_f + cnt_b );
        }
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
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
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

    sq = cub::WarpReduce<double>(temp_storage[wb]).Sum( sq );
    su = cub::WarpReduce<double>(temp_storage[wb]).Sum( su );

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
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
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
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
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
 * in t of the atom records); grp, xfsum: with charge groups, else NULL (see ACKS2_WEAK);
 * xfsum == NULL with groups: all atoms with constant charge start from their last potential */
GPU_GLOBAL void k_acks2_guess( reax_atom const * const my_atoms, int const * const grp,
        real const * const xfsum, int order, rvec2 * const x, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = acks2_extrap( my_atoms[i].s, order );
    x[i][1] = acks2_extrap( my_atoms[i].t,
            (grp != NULL && grp[i] < 0 && (xfsum == NULL || xfsum[i] < ACKS2_WEAK))
            ? MIN( order, 0 ) : order );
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
        e_ele[i] += e;
    }
}


/* the ghost entries of an rvec2 vector from their owners; on one rank with the
 * columns of the matrices pointing at native atoms nothing is to be done */
static void ACKS2_Dist( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, rvec2 * const v, cudaStream_t s )
{
    /* several ranks: every rank takes part in the exchange, also one without ghost
     * atoms, as its neighbors wait for it (version 3.7.3) */
    if ( control->nprocs == 1 && (gpu_ghost_src_ok == TRUE || system->N <= system->n) )
    {
        return;
    }

    GPU_Dist_Rvec2( system, control, workspace, mpi_data, v, s );
}


GPU_GLOBAL void k_acks2r_row_flags( int const * const grp, int * const pos, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i > n )
    {
        return;
    }

    pos[i] = (i < n && grp[i] >= 0) ? 1 : 0;
}

GPU_GLOBAL void k_acks2r_rows( int const * const grp, int const * const pos,
        int * const rows_a, int * const rows_e, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] >= 0 )
    {
        rows_a[ pos[i] ] = i;
    }
    else
    {
        rows_e[ i - pos[i] ] = i;
    }
}

static int ACKS2R_Blocks( control_params const * const control, int nr )
{
    return (nr * WARP_SIZE + control->gpu_block_size - 1) / control->gpu_block_size;
}

static int ACKS2_Blocks_Ghost( control_params const * const control, int nr, int num_g )
{
    return (nr * WARP_SIZE + num_g * ACKS2_LW_GHOST + control->gpu_block_size - 1)
        / control->gpu_block_size;
}

static size_t ACKS2R_Shared( control_params const * const control )
{
    return sizeof(cub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE);
}

static void ACKS2R_Launch_Rows( reax_system const * const system,
        control_params const * const control, cudaStream_t s )
{
    int blocks;
    size_t bytes;
    const int n = system->n;
    const int bs = control->gpu_block_size;
    const size_t rows = (size_t) MAX( system->local_cap, n ) + 1;

    sCudaCheckMalloc( (void **) &d_rows_a, &rows_a_size, sizeof(int) * rows, __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_rows_e, &rows_e_size, sizeof(int) * rows, __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_rows_pos, &rows_pos_size, sizeof(int) * 2 * rows,
            __FILE__, __LINE__ );

    blocks = (n + 1 + bs - 1) / bs;

    k_acks2r_row_flags <<< blocks, bs, 0, s >>>
        ( d_grp, d_rows_pos, n );
    cudaCheckError( );

    bytes = 0;
    cub::DeviceScan::ExclusiveSum( NULL, bytes, d_rows_pos, d_rows_pos + rows, n + 1, s );
    sCudaCheckMalloc( &d_rows_temp, &rows_temp_size, bytes, __FILE__, __LINE__ );
    cub::DeviceScan::ExclusiveSum( d_rows_temp, bytes, d_rows_pos, d_rows_pos + rows, n + 1, s );
    cudaCheckError( );

    k_acks2r_rows <<< blocks, bs, 0, s >>>
        ( d_grp, d_rows_pos + rows, d_rows_a, d_rows_e, n );
    cudaCheckError( );

    sCudaMemcpyAsync( &h_xmax[3], d_rows_pos + rows + n, sizeof(int), cudaMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
}

static int const * ACKS2_First( void )
{
    return (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src
        : ((gpu_halo_first_ok == TRUE) ? gpu_halo_first : NULL);
}

static void ACKS2_Launch_Build_X( reax_system const * const system,
        control_params const * const control, cudaStream_t s )
{
    int blocks;
    const size_t rows = (size_t) MAX( system->n, 1 );
    const int groups = system->q_groups.active;
    const int reduced = ACKS2R_Used( system );

    if ( x_cap <= 0 )
    {
        x_cap = 32;
        xf_cap = 32;
    }

    if ( reduced == TRUE )
    {
        sCudaCheckMalloc( (void **) &d_xfj, &xfj_size, sizeof(int) * rows * xf_cap,
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_xf, &xf_size, sizeof(float) * rows * xf_cap,
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_xfcnt, &xfcnt_size, sizeof(int2) * rows,
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_xfdiag, &xfdiag_size, sizeof(real) * rows,
                __FILE__, __LINE__ );
    }
    if ( groups == TRUE )
    {
        sCudaCheckMalloc( (void **) &d_xfsum, &xfsum_size, sizeof(real) * rows,
                __FILE__, __LINE__ );
    }

    sCudaCheckMalloc( (void **) &d_xj, &xj_size, sizeof(int) * rows * x_cap,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_xjp, &xjp_size, sizeof(int) * rows * x_cap,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_xv, &xv_size, sizeof(real) * rows * x_cap,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_xcnt, &xcnt_size, sizeof(int) * rows,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_xdiag, &xdiag_size, sizeof(real) * rows,
            __FILE__, __LINE__ );

    sCudaMemsetAsync( d_xmax, 0, sizeof(int) * 3, s, __FILE__, __LINE__ );

    if ( system->n > 0 )
    {
        blocks = (system->n * WARP_SIZE + control->gpu_block_size - 1) / control->gpu_block_size;

        k_acks2_build_x <<< blocks, control->gpu_block_size,
                        sizeof(cub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.gp.l[34],
              x_far, system->n, ACKS2_First( ), x_cap,
              d_xj, d_xjp, d_xv, d_xcnt, d_xdiag, d_xmax,
              (groups == TRUE) ? d_grp : NULL, (reduced == TRUE) ? xf_cap : 0, d_xfj, d_xf,
              (reduced == TRUE) ? d_xfcnt : NULL, d_xfdiag, d_xfsum,
              (sums_ok == TRUE && sums_epoch == GPU_Halo_Setup_Epoch( )) ? d_marks : NULL );
        cudaCheckError( );
    }

    sCudaMemcpyAsync( h_xmax, d_xmax, sizeof(int) * 3, cudaMemcpyDeviceToHost, s,
            __FILE__, __LINE__ );

    x_rows = system->n;
}


/* X block for this step, after the charge matrix on the same stream; the largest row
 * is checked by GPU_ACKS2_Check_X once the stream is done */
void GPU_ACKS2_Build_X( reax_system const * const system,
        control_params const * const control, reax_list const * const far_nbr_list,
        cudaStream_t s )
{
    x_far = *far_nbr_list;
    x_far_ok = TRUE;
    xf_h_full = TRUE;

    if ( d_xmax == NULL )
    {
        sCudaMalloc( (void **) &d_xmax, sizeof(int) * 3, __FILE__, __LINE__ );
        cudaHostAlloc( (void **) &h_xmax, sizeof(int) * 4, cudaHostAllocPortable );
        cudaCheckError( );
    }

    if ( system->q_groups.active == TRUE )
    {
        ACKS2G_Set_Groups( system, control, s );
    }
    if ( ACKS2R_Used( system ) == TRUE )
    {
        ACKS2R_Launch_Rows( system, control, s );
    }

    ACKS2_Launch_Build_X( system, control, s );
}


/* after the stream of GPU_ACKS2_Build_X is done: rows that did not fit are built again
 * with room for the largest row and a margin */
void GPU_ACKS2_Check_X( reax_system const * const system,
        control_params const * const control, cudaStream_t s )
{
    if ( x_far_ok == FALSE || h_xmax == NULL )
    {
        return;
    }

    while ( h_xmax[0] > x_cap || h_xmax[1] > xf_cap )
    {
        if ( h_xmax[0] > x_cap )
        {
            x_cap = (int) (1.25 * h_xmax[0]) + 8;
        }
        if ( h_xmax[1] > xf_cap )
        {
            xf_cap = (int) (1.15 * h_xmax[1]) + 8;
        }

        ACKS2_Launch_Build_X( system, control, s );
        cudaStreamSynchronize( s );
        cudaCheckError( );
    }

    if ( ACKS2R_Used( system ) == TRUE )
    {
        xf_num_a = h_xmax[3];
        xf_num_e = system->n - xf_num_a;
    }
}


/* sums over the native rows of w (and of <V_k, w> for k < nv), over all ranks;
 * on return h_out holds nv + 3 numbers */
static void ACKS2_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        rvec2 const * const V, size_t ldv, int nv, rvec2 const * const w, cudaStream_t s )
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
    cudaCheckError( );

    k_acks2_sums_final <<< nv + 3, ACKS2_RBS, 0, s >>>
        ( d_part, nb, d_out );
    cudaCheckError( );

    sCudaMemcpyAsync( h_out, d_out, sizeof(real) * (nv + 3), cudaMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );
    cudaCheckError( );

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
        rvec2 const * const V, size_t ldv, int nv, real alpha, cudaStream_t s )
{
    if ( system->n <= 0 || nv <= 0 )
    {
        return;
    }

    sCudaMemcpyAsync( d_coef, h_coef, sizeof(real) * nv, cudaMemcpyHostToDevice,
            s, __FILE__, __LINE__ );

    k_acks2_combine <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( w, V, ldv, d_coef, nv, alpha, system->n );
    cudaCheckError( );
}


static void ACKS2_Matvec( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        rvec2 const * const v, real v_mu, real v_lam, int resid, real b_u, int jacobi,
        rvec2 * const w, cudaStream_t s )
{
    sparse_matrix const * const H = &workspace->d_workspace->H;

    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2_matvec <<< control->blocks_warp_n, control->gpu_block_size,
                   sizeof(cub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
        ( H->start, H->end, H->j, H->val, d_xj, d_xv, d_xcnt, d_xdiag, x_cap,
          system->d_my_atoms, system->reax_param.d_sbp, v, v_mu, v_lam, resid, b_u, jacobi,
          w, system->n );
    cudaCheckError( );
}


/* solver storage: nv vectors of ldv entries in d_V, one more in d_w, and room for
 * nsum sums */
static void ACKS2_Alloc( size_t ldv, int nv, int nsum )
{
    size_t const V_old = V_size, w_old = w_size;

    sCudaCheckMalloc( (void **) &d_V, &V_size, sizeof(rvec2) * ldv * nv,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_w, &w_size, sizeof(rvec2) * ldv,
            __FILE__, __LINE__ );
    /* new storage starts at zero: whole-vector copies then never copy entries that no
     * kernel has written (ghost rows that a solver does not use) */
    if ( V_size != V_old )
    {
        sCudaMemset( d_V, 0, V_size, __FILE__, __LINE__ );
    }
    if ( w_size != w_old )
    {
        sCudaMemset( d_w, 0, w_size, __FILE__, __LINE__ );
    }
    sCudaCheckMalloc( (void **) &d_part, &part_size, sizeof(real) * ACKS2_RMAXB * nsum,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_out, &out_size, sizeof(real) * nsum,
            __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_coef, &coef_size, sizeof(real) * nsum,
            __FILE__, __LINE__ );
    if ( h_cap < nsum )
    {
        if ( h_out != NULL )
        {
            cudaFreeHost( h_out );
            cudaFreeHost( h_coef );
        }
        cudaHostAlloc( (void **) &h_out, sizeof(real) * nsum, cudaHostAllocPortable );
        cudaHostAlloc( (void **) &h_coef, sizeof(real) * nsum, cudaHostAllocPortable );
        cudaCheckError( );
        h_cap = nsum;
    }
}


/* dst = a A + b B + c C over the native rows */
static void ACKS2_Lin3( reax_system const * const system,
        control_params const * const control, rvec2 * const dst,
        real a, rvec2 const * const A, real b, rvec2 const * const B,
        real c, rvec2 const * const C, cudaStream_t s )
{
    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2_lin3 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( dst, a, A, b, B, c, C, system->n );
    cudaCheckError( );
}


/* norm of the right-hand side (not preconditioned, as the shared memory code) */
static real ACKS2_Bnorm( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        size_t ldv, real b_u, real b_lam, cudaStream_t s )
{
    real bnorm;

    if ( system->n > 0 )
    {
        k_acks2_rhs <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, b_u, d_w, system->n );
        cudaCheckError( );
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
        rvec2 * const x, real * const xm, real tol, cudaStream_t s )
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
            cudaCheckError( );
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
                    cudaCheckError( );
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
        rvec2 * const x, real * const xm, real tol, cudaStream_t s )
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


/* ---- ACKS2 with the potentials eliminated, CG (cm_solver_type 2) ----
 *
 * The coupling block of the ACKS2 matrix is the identity, so the charge rows give the
 * potentials exactly, u = -(chi + H q) - lambda 1, with lambda from sum u = 0. In the
 * potential rows X 1 = 0 (X has zero row sums), so mu = 0 and the charges alone solve
 *
 *   (I - X H) q = q_net / N + X chi,
 *
 * whose solutions have sum q = q_net. I - X H is symmetric positive definite in the H
 * inner product (H positive definite, -X positive semidefinite), so CG applies: with
 * v = H q the system reads (H^-1 - X) v = c, preconditioned with H. The search
 * directions p = z + beta p, z = H r, need H^-1 p, which follows from y = r + beta y
 * without any solve, and q = q + alpha y, v = v + alpha p. Every iteration takes one
 * product with H (z = H r) and one with X ((H^-1 - X) p = y - X p). The residual r is
 * that of the potential rows of the full system; the other rows hold exactly (u from v,
 * lambda from the sum, and the charges of a neutral start keep their sum), so the test
 * |r| <= cm_solver_q_err |b| is on the residual of the full system, not preconditioned.
 * The eigenvalues of I - X H lie between 1 and at most 1 + |X| |H| (73 to 76 for
 * water), against a condition number near 2e4 of the full matrix. */

/* partial sums over the native rows: for y < nd, sum a_y[i] b_y[i] (sum a_y[i] when
 * b_y is NULL) */
GPU_GLOBAL void k_acks2e_dots( real const * const a0, real const * const b0,
        real const * const a1, real const * const b1,
        real const * const a2, real const * const b2, int n, real * const part )
{
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int i;
    real acc;
    const int y = blockIdx.y;
    real const * const a = (y == 0) ? a0 : ((y == 1) ? a1 : a2);
    real const * const b = (y == 0) ? b0 : ((y == 1) ? b1 : b2);

    acc = 0.0;
    if ( b != NULL )
    {
        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += a[i] * b[i];
        }
    }
    else
    {
        for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
        {
            acc += a[i];
        }
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}


/* partial sums over the native rows of q, of chi^2 and of chi (start of a solve) */
GPU_GLOBAL void k_acks2e_start_sums( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, rvec2 const * const x, int n,
        real * const part )
{
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int i;
    real acc, c;
    const int y = blockIdx.y;

    acc = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        if ( y == 0 )
        {
            acc += x[i][0];
        }
        else
        {
            c = sbp[ my_atoms[i].type ].chi;
            acc += (y == 1) ? c * c : c;
        }
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}


/* q = charge entries of x (extrapolated guess) + shift, so that sum q = q_net */
GPU_GLOBAL void k_acks2e_start_q( rvec2 const * const x, real shift, real * const q, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    q[i] = x[i][0] + shift;
}


/* w = H v over the native rows (one warp per row) */
GPU_GLOBAL void k_acks2e_hmv( int const * const h_start, int const * const h_end,
        int const * const h_j, real const * const h_val, real const * const v,
        real * const w, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int pj;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    sum = 0.0;
    for ( pj = h_start[i] + lane; pj < h_end[i]; pj += WARP_SIZE )
    {
        sum += h_val[pj] * v[ h_j[pj] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        w[i] = sum;
    }
}


/* r = q_net / N - q + X (chi + v): residual of the potential rows for the start
 * (v = H q, with its ghost entries; one thread per row, rows of a few entries) */
GPU_GLOBAL void k_acks2e_resid0( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp,
        int const * const xj, real const * const xv, int const * const xcnt,
        real const * const xdiag, int cap, real const * const q, real const * const v,
        real b_u, real * const r, int n )
{
    int k, j;
    real sum;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];

    sum = xdiag[i] * (sbp[ my_atoms[i].type ].chi + v[i]);
    for ( k = 0; k < cnt; ++k )
    {
        j = xj[row + k];
        sum += xv[row + k] * (sbp[ my_atoms[j].type ].chi + v[j]);
    }

    r[i] = b_u - q[i] + sum;
}


/* bp = y - X p: product of (H^-1 - X) with the search direction p (ghost entries of p
 * exchanged), y = H^-1 p (one thread per row) */
GPU_GLOBAL void k_acks2e_bp( int const * const xj, real const * const xv,
        int const * const xcnt, real const * const xdiag, int cap,
        real const * const p, real const * const y, real * const bp, int n )
{
    int k;
    real sum;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];

    sum = xdiag[i] * p[i];
    for ( k = 0; k < cnt; ++k )
    {
        sum += xv[row + k] * p[ xj[row + k] ];
    }

    bp[i] = y[i] - sum;
}


/* q += alpha y, v += alpha p, r -= alpha bp */
GPU_GLOBAL void k_acks2e_update_x( real alpha, real const * const y,
        real const * const p, real const * const bp, real * const q, real * const v,
        real * const r, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    q[i] += alpha * y[i];
    v[i] += alpha * p[i];
    r[i] -= alpha * bp[i];
}


GPU_GLOBAL void k_acks2e_update_p( real beta, real const * const z,
        real const * const r, real * const p, real * const y, int n, int num_p )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= num_p )
    {
        return;
    }

    p[i] = z[i] + beta * p[i];
    if ( i < n )
    {
        y[i] = r[i] + beta * y[i];
    }
}


/* solution of the native rows: charges, and potentials u = -(chi + v) - lambda */
GPU_GLOBAL void k_acks2e_solution( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real const * const q,
        real const * const v, real lambda, rvec2 * const x, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = q[i];
    x[i][1] = -(sbp[ my_atoms[i].type ].chi + v[i]) - lambda;
}


/* the ghost entries of a vector of reals from their owners (nothing on one rank with
 * the matrix columns pointing at native atoms) */
static void ACKS2E_Dist( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, real * const v,
        cudaStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    /* several ranks: every rank takes part in the exchange, also one without ghost
     * atoms, as its neighbors wait for it (version 3.7.3) */
    if ( control->nprocs == 1 && (gpu_ghost_src_ok == TRUE || system->N <= system->n) )
    {
        return;
    }

#if defined(LOG_PERFORMANCE)
    time = Get_Time( );
#endif

    GPU_Dist_Real( system, control, workspace, mpi_data, v, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif
}


/* finish the partial sums of nd rows (nb blocks each) and sum them over the ranks;
 * on return h_out holds nd numbers. The caller can have num_host more numbers of this rank
 * in h_out[nd], .. for the sums over the ranks. */
static void ACKS2E_Finish_Sums( control_params const * const control,
        simulation_data * const data, int nb, int nd, int num_host, cudaStream_t s )
{
    int ret;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    k_acks2_sums_final <<< nd, ACKS2_RBS, 0, s >>>
        ( d_part, nb, h_out );
    cudaCheckError( );
    cudaStreamSynchronize( s );
    cudaCheckError( );

    if ( control->nprocs > 1 )
    {
#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, h_out, nd + num_host, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }
}


/* sums a_k . b_k (k < nd <= 3; sum of a_k when b_k is NULL) over the native rows of all
 * ranks, into h_out */
static void ACKS2E_Dots( reax_system const * const system,
        control_params const * const control, simulation_data * const data, int nd,
        real const * const a0, real const * const b0,
        real const * const a1, real const * const b1,
        real const * const a2, real const * const b2, cudaStream_t s )
{
    int nb;
    dim3 grid;

    nb = (system->n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = nd;
    grid.z = 1;

    k_acks2e_dots <<< grid, ACKS2_RBS, 0, s >>>
        ( a0, b0, (nd > 1) ? a1 : a0, (nd > 1) ? b1 : b0,
          (nd > 2) ? a2 : a0, (nd > 2) ? b2 : b0, system->n, d_part );
    cudaCheckError( );

    ACKS2E_Finish_Sums( control, data, nb, nd, 0, s );
}

GPU_GLOBAL void k_acks2e_ghost_rows( int const * const h_start, int const * const h_end,
        int const * const h_j, real const * const h_val, int * const h_mid,
        acks2_ghost_rows R, int n )
{
    int pj, end, num, ghost;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    const int start_i = h_start[i];

    end = h_end[i];
    do
    {
        pj = end - 1 - lane;
        ghost = (pj >= start_i && h_j[pj] >= n) ? 1 : 0;

        if ( ghost )
        {
            acks2_ghost_append( R, FALSE, h_j[pj], i, h_val[pj] );
        }

        num = LANE_POPC( __ballot_sync( FULL_LANE_MASK, ghost ) );
        end -= num;
    }
    while ( num == WARP_SIZE );

    if ( lane == 0 )
    {
        h_mid[i] = end;
    }
}

GPU_GLOBAL void k_acks2e_hmv_sums( int const * const h_start, int const * const h_mid,
        int const * const h_j, real const * const h_val,
        acks2_ghost_rows R, real const * const v, real * const w, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int pj;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        acks2_ghost_product( R, R.num, FALSE, thread_id - n * WARP_SIZE, NULL, v, w );
        return;
    }

    const int end_i = h_mid[i];

    sum = 0.0;
    for ( pj = h_start[i] + lane; pj < end_i; pj += WARP_SIZE )
    {
        sum += h_val[pj] * v[ h_j[pj] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        w[i] = sum;
    }
}

static void ACKS2E_Sum_Ghosts( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        mpi_datatypes * const mpi_data, int cls, real * const v, cudaStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    GPU_Halo_Sums( system, mpi_data, cls, v, control->gpu_block_size, s );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif
}

static void ACKS2E_Hmv_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        real const * const v, real * const w, cudaStream_t s )
{
    sparse_matrix const * const H = &workspace->d_workspace->H;
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    if ( system->n > 0 )
    {
        k_acks2e_hmv_sums <<< ACKS2_Blocks_Ghost( control, system->n, d_gr[0].num ),
                          control->gpu_block_size, ACKS2R_Shared( control ), s >>>
            ( H->start, d_hcnt, H->j, H->val, d_gr[0], v, w, system->n );
        cudaCheckError( );
    }

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_spmv );
#endif

    ACKS2E_Sum_Ghosts( system, control, data, mpi_data, 0, w, s );
}

static void ACKS2_Ghost_Rows_Setup( reax_system const * const system,
        int const * const marks, int const * const counts, int num_cls, cudaStream_t s )
{
    int c, g, num;
    int *of, *row, *start;
    size_t total;
    const int n = system->n, N = system->N;

    of = (int *) smalloc( sizeof(int) * (N + 1), __FILE__, __LINE__ );
    row = (int *) smalloc( sizeof(int) * (N - n + 1), __FILE__, __LINE__ );
    start = (int *) smalloc( sizeof(int) * (N - n + 1), __FILE__, __LINE__ );
    for ( g = 0; g < N; ++g )
    {
        of[g] = -1;
    }

    for ( c = 0; c < num_cls; ++c )
    {
        num = 0;
        total = 0;
        for ( g = n; g < N; ++g )
        {
            if ( marks[g] & (HALO_SUMS_ADD << (2 * c)) )
            {
                of[g] = num;
                row[num] = g;
                start[num] = (int) total;
                total += counts[g];
                ++num;
            }
        }

        d_gr[c].num = num;
        sCudaCheckMalloc( (void **) &d_gr[c].row, &gr_row_size[c], sizeof(int) * (num + 1),
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_gr[c].start, &gr_start_size[c], sizeof(int) * (num + 1),
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_gr[c].end, &gr_end_size[c], sizeof(int) * (num + 1),
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_gr[c].j, &gr_j_size[c], sizeof(int) * (total + 1),
                __FILE__, __LINE__ );
        sCudaCheckMalloc( (void **) &d_gr[c].val, &gr_val_size[c],
                ((num_cls == 2 && c == 1) ? sizeof(float) : sizeof(real)) * (total + 1),
                __FILE__, __LINE__ );
        if ( num > 0 )
        {
            sCudaMemcpyAsync( d_gr[c].row, row, sizeof(int) * num, cudaMemcpyHostToDevice, s,
                    __FILE__, __LINE__ );
            sCudaMemcpyAsync( d_gr[c].start, start, sizeof(int) * num, cudaMemcpyHostToDevice,
                    s, __FILE__, __LINE__ );
        }
        cudaStreamSynchronize( s );
        cudaCheckError( );
    }

    sCudaCheckMalloc( (void **) &d_gr[0].of, &gr_of_size, sizeof(int) * (N + 1), __FILE__, __LINE__ );
    sCudaMemcpyAsync( d_gr[0].of, of, sizeof(int) * N, cudaMemcpyHostToDevice, s,
            __FILE__, __LINE__ );
    cudaStreamSynchronize( s );
    cudaCheckError( );
    d_gr[1].of = d_gr[0].of;

    sfree( of, __FILE__, __LINE__ );
    sfree( row, __FILE__, __LINE__ );
    sfree( start, __FILE__, __LINE__ );
}

int GPU_ACKS2_Large_Domains( reax_system const * const system,
        control_params const * const control )
{
    return (control->ereaxff == FALSE
            && system->bigN / control->nprocs > ACKS2_SUMS_MAX_ATOMS) ? TRUE : FALSE;
}


int const * GPU_ACKS2_Row_Order( reax_system const * const system,
        control_params const * const control )
{
    static int use = -1;

    if ( control->charge_method != ACKS2_CM || control->nprocs == 1
            || gpu_halo_first_ok == FALSE || control->vlist_cut <= control->nonb_cut )
    {
        return NULL;
    }
    if ( use < 0 )
    {
        use = (GPU_ACKS2_Large_Domains( system, control ) == TRUE) ? 0 : 1;
    }

    return (use == 1) ? gpu_halo_first : NULL;
}

static int ACKS2_Sums_Setup( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data,
        int missing, cudaStream_t s )
{
    static int printed = FALSE;
    int c;
    size_t num;
    const int reduced = ACKS2R_Used( system );
    const int num_cls = (reduced == TRUE) ? 2 : 1;

    if ( gpu_cm_first == NULL )
    {
        return FALSE;
    }

    if ( sums_epoch != GPU_Halo_Setup_Epoch( ) || missing == TRUE )
    {
        num = (size_t) MAX( system->total_cap, system->N ) + 1;
        sCudaCheckMalloc( (void **) &d_marks, &marks_size, sizeof(int) * 2 * num,
                __FILE__, __LINE__ );
        if ( 2 * num > h_marks_size )
        {
            h_marks_size = 2 * num;
            if ( h_marks != NULL )
            {
                sfree( h_marks, __FILE__, __LINE__ );
            }
            h_marks = (int *) smalloc( sizeof(int) * h_marks_size, __FILE__, __LINE__ );
        }
        sCudaMemsetAsync( d_marks, 0, sizeof(int) * 2 * num, s, __FILE__, __LINE__ );
        if ( system->n > 0 )
        {
            k_acks2_marks <<< control->blocks_warp_n, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, x_far, system->n,
                  gpu_halo_first, (reduced == TRUE) ? d_grp : NULL,
                  ACKS2_MARKS_BUFFER * (control->vlist_cut - control->nonb_cut),
                  d_marks, d_marks + num );
            cudaCheckError( );
        }
        sCudaMemcpyAsync( h_marks, d_marks, sizeof(int) * 2 * num, cudaMemcpyDeviceToHost, s,
                __FILE__, __LINE__ );
        cudaStreamSynchronize( s );
        cudaCheckError( );

        sums_ok = GPU_Halo_Sums_Setup( system, control, mpi_data, h_marks, num_cls, s );
        sums_epoch = GPU_Halo_Setup_Epoch( );
        if ( sums_ok == TRUE )
        {
            ACKS2_Ghost_Rows_Setup( system, h_marks, h_marks + num, num_cls, s );
        }

        if ( printed == FALSE && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] ACKS2: %s\n", (sums_ok == TRUE)
                    ? "one exchange for each product with H and the ghost entries of its result"
                    : "ghost entries exchanged before every product (domains too narrow for the sums over ghost atoms)" );
            printed = TRUE;
        }
    }

    if ( sums_ok == TRUE )
    {
        for ( c = 0; c < num_cls; ++c )
        {
            if ( d_gr[c].num > 0 )
            {
                sCudaMemcpyAsync( d_gr[c].end, d_gr[c].start, sizeof(int) * d_gr[c].num,
                        cudaMemcpyDeviceToDevice, s, __FILE__, __LINE__ );
            }
        }
    }

    return sums_ok;
}


/* w = H v over the native rows (ghost entries of v current) */
static void ACKS2E_Hmv( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, real const * const v, real * const w, cudaStream_t s )
{
    sparse_matrix const * const H = &workspace->d_workspace->H;
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2e_hmv <<< control->blocks_warp_n, control->gpu_block_size,
                 sizeof(cub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
        ( H->start, H->end, H->j, H->val, v, w, system->n );
    cudaCheckError( );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_spmv );
#endif
}


/* ACKS2 with the potentials eliminated, CG preconditioned with H (see above). The
 * initial guess of the charges is in the charge entries of x (native rows); on return x
 * holds the charges and potentials of the native rows and xm mu (0) and lambda.
 * Returns the number of products with H. */
static int ACKS2_CG( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        rvec2 * const x, real * const xm, real tol, cudaStream_t s )
{
    int nb, it, max_it, nh, conv, sums, num_p;
    size_t ldv;
    real b_u, bnorm, thr, sum_chi, rr, rr_est, rz, rz_new, alpha, beta, lambda;
    real *vq, *vv, *vr, *vz, *vp, *vy, *vbp;
    dim3 grid;
    static int warned = 0;

    max_it = MAX( (int) control->cm_solver_max_iters, 1 );
    ldv = (size_t) MAX( system->total_cap, system->N );
    b_u = control->cm_q_net / system->bigN;

    /* seven vectors of ldv reals in the room of four rvec2 vectors */
    ACKS2_Alloc( ldv, 4, 4 );
    vq = (real *) d_V;
    vv = vq + ldv;
    vr = vv + ldv;
    vz = vr + ldv;
    vp = vz + ldv;
    vy = vp + ldv;
    vbp = vy + ldv;

    /* sum of the guess, sum of chi^2 and of chi */
    nb = (system->n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = 3;
    grid.z = 1;
    k_acks2e_start_sums <<< grid, ACKS2_RBS, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, x, system->n, d_part );
    cudaCheckError( );
    h_out[3] = (h_xmax[2] != 0) ? 1.0 : 0.0;
    ACKS2E_Finish_Sums( control, data, nb, 3, 1, s );

    bnorm = SQRT( h_out[1] + system->bigN * b_u * b_u
            + control->cm_q_net * control->cm_q_net );
    if ( bnorm == 0.0 )
    {
        bnorm = 1.0;
    }
    thr = SQR( tol * bnorm );
    sum_chi = h_out[2];

    sums = ACKS2_Sums_Setup( system, control, mpi_data, (h_out[3] > 0.0) ? TRUE : FALSE, s );
    num_p = (sums == TRUE) ? system->N : system->n;
    if ( sums == TRUE && system->n > 0 )
    {
        sparse_matrix const * const H = &workspace->d_workspace->H;

        sCudaCheckMalloc( (void **) &d_hcnt, &hcnt_size,
                sizeof(int) * MAX( system->local_cap, system->n ), __FILE__, __LINE__ );
        k_acks2e_ghost_rows <<< control->blocks_warp_n, control->gpu_block_size, 0, s >>>
            ( H->start, H->end, H->j, H->val, d_hcnt, d_gr[0], system->n );
        cudaCheckError( );
    }

    /* neutral start: q = guess + (q_net - sum guess) / N */
    if ( system->n > 0 )
    {
        k_acks2e_start_q <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( x, (control->cm_q_net - h_out[0]) / system->bigN, vq, system->n );
        cudaCheckError( );
    }

    /* v = H q, r = q_net / N - q + X (chi + v) */
    if ( sums == TRUE )
    {
        ACKS2E_Hmv_Sums( system, control, data, workspace, mpi_data, vq, vv, s );
    }
    else
    {
        ACKS2E_Dist( system, control, data, workspace, mpi_data, vq, s );
        ACKS2E_Hmv( system, control, data, workspace, vq, vv, s );
        ACKS2E_Dist( system, control, data, workspace, mpi_data, vv, s );
    }
    nh = 1;
    if ( system->n > 0 )
    {
        k_acks2e_resid0 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, d_xj, d_xv, d_xcnt, d_xdiag,
              x_cap, vq, vv, b_u, vr, system->n );
        cudaCheckError( );
    }
    ACKS2E_Dots( system, control, data, 1, vr, vr, NULL, NULL, NULL, NULL, s );
    rr = h_out[0];

    it = 0;
    conv = (rr <= thr) ? TRUE : FALSE;

    if ( conv == FALSE )
    {
        /* z = H r, p = z, y = r */
        if ( sums == TRUE )
        {
            ACKS2E_Hmv_Sums( system, control, data, workspace, mpi_data, vr, vz, s );
        }
        else
        {
            ACKS2E_Dist( system, control, data, workspace, mpi_data, vr, s );
            ACKS2E_Hmv( system, control, data, workspace, vr, vz, s );
        }
        ++nh;
        ACKS2E_Dots( system, control, data, 1, vr, vz, NULL, NULL, NULL, NULL, s );
        rz = h_out[0];

        if ( num_p > 0 )
        {
            sCudaMemcpyAsync( vp, vz, sizeof(real) * num_p, cudaMemcpyDeviceToDevice,
                    s, __FILE__, __LINE__ );
        }
        if ( system->n > 0 )
        {
            sCudaMemcpyAsync( vy, vr, sizeof(real) * system->n, cudaMemcpyDeviceToDevice,
                    s, __FILE__, __LINE__ );
        }

        while ( it < max_it )
        {
            /* bp = (H^-1 - X) p = y - X p; p.bp, r.bp, bp.bp */
            if ( sums == FALSE )
            {
                ACKS2E_Dist( system, control, data, workspace, mpi_data, vp, s );
            }
            if ( system->n > 0 )
            {
                k_acks2e_bp <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_xj, d_xv, d_xcnt, d_xdiag, x_cap, vp, vy, vbp, system->n );
                cudaCheckError( );
            }
            ACKS2E_Dots( system, control, data, 3, vp, vbp, vr, vbp, vbp, vbp, s );

            if ( h_out[0] <= 0.0 )
            {
                /* (H^-1 - X) is positive definite: only rounding gets here */
                break;
            }
            alpha = rz / h_out[0];
            /* |r - alpha bp|^2 from r.r (a real sum, from the reduction of the last
             * iteration) and the sums of this one: the rounding of one step only. Carried
             * over many steps, this update keeps an error of about eps |r_0|^2, which is
             * above (tol |b|)^2 for a cold start at tol 1e-8: the test would stall. */
            rr_est = rr - 2.0 * alpha * h_out[1] + alpha * alpha * h_out[2];

            if ( system->n > 0 )
            {
                k_acks2e_update_x <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( alpha, vy, vp, vbp, vq, vv, vr, system->n );
                cudaCheckError( );
            }
            ++it;

            if ( rr_est <= thr )
            {
                ACKS2E_Dots( system, control, data, 1, vr, vr, NULL, NULL, NULL, NULL, s );
                rr = h_out[0];

                if ( rr <= thr )
                {
                    conv = TRUE;
                    break;
                }
            }

            /* z = H r, r.z and r.r in one reduction; beta = r.z / r_old.z_old;
             * p = z + beta p, y = r + beta y */
            if ( sums == TRUE )
            {
                ACKS2E_Hmv_Sums( system, control, data, workspace, mpi_data, vr, vz, s );
            }
            else
            {
                ACKS2E_Dist( system, control, data, workspace, mpi_data, vr, s );
                ACKS2E_Hmv( system, control, data, workspace, vr, vz, s );
            }
            ++nh;
            ACKS2E_Dots( system, control, data, 2, vr, vz, vr, vr, NULL, NULL, s );
            rz_new = h_out[0];
            rr = h_out[1];

            if ( rr <= thr )
            {
                conv = TRUE;
                break;
            }

            beta = rz_new / rz;
            rz = rz_new;

            if ( num_p > 0 )
            {
                k_acks2e_update_p <<< (num_p + control->gpu_block_size - 1) / control->gpu_block_size,
                                  control->gpu_block_size, 0, s >>>
                    ( beta, vz, vr, vp, vy, system->n, num_p );
                cudaCheckError( );
            }
        }
    }

    if ( conv == FALSE )
    {
        if ( system->my_rank == MASTER_NODE && (warned < 10 || warned % 1000 == 0) )
        {
            fprintf( stderr, "[WARNING] ACKS2: CG did not converge in %d iterations (step %d, residual %.3e of the right-hand side)\n",
                    it, data->step, SQRT( MAX( rr, 0.0 ) ) / bnorm );
        }
        ++warned;
    }

    /* lambda from sum u = 0: lambda = -(sum chi + sum v) / N; then u = -(chi + v) - lambda */
    ACKS2E_Dots( system, control, data, 1, vv, NULL, NULL, NULL, NULL, NULL, s );
    lambda = -(sum_chi + h_out[0]) / system->bigN;

    xm[0] = 0.0;
    xm[1] = lambda;

    if ( system->n > 0 )
    {
        k_acks2e_solution <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, vq, vv, lambda, x, system->n );
        cudaCheckError( );
    }

    return nh;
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


/* ---- ACKS2 with groups of atoms with a constant total charge, CG ----
 *
 * (as ACKS2_CG_Elim_Groups of the shared memory code)
 *
 * The charge of an atom which is a group by itself, such as an electron, is known: its
 * charge row only gives the value of its multiplier. So the unknown of this atom is its
 * potential. With v = -(chi + u) for these atoms, v = H q + lambda_k for the atoms of
 * group k, and q0 the charge of the group divided by the number of its atoms, all
 * potential rows read
 *
 *   q - q0 = X (chi + v).
 *
 * The sum over a group is [X (chi + v)] = 0, which gives the multipliers (v of the atoms
 * with constant charge, and lambda_k) for given charges: G lambda = [X (chi + H q)],
 * where [] is the sum over the atoms of each group and G holds minus the X entries between
 * the groups. This system does not need H, and is solved by CG with the Jacobi
 * preconditioner (ACKS2G_Solve, about 10 products with X) in every iteration of the CG
 * for the charges, which has the multipliers eliminated and H as the preconditioner.
 * That CG takes about as many iterations as the one without groups; with the multipliers
 * as unknowns of the same CG, they were about 7 times as many for an AlN slab with one
 * electron per atom.
 *
 * G is positive semidefinite, with the same shift of all multipliers as the zero mode. If
 * there is only one group with more than one atom, its multiplier keeps its initial value
 * (its equation follows from the others), and no sums over the atoms of the groups are
 * needed in the iterations. The potentials are shifted to sum u = 0 at the end.
 *
 * The multipliers are as accurate as the tolerance requires (ACKS2G_TOL), and their error
 * stays in the residual r. If it alone is too large at the end, the multipliers are
 * corrected and CG starts again from there. It also starts again after ACKS2G_RESTART
 * iterations: if H is not positive definite, which happens when atoms of small hardness
 * come very close to each other, CG can get stuck by rounding. */

/* accuracy of the multipliers relative to the residual allowed by cm_solver_q_err,
 * largest number of iterations to get them, and number of iterations after which the CG
 * for the charges starts again */
#define ACKS2G_TOL (0.3)
#define ACKS2G_MAX_ITERS (1000)
#define ACKS2G_RESTART (200)

/* atom ranges of the constraints (charge_groups in reax_types.h) */
static int *d_grp_first = NULL, *d_grp_last = NULL, *d_grp_range = NULL;
static real *d_grp_range_q0 = NULL;
/* one number for each group with more than one atom */
static real *d_gval = NULL;
static real *h_gval = NULL;
/* multipliers of the last four solutions */
static real *hist_glam = NULL;


/* find group and reference charge of each atom */
GPU_GLOBAL void k_acks2g_groups( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, int num_ranges,
        int const * const first, int const * const last, int const * const range_group,
        real const * const range_q0, int rest_group, real rest_q0,
        int * const grp, real * const q0, int n, int N )
{
    int lo, hi, mid, g, kind;
    real q;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    const int id = my_atoms[i].orig_id;

    /* atoms without a constraint: electrons, holes, all others */
    kind = sbp[ my_atoms[i].type ].el_particle;
    g = (kind == ATOM_P) ? rest_group : -1;
    q = (kind == ATOM_P) ? rest_q0 : ((kind == ELECTRON_P) ? -1.0 : 1.0);

    /* the last range which begins at or before the atom */
    lo = 0;
    hi = num_ranges;
    while ( lo < hi )
    {
        mid = lo + (hi - lo) / 2;

        if ( first[mid] <= id )
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }

    if ( lo > 0 && id <= last[lo - 1] )
    {
        g = range_group[lo - 1];
        q = range_q0[lo - 1];
    }

    grp[i] = g;
    if ( i < n )
    {
        q0[i] = q;
    }
}


/* sums of a over the native atoms of each group */
GPU_GLOBAL void k_acks2g_sums( int const * const grp, real const * const a,
        real * const sums, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] >= 0 )
    {
        atomicAdd( &sums[ grp[i] ], a[i] );
    }
}


/* sums of the X entries between each group and the atoms of other groups */
GPU_GLOBAL void k_acks2g_diag( int const * const grp, int const * const xj,
        real const * const xv, int const * const xcnt, int cap,
        real * const sums, int n )
{
    int k;
    real sum;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n || grp[i] < 0 )
    {
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];

    sum = 0.0;
    for ( k = 0; k < cnt; ++k )
    {
        if ( grp[ xj[row + k] ] != grp[i] )
        {
            sum += xv[row + k];
        }
    }

    if ( sum != 0.0 )
    {
        atomicAdd( &sums[ grp[i] ], sum );
    }
}


/* q = a, or q0 for atoms with a constant charge */
GPU_GLOBAL void k_acks2g_start_q( int const * const grp, rvec2 const * const x,
        real const * const q0, real * const q, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    q[i] = (grp[i] >= 0) ? x[i][0] : q0[i];
}


/* q += shift of the group; t = q - q0 */
GPU_GLOBAL void k_acks2g_shift_q( int const * const grp, real const * const shift,
        real const * const q0, real * const q, real * const t, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] >= 0 )
    {
        q[i] += shift[ grp[i] ];
    }
    t[i] = q[i] - q0[i];
}


/* v = H q + lambda for atoms with variable charge (H q in v), else -(chi + u) */
GPU_GLOBAL void k_acks2g_start_v( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, int const * const grp,
        real const * const lambda, rvec2 const * const x, real * const v, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] >= 0 )
    {
        v[i] += lambda[ grp[i] ];
    }
    else
    {
        v[i] = -1.0 * (sbp[ my_atoms[i].type ].chi + x[i][1]);
    }
}


/* t = r for atoms with variable charge, else 0 */
GPU_GLOBAL void k_acks2g_mask( int const * const grp, real const * const r,
        real * const t, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    t[i] = (grp[i] >= 0) ? r[i] : 0.0;
}


/* v += val of the group for atoms with variable charge */
GPU_GLOBAL void k_acks2g_add( int const * const grp, real const * const val,
        real * const v, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] >= 0 )
    {
        v[i] += val[ grp[i] ];
    }
}


/* xe = y - X e over the native rows (y NULL: 0); grp not NULL: only for the atoms with
 * constant charge, 0 for the others. One warp per row: the rows of electrons are long, as
 * their bond softness radius is large. */
GPU_GLOBAL void k_acks2g_xmv( int const * const grp, int const * const xj,
        real const * const xv, int const * const xcnt, real const * const xdiag, int cap,
        real const * const y, real const * const e, real * const xe, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    if ( grp != NULL && grp[i] >= 0 )
    {
        if ( lane == 0 )
        {
            xe[i] = 0.0;
        }
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        sum += xv[row + k] * e[ xj[row + k] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        xe[i] = ((y != NULL) ? y[i] : 0.0) - (sum + xdiag[i] * e[i]);
    }
}


/* start of ACKS2G_Solve: residual g = sign * a for atoms with constant charge, else 0,
 * and z = g / (-X_ii) */
GPU_GLOBAL void k_acks2g_solve_start( int const * const grp, real const * const xdiag,
        real sign, real const * const a, real * const g, real * const z, int n )
{
    real g_i;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    g_i = (grp[i] < 0) ? sign * a[i] : 0.0;
    g[i] = g_i;
    z[i] = (xdiag[i] < 0.0) ? -1.0 * g_i / xdiag[i] : 0.0;
}


/* direction of ACKS2G_Solve: e = z + beta e for atoms with constant charge, else the entry
 * of the group (pk NULL: 0) */
GPU_GLOBAL void k_acks2g_solve_dir( int const * const grp, real const * const pk,
        real beta, real const * const z, real * const e, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] < 0 )
    {
        e[i] = (beta != 0.0) ? z[i] + beta * e[i] : z[i];
    }
    else
    {
        e[i] = (pk != NULL) ? pk[ grp[i] ] : 0.0;
    }
}


/* step of ACKS2G_Solve: w += alpha e and g -= alpha xe for atoms with constant charge,
 * r -= alpha xe for all atoms (r NULL: not needed), and z = g / (-X_ii) in place of xe */
GPU_GLOBAL void k_acks2g_solve_step( int const * const grp, real const * const xdiag,
        real alpha, real const * const e, real * const xe, real * const w,
        real * const g, real * const r, int n )
{
    real g_i;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( r != NULL )
    {
        r[i] -= alpha * xe[i];
    }

    g_i = 0.0;
    if ( grp[i] < 0 )
    {
        w[i] += alpha * e[i];
        g_i = g[i] - alpha * xe[i];
        g[i] = g_i;
    }

    xe[i] = (xdiag[i] < 0.0) ? -1.0 * g_i / xdiag[i] : 0.0;
}


/* find the groups of the atoms (the order of the atoms changes with new neighbor lists) */
static void ACKS2G_Set_Groups( reax_system const * const system,
        control_params const * const control, cudaStream_t s )
{
    int blocks;
    charge_groups const * const groups = &system->q_groups;
    const int num = MAX( groups->num_ranges, 1 );
    const int num_multi = MAX( groups->num_multi, 1 );

    if ( d_gval == NULL )
    {
        sCudaMalloc( (void **) &d_grp_first, sizeof(int) * num, __FILE__, __LINE__ );
        sCudaMalloc( (void **) &d_grp_last, sizeof(int) * num, __FILE__, __LINE__ );
        sCudaMalloc( (void **) &d_grp_range, sizeof(int) * num, __FILE__, __LINE__ );
        sCudaMalloc( (void **) &d_grp_range_q0, sizeof(real) * num, __FILE__, __LINE__ );
        sCudaMalloc( (void **) &d_gval, sizeof(real) * num_multi, __FILE__, __LINE__ );
        cudaHostAlloc( (void **) &h_gval, sizeof(real) * num_multi, cudaHostAllocPortable );
        cudaCheckError( );
        hist_glam = (real *) scalloc( 4 * num_multi, sizeof(real), __FILE__, __LINE__ );

        if ( groups->num_ranges > 0 )
        {
            sCudaMemcpyAsync( d_grp_first, groups->range_first, sizeof(int) * num,
                    cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
            sCudaMemcpyAsync( d_grp_last, groups->range_last, sizeof(int) * num,
                    cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
            sCudaMemcpyAsync( d_grp_range, groups->range_group, sizeof(int) * num,
                    cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
            sCudaMemcpyAsync( d_grp_range_q0, groups->range_q0, sizeof(real) * num,
                    cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
            cudaStreamSynchronize( s );
            cudaCheckError( );
        }
    }

    sCudaCheckMalloc( (void **) &d_grp, &grp_size,
            sizeof(int) * MAX( system->total_cap, system->N ), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_q0, &q0_size,
            sizeof(real) * MAX( system->local_cap, system->n ), __FILE__, __LINE__ );

    if ( system->N > 0 )
    {
        blocks = (system->N + control->gpu_block_size - 1) / control->gpu_block_size;

        k_acks2g_groups <<< blocks, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, groups->num_ranges,
              d_grp_first, d_grp_last, d_grp_range, d_grp_range_q0,
              groups->rest_group, groups->rest_q0, d_grp, d_q0, system->n, system->N );
        cudaCheckError( );
    }
}


/* finish sums over the atoms of the groups (in d_gval) and sum them over the ranks */
static void ACKS2G_Finish_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        real * const sums, cudaStream_t s )
{
    int ret;
    const int num_multi = system->q_groups.num_multi;
#if defined(LOG_PERFORMANCE)
    real time;
#endif

    sCudaMemcpyAsync( h_gval, d_gval, sizeof(real) * num_multi, cudaMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );
    cudaCheckError( );
    memcpy( sums, h_gval, sizeof(real) * num_multi );

    if ( control->nprocs > 1 )
    {
#if defined(LOG_PERFORMANCE)
        time = Get_Time( );
#endif

        ret = MPI_Allreduce( MPI_IN_PLACE, sums, num_multi, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm_solver_allreduce );
#endif
    }
}


/* sums of a over the atoms of each group with more than one atom (all ranks) */
static void ACKS2G_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        real const * const a, real * const sums, cudaStream_t s )
{
    sCudaMemsetAsync( d_gval, 0, sizeof(real) * system->q_groups.num_multi, s,
            __FILE__, __LINE__ );

    if ( system->n > 0 )
    {
        k_acks2g_sums <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_grp, a, d_gval, system->n );
        cudaCheckError( );
    }

    ACKS2G_Finish_Sums( system, control, data, sums, s );
}


/* one number for each group with more than one atom to the device (d_gval) */
static void ACKS2G_Upload( reax_system const * const system, real const * const vals,
        cudaStream_t s )
{
    /* the last copy from this buffer is done: every sum waits for the stream */
    cudaStreamSynchronize( s );
    memcpy( h_gval, vals, sizeof(real) * system->q_groups.num_multi );
    sCudaMemcpyAsync( d_gval, h_gval, sizeof(real) * system->q_groups.num_multi,
            cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
}


/* xe = y - X e over the native rows (ghost entries of e current; see k_acks2g_xmv) */
static void ACKS2G_Xmv( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        int const * const grp, real const * const y, real const * const e,
        real * const xe, cudaStream_t s )
{
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    if ( system->n <= 0 )
    {
        return;
    }

    k_acks2g_xmv <<< control->blocks_warp_n, control->gpu_block_size,
                 sizeof(cub::WarpReduce<double>::TempStorage) * (control->gpu_block_size / WARP_SIZE), s >>>
        ( grp, d_xj, d_xv, d_xcnt, d_xdiag, x_cap, y, e, xe, system->n );
    cudaCheckError( );

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_spmv );
#endif
}


/* Multipliers of the groups: solve G x = g by CG with the Jacobi preconditioner (see above)
 *
 * On entry g and xe hold the right-hand side and z = g / (-X_ii) for the atoms with
 * constant charge (k_acks2g_solve_start), and gk the right-hand side for the groups with
 * more than one atom (use_mult == TRUE only; ginv: inverse diagonal of G for them).
 * The solution is added to w for the atoms with constant charge, and is in wk for the
 * groups with more than one atom. r (if not NULL) gets X x added for all atoms.
 * thr: square of the tolerance on the norm of the residual
 * e (with room for the ghost atoms), xe: work vectors */
static void ACKS2G_Solve( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, int use_mult,
        real const * const ginv, real * const gk, real * const wk, real * const pk,
        real * const sums, real thr, real * const g, real * const w, real * const e,
        real * const xe, real * const r, cudaStream_t s )
{
    int k, it;
    real gg, gz, gz_new, pgp, alpha, beta;
    const int n = system->n;
    const int num_multi = system->q_groups.num_multi;
    /* rows of X for the atoms with variable charge */
    const int all = (use_mult == TRUE || r != NULL) ? TRUE : FALSE;

    gz = 0.0;
    for ( k = 0; k < num_multi; ++k )
    {
        wk[k] = 0.0;
        pk[k] = 0.0;
    }

    for ( it = 0; it < ACKS2G_MAX_ITERS; ++it )
    {
        ACKS2E_Dots( system, control, data, 2, g, g, g, xe, NULL, NULL, s );
        gg = h_out[0];
        gz_new = h_out[1];
        if ( use_mult == TRUE )
        {
            for ( k = 0; k < num_multi; ++k )
            {
                gg += SQR( gk[k] );
                gz_new += ginv[k] * SQR( gk[k] );
            }
        }
        if ( gg <= thr || gz_new <= 0.0 )
        {
            break;
        }

        beta = (it > 0) ? gz_new / gz : 0.0;
        gz = gz_new;

        if ( use_mult == TRUE )
        {
            for ( k = 0; k < num_multi; ++k )
            {
                pk[k] = ginv[k] * gk[k] + beta * pk[k];
            }
            ACKS2G_Upload( system, pk, s );
        }
        if ( n > 0 )
        {
            k_acks2g_solve_dir <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, (use_mult == TRUE) ? d_gval : NULL, beta, xe, e, n );
            cudaCheckError( );
        }

        ACKS2E_Dist( system, control, data, workspace, mpi_data, e, s );
        ACKS2G_Xmv( system, control, data, (all == TRUE) ? NULL : d_grp, NULL, e, xe, s );
        if ( use_mult == TRUE )
        {
            ACKS2G_Sums( system, control, data, xe, sums, s );
        }

        /* over all atoms, this is the product over the groups */
        ACKS2E_Dots( system, control, data, 1, e, xe, NULL, NULL, NULL, NULL, s );
        pgp = h_out[0];
        if ( pgp <= 0.0 )
        {
            /* G is positive semidefinite: only rounding gets here */
            break;
        }
        alpha = gz / pgp;

        if ( n > 0 )
        {
            k_acks2g_solve_step <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xdiag, alpha, e, xe, w, g, r, n );
            cudaCheckError( );
        }
        if ( use_mult == TRUE )
        {
            for ( k = 0; k < num_multi; ++k )
            {
                wk[k] += alpha * pk[k];
                gk[k] -= alpha * sums[k];
            }
        }
    }
}


/* CG for groups of atoms with a constant total charge (see above). The initial guess of
 * the charges and potentials is in x (native rows), on return x holds the solution.
 * order: extrapolation order of the initial guess
 * Returns the number of products with H. */
static int ACKS2_CG_Groups( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        rvec2 * const x, int order, real tol, cudaStream_t s )
{
    int i, k, nb, it, it_start, max_it, nh, conv, stop, first_dir;
    size_t ldv;
    real bnorm, thr, thr_g, sum_chi, rr, rr_est, ex2, rz, rz_new, pbp, alpha, beta, lambda_0;
    real *vq, *vv, *vr, *vz, *vp, *vy, *vbp, *vt, *vg, *ve;
    real *h_buf, *ginv, *q_ex, *gk, *wk, *pk, *lambda, *lambda_p, *sums;
    dim3 grid;
    charge_groups const * const groups = &system->q_groups;
    const int n = system->n;
    const int num_multi = groups->num_multi;
    /* multipliers of groups with more than one atom are unknowns */
    const int use_mult = (num_multi > 1) ? TRUE : FALSE;
    static int warned = 0;

    max_it = MAX( (int) control->cm_solver_max_iters, 1 );
    ldv = (size_t) MAX( system->total_cap, system->N );

    /* ten vectors of ldv reals in the room of five rvec2 vectors */
    ACKS2_Alloc( ldv, 5, 4 );
    vq = (real *) d_V;
    vv = vq + ldv;
    vr = vv + ldv;
    vz = vr + ldv;
    vp = vz + ldv;
    vy = vp + ldv;
    vbp = vy + ldv;
    vt = vbp + ldv;
    vg = vt + ldv;
    ve = vg + ldv;

    h_buf = (real *) scalloc( 8 * (num_multi + 1), sizeof(real), __FILE__, __LINE__ );
    ginv = h_buf;
    q_ex = ginv + num_multi + 1;
    gk = q_ex + num_multi + 1;
    wk = gk + num_multi + 1;
    pk = wk + num_multi + 1;
    lambda = pk + num_multi + 1;
    lambda_p = lambda + num_multi + 1;
    sums = lambda_p + num_multi + 1;

    ACKS2G_Set_Groups( system, control, s );

    for ( k = 0; k < num_multi; ++k )
    {
        lambda[k] = ACKS2_Extrap_Host( &hist_glam[4 * k],
                (use_mult == TRUE) ? MIN( order, 0 ) : order );
    }

    /* inverse diagonal of G for the groups with more than one atom */
    if ( use_mult == TRUE )
    {
        sCudaMemsetAsync( d_gval, 0, sizeof(real) * num_multi, s, __FILE__, __LINE__ );
        if ( n > 0 )
        {
            k_acks2g_diag <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xj, d_xv, d_xcnt, x_cap, d_gval, n );
            cudaCheckError( );
        }
        ACKS2G_Finish_Sums( system, control, data, sums, s );
        for ( k = 0; k < num_multi; ++k )
        {
            ginv[k] = (sums[k] > 0.0) ? 1.0 / sums[k] : 0.0;
        }
    }

    /* norm of the right-hand side: sums of chi^2, chi, and q0^2 */
    nb = (n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = 3;
    grid.z = 1;
    k_acks2e_start_sums <<< grid, ACKS2_RBS, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, x, n, d_part );
    cudaCheckError( );
    ACKS2E_Finish_Sums( control, data, nb, 3, 0, s );
    bnorm = h_out[1];
    sum_chi = h_out[2];
    ACKS2E_Dots( system, control, data, 1, d_q0, d_q0, NULL, NULL, NULL, NULL, s );
    bnorm = SQRT( bnorm + h_out[0] );
    if ( bnorm == 0.0 )
    {
        bnorm = 1.0;
    }
    thr = SQR( tol * bnorm );
    thr_g = SQR( ACKS2G_TOL ) * thr;

    /* start: charges of the initial guess, shifted to the total charge of each group */
    if ( n > 0 )
    {
        k_acks2g_start_q <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_grp, x, d_q0, vq, n );
        cudaCheckError( );
    }
    if ( num_multi > 0 )
    {
        ACKS2G_Sums( system, control, data, vq, sums, s );
        for ( k = 0; k < num_multi; ++k )
        {
            sums[k] = (groups->charge[k] - sums[k]) / groups->size[k];
        }
        ACKS2G_Upload( system, sums, s );
    }
    if ( n > 0 )
    {
        k_acks2g_shift_q <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_grp, d_gval, d_q0, vq, vt, n );
        cudaCheckError( );
    }

    /* v, and r = q0 - q + X (chi + v) */
    ACKS2E_Dist( system, control, data, workspace, mpi_data, vq, s );
    ACKS2E_Hmv( system, control, data, workspace, vq, vv, s );
    nh = 1;
    if ( num_multi > 0 )
    {
        ACKS2G_Upload( system, lambda, s );
    }
    if ( n > 0 )
    {
        k_acks2g_start_v <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, d_grp, d_gval, x, vv, n );
        cudaCheckError( );
    }
    ACKS2E_Dist( system, control, data, workspace, mpi_data, vv, s );
    if ( n > 0 )
    {
        k_acks2e_resid0 <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, d_xj, d_xv, d_xcnt, d_xdiag,
              x_cap, vt, vv, 0.0, vr, n );
        cudaCheckError( );
    }

    it = 0;
    conv = FALSE;
    stop = FALSE;

    while ( TRUE )
    {
        /* multipliers for the present charges (in v), with r */
        if ( use_mult == TRUE )
        {
            ACKS2G_Sums( system, control, data, vr, gk, s );
            for ( k = 0; k < num_multi; ++k )
            {
                gk[k] += q_ex[k];
            }
        }
        if ( n > 0 )
        {
            k_acks2g_solve_start <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xdiag, 1.0, vr, vg, vbp, n );
            cudaCheckError( );
        }
        ACKS2G_Solve( system, control, data, workspace, mpi_data, use_mult, ginv, gk,
                wk, pk, sums, thr_g, vg, vv, ve, vbp, vr, s );
        if ( use_mult == TRUE )
        {
            for ( k = 0; k < num_multi; ++k )
            {
                lambda[k] += wk[k];
            }
            ACKS2G_Upload( system, wk, s );
            if ( n > 0 )
            {
                k_acks2g_add <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, d_gval, vv, n );
                cudaCheckError( );
            }
        }

        /* The charges of the groups are shifted to the exact total charge at the end:
         * the shift (from q_ex) also counts for the stopping test. With one group, q_ex is
         * minus the sum of r, as the columns of X have sum 0. */
        ACKS2E_Dots( system, control, data, 2, vr, vr, vr, NULL, NULL, NULL, s );
        rr = h_out[0];
        if ( use_mult == TRUE )
        {
            ex2 = 0.0;
            for ( k = 0; k < num_multi; ++k )
            {
                ex2 += SQR( q_ex[k] ) / groups->size[k];
            }
        }
        else
        {
            ex2 = (num_multi == 1) ? SQR( h_out[1] ) / groups->size[0] : 0.0;
        }

        conv = (rr + ex2 <= thr) ? TRUE : FALSE;
        if ( conv == TRUE || stop == TRUE || it >= max_it )
        {
            break;
        }

        /* CG for the charges, with the multipliers eliminated */
        rz = 0.0;
        first_dir = TRUE;
        it_start = it;

        while ( it < max_it && it - it_start < ACKS2G_RESTART )
        {
            /* z = H r + x for the atoms with variable charge, and z = x for the others,
             * with G x = [X H r] */
            if ( n > 0 )
            {
                k_acks2g_mask <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, vr, vt, n );
                cudaCheckError( );
            }
            ACKS2E_Dist( system, control, data, workspace, mpi_data, vt, s );
            ACKS2E_Hmv( system, control, data, workspace, vt, vz, s );
            ++nh;
            if ( n > 0 )
            {
                k_acks2g_mask <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, vz, vz, n );
                cudaCheckError( );
            }
            ACKS2E_Dist( system, control, data, workspace, mpi_data, vz, s );
            ACKS2G_Xmv( system, control, data, (use_mult == TRUE) ? NULL : d_grp, NULL,
                    vz, vbp, s );
            if ( use_mult == TRUE )
            {
                ACKS2G_Sums( system, control, data, vbp, gk, s );
                for ( k = 0; k < num_multi; ++k )
                {
                    gk[k] = -1.0 * gk[k];
                }
            }
            if ( n > 0 )
            {
                k_acks2g_solve_start <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, d_xdiag, -1.0, vbp, vg, vbp, n );
                cudaCheckError( );
            }
            ACKS2G_Solve( system, control, data, workspace, mpi_data, use_mult, ginv, gk,
                    wk, pk, sums, thr_g, vg, vz, ve, vbp, NULL, s );
            if ( use_mult == TRUE )
            {
                ACKS2G_Upload( system, wk, s );
                if ( n > 0 )
                {
                    k_acks2g_add <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                        ( d_grp, d_gval, vz, n );
                    cudaCheckError( );
                }
            }

            /* r.z, r.r, and r.r of the atoms with variable charge */
            ACKS2E_Dots( system, control, data, 3, vr, vz, vr, vr, vt, vt, s );
            rz_new = h_out[0];
            rr = h_out[1];
            if ( use_mult == TRUE )
            {
                for ( k = 0; k < num_multi; ++k )
                {
                    rz_new += wk[k] * q_ex[k];
                }
            }
            if ( rr > thr && h_out[2] <= 0.25 * thr )
            {
                /* what is left is the error of the multipliers */
                ++it;
                break;
            }

            /* direction: charges y, multipliers, and v (p) */
            beta = (first_dir == TRUE) ? 0.0 : rz_new / rz;
            rz = rz_new;
            if ( first_dir == FALSE && n > 0 )
            {
                k_acks2e_update_p <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( beta, vz, vt, vp, vy, n, n );
                cudaCheckError( );
            }
            else if ( n > 0 )
            {
                sCudaMemcpyAsync( vp, vz, sizeof(real) * n, cudaMemcpyDeviceToDevice,
                        s, __FILE__, __LINE__ );
                sCudaMemcpyAsync( vy, vt, sizeof(real) * n, cudaMemcpyDeviceToDevice,
                        s, __FILE__, __LINE__ );
            }
            first_dir = FALSE;

            /* bp = y - X p; p.bp, r.bp, bp.bp */
            ACKS2E_Dist( system, control, data, workspace, mpi_data, vp, s );
            ACKS2G_Xmv( system, control, data, NULL, vy, vp, vbp, s );
            if ( use_mult == TRUE )
            {
                ACKS2G_Sums( system, control, data, vy, sums, s );
                for ( k = 0; k < num_multi; ++k )
                {
                    lambda_p[k] = wk[k] + beta * lambda_p[k];
                }
            }
            ACKS2E_Dots( system, control, data, 3, vp, vbp, vr, vbp, vbp, vbp, s );
            pbp = h_out[0];
            if ( use_mult == TRUE )
            {
                for ( k = 0; k < num_multi; ++k )
                {
                    pbp -= lambda_p[k] * sums[k];
                }
            }

            ++it;
            if ( rz == 0.0 || pbp == 0.0 )
            {
                /* no direction left */
                stop = TRUE;
                break;
            }
            alpha = rz / pbp;
            /* as in ACKS2_CG */
            rr_est = rr - 2.0 * alpha * h_out[1] + alpha * alpha * h_out[2];

            if ( n > 0 )
            {
                k_acks2e_update_x <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( alpha, vy, vp, vbp, vq, vv, vr, n );
                cudaCheckError( );
            }
            if ( use_mult == TRUE )
            {
                ex2 = 0.0;
                for ( k = 0; k < num_multi; ++k )
                {
                    q_ex[k] += alpha * sums[k];
                    lambda[k] += alpha * lambda_p[k];
                    ex2 += SQR( q_ex[k] ) / groups->size[k];
                }
            }

            if ( rr_est + ((use_mult == TRUE) ? ex2 : 0.0) <= thr )
            {
                ACKS2E_Dots( system, control, data, 2, vr, vr, vr, NULL, NULL, NULL, s );
                rr = h_out[0];
                if ( num_multi == 1 )
                {
                    ex2 = SQR( h_out[1] ) / groups->size[0];
                }
                conv = (rr + ex2 <= thr) ? TRUE : FALSE;
                if ( conv == TRUE )
                {
                    break;
                }
            }
        }

        if ( conv == TRUE )
        {
            break;
        }
    }

    if ( conv == FALSE )
    {
        if ( system->my_rank == MASTER_NODE && (warned < 10 || warned % 1000 == 0) )
        {
            fprintf( stderr, "[WARNING] ACKS2: CG did not converge in %d iterations (step %d, residual %.3e of the right-hand side)\n",
                    it, data->step, SQRT( MAX( rr + ex2, 0.0 ) ) / bnorm );
        }
        ++warned;
    }

    /* exact group charges */
    if ( num_multi > 0 )
    {
        ACKS2G_Sums( system, control, data, vq, sums, s );
        for ( k = 0; k < num_multi; ++k )
        {
            sums[k] = (groups->charge[k] - sums[k]) / groups->size[k];
        }
        ACKS2G_Upload( system, sums, s );
        if ( n > 0 )
        {
            k_acks2g_shift_q <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_gval, d_q0, vq, vt, n );
            cudaCheckError( );
        }
    }

    /* potentials u = -(chi + v) - lambda_0 with sum 0 */
    ACKS2E_Dots( system, control, data, 1, vv, NULL, NULL, NULL, NULL, NULL, s );
    lambda_0 = -(sum_chi + h_out[0]) / system->bigN;
    if ( n > 0 )
    {
        k_acks2e_solution <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, vq, vv, lambda_0, x, n );
        cudaCheckError( );
    }

    for ( k = 0; k < num_multi; ++k )
    {
        for ( i = 3; i > 0; --i )
        {
            hist_glam[4 * k + i] = hist_glam[4 * k + i - 1];
        }
        hist_glam[4 * k] = lambda[k] + lambda_0;
    }

    sfree( h_buf, __FILE__, __LINE__ );

    return nh;
}


#define ACKS2R_RED (0.03)
#define ACKS2R_FIN (0.5)
#define ACKS2R_MAX_CYCLES (100)
#define ACKS2R_RHO (3.0)
#define ACKS2R_SCALE (3)
#define ACKS2R_SCALE_START (5)
#define ACKS2R_SLOW (2)
#define ACKS2R_EXACT (50)
#define ACKS2R_TRUST (1.0e10)

GPU_HOST_DEVICE static inline real acks2r_extrap( real const * const h, int order )
{
    int k;
    real r, c;

    r = 0.0;
    c = order + 1;
    for ( k = 0; k <= order; ++k )
    {
        r += c * h[k];
        c *= -1.0 * (real) (order - k) / (real) (k + 2);
    }

    return r;
}

GPU_GLOBAL void k_acks2r_guess( reax_atom const * const my_atoms, int const * const grp,
        real const * const xfsum, real const * const q0, int order, real * const q,
        real * const w, int n )
{
    int k;
    real h[ACKS2R_HIST], val;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    for ( k = 0; k < 4; ++k )
    {
        h[k] = my_atoms[i].s[k];
    }
    for ( k = 1; k < 4; ++k )
    {
        h[3 + k] = my_atoms[i].t[k];
    }
    val = acks2r_extrap( h, (grp[i] < 0 && xfsum[i] < ACKS2_WEAK) ? MIN( order, 0 ) : order );

    q[i] = (grp[i] >= 0) ? val : q0[i];
    w[i] = (grp[i] >= 0) ? 0.0 : val;
}

GPU_GLOBAL void k_acks2r_start_sums( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, int const * const grp,
        real const * const q, real const * const q0, int n, real * const part )
{
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int i;
    real acc;
    const int y = blockIdx.y;

    acc = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        if ( y == 0 )
        {
            acc += (grp[i] >= 0) ? q[i] : 0.0;
        }
        else
        {
            acc += SQR( sbp[ my_atoms[i].type ].chi ) + SQR( q0[i] );
        }
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}

GPU_GLOBAL void k_acks2r_shift( int const * const rows, real shift, real * const q, int nr )
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if ( idx >= nr )
    {
        return;
    }

    q[ rows[idx] ] += shift;
}

GPU_GLOBAL void k_acks2r_compact_h( int single, int const * const rows, int const * const grp,
        reax_atom const * const my_atoms, single_body_parameters const * const sbp,
        int const * const h_start, int const * const h_end,
        int * const h_j, real * const h_val, int * const hcnt, int const * const first,
        int use_rows, acks2_ghost_rows R, real const * const q, real * const w, int nr, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int i, j, pj, base, cnt, keep, pos, start, end;
    lane_mask_t mask;
    real val, sum;
    float *row_val;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        return;
    }

    i = rows[idx];
    start = h_start[i];
    end = h_end[i];
    row_val = (float *) &h_val[start];
    cnt = 0;
    sum = 0.0;

    for ( base = start; base < end; base += WARP_SIZE )
    {
        pj = base + lane;
        keep = 0;
        j = 0;
        val = 0.0;

        if ( pj < end )
        {
            j = h_j[pj];
            val = h_val[pj];
            sum += val * q[j];
            keep = (grp[j] >= 0) ? 1 : 0;
            j = (first != NULL && j >= n) ? first[j] : j;
            if ( keep && use_rows == TRUE && j >= n )
            {
                acks2_ghost_append( R, single, j, i, val );
                keep = 0;
            }
        }

        __syncwarp( );
        mask = __ballot_sync( FULL_LANE_MASK, keep );

        if ( keep )
        {
            pos = cnt + LANE_POPC( mask & LANE_LT_MASK( lane ) );
            h_j[start + pos] = j;
            if ( single == TRUE )
            {
                row_val[pos] = (float) val;
            }
            else
            {
                h_val[start + pos] = val;
            }
        }
        __syncwarp( );

        cnt += LANE_POPC( mask );
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        w[i] = sbp[ my_atoms[i].type ].chi + sum;
        hcnt[i] = cnt;
    }
}

GPU_GLOBAL void k_acks2r_resid( int const * const xj, real const * const xv,
        int const * const xcnt, real const * const xdiag, int cap,
        real const * const q0, real const * const q, real const * const w,
        real * const r, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( i >= n )
    {
        return;
    }

    const size_t row = (size_t) i * cap;
    const int cnt = xcnt[i];

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        sum += xv[row + k] * w[ xj[row + k] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        r[i] = q0[i] - q[i] + sum + xdiag[i] * w[i];
    }
}

GPU_GLOBAL void k_acks2r_resid_sums( real const * const r, real const * const r_0,
        real const * const w, int n, real * const part )
{
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int i;
    real acc;
    const int y = blockIdx.y;

    acc = 0.0;
    for ( i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x )
    {
        if ( y < 2 )
        {
            acc += r[i] * ((y == 0) ? r[i] : r_0[i]);
        }
        else
        {
            acc += (y == 2) ? r[i] : w[i];
        }
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}

GPU_GLOBAL void k_acks2r_cycle( real omega, real * const r, real * const w, real * const q,
        real * const r_0, real * const w_0, real * const q_0, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( omega != 1.0 )
    {
        r[i] = r_0[i] + omega * (r[i] - r_0[i]);
        w[i] = w_0[i] + omega * (w[i] - w_0[i]);
        q[i] = q_0[i] + omega * (q[i] - q_0[i]);
    }
    r_0[i] = r[i];
    w_0[i] = w[i];
    q_0[i] = q[i];
}

GPU_GLOBAL void k_acks2r_dots( int const * const rows, real const * const r,
        real const * const z, real const * const bz, real const * const p,
        real const * const bp, int nr, real * const part )
{
    typedef cub::BlockReduce<double, ACKS2_RBS> BlockReduce;
    __shared__ BlockReduce::TempStorage temp;
    int idx;
    real acc;
    const int y = blockIdx.y;
    real const * const a = (y == 0 || y == 1 || y == 3 || y == 8) ? r
        : ((y == 2 || y == 5) ? z : ((y == 4 || y == 9) ? bz : ((y == 10) ? bp : p)));
    real const * const b = (y == 0) ? z
        : ((y == 1) ? r : ((y == 2 || y == 3 || y == 4 || y == 6) ? bz : bp));

    acc = 0.0;
    for ( idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nr; idx += gridDim.x * blockDim.x )
    {
        acc += a[ rows[idx] ] * b[ rows[idx] ];
    }

    acc = BlockReduce( temp ).Sum( acc );

    if ( threadIdx.x == 0 )
    {
        part[(size_t) y * gridDim.x + blockIdx.x] = acc;
    }
}

GPU_GLOBAL void k_acks2r_hmv( int single, int const * const rows, int const * const h_start,
        int const * const hcnt, int const * const h_j, real const * const h_val,
        acks2_ghost_rows R, int num_g, real const * const r, real * const z, int nr )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        acks2_ghost_product( R, num_g, single, thread_id - nr * WARP_SIZE, NULL, r, z );
        return;
    }

    const int i = rows[idx];
    const int start = h_start[i];
    const int cnt = hcnt[i];
    float const * const row_val = (float const *) &h_val[start];

    sum = 0.0;
    if ( single == TRUE )
    {
        for ( k = lane; k < cnt; k += WARP_SIZE )
        {
            sum += (double) row_val[k] * r[ h_j[start + k] ];
        }
    }
    else
    {
        for ( k = lane; k < cnt; k += WARP_SIZE )
        {
            sum += h_val[start + k] * r[ h_j[start + k] ];
        }
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        z[i] = sum;
    }
}

GPU_GLOBAL void k_acks2r_average_1( int const * const rows, int const * const xfj,
        float const * const xf, int2 const * const xfcnt, real const * const xdiag, int cap,
        real const * const scale, real const * const z, real * const d, int nr )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        return;
    }

    const int i = rows[idx];
    const size_t last = (size_t) i * cap + cap - 1;
    const int cnt = xfcnt[i].y;

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        sum += (double) xf[last - k] * z[ xfj[last - k] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        d[i] = (xdiag[i] < 0.0) ? -1.0 * scale[i] * sum / xdiag[i] : 0.0;
    }
}

GPU_GLOBAL void k_acks2r_average_1g( int const * const grp, real const * const xdiag,
        real const * const scale, real const * const g, real * const z, real * const d, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] < 0 )
    {
        d[i] = (xdiag[i] < 0.0) ? -1.0 * scale[i] * g[i] / xdiag[i] : 0.0;
    }
    else
    {
        d[i] = 0.0;
        if ( z != NULL )
        {
            z[i] = 0.0;
        }
    }
}

GPU_GLOBAL void k_acks2r_average_2( int const * const rows, int const * const xfj,
        float const * const xf, int2 const * const xfcnt, real const * const xdiag, int cap,
        real const * const scale, real const * const d, real * const z, int nr )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        return;
    }

    const int i = rows[idx];
    const size_t row = (size_t) i * cap;
    const int cnt = xfcnt[i].x;

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        sum += (double) xf[row + k] * d[ xfj[row + k] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        sum = (xdiag[i] < 0.0) ? -1.0 * ACKS2R_RHO * sum / xdiag[i] : 0.0;
        z[i] = scale[i] * (d[i] + sum);
    }
}

GPU_GLOBAL void k_acks2r_weight( int const * const grp, real const * const xdiag,
        real const * const scale, real * const weight, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    weight[i] = (grp[i] < 0 && xdiag[i] < 0.0) ? -1.0 * ACKS2R_RHO * scale[i] / xdiag[i] : 0.0;
}

GPU_GLOBAL void k_acks2r_ghost_rows( int const * const rows, int const * const xfj,
        float const * const xf, int2 const * const xfcnt, int cap, acks2_ghost_rows R,
        int nr, int n )
{
    int k;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;

    if ( idx >= nr )
    {
        return;
    }

    const int i = rows[idx];
    const size_t row = (size_t) i * cap;
    const int cnt = xfcnt[i].x;

    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        if ( xfj[row + k] >= n )
        {
            acks2_ghost_append( R, TRUE, xfj[row + k], i, xf[row + k] );
        }
    }
}

GPU_GLOBAL void k_acks2r_average_2_sums( int const * const rows, int const * const xfj,
        float const * const xf, int2 const * const xfcnt, int cap, acks2_ghost_rows R,
        real const * const scale, real const * const weight, real const * const d,
        real * const z, int nr, int n )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int j, k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        acks2_ghost_product( R, R.num, TRUE, thread_id - nr * WARP_SIZE, weight, d, z );
        return;
    }

    const int i = rows[idx];
    const size_t row = (size_t) i * cap;
    const int cnt = xfcnt[i].x;

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        j = xfj[row + k];
        if ( j < n )
        {
            sum += (double) xf[row + k] * d[j];
        }
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        z[i] = scale[i] * d[i] + weight[i] * sum;
    }
}

GPU_GLOBAL void k_acks2r_pair( real const * const a, real const * const b, rvec2 * const x,
        int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = a[i];
    x[i][1] = b[i];
}

GPU_GLOBAL void k_acks2r_unpair( rvec2 const * const x, real * const a, real * const b,
        int n, int N )
{
    const int i = n + blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    a[i] = x[i][0];
    b[i] = x[i][1];
}

GPU_GLOBAL void k_acks2r_scale( int const * const rows, real const * const sums,
        real * const scale, int nr )
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if ( idx >= nr )
    {
        return;
    }

    const int i = rows[idx];

    if ( sums == NULL )
    {
        scale[i] = 1.0;
    }
    else if ( sums[i] > 0.0 )
    {
        scale[i] /= SQRT( sums[i] );
    }
}

GPU_GLOBAL void k_acks2r_xmv( int const * const rows, int const * const xfj,
        float const * const xf, int2 const * const xfcnt, real const * const xdiag, int cap,
        real const * const y, real const * const p, real * const bp, int nr )
{
    extern __shared__ cub::WarpReduce<double>::TempStorage temp_storage[];
    int k;
    real sum;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = thread_id / WARP_SIZE;
    const int lane = thread_id % WARP_SIZE;
    const int wb = threadIdx.x / WARP_SIZE;

    if ( idx >= nr )
    {
        return;
    }

    const int i = rows[idx];
    const size_t row = (size_t) i * cap;
    const int cnt = xfcnt[i].x;

    sum = 0.0;
    for ( k = lane; k < cnt; k += WARP_SIZE )
    {
        sum += (double) xf[row + k] * p[ xfj[row + k] ];
    }

    sum = cub::WarpReduce<double>(temp_storage[wb]).Sum( sum );

    if ( lane == 0 )
    {
        bp[i] = ((y != NULL) ? y[i] : 0.0) - (sum + xdiag[i] * p[i]);
    }
}

GPU_GLOBAL void k_acks2r_correct( int const * const grp, real const * const z,
        real const * const bp, real * const w, real * const r, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( grp[i] < 0 )
    {
        w[i] += z[i];
    }
    else
    {
        r[i] -= bp[i];
    }
}

GPU_GLOBAL void k_acks2r_update( int const * const grp, real alpha, real beta,
        real const * const z, real const * const bz, real * const p, real * const y,
        real * const bp, real * const q, real * const w, real * const r, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    p[i] = (beta != 0.0) ? z[i] + beta * p[i] : z[i];
    w[i] += alpha * p[i];

    if ( grp[i] >= 0 )
    {
        y[i] = (beta != 0.0) ? r[i] + beta * y[i] : r[i];
        bp[i] = (beta != 0.0) ? bz[i] + beta * bp[i] : bz[i];
        q[i] += alpha * y[i];
        r[i] -= alpha * bp[i];
    }
}

GPU_GLOBAL void k_acks2r_store( reax_atom * const my_atoms, int const * const grp,
        real const * const q, real const * const w, real shift, real lambda_0,
        rvec2 * const x, int n )
{
    int k;
    real q_i;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    q_i = (grp[i] >= 0) ? q[i] + shift : q[i];
    x[i][0] = q_i;
    x[i][1] = -1.0 * w[i] - lambda_0;

    for ( k = 3; k > 1; --k )
    {
        my_atoms[i].t[k] = my_atoms[i].t[k - 1];
    }
    my_atoms[i].t[1] = my_atoms[i].s[3];
    for ( k = 3; k > 0; --k )
    {
        my_atoms[i].s[k] = my_atoms[i].s[k - 1];
    }
    my_atoms[i].s[0] = (grp[i] >= 0) ? q_i : w[i];

    my_atoms[i].t[0] = x[i][1];
    my_atoms[i].q = q_i;
}

static int ACKS2R_Used( reax_system const * const system )
{
    return (system->q_groups.active == TRUE && system->q_groups.num_multi == 1
            && system->q_groups.size[0] < system->bigN) ? TRUE : FALSE;
}

static void ACKS2R_Dist_Pair( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, real * const a,
        real * const b, rvec2 * const x, cudaStream_t s )
{
    const int bs = control->gpu_block_size;
#if defined(LOG_PERFORMANCE)
    real time;

    time = Get_Time( );
#endif

    if ( system->n > 0 )
    {
        k_acks2r_pair <<< control->blocks_n, bs, 0, s >>>
            ( a, b, x, system->n );
        cudaCheckError( );
    }
    ACKS2_Dist( system, control, workspace, mpi_data, x, s );
    if ( system->N > system->n )
    {
        k_acks2r_unpair <<< (system->N - system->n + bs - 1) / bs, bs, 0, s >>>
            ( x, a, b, system->n, system->N );
        cudaCheckError( );
    }

#if defined(LOG_PERFORMANCE)
    Update_Timing_Info( &time, &data->timing.cm_solver_comm );
#endif
}

static void ACKS2R_Scale( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, int steps,
        real * const scale, real * const d, real * const sums, real * const q,
        rvec2 * const x, cudaStream_t s )
{
    int k;
    const int blocks_e = (xf_num_e + control->gpu_block_size - 1) / control->gpu_block_size;

    if ( xf_num_e > 0 )
    {
        k_acks2r_scale <<< blocks_e, control->gpu_block_size, 0, s >>>
            ( d_rows_e, NULL, scale, xf_num_e );
        cudaCheckError( );
    }

    for ( k = 0; k < steps; ++k )
    {
        if ( system->n > 0 )
        {
            k_acks2r_average_1g <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xfdiag, scale, d_xfsum, NULL, d, system->n );
            cudaCheckError( );
        }
        if ( k == 0 && q != NULL )
        {
            ACKS2R_Dist_Pair( system, control, data, workspace, mpi_data, q, d, x, s );
        }
        else
        {
            ACKS2E_Dist( system, control, data, workspace, mpi_data, d, s );
        }
        if ( xf_num_e > 0 )
        {
            k_acks2r_average_2 <<< ACKS2R_Blocks( control, xf_num_e ), control->gpu_block_size,
                               ACKS2R_Shared( control ), s >>>
                ( d_rows_e, d_xfj, d_xf, d_xfcnt, d_xfdiag, xf_cap, scale, d, sums, xf_num_e );
            cudaCheckError( );
            k_acks2r_scale <<< blocks_e, control->gpu_block_size, 0, s >>>
                ( d_rows_e, sums, scale, xf_num_e );
            cudaCheckError( );
        }
    }
}

static void ACKS2R_Potentials( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, int exact, real thr,
        real const * const scale, real const * const r, real * const z, real * const d,
        real * const g, real * const xe, cudaStream_t s )
{
    real dummy[2];
    const int n = system->n;

    if ( exact == TRUE )
    {
        if ( r == NULL )
        {
            if ( n > 0 )
            {
                k_acks2g_mask <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, z, z, n );
                cudaCheckError( );
            }
            ACKS2E_Dist( system, control, data, workspace, mpi_data, z, s );
            ACKS2G_Xmv( system, control, data, d_grp, NULL, z, g, s );
        }
        else
        {
            sCudaMemsetAsync( z, 0, sizeof(real) * n, s, __FILE__, __LINE__ );
        }
        if ( n > 0 )
        {
            k_acks2g_solve_start <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xdiag, (r != NULL) ? 1.0 : -1.0, (r != NULL) ? r : g, g, xe, n );
            cudaCheckError( );
        }
        ACKS2G_Solve( system, control, data, workspace, mpi_data, FALSE, NULL, NULL,
                &dummy[0], &dummy[1], NULL, thr, g, z, d, xe, NULL, s );
        return;
    }

    if ( r != NULL )
    {
        if ( n > 0 )
        {
            k_acks2r_average_1g <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xfdiag, scale, r, z, d, n );
            cudaCheckError( );
        }
    }
    else
    {
        ACKS2E_Dist( system, control, data, workspace, mpi_data, z, s );
        if ( xf_num_e > 0 )
        {
            k_acks2r_average_1 <<< ACKS2R_Blocks( control, xf_num_e ), control->gpu_block_size,
                               ACKS2R_Shared( control ), s >>>
                ( d_rows_e, d_xfj, d_xf, d_xfcnt, d_xfdiag, xf_cap, scale, z, d, xf_num_e );
            cudaCheckError( );
        }
    }

    ACKS2E_Dist( system, control, data, workspace, mpi_data, d, s );
    if ( xf_num_e > 0 )
    {
        k_acks2r_average_2 <<< ACKS2R_Blocks( control, xf_num_e ), control->gpu_block_size,
                           ACKS2R_Shared( control ), s >>>
            ( d_rows_e, d_xfj, d_xf, d_xfcnt, d_xfdiag, xf_cap, scale, d, z, xf_num_e );
        cudaCheckError( );
    }
}

static void ACKS2R_Potentials_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        mpi_datatypes * const mpi_data, real const * const scale, real const * const weight,
        real const * const r, real * const z, real * const d, cudaStream_t s )
{
    if ( r != NULL && system->n > 0 )
    {
        k_acks2r_average_1g <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( d_grp, d_xfdiag, scale, r, z, d, system->n );
        cudaCheckError( );
        if ( system->N > system->n )
        {
            sCudaMemsetAsync( z + system->n, 0, sizeof(real) * (system->N - system->n), s,
                    __FILE__, __LINE__ );
        }
    }
    if ( xf_num_e > 0 )
    {
        if ( r == NULL )
        {
            k_acks2r_average_1 <<< ACKS2R_Blocks( control, xf_num_e ), control->gpu_block_size,
                               ACKS2R_Shared( control ), s >>>
                ( d_rows_e, d_xfj, d_xf, d_xfcnt, d_xfdiag, xf_cap, scale, z, d, xf_num_e );
            cudaCheckError( );
        }
        k_acks2r_average_2_sums <<< ACKS2_Blocks_Ghost( control, xf_num_e, d_gr[1].num ),
                                control->gpu_block_size, ACKS2R_Shared( control ), s >>>
            ( d_rows_e, d_xfj, d_xf, d_xfcnt, xf_cap, d_gr[1], scale, weight, d, z,
              xf_num_e, system->n );
        cudaCheckError( );
    }

    ACKS2E_Sum_Ghosts( system, control, data, mpi_data, 1, z, s );
}

static void ACKS2R_Xmv( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data, int exact, int current,
        real const * const y, real * const p, real * const bp, cudaStream_t s )
{
    if ( current == FALSE )
    {
        ACKS2E_Dist( system, control, data, workspace, mpi_data, p, s );
    }

    if ( exact == TRUE )
    {
        ACKS2G_Xmv( system, control, data, NULL, y, p, bp, s );
    }
    else if ( xf_num_a > 0 )
    {
        k_acks2r_xmv <<< ACKS2R_Blocks( control, xf_num_a ), control->gpu_block_size,
                     ACKS2R_Shared( control ), s >>>
            ( d_rows_a, d_xfj, d_xf, d_xfcnt, d_xfdiag, xf_cap, y, p, bp, xf_num_a );
        cudaCheckError( );
    }
}

static void ACKS2R_Dots( control_params const * const control, simulation_data * const data,
        int first, real const * const r, real const * const z, real const * const bz,
        real const * const p, real const * const bp, cudaStream_t s )
{
    int nb;
    dim3 grid;
    const int nd = (first == TRUE) ? 5 : 11;

    nb = (xf_num_a + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = nd;
    grid.z = 1;

    k_acks2r_dots <<< grid, ACKS2_RBS, 0, s >>>
        ( d_rows_a, r, z, bz, p, bp, xf_num_a, d_part );
    cudaCheckError( );

    ACKS2E_Finish_Sums( control, data, nb, nd, 0, s );
}

static void ACKS2R_Resid_Sums( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        real const * const r, real const * const r_0, real const * const w, cudaStream_t s )
{
    int nb;
    dim3 grid;

    nb = (system->n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = 4;
    grid.z = 1;

    k_acks2r_resid_sums <<< grid, ACKS2_RBS, 0, s >>>
        ( r, r_0, w, system->n, d_part );
    cudaCheckError( );

    ACKS2E_Finish_Sums( control, data, nb, 4, 0, s );
}

static int ACKS2_CG_Reduced( reax_system const * const system,
        control_params const * const control, simulation_data * const data,
        storage * const workspace, mpi_datatypes * const mpi_data,
        rvec2 * const x, int order, real tol, cudaStream_t s )
{
    int nb, nh, it, max_it, cycle, slow, conv, exact, single, sums, fast;
    size_t ldv;
    real thr, thr_g, thr_c, bnorm, shift, lambda_0, omega, tmp;
    real rt, rt_0, rt_1, sum_r, sum_r0, sum_w, sum_w0;
    real rr, rr_est, rz, rz_new, pbp, rbp, bpbp, alpha, beta;
    real *vq, *vw, *vr, *vz, *vbz, *vp, *vy, *vbp, *vg, *vd, *vscale, *vr0, *vw0, *vq0;
    real *vweight;
    dim3 grid;
    charge_groups const * const groups = &system->q_groups;
    sparse_matrix * const H = &workspace->d_workspace->H;
    const int n = system->n;
    static int warned = 0;
    static int exact_left = 0;

    if ( xf_h_full != TRUE )
    {
        fprintf( stderr, "[ERROR] p%d: ACKS2: the charge matrix was not built for this step. Terminating...\n",
                system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    max_it = MAX( (int) control->cm_solver_max_iters, 1 );
    ldv = (size_t) MAX( system->total_cap, system->N );

    ACKS2_Alloc( ldv, 7, 11 );
    vq = (real *) d_V;
    vw = vq + ldv;
    vr = vw + ldv;
    vz = vr + ldv;
    vbz = vz + ldv;
    vp = vbz + ldv;
    vy = vp + ldv;
    vbp = vy + ldv;
    vg = vbp + ldv;
    vd = vg + ldv;
    vscale = vd + ldv;
    vr0 = vscale + ldv;
    vw0 = vr0 + ldv;
    vq0 = vw0 + ldv;
    sCudaCheckMalloc( (void **) &d_hcnt, &hcnt_size,
            sizeof(int) * MAX( system->local_cap, MAX( n, 1 ) ), __FILE__, __LINE__ );

    if ( n > 0 )
    {
        k_acks2r_guess <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, d_grp, d_xfsum, d_q0, order, vq, vw, n );
        cudaCheckError( );
    }
    nb = (n + ACKS2_RBS - 1) / ACKS2_RBS;
    nb = MAX( MIN( nb, ACKS2_RMAXB ), 1 );
    grid.x = nb;
    grid.y = 2;
    grid.z = 1;
    k_acks2r_start_sums <<< grid, ACKS2_RBS, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, d_grp, vq, d_q0, n, d_part );
    cudaCheckError( );
    h_out[2] = (h_xmax[2] != 0) ? 1.0 : 0.0;
    ACKS2E_Finish_Sums( control, data, nb, 2, 1, s );
    shift = (groups->charge[0] - h_out[0]) / groups->size[0];
    bnorm = (h_out[1] > 0.0) ? SQRT( h_out[1] ) : 1.0;
    thr = SQR( tol * bnorm );
    thr_g = SQR( ACKS2G_TOL ) * thr;

    exact = (exact_left > 0) ? TRUE : FALSE;
    exact_left = MAX( exact_left - 1, 0 );
    sums = ACKS2_Sums_Setup( system, control, mpi_data, (h_out[2] > 0.0) ? TRUE : FALSE, s );
    vweight = vg;

    single = (order >= 2) ? TRUE : FALSE;
    if ( xf_num_a > 0 )
    {
        k_acks2r_shift <<< (xf_num_a + control->gpu_block_size - 1) / control->gpu_block_size,
                       control->gpu_block_size, 0, s >>>
            ( d_rows_a, shift, vq, xf_num_a );
        cudaCheckError( );
    }
    if ( sums == TRUE )
    {
        ACKS2R_Scale( system, control, data, workspace, mpi_data,
                (single == TRUE) ? ACKS2R_SCALE : ACKS2R_SCALE_START, vscale, vd, vz, vq, x, s );
    }
    else
    {
        ACKS2E_Dist( system, control, data, workspace, mpi_data, vq, s );
    }
    if ( xf_num_a > 0 )
    {
        k_acks2r_compact_h <<< ACKS2R_Blocks( control, xf_num_a ), control->gpu_block_size,
                           ACKS2R_Shared( control ), s >>>
            ( single, d_rows_a, d_grp, system->d_my_atoms, system->reax_param.d_sbp,
              H->start, H->end, H->j, H->val, d_hcnt, ACKS2_First( ), sums, d_gr[0], vq, vw,
              xf_num_a, n );
        cudaCheckError( );
    }
    if ( sums == TRUE && xf_num_e > 0 && d_gr[1].num > 0 )
    {
        k_acks2r_ghost_rows <<< ACKS2R_Blocks( control, xf_num_e ), control->gpu_block_size,
                            0, s >>>
            ( d_rows_e, d_xfj, d_xf, d_xfcnt, xf_cap, d_gr[1], xf_num_e, n );
        cudaCheckError( );
    }
    xf_h_full = FALSE;
    nh = 1;

    if ( sums == TRUE )
    {
        if ( n > 0 )
        {
            k_acks2r_weight <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, d_xfdiag, vscale, vweight, n );
            cudaCheckError( );
        }
        ACKS2R_Dist_Pair( system, control, data, workspace, mpi_data, vw, vweight, x, s );
    }
    else
    {
        ACKS2R_Scale( system, control, data, workspace, mpi_data,
                (single == TRUE) ? ACKS2R_SCALE : ACKS2R_SCALE_START, vscale, vd, vz, NULL, NULL, s );
    }

    slow = 0;
    rt_0 = 0.0;
    sum_r0 = 0.0;
    sum_w0 = 0.0;

    for ( cycle = 0; TRUE; ++cycle )
    {
        if ( cycle > 0 || sums == FALSE )
        {
            ACKS2E_Dist( system, control, data, workspace, mpi_data, vw, s );
        }
        if ( n > 0 )
        {
            k_acks2r_resid <<< control->blocks_warp_n, control->gpu_block_size,
                           ACKS2R_Shared( control ), s >>>
                ( d_xj, d_xv, d_xcnt, d_xdiag, x_cap, d_q0, vq, vw, vr, n );
            cudaCheckError( );
        }
        ACKS2R_Resid_Sums( system, control, data, vr, (cycle > 0) ? vr0 : vr, vw, s );
        rt = h_out[0];
        rt_1 = h_out[1];
        sum_r = h_out[2];
        sum_w = h_out[3];

        conv = (rt + SQR( sum_r ) / groups->size[0] <= thr) ? TRUE : FALSE;

        omega = 1.0;
        if ( cycle > 0 && conv == FALSE )
        {
            tmp = rt_0 - 2.0 * rt_1 + rt;
            if ( tmp > 0.0 )
            {
                omega = (rt_0 - rt_1) / tmp;
                rt = MAX( rt_0 + omega * (2.0 * (rt_1 - rt_0) + omega * tmp), 0.0 );
                sum_r = sum_r0 + omega * (sum_r - sum_r0);
                sum_w = sum_w0 + omega * (sum_w - sum_w0);
                conv = (rt + SQR( sum_r ) / groups->size[0] <= thr) ? TRUE : FALSE;
            }
        }
        if ( n > 0 && (conv == FALSE || omega != 1.0) )
        {
            k_acks2r_cycle <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( omega, vr, vw, vq, vr0, vw0, vq0, n );
            cudaCheckError( );
        }
        if ( omega != 1.0 && rt_0 > ACKS2R_TRUST * thr )
        {
            ACKS2R_Resid_Sums( system, control, data, vr, vr, vw, s );
            rt = h_out[0];
            sum_r = h_out[2];
            sum_w = h_out[3];
            conv = (rt + SQR( sum_r ) / groups->size[0] <= thr) ? TRUE : FALSE;
        }
        if ( cycle > 0 && conv == FALSE && rt > 0.25 * rt_0 )
        {
            ++slow;
            if ( slow >= ACKS2R_SLOW && exact == FALSE )
            {
                exact = TRUE;
                exact_left = ACKS2R_EXACT;
            }
        }
        if ( conv == TRUE || nh >= max_it || cycle >= ACKS2R_MAX_CYCLES )
        {
            break;
        }
        rt_0 = rt;
        sum_r0 = sum_r;
        sum_w0 = sum_w;

        fast = (sums == TRUE && exact == FALSE) ? TRUE : FALSE;

        if ( fast == TRUE )
        {
            ACKS2R_Potentials_Sums( system, control, data, mpi_data, vscale, vweight, vr, vz,
                    vd, s );
        }
        else
        {
            ACKS2R_Potentials( system, control, data, workspace, mpi_data, exact, thr_g, vscale,
                    vr, vz, vd, vg, vbz, s );
        }
        ACKS2R_Xmv( system, control, data, workspace, mpi_data, exact, fast, NULL, vz, vbz, s );
        if ( n > 0 )
        {
            k_acks2r_correct <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                ( d_grp, vz, vbz, vw, vr, n );
            cudaCheckError( );
        }

        rz = 0.0;
        thr_c = 0.0;

        for ( it = 0; it < ACKS2G_RESTART && nh < max_it; ++it )
        {
            if ( sums == FALSE )
            {
                ACKS2E_Dist( system, control, data, workspace, mpi_data, vr, s );
            }
            if ( xf_num_a > 0 )
            {
                const int num_g = (sums == TRUE) ? d_gr[0].num : 0;

                k_acks2r_hmv <<< ACKS2_Blocks_Ghost( control, xf_num_a, num_g ),
                             control->gpu_block_size, ACKS2R_Shared( control ), s >>>
                    ( single, d_rows_a, H->start, d_hcnt, H->j, H->val, d_gr[0], num_g,
                      vr, vz, xf_num_a );
                cudaCheckError( );
            }
            ++nh;
            if ( sums == TRUE )
            {
                ACKS2E_Sum_Ghosts( system, control, data, mpi_data, 0, vz, s );
            }
            if ( fast == TRUE )
            {
                ACKS2R_Potentials_Sums( system, control, data, mpi_data, vscale, vweight, NULL,
                        vz, vd, s );
            }
            else
            {
                ACKS2R_Potentials( system, control, data, workspace, mpi_data, exact, thr_g,
                        vscale, NULL, vz, vd, vg, vbz, s );
            }

            ACKS2R_Xmv( system, control, data, workspace, mpi_data, exact, fast, vr, vz, vbz, s );
            ACKS2R_Dots( control, data, (it == 0) ? TRUE : FALSE, vr, vz, vbz, vp, vbp, s );
            rz_new = h_out[0];
            rr = h_out[1];
            if ( it == 0 )
            {
                thr_c = SQR( ACKS2R_FIN ) * thr;
                if ( exact == FALSE )
                {
                    thr_c = MAX( SQR( ACKS2R_RED ) * rr, thr_c );
                }
            }
            if ( rr <= thr_c || rz_new == 0.0 )
            {
                break;
            }

            pbp = h_out[2];
            rbp = h_out[3];
            bpbp = h_out[4];
            beta = 0.0;
            if ( it > 0 )
            {
                beta = rz_new / rz;
                pbp += beta * (h_out[5] + h_out[6] + beta * h_out[7]);
                rbp += beta * h_out[8];
                bpbp += beta * (2.0 * h_out[9] + beta * h_out[10]);
            }
            rz = rz_new;
            if ( pbp == 0.0 )
            {
                break;
            }
            alpha = rz / pbp;
            rr_est = rr - 2.0 * alpha * rbp + alpha * alpha * bpbp;

            if ( n > 0 )
            {
                k_acks2r_update <<< control->blocks_n, control->gpu_block_size, 0, s >>>
                    ( d_grp, alpha, beta, vz, vbz, vp, vy, vbp, vq, vw, vr, n );
                cudaCheckError( );
            }

            if ( rr_est <= thr_c )
            {
                break;
            }
        }
    }

    if ( conv == FALSE )
    {
        if ( system->my_rank == MASTER_NODE && (warned < 10 || warned % 1000 == 0) )
        {
            fprintf( stderr, "[WARNING] ACKS2: CG did not converge in %d iterations (step %d, residual %.3e of the right-hand side)\n",
                    nh, data->step, SQRT( rt ) / bnorm );
        }
        ++warned;
    }

    shift = sum_r / groups->size[0];
    lambda_0 = -1.0 * sum_w / system->bigN;
    if ( n > 0 )
    {
        k_acks2r_store <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, d_grp, vq, vw, shift, lambda_0, x, n );
        cudaCheckError( );
    }

    return nh;
}

/* reference charges of the native atoms for the polarization energy, NULL if all atoms
 * have the same one (the sum of the potentials is 0) */
real const * GPU_ACKS2_Reference_Charges( reax_system const * const system,
        control_params const * const control, cudaStream_t s )
{
    if ( system->q_groups.active == FALSE )
    {
        return NULL;
    }

    ACKS2G_Set_Groups( system, control, s );

    return d_q0;
}


static void ACKS2_Check_Settings( reax_system const * const system,
        control_params const * const control )
{
    if ( control->cm_solver_type != GMRES_S && control->cm_solver_type != GMRES_H_S
            && control->cm_solver_type != CG_S && control->cm_solver_type != BiCGStab_S )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[ERROR] ACKS2 on GPUs: set cm_solver_type 2 (CG with the potentials eliminated), 0 (GMRES) or 4 (BiCGStab). Terminating...\n" );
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
    if ( (control->cm_solver_type == GMRES_S || control->cm_solver_type == GMRES_H_S)
            && control->cm_solver_restart > ACKS2_KMAX && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[INFO] ACKS2 on GPUs: cm_solver_restart %u is reduced to %d\n",
                control->cm_solver_restart, ACKS2_KMAX );
    }
}


/* ACKS2 charges of the native and ghost atoms; the potentials go to t[0] of the atom
 * records (used by GPU_ACKS2_Forces and the polarization energy) */
/* charge and potential of the ghost atoms from their owners (d_x holds the native
 * rows). Several ranks: every rank takes part in the exchange, also one without ghost
 * atoms (version 3.7.3). */
static void ACKS2_Ghosts( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    int blocks;

    blocks = (system->N - system->n + control->gpu_block_size - 1) / control->gpu_block_size;

    if ( control->nprocs == 1 && gpu_ghost_src_ok == TRUE )
    {
        if ( system->N > system->n )
        {
            k_acks2_ghosts_self <<< blocks, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, gpu_ghost_src, system->n, system->N );
            cudaCheckError( );
        }
    }
    else if ( control->nprocs > 1 || system->N > system->n )
    {
        GPU_Dist_Rvec2( system, control, workspace, mpi_data, d_x, s );

        if ( system->N > system->n )
        {
            k_acks2_ghosts <<< blocks, control->gpu_block_size, 0, s >>>
                ( system->d_my_atoms, d_x, system->n, system->N );
            cudaCheckError( );
        }
    }
}


/* charges and potentials of the native atoms into x (steps without a charge solve) */
GPU_GLOBAL void k_acks2_pack( reax_atom const * const my_atoms, rvec2 * const x, int n )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    x[i][0] = my_atoms[i].q;
    x[i][1] = my_atoms[i].t[0];
}


/* steps without a charge solve (charge_freq > 1): the ghost atoms, rebuilt at a new
 * neighbor list, get the charges and potentials of their owners again, which the
 * ACKS2 forces read (version 3.7.3; before, the potentials of ghost atoms were 0 there) */
void GPU_ACKS2_Ghosts( reax_system const * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    size_t ldv;

    ldv = (size_t) MAX( system->total_cap, system->N );
    sCudaCheckMalloc( (void **) &d_x, &x_size, sizeof(rvec2) * ldv, __FILE__, __LINE__ );

    if ( system->n > 0 )
    {
        k_acks2_pack <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, d_x, system->n );
        cudaCheckError( );
    }

    ACKS2_Ghosts( system, control, workspace, mpi_data, s );
}


void GPU_ACKS2( reax_system const * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes * const mpi_data, cudaStream_t s )
{
    int i, iters, order, reduced;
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
    sCudaCheckMalloc( (void **) &d_x, &x_size, sizeof(rvec2) * ldv, __FILE__, __LINE__ );

    /* initial guess from the last solutions, with at most the order that the stored
     * solutions of this run carry (with zeros in the history, cubic extrapolation in
     * steps 1-3 gave a worse guess than none) */
    if ( data->step - data->prev_steps == 0 )
    {
        hist_n = 0;
    }
    reduced = ACKS2R_Used( system );
    order = MIN( (int) control->cm_init_guess_extrap1, (reduced == TRUE) ? ACKS2R_HIST - 1 : 3 );
    order = MIN( order, hist_n - 1 );
    if ( system->n > 0 && reduced == FALSE )
    {
        k_acks2_guess <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, (system->q_groups.active == TRUE) ? d_grp : NULL,
              (system->q_groups.num_multi > 1) ? NULL : d_xfsum,
              order, d_x, system->n );
        cudaCheckError( );
    }
    xm[0] = ACKS2_Extrap_Host( hist_mu, order );
    xm[1] = ACKS2_Extrap_Host( hist_lam, order );

    if ( reduced == TRUE )
    {
        iters = ACKS2_CG_Reduced( system, control, data, workspace, mpi_data, d_x, order,
                control->cm_solver_q_err, s );
    }
    else if ( system->q_groups.active == TRUE )
    {
        iters = ACKS2_CG_Groups( system, control, data, workspace, mpi_data, d_x, order,
                control->cm_solver_q_err, s );
    }
    else if ( control->cm_solver_type == CG_S )
    {
        iters = ACKS2_CG( system, control, data, workspace, mpi_data, d_x, xm,
                control->cm_solver_q_err, s );
    }
    else if ( control->cm_solver_type == BiCGStab_S )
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
    if ( system->n > 0 && reduced == FALSE )
    {
        k_acks2_store <<< control->blocks_n, control->gpu_block_size, 0, s >>>
            ( system->d_my_atoms, d_x, system->n );
        cudaCheckError( );
    }
    for ( i = 3; i > 0; --i )
    {
        hist_mu[i] = hist_mu[i - 1];
        hist_lam[i] = hist_lam[i - 1];
    }
    hist_mu[0] = xm[0];
    hist_lam[0] = xm[1];
    if ( hist_n < ACKS2R_HIST )
    {
        ++hist_n;
    }

    /* ghost atoms */
    ACKS2_Ghosts( system, control, workspace, mpi_data, s );
    GPU_Halo_Auto_Iters( iters );

#if defined(LOG_PERFORMANCE)
    data->timing.cm_solver_iters += iters;
#endif
}


/* energy and forces of the kinetic energy term (see k_acks2_forces) */
void GPU_ACKS2_Forces( reax_system const * const system,
        control_params const * const control, rvec * const f, int f_soa,
        real * const e_ele, int upd, cudaStream_t s )
{
    if ( system->n <= 0 || x_rows != system->n )
    {
        return;
    }

    k_acks2_forces <<< control->blocks_n, control->gpu_block_size, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.gp.l[34],
          d_xjp, d_xcnt, x_cap, f, f_soa, e_ele, upd, system->n );
    cudaCheckError( );
}
