
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include "gpu_integrate.h"

#include "gpu_allocate.h"
#include "gpu_box.h"
#include "gpu_environment.h"
#include "gpu_forces.h"
#include "gpu_integrate.h"
#include "gpu_copy.h"
#include "gpu_neighbors.h"
#include "gpu_reduction.h"
#include "gpu_reset_tools.h"
#include "gpu_system_props.h"
#include "gpu_utils.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "../comm_tools.h"
#include "../grid.h"
#include "../tool_box.h"
#include "../vector.h"


GPU_GLOBAL void k_velocity_verlet_part1( reax_atom * const my_atoms, 
        single_body_parameters const * const sbp, real scalar1, real scalar2, real dt, int n )
{
    int i;
    real inv_m;
    rvec dx;
    reax_atom *atom;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* velocity verlet, 1st part */
    atom = &my_atoms[i];
    inv_m = 1.0 / sbp[atom->type].mass;

    /* Compute x(t + dt) */
    rvec_ScaledSum( dx, dt, atom->v, scalar2 * inv_m, atom->f );
    rvec_Add( atom->x, dx );

    /* Compute v(t + dt/2) */
    rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
}


GPU_GLOBAL void k_velocity_verlet_part2( reax_atom * const my_atoms, 
        single_body_parameters const * const sbp, real scalar1, int n )
{
    int i;
    reax_atom *atom;
    real inv_m;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* velocity verlet, 2nd part */
    atom = &my_atoms[i];
    inv_m = 1.0 / sbp[atom->type].mass;

    /* Compute v(t + dt) */
    rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
}


GPU_GLOBAL void k_velocity_verlet_nose_hoover_nvt( reax_atom * const my_atoms, 
        single_body_parameters const * const sbp, real scalar2, real dt, int n )
{
    int i;
    real inv_m;
    rvec dx;
    reax_atom *atom;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* velocity verlet, 1st part */
    atom = &my_atoms[i];
    inv_m = 1.0 / sbp[atom->type].mass;

    rvec_ScaledSum( dx, dt, atom->v, scalar2 * inv_m, atom->f );
    rvec_Add( atom->x, dx );
    rvec_Copy( atom->f_old, atom->f );
}

GPU_GLOBAL void k_velocity_verlet_nose_hoover_nvt_part2( reax_atom * const my_atoms,
        rvec * const v_const, single_body_parameters const * const sbp,
        real scalar1, real dt, real v_xi, int n )
{
    reax_atom *atom;
    real inv_m;
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* velocity verlet, 2nd part */
    atom = &my_atoms[i];
    inv_m = 1.0 / sbp[atom->type].mass;

    /* Compute v(t + dt) */
    rvec_Scale( v_const[i], 1.0 - 0.5 * dt * v_xi, atom->v );
    rvec_ScaledAdd( v_const[i], scalar1 * inv_m, atom->f_old );
    rvec_ScaledAdd( v_const[i], scalar1 * inv_m, atom->f );
}


GPU_GLOBAL void k_velocity_verlet_nose_hoover_nvt_part3( reax_atom * const my_atoms,
        rvec const * const v_const, single_body_parameters const * const sbp,
        real dt, real v_xi_old, real * const my_ekin, int n )
{
    int i;
    real coef_v;
    reax_atom *atom;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    atom = &my_atoms[i];

    coef_v = 1.0 / (1.0 + 0.5 * dt * v_xi_old);
    rvec_Scale( atom->v, coef_v, v_const[i] );
    my_ekin[i] = 0.5 * sbp[atom->type].mass * rvec_Dot( atom->v, atom->v );
}


GPU_GLOBAL void k_scale_velocites_berendsen_nvt( reax_atom * const my_atoms,
        real lambda, int n )
{
    int i;
    reax_atom *atom;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* Scale velocities and positions at t+dt */
    atom = &my_atoms[i];
    rvec_Scale( atom->v, lambda, atom->v );
}


GPU_GLOBAL void k_scale_velocities_npt( reax_atom * const my_atoms, real lambda,
        real mu0, real mu1, real mu2, int n )
{
    int i;
    reax_atom *atom;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    /* Scale velocities and positions at t+dt */
    atom = &my_atoms[i];

    rvec_Scale( atom->v, lambda, atom->v );
//    rvec_Multiply( atom->x, mu, atom->x );
    atom->x[0] = mu0 * atom->x[0];
    atom->x[1] = mu1 * atom->x[1];
    atom->x[2] = mu2 * atom->x[2];
}


static void Velocity_Verlet_Part1( reax_system * const system,
        control_params const * const control, real dt )
{
    k_velocity_verlet_part1 <<< control->blocks_n, control->gpu_block_size,
                            0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp,
          -0.5 * dt * F_CONV, -0.5 * SQR(dt) * F_CONV, dt, system->n );
    cudaCheckError( );
}


static void Velocity_Verlet_Part2( reax_system * const system,
        control_params const * const control, real dt )
{
    k_velocity_verlet_part2 <<< control->blocks_n, control->gpu_block_size,
                            0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp,
          -0.5 * dt * F_CONV, system->n );
    cudaCheckError( );
}


static void Velocity_Verlet_Nose_Hoover_NVT_Part1( reax_system *system,
        control_params *control, real dt )
{
    k_velocity_verlet_nose_hoover_nvt <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, system->reax_param.d_sbp,
          -0.5 * SQR(dt) * F_CONV, dt, system->n );
    cudaCheckError( );
}


static void Velocity_Verlet_Nose_Hoover_NVT_Part2( reax_system * const system,
        control_params const * const control, storage * const workspace,
        real dt, real v_xi )
{
    k_velocity_verlet_nose_hoover_nvt_part2 <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, workspace->v_const, system->reax_param.d_sbp,
          -0.5 * dt * F_CONV, dt, v_xi, system->n );
    cudaCheckError( );
}


static real Velocity_Verlet_Nose_Hoover_NVT_Part3( reax_system * const system,
        control_params const * const control, storage * const workspace,
        real dt, real v_xi_old, real * const d_my_ekin, real * const d_total_my_ekin )
{
    real my_ekin;

    k_velocity_verlet_nose_hoover_nvt_part3 <<< control->blocks_n, control->gpu_block_size,
                                            0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, workspace->v_const, system->reax_param.d_sbp,
          dt, v_xi_old, d_my_ekin, system->n );
    cudaCheckError( );

    GPU_Reduction_Sum( d_my_ekin, d_total_my_ekin, system->n, 0, control->gpu_streams[0] );

    sCudaMemcpyAsync( &my_ekin, d_total_my_ekin, sizeof(real), 
            cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
    cudaStreamSynchronize( control->gpu_streams[0] );

    return my_ekin;
}


static void GPU_Scale_Velocities_Berendsen_NVT( reax_system * const system,
        control_params const * const control, real lambda )
{
    k_scale_velocites_berendsen_nvt <<< control->blocks_n, control->gpu_block_size,
                                    0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, lambda, system->n );
    cudaCheckError( );
}


void GPU_Scale_Velocities_NPT( reax_system * const system,
        control_params const * const control, real lambda, rvec mu )
{
    k_scale_velocities_npt <<< control->blocks_n, control->gpu_block_size,
                           0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, lambda, mu[0], mu[1], mu[2], system->n );
    cudaCheckError( );
}


#if !defined(GPU_DEVICE_PACK)
/* copy positions of ghost atoms [str, str + k) from their source atoms
 * and shift them by dx along dimension dim (periodic image) */
GPU_GLOBAL void k_self_ghost_positions( reax_atom * const my_atoms,
        int const * const index, int str, int k, int dim, real dx )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= k )
    {
        return;
    }

    my_atoms[str + i].x[0] = my_atoms[index[i]].x[0];
    my_atoms[str + i].x[1] = my_atoms[index[i]].x[1];
    my_atoms[str + i].x[2] = my_atoms[index[i]].x[2];
    my_atoms[str + i].x[dim] += dx;
}
#endif


/* Device-side equivalent of the position update in Comm_Atoms on steps
 * without a rebuild, for a single MPI rank with periodic boundaries
 * (same buffers, order and periodic shifts as SendRecv with
 * Sort_Position_Updates / Unpack_Position_Updates in comm_tools.c).
 *
 * returns: TRUE if the ghost positions were updated on the device */
/* marks the ghost position update of GPU_Comm_Positions_Self on stream 0 */
static cudaEvent_t ghost_pos_ev;
static int ghost_pos_ev_ok = FALSE;


static int GPU_Comm_Positions_Self( reax_system * const system,
        control_params * const control, mpi_datatypes * const mpi_data )
{
#if !defined(GPU_DEVICE_PACK)
    int d, k, cnt, blocks;
    neighbor_proc const * nbr;

    for ( d = 0; d < 6; ++d )
    {
        if ( mpi_data->d_out_buffers[d].cnt < 0 )
        {
            return FALSE;
        }
    }

    for ( d = 0; d < 3; ++d )
    {
        for ( k = 0; k < 2; ++k )
        {
            nbr = &system->my_nbrs[2 * d + k];
            cnt = mpi_data->d_out_buffers[2 * d + 1 - k].cnt;

            if ( cnt == 0 )
            {
                continue;
            }

            blocks = (cnt + control->gpu_block_size - 1) / control->gpu_block_size;

            k_self_ghost_positions <<< blocks, control->gpu_block_size, 0, control->gpu_streams[0] >>>
                ( system->d_my_atoms, mpi_data->d_out_buffers[2 * d + 1 - k].index,
                  nbr->atoms_str, cnt, d,
                  nbr->prdc[d] * system->big_box.box_norms[d] );
            cudaCheckError( );
        }
    }

    /* the other streams wait for the ghost positions on the device; this also
     * orders their next work after everything queued on stream 0 so far */
    if ( ghost_pos_ev_ok == FALSE ) {
        cudaEventCreateWithFlags( &ghost_pos_ev, cudaEventDisableTiming );
        cudaCheckError( );
        ghost_pos_ev_ok = TRUE;
    }
    cudaEventRecord( ghost_pos_ev, control->gpu_streams[0] );
    for ( d = 1; d < MAX_GPU_STREAMS; ++d ) {
        cudaStreamWaitEvent( control->gpu_streams[d], ghost_pos_ev, 0 );
    }

    return TRUE;
#else
    return FALSE;
#endif
}


/* Single MPI rank with periodic boundaries: device-side equivalent of
 * Comm_Atoms on rebuild steps (comm_tools.c, grid.c). It reproduces the
 * atom order of the host path exactly:
 *  - atom transfer (Count/Sort_Transfer_Atoms, Unpack_Transfer_Message):
 *    a native atom outside the box is shifted by one box length along each
 *    dimension it left through, and placed after the atoms that stay, in the
 *    order the three staged exchanges receive it;
 *  - Bin_My_Atoms, Reorder_My_Atoms: stable sort of that sequence by grid
 *    cell, cells in index order;
 *  - ghost exchange (Count/Sort_Boundary_Atoms, Unpack_Exchange_Message):
 *    per dimension, images of the atoms in the high boundary region, then
 *    of those in the low one, in index order;
 *  - Bin_Boundary_Atoms: runs of ghost atoms that share a grid cell.
 * The new atoms are built in a separate buffer. Any case that the host would
 * treat as an error, or that does not fit the buffers, returns FALSE before
 * d_my_atoms is changed, and the caller takes the host path. */

/* sort key of a native atom: grid cell | moved | transfer order | index.
 * The transfer order lists the dimensions the atom left through, from the
 * last to the first, 3 bits each: 1 + 2 * dim for the high face (received
 * first) and 2 + 2 * dim for the low face. */
#define REBUILD_IDX_BITS (25)
#define REBUILD_CODE_BITS (9)
#define REBUILD_CELL_SHIFT (REBUILD_IDX_BITS + REBUILD_CODE_BITS + 1)


typedef struct
{
    /* local box (the whole box for a single rank) */
    rvec box_min;
    rvec box_max;
    /* box including the ghost region */
    rvec ext_min;
    rvec ext_max;
    rvec inv_len;
    ivec ncells;
    ivec native_str;
    ivec native_end;
    /* periodic shift of atoms leaving through the high or the low face */
    rvec shift_hi;
    rvec shift_lo;
    /* boundary regions imaged through the high and the low face */
    rvec bndry_hi_min;
    rvec bndry_hi_max;
    rvec bndry_lo_min;
    rvec bndry_lo_max;
} rebuild_geom;


/* capacity of the host atom array, known after a rebuild on the host:
 * the device path keeps N within it, so that later copies to the host fit */
static int host_atoms_cap = -1;

extern int *gpu_ghost_src;
extern size_t gpu_ghost_src_size;
extern int gpu_ghost_src_ok;


GPU_DEVICE static inline int Rebuild_Within( rvec const x, rvec const lo, rvec const hi )
{
    return ( x[0] < lo[0] || x[0] > hi[0] || x[1] < lo[1] || x[1] > hi[1]
            || x[2] < lo[2] || x[2] > hi[2] ) ? FALSE : TRUE;
}


/* Within the grid cell bounds loosened by 1.0e-6 (Get_Boundary_Grid_Cell) */
GPU_DEVICE static inline int Rebuild_Within_Cell( rvec const x,
        rvec const * const cell_min, rvec const * const cell_max, int c )
{
    int d;

    for ( d = 0; d < 3; ++d )
    {
        if ( x[d] < cell_min[c][d] - 1.0e-6 || x[d] > cell_max[c][d] + 1.0e-6 )
        {
            return FALSE;
        }
    }

    return TRUE;
}


/* Within 2.0e-6 of a face of grid cell c, or outside of it: such an atom can also be
 * within the loosened bounds of a neighboring cell */
GPU_DEVICE static inline int Rebuild_Near_Face( rvec const x,
        rvec const * const cell_min, rvec const * const cell_max, int c )
{
    int d;

    for ( d = 0; d < 3; ++d )
    {
        if ( x[d] <= cell_min[c][d] + 2.0e-6 || x[d] >= cell_max[c][d] - 2.0e-6 )
        {
            return TRUE;
        }
    }

    return FALSE;
}


/* Grid cell of a ghost atom (Get_Boundary_Grid_Cell) */
GPU_DEVICE static inline int Rebuild_Boundary_Cell( rvec const x,
        rebuild_geom const * const geo, int * const native )
{
    int d;
    ivec c;

    *native = TRUE;
    for ( d = 0; d < 3; ++d )
    {
        c[d] = (int) ((x[d] - geo->ext_min[d]) * geo->inv_len[d]);

        if ( c[d] < 0 )
        {
            c[d] = 0;
        }
        else if ( c[d] >= geo->ncells[d] )
        {
            c[d] = geo->ncells[d] - 1;
        }

        if ( c[d] < geo->native_str[d] || c[d] >= geo->native_end[d] )
        {
            *native = FALSE;
        }
    }

    return (c[0] * geo->ncells[1] + c[1]) * geo->ncells[2] + c[2];
}


/* Sort keys of the native atoms after the transfer step */
GPU_GLOBAL void k_rebuild_native_keys( reax_atom const * const my_atoms,
        rebuild_geom geo, int n, unsigned long long * const keys, int * const err )
{
    int i, d, v, slot, code;
    ivec c;
    real x;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    code = 0;
    slot = 0;
    for ( d = 2; d >= 0; --d )
    {
        x = my_atoms[i].x[d];
        v = 0;

        if ( x < geo.box_min[d] )
        {
            v = 2 + 2 * d;
            x += geo.shift_lo[d];
        }
        else if ( x >= geo.box_max[d] )
        {
            v = 1 + 2 * d;
            x += geo.shift_hi[d];
        }

        if ( v != 0 )
        {
            code |= v << (6 - 3 * slot);
            ++slot;
        }

        /* Bin_My_Atoms: local atom out of the box */
        if ( x < geo.box_min[d] || x > geo.box_max[d] )
        {
            *err = 1;
        }

        c[d] = (int) ((x - geo.ext_min[d]) * geo.inv_len[d]);

        if ( c[d] >= geo.native_end[d] )
        {
            c[d] = geo.native_end[d] - 1;
        }
        else if ( c[d] < geo.native_str[d] )
        {
            c[d] = geo.native_str[d];
        }
    }

    keys[i] = ((unsigned long long) ((c[0] * geo.ncells[1] + c[1]) * geo.ncells[2] + c[2])
            << REBUILD_CELL_SHIFT)
        | ((unsigned long long) (code != 0 ? 1 : 0) << (REBUILD_IDX_BITS + REBUILD_CODE_BITS))
        | ((unsigned long long) code << REBUILD_IDX_BITS)
        | (unsigned long long) i;
}


/* Native atoms in sorted order, shifted back into the box */
GPU_GLOBAL void k_rebuild_native_gather( reax_atom const * const old_atoms,
        reax_atom * const new_atoms, unsigned long long const * const keys,
        rebuild_geom geo, int n, int * const src )
{
    int k, i, d;
    real x;

    k = blockIdx.x * blockDim.x + threadIdx.x;

    if ( k >= n )
    {
        return;
    }

    i = (int) (keys[k] & ((1ULL << REBUILD_IDX_BITS) - 1ULL));

    new_atoms[k] = old_atoms[i];

    for ( d = 0; d < 3; ++d )
    {
        x = old_atoms[i].x[d];

        if ( x < geo.box_min[d] )
        {
            x += geo.shift_lo[d];
        }
        else if ( x >= geo.box_max[d] )
        {
            x += geo.shift_hi[d];
        }

        new_atoms[k].x[d] = x;
    }

    new_atoms[k].imprt_id = -1;
    src[k] = k;
}


/* first position in the sorted keys at or above v */
GPU_DEVICE static inline int Rebuild_Lower_Bound( unsigned long long const * const keys,
        int n, unsigned long long v )
{
    int lo, hi, mid;

    lo = 0;
    hi = n;
    while ( lo < hi )
    {
        mid = (lo + hi) / 2;

        if ( keys[mid] < v )
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }

    return lo;
}


/* Atom ranges of all grid cells after Reorder_My_Atoms (ghost cells empty) */
GPU_GLOBAL void k_rebuild_native_cells( unsigned long long const * const keys,
        int n, int total, int * const str, int * const end, int * const max_cnt )
{
    int c, lo, hi;

    c = blockIdx.x * blockDim.x + threadIdx.x;

    if ( c >= total )
    {
        return;
    }

    lo = Rebuild_Lower_Bound( keys, n, (unsigned long long) c << REBUILD_CELL_SHIFT );
    hi = Rebuild_Lower_Bound( keys, n, (unsigned long long) (c + 1) << REBUILD_CELL_SHIFT );

    str[c] = lo;
    end[c] = hi;

    if ( hi > lo )
    {
        atomicMax( max_cnt, hi - lo );
    }
}


/* Atoms [0, N) in the high and the low boundary region of dimension dim;
 * entry N is 0, so that the exclusive sums end with the counts */
GPU_GLOBAL void k_rebuild_ghost_flags( reax_atom const * const my_atoms,
        rebuild_geom geo, int dim, int N, int * const flag_hi, int * const flag_lo )
{
    int i;
    real x;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i > N )
    {
        return;
    }

    if ( i == N )
    {
        flag_hi[i] = 0;
        flag_lo[i] = 0;
        return;
    }

    x = my_atoms[i].x[dim];
    flag_hi[i] = (geo.bndry_hi_min[dim] <= x && x < geo.bndry_hi_max[dim]) ? 1 : 0;
    flag_lo[i] = (geo.bndry_lo_min[dim] <= x && x < geo.bndry_lo_max[dim]) ? 1 : 0;
}


/* Ghost atoms of dimension dim: images of the high region at [N, N + cnt_hi),
 * then of the low region */
GPU_GLOBAL void k_rebuild_ghost_scatter( reax_atom * const my_atoms,
        rebuild_geom geo, int dim, int N, int cnt_hi,
        int const * const flag_hi, int const * const pos_hi,
        int const * const flag_lo, int const * const pos_lo,
        int * const index_hi, int * const index_lo, int * const src )
{
    int i, j;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    if ( flag_hi[i] != 0 )
    {
        j = N + pos_hi[i];
        index_hi[pos_hi[i]] = i;
        my_atoms[j] = my_atoms[i];
        my_atoms[j].imprt_id = i;
        my_atoms[j].x[dim] += geo.shift_hi[dim];
        src[j] = src[i];
    }

    if ( flag_lo[i] != 0 )
    {
        j = N + cnt_hi + pos_lo[i];
        index_lo[pos_lo[i]] = i;
        my_atoms[j] = my_atoms[i];
        my_atoms[j].imprt_id = i;
        my_atoms[j].x[dim] += geo.shift_lo[dim];
        src[j] = src[i];
    }
}


/* Grid cell of each ghost atom and the starts of the runs of atoms
 * (an atom outside the loosened cell of the atom before it).
 *
 * The host scan (Bin_Boundary_Atoms) keeps an atom in the run of the atom before it while
 * it is within the bounds of the cell of that run, loosened by 1.0e-6. The cell of the run
 * is the cell of the atom before, unless that atom lies at a face of its cell and was kept
 * in the run of the neighboring cell. exact == 0: the cell of the atom before is taken, and
 * k_rebuild_ghost_bin raises the flag where that was not the cell of the run (about one
 * ghost atom in a million; the step is then left to the host). exact != 0: where the atom
 * before lies at a face, the cell of its run is found by following the host scan from the
 * last atom before it that is clear of the faces (its run is in its own cell). */
#define REBUILD_BACK_MAX (64)
GPU_GLOBAL void k_rebuild_ghost_cells( reax_atom const * const my_atoms,
        rebuild_geom geo, rvec const * const cell_min, rvec const * const cell_max,
        int n, int m, int exact, int * const cell_of, int * const run_mark, int * const err )
{
    int k, c, cp, native, i, j;

    k = blockIdx.x * blockDim.x + threadIdx.x;

    if ( k >= m )
    {
        return;
    }

    c = Rebuild_Boundary_Cell( my_atoms[n + k].x, &geo, &native );
    cell_of[k] = c;

    /* outside the ghost region, or in a native cell: left to the host */
    if ( native == TRUE
            || Rebuild_Within( my_atoms[n + k].x, geo.ext_min, geo.ext_max ) == FALSE )
    {
        *err = 2;
    }

    run_mark[k] = k;
    if ( k > 0 )
    {
        cp = Rebuild_Boundary_Cell( my_atoms[n + k - 1].x, &geo, &native );

        if ( exact != 0
                && Rebuild_Near_Face( my_atoms[n + k - 1].x, cell_min, cell_max, cp ) == TRUE )
        {
            j = k - 1;
            while ( j > 0 )
            {
                cp = Rebuild_Boundary_Cell( my_atoms[n + j].x, &geo, &native );
                if ( Rebuild_Near_Face( my_atoms[n + j].x, cell_min, cell_max, cp ) == FALSE )
                {
                    break;
                }
                if ( k - j > REBUILD_BACK_MAX )
                {
                    /* a long row of atoms at cell faces: left to the host */
                    *err = 7;
                    break;
                }
                --j;
            }

            /* cell of the run of atom j, then of the atoms up to k - 1 */
            cp = Rebuild_Boundary_Cell( my_atoms[n + j].x, &geo, &native );
            for ( i = j + 1; i < k; ++i )
            {
                if ( Rebuild_Within_Cell( my_atoms[n + i].x, cell_min, cell_max, cp ) == FALSE )
                {
                    cp = Rebuild_Boundary_Cell( my_atoms[n + i].x, &geo, &native );
                }
            }
        }

        if ( Rebuild_Within_Cell( my_atoms[n + k].x, cell_min, cell_max, cp ) == TRUE )
        {
            run_mark[k] = -1;
        }
    }
}


/* Bin_Boundary_Atoms: every run occupies one grid cell. The host assigns an
 * atom to the cell of the first atom of its run, so check that the runs found
 * from neighboring atoms are the runs of the sequential scan. */
GPU_GLOBAL void k_rebuild_ghost_bin( reax_atom const * const my_atoms,
        rvec const * const cell_min, rvec const * const cell_max,
        int n, int m, int const * const cell_of, int const * const run_mark,
        int const * const run_str, int * const str, int * const end,
        int * const run_cnt, int * const err )
{
    int k, s, c;

    k = blockIdx.x * blockDim.x + threadIdx.x;

    if ( k >= m )
    {
        return;
    }

    s = run_str[k];
    c = cell_of[s];

    if ( s != k )
    {
        if ( Rebuild_Within_Cell( my_atoms[n + k].x, cell_min, cell_max, c ) == FALSE )
        {
            *err = 3;
        }
    }
    else
    {
        if ( k > 0 && Rebuild_Within_Cell( my_atoms[n + k].x, cell_min, cell_max,
                    cell_of[run_str[k - 1]] ) == TRUE )
        {
            *err = 4;
        }

        /* a grid cell holds one run only */
        if ( atomicAdd( &run_cnt[c], 1 ) != 0 )
        {
            *err = 5;
        }

        str[c] = n + k;
    }

    if ( k == m - 1 || run_mark[k + 1] >= 0 )
    {
        end[c] = n + k + 1;
    }
}


/* returns: TRUE if the rebuild-step atom exchange was done on the device */
static int GPU_Comm_Atoms_Self( reax_system * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data )
{
#if !defined(GPU_DEVICE_PACK)
    static reax_atom *d_atoms = NULL;
    static size_t d_atoms_size = 0;
    static unsigned long long *d_keys = NULL;
    static size_t d_keys_size = 0;
    static int *d_ibuf = NULL;
    static size_t d_ibuf_size = 0;
    static rvec *d_cell_lim = NULL;
    static size_t d_cell_lim_size = 0;
    static int cell_lim_total = -1, cell_order_ok = -1;
    static void *d_temp = NULL;
    static size_t d_temp_size = 0;
    int i, d, p, n, N, m, cap, total, end_bit, cnt_hi, cnt_lo, blocks, bs;
    int cnt[6], str[6], h_out[2], h_cnt[2];
    int *flag_hi, *flag_lo, *pos_hi, *pos_lo, *cell_of, *run_mark, *run_str,
        *run_cnt, *d_err;
    unsigned long long *keys_sorted;
    size_t bytes;
    rebuild_geom geo;
    rvec *h_cell_lim;
    grid * const g = &system->my_grid;
    cudaStream_t const s = control->gpu_streams[0];

    for ( i = 0; i < 6; ++i )
    {
        if ( system->my_nbrs[i].rank != system->my_rank )
        {
            return FALSE;
        }
    }

    n = system->n;
    total = g->total;
    cap = MIN( system->total_cap, host_atoms_cap );
    bs = control->gpu_block_size;

    /* cells must be reordered in index order (Reorder_Grid_Cells) */
    if ( cell_order_ok == -1 )
    {
        cell_order_ok = TRUE;
        for ( i = 0; i < total; ++i )
        {
            if ( (g->order[i][0] * g->ncells[1] + g->order[i][1]) * g->ncells[2]
                    + g->order[i][2] != i )
            {
                cell_order_ok = FALSE;
            }
        }
    }

    if ( cell_order_ok == FALSE || n <= 0 || n >= cap
            || n >= (1 << REBUILD_IDX_BITS) || total >= (1 << 29) )
    {
        return FALSE;
    }

    end_bit = REBUILD_CELL_SHIFT;
    while ( (1 << (end_bit - REBUILD_CELL_SHIFT)) < total )
    {
        ++end_bit;
    }

    for ( d = 0; d < 3; ++d )
    {
        geo.box_min[d] = system->my_box.min[d];
        geo.box_max[d] = system->my_box.max[d];
        geo.ext_min[d] = system->my_ext_box.min[d];
        geo.ext_max[d] = system->my_ext_box.max[d];
        geo.inv_len[d] = g->inv_len[d];
        geo.ncells[d] = g->ncells[d];
        geo.native_str[d] = g->native_str[d];
        geo.native_end[d] = g->native_end[d];
        /* atoms leaving through the high face arrive from the neighbor in the
         * negative direction (SendRecv), and the other way around */
        geo.shift_hi[d] = system->my_nbrs[2 * d].prdc[d] * system->big_box.box_norms[d];
        geo.shift_lo[d] = system->my_nbrs[2 * d + 1].prdc[d] * system->big_box.box_norms[d];
        geo.bndry_hi_min[d] = system->my_nbrs[2 * d + 1].bndry_min[d];
        geo.bndry_hi_max[d] = system->my_nbrs[2 * d + 1].bndry_max[d];
        geo.bndry_lo_min[d] = system->my_nbrs[2 * d].bndry_min[d];
        geo.bndry_lo_max[d] = system->my_nbrs[2 * d].bndry_max[d];
    }

    /* buffers */
    sCudaCheckMalloc( (void **) &d_atoms, &d_atoms_size,
            sizeof(reax_atom) * cap, __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_keys, &d_keys_size,
            sizeof(unsigned long long) * 2 * n, __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_ibuf, &d_ibuf_size,
            sizeof(int) * (7 * (cap + 1) + total + 2), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &gpu_ghost_src, &gpu_ghost_src_size,
            sizeof(int) * cap, __FILE__, __LINE__ );
    gpu_ghost_src_ok = FALSE;
    keys_sorted = d_keys + n;
    flag_hi = d_ibuf;
    flag_lo = flag_hi + (cap + 1);
    pos_hi = flag_lo + (cap + 1);
    pos_lo = pos_hi + (cap + 1);
    cell_of = pos_lo + (cap + 1);
    run_mark = cell_of + (cap + 1);
    run_str = run_mark + (cap + 1);
    run_cnt = run_str + (cap + 1);
    d_err = run_cnt + total;

    /* grid cell bounds (fixed with the box) */
    if ( cell_lim_total != total )
    {
        sCudaCheckMalloc( (void **) &d_cell_lim, &d_cell_lim_size,
                sizeof(rvec) * 2 * total, __FILE__, __LINE__ );
        h_cell_lim = (rvec *) smalloc( sizeof(rvec) * 2 * total, __FILE__, __LINE__ );
        for ( i = 0; i < total; ++i )
        {
            rvec_Copy( h_cell_lim[i], g->cells[i].min );
            rvec_Copy( h_cell_lim[total + i], g->cells[i].max );
        }
        sCudaMemcpyAsync( d_cell_lim, h_cell_lim, sizeof(rvec) * 2 * total,
                cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
        cudaStreamSynchronize( s );
        sfree( h_cell_lim, __FILE__, __LINE__ );
        cell_lim_total = total;
    }

    cudaMemsetAsync( run_cnt, 0, sizeof(int) * (total + 2), s );

    /* transfer, binning and reordering of the native atoms */
    blocks = (n + bs - 1) / bs;
    k_rebuild_native_keys <<< blocks, bs, 0, s >>>
        ( system->d_my_atoms, geo, n, d_keys, d_err );
    cudaCheckError( );

    bytes = 0;
    cub::DeviceRadixSort::SortKeys( NULL, bytes, d_keys, keys_sorted, n, 0, end_bit, s );
    sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
    cub::DeviceRadixSort::SortKeys( d_temp, bytes, d_keys, keys_sorted, n, 0, end_bit, s );
    cudaCheckError( );

    k_rebuild_native_gather <<< blocks, bs, 0, s >>>
        ( system->d_my_atoms, d_atoms, keys_sorted, geo, n, gpu_ghost_src );
    cudaCheckError( );

    k_rebuild_native_cells <<< (total + bs - 1) / bs, bs, 0, s >>>
        ( keys_sorted, n, total, system->d_my_grid.str, system->d_my_grid.end,
          d_err + 1 );
    cudaCheckError( );

    /* ghost atoms, one dimension after the other */
    N = n;
    for ( d = 0; d < 3; ++d )
    {
        k_rebuild_ghost_flags <<< (N + 1 + bs - 1) / bs, bs, 0, s >>>
            ( d_atoms, geo, d, N, flag_hi, flag_lo );
        cudaCheckError( );

        bytes = 0;
        cub::DeviceScan::ExclusiveSum( NULL, bytes, flag_hi, pos_hi, N + 1, s );
        sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
        cub::DeviceScan::ExclusiveSum( d_temp, bytes, flag_hi, pos_hi, N + 1, s );
        cub::DeviceScan::ExclusiveSum( d_temp, bytes, flag_lo, pos_lo, N + 1, s );
        cudaCheckError( );

        sCudaMemcpyAsync( &h_cnt[0], pos_hi + N, sizeof(int),
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        sCudaMemcpyAsync( &h_cnt[1], pos_lo + N, sizeof(int),
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        cudaStreamSynchronize( s );
        cnt_hi = h_cnt[0];
        cnt_lo = h_cnt[1];

        if ( N + cnt_hi + cnt_lo >= cap )
        {
            return FALSE;
        }

        if ( cnt_hi > 0 )
        {
            sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[2 * d + 1].index,
                    &mpi_data->d_out_buffers[2 * d + 1].index_size,
                    sizeof(int) * cnt_hi, __FILE__, __LINE__ );
        }
        if ( cnt_lo > 0 )
        {
            sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[2 * d].index,
                    &mpi_data->d_out_buffers[2 * d].index_size,
                    sizeof(int) * cnt_lo, __FILE__, __LINE__ );
        }

        k_rebuild_ghost_scatter <<< (N + bs - 1) / bs, bs, 0, s >>>
            ( d_atoms, geo, d, N, cnt_hi, flag_hi, pos_hi, flag_lo, pos_lo,
              mpi_data->d_out_buffers[2 * d + 1].index,
              mpi_data->d_out_buffers[2 * d].index, gpu_ghost_src );
        cudaCheckError( );

        /* the neighbor in the negative direction sends the high region */
        cnt[2 * d + 1] = cnt_hi;
        cnt[2 * d] = cnt_lo;
        str[2 * d] = N;
        str[2 * d + 1] = N + cnt_hi;
        N += cnt_hi + cnt_lo;
    }

    /* grid cells of the ghost atoms */
    m = N - n;
    if ( m > 0 )
    {
        blocks = (m + bs - 1) / bs;
        k_rebuild_ghost_cells <<< blocks, bs, 0, s >>>
            ( d_atoms, geo, d_cell_lim, d_cell_lim + total, n, m, 0,
              cell_of, run_mark, d_err );
        cudaCheckError( );

        bytes = 0;
        cub::DeviceScan::InclusiveScan( NULL, bytes, run_mark, run_str, cub::Max( ), m, s );
        sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
        cub::DeviceScan::InclusiveScan( d_temp, bytes, run_mark, run_str, cub::Max( ), m, s );
        cudaCheckError( );

        k_rebuild_ghost_bin <<< blocks, bs, 0, s >>>
            ( d_atoms, d_cell_lim, d_cell_lim + total, n, m, cell_of, run_mark,
              run_str, system->d_my_grid.str, system->d_my_grid.end, run_cnt, d_err );
        cudaCheckError( );
    }

    sCudaMemcpyAsync( h_out, d_err, sizeof(int) * 2,
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );

    if ( h_out[0] != 0 )
    {
        return FALSE;
    }

    /* commit */
    sCudaMemcpyAsync( system->d_my_atoms, d_atoms, sizeof(reax_atom) * N,
            cudaMemcpyDeviceToDevice, s, __FILE__, __LINE__ );

    for ( p = 0; p < 6; ++p )
    {
        system->my_nbrs[p].atoms_str = str[p];
        system->my_nbrs[p].atoms_cnt = cnt[2 * (p / 2) + 1 - (p % 2)];
        mpi_data->out_buffers[p].cnt = cnt[p];
        mpi_data->d_out_buffers[p].cnt = cnt[p];

        /* host copies of the index lists for the host-side exchanges */
        if ( cnt[p] > 0 )
        {
            srealloc_check( (void **) &mpi_data->out_buffers[p].index,
                    &mpi_data->out_buffers[p].index_size, sizeof(int) * cnt[p],
                    TRUE, SAFE_ZONE, __FILE__, __LINE__ );
            sCudaMemcpyAsync( mpi_data->out_buffers[p].index,
                    mpi_data->d_out_buffers[p].index, sizeof(int) * cnt[p],
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        }
    }

    system->N = N;
    gpu_ghost_src_ok = TRUE;

    /* Bin_My_Atoms: capacity of the host grid cells */
    if ( h_out[1] >= (int) CEIL( g->max_atoms * DANGER_ZONE ) )
    {
        workspace->realloc[RE_GCELL_ATOMS] = MAX( (int) CEIL( h_out[1] * SAFE_ZONE ),
                MIN_GCELL_POPL );
    }
    else
    {
        workspace->realloc[RE_GCELL_ATOMS] = -1;
    }

    cudaStreamSynchronize( s );

    return TRUE;
#else
    return FALSE;
#endif
}


/* ---- reneighboring steps on the device with several ranks (PUREMD_RENBR_DEVICE) ----
 *
 * The same result as Comm_Atoms followed by the copy of all atoms to the device:
 *  - the atoms outside of the box of the rank are the only ones that go through the
 *    host: Comm_Transfer_List sends them the way Comm_Atoms does;
 *  - the atoms that stay and those that arrived are sorted by grid cell (the atoms
 *    that arrived after those that stayed, as appended by the host);
 *  - ghost atoms, one dimension after the other: a dimension with one rank takes the
 *    images on the device (as GPU_Comm_Atoms_Self), a dimension with several ranks
 *    packs the boundary_atom records on the device and sends them as bytes;
 *  - the grid cells of the ghost atoms.
 * Everything is built in separate buffers. The ranks decide together (MPI_Allreduce)
 * whether the result is taken; if one rank cannot build it (capacity, a case that
 * the host treats as an error), all ranks take the host path for that step.
 * PUREMD_RENBR_DEVICE=2 builds it, takes the host path and compares all values. */

typedef struct
{
    /* native and all atoms, largest number of native atoms in a grid cell */
    int n;
    int N;
    int max_cell;
    /* atoms in the list sent to neighbor p; ghost atoms received from neighbor p */
    int scnt[6];
    int rstr[6];
    int rcnt[6];
} renbr_dev_result;

static int renbr_dev_mode = -1;
/* TRUE if PUREMD_RENBR_DEVICE is set: the note about the first reneighboring step, which
 * always goes through the host, is then printed */
static int renbr_dev_show = FALSE;
static reax_atom *rd_atoms = NULL;
static size_t rd_atoms_size = 0;
static int *rd_h_grid = NULL;
static size_t rd_h_grid_size = 0;
static long rd_n_dev = 0, rd_n_host = 0;
/* why this rank could not build the last reneighboring step on the device (0: it could):
 * 1 preconditions, 2 atoms of the rank after the transfer, 3 ghost atoms (periodic images),
 * 4 size of a message, 5 ghost atoms (received), 10 + k: flag k raised by a kernel
 * (1, 6: atom outside of the box of the rank; 2: ghost atom outside of the ghost region or in
 * a cell of the rank; 3, 4, 5: ghost atoms of a cell not in one piece; 7: a long row of ghost
 * atoms at cell faces) */
static int rd_reason = 0, rd_reason_val[3] = { 0, 0, 0 };
static int rd_reason_printed = 0;


static int Renbr_Dev_Mode( reax_system const * const system,
        control_params const * const control )
{
    if ( renbr_dev_mode == -1 )
    {
        char const * const e = getenv( "PUREMD_RENBR_DEVICE" );

        /* on by default with several ranks; PUREMD_RENBR_DEVICE=0: exchange on the host */
        renbr_dev_mode = (control->nprocs > 1) ? ((e != NULL) ? atoi( e ) : 1) : 0;
        renbr_dev_show = (e != NULL) ? TRUE : FALSE;
        if ( renbr_dev_mode != 1 && renbr_dev_mode != 2 )
        {
            renbr_dev_mode = 0;
        }
#if defined(GPU_DEVICE_PACK)
        renbr_dev_mode = 0;
#endif
        if ( renbr_dev_mode != 0 && e != NULL && system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] reneighboring steps: atoms sorted and ghost atoms exchanged on the device (PUREMD_RENBR_DEVICE=%d)%s\n",
                    renbr_dev_mode, (renbr_dev_mode == 2)
                    ? ": built, compared with the host exchange, host result used" : "" );
        }
    }

    return renbr_dev_mode;
}


/* Native atoms outside of the box of the rank (Count_Transfer_Atoms); entry n is 0,
 * so that the exclusive sum ends with the count */
GPU_GLOBAL void k_rebuild_leave_flags( reax_atom const * const my_atoms,
        rebuild_geom geo, int n, int * const flag )
{
    int i, d, f;
    real x;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i > n )
    {
        return;
    }

    f = 0;
    if ( i < n )
    {
        for ( d = 0; d < 3; ++d )
        {
            x = my_atoms[i].x[d];
            if ( x < geo.box_min[d] || x >= geo.box_max[d] )
            {
                f = 1;
            }
        }
    }
    flag[i] = f;
}


GPU_GLOBAL void k_rebuild_leave_gather( reax_atom const * const my_atoms,
        int const * const flag, int const * const pos, int n, reax_atom * const out )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n )
    {
        return;
    }

    if ( flag[i] != 0 )
    {
        out[pos[i]] = my_atoms[i];
    }
}


/* Sort keys with several ranks: grid cell | index for the atoms that stay (index
 * below n) and for the atoms that arrived (index n + k, in the order of arrival);
 * the atoms that leave get the largest key */
GPU_GLOBAL void k_rebuild_native_keys_mr( reax_atom const * const my_atoms,
        reax_atom const * const arrived, int const * const leave,
        rebuild_geom geo, int n, int na, unsigned long long * const keys, int * const err )
{
    int i, d;
    ivec c;
    real x;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n + na )
    {
        return;
    }

    if ( i < n && leave[i] != 0 )
    {
        keys[i] = ~0ULL;
        return;
    }

    for ( d = 0; d < 3; ++d )
    {
        x = (i < n) ? my_atoms[i].x[d] : arrived[i - n].x[d];

        /* Bin_My_Atoms: local atom out of the box */
        if ( x < geo.box_min[d] || x > geo.box_max[d] )
        {
            *err = 6;
        }

        c[d] = (int) ((x - geo.ext_min[d]) * geo.inv_len[d]);

        if ( c[d] >= geo.native_end[d] )
        {
            c[d] = geo.native_end[d] - 1;
        }
        else if ( c[d] < geo.native_str[d] )
        {
            c[d] = geo.native_str[d];
        }
    }

    keys[i] = ((unsigned long long) ((c[0] * geo.ncells[1] + c[1]) * geo.ncells[2] + c[2])
            << REBUILD_CELL_SHIFT) | (unsigned long long) i;
}


GPU_GLOBAL void k_rebuild_native_gather_mr( reax_atom const * const old_atoms,
        reax_atom const * const arrived, reax_atom * const new_atoms,
        unsigned long long const * const keys, int n, int n_new, int * const src )
{
    int k, i;

    k = blockIdx.x * blockDim.x + threadIdx.x;

    if ( k >= n_new )
    {
        return;
    }

    i = (int) (keys[k] & ((1ULL << REBUILD_IDX_BITS) - 1ULL));

    if ( i < n )
    {
        new_atoms[k] = old_atoms[i];
    }
    else
    {
        new_atoms[k] = arrived[i - n];
    }
    new_atoms[k].imprt_id = -1;
    src[k] = k;
}


/* Ghost atoms of one dimension for the neighbor ranks (Sort_Boundary_Atoms): the
 * records of the low boundary region at [0, cnt_lo), then those of the high one */
GPU_GLOBAL void k_rebuild_ghost_pack( reax_atom const * const my_atoms, int N, int cnt_lo,
        int const * const flag_hi, int const * const pos_hi,
        int const * const flag_lo, int const * const pos_lo,
        int * const index_hi, int * const index_lo, boundary_atom * const buf )
{
    int i, j, t;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N )
    {
        return;
    }

    for ( t = 0; t < 2; ++t )
    {
        if ( t == 0 && flag_lo[i] != 0 )
        {
            j = pos_lo[i];
            index_lo[pos_lo[i]] = i;
        }
        else if ( t == 1 && flag_hi[i] != 0 )
        {
            j = cnt_lo + pos_hi[i];
            index_hi[pos_hi[i]] = i;
        }
        else
        {
            continue;
        }

        buf[j].orig_id = my_atoms[i].orig_id;
        buf[j].imprt_id = i;
        buf[j].type = my_atoms[i].type;
        buf[j].num_bonds = my_atoms[i].num_bonds;
        buf[j].num_hbonds = my_atoms[i].num_hbonds;
        buf[j].x[0] = my_atoms[i].x[0];
        buf[j].x[1] = my_atoms[i].x[1];
        buf[j].x[2] = my_atoms[i].x[2];
        buf[j].q = my_atoms[i].q;
    }
}


/* Ghost atoms received in dimension dim (Unpack_Exchange_Message): cnt1 records of
 * the neighbor in the negative direction, then those of the other neighbor */
GPU_GLOBAL void k_rebuild_ghost_unpack( reax_atom * const my_atoms,
        boundary_atom const * const buf, int N, int cnt1, int cnt, int dim,
        real dx1, real dx2 )
{
    int j, k;
    reax_atom *a;

    j = blockIdx.x * blockDim.x + threadIdx.x;

    if ( j >= cnt )
    {
        return;
    }

    a = &my_atoms[N + j];

    a->orig_id = buf[j].orig_id;
    a->imprt_id = buf[j].imprt_id;
    a->type = buf[j].type;
    for ( k = 0; k < MAX_ATOM_NAME_LEN; ++k )
    {
        a->name[k] = '\0';
    }
    a->x[0] = buf[j].x[0];
    a->x[1] = buf[j].x[1];
    a->x[2] = buf[j].x[2];
    a->x[dim] += (j < cnt1) ? dx1 : dx2;
    for ( k = 0; k < 3; ++k )
    {
        a->v[k] = 0.0;
        a->f[k] = 0.0;
        a->f_old[k] = 0.0;
    }
    a->q = buf[j].q;
    for ( k = 0; k < 4; ++k )
    {
        a->s[k] = 0.0;
        a->t[k] = 0.0;
    }
    a->Hindex = -1;
    a->num_bonds = buf[j].num_bonds;
    a->num_hbonds = buf[j].num_hbonds;
    a->renumber = -1;
}


/* returns: TRUE if every rank built the atoms of the reneighboring step on the device */
static int Renbr_Dev_Build( reax_system * const system,
        control_params const * const control, mpi_datatypes * const mpi_data,
        renbr_dev_result * const res )
{
    static unsigned long long *d_keys = NULL;
    static size_t d_keys_size = 0;
    static int *d_ibuf = NULL;
    static size_t d_ibuf_size = 0;
    static rvec *d_cell_lim = NULL;
    static size_t d_cell_lim_size = 0;
    static int cell_lim_total = -1, cell_order_ok = -1;
    static void *d_temp = NULL;
    static size_t d_temp_size = 0;
    static reax_atom *d_xfer = NULL, *h_list = NULL;
    static size_t d_xfer_size = 0, h_list_size = 0;
    static boundary_atom *d_sbuf = NULL, *d_rbuf = NULL, *h_sbuf = NULL, *h_rbuf = NULL;
    static size_t d_sbuf_size = 0, d_rbuf_size = 0, h_sbuf_cap = 0, h_rbuf_cap = 0;
    int i, d, k, n, n_new, ntot, nl, na, N, m, cap, total, end_bit, cnt_hi, cnt_lo;
    int blocks, bs, ok, bad, ret, bytes_in, c[2];
    int h_out[2], h_cnt[2], self[3];
    int *flag_hi, *flag_lo, *pos_hi, *pos_lo, *cell_of, *run_mark, *run_str,
        *run_cnt, *d_err;
    unsigned long long *keys_sorted;
    size_t bytes;
    real dx[2];
    rebuild_geom geo;
    rvec *h_cell_lim;
    grid * const g = &system->my_grid;
    neighbor_proc const *nbr[2];
    MPI_Request req[2];
    MPI_Status stat;
    cudaStream_t const s = control->gpu_streams[0];
    const MPI_Comm comm = mpi_data->comm_mesh3D;
    /* tags apart from those of SendRecv, Comm_Transfer_List and the halo exchanges */
    const int tag = 7200;

    n = system->n;
    total = g->total;
    cap = MIN( system->total_cap, host_atoms_cap );
    bs = control->gpu_block_size;

    /* cells must be reordered in index order (Reorder_Grid_Cells) */
    if ( cell_order_ok == -1 )
    {
        cell_order_ok = TRUE;
        for ( i = 0; i < total; ++i )
        {
            if ( (g->order[i][0] * g->ncells[1] + g->order[i][1]) * g->ncells[2]
                    + g->order[i][2] != i )
            {
                cell_order_ok = FALSE;
            }
        }
    }

    ok = TRUE;
    rd_reason = 0;
    rd_reason_val[0] = n;
    rd_reason_val[1] = system->N;
    rd_reason_val[2] = cap;
    if ( cell_order_ok == FALSE || n <= 0 || n >= cap
            || n >= (1 << REBUILD_IDX_BITS) || total >= (1 << 29) )
    {
        ok = FALSE;
        rd_reason = 1;
    }
    for ( d = 0; d < 3; ++d )
    {
        self[d] = ((system->my_nbrs[2 * d].rank == system->my_rank) ? 1 : 0)
            + ((system->my_nbrs[2 * d + 1].rank == system->my_rank) ? 1 : 0);
        if ( self[d] == 1 )
        {
            ok = FALSE;
            rd_reason = 1;
        }
    }

    /* no rank starts the exchange unless all ranks do */
    ret = MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    if ( ok == FALSE )
    {
        return FALSE;
    }

    end_bit = REBUILD_CELL_SHIFT;
    while ( (1 << (end_bit - REBUILD_CELL_SHIFT)) <= total )
    {
        ++end_bit;
    }

    for ( d = 0; d < 3; ++d )
    {
        geo.box_min[d] = system->my_box.min[d];
        geo.box_max[d] = system->my_box.max[d];
        geo.ext_min[d] = system->my_ext_box.min[d];
        geo.ext_max[d] = system->my_ext_box.max[d];
        geo.inv_len[d] = g->inv_len[d];
        geo.ncells[d] = g->ncells[d];
        geo.native_str[d] = g->native_str[d];
        geo.native_end[d] = g->native_end[d];
        geo.shift_hi[d] = system->my_nbrs[2 * d].prdc[d] * system->big_box.box_norms[d];
        geo.shift_lo[d] = system->my_nbrs[2 * d + 1].prdc[d] * system->big_box.box_norms[d];
        geo.bndry_hi_min[d] = system->my_nbrs[2 * d + 1].bndry_min[d];
        geo.bndry_hi_max[d] = system->my_nbrs[2 * d + 1].bndry_max[d];
        geo.bndry_lo_min[d] = system->my_nbrs[2 * d].bndry_min[d];
        geo.bndry_lo_max[d] = system->my_nbrs[2 * d].bndry_max[d];
    }

    /* buffers */
    sCudaCheckMalloc( (void **) &rd_atoms, &rd_atoms_size,
            sizeof(reax_atom) * cap, __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &d_ibuf, &d_ibuf_size,
            sizeof(int) * (7 * (cap + 1) + total + 2), __FILE__, __LINE__ );
    sCudaCheckMalloc( (void **) &gpu_ghost_src, &gpu_ghost_src_size,
            sizeof(int) * cap, __FILE__, __LINE__ );
    gpu_ghost_src_ok = FALSE;
    flag_hi = d_ibuf;
    flag_lo = flag_hi + (cap + 1);
    pos_hi = flag_lo + (cap + 1);
    pos_lo = pos_hi + (cap + 1);
    cell_of = pos_lo + (cap + 1);
    run_mark = cell_of + (cap + 1);
    run_str = run_mark + (cap + 1);
    run_cnt = run_str + (cap + 1);
    d_err = run_cnt + total;

    /* grid cell bounds (fixed with the box) */
    if ( cell_lim_total != total )
    {
        sCudaCheckMalloc( (void **) &d_cell_lim, &d_cell_lim_size,
                sizeof(rvec) * 2 * total, __FILE__, __LINE__ );
        h_cell_lim = (rvec *) smalloc( sizeof(rvec) * 2 * total, __FILE__, __LINE__ );
        for ( i = 0; i < total; ++i )
        {
            rvec_Copy( h_cell_lim[i], g->cells[i].min );
            rvec_Copy( h_cell_lim[total + i], g->cells[i].max );
        }
        sCudaMemcpyAsync( d_cell_lim, h_cell_lim, sizeof(rvec) * 2 * total,
                cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
        cudaStreamSynchronize( s );
        sfree( h_cell_lim, __FILE__, __LINE__ );
        cell_lim_total = total;
    }

    cudaMemsetAsync( run_cnt, 0, sizeof(int) * (total + 2), s );

    /* the atoms outside of the box change rank through the host */
    k_rebuild_leave_flags <<< (n + 1 + bs - 1) / bs, bs, 0, s >>>
        ( system->d_my_atoms, geo, n, flag_lo );
    cudaCheckError( );
    bytes = 0;
    cub::DeviceScan::ExclusiveSum( NULL, bytes, flag_lo, pos_lo, n + 1, s );
    sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
    cub::DeviceScan::ExclusiveSum( d_temp, bytes, flag_lo, pos_lo, n + 1, s );
    cudaCheckError( );
    sCudaMemcpyAsync( &h_cnt[0], pos_lo + n, sizeof(int),
            cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );
    nl = h_cnt[0];

    if ( nl > 0 )
    {
        sCudaCheckMalloc( (void **) &d_xfer, &d_xfer_size,
                sizeof(reax_atom) * nl, __FILE__, __LINE__ );
        srealloc_check( (void **) &h_list, &h_list_size, sizeof(reax_atom) * (nl + 1),
                TRUE, SAFE_ZONE, __FILE__, __LINE__ );
        k_rebuild_leave_gather <<< (n + bs - 1) / bs, bs, 0, s >>>
            ( system->d_my_atoms, flag_lo, pos_lo, n, d_xfer );
        cudaCheckError( );
        sCudaMemcpyAsync( h_list, d_xfer, sizeof(reax_atom) * nl,
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        cudaStreamSynchronize( s );
    }

    na = Comm_Transfer_List( system, mpi_data, &h_list, &h_list_size, nl );

    n_new = n - nl + na;
    ntot = n + na;
    /* from here on a rank that cannot go on (bad) still takes part in the messages */
    bad = FALSE;
    if ( n_new <= 0 || n_new >= cap || ntot >= (1 << REBUILD_IDX_BITS) )
    {
        bad = TRUE;
        rd_reason = 2;
        rd_reason_val[0] = n_new;
    }

    N = n_new;
    if ( bad == FALSE )
    {
        if ( na > 0 )
        {
            sCudaCheckMalloc( (void **) &d_xfer, &d_xfer_size,
                    sizeof(reax_atom) * na, __FILE__, __LINE__ );
            sCudaMemcpyAsync( d_xfer, h_list, sizeof(reax_atom) * na,
                    cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
            cudaStreamSynchronize( s );
        }

        /* binning and reordering of the native atoms */
        sCudaCheckMalloc( (void **) &d_keys, &d_keys_size,
                sizeof(unsigned long long) * 2 * ntot, __FILE__, __LINE__ );
        keys_sorted = d_keys + ntot;

        k_rebuild_native_keys_mr <<< (ntot + bs - 1) / bs, bs, 0, s >>>
            ( system->d_my_atoms, d_xfer, flag_lo, geo, n, na, d_keys, d_err );
        cudaCheckError( );

        bytes = 0;
        cub::DeviceRadixSort::SortKeys( NULL, bytes, d_keys, keys_sorted, ntot, 0, end_bit, s );
        sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
        cub::DeviceRadixSort::SortKeys( d_temp, bytes, d_keys, keys_sorted, ntot, 0, end_bit, s );
        cudaCheckError( );

        k_rebuild_native_gather_mr <<< (n_new + bs - 1) / bs, bs, 0, s >>>
            ( system->d_my_atoms, d_xfer, rd_atoms, keys_sorted, n, n_new, gpu_ghost_src );
        cudaCheckError( );

        k_rebuild_native_cells <<< (total + bs - 1) / bs, bs, 0, s >>>
            ( keys_sorted, n_new, total, system->d_my_grid.str, system->d_my_grid.end,
              d_err + 1 );
        cudaCheckError( );
    }

    /* ghost atoms, one dimension after the other */
    for ( d = 0; d < 3; ++d )
    {
        cnt_hi = 0;
        cnt_lo = 0;

        if ( bad == FALSE )
        {
            k_rebuild_ghost_flags <<< (N + 1 + bs - 1) / bs, bs, 0, s >>>
                ( rd_atoms, geo, d, N, flag_hi, flag_lo );
            cudaCheckError( );

            bytes = 0;
            cub::DeviceScan::ExclusiveSum( NULL, bytes, flag_hi, pos_hi, N + 1, s );
            sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
            cub::DeviceScan::ExclusiveSum( d_temp, bytes, flag_hi, pos_hi, N + 1, s );
            cub::DeviceScan::ExclusiveSum( d_temp, bytes, flag_lo, pos_lo, N + 1, s );
            cudaCheckError( );

            sCudaMemcpyAsync( &h_cnt[0], pos_hi + N, sizeof(int),
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
            sCudaMemcpyAsync( &h_cnt[1], pos_lo + N, sizeof(int),
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
            cudaStreamSynchronize( s );
            cnt_hi = h_cnt[0];
            cnt_lo = h_cnt[1];

            if ( cnt_hi > 0 )
            {
                sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[2 * d + 1].index,
                        &mpi_data->d_out_buffers[2 * d + 1].index_size,
                        sizeof(int) * cnt_hi, __FILE__, __LINE__ );
            }
            if ( cnt_lo > 0 )
            {
                sCudaCheckMalloc( (void **) &mpi_data->d_out_buffers[2 * d].index,
                        &mpi_data->d_out_buffers[2 * d].index_size,
                        sizeof(int) * cnt_lo, __FILE__, __LINE__ );
            }
        }

        if ( self[d] == 2 )
        {
            /* one rank in this dimension: images of the atoms of this rank */
            if ( bad == FALSE && N + cnt_hi + cnt_lo >= cap )
            {
                bad = TRUE;
                rd_reason = 3;
                rd_reason_val[0] = n_new;
                rd_reason_val[1] = N + cnt_hi + cnt_lo;
            }
            if ( bad == FALSE )
            {
                k_rebuild_ghost_scatter <<< (N + bs - 1) / bs, bs, 0, s >>>
                    ( rd_atoms, geo, d, N, cnt_hi, flag_hi, pos_hi, flag_lo, pos_lo,
                      mpi_data->d_out_buffers[2 * d + 1].index,
                      mpi_data->d_out_buffers[2 * d].index, gpu_ghost_src );
                cudaCheckError( );

                /* the neighbor in the negative direction sends the high region */
                res->scnt[2 * d + 1] = cnt_hi;
                res->scnt[2 * d] = cnt_lo;
                res->rstr[2 * d] = N;
                res->rcnt[2 * d] = cnt_hi;
                res->rstr[2 * d + 1] = N + cnt_hi;
                res->rcnt[2 * d + 1] = cnt_lo;
                N += cnt_hi + cnt_lo;
            }
            continue;
        }

        /* several ranks in this dimension */
        nbr[0] = &system->my_nbrs[2 * d];
        nbr[1] = &system->my_nbrs[2 * d + 1];

        if ( bad == FALSE && ((size_t) cnt_hi >= (size_t) INT_MAX / sizeof(boundary_atom)
                    || (size_t) cnt_lo >= (size_t) INT_MAX / sizeof(boundary_atom)) )
        {
            bad = TRUE;
            rd_reason = 4;
        }
        if ( bad == TRUE )
        {
            cnt_hi = 0;
            cnt_lo = 0;
        }

        if ( (size_t) (cnt_hi + cnt_lo + 1) > h_sbuf_cap )
        {
            if ( h_sbuf != NULL )
            {
                sfree_pinned( h_sbuf, __FILE__, __LINE__ );
            }
            h_sbuf_cap = (size_t) ((cnt_hi + cnt_lo + 1) * SAFE_ZONE) + 1024;
            h_sbuf = (boundary_atom *) smalloc_pinned( sizeof(boundary_atom) * h_sbuf_cap,
                    __FILE__, __LINE__ );
        }

        if ( cnt_hi + cnt_lo > 0 )
        {
            sCudaCheckMalloc( (void **) &d_sbuf, &d_sbuf_size,
                    sizeof(boundary_atom) * (cnt_hi + cnt_lo), __FILE__, __LINE__ );
            k_rebuild_ghost_pack <<< (N + bs - 1) / bs, bs, 0, s >>>
                ( rd_atoms, N, cnt_lo, flag_hi, pos_hi, flag_lo, pos_lo,
                  mpi_data->d_out_buffers[2 * d + 1].index,
                  mpi_data->d_out_buffers[2 * d].index, d_sbuf );
            cudaCheckError( );
            sCudaMemcpyAsync( h_sbuf, d_sbuf, sizeof(boundary_atom) * (cnt_hi + cnt_lo),
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
            cudaStreamSynchronize( s );
        }

        /* the low region to the neighbor in the negative direction, the high region
         * to the other one (SendRecv with Sort_Boundary_Atoms) */
        ret = MPI_Isend( h_sbuf, cnt_lo * (int) sizeof(boundary_atom), MPI_BYTE,
                nbr[0]->rank, tag + 2 * d, comm, &req[0] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        ret = MPI_Isend( h_sbuf + cnt_lo, cnt_hi * (int) sizeof(boundary_atom), MPI_BYTE,
                nbr[1]->rank, tag + 2 * d + 1, comm, &req[1] );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        for ( k = 0; k < 2; ++k )
        {
            ret = MPI_Probe( nbr[k]->rank, tag + 2 * d + 1 - k, comm, &stat );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            ret = MPI_Get_count( &stat, MPI_BYTE, &bytes_in );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            if ( bytes_in == MPI_UNDEFINED || bytes_in % (int) sizeof(boundary_atom) != 0 )
            {
                fprintf( stderr, "[ERROR] p%d: PUREMD_RENBR_DEVICE: message of ghost atoms with a part of a record\n",
                        system->my_rank );
                MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
            }
            c[k] = bytes_in / (int) sizeof(boundary_atom);
        }

        if ( (size_t) (c[0] + c[1] + 1) > h_rbuf_cap )
        {
            if ( h_rbuf != NULL )
            {
                sfree_pinned( h_rbuf, __FILE__, __LINE__ );
            }
            h_rbuf_cap = (size_t) ((c[0] + c[1] + 1) * SAFE_ZONE) + 1024;
            h_rbuf = (boundary_atom *) smalloc_pinned( sizeof(boundary_atom) * h_rbuf_cap,
                    __FILE__, __LINE__ );
        }

        ret = MPI_Recv( h_rbuf, c[0] * (int) sizeof(boundary_atom), MPI_BYTE,
                nbr[0]->rank, tag + 2 * d + 1, comm, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        ret = MPI_Recv( h_rbuf + c[0], c[1] * (int) sizeof(boundary_atom), MPI_BYTE,
                nbr[1]->rank, tag + 2 * d, comm, MPI_STATUS_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        ret = MPI_Waitall( 2, req, MPI_STATUSES_IGNORE );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        if ( bad == FALSE && N + c[0] + c[1] >= cap )
        {
            bad = TRUE;
            rd_reason = 5;
            rd_reason_val[0] = n_new;
            rd_reason_val[1] = N + c[0] + c[1];
        }
        if ( bad == FALSE )
        {
            if ( c[0] + c[1] > 0 )
            {
                dx[0] = nbr[0]->prdc[d] * system->big_box.box_norms[d];
                dx[1] = nbr[1]->prdc[d] * system->big_box.box_norms[d];
                sCudaCheckMalloc( (void **) &d_rbuf, &d_rbuf_size,
                        sizeof(boundary_atom) * (c[0] + c[1]), __FILE__, __LINE__ );
                sCudaMemcpyAsync( d_rbuf, h_rbuf, sizeof(boundary_atom) * (c[0] + c[1]),
                        cudaMemcpyHostToDevice, s, __FILE__, __LINE__ );
                k_rebuild_ghost_unpack <<< (c[0] + c[1] + bs - 1) / bs, bs, 0, s >>>
                    ( rd_atoms, d_rbuf, N, c[0], c[0] + c[1], d, dx[0], dx[1] );
                cudaCheckError( );
                cudaStreamSynchronize( s );
            }

            res->scnt[2 * d] = cnt_lo;
            res->scnt[2 * d + 1] = cnt_hi;
            res->rstr[2 * d] = N;
            res->rcnt[2 * d] = c[0];
            res->rstr[2 * d + 1] = N + c[0];
            res->rcnt[2 * d + 1] = c[1];
            N += c[0] + c[1];
        }
    }

    h_out[0] = 1;
    h_out[1] = 0;
    if ( bad == FALSE )
    {
        /* grid cells of the ghost atoms */
        m = N - n_new;
        if ( m > 0 )
        {
            blocks = (m + bs - 1) / bs;

            k_rebuild_ghost_cells <<< blocks, bs, 0, s >>>
                ( rd_atoms, geo, d_cell_lim, d_cell_lim + total, n_new, m, 1,
                  cell_of, run_mark, d_err );
            cudaCheckError( );

            bytes = 0;
            cub::DeviceScan::InclusiveScan( NULL, bytes, run_mark, run_str, cub::Max( ), m, s );
            sCudaCheckMalloc( &d_temp, &d_temp_size, bytes, __FILE__, __LINE__ );
            cub::DeviceScan::InclusiveScan( d_temp, bytes, run_mark, run_str, cub::Max( ), m, s );
            cudaCheckError( );

            k_rebuild_ghost_bin <<< blocks, bs, 0, s >>>
                ( rd_atoms, d_cell_lim, d_cell_lim + total, n_new, m, cell_of, run_mark,
                  run_str, system->d_my_grid.str, system->d_my_grid.end, run_cnt, d_err );
            cudaCheckError( );
        }

        sCudaMemcpyAsync( h_out, d_err, sizeof(int) * 2,
                cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        if ( renbr_dev_mode == 2 )
        {
            /* grid cell ranges for the comparison: the host path overwrites them */
            srealloc_check( (void **) &rd_h_grid, &rd_h_grid_size, sizeof(int) * 2 * total,
                    TRUE, SAFE_ZONE, __FILE__, __LINE__ );
            sCudaMemcpyAsync( rd_h_grid, system->d_my_grid.str, sizeof(int) * total,
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
            sCudaMemcpyAsync( rd_h_grid + total, system->d_my_grid.end, sizeof(int) * total,
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        }
        cudaStreamSynchronize( s );
    }

    ok = (bad == FALSE && h_out[0] == 0) ? TRUE : FALSE;
    if ( bad == FALSE && h_out[0] != 0 )
    {
        rd_reason = 10 + h_out[0];
        rd_reason_val[0] = n_new;
        rd_reason_val[1] = N;
    }
    ret = MPI_Allreduce( MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    res->n = n_new;
    res->N = N;
    res->max_cell = h_out[1];

    return ok;
}



/* one line from each rank that could not build the step on the device (first cases only) */
static void Renbr_Dev_Report_Reason( reax_system const * const system, int step )
{
    if ( rd_reason != 0 && rd_reason_printed < 5 )
    {
        fprintf( stderr, "[INFO] p%d: step %d: reneighboring step not built on the device, reason %d (atoms of the rank %d, with ghost atoms %d, capacity %d)\n",
                system->my_rank, step, rd_reason, rd_reason_val[0], rd_reason_val[1],
                rd_reason_val[2] );
        ++rd_reason_printed;
    }
}

/* The atoms built by Renbr_Dev_Build become the atoms of the rank */
static void Renbr_Dev_Commit( reax_system * const system,
        control_params const * const control, storage * const workspace,
        mpi_datatypes * const mpi_data, renbr_dev_result const * const res )
{
    int p;
    grid const * const g = &system->my_grid;
    cudaStream_t const s = control->gpu_streams[0];

    sCudaMemcpyAsync( system->d_my_atoms, rd_atoms, sizeof(reax_atom) * res->N,
            cudaMemcpyDeviceToDevice, s, __FILE__, __LINE__ );

    for ( p = 0; p < 6; ++p )
    {
        system->my_nbrs[p].atoms_str = res->rstr[p];
        system->my_nbrs[p].atoms_cnt = res->rcnt[p];
        mpi_data->out_buffers[p].cnt = res->scnt[p];
        mpi_data->d_out_buffers[p].cnt = -1;

        /* host copies of the index lists for the setup of the exchanges */
        if ( res->scnt[p] > 0 )
        {
            srealloc_check( (void **) &mpi_data->out_buffers[p].index,
                    &mpi_data->out_buffers[p].index_size, sizeof(int) * res->scnt[p],
                    TRUE, SAFE_ZONE, __FILE__, __LINE__ );
            sCudaMemcpyAsync( mpi_data->out_buffers[p].index,
                    mpi_data->d_out_buffers[p].index, sizeof(int) * res->scnt[p],
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
        }
    }

    system->n = res->n;
    system->N = res->N;
    gpu_ghost_src_ok = FALSE;

    /* Bin_My_Atoms: capacity of the host grid cells */
    if ( res->max_cell >= (int) CEIL( g->max_atoms * DANGER_ZONE ) )
    {
        workspace->realloc[RE_GCELL_ATOMS] = MAX( (int) CEIL( res->max_cell * SAFE_ZONE ),
                MIN_GCELL_POPL );
    }
    else
    {
        workspace->realloc[RE_GCELL_ATOMS] = -1;
    }

    cudaStreamSynchronize( s );
    ++rd_n_dev;
}


/* PUREMD_RENBR_DEVICE=2: the atoms built on the device against those of Comm_Atoms
 * (called after it, before anything of it is copied to the device) */
static void Renbr_Dev_Compare( reax_system const * const system,
        control_params const * const control, mpi_datatypes const * const mpi_data,
        renbr_dev_result const * const res, int built )
{
    static long steps = 0, not_built = 0, diffs = 0;
    static reax_atom *h_atoms = NULL;
    static size_t h_atoms_size = 0;
    static int *h_idx = NULL;
    static size_t h_idx_size = 0;
    int i, k, p, shown;
    long nd;
    reax_atom const *a, *b;
    grid const * const g = &system->my_grid;
    cudaStream_t const s = control->gpu_streams[0];

    ++steps;
    nd = 0;
    shown = 0;

#define RD_DIFF( cond, ... ) \
    if ( cond ) { ++nd; if ( diffs == 0 && shown < 8 ) { ++shown; fprintf( stderr, __VA_ARGS__ ); } }

    if ( built == FALSE )
    {
        ++not_built;
    }
    else
    {
        RD_DIFF( res->n != system->n || res->N != system->N,
                "[INFO] p%d: device n %d N %d, host n %d N %d\n",
                system->my_rank, res->n, res->N, system->n, system->N );

        for ( p = 0; p < 6; ++p )
        {
            RD_DIFF( res->rstr[p] != system->my_nbrs[p].atoms_str
                    || res->rcnt[p] != system->my_nbrs[p].atoms_cnt
                    || res->scnt[p] != mpi_data->out_buffers[p].cnt,
                    "[INFO] p%d: neighbor %d: device ghosts %d + %d, list %d; host %d + %d, list %d\n",
                    system->my_rank, p, res->rstr[p], res->rcnt[p], res->scnt[p],
                    system->my_nbrs[p].atoms_str, system->my_nbrs[p].atoms_cnt,
                    mpi_data->out_buffers[p].cnt );

            if ( res->scnt[p] > 0 && res->scnt[p] == mpi_data->out_buffers[p].cnt )
            {
                srealloc_check( (void **) &h_idx, &h_idx_size, sizeof(int) * res->scnt[p],
                        TRUE, SAFE_ZONE, __FILE__, __LINE__ );
                sCudaMemcpyAsync( h_idx, mpi_data->d_out_buffers[p].index,
                        sizeof(int) * res->scnt[p], cudaMemcpyDeviceToHost, s,
                        __FILE__, __LINE__ );
                cudaStreamSynchronize( s );
                for ( i = 0; i < res->scnt[p]; ++i )
                {
                    RD_DIFF( h_idx[i] != mpi_data->out_buffers[p].index[i],
                            "[INFO] p%d: list %d entry %d: device %d, host %d\n",
                            system->my_rank, p, i, h_idx[i],
                            mpi_data->out_buffers[p].index[i] );
                }
            }
        }

        if ( res->n == system->n && res->N == system->N )
        {
            srealloc_check( (void **) &h_atoms, &h_atoms_size, sizeof(reax_atom) * res->N,
                    TRUE, SAFE_ZONE, __FILE__, __LINE__ );
            sCudaMemcpyAsync( h_atoms, rd_atoms, sizeof(reax_atom) * res->N,
                    cudaMemcpyDeviceToHost, s, __FILE__, __LINE__ );
            cudaStreamSynchronize( s );

            for ( i = 0; i < res->N; ++i )
            {
                a = &h_atoms[i];
                b = &system->my_atoms[i];
                k = (a->orig_id != b->orig_id || a->type != b->type
                        || a->num_bonds != b->num_bonds || a->num_hbonds != b->num_hbonds
                        || a->x[0] != b->x[0] || a->x[1] != b->x[1] || a->x[2] != b->x[2]
                        || a->q != b->q || a->imprt_id != b->imprt_id) ? 1 : 0;
                if ( i < res->n )
                {
                    for ( p = 0; p < 3; ++p )
                    {
                        if ( a->v[p] != b->v[p] || a->f_old[p] != b->f_old[p] )
                        {
                            k = 1;
                        }
                    }
                    for ( p = 0; p < 4; ++p )
                    {
                        if ( a->s[p] != b->s[p] || a->t[p] != b->t[p] )
                        {
                            k = 1;
                        }
                    }
                }
                RD_DIFF( k != 0,
                        "[INFO] p%d: atom %d (%s): device id %d type %d x %.15g %.15g %.15g q %.15g import %d; host id %d type %d x %.15g %.15g %.15g q %.15g import %d\n",
                        system->my_rank, i, (i < res->n) ? "native" : "ghost",
                        a->orig_id, a->type, a->x[0], a->x[1], a->x[2], a->q, a->imprt_id,
                        b->orig_id, b->type, b->x[0], b->x[1], b->x[2], b->q, b->imprt_id );
            }
        }

        for ( i = 0; i < g->total; ++i )
        {
            RD_DIFF( rd_h_grid[i] != g->str[i] || rd_h_grid[g->total + i] != g->end[i],
                    "[INFO] p%d: grid cell %d: device %d to %d, host %d to %d\n",
                    system->my_rank, i, rd_h_grid[i], rd_h_grid[g->total + i],
                    g->str[i], g->end[i] );
        }
    }
#undef RD_DIFF

    diffs += nd;

    if ( steps == 1 || steps % 20 == 0 )
    {
        fprintf( stderr, "[INFO] p%d: reneighboring on the device against the host exchange: %ld steps, %ld differing values, %ld steps not built on the device (n %d, N %d)\n",
                system->my_rank, steps, diffs, not_built, system->n, system->N );
    }
}


GPU_GLOBAL void k_save_ref_positions( reax_atom const * const my_atoms,
        rvec * const xref, int n )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    xref[i][0] = my_atoms[i].x[0];
    xref[i][1] = my_atoms[i].x[1];
    xref[i][2] = my_atoms[i].x[2];
}


GPU_GLOBAL void k_check_displacement( reax_atom const * const my_atoms,
        rvec const * const xref, real thr2, int n, int * const flag )
{
    int i;
    real d0, d1, d2;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    d0 = my_atoms[i].x[0] - xref[i][0];
    d1 = my_atoms[i].x[1] - xref[i][1];
    d2 = my_atoms[i].x[2] - xref[i][2];

    if ( d0 * d0 + d1 * d1 + d2 * d2 > thr2 ) {
        *flag = 1;
    }
}


/* both displacement checks of GPU_Displacement_Exceeded in one kernel:
 * flag[0] for xref and thr2, flag[1] for xref_b and thr2_b */
GPU_GLOBAL void k_check_displacement2( reax_atom const * const my_atoms,
        rvec const * const xref, real thr2, rvec const * const xref_b, real thr2_b,
        int n, int * const flag )
{
    int i;
    real d0, d1, d2;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    d0 = my_atoms[i].x[0] - xref[i][0];
    d1 = my_atoms[i].x[1] - xref[i][1];
    d2 = my_atoms[i].x[2] - xref[i][2];

    if ( d0 * d0 + d1 * d1 + d2 * d2 > thr2 ) {
        flag[0] = 1;
    }

    d0 = my_atoms[i].x[0] - xref_b[i][0];
    d1 = my_atoms[i].x[1] - xref_b[i][1];
    d2 = my_atoms[i].x[2] - xref_b[i][2];

    if ( d0 * d0 + d1 * d1 + d2 * d2 > thr2_b ) {
        flag[1] = 1;
    }
}


/* positions of the native atoms at the last neighbor list rebuild */
static rvec *d_xref = NULL;
static int *d_disp_flag = NULL;
static int xref_cap = 0, xref_n = -1;
/* step 47: the displacement check of the bond candidates (gpu_forces.cu) shares
 * the kernel launch point and the readback of the neighbor list check */
extern rvec *d_bond_xref;
extern real gpu_bond_cand_thr2;
extern int gpu_bond_cand_host_flag;


static void GPU_Save_Reference_Positions( reax_system const * const system,
        control_params const * const control )
{
    if ( xref_cap < system->n ) {
        if ( d_xref != NULL ) {
            cudaFree( d_xref );
        }
        xref_cap = (int) (system->n * 1.2) + 1;
        cudaMalloc( (void **) &d_xref, sizeof(rvec) * xref_cap );
        cudaCheckError( );
    }
    if ( d_disp_flag == NULL ) {
        cudaMalloc( (void **) &d_disp_flag, sizeof(int) * 2 );
        cudaCheckError( );
    }

    k_save_ref_positions <<< control->blocks_n, control->gpu_block_size,
                         0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, d_xref, system->n );
    cudaCheckError( );

    xref_n = system->n;
}


/* mgpu step 151: on by default, PUREMD_BOND_CAND_SYNC=0 turns it off; see
 * GPU_Displacement_Exceeded */
static int Bond_Cand_Sync( reax_system const * const system )
{
    static int mode = -1;

    if ( mode < 0 ) {
        char const * const e = getenv( "PUREMD_BOND_CAND_SYNC" );

        mode = (e == NULL || atoi( e ) == 1) ? TRUE : FALSE;
        if ( mode == TRUE && e != NULL && system->my_rank == MASTER_NODE ) {
            fprintf( stderr, "[INFO] bond candidates collected again on all ranks in the same steps (PUREMD_BOND_CAND_SYNC=1)\n" );
        }
    }

    return mode;
}


/* returns: TRUE if some native atom has moved more than half the Verlet
 * buffer since the last rebuild (or no reference positions exist yet) */
static int GPU_Displacement_Exceeded( reax_system const * const system,
        control_params const * const control )
{
    int flag[2], bchk, exceeded, ret;
    real half_skin;

    /* mgpu fix: with several ranks the rebuild decision must be the same on
     * every rank (a rebuild step exchanges atoms between all ranks), so the
     * local decision is reduced over all ranks */
    if ( xref_n != system->n ) {
        exceeded = TRUE;
        if ( control->nprocs > 1 && Bond_Cand_Sync( system ) == TRUE ) {
            /* the same two flags as below (a new neighbor list collects the bond
             * candidates anyway) */
            int red[2];

            red[0] = exceeded;
            red[1] = -1;
            ret = MPI_Allreduce( MPI_IN_PLACE, red, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
            exceeded = red[0];
        } else if ( control->nprocs > 1 ) {
            ret = MPI_Allreduce( MPI_IN_PLACE, &exceeded, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
            Check_MPI_Error( ret, __FILE__, __LINE__ );
        }
        return exceeded;
    }

    flag[0] = 0;
    flag[1] = 0;
    half_skin = 0.5 * (control->vlist_cut - control->nonb_cut);
    bchk = (d_bond_xref != NULL && gpu_bond_cand_thr2 > 0.0) ? TRUE : FALSE;

    cudaMemsetAsync( d_disp_flag, 0, sizeof(int) * 2, control->gpu_streams[0] );
    if ( bchk == TRUE ) {
        k_check_displacement2 <<< control->blocks_n, control->gpu_block_size,
                              0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, d_xref, half_skin * half_skin,
              d_bond_xref, gpu_bond_cand_thr2, system->n, d_disp_flag );
    } else {
        k_check_displacement <<< control->blocks_n, control->gpu_block_size,
                             0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, d_xref, half_skin * half_skin, system->n, d_disp_flag );
    }
    cudaCheckError( );
    cudaMemcpyAsync( flag, d_disp_flag, sizeof(int) * 2, cudaMemcpyDeviceToHost,
            control->gpu_streams[0] );
    cudaStreamSynchronize( control->gpu_streams[0] );

    gpu_bond_cand_host_flag = (bchk == TRUE) ? ((flag[1] != 0) ? 1 : 0) : -1;

    exceeded = (flag[0] != 0) ? TRUE : FALSE;
    if ( control->nprocs > 1 && Bond_Cand_Sync( system ) == TRUE ) {
        /* mgpu step 151 (PUREMD_BOND_CAND_SYNC=1): the bond candidates are collected
         * again on every rank in the step in which one rank needs it. Decided per rank,
         * the ranks collect in different steps and every such step waits for the
         * collecting rank. The reduction of the neighbor list decision carries the
         * second flag. */
        int red[2];

        red[0] = exceeded;
        red[1] = gpu_bond_cand_host_flag;
        ret = MPI_Allreduce( MPI_IN_PLACE, red, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
        exceeded = red[0];
        if ( bchk == TRUE ) {
            gpu_bond_cand_host_flag = red[1];
        }
    } else if ( control->nprocs > 1 ) {
        ret = MPI_Allreduce( MPI_IN_PLACE, &exceeded, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }

    return exceeded;
}



/* mgpu step 151 (diagnostic, PUREMD_EVT_TIMING=1): wall time of the parts of a
 * reneighboring step of the NVE integrator, the device idle at every mark (so the
 * step itself is slower with the switch); one line per 20 such steps from the first
 * and the last rank, with the force computation of the other steps for comparison */
enum
{
    EVS_TO_HOST = 0, EVS_HOST = 1, EVS_LISTS = 2, EVS_REALLOC = 3, EVS_TO_DEV = 4,
    EVS_RESET = 5, EVS_NBRS = 6, EVS_FORCES = 7, EVS_FORCES_ORD = 8, EVS_NUM = 9
};
static int evs_on = -1;
static double evs_t[EVS_NUM], evs_last = 0.0;
static long evs_n = 0, evs_n_ord = 0;

static int Evs_On( void )
{
    if ( evs_on < 0 ) {
        char const * const e = getenv( "PUREMD_EVT_TIMING" );
        int i;

        evs_on = (e != NULL && atoi( e ) == 1) ? TRUE : FALSE;
        for ( i = 0; i < EVS_NUM; ++i ) {
            evs_t[i] = 0.0;
        }
    }

    return evs_on;
}

/* slot < 0: start of an interval */
static void Evs_Mark( int slot )
{
    double now;

    if ( Evs_On( ) == FALSE ) {
        return;
    }

    cudaDeviceSynchronize( );
    now = MPI_Wtime( );
    if ( slot >= 0 ) {
        evs_t[slot] += now - evs_last;
    }
    evs_last = now;
}

static void Evs_Print( reax_system const * const system, control_params const * const control )
{
    int i;

    if ( evs_n % 20 == 0 && (system->my_rank == MASTER_NODE || system->my_rank == control->nprocs - 1) ) {
        fprintf( stderr, "[INFO] p%d: reneighboring step, mean of %ld (n %d, N %d), ms: atoms to host %.3f | exchange on the %s %.3f | exchange lists %.3f | reallocation %.3f | atoms to device %.3f | grid, reset %.3f | neighbor list %.3f | forces %.3f (other steps %.3f)\n",
                system->my_rank, evs_n, system->n, system->N,
                1.0e3 * evs_t[EVS_TO_HOST] / evs_n,
                (renbr_dev_mode == 1) ? "device" : "host", 1.0e3 * evs_t[EVS_HOST] / evs_n,
                1.0e3 * evs_t[EVS_LISTS] / evs_n, 1.0e3 * evs_t[EVS_REALLOC] / evs_n,
                1.0e3 * evs_t[EVS_TO_DEV] / evs_n, 1.0e3 * evs_t[EVS_RESET] / evs_n,
                1.0e3 * evs_t[EVS_NBRS] / evs_n, 1.0e3 * evs_t[EVS_FORCES] / evs_n,
                (evs_n_ord > 0) ? 1.0e3 * evs_t[EVS_FORCES_ORD] / evs_n_ord : 0.0 );
        for ( i = 0; i < EVS_NUM; ++i ) {
            evs_t[i] = 0.0;
        }
        evs_n = 0;
        evs_n_ord = 0;
    }
}


int GPU_Velocity_Verlet_NVE( reax_system *system, control_params *control,
        simulation_data *data, storage *workspace, reax_list **lists,
        output_controls *out_control, mpi_datatypes *mpi_data )
{
    int steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE, gpu_copy = FALSE;
    static int host_comm = TRUE;
    int rd_built, rd_done;
    renbr_dev_result rd_res;
    real dt;

    ret = SUCCESS;
    rd_built = FALSE;
    rd_done = FALSE;
    dt = control->dt;
    steps = data->step - data->prev_steps;
    if ( control->reneighbor_disp == 0 ) {
        renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;
    } else {
        /* displacement-triggered: decided after the position update below
         * and kept across retries of this step */
        renbr = control->renbr_now;
    }

    if ( verlet_part1_done == FALSE ) {
        Velocity_Verlet_Part1( system, control, dt );

        if ( control->reneighbor_disp != 0 ) {
            renbr = GPU_Displacement_Exceeded( system, control );
            control->renbr_now = renbr;
        }

        GPU_Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        /* single rank: refresh the ghost positions or, on rebuild steps,
         * exchange and bin all atoms on the device, and skip the atom round
         * trip through the host */
        /* PUREMD_MGPU_AUTO=1: a candidate of the exchange path has had its steps: the
         * ghost region is set up again from the same lists, with the next candidate */
        if ( GPU_Halo_Auto_Step( (out_control->energy_update_freq > 0
                    && data->step % out_control->energy_update_freq == 0) ? TRUE : FALSE ) == TRUE && renbr == FALSE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }

        host_comm = TRUE;
        if ( renbr == FALSE
                && GPU_Comm_Positions_Self( system, control, mpi_data ) == TRUE ) {
            host_comm = FALSE;
        } else if ( renbr == FALSE
                && GPU_Halo_Positions( system, control, mpi_data ) == TRUE ) {
            /* several ranks: ghost positions on the device (mgpu step 2a) */
            host_comm = FALSE;
        } else if ( renbr == TRUE
                && GPU_Comm_Atoms_Self( system, control, workspace, mpi_data ) == TRUE ) {
            host_comm = FALSE;
        } else if ( renbr == TRUE && Renbr_Dev_Mode( system, control ) != 0 ) {
            /* several ranks: the atoms of a reneighboring step on the device
             * (PUREMD_RENBR_DEVICE) */
            Evs_Mark( -1 );
            rd_built = Renbr_Dev_Build( system, control, mpi_data, &rd_res );
            if ( rd_built == TRUE && renbr_dev_mode == 1 ) {
                Renbr_Dev_Commit( system, control, workspace, mpi_data, &rd_res );
                host_comm = FALSE;
                rd_done = TRUE;
                Evs_Mark( EVS_HOST );
            } else if ( renbr_dev_mode == 1 ) {
                if ( rd_n_host < 3 && (renbr_dev_show == TRUE || rd_n_dev > 0)
                        && system->my_rank == MASTER_NODE ) {
                    fprintf( stderr, "[INFO] step %d: reneighboring on the device not possible on at least one rank (after %ld steps on the device), exchange on the host\n",
                            data->step, rd_n_dev );
                }
                ++rd_n_host;
            }
            if ( rd_built == FALSE && host_atoms_cap >= 0 ) {
                Renbr_Dev_Report_Reason( system, data->step );
            }
        }

        if ( host_comm == TRUE ) {
            if ( renbr == TRUE ) {
                Evs_Mark( -1 );
            }
            GPU_Copy_Atoms_Device_to_Host( system, control );
            if ( renbr == TRUE ) {
                Evs_Mark( EVS_TO_HOST );
            }
            Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

            if ( renbr == TRUE ) {
                host_atoms_cap = system->total_cap;
                Evs_Mark( EVS_HOST );
                if ( renbr_dev_mode == 2 ) {
                    Renbr_Dev_Compare( system, control, mpi_data, &rd_res, rd_built );
                }
            }
        }

#if defined(GPU_DEVICE_PACK)
        if ( renbr == TRUE ) {
            //TODO: remove once Comm_Atoms ported
            GPU_Copy_MPI_Data_Host_to_Device( control, mpi_data );
        }
#else
        if ( renbr == TRUE && (host_comm == TRUE || rd_done == TRUE) ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
            Evs_Mark( EVS_LISTS );
        }
#endif

        GPU_Init_Block_Sizes( system, control );

        verlet_part1_done = TRUE;
    }

    if ( renbr == TRUE ) {
        Evs_Mark( -1 );
    }
    GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );
    if ( renbr == TRUE ) {
        Evs_Mark( EVS_REALLOC );
    }

    if ( gpu_copy == FALSE ) {
        if ( host_comm == TRUE ) {
            GPU_Copy_Atoms_Host_to_Device( system, control );
        }
        if ( renbr == TRUE ) {
            Evs_Mark( EVS_TO_DEV );
        }

        if ( renbr == TRUE && control->reneighbor_disp != 0 ) {
            GPU_Save_Reference_Positions( system, control );
        }

        if ( renbr == TRUE && host_comm == TRUE ) {
            GPU_Copy_Grid_Host_to_Device( control, &system->my_grid, &system->d_my_grid );
        }

        GPU_Reset( system, control, data, workspace, lists, renbr );
        if ( renbr == TRUE ) {
            Evs_Mark( EVS_RESET );
        }

        gpu_copy = TRUE;
    }

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        /* refresh the per-atom neighbor capacities before building the list,
         * so that a single build per reneighboring step suffices */
        GPU_Estimate_Num_Neighbors( system, control, data );

        if ( system->total_far_nbrs > lists[FAR_NBRS]->max_intrs ) {
            /* list too small: reallocate in GPU_Reallocate_Part2 and retry */
            workspace->realloc[RE_FAR_NBRS] = TRUE;
            ret = FAILURE;
        } else {
            GPU_Init_Neighbor_Indices( system, control, lists[FAR_NBRS] );

            ret = GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );

            if ( ret == SUCCESS ) {
                gen_nbr_list = TRUE;
            }
        }
    }
    if ( renbr == TRUE ) {
        Evs_Mark( EVS_NBRS );
    } else {
        Evs_Mark( -1 );
    }

    if ( ret == SUCCESS ) {
        ret = GPU_Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }
    Evs_Mark( (renbr == TRUE) ? EVS_FORCES : EVS_FORCES_ORD );

    if ( ret == SUCCESS ) {
        Velocity_Verlet_Part2( system, control, dt );

        verlet_part1_done = FALSE;
        gpu_copy = FALSE;
        gen_nbr_list = FALSE;

        if ( Evs_On( ) == TRUE ) {
            if ( renbr == TRUE ) {
                ++evs_n;
                Evs_Print( system, control );
            } else {
                ++evs_n_ord;
            }
        }
    }

    return ret;
}


int GPU_Velocity_Verlet_Nose_Hoover_NVT_Klein( reax_system* system,
        control_params* control, simulation_data *data, storage *workspace,
        reax_list **lists, output_controls *out_control, mpi_datatypes *mpi_data )
{
    int itr, steps, renbr, ret, ret_mpi;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE, gpu_copy = FALSE;
    real *d_my_ekin, *d_total_my_ekin;
    real dt, dt_sqr;
    real my_ekin, new_ekin;
    real G_xi_new, v_xi_new, v_xi_old;
    thermostat *therm;

    ret = SUCCESS;
    dt = control->dt;
    dt_sqr = SQR(dt);
    therm = &data->therm;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        Velocity_Verlet_Nose_Hoover_NVT_Part1( system, control, dt );
    
        /* Compute xi(t + dt) */
        therm->xi += therm->v_xi * dt + 0.5 * dt_sqr * therm->G_xi;

        GPU_Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        if ( renbr == TRUE ) {
            Update_Grid( system, control, MPI_COMM_WORLD );
        }

        /* PUREMD_MGPU_AUTO=1: next candidate of the exchange path (see Velocity_Verlet_NVE) */
        if ( GPU_Halo_Auto_Step( (out_control->energy_update_freq > 0
                    && data->step % out_control->energy_update_freq == 0) ? TRUE : FALSE ) == TRUE && renbr == FALSE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }

        GPU_Copy_Atoms_Device_to_Host( system, control );
        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

#if defined(GPU_DEVICE_PACK)
        if ( renbr == TRUE ) {
            //TODO: remove once Comm_Atoms ported
            GPU_Copy_MPI_Data_Host_to_Device( control, mpi_data );
        }
#else
        if ( renbr == TRUE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }
#endif

        GPU_Init_Block_Sizes( system, control );

        verlet_part1_done = TRUE;
    }

    GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( gpu_copy == FALSE ) {
        GPU_Copy_Atoms_Host_to_Device( system, control );

        if ( renbr == TRUE ) {
            GPU_Copy_Grid_Host_to_Device( control, &system->my_grid, &system->d_my_grid );
        }

        GPU_Reset( system, control, data, workspace, lists, renbr );

        gpu_copy = TRUE;
    }

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            GPU_Estimate_Num_Neighbors( system, control, data );
        }
    }

    if ( ret == SUCCESS ) {
        ret = GPU_Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        /* Compute iteration constants for each atom's velocity */
        Velocity_Verlet_Nose_Hoover_NVT_Part2( system, control,
                workspace->d_workspace, dt, therm->v_xi );
    
        v_xi_new = therm->v_xi_old + 2.0 * dt * therm->G_xi;
        my_ekin = G_xi_new = v_xi_old = 0;
        itr = 0;

        sCudaMalloc( (void **) &d_my_ekin, sizeof(real) * system->n,
                __FILE__, __LINE__ );
        sCudaMalloc( (void **) &d_total_my_ekin, sizeof(real),
                __FILE__, __LINE__ );

        do {
            itr++;
    
            /* new values become old in this iteration */
            v_xi_old = v_xi_new;
    
            my_ekin = Velocity_Verlet_Nose_Hoover_NVT_Part3( system, control,
                    workspace->d_workspace, dt, v_xi_old,
                    d_my_ekin, d_total_my_ekin );
    
            ret_mpi = MPI_Allreduce( &my_ekin, &new_ekin, 1, MPI_DOUBLE, MPI_SUM,
                    mpi_data->comm_mesh3D  );
            Check_MPI_Error( ret_mpi, __FILE__, __LINE__ );
    
            G_xi_new = control->Tau_T * ( 2.0 * new_ekin - data->N_f * K_B * control->T );
            v_xi_new = therm->v_xi + 0.5 * dt * ( therm->G_xi + G_xi_new );
        } while ( FABS(v_xi_new - v_xi_old) > 1e-5 );
        therm->v_xi_old = therm->v_xi;
        therm->v_xi = v_xi_new;
        therm->G_xi = G_xi_new;

        sCudaFree( d_total_my_ekin, __FILE__, __LINE__ );
        sCudaFree( d_my_ekin, __FILE__, __LINE__ );

        verlet_part1_done = FALSE;
        gpu_copy = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* uses Berendsen-type coupling for both T and P.
   All box dimensions are scaled by the same amount,
   there is no change in the angles between axes. */
int GPU_Velocity_Verlet_Berendsen_NVT( reax_system* system, control_params* control,
        simulation_data *data, storage *workspace, reax_list **lists,
        output_controls *out_control, mpi_datatypes *mpi_data )
{
    int steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE, gpu_copy = FALSE;
    real dt, lambda;

    ret = SUCCESS;
    dt = control->dt;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        Velocity_Verlet_Part1( system, control, dt );

        GPU_Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        if ( renbr == TRUE ) {
            Update_Grid( system, control, MPI_COMM_WORLD );
        }

        /* PUREMD_MGPU_AUTO=1: next candidate of the exchange path (see Velocity_Verlet_NVE) */
        if ( GPU_Halo_Auto_Step( (out_control->energy_update_freq > 0
                    && data->step % out_control->energy_update_freq == 0) ? TRUE : FALSE ) == TRUE && renbr == FALSE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }

        GPU_Copy_Atoms_Device_to_Host( system, control );
        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

#if defined(GPU_DEVICE_PACK)
        if ( renbr == TRUE ) {
            //TODO: remove once Comm_Atoms ported
            GPU_Copy_MPI_Data_Host_to_Device( control, mpi_data );
        }
#else
        if ( renbr == TRUE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }
#endif

        GPU_Init_Block_Sizes( system, control );

        verlet_part1_done = TRUE;
    }

    GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( gpu_copy == FALSE ) {
        GPU_Copy_Atoms_Host_to_Device( system, control );

        if ( renbr == TRUE ) {
            GPU_Copy_Grid_Host_to_Device( control, &system->my_grid, &system->d_my_grid );
        }

        GPU_Reset( system, control, data, workspace, lists, renbr );

        gpu_copy = TRUE;
    }

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            GPU_Estimate_Num_Neighbors( system, control, data );
        }
    }

    if ( ret == SUCCESS ) {
        ret = GPU_Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        Velocity_Verlet_Part2( system, control, dt );

        /* temperature scaler */
        GPU_Compute_Kinetic_Energy( system, control, workspace,
                data, mpi_data->comm_mesh3D );

        lambda = 1.0 + ((dt * 1.0e-12) / control->Tau_T)
            * (control->T / data->therm.T - 1.0);
        
        if ( lambda < MIN_dT ) {
            lambda = MIN_dT;
        }

        lambda = SQRT( lambda );

        if ( lambda > MAX_dT ) {
            lambda = MAX_dT;
        }

        /* Scale velocities and positions at t+dt */
        GPU_Scale_Velocities_Berendsen_NVT( system, control, lambda );

        GPU_Compute_Kinetic_Energy( system, control, workspace,
                data, mpi_data->comm_mesh3D );

        verlet_part1_done = FALSE;
        gpu_copy = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* uses Berendsen-type coupling for both T and P.
 * All box dimensions are scaled by the same amount,
 * there is no change in the angles between axes. */
int GPU_Velocity_Verlet_Berendsen_NPT( reax_system* system, control_params* control,
        simulation_data *data, storage *workspace, reax_list **lists,
        output_controls *out_control, mpi_datatypes *mpi_data )
{
    int steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE, gpu_copy = FALSE;
    real dt;

    ret = SUCCESS;
    dt = control->dt;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        Velocity_Verlet_Part1( system, control, dt );

        GPU_Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        if ( renbr == TRUE ) {
            Update_Grid( system, control, MPI_COMM_WORLD );
        }

        /* PUREMD_MGPU_AUTO=1: next candidate of the exchange path (see Velocity_Verlet_NVE) */
        if ( GPU_Halo_Auto_Step( (out_control->energy_update_freq > 0
                    && data->step % out_control->energy_update_freq == 0) ? TRUE : FALSE ) == TRUE && renbr == FALSE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }

        GPU_Copy_Atoms_Device_to_Host( system, control );
        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

#if defined(GPU_DEVICE_PACK)
        if ( renbr == TRUE ) {
            //TODO: remove once Comm_Atoms ported
            GPU_Copy_MPI_Data_Host_to_Device( control, mpi_data );
        }
#else
        if ( renbr == TRUE ) {
            GPU_Copy_Self_Ghost_Index_Host_to_Device( system, control, mpi_data );
        }
#endif

        GPU_Init_Block_Sizes( system, control );

        verlet_part1_done = TRUE;
    }

    GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( gpu_copy == FALSE ) {
        GPU_Copy_Atoms_Host_to_Device( system, control );

        if ( renbr == TRUE ) {
            GPU_Copy_Grid_Host_to_Device( control, &system->my_grid, &system->d_my_grid );
        }

        GPU_Reset( system, control, data, workspace, lists, renbr );

        gpu_copy = TRUE;
    }

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            GPU_Estimate_Num_Neighbors( system, control, data );
        }
    }

    if ( ret == SUCCESS ) {
        ret = GPU_Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        Velocity_Verlet_Part2( system, control, dt );

        GPU_Compute_Kinetic_Energy( system, control,
                workspace, data, mpi_data->comm_mesh3D );
        GPU_Compute_Pressure( system, control,
                workspace, data, mpi_data );
        GPU_Scale_Box( system, control,
                workspace, data, mpi_data );

        verlet_part1_done = FALSE;
        gpu_copy = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}
