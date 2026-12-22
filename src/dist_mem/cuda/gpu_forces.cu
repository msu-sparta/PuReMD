
#include "gpu_forces.h"

#include "gpu_acks2.h"
#include "gpu_allocate.h"

#include "gpu_bonds.h"
#include "gpu_bond_orders.h"
#include "gpu_box.h"
#include "gpu_charges.h"
#include "gpu_copy.h"
#include "gpu_helpers.h"
#include "gpu_hydrogen_bonds.h"
#include "gpu_list.h"
#include "gpu_multi_body.h"
#include "gpu_neighbors.h"
#include "gpu_nonbonded.h"
#include "gpu_reduction.h"
#include "gpu_reset_tools.h"
#include "gpu_spar_lin_alg.h"
#include "gpu_system_props.h"
#include "gpu_torsion_angles.h"
#include "gpu_utils.h"
#include "gpu_valence_angles.h"

#include "../basic_comm.h"
#include "../comm_tools.h"
#include "../forces.h"
#include "../index_utils.h"
#include "../tool_box.h"
#include "../vector.h"

#include <stdio.h>
#include <stdlib.h>

#include <cub/util_ptx.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_scan.cuh>


#define FULL_WARP_MASK FULL_LANE_MASK


typedef enum
{
    DIAGONAL = 0,
    OFF_DIAGONAL = 1,
} MATRIX_ENTRY_POSITION;


/* incremented whenever the charge matrix is rebuilt (see gpu_spar_lin_alg.cu) */
extern int gpu_cm_vals_gen;
/* single rank: ghost atom -> native source atom (gpu_copy.cu) */
extern int *gpu_ghost_src;
extern int gpu_ghost_src_ok;

/* step 46: factorized sparse approximate inverse (FSAI) preconditioner G for the
 * QEq solver, M^{-1} = G^T G, G lower triangular, stored column-major (ELL):
 * entry k of row i is at [k * gpu_fsai_n + i] (see gpu_spar_lin_alg.cu) */
#define FSAI_KMAX (32)
/* memfix: row alignment of the bond list (entries) */
#define GPU_ROW_ALIGN (8)
/* set from the control keywords qeq_fsai and fsai_k in GPU_Init_Forces */
int gpu_fsai_on = -1;
int gpu_fsai_K = FSAI_KMAX;
int gpu_fsai_n = 0;
/* rows stored (and the stride of the column-major arrays): gpu_fsai_n, or with the rows of
 * ghost atoms (gpu_fsai_xr == 2, mgpu step 151) the number of native and ghost atoms */
int gpu_fsai_rows = 0;

/* step 152, PUREMD_GHOST_TRIM (see gpu_ghost_trim below), state shared with
 * gpu_bond_orders.cu and gpu_neighbors.cu:
 * gpu_ghost_trim_now  1 while a force computation works on the trimmed lists
 * gpu_bond_hop_dev    hop marks of the ghost atoms from the last bond candidate build
 * gpu_bond_stamp_dev  one int on the device: the stamp of that build (mark = stamp + hop)
 * gpu_far_gg_end      compare mode: per atom, the end of the pairs of its far neighbor
 *                     row that the trimmed list keeps (they come first in the row)
 * gpu_trim_gg_viol    one int on the device: pairs beyond that end that a reader of
 *                     ghost rows has used (must stay 0) */
int gpu_ghost_trim_now = 0;
int *gpu_bond_hop_dev = NULL;
int *gpu_bond_stamp_dev = NULL;
int *gpu_far_gg_end = NULL;
int *gpu_trim_gg_viol = NULL;


/* Ghost trim, read once: 1 (always with the bond candidate list), 0 without it;
 * PUREMD_GHOST_TRIM=2 compare mode, =3 its baseline (test modes) */
int GPU_Ghost_Trim_Mode( control_params const * const control )
{
    static int mode = -1;

    if ( mode == -1 ) {
        char const * const e = getenv( "PUREMD_GHOST_TRIM" );

        mode = (e != NULL && (atoi( e ) == 2 || atoi( e ) == 3)) ? atoi( e ) : 1;
        if ( control->bond_cand <= 0 ) {
            mode = 0;
        }
    }

    return mode;
}


/* Largest distance, at the time the far neighbor list is built, of a pair of ghost atoms
 * that a reader of ghost rows can need before the next list (-1: no limit, switch off).
 * Readers of the rows of ghost atoms: the bond candidates (pairs up to the bond cutoff
 * plus the candidate skin when they are collected; k_init_bonds_opt without candidates:
 * up to the bond cutoff), the FSAI rows of ghost atoms (pairs up to fsai_rcut when the
 * factor is built), the hydrogen bond rows (pairs with an atom of this rank only).
 * A pair can come closer by the Verlet buffer between two lists, as for the
 * nonbonded pairs. Charge matrix, van der Waals and Coulomb read rows of the atoms of
 * this rank only. */
real GPU_Ghost_Pair_Cutoff( control_params const * const control )
{
    const real buf = control->vlist_cut - control->nonb_cut;
    real skin, r;

    if ( GPU_Ghost_Trim_Mode( control ) == 0 ) {
        return -1.0;
    }

    skin = (control->bond_cand_skin > 0.0 && control->bond_cand_skin < buf)
        ? control->bond_cand_skin : buf;
    r = MIN( control->nonb_cut, control->bond_cut ) + skin;
    if ( control->qeq_fsai > 0 ) {
        r = MAX( r, control->fsai_rcut );
    }

    return MIN( r + buf, control->vlist_cut );
}


static void Ghost_Trim_Dev_Init( )
{
    if ( gpu_bond_stamp_dev == NULL ) {
        sCudaMalloc( (void **) &gpu_bond_stamp_dev, sizeof(int), __FILE__, __LINE__ );
        sCudaMalloc( (void **) &gpu_trim_gg_viol, sizeof(int), __FILE__, __LINE__ );
        cudaMemset( gpu_bond_stamp_dev, 0, sizeof(int) );
        cudaMemset( gpu_trim_gg_viol, 0, sizeof(int) );
        cudaCheckError( );
    }
}
int *gpu_fsai_col = NULL;
real *gpu_fsai_val = NULL;
static size_t fsai_col_size = 0, fsai_val_size = 0;
static int fsai_age = 0;

GPU_DEVICE real Init_Charge_Matrix_Entry_Tab( LR_lookup_table const * const t_LR, real r_ij,
        int ti, int tj, int num_atom_types )
{
    int r, tmin, tmax;
    real val, dif, base;

    tmin = min( ti, tj );
    tmax = max( ti, tj );
    LR_lookup_table const * const t = &t_LR[ index_lr(tmin,tmax, num_atom_types) ];

    /* cubic spline interpolation */
    r = (int)(r_ij * t->inv_dx);
    if ( r == 0 ) {
        ++r;
    }
    base = (real)(r + 1) * t->dx;
    dif = r_ij - base;
    val = ((t->ele[r].d * dif + t->ele[r].c) * dif + t->ele[r].b) * dif
        + t->ele[r].a;
    val *= EV_to_KCALpMOL / C_ELE;

    return val;
}


GPU_GLOBAL void k_init_end_index( int const * const intr_cnt,
        int const * const indices, int * const end_indices, int N )
{
    int i;

    i = blockIdx.x * blockDim.x  + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    end_indices[i] = indices[i] + intr_cnt[i];
}


GPU_GLOBAL void k_init_hbond_indices( reax_atom * const atoms,
        single_body_parameters const * const sbp,
        int const * const hbonds, int const * const max_hbonds,
        int * const indices, int * const end_indices, int N, int N_max )
{
    int i, hindex, flag;

    i = blockIdx.x * blockDim.x  + threadIdx.x;

    if ( i >= N_max ) {
        return;
    }

    if ( i < N ) {
        hindex = atoms[i].Hindex;

        flag = (sbp[atoms[i].type].p_hbond == H_ATOM
                || sbp[atoms[i].type].p_hbond == H_BONDING_ATOM ? TRUE : FALSE);
    } else {
        flag = FALSE;
    }

    indices[hindex] = (flag == TRUE ? max_hbonds[i] : 0);
    end_indices[hindex] = (flag == TRUE ? indices[hindex] + hbonds[i] : 0);
    atoms[i].num_hbonds = (flag == TRUE ? hbonds[i] : 0);
}


GPU_GLOBAL void k_print_hbond_info( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, reax_list hbond_list, int N )
{
    int i, type_i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    type_i = my_atoms[i].type;

    printf( "atom %6d: ihb = %2d, ihb_top = %2d\n", i, sbp[type_i].p_hbond,
            Start_Index( my_atoms[i].Hindex, &hbond_list ) );
}


/* 1 thread computes the distances and displacement vectors of an atom for its neighbors
 * in the far neighbors list if it's a NOT re-neighboring step
 */
GPU_GLOBAL void k_init_dist( reax_atom const * const my_atoms,
        reax_list far_nbr_list, int N )
{
    int i, j, pj, start_i, end_i;
    rvec x_i, d;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    rvec_Copy( x_i, my_atoms[i].x );

    /* update distance and displacement vector between atoms i and j (i-j) */
    for ( pj = start_i; pj < end_i; ++pj ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];

        d[0] = my_atoms[j].x[0] - x_i[0];
        d[1] = my_atoms[j].x[1] - x_i[1];
        d[2] = my_atoms[j].x[2] - x_i[2];

        if ( far_nbr_list.far_nbr_list.d != NULL ) {
            far_nbr_list.far_nbr_list.d[pj] = norm3d( d[0], d[1], d[2] );
        }
        if ( far_nbr_list.far_nbr_list.dvec != NULL ) {
            rvec_Copy( far_nbr_list.far_nbr_list.dvec[pj], d );
        }
    }
}


/* 1 warp of threads computes the distances and displacement vectors of an atom for its neighbors
 * in the far neighbors list if it's a NOT re-neighboring step
 */
GPU_GLOBAL void k_init_dist_opt( reax_atom const * const my_atoms,
        reax_list far_nbr_list, int N )
{
    int j, pj, start_i, end_i, i, lane_id;
    rvec x_i, d;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    rvec_Copy( x_i, my_atoms[i].x );

    /* update distance and displacement vector between atoms i and j (i-j) */
    for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) {
        j = far_nbr_list.far_nbr_list.nbr[pj];

        d[0] = my_atoms[j].x[0] - x_i[0];
        d[1] = my_atoms[j].x[1] - x_i[1];
        d[2] = my_atoms[j].x[2] - x_i[2];

        if ( far_nbr_list.far_nbr_list.d != NULL ) {
            far_nbr_list.far_nbr_list.d[pj] = norm3d( d[0], d[1], d[2] );
        }
        if ( far_nbr_list.far_nbr_list.dvec != NULL ) {
            rvec_Copy( far_nbr_list.far_nbr_list.dvec[pj], d );
        }
    }
}


/* Compute the charge matrix entries and store the matrix in half format
 * using the far neighbors list (stored in full format) and according to
 * the full shell communication method */
GPU_GLOBAL void k_init_cm_qeq_half_fs( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        sparse_matrix H, real const * const tap_coef, real cutoff,
        reax_list far_nbr_list, int num_atom_types,
        int * const max_cm_entries, int * const realloc, int N )
{
    int i, j, pj, start_i, end_i, type_i, orig_id_i;
    int cm_top, num_cm_entries;
    real tap_coef_[TAPER_COEF_SIZE], tap, dr3gamij_1, dr3gamij_3, r_ij;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    cm_top = H.start[i];
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int cm_cap = cm_top + max_cm_entries[i];

    if ( i < H.n ) {
        type_i = my_atoms[i].type;
        orig_id_i = my_atoms[i].orig_id;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
            tap_coef_[pj] = tap_coef[pj];
        }

        /* diagonal entry in the matrix */
        if ( cm_top < cm_cap ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta;
        }
        ++cm_top;

        for ( pj = start_i; pj < end_i; ++pj ) {
            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];

                /* if j is a local OR ghost atom in the upper triangular region of the matrix */
                if ( orig_id_i < my_atoms[j].orig_id ) {
                    r_ij = far_nbr_list.far_nbr_list.d[pj];

                    if ( cm_top < cm_cap ) {
                        H.j[cm_top] = j;
                    }

                    tap = tap_coef_[7] * r_ij + tap_coef_[6];
                    tap = tap * r_ij + tap_coef_[5];
                    tap = tap * r_ij + tap_coef_[4];
                    tap = tap * r_ij + tap_coef_[3];
                    tap = tap * r_ij + tap_coef_[2];
                    tap = tap * r_ij + tap_coef_[1];
                    tap = tap * r_ij + tap_coef_[0];    

                    /* shielding */
                    dr3gamij_1 = r_ij * r_ij * r_ij
                        + tbp[index_tbp(type_i, my_atoms[j].type, num_atom_types)].gamma;
                    dr3gamij_3 = RCBRT( dr3gamij_1 );

                    /* i == j: periodic self-interaction term
                     * i != j: general interaction term */
                    if ( cm_top < cm_cap ) {
                        H.val[cm_top] = ((i == j) ? 0.5 : 1.0) * tap * EV_to_KCALpMOL * dr3gamij_3;
                    }

                    ++cm_top;
                }
            }
        }
    }

    H.end[i] = MIN( cm_top, cm_cap );
    num_cm_entries = cm_top - H.start[i];

    /* reallocation check */
    if ( num_cm_entries > max_cm_entries[i] ) {
        *realloc = TRUE;
    }
}


/* Compute the tabulated charge matrix entries and store the matrix in half format
 * using the far neighbors list (stored in full format) and according to
 * the full shell communication method */
GPU_GLOBAL void k_init_cm_qeq_half_fs_tab( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, sparse_matrix H, real cutoff,
        reax_list far_nbr_list, LR_lookup_table const * const t_LR, int num_atom_types,
        int * const max_cm_entries, int * const realloc, int N )
{
    int i, j, pj;
    int start_i, end_i;
    int type_i, type_j;
    int cm_top;
    int num_cm_entries;
    real r_ij;
    reax_atom *atom_i, *atom_j;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    cm_top = H.start[i];
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int cm_cap = cm_top + max_cm_entries[i];

    if ( i < H.n ) {
        atom_i = &my_atoms[i];
        type_i = atom_i->type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        /* diagonal entry in the matrix */
        if ( cm_top < cm_cap ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta;
        }
        ++cm_top;

        for ( pj = start_i; pj < end_i; ++pj ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];

            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                atom_j = &my_atoms[j];
                type_j = atom_j->type;

                /* if j is a local OR ghost atom in the upper triangular region of the matrix */
                if ( atom_i->orig_id < atom_j->orig_id ) {
                    r_ij = far_nbr_list.far_nbr_list.d[pj];

                    if ( cm_top < cm_cap ) {
                        H.j[cm_top] = j;
                        H.val[cm_top] = Init_Charge_Matrix_Entry_Tab( t_LR, r_ij,
                                type_i, type_j, num_atom_types );
                    }
                    ++cm_top;
                }
            }
        }
    }

    H.end[i] = MIN( cm_top, cm_cap );
    num_cm_entries = cm_top - H.start[i];

    /* reallocation check */
    if ( num_cm_entries > max_cm_entries[i] ) {
        *realloc = TRUE;
    }
}


/* Compute the charge matrix entries and store the matrix in full format
 * using the far neighbors list (stored in full format) and according to
 * the full shell communication method */
GPU_GLOBAL void k_init_cm_qeq_full_fs( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        sparse_matrix H, real const * const tap_coef, real cutoff,
        reax_list far_nbr_list, int num_atom_types, int * const max_cm_entries,
        int * const realloc, int N )
{
    int i, j, pj, start_i, end_i, type_i;
    int cm_top, num_cm_entries;
    real tap_coef_[TAPER_COEF_SIZE], tap, dr3gamij_1, dr3gamij_3, r_ij;
    reax_atom *atom_i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    cm_top = H.start[i];

    if ( i < H.n ) {
        atom_i = &my_atoms[i];
        type_i = atom_i->type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
            tap_coef_[pj] = tap_coef[pj];
        }

        /* diagonal entry in the matrix */
        H.j[cm_top] = i;
        H.val[cm_top] = sbp[type_i].eta;
        ++cm_top;

        for ( pj = start_i; pj < end_i; ++pj ) {
            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];

                H.j[cm_top] = j;

                r_ij = far_nbr_list.far_nbr_list.d[pj];
                tap = tap_coef_[7] * r_ij + tap_coef_[6];
                tap = tap * r_ij + tap_coef_[5];
                tap = tap * r_ij + tap_coef_[4];
                tap = tap * r_ij + tap_coef_[3];
                tap = tap * r_ij + tap_coef_[2];
                tap = tap * r_ij + tap_coef_[1];
                tap = tap * r_ij + tap_coef_[0];    

                /* shielding */
                dr3gamij_1 = r_ij * r_ij * r_ij
                    + tbp[index_tbp(type_i, my_atoms[j].type, num_atom_types)].gamma;
                dr3gamij_3 = RCBRT( dr3gamij_1 );

                /* i == j: periodic self-interaction term
                 * i != j: general interaction term */
                H.val[cm_top] = ((i == j) ? 0.5 : 1.0) * tap * EV_to_KCALpMOL * dr3gamij_3;

                ++cm_top;
            }
        }
    }

    H.end[i] = cm_top;
    num_cm_entries = cm_top - H.start[i];

    /* reallocation check */
    if ( num_cm_entries > max_cm_entries[i] ) {
        *realloc = TRUE;
    }
}


/* Compute the charge matrix entries for QEq and store the matrix in full format
 * using the far neighbors list (stored in full format) and according to
 * the full shell communication method */
GPU_GLOBAL void k_init_cm_qeq_full_fs_opt( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        sparse_matrix H, real const * const tap_coef, real cutoff,
        reax_list far_nbr_list, int num_atom_types, int * const max_cm_entries,
        int * const realloc, int N, int const * const ghost_src )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp1[];
    int i, j, pj, lane_id, itr;
    int start_i, end_i, type_i;
    int cm_top, num_cm_entries, offset, flag;
    real tap_coef_[TAPER_COEF_SIZE], tap, dr3gamij_1, dr3gamij_3, r_ij;
    reax_atom *atom_i;
    rvec x_i;

    /* all threads within a warp are assigned the same unique row 
     * in the charge matrix */
    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    cm_top = H.start[i];

    if ( i < H.n ) {
        atom_i = &my_atoms[i];
        type_i = atom_i->type;
        rvec_Copy( x_i, atom_i->x );
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
            tap_coef_[pj] = tap_coef[pj];
        }

        /* diagonal entry in the matrix */
        if ( lane_id == 0 ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta; 
        }
        ++cm_top;

        for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
            /* distance from the positions (no stored distance needed) */
            r_ij = cutoff + 1.0;
            if ( pj < end_i ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                r_ij = norm3d( my_atoms[j].x[0] - x_i[0], my_atoms[j].x[1] - x_i[1], my_atoms[j].x[2] - x_i[2] );
            }
            offset = (pj < end_i && r_ij <= cutoff) ? 1 : 0;
            flag = (offset == 1) ? TRUE : FALSE;
            const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
            offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

            if ( flag == TRUE ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];

                /* a ghost column reads the same value as its native source atom */
                H.j[cm_top + offset] = (ghost_src != NULL) ? ghost_src[j] : j;

                tap = tap_coef_[7] * r_ij + tap_coef_[6];
                tap = tap * r_ij + tap_coef_[5];
                tap = tap * r_ij + tap_coef_[4];
                tap = tap * r_ij + tap_coef_[3];
                tap = tap * r_ij + tap_coef_[2];
                tap = tap * r_ij + tap_coef_[1];
                tap = tap * r_ij + tap_coef_[0];    

                /* shielding */
                dr3gamij_1 = r_ij * r_ij * r_ij
                    + tbp[index_tbp(type_i, my_atoms[j].type, num_atom_types)].gamma;
                dr3gamij_3 = RCBRT( dr3gamij_1 );

                /* i == j: periodic self-interaction term
                 * i != j: general interaction term */
                H.val[cm_top + offset] = ((i == j) ? 0.5 : 1.0) * tap * EV_to_KCALpMOL * dr3gamij_3;
            }

            /* get cm_top from thread in last lane */
            cm_top += LANE_POPC( wmask );

            pj += warpSize;
        }
    }

    if ( lane_id == 0 ) {
        H.end[i] = cm_top;
        num_cm_entries = cm_top - H.start[i];

        /* reallocation check */
        if ( num_cm_entries > max_cm_entries[i] ) {
            *realloc = TRUE;
        }
    }
}


/* compact atom record shared with the nonbonded kernel (gpu_nonbonded.cu, step 48) */
typedef struct
{
    double x[3];
    double q;
    int type;
    int orig_id;
} vdw_atom;
extern vdw_atom *d_vdw_pack;
extern size_t vdw_pack_size;
extern int gpu_vdw_pack_gen;


/* Copy position, type and id of each atom (natives and ghosts) into the
 * compact records; the charge is filled in before the nonbonded kernel */
GPU_GLOBAL void k_cm_pack_atoms( reax_atom const * const my_atoms,
        vdw_atom * const pk, int N )
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    pk[i].x[0] = my_atoms[i].x[0];
    pk[i].x[1] = my_atoms[i].x[1];
    pk[i].x[2] = my_atoms[i].x[2];
    pk[i].type = my_atoms[i].type;
    pk[i].orig_id = my_atoms[i].orig_id;
}


/* Same as k_init_cm_qeq_full_fs_opt, with the atom data read from the
 * compact records */
GPU_GLOBAL void k_init_cm_qeq_full_fs_pack( vdw_atom const * const pk,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        sparse_matrix H, real const * const tap_coef, real cutoff,
        reax_list far_nbr_list, int num_atom_types, int * const max_cm_entries,
        int * const realloc, int N, int const * const ghost_src )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp1[];
    int i, j, pj, lane_id, itr;
    int start_i, end_i, type_i;
    int cm_top, num_cm_entries, offset, flag;
    real tap_coef_[TAPER_COEF_SIZE], tap, dr3gamij_1, dr3gamij_3, r_ij;
    rvec x_i;

    /* all threads within a warp are assigned the same unique row 
     * in the charge matrix */
    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    cm_top = H.start[i];
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int cm_cap = cm_top + max_cm_entries[i];

    if ( i < H.n ) {
        type_i = pk[i].type;
        x_i[0] = pk[i].x[0];
        x_i[1] = pk[i].x[1];
        x_i[2] = pk[i].x[2];
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
            tap_coef_[pj] = tap_coef[pj];
        }

        /* diagonal entry in the matrix */
        if ( lane_id == 0 && cm_top < cm_cap ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta; 
        }
        ++cm_top;

        for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
            /* distance from the positions (no stored distance needed) */
            r_ij = cutoff + 1.0;
            if ( pj < end_i ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                r_ij = norm3d( pk[j].x[0] - x_i[0], pk[j].x[1] - x_i[1], pk[j].x[2] - x_i[2] );
            }
            offset = (pj < end_i && r_ij <= cutoff) ? 1 : 0;
            flag = (offset == 1) ? TRUE : FALSE;
            const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
            offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

            if ( flag == TRUE && cm_top + offset < cm_cap ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];

                /* a ghost column reads the same value as its native source atom */
                H.j[cm_top + offset] = (ghost_src != NULL) ? ghost_src[j] : j;

                tap = tap_coef_[7] * r_ij + tap_coef_[6];
                tap = tap * r_ij + tap_coef_[5];
                tap = tap * r_ij + tap_coef_[4];
                tap = tap * r_ij + tap_coef_[3];
                tap = tap * r_ij + tap_coef_[2];
                tap = tap * r_ij + tap_coef_[1];
                tap = tap * r_ij + tap_coef_[0];    

                /* shielding */
                dr3gamij_1 = r_ij * r_ij * r_ij
                    + tbp[index_tbp(type_i, pk[j].type, num_atom_types)].gamma;
                dr3gamij_3 = RCBRT( dr3gamij_1 );

                /* i == j: periodic self-interaction term
                 * i != j: general interaction term */
                H.val[cm_top + offset] = ((i == j) ? 0.5 : 1.0) * tap * EV_to_KCALpMOL * dr3gamij_3;
            }

            /* get cm_top from thread in last lane */
            cm_top += LANE_POPC( wmask );

            pj += warpSize;
        }
    }

    if ( lane_id == 0 ) {
        H.end[i] = MIN( cm_top, cm_cap );
        num_cm_entries = cm_top - H.start[i];

        /* reallocation check */
        if ( num_cm_entries > max_cm_entries[i] ) {
            *realloc = TRUE;
        }
    }
}


/* Keep, of the far neighbors of atom i, those within sqrt(cut2) = cutoff plus the
 * bond candidate skin, as atom indices in far neighbor list order. Called whenever
 * the bond candidates are collected again, so no pair inside the cutoff is missed.
 * first != NULL: the native atoms (with their periodic images, first[j] < n) come before
 * the ghosts of other ranks, see GPU_ACKS2_Row_Order */
GPU_GLOBAL void k_build_cm_tight( vdw_atom const * const pk, reax_list far_nbr_list,
        int n, int * const tight, int * const tight_end, real cut2,
        int const * const first )
{
    int j, pj, base, cnt, cnt_g, num, keep, keep_g;
    lane_mask_t mask;
    real dx, dy, dz;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = thread_id / warpSize;

    if ( i >= n ) {
        return;
    }

    const int lane_id = thread_id % warpSize;
    const int start_i = Start_Index( i, &far_nbr_list );
    const int end_i = End_Index( i, &far_nbr_list );
    const real xi = pk[i].x[0];
    const real yi = pk[i].x[1];
    const real zi = pk[i].x[2];
    cnt = 0;
    cnt_g = 0;

    for ( base = start_i; base < end_i; base += warpSize ) {
        pj = base + lane_id;
        keep = 0;
        keep_g = 0;
        j = 0;
        if ( pj < end_i ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            dx = pk[j].x[0] - xi;
            dy = pk[j].x[1] - yi;
            dz = pk[j].x[2] - zi;
            keep = (dx * dx + dy * dy + dz * dz <= cut2) ? 1 : 0;
            if ( first != NULL && keep == 1 && j >= n && first[j] >= n ) {
                keep = 0;
                keep_g = 1;
            }
        }
        mask = __ballot_sync( FULL_WARP_MASK, keep );
        if ( keep ) {
            tight[start_i + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = j;
        }
        cnt += LANE_POPC( mask );

        if ( first != NULL ) {
            mask = __ballot_sync( FULL_WARP_MASK, keep_g );
            if ( keep_g ) {
                tight[end_i - 1 - cnt_g - LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = j;
            }
            cnt_g += LANE_POPC( mask );
        }
    }

    if ( cnt_g > 0 ) {
        __syncwarp( );
        num = MIN( end_i - start_i - cnt - cnt_g, cnt_g );
        for ( pj = lane_id; pj < num; pj += warpSize ) {
            tight[start_i + cnt + pj] = tight[end_i - 1 - pj];
        }
        cnt += cnt_g;
    }

    if ( lane_id == 0 ) {
        tight_end[i] = start_i + cnt;
    }
}


/* Same as k_init_cm_qeq_full_fs_pack, scanning the tight list of k_build_cm_tight */
/* step 65: register cap through launch bounds (LB_CM blocks of GPU_BLOCK_SIZE per SM) */
#ifndef LB_CM
  #define LB_CM (6)
#endif
GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_CM) k_init_cm_qeq_full_fs_tight( vdw_atom const * const pk,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        sparse_matrix H, real const * const tap_coef, real cutoff,
        reax_list far_nbr_list, int num_atom_types, int * const max_cm_entries,
        int * const realloc, int N, int const * const ghost_src,
        int const * const cand, int const * const cand_end )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp1[];
    int i, j, pj, lane_id, itr;
    int start_i, end_i, type_i;
    int cm_top, num_cm_entries, offset, flag;
    real tap_coef_[TAPER_COEF_SIZE], tap, dr3gamij_1, dr3gamij_3, r_ij;
    rvec x_i;

    /* all threads within a warp are assigned the same unique row 
     * in the charge matrix */
    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    cm_top = H.start[i];
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int cm_cap = cm_top + max_cm_entries[i];

    if ( i < H.n ) {
        type_i = pk[i].type;
        x_i[0] = pk[i].x[0];
        x_i[1] = pk[i].x[1];
        x_i[2] = pk[i].x[2];
        start_i = Start_Index( i, &far_nbr_list );
        end_i = cand_end[i];

        for ( pj = 0; pj < TAPER_COEF_SIZE; ++pj ) {
            tap_coef_[pj] = tap_coef[pj];
        }

        /* diagonal entry in the matrix */
        if ( lane_id == 0 && cm_top < cm_cap ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta; 
        }
        ++cm_top;

        for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
            /* distance from the positions (no stored distance needed) */
            r_ij = cutoff + 1.0;
            if ( pj < end_i ) {
                j = cand[pj];
                r_ij = norm3d( pk[j].x[0] - x_i[0], pk[j].x[1] - x_i[1], pk[j].x[2] - x_i[2] );
            }
            offset = (pj < end_i && r_ij <= cutoff) ? 1 : 0;
            flag = (offset == 1) ? TRUE : FALSE;
            const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
            offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

            if ( flag == TRUE && cm_top + offset < cm_cap ) {
                j = cand[pj];

                /* a ghost column reads the same value as its native source atom */
                H.j[cm_top + offset] = (ghost_src != NULL && j >= H.n) ? ghost_src[j] : j;

                tap = tap_coef_[7] * r_ij + tap_coef_[6];
                tap = tap * r_ij + tap_coef_[5];
                tap = tap * r_ij + tap_coef_[4];
                tap = tap * r_ij + tap_coef_[3];
                tap = tap * r_ij + tap_coef_[2];
                tap = tap * r_ij + tap_coef_[1];
                tap = tap * r_ij + tap_coef_[0];    

                /* shielding */
                dr3gamij_1 = r_ij * r_ij * r_ij
                    + tbp[index_tbp(type_i, pk[j].type, num_atom_types)].gamma;
                dr3gamij_3 = RCBRT( dr3gamij_1 );

                /* i == j: periodic self-interaction term
                 * i != j: general interaction term */
                H.val[cm_top + offset] = ((i == j) ? 0.5 : 1.0) * tap * EV_to_KCALpMOL * dr3gamij_3;
            }

            /* get cm_top from thread in last lane */
            cm_top += LANE_POPC( wmask );

            pj += warpSize;
        }
    }

    if ( lane_id == 0 ) {
        H.end[i] = MIN( cm_top, cm_cap );
        num_cm_entries = cm_top - H.start[i];

        /* reallocation check */
        if ( num_cm_entries > max_cm_entries[i] ) {
            *realloc = TRUE;
        }
    }
}


/* charge matrix entry for two atoms at distance r (same formula as k_init_cm_qeq_full_fs_opt) */
GPU_DEVICE real fsai_cm_entry( real r, real gam, real const * const tc )
{
    real tap;

    tap = tc[7] * r + tc[6];
    tap = tap * r + tc[5];
    tap = tap * r + tc[4];
    tap = tap * r + tc[3];
    tap = tap * r + tc[2];
    tap = tap * r + tc[1];
    tap = tap * r + tc[0];

    return tap * EV_to_KCALpMOL * RCBRT( r * r * r + gam );
}


/* Build row i of the FSAI factor G, one warp per row (step 74; one thread per
 * row before, with the same result bit for bit).
 * Pattern P_i: the (at most K-1 closest) neighbors j within rcut whose native index
 * is below i, plus i itself. The scan runs over one warp of neighbors at a time and keeps the
 * accepted neighbors in scan order; once the K-1 slots are full, a closer neighbor
 * replaces the farthest one. The local charge matrix A(P_i, P_i) is formed from the
 * atom positions (one lane per entry), factored (Cholesky, A = L L^T, i last; lane a
 * computes L[a][b], column by column, with L in shared memory) and row i of G is
 * L^{-T} e_last, which gives (G A G^T)_ii = 1. If the local matrix is not
 * positive definite the row falls back to the Jacobi row 1 / sqrt(eta_i).
 * Rows of ghost atoms (n_nat > 0, mgpu step 151): n counts native and ghost atoms, and
 * a ghost atom gets its row only if a native atom is in its pattern (only then the row
 * contributes to p = G^T G r of a native atom). The other ghost rows are marked with
 * column -1 in entry 0 and hold zeros; a ghost atom farther than band outside the domain
 * (box) is not scanned at all. */
/* Rows (warps) per block, and the storage of the Cholesky factor of a row in shared
 * memory. The lower triangle is stored row by row,
 * FSAI_KMAX (FSAI_KMAX + 1) / 2 doubles (4.1 KB) per row instead of the
 * FSAI_KMAX (FSAI_KMAX + 1) doubles (8.3 KB) of the rectangle: the shared memory
 * of a block bounds the number of rows that a compute unit works on at a time
 * (AMD GPUs: 64 KB per compute unit, one block of 4 rows with the rectangle).
 * On MI300A the time of a build follows the number of rows per compute unit
 * (78480 rows: 7.7 ms with the rectangle and 4 rows per block, 3.1 ms with the
 * triangle, 2.6 ms with the triangle and one row per block), so the AMD backend
 * of HIP gets one row per block (measured on MI300A only). */
/* same default on all platforms: measured faster or equal on MI300A, H200, A100 and V100 (Dec 2026) */
#ifndef FSAI_WPB
  #define FSAI_WPB (1)
#endif
#define FSAI_LDIM ((FSAI_KMAX * (FSAI_KMAX + 1)) / 2)
/* PUREMD_FSAI_ORDER=2 (experiment): cells of the whole simulation box, in the order
 * x, y, z, that order the pattern. An atom and its periodic images fall into the same
 * cell. */
typedef struct
{
    real min[3];
    real inv[3];
    int n[3];
} fsai_cells;


GPU_DEVICE unsigned long long fsai_key_of( real const * const x, fsai_cells const * const g )
{
    unsigned long long c[3];
    long long v;
    int d;

    for ( d = 0; d < 3; ++d )
    {
        v = ((long long) floor( (x[d] - g->min[d]) * g->inv[d] )) % g->n[d];
        if ( v < 0 )
        {
            v += g->n[d];
        }
        c[d] = (unsigned long long) v;
    }

    return (c[0] * g->n[1] + c[1]) * g->n[2] + c[2];
}


#define FSAI_LT(a, b) L[((a) * ((a) + 1)) / 2 + (b)]
GPU_GLOBAL void __launch_bounds__(WARP_SIZE * FSAI_WPB) k_fsai_build_warp( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real const * const tap_coef, reax_list far_nbr_list, int num_atom_types,
        int const * const ghost_src, real rcut, real cutoff, int K, int * const col,
        real * const val, int n, int gid_order, int n_nat, simulation_box box, real band,
        fsai_cells cells, int const * const gg_end, int * const gg_viol )
{
    __shared__ double sL[FSAI_WPB][FSAI_LDIM];
    __shared__ double sd[FSAI_WPB][FSAI_KMAX];
    __shared__ double sg[FSAI_WPB][FSAI_KMAX];
    __shared__ int sidx[FSAI_WPB][FSAI_KMAX];
    __shared__ int sfail[FSAI_WPB];
    int j, js, k, kmax, m, a, b, c, pj, base, ok, ia, type_a;
    lane_mask_t msk;
    real r, s, tc[TAPER_COEF_SIZE];
    rvec x_i, x_a;
    const int w = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int i = blockIdx.x * FSAI_WPB + w;

    if ( i >= n ) {
        return;
    }

    double * const L = sL[w];
    double * const pd = sd[w];
    double * const g = sg[w];
    int * const pidx = sidx[w];

    for ( k = 0; k < TAPER_COEF_SIZE; ++k ) {
        tc[k] = tap_coef[k];
    }
    rvec_Copy( x_i, my_atoms[i].x );
    const int oid_i = my_atoms[i].orig_id;
    const unsigned long long cell_i = (gid_order == 2) ? fsai_key_of( x_i, &cells ) : 0;
    if ( lane == 0 ) {
        sfail[w] = FALSE;
    }
    const int ghost_row = (n_nat > 0 && i >= n_nat) ? 1 : 0;
    if ( ghost_row != 0 && (x_i[0] < box.min[0] - band || x_i[0] > box.max[0] + band
                || x_i[1] < box.min[1] - band || x_i[1] > box.max[1] + band
                || x_i[2] < box.min[2] - band || x_i[2] > box.max[2] + band) ) {
        for ( k = lane; k < K; k += WARP_SIZE ) {
            col[(size_t) k * n + i] = (k == 0) ? -1 : i;
            val[(size_t) k * n + i] = 0.0;
        }
        return;
    }

    m = 0;
    const int ps = Start_Index( i, &far_nbr_list );
    const int pe = End_Index( i, &far_nbr_list );
    for ( base = ps; base < pe; base += WARP_SIZE ) {
        pj = base + lane;
        ok = 0;
        j = 0;
        r = 0.0;
        if ( pj < pe ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            js = (ghost_src != NULL) ? ghost_src[j] : j;
            /* several ranks (mgpu step 3a): global order, ghosts included; gid_order 2:
             * by cell of the whole box, then by id */
            int pre;
            if ( gid_order == 2 ) {
                const unsigned long long cell_j = fsai_key_of( my_atoms[j].x, &cells );
                pre = (cell_j < cell_i || (cell_j == cell_i && my_atoms[j].orig_id < oid_i)) ? 1 : 0;
            } else {
                pre = ((gid_order != 0) ? (my_atoms[j].orig_id < oid_i) : (js < i)) ? 1 : 0;
            }
            if ( pre != 0 ) {
                r = norm3d( my_atoms[j].x[0] - x_i[0], my_atoms[j].x[1] - x_i[1],
                        my_atoms[j].x[2] - x_i[2] );
                ok = (r <= rcut) ? 1 : 0;
                /* step 152, compare mode: a pair of ghost atoms that the trimmed far
                 * neighbor list would not hold */
                if ( ok != 0 && gg_end != NULL && ghost_row != 0 && j >= n_nat && pj >= gg_end[i] ) {
                    atomicAdd( gg_viol, 1 );
                }
            }
        }
        msk = __ballot_sync( FULL_LANE_MASK, ok );

        if ( m + LANE_POPC( msk ) <= K - 1 ) {
            if ( ok ) {
                a = m + LANE_POPC( msk & LANE_LT_MASK( lane ) );
                pidx[a] = j;
                pd[a] = r;
            }
            m += LANE_POPC( msk );
            __syncwarp( );
        } else {
            __syncwarp( );
            while ( msk != 0 ) {
                const int src = LANE_FFS( msk ) - 1;
                msk &= msk - 1;
                const int jj = __shfl_sync( FULL_LANE_MASK, j, src );
                const real rr = __shfl_sync( FULL_LANE_MASK, r, src );
                if ( lane == 0 ) {
                    if ( m < K - 1 ) {
                        pidx[m] = jj;
                        pd[m] = rr;
                    } else {
                        kmax = 0;
                        for ( k = 1; k < m; ++k ) {
                            if ( pd[k] > pd[kmax] ) {
                                kmax = k;
                            }
                        }
                        if ( m > 0 && rr < pd[kmax] ) {
                            pidx[kmax] = jj;
                            pd[kmax] = rr;
                        }
                    }
                }
                if ( m < K - 1 ) {
                    ++m;
                }
                __syncwarp( );
            }
        }
    }

    if ( ghost_row != 0 ) {
        /* no native atom in the pattern: the row is not needed on this rank */
        msk = __ballot_sync( FULL_LANE_MASK, (lane < m && pidx[lane] < n_nat) ? 1 : 0 );
        if ( msk == 0 ) {
            for ( k = lane; k < K; k += WARP_SIZE ) {
                col[(size_t) k * n + i] = (k == 0) ? -1 : i;
                val[(size_t) k * n + i] = 0.0;
            }
            return;
        }
    }

    /* local matrix: lane a holds row a (atom pidx[a], atom i for a = m) */
    type_a = 0;
    if ( lane <= m ) {
        ia = (lane < m) ? pidx[lane] : i;
        type_a = my_atoms[ia].type;
        rvec_Copy( x_a, my_atoms[ia].x );
        for ( b = 0; b < lane; ++b ) {
            const int ib = pidx[b];
            r = norm3d( my_atoms[ib].x[0] - x_a[0], my_atoms[ib].x[1] - x_a[1],
                    my_atoms[ib].x[2] - x_a[2] );
            FSAI_LT(lane, b) = (r <= cutoff) ? fsai_cm_entry( r,
                    tbp[index_tbp(type_a, my_atoms[ib].type, num_atom_types)].gamma, tc ) : 0.0;
        }
        FSAI_LT(lane, lane) = sbp[type_a].eta;
    }
    __syncwarp( );

    /* Cholesky factor, column by column */
    for ( b = 0; b <= m; ++b ) {
        if ( lane == b ) {
            s = FSAI_LT(b, b);
            for ( c = 0; c < b; ++c ) {
                s -= FSAI_LT(b, c) * FSAI_LT(b, c);
            }
            if ( s > 1.0e-10 ) {
                FSAI_LT(b, b) = SQRT( s );
            } else {
                sfail[w] = TRUE;
            }
        }
        __syncwarp( );
        if ( sfail[w] == TRUE ) {
            break;
        }
        if ( lane > b && lane <= m ) {
            s = FSAI_LT(lane, b);
            for ( c = 0; c < b; ++c ) {
                s -= FSAI_LT(lane, c) * FSAI_LT(b, c);
            }
            FSAI_LT(lane, b) = s / FSAI_LT(b, b);
        }
        __syncwarp( );
    }

    if ( sfail[w] == FALSE ) {
        /* L^T g = e_m */
        if ( lane == 0 ) {
            g[m] = 1.0 / FSAI_LT(m, m);
            for ( a = m - 1; a >= 0; --a ) {
                s = 0.0;
                for ( b = a + 1; b <= m; ++b ) {
                    s += FSAI_LT(b, a) * g[b];
                }
                g[a] = -1.0 * s / FSAI_LT(a, a);
            }
        }
        __syncwarp( );

        for ( k = lane; k < K; k += WARP_SIZE ) {
            if ( k < m ) {
                j = pidx[k];
                col[(size_t) k * n + i] = (ghost_src != NULL) ? ghost_src[j] : j;
                val[(size_t) k * n + i] = g[k];
            } else {
                col[(size_t) k * n + i] = i;
                val[(size_t) k * n + i] = (k == m) ? g[m] : 0.0;
            }
        }
    } else {
        for ( k = lane; k < K; k += WARP_SIZE ) {
            col[(size_t) k * n + i] = i;
            val[(size_t) k * n + i] = (k == 0) ? 1.0 / SQRT( sbp[my_atoms[i].type].eta ) : 0.0;
        }
    }
}


/* Compute the tabulated charge matrix entries and store the matrix in full format
 * using the far neighbors list (stored in full format) and according to
 * the full shell communication method */
GPU_GLOBAL void k_init_cm_qeq_full_fs_tab( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, sparse_matrix H, real cutoff,
        reax_list far_nbr_list, LR_lookup_table *t_LR, int num_atom_types,
        int * const max_cm_entries, int * const realloc, int N )
{
    int i, j, pj;
    int start_i, end_i;
    int type_i;
    int cm_top;
    int num_cm_entries;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    cm_top = H.start[i];
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int cm_cap = cm_top + max_cm_entries[i];

    if ( i < H.n ) {
        type_i = my_atoms[i].type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        /* diagonal entry in the matrix */
        if ( cm_top < cm_cap ) {
            H.j[cm_top] = i;
            H.val[cm_top] = sbp[type_i].eta;
        }
        ++cm_top;

        for ( pj = start_i; pj < end_i; ++pj ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];

            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                if ( cm_top < cm_cap ) {
                    H.j[cm_top] = j;
                    H.val[cm_top] = Init_Charge_Matrix_Entry_Tab( t_LR,
                            far_nbr_list.far_nbr_list.d[pj],
                            type_i, my_atoms[j].type, num_atom_types );
                }
                ++cm_top;
            }
        }
    }

    H.end[i] = MIN( cm_top, cm_cap );
    num_cm_entries = cm_top - H.start[i];

    /* reallocation check */
    if ( num_cm_entries > max_cm_entries[i] ) {
        *realloc = TRUE;
    }
}


GPU_GLOBAL void k_init_bonds( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real * const total_bond_order, rvec * const dDeltap_self,
        real cutoff1, real cutoff2, real bo_cut, int smooth,
        reax_list far_nbr_list, reax_list bond_list, int n, int N,
        int num_atom_types, int * const max_bonds, int * const realloc )
{
    int i, j, pj, start_i, end_i;
    int type_i, type_j, tbp_ij;
    int btop_i, num_bonds;
    real total_bond_order_i;
    rvec dDeltap_self_i;
    real cutoff, r_ij;
    real C12, C34, C56;
    real BO_s, BO_pi, BO_pi2, BO;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    type_i = my_atoms[i].type;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    btop_i = Start_Index( i, &bond_list );
    total_bond_order_i = 0.0;
    rvec_MakeZero( dDeltap_self_i );

    if ( i < n ) {
        cutoff = cutoff1;
//        bond_mark[i] = 0;
    } else {
        cutoff = cutoff2;
        /* put ghost atoms to an infinite distance (i.e., 1000) */
//        bond_mark[i] = 1000;
    }

    /* check if j is within cutoff */
    for ( pj = start_i; pj < end_i; ++pj ) {
        /* uncorrected bond orders */
        if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            type_j = my_atoms[j].type;
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(type_i, type_j, num_atom_types);

            /* uncorrected bond orders */
            if ( sbp[type_i].r_s > 0.0 && sbp[type_j].r_s > 0.0 ) {
                C12 = tbp[tbp_ij].p_bo1 * POW( r_ij / tbp[tbp_ij].r_s, tbp[tbp_ij].p_bo2 );
                BO_s = (1.0 + bo_cut) * EXP( C12 );
            } else {
                C12 = 0.0;
                BO_s = 0.0;
            }

            if ( sbp[type_i].r_pi > 0.0 && sbp[type_j].r_pi > 0.0 ) {
                C34 = tbp[tbp_ij].p_bo3 * POW( r_ij / tbp[tbp_ij].r_p, tbp[tbp_ij].p_bo4 );
                BO_pi = EXP( C34 );
            } else {
                C34 = 0.0;
                BO_pi = 0.0;
            }

            if ( sbp[type_i].r_pi_pi > 0.0 && sbp[type_j].r_pi_pi > 0.0 ) {
                C56 = tbp[tbp_ij].p_bo5 * POW( r_ij / tbp[tbp_ij].r_pp, tbp[tbp_ij].p_bo6 );
                BO_pi2 = EXP( C56 );
            } else {
                C56 = 0.0;
                BO_pi2 = 0.0;
            }

            /* initially BO values are the uncorrected ones, page 1 */
            BO = BO_s + BO_pi + BO_pi2;

            if ( BO >= bo_cut ) {
                /* compute and append bond info to list */
                GPU_Compute_BOp( bond_list, bo_cut, smooth, i, btop_i,
                        far_nbr_list.far_nbr_list.nbr[pj],
                        C12, C34, C56, BO_s, BO_pi, BO_pi2, BO,
                        far_nbr_list.far_nbr_list.d[pj],
                        &far_nbr_list.far_nbr_list.dvec[pj], far_nbr_list.format,
                        &tbp[tbp_ij], dDeltap_self_i, &total_bond_order_i );

                ++btop_i;

                /* TODO: future optimization if bond_mark implemented */
//                if ( bond_mark[j] > bond_mark[i] + 1 ) {
//                    bond_mark[j] = bond_mark[i] + 1;
//                } else if ( bond_mark[i] > bond_mark[j] + 1 ) {
//                    bond_mark[i] = bond_mark[j] + 1;
//                }
            }
        }
    }

    Set_End_Index( i, btop_i, &bond_list );

    num_bonds = btop_i - Start_Index( i, &bond_list );

    /* copy bond info to atom structure
     * (needed for atom ownership transfer via MPI) */
    my_atoms[i].num_bonds = num_bonds;

    total_bond_order[i] = total_bond_order_i;
    rvec_Copy( dDeltap_self[i], dDeltap_self_i );

    /* reallocation check */
    if ( num_bonds > max_bonds[i] ) {
        *realloc = TRUE;
    }
}


GPU_GLOBAL void k_init_bonds_opt( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real * const total_bond_order, rvec * const dDeltap_self,
        real cutoff1, real cutoff2, real bo_cut, int smooth,
        reax_list far_nbr_list, reax_list bond_list, int n, int N,
        int num_atom_types, int * const max_bonds, int * const realloc )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp21[];
    cub::WarpReduce<double>::TempStorage *temp22;
    int i, j, pj, warp_id, lane_id, itr;
    int start_i, end_i, tbp_ij;
    int type_i, type_j;
    int btop_i, offset, flag, num_bonds;
    real cutoff, r_ij;
    real C12, C34, C56;
    real BO_s, BO_pi, BO_pi2, BO;
    real total_bond_order_i;
    rvec dDeltap_self_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    temp22 = (cub::WarpReduce<double>::TempStorage *) &temp21[warp_id];
    type_i = my_atoms[i].type;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    btop_i = Start_Index( i, &bond_list );
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int b_cap = btop_i + max_bonds[i];
    total_bond_order_i = 0.0;
    rvec_MakeZero( dDeltap_self_i );

    if ( i < n ) {
        cutoff = cutoff1;
//        bond_mark[i] = 0;
    } else {
        cutoff = cutoff2;
        /* put ghost atoms to an infinite distance (i.e., 1000) */
//        bond_mark[i] = 1000;
    }

    for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
        /* uncorrected bond orders */
        if ( pj < end_i && far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            type_j = my_atoms[j].type;
            r_ij = far_nbr_list.far_nbr_list.d[pj];
            tbp_ij = index_tbp(type_i, type_j, num_atom_types);

            /* uncorrected bond orders */
            if ( sbp[type_i].r_s > 0.0 && sbp[type_j].r_s > 0.0 ) {
                C12 = tbp[tbp_ij].p_bo1 * POW( r_ij / tbp[tbp_ij].r_s, tbp[tbp_ij].p_bo2 );
                BO_s = (1.0 + bo_cut) * EXP( C12 );
            } else {
                C12 = 0.0;
                BO_s = 0.0;
            }

            if ( sbp[type_i].r_pi > 0.0 && sbp[type_j].r_pi > 0.0 ) {
                C34 = tbp[tbp_ij].p_bo3 * POW( r_ij / tbp[tbp_ij].r_p, tbp[tbp_ij].p_bo4 );
                BO_pi = EXP( C34 );
            } else {
                C34 = 0.0;
                BO_pi = 0.0;
            }

            if ( sbp[type_i].r_pi_pi > 0.0 && sbp[type_j].r_pi_pi > 0.0 ) {
                C56 = tbp[tbp_ij].p_bo5 * POW( r_ij / tbp[tbp_ij].r_pp, tbp[tbp_ij].p_bo6 );
                BO_pi2 = EXP( C56 );
            } else {
                C56 = 0.0;
                BO_pi2 = 0.0;
            }
        } else {
            BO_s = 0.0;
            BO_pi = 0.0;
            BO_pi2 = 0.0;
        }

        /* initially BO values are the uncorrected ones, page 1 */
        BO = BO_s + BO_pi + BO_pi2;

        offset = (pj < end_i && far_nbr_list.far_nbr_list.d[pj] <= cutoff && BO >= bo_cut) ? 1 : 0;
        flag = (offset == 1) ? TRUE : FALSE;
        const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
        offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

        if ( flag == TRUE && btop_i + offset < b_cap ) {
            /* compute and append bond info to list */
            GPU_Compute_BOp( bond_list, bo_cut, smooth, i, btop_i + offset,
                    far_nbr_list.far_nbr_list.nbr[pj],
                    C12, C34, C56, BO_s, BO_pi, BO_pi2, BO,
                    far_nbr_list.far_nbr_list.d[pj],
                    &far_nbr_list.far_nbr_list.dvec[pj], far_nbr_list.format,
                    &tbp[tbp_ij], dDeltap_self_i, &total_bond_order_i );

            /* TODO: future optimization if bond_mark implemented */
//            if ( bond_mark[j] > bond_mark[i] + 1 ) {
//                bond_mark[j] = bond_mark[i] + 1;
//            } else if ( bond_mark[i] > bond_mark[j] + 1 ) {
//                bond_mark[i] = bond_mark[j] + 1;
//            }
        }

        /* get btop_i from thread in last lane */
        btop_i += LANE_POPC( wmask );

        pj += warpSize;
    }

    total_bond_order_i = cub::WarpReduce<double>(temp22[warp_id]).Sum(total_bond_order_i);
    dDeltap_self_i[0] = cub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[0]);
    dDeltap_self_i[1] = cub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[1]);
    dDeltap_self_i[2] = cub::WarpReduce<double>(temp22[warp_id]).Sum(dDeltap_self_i[2]);

    if ( lane_id == 0 )
    {
        Set_End_Index( i, MIN( btop_i, b_cap ), &bond_list );

        num_bonds = btop_i - Start_Index( i, &bond_list );

        /* copy bond info to atom structure
         * (needed for atom ownership transfer via MPI) */
        my_atoms[i].num_bonds = num_bonds;

        total_bond_order[i] = total_bond_order_i;
        rvec_Copy( dDeltap_self[i], dDeltap_self_i );

        /* reallocation check */
        if ( num_bonds > max_bonds[i] )
        {
            *realloc = TRUE;
        }
    }
}


/* Set the flag if some native atom has moved more than the given distance
 * (squared) since the bond candidates were last collected. NPT: box_ref holds the
 * box lengths at that time (else NULL), and the distance is half the skin less the
 * change of the box since then (GPU_Box_Margin_Thr2) */
GPU_GLOBAL void k_bond_cand_check( reax_atom const * const my_atoms,
        rvec const * const xref, int n, real thr2, int * const flag,
        real const * const box_ref, real skin, real L0, real L1, real L2 )
{
    int i;
    real dx, dy, dz;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    if ( box_ref != NULL ) {
        thr2 = GPU_Box_Margin_Thr2( skin, box_ref, L0, L1, L2 );
    }

    dx = my_atoms[i].x[0] - xref[i][0];
    dy = my_atoms[i].x[1] - xref[i][1];
    dz = my_atoms[i].x[2] - xref[i][2];

    if ( dx * dx + dy * dy + dz * dz > thr2 ) {
        *flag = 1;
    }
}


/* Remember the positions at which the bond candidates were collected, and for NPT
 * the box lengths (box_ref, else NULL) */
GPU_GLOBAL void k_bond_cand_save( reax_atom const * const my_atoms,
        rvec * const xref, int n, int const * const flag,
        real * const box_ref, real L0, real L1, real L2 )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( *flag == 0 ) {
        return;
    }

    if ( i == 0 && box_ref != NULL ) {
        box_ref[0] = L0;
        box_ref[1] = L1;
        box_ref[2] = L2;
    }

    if ( i >= n ) {
        return;
    }

    xref[i][0] = my_atoms[i].x[0];
    xref[i][1] = my_atoms[i].x[1];
    xref[i][2] = my_atoms[i].x[2];
}


/* Collect, for each atom, the far neighbor list positions of all pairs within
 * the bond cutoff plus the Verlet buffer. Called when the far neighbor list is
 * rebuilt; between rebuilds only these candidates can become bonds.
 *
 * pass = 0: all atoms. pass = 1, 2, 3, 4 (the default path): bonded terms are
 * computed only around native atoms and involve ghost atoms at most two bonds away.
 * Their forces reach one bond further: the corrected bond order of a bond between a
 * hop 1 and a hop 2 ghost atom depends on the total bond order of the hop 2 atom, hence
 * on its bonds to hop 3 atoms, and an atom gathers its force from its own bond list.
 * So the ghost atoms up to three bonds away need bond lists. Pass 1 handles the native
 * atoms and marks their ghost candidates (hop 1), pass 2 handles the hop 1 ghost atoms
 * and marks their unmarked ghost candidates (hop 2), pass 3 does the same for hop 2
 * and marks hop 3, pass 4 handles the hop 3 ghost atoms. All other ghost atoms get no
 * candidates and therefore empty bond lists.
 *
 * trim (PUREMD_GHOST_TRIM, step 152): a hop 3 ghost atom is not part of any bonded term
 * and of no bond whose coefficients are nonzero (those bonds have an end at hop 0 or 1).
 * It only receives the force that the total bond order of a hop 2 atom puts on it, and
 * it gathers that force through its own entries toward hop 2 atoms. Its bonds to hop 3
 * atoms and to atoms without a bond list multiply zeros only. trim = 1: pass 4 keeps
 * the candidates toward atoms up to hop 2 only. trim = 2 (compare mode): these come
 * first in the row and end at cand_end, the other candidates follow and end at
 * cand_end_full, so that the same candidates serve both the trimmed and the full rows. */
GPU_GLOBAL void k_build_bond_cand( reax_atom const * const my_atoms,
        reax_list far_nbr_list, real cutoff,
        int * const cand, int * const cand_end, int N, int const * const rebuild,
        real const * const rmax_tab, real skin, int num_atom_types,
        int n, int * const hop, int stamp, int pass, int * const cand_j,
        int shift, int * const over, int trim, int * const cand_end_full,
        int * const stamp_built, int const * const gg_end, int * const gg_viol )
{
    int i, j, pj, lane_id, itr, start_i, end_i, top, flag, cs, ce, scan;
    real r_ij;
    rvec x_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N || *rebuild == 0 ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    /* memfix: the candidate row is the far row scaled down by 2^shift */
    cs = start_i >> shift;
    ce = ((i + 1 < far_nbr_list.n) ? Start_Index( i + 1, &far_nbr_list )
            : far_nbr_list.max_intrs) >> shift;
    top = cs;

    /* the stamp of this build, for the kernels that read the hop marks later */
    if ( pass == 1 && i == 0 && lane_id == 0 ) {
        *stamp_built = stamp;
    }

    if ( pass == 1 ) {
        if ( i >= n ) {
            /* ghost atom: no candidates unless pass 2 or 3 picks it up */
            if ( lane_id == 0 ) {
                cand_end[i] = cs;
                if ( trim == 2 ) {
                    cand_end_full[i] = cs;
                }
            }
            return;
        }
    } else if ( pass > 1 ) {
        if ( i < n || hop[i] != stamp + pass - 1 ) {
            return;
        }
    }
    rvec_Copy( x_i, my_atoms[i].x );
    const int type_i = my_atoms[i].type;
    /* compare mode: a second scan of the row of a hop 3 atom for the candidates that the
     * trimmed row leaves out */
    const int nscan = (pass == 4 && trim == 2) ? 2 : 1;

    for ( scan = 0; scan < nscan; ++scan ) {
    for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
        r_ij = cutoff + 1.0;
        if ( pj < end_i ) {
            j = far_nbr_list.far_nbr_list.nbr[pj];
            r_ij = norm3d( my_atoms[j].x[0] - x_i[0], my_atoms[j].x[1] - x_i[1], my_atoms[j].x[2] - x_i[2] );
        }
        /* no bond forms beyond the largest bonding distance of the two atom types */
        flag = (pj < end_i && r_ij <= cutoff
                && r_ij <= rmax_tab[index_tbp(type_i, my_atoms[j].type, num_atom_types)] + skin) ? 1 : 0;
        /* compare mode: a pair of ghost atoms that the trimmed far neighbor list would
         * not hold */
        if ( flag == 1 && scan == 0 && gg_end != NULL && i >= n && j >= n && pj >= gg_end[i] ) {
            atomicAdd( gg_viol, 1 );
        }
        if ( flag == 1 && pass == 4 && trim > 0 ) {
            /* hop 3 atom: scan 0 takes the candidates up to hop 2 (the marks are final
             * after pass 3), scan 1 the others */
            const int nearj = (j < n || (hop[j] > stamp && hop[j] <= stamp + 2)) ? 1 : 0;
            flag = (nearj == 1 - scan) ? 1 : 0;
        }
        const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag );

        if ( flag ) {
            const int pos = top + LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );
            if ( pos < ce ) {
                cand[pos] = pj;
                cand_j[pos] = j;
            } else {
                *over = 1;
            }
            /* mark the ghost atoms one bond further out */
            if ( pass > 0 && pass < 4 && j >= n && !(hop[j] > stamp && hop[j] < stamp + pass) ) {
                hop[j] = stamp + pass;
            }
        }

        top += LANE_POPC( wmask );
        pj += warpSize;
    }

    if ( scan == 0 && lane_id == 0 ) {
        cand_end[i] = MIN( top, ce );
    }
    }

    if ( trim == 2 && lane_id == 0 ) {
        cand_end_full[i] = MIN( top, ce );
    }
}


/* Same as k_init_bonds_opt, but scans the bond candidates only, with positions
 * and types read from the compact atom records and the atom index of each
 * candidate from cand_j */
/* lanes per atom in k_init_bonds_cand_pack (logical warps, see gpu_helpers.h) */
#ifndef LW_BONDS_CAND
  #define LW_BONDS_CAND LW_SHORT_LIST(16)
#endif

/* step 59: register cap through launch bounds (blocks of at most
 * GPU_BLOCK_SIZE threads, LB_BONDS_CAND blocks per SM) */
#ifndef LB_BONDS_CAND
#define LB_BONDS_CAND (4)
#endif
GPU_GLOBAL void __launch_bounds__(GPU_BLOCK_SIZE, LB_BONDS_CAND) k_init_bonds_cand_pack( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real * const total_bond_order, rvec * const dDeltap_self,
        real cutoff1, real cutoff2, real bo_cut, int smooth,
        reax_list far_nbr_list, reax_list bond_list, int n, int N,
        int num_atom_types, int * const max_bonds, int * const realloc,
        int const * const cand, int const * const cand_end,
        vdw_atom const * const pk, int const * const cand_j,
        real const * const bo_ln, int shift )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp21[];
    cub::WarpReduce<double>::TempStorage *temp22;
    int i, j, c, warp_id, lane_id, itr;
    int start_i, end_i, tbp_ij;
    int type_i, type_j;
    int btop_i, offset, flag, num_bonds;
    real cutoff, r_ij;
    real C12, C34, C56;
    real BO_s, BO_pi, BO_pi2, BO;
    real total_bond_order_i;
    rvec dDeltap_self_i;
    rvec x_i, dv;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / LW_BONDS_CAND;

    if ( i >= N ) {
        return;
    }

    warp_id = threadIdx.x / warpSize;
    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % LW_BONDS_CAND;
    temp22 = (cub::WarpReduce<double>::TempStorage *) &temp21[warp_id];
    type_i = pk[i].type;
    x_i[0] = pk[i].x[0];
    x_i[1] = pk[i].x[1];
    x_i[2] = pk[i].x[2];
    start_i = Start_Index( i, &far_nbr_list ) >> shift;
    end_i = cand_end[i];
    btop_i = Start_Index( i, &bond_list );
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int b_cap = btop_i + max_bonds[i];
    total_bond_order_i = 0.0;
    rvec_MakeZero( dDeltap_self_i );

    if ( i < n ) {
        cutoff = cutoff1;
//        bond_mark[i] = 0;
    } else {
        cutoff = cutoff2;
        /* put ghost atoms to an infinite distance (i.e., 1000) */
//        bond_mark[i] = 1000;
    }

    for ( itr = 0, c = start_i + lane_id; itr < (end_i - start_i + LW_BONDS_CAND - 1) / LW_BONDS_CAND; ++itr ) {
        /* distance and displacement from the positions */
        r_ij = cutoff + 1.0;
        if ( c < end_i ) {
            j = cand_j[c];
            dv[0] = pk[j].x[0] - x_i[0];
            dv[1] = pk[j].x[1] - x_i[1];
            dv[2] = pk[j].x[2] - x_i[2];
            r_ij = norm3d( dv[0], dv[1], dv[2] );
        }
        /* uncorrected bond orders */
        if ( c < end_i && r_ij <= cutoff ) {
            type_j = pk[j].type;
            tbp_ij = index_tbp(type_i, type_j, num_atom_types);
            /* step 53: one logarithm for the three powers of r */
            const real ln_r = log( r_ij );

            /* uncorrected bond orders */
            if ( sbp[type_i].r_s > 0.0 && sbp[type_j].r_s > 0.0 ) {
                C12 = tbp[tbp_ij].p_bo1 * exp( tbp[tbp_ij].p_bo2 * (ln_r - bo_ln[3 * tbp_ij]) );
                BO_s = (1.0 + bo_cut) * EXP( C12 );
            } else {
                C12 = 0.0;
                BO_s = 0.0;
            }

            if ( sbp[type_i].r_pi > 0.0 && sbp[type_j].r_pi > 0.0 ) {
                C34 = tbp[tbp_ij].p_bo3 * exp( tbp[tbp_ij].p_bo4 * (ln_r - bo_ln[3 * tbp_ij + 1]) );
                BO_pi = EXP( C34 );
            } else {
                C34 = 0.0;
                BO_pi = 0.0;
            }

            if ( sbp[type_i].r_pi_pi > 0.0 && sbp[type_j].r_pi_pi > 0.0 ) {
                C56 = tbp[tbp_ij].p_bo5 * exp( tbp[tbp_ij].p_bo6 * (ln_r - bo_ln[3 * tbp_ij + 2]) );
                BO_pi2 = EXP( C56 );
            } else {
                C56 = 0.0;
                BO_pi2 = 0.0;
            }
        } else {
            BO_s = 0.0;
            BO_pi = 0.0;
            BO_pi2 = 0.0;
        }

        /* initially BO values are the uncorrected ones, page 1 */
        BO = BO_s + BO_pi + BO_pi2;

        offset = (c < end_i && r_ij <= cutoff && BO >= bo_cut) ? 1 : 0;
        flag = (offset == 1) ? TRUE : FALSE;
        const lane_mask_t wmask = lw_ballot<LW_BONDS_CAND>( flag == TRUE );
        offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

        if ( flag == TRUE && btop_i + offset < b_cap ) {
            /* compute and append bond info to list */
            GPU_Compute_BOp( bond_list, bo_cut, smooth, i, btop_i + offset,
                    j,
                    C12, C34, C56, BO_s, BO_pi, BO_pi2, BO,
                    r_ij,
                    &dv, far_nbr_list.format,
                    &tbp[tbp_ij], dDeltap_self_i, &total_bond_order_i );

            /* TODO: future optimization if bond_mark implemented */
//            if ( bond_mark[j] > bond_mark[i] + 1 ) {
//                bond_mark[j] = bond_mark[i] + 1;
//            } else if ( bond_mark[i] > bond_mark[j] + 1 ) {
//                bond_mark[i] = bond_mark[j] + 1;
//            }
        }

        /* get btop_i from thread in last lane */
        btop_i += LANE_POPC( wmask );

        c += LW_BONDS_CAND;
    }

    total_bond_order_i = LW_SUM( LW_BONDS_CAND, temp22[warp_id], total_bond_order_i );
    dDeltap_self_i[0] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[0] );
    dDeltap_self_i[1] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[1] );
    dDeltap_self_i[2] = LW_SUM( LW_BONDS_CAND, temp22[warp_id], dDeltap_self_i[2] );

    if ( lane_id == 0 )
    {
        Set_End_Index( i, MIN( btop_i, b_cap ), &bond_list );

        num_bonds = btop_i - Start_Index( i, &bond_list );

        /* copy bond info to atom structure
         * (needed for atom ownership transfer via MPI) */
        my_atoms[i].num_bonds = num_bonds;

        total_bond_order[i] = total_bond_order_i;
        rvec_Copy( dDeltap_self[i], dDeltap_self_i );

        /* reallocation check */
        if ( num_bonds > max_bonds[i] )
        {
            *realloc = TRUE;
        }
    }
}


/* Construct the interaction list for hydrogen bonds */
GPU_GLOBAL void k_init_hbonds( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, real cutoff,
        reax_list far_nbr_list, reax_list hbond_list,
        int n, int N, int num_atom_types, int * const max_hbonds, int * const realloc )
{
    int i, j, pj;
    int start_i, end_i;
    int type_i, type_j;
    int ihb, jhb, ihb_top;
    int num_hbonds;
    reax_atom *atom_i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    atom_i = &my_atoms[i];
    type_i = atom_i->type;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    ihb = sbp[type_i].p_hbond;

    ihb_top = Start_Index( atom_i->Hindex, &hbond_list );

    if ( (i < n && ihb == H_ATOM) || ihb == H_BONDING_ATOM ) {
        /* check if j is within cutoff */
        for ( pj = start_i; pj < end_i; ++pj ) {
            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                jhb = sbp[type_j].p_hbond;

                /* atom i: H bonding, ghost
                 * atom j: H atom, native */
                if ( i >= n && j < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top] = j;
                    hbond_list.hbond_list.scl[ihb_top] = -1;
                    hbond_list.hbond_list.ptr[ihb_top] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top] );
#endif

                    ++ihb_top;
                }
                /* atom i: H atom, native
                 * atom j: H bonding atom */
                else if ( i < n
                        && ihb == H_ATOM && jhb == H_BONDING_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top] = j;
                    hbond_list.hbond_list.scl[ihb_top] = 1;
                    hbond_list.hbond_list.ptr[ihb_top] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top] );
#endif

                    ++ihb_top;
                }
                /* atom i: H bonding atom, native
                 * atom j: H atom, native */
                else if ( i < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n ) {
                    hbond_list.hbond_list.nbr[ihb_top] = j;
                    hbond_list.hbond_list.scl[ihb_top] = -1;
                    hbond_list.hbond_list.ptr[ihb_top] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top] );
#endif

                    ++ihb_top;
                }
            }
        }
    }

    Set_End_Index( atom_i->Hindex, ihb_top, &hbond_list );

    num_hbonds = ihb_top - Start_Index( atom_i->Hindex, &hbond_list );

    /* copy hbond info to atom structure
     * (needed for atom ownership transfer via MPI) */
    my_atoms[i].num_hbonds = num_hbonds;

    /* reallocation check */
    if ( num_hbonds > max_hbonds[i] ) {
        *realloc = TRUE;
    }
}


/* Construct the interaction list for hydrogen bonds */
GPU_GLOBAL void k_init_hbonds_opt( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, real cutoff,
        reax_list far_nbr_list, reax_list hbond_list,
        int n, int N, int num_atom_types, int * const max_hbonds, int * const realloc,
        int trim )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp3[];
    int i, j, pj, lane_id, itr;
    int start_i, end_i;
    int type_i, type_j;
    int ihb, jhb, ihb_top, offset, flag;
    int num_hbonds;
    reax_atom *atom_i;
    rvec x_i;

    /* all threads within a warp are assigned the bonds
     * for a unique atom */
    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    atom_i = &my_atoms[i];
    type_i = atom_i->type;
    rvec_Copy( x_i, atom_i->x );
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    ihb = sbp[type_i].p_hbond;

    ihb_top = Start_Index( atom_i->Hindex, &hbond_list );
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int hb_cap = ihb_top + max_hbonds[i];

    /* step 152, trim: the rows of the acceptors (toward the hydrogen atoms of this
     * rank) have no reader, the force kernels read the rows of the hydrogen atoms */
    if ( (i < n && ihb == H_ATOM) || (ihb == H_BONDING_ATOM && trim == 0) ) {
        for ( itr = 0, pj = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
            if ( pj < end_i ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                jhb = sbp[type_j].p_hbond;

                offset = (pj < end_i
                        && ((i >= n && j < n && ihb == H_BONDING_ATOM && jhb == H_ATOM)
                            || (i < n && ihb == H_ATOM && jhb == H_BONDING_ATOM)
                            || (i < n && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n))
                        && norm3d( my_atoms[j].x[0] - x_i[0], my_atoms[j].x[1] - x_i[1], my_atoms[j].x[2] - x_i[2] ) <= cutoff) ? 1 : 0;
            } else {
                offset = 0;
            }

            flag = (offset == 1) ? TRUE : FALSE;
            const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
            offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

            if ( flag == TRUE && ihb_top + offset < hb_cap ) {
                /* atom i: H bonding, ghost
                 * atom j: H atom, native */
                if ( i >= n && j < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = -1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
                /* atom i: H atom, native
                 * atom j: H bonding atom */
                else if ( i < n
                        && ihb == H_ATOM && jhb == H_BONDING_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = 1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
                /* atom i: H bonding atom, native
                 * atom j: H atom, native */
                else if ( i < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = -1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
            }

            /* get ihb_top from thread in last lane */
            ihb_top += LANE_POPC( wmask );

            pj += warpSize;
        }
    }

    if ( lane_id == 0 ) {
        Set_End_Index( atom_i->Hindex, MIN( ihb_top, hb_cap ), &hbond_list );

        num_hbonds = ihb_top - Start_Index( atom_i->Hindex, &hbond_list );

        /* copy hbond info to atom structure
         * (needed for atom ownership transfer via MPI) */
        my_atoms[i].num_hbonds = num_hbonds;

        /* reallocation check */
        if ( num_hbonds > max_hbonds[i] ) {
            *realloc = TRUE;
        }
    }
}


/* Collect, for each atom that can take part in hydrogen bonds, the far neighbor
 * list positions of the partners of the matching kind within the hydrogen bond
 * cutoff plus the neighbor list buffer. The candidates stay valid until the
 * neighbor list is rebuilt. One warp per atom. */
GPU_GLOBAL void k_build_hbond_cand( reax_atom const * const my_atoms,
        single_body_parameters const * const sbp, real cutoff,
        reax_list far_nbr_list, int n, int N, int * const cand, int * const cand_end,
        int * const cand_j, int shift, int * const over, int trim )
{
    int i, j, pj, lane_id, base, cnt, keep, start_i, end_i, ihb, jhb, cs, ce;
    lane_mask_t mask;
    rvec x_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    start_i = Start_Index( i, &far_nbr_list );
    end_i = End_Index( i, &far_nbr_list );
    ihb = sbp[my_atoms[i].type].p_hbond;
    rvec_Copy( x_i, my_atoms[i].x );
    /* memfix: the candidate row is the far row scaled down by 2^shift */
    cs = start_i >> shift;
    ce = ((i + 1 < far_nbr_list.n) ? Start_Index( i + 1, &far_nbr_list )
            : far_nbr_list.max_intrs) >> shift;
    cnt = 0;

    /* step 152, trim: the rows of the acceptors (toward the hydrogen atoms of this
     * rank) have no reader, the force kernels read the rows of the hydrogen atoms */
    if ( (i < n && ihb == H_ATOM) || (ihb == H_BONDING_ATOM && trim == 0) ) {
        for ( base = start_i; base < end_i; base += warpSize ) {
            pj = base + lane_id;
            keep = 0;

            if ( pj < end_i ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                jhb = sbp[my_atoms[j].type].p_hbond;
                keep = (((i >= n && j < n && ihb == H_BONDING_ATOM && jhb == H_ATOM)
                            || (i < n && ihb == H_ATOM && jhb == H_BONDING_ATOM)
                            || (i < n && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n))
                        && norm3d( my_atoms[j].x[0] - x_i[0], my_atoms[j].x[1] - x_i[1], my_atoms[j].x[2] - x_i[2] ) <= cutoff) ? 1 : 0;
            }

            mask = __ballot_sync( FULL_WARP_MASK, keep );
            if ( keep ) {
                const int pos = cs + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) );
                if ( pos < ce ) {
                    cand[pos] = pj;
                    cand_j[pos] = j;
                } else {
                    *over = 1;
                }
            }
            cnt += LANE_POPC( mask );
        }
    }

    if ( lane_id == 0 ) {
        cand_end[i] = MIN( cs + cnt, ce );
    }
}


/* Same as k_init_hbonds_opt, but scans the hydrogen bond candidates only, with
 * positions and types read from the compact atom records and the atom index of
 * each candidate from cand_j */
GPU_GLOBAL void k_init_hbonds_cand_pack( reax_atom * const my_atoms,
        single_body_parameters const * const sbp, real cutoff,
        reax_list far_nbr_list, reax_list hbond_list,
        int n, int N, int num_atom_types, int * const max_hbonds, int * const realloc,
        int const * const cand, int const * const cand_end,
        vdw_atom const * const pk, int const * const cand_j, int shift, int trim )
{
    extern __shared__ cub::WarpScan<int>::TempStorage temp3[];
    int i, j, pj, c, lane_id, itr;
    int start_i, end_i;
    int type_i, type_j;
    int ihb, jhb, ihb_top, offset, flag;
    int num_hbonds;
    reax_atom *atom_i;
    rvec x_i;

    /* all threads within a warp are assigned the bonds
     * for a unique atom */
    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    atom_i = &my_atoms[i];
    type_i = pk[i].type;
    x_i[0] = pk[i].x[0];
    x_i[1] = pk[i].x[1];
    x_i[2] = pk[i].x[2];
    start_i = Start_Index( i, &far_nbr_list ) >> shift;
    end_i = cand_end[i];
    ihb = sbp[type_i].p_hbond;

    ihb_top = Start_Index( atom_i->Hindex, &hbond_list );
    /* row capacity: an entry is written only while the row has room; the count goes on
     * for the reallocation check below */
    const int hb_cap = ihb_top + max_hbonds[i];

    /* step 152, trim: the rows of the acceptors (toward the hydrogen atoms of this
     * rank) have no reader, the force kernels read the rows of the hydrogen atoms */
    if ( (i < n && ihb == H_ATOM) || (ihb == H_BONDING_ATOM && trim == 0) ) {
        for ( itr = 0, c = start_i + lane_id; itr < (end_i - start_i + warpSize - 1) / warpSize; ++itr ) {
            /* candidates hold far neighbor list positions, in far list order */
            pj = (c < end_i) ? cand[c] : 0;
            if ( c < end_i ) {
                j = cand_j[c];
                type_j = pk[j].type;
                jhb = sbp[type_j].p_hbond;

                offset = (c < end_i
                        && ((i >= n && j < n && ihb == H_BONDING_ATOM && jhb == H_ATOM)
                            || (i < n && ihb == H_ATOM && jhb == H_BONDING_ATOM)
                            || (i < n && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n))
                        && norm3d( pk[j].x[0] - x_i[0], pk[j].x[1] - x_i[1], pk[j].x[2] - x_i[2] ) <= cutoff) ? 1 : 0;
            } else {
                offset = 0;
            }

            flag = (offset == 1) ? TRUE : FALSE;
            const lane_mask_t wmask = __ballot_sync( FULL_WARP_MASK, flag == TRUE );
            offset = LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );

            if ( flag == TRUE && ihb_top + offset < hb_cap ) {
                /* atom i: H bonding, ghost
                 * atom j: H atom, native */
                if ( i >= n && j < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = -1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
                /* atom i: H atom, native
                 * atom j: H bonding atom */
                else if ( i < n
                        && ihb == H_ATOM && jhb == H_BONDING_ATOM ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = 1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
                /* atom i: H bonding atom, native
                 * atom j: H atom, native */
                else if ( i < n
                        && ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n ) {
                    hbond_list.hbond_list.nbr[ihb_top + offset] = j;
                    hbond_list.hbond_list.scl[ihb_top + offset] = -1;
                    hbond_list.hbond_list.ptr[ihb_top + offset] = pj;
#if !defined(GPU_KERNEL_ATOMIC)
//                    hbond_list.hbond_list.sym_index[ihb_top + offset] = -1;
//                    rvec_MakeZero( hbond_list.hbond_list.f_hb[ihb_top + offset] );
#endif
                }
            }

            /* get ihb_top from thread in last lane */
            ihb_top += LANE_POPC( wmask );

            c += warpSize;
        }
    }

    if ( lane_id == 0 ) {
        Set_End_Index( atom_i->Hindex, MIN( ihb_top, hb_cap ), &hbond_list );

        num_hbonds = ihb_top - Start_Index( atom_i->Hindex, &hbond_list );

        /* copy hbond info to atom structure
         * (needed for atom ownership transfer via MPI) */
        my_atoms[i].num_hbonds = num_hbonds;

        /* reallocation check */
        if ( num_hbonds > max_hbonds[i] ) {
            *realloc = TRUE;
        }
    }
}


/* v3.6.2: distance of the pair pj of the far neighbor list, in the row of the atom at
 * x_i. The list stores the distances only when they are not computed on the fly
 * (dist_otf off); otherwise they come from the current positions (pos), as the distance
 * refresh kernel (k_init_dist_opt) computed them for these estimates before. */
GPU_DEVICE static inline real Far_Pair_Dist( reax_list const * const far_nbr_list,
        rvec const * const pos, real const * const x_i, int pj )
{
    int j;

    if ( far_nbr_list->far_nbr_list.d != NULL ) {
        return far_nbr_list->far_nbr_list.d[pj];
    }

    j = far_nbr_list->far_nbr_list.nbr[pj];

    return norm3d( pos[j][0] - x_i[0], pos[j][1] - x_i[1], pos[j][2] - x_i[2] );
}


/* Construct the interaction list for bonds */
GPU_GLOBAL void k_estimate_storages_cm_half( reax_atom const * const my_atoms,
        real cutoff, reax_list far_nbr_list, int cm_n, int cm_n_max,
        int * const cm_entries, int * const max_cm_entries )
{
    int i, j, pj; 
    int start_i, end_i;
    int num_cm_entries;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= cm_n_max ) {
        return;
    }

    num_cm_entries = 0;

    if ( i < cm_n ) {
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        /* diagonal entry */
        ++num_cm_entries;

        for ( pj = start_i; pj < end_i; ++pj ) { 
            j = far_nbr_list.far_nbr_list.nbr[pj];

            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff
                    && (j < cm_n || my_atoms[i].orig_id < my_atoms[j].orig_id) ) {
                ++num_cm_entries;
            }
        }
    }

    cm_entries[i] = num_cm_entries;
    /* round up to the nearest multiple of warp size to ensure that reads along
     * rows can be coalesced */
    max_cm_entries[i] = max( ((int) CEIL( num_cm_entries * SAFE_ZONE )
                + warpSize - 1) / warpSize * warpSize, MIN_CM_ENTRIES );
}


GPU_GLOBAL void k_estimate_storages_cm_full( real cutoff,
        reax_list far_nbr_list, int cm_n, int cm_n_max,
        int * const cm_entries, int * const max_cm_entries )
{
    int i, pj; 
    int start_i, end_i;
    int num_cm_entries;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= cm_n_max ) {
        return;
    }

    num_cm_entries = 0;

    if ( i < cm_n ) {
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        /* diagonal entry */
        ++num_cm_entries;

        for ( pj = start_i; pj < end_i; ++pj ) { 
            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                ++num_cm_entries;
            }
        }
    }

    cm_entries[i] = num_cm_entries;
    /* round up to the nearest multiple of warp size to ensure that reads along
     * rows can be coalesced */
    max_cm_entries[i] = max( ((int) CEIL( num_cm_entries * SAFE_ZONE )
                + warpSize - 1) / warpSize * warpSize, MIN_CM_ENTRIES );
}


GPU_GLOBAL void k_estimate_storages_cm_full_opt( real cutoff,
        reax_list far_nbr_list, int cm_n, int cm_n_max,
        int * const cm_entries, int * const max_cm_entries, rvec const * const pos )
{
    extern __shared__ cub::WarpReduce<int>::TempStorage temp4[];
    int i, pj, start_i, end_i, lane_id, num_cm_entries;
    rvec x_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= cm_n_max ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    num_cm_entries = 0;

    if ( i < cm_n ) {
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );
        if ( pos != NULL ) {
            rvec_Copy( x_i, pos[i] );
        } else {
            rvec_MakeZero( x_i );
        }

        for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) { 
            if ( Far_Pair_Dist( &far_nbr_list, pos, x_i, pj ) <= cutoff ) {
                ++num_cm_entries;
            }
        }

        num_cm_entries = cub::WarpReduce<int>(temp4[threadIdx.x / warpSize]).Sum(num_cm_entries);

        /* diagonal entry -- only matters for thread in lane 0 (add once) */
        ++num_cm_entries;
    }

    if ( lane_id == 0 ) {
        cm_entries[i] = num_cm_entries;
        /* round up to the nearest multiple of warp size to ensure that reads along
         * rows can be coalesced */
        max_cm_entries[i] = max( ((int) CEIL( num_cm_entries * SAFE_ZONE )
                    + warpSize - 1) / warpSize * warpSize, MIN_CM_ENTRIES );
    }
}


GPU_GLOBAL void k_estimate_storage_bonds( reax_atom const * const my_atoms, 
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real cutoff1, real cutoff2, real bo_cut, reax_list far_nbr_list, 
        int num_atom_types, int n, int N, int total_cap,
        int * const bonds, int * const max_bonds )
{
    int i, j, pj; 
    int start_i, end_i;
    int type_i, type_j, tbp_ij;
    int num_bonds;
    real cutoff, r_ij; 
    real C12, C34, C56;
    real BO_s, BO_pi, BO_pi2;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= total_cap ) {
        return;
    }

    num_bonds = 0;

    if ( i < N ) {
        type_i = my_atoms[i].type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );

        if ( i < n ) {
            cutoff = cutoff1;
        } else {
            cutoff = cutoff2;
        }

        for ( pj = start_i; pj < end_i; ++pj ) { 
            if ( far_nbr_list.far_nbr_list.d[pj] <= cutoff ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                r_ij = far_nbr_list.far_nbr_list.d[pj];
                tbp_ij = index_tbp(type_i ,type_j, num_atom_types);

                /* uncorrected bond orders */
                if ( sbp[type_i].r_s > 0.0 && sbp[type_j].r_s > 0.0 ) {
                    C12 = tbp[tbp_ij].p_bo1 * POW( r_ij / tbp[tbp_ij].r_s, tbp[tbp_ij].p_bo2 );
                    BO_s = (1.0 + bo_cut) * EXP( C12 );
                } else {
                    C12 = 0.0;
                    BO_s = 0.0;
                }

                if ( sbp[type_i].r_pi > 0.0 && sbp[type_j].r_pi > 0.0 ) {
                    C34 = tbp[tbp_ij].p_bo3 * POW( r_ij / tbp[tbp_ij].r_p, tbp[tbp_ij].p_bo4 );
                    BO_pi = EXP( C34 );
                } else {
                    C34 = 0.0;
                    BO_pi = 0.0;
                }

                if ( sbp[type_i].r_pi_pi > 0.0 && sbp[type_j].r_pi_pi > 0.0 ) {
                    C56 = tbp[tbp_ij].p_bo5 * POW( r_ij / tbp[tbp_ij].r_pp, tbp[tbp_ij].p_bo6 );
                    BO_pi2= EXP( C56 );
                } else {
                    C56 = 0.0;
                    BO_pi2 = 0.0;
                }

                /* initially BO values are the uncorrected ones, page 1 */
                if ( BO_s + BO_pi + BO_pi2 >= bo_cut ) {
                    ++num_bonds;
                }
            }
        }
    }

    bonds[i] = num_bonds;
    /* round up to the nearest multiple of warp size to ensure that reads along
     * rows can be coalesced */
    max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)
                + GPU_ROW_ALIGN - 1) / GPU_ROW_ALIGN * GPU_ROW_ALIGN, GPU_ROW_ALIGN );
}


GPU_GLOBAL void k_estimate_storage_bonds_opt( reax_atom const * const my_atoms, 
        single_body_parameters const * const sbp, two_body_parameters const * const tbp,
        real cutoff1, real cutoff2, real bo_cut, reax_list far_nbr_list, 
        int num_atom_types, int n, int N, int total_cap,
        int * const bonds, int * const max_bonds, rvec const * const pos )
{
    extern __shared__ cub::WarpReduce<int>::TempStorage temp5[];
    int i, j, pj, lane_id; 
    int start_i, end_i;
    int type_i, type_j, tbp_ij;
    int num_bonds;
    real cutoff, r_ij; 
    real C12, C34, C56;
    real BO_s, BO_pi, BO_pi2;
    real r_s, r_pi, r_pi_pi;
    rvec x_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= total_cap ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;
    num_bonds = 0;

    if ( i < N ) {
        type_i = my_atoms[i].type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );
        r_s = sbp[type_i].r_s;
        r_pi = sbp[type_i].r_pi;
        r_pi_pi = sbp[type_i].r_pi_pi;

        if ( i < n ) {
            cutoff = cutoff1;
        } else {
            cutoff = cutoff2;
        }
        if ( pos != NULL ) {
            rvec_Copy( x_i, pos[i] );
        } else {
            rvec_MakeZero( x_i );
        }

        for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) { 
            r_ij = Far_Pair_Dist( &far_nbr_list, pos, x_i, pj );

            if ( r_ij <= cutoff ) {
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                tbp_ij = index_tbp(type_i ,type_j, num_atom_types);

                /* uncorrected bond orders */
                if ( r_s > 0.0 && sbp[type_j].r_s > 0.0 ) {
                    C12 = tbp[tbp_ij].p_bo1 * POW( r_ij / tbp[tbp_ij].r_s, tbp[tbp_ij].p_bo2 );
                    BO_s = (1.0 + bo_cut) * EXP( C12 );
                } else {
                    C12 = 0.0;
                    BO_s = 0.0;
                }

                if ( r_pi > 0.0 && sbp[type_j].r_pi > 0.0 ) {
                    C34 = tbp[tbp_ij].p_bo3 * POW( r_ij / tbp[tbp_ij].r_p, tbp[tbp_ij].p_bo4 );
                    BO_pi = EXP( C34 );
                } else {
                    C34 = 0.0;
                    BO_pi = 0.0;
                }

                if ( r_pi_pi > 0.0 && sbp[type_j].r_pi_pi > 0.0 ) {
                    C56 = tbp[tbp_ij].p_bo5 * POW( r_ij / tbp[tbp_ij].r_pp, tbp[tbp_ij].p_bo6 );
                    BO_pi2= EXP( C56 );
                } else {
                    C56 = 0.0;
                    BO_pi2 = 0.0;
                }

                /* initially BO values are the uncorrected ones, page 1 */
                if ( BO_s + BO_pi + BO_pi2 >= bo_cut ) {
                    ++num_bonds;
                }
            }
        }

        num_bonds = cub::WarpReduce<int>(temp5[threadIdx.x / warpSize]).Sum(num_bonds);
    }

    if ( lane_id == 0 ) {
        bonds[i] = num_bonds;
        /* round up to the nearest multiple of warp size to ensure that reads along
         * rows can be coalesced */
        max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)
                    + GPU_ROW_ALIGN - 1) / GPU_ROW_ALIGN * GPU_ROW_ALIGN, GPU_ROW_ALIGN );
    }
}


GPU_GLOBAL void k_estimate_storage_hbonds( reax_atom const * const my_atoms, 
        single_body_parameters const * const sbp, real cutoff1, real cutoff2, real cutoff3,
        reax_list far_nbr_list, int num_atom_types, int n, int N,
        int total_cap, int * const hbonds, int * const max_hbonds )
{
    int i, j, pj; 
    int start_i, end_i;
    int type_i, type_j;
    int ihb, jhb;
    int num_hbonds;
    real cutoff;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= total_cap ) {
        return;
    }

    num_hbonds = 0;

    if ( i < N ) {
        type_i = my_atoms[i].type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );
        ihb = sbp[type_i].p_hbond;

        if ( i < n ) { 
            cutoff = cutoff1;
        }   else {
            cutoff = cutoff2;
        } 

        if ( (i < n && ihb == H_ATOM) || ihb == H_BONDING_ATOM ) {
            for ( pj = start_i; pj < end_i; ++pj ) { 
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                jhb = sbp[type_j].p_hbond;

                /* atom i: H bonding, ghost
                 * atom j: H atom, native */
                if ( i >= n && j < n && ihb == H_BONDING_ATOM && jhb == H_ATOM
                        && far_nbr_list.far_nbr_list.d[pj] <= cutoff1
                        && far_nbr_list.far_nbr_list.d[pj] <= cutoff3 ) {
                    ++num_hbonds;
                } else if ( i < n && far_nbr_list.far_nbr_list.d[pj] <= cutoff
                        && far_nbr_list.far_nbr_list.d[pj] <= cutoff3 ) {
                    /* atom i: H atom, native
                     * atom j: H bonding atom */
                    if ( ihb == H_ATOM && jhb == H_BONDING_ATOM ) {
                        ++num_hbonds;
                    }
                    /* atom i: H bonding atom, native
                     * atom j: H atom, native */
                    else if ( ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n ) {
                        ++num_hbonds;
                    }
                }
            }
        }
    }

    hbonds[i] = num_hbonds;
    /* round up to the nearest multiple of warp size to ensure that reads along
     * rows can be coalesced */
    max_hbonds[i] = max( ((int) CEIL(num_hbonds * SAFE_ZONE)
                + warpSize - 1) / warpSize * warpSize, MIN_HBONDS );
}


GPU_GLOBAL void k_estimate_storage_hbonds_opt( reax_atom const * const my_atoms, 
        single_body_parameters const * const sbp, real cutoff1, real cutoff2, real cutoff3,
        reax_list far_nbr_list, int num_atom_types, int n, int N,
        int total_cap, int * const hbonds, int * const max_hbonds, int trim,
        rvec const * const pos )
{
    extern __shared__ cub::WarpReduce<int>::TempStorage temp6[];
    int i, j, pj, lane_id;
    int start_i, end_i;
    int type_i, type_j;
    int ihb, jhb;
    int num_hbonds;
    real cutoff, r_ij;
    rvec x_i;

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= total_cap ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    num_hbonds = 0;

    if ( i < N ) {
        type_i = my_atoms[i].type;
        start_i = Start_Index( i, &far_nbr_list );
        end_i = End_Index( i, &far_nbr_list );
        ihb = sbp[type_i].p_hbond;

        if ( i < n ) { 
            cutoff = cutoff1;
        } else {
            cutoff = cutoff2;
        } 

        /* step 152, trim: the rows of the acceptors (toward the hydrogen atoms of this
         * rank) have no reader, the force kernels read the rows of the hydrogen atoms */
        if ( (i < n && ihb == H_ATOM) || (ihb == H_BONDING_ATOM && trim == 0) ) {
            if ( pos != NULL ) {
                rvec_Copy( x_i, pos[i] );
            } else {
                rvec_MakeZero( x_i );
            }

            for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) { 
                j = far_nbr_list.far_nbr_list.nbr[pj];
                type_j = my_atoms[j].type;
                jhb = sbp[type_j].p_hbond;

                /* the distance only for the pairs of an H atom and an H bonding atom */
                if ( (ihb == H_ATOM && jhb == H_BONDING_ATOM)
                        || (ihb == H_BONDING_ATOM && jhb == H_ATOM) ) {
                    r_ij = Far_Pair_Dist( &far_nbr_list, pos, x_i, pj );
                } else {
                    r_ij = cutoff3 + 1.0;
                }

                /* atom i: H bonding, ghost
                 * atom j: H atom, native */
                if ( i >= n && j < n && ihb == H_BONDING_ATOM && jhb == H_ATOM
                        && r_ij <= cutoff1
                        && r_ij <= cutoff3 ) {
                    ++num_hbonds;
                } else if ( i < n && r_ij <= cutoff
                        && r_ij <= cutoff3 ) {
                    /* atom i: H atom, native
                     * atom j: H bonding atom */
                    if ( ihb == H_ATOM && jhb == H_BONDING_ATOM ) {
                        ++num_hbonds;
                    }
                    /* atom i: H bonding atom, native
                     * atom j: H atom, native */
                    else if ( ihb == H_BONDING_ATOM && jhb == H_ATOM && j < n ) {
                        ++num_hbonds;
                    }
                }
            }

            num_hbonds = cub::WarpReduce<int>(temp6[threadIdx.x / warpSize]).Sum(num_hbonds);
        }
    }

    if ( lane_id == 0 ) {
        hbonds[i] = num_hbonds;
        /* round up to the nearest multiple of warp size to ensure that reads along
         * rows can be coalesced */
        max_hbonds[i] = max( ((int) CEIL(num_hbonds * SAFE_ZONE)
                    + warpSize - 1) / warpSize * warpSize, MIN_HBONDS );
    }
}


GPU_GLOBAL void k_update_sym_dbond_indices( reax_list bond_list, int N )
{
    int i, pj, pk, nbr_ij, nbr_jk;
#define BL (bond_list.bond_list_gpu)

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= N ) {
        return;
    }

    /* i-j bonds */
    for ( pj = Start_Index(i, &bond_list); pj < End_Index(i, &bond_list); ++pj ) {
        nbr_ij = BL.nbr[pj];

        /* j-k bonds */
        for ( pk = Start_Index(nbr_ij, &bond_list); pk < End_Index(nbr_ij, &bond_list); ++pk ) {
            nbr_jk = BL.nbr[pk];

            if ( i == nbr_jk && i > nbr_ij ) {
                BL.sym_index[pj] = pk;
                BL.sym_index[pk] = pj;
                break;
            }
        }
    }

#undef BL
}


GPU_GLOBAL void k_update_sym_dbond_indices_opt( reax_list bond_list, int N )
{
    int i, pj, pk, start_i, end_i, nbr_ij, nbr_jk, flag, lane_id;
#define BL (bond_list.bond_list_gpu)

    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;

    if ( i >= N ) {
        return;
    }

    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
    start_i = Start_Index(i, &bond_list);
    end_i = End_Index(i, &bond_list);

    /* i-j bonds */
    for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) {
        nbr_ij = BL.nbr[pj];
        flag = FALSE;

        /* j-k bonds */
        for ( pk = Start_Index(nbr_ij, &bond_list); pk < End_Index(nbr_ij, &bond_list); ++pk ) {
            nbr_jk = BL.nbr[pk];

            if ( i == nbr_jk && i > nbr_ij ) {
                flag = TRUE;
                break;
            }
        }

        if ( flag == TRUE ) {
            BL.sym_index[pj] = pk;
            BL.sym_index[pk] = pj;
        } else if ( Start_Index(nbr_ij, &bond_list) == End_Index(nbr_ij, &bond_list) ) {
            /* the neighbor has no bond list (ghost atom beyond the bonded range):
             * point the bond at itself so that the index is always valid */
            BL.sym_index[pj] = pj;
        }
    }

#undef BL
}


#if !defined(GPU_KERNEL_ATOMIC)
//GPU_GLOBAL void k_update_sym_hbond_indices_opt( reax_atom const * const my_atoms,
//        reax_list hbond_list, int N )
//{
//    int i, pj, pk, nbr_ij;
//    int start_i, end_i, flag, lane_id;
//
//    i = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
//
//    if ( i >= N ) {
//        return;
//    }
//
//    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize; 
//    start_i = Start_Index( my_atoms[i].Hindex, &hbond_list );
//    end_i = End_Index( my_atoms[i].Hindex, &hbond_list );
//
//    /* i-j H-bonds */
//    for ( pj = start_i + lane_id; pj < end_i; pj += warpSize ) {
//        nbr_ij = hbond_list.hbond_list.nbr[pj];
//        flag = FALSE;
//
//        /* j-k H-bonds */
//        for ( pk = Start_Index( my_atoms[nbr_ij].Hindex, &hbond_list );
//                pk < End_Index( my_atoms[nbr_ij].Hindex, &hbond_list ); ++pk ) {
//            if ( i == hbond_list.hbond_list.nbr[pk] ) {
//                flag = TRUE;
//                break;
//            }
//        }
//
//        if ( flag == TRUE ) {
//            hbond_list.hbond_list.sym_index[pj] = pk;
//            hbond_list.hbond_list.sym_index[pk] = pj;
//        }
//    }
//}
#endif


#if defined(DEBUG_FOCUS)
GPU_GLOBAL void k_print_forces( reax_atom const * const my_atoms,
        rvec const * const f, int n )
{
    int i; 

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    printf( "%8d: %24.15f, %24.15f, %24.15f\n",
            my_atoms[i].orig_id, f[i][0], f[i][1], f[i][2] );
}


GPU_GLOBAL void k_print_hbonds( reax_atom const * const my_atoms,
        reax_list hbond_list, int n, int rank, int step )
{
    int i, k, pj, start, end; 
    hbond_data *hbond_jk;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    start = Start_Index( my_atoms[i].Hindex, &hbond_list );
    end = End_Index( my_atoms[i].Hindex, &hbond_list );

    for ( pj = start; pj < end; ++pj ) {
        k = hbond_list.hbond_list[pj].nbr;
        hbond_jk = &hbond_list.hbond_list[pj];

#if !defined(GPU_KERNEL_ATOMIC)
        printf( "p%03d, step %05d: %8d: %8d, %24.15f, %24.15f, %24.15f\n",
                rank, step, my_atoms[i].Hindex, k,
                hbond_jk->f_hb[0],
                hbond_jk->f_hb[1],
                hbond_jk->f_hb[2] );
#else
        printf( "p%03d, step %05d: %8d: %8d\n",
                rank, step, my_atoms[i].Hindex, k );
#endif
    }
}
#endif


#if defined(DEBUG_FOCUS)
static void Print_Forces( reax_system const * const system,
        control_params const * const control )
{
    k_print_forces <<< control->blocks_n, control->gpu_block_size,
                   0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, workspace->d_workspace->f, system->n );
    cudaCheckError( );
}


static void Print_HBonds( reax_system const * const system,
        control_params const * const control, int step )
{
    k_print_hbonds <<< control->blocks_n, control->gpu_block_size,
                   0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, *(lists[HBONDS]), system->n, system->my_rank, step );
    cudaCheckError( );
}
#endif


/* Initialize indices for far neighbors list post reallocation
 *
 * system: atomic system info. */
/* memfix: far list capacity of the native atom rows (rows 0 to n - 1 come first,
 * so this is index[n]); sizes the lists that hold native rows only */
int gpu_far_local_cap = -1;

static int Far_Local_Cap( reax_list const * const far )
{
    return (gpu_far_local_cap > 0 && gpu_far_local_cap <= far->max_intrs)
        ? gpu_far_local_cap : far->max_intrs;
}


void GPU_Init_Neighbor_Indices( reax_system * const system,
        control_params const * const control, reax_list * const far_nbr_list )
{
    int blocks;

    blocks = far_nbr_list->n / control->gpu_block_size
        + (far_nbr_list->n % control->gpu_block_size == 0 ? 0 : 1);

    /* init indices */
    GPU_Scan_Excl_Sum( system->d_max_far_nbrs, far_nbr_list->index,
            far_nbr_list->n, 0, control->gpu_streams[0] );

    /* memfix: one 4 byte copy per new layout (rebuild steps) */
    if ( system->n < far_nbr_list->n ) {
        sCudaMemcpyAsync( &gpu_far_local_cap, &far_nbr_list->index[system->n], sizeof(int),
                cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );
        cudaStreamSynchronize( control->gpu_streams[0] );
    } else {
        gpu_far_local_cap = far_nbr_list->max_intrs;
    }

    /* init end_indices */
    k_init_end_index <<< blocks, control->gpu_block_size,
                     0, control->gpu_streams[0] >>>
        ( system->d_far_nbrs, far_nbr_list->index, far_nbr_list->end_index,
          far_nbr_list->n );
    cudaCheckError( );
}


/* Initialize indices for far hydrogen bonds list post reallocation
 *
 * system: atomic system info. */
void GPU_Init_HBond_Indices( reax_system * const system, storage * const workspace,
        reax_list * const hbond_list, int block_size, cudaStream_t s )
{
    int blocks, *temp;

    blocks = hbond_list->n / block_size
        + (hbond_list->n % block_size == 0 ? 0 : 1);

    sCudaCheckMalloc( &workspace->d_workspace->scratch[2],
            &workspace->d_workspace->scratch_size[2],
            sizeof(int) * hbond_list->n, __FILE__, __LINE__ );
    temp = (int *) workspace->d_workspace->scratch[2];

    /* init indices and end_indices */
    GPU_Scan_Excl_Sum( system->d_max_hbonds, temp, hbond_list->n, 2, s );

    k_init_hbond_indices <<< blocks, block_size, 0, s >>>
        ( system->d_my_atoms, system->reax_param.d_sbp, system->d_hbonds, temp, 
          hbond_list->index, hbond_list->end_index, system->N, hbond_list->n );
    cudaCheckError( );
}


/* Initialize indices for far bonds list post reallocation
 *
 * system: atomic system info. */
void GPU_Init_Bond_Indices( reax_system * const system, reax_list * const bond_list,
        int block_size, cudaStream_t s )
{
    int blocks;

    blocks = system->total_cap / block_size
        + (system->total_cap % block_size == 0 ? 0 : 1);

    /* init indices */
    GPU_Scan_Excl_Sum( system->d_max_bonds, bond_list->index,
            system->total_cap, 1, s );

    /* init end_indices */
    k_init_end_index <<< blocks, block_size, 0, s >>>
        ( system->d_bonds, bond_list->index, bond_list->end_index, system->total_cap );
    cudaCheckError( );
}


/* Initialize indices for charge matrix post reallocation
 *
 * system: atomic system info.
 * H: charge matrix */
void GPU_Init_Sparse_Matrix_Indices( reax_system * const system, sparse_matrix * const H,
        int block_size, cudaStream_t s )
{
    int blocks;

    blocks = H->n_max / block_size
        + (H->n_max % block_size == 0 ? 0 : 1);

    /* init start indices */
    GPU_Scan_Excl_Sum( system->d_max_cm_entries, H->start, H->n_max, 5, s );

    if ( H->format == SYM_HALF_MATRIX )
    {
        /* init end_indices */
        k_init_end_index <<< blocks, block_size, 0, s >>>
            ( system->d_cm_entries, H->start, H->end, H->n_max );
        cudaCheckError( );
    }
}


/* v3.6.2: current positions packed for the neighbor kernels (gpu_neighbors.cu) */
extern "C" rvec const * GPU_Nbr_Pack_Positions( reax_system const * const system,
        control_params const * const control );


void GPU_Estimate_Storages( reax_system * const system, control_params const * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        int realloc_cm, int realloc_bonds, int realloc_hbonds, int step )
{
    int blocks;
    rvec const *pos;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;
#endif

    /* v3.6.2: without stored distances in the far list (dist_otf on) the estimates take
     * the distances from the current positions, packed on stream 0 */
    pos = NULL;
    if ( lists[FAR_NBRS]->far_nbr_list.d == NULL
            && (realloc_cm == TRUE || realloc_bonds == TRUE || realloc_hbonds == TRUE) ) {
        pos = GPU_Nbr_Pack_Positions( system, control );
        cudaStreamSynchronize( control->gpu_streams[0] );
    }

    if ( realloc_cm == TRUE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_CM_START], control->gpu_streams[5] );
#endif

//        blocks = workspace->d_workspace->H.n_max / control->gpu_block_size
//            + (workspace->d_workspace->H.n_max % control->gpu_block_size == 0 ? 0 : 1);
        blocks = workspace->d_workspace->H.n_max * WARP_SIZE / control->gpu_block_size
            + (workspace->d_workspace->H.n_max * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

        if ( workspace->d_workspace->H.format == SYM_HALF_MATRIX ) {
            k_estimate_storages_cm_half <<< blocks, control->gpu_block_size, 0,
                                        control->gpu_streams[5] >>>
                ( system->d_my_atoms, control->nonb_cut,
                  *(lists[FAR_NBRS]), workspace->d_workspace->H.n,
                  workspace->d_workspace->H.n_max,
                  system->d_cm_entries, system->d_max_cm_entries );
        } else {
//            k_estimate_storages_cm_full <<< blocks, control->gpu_block_size, 0,
//                                        control->gpu_streams[5] >>>
//                ( control->nonb_cut, *(lists[FAR_NBRS]), workspace->d_workspace->H.n,
//                  workspace->d_workspace->H.n_max,
//                  system->d_cm_entries, system->d_max_cm_entries );

            k_estimate_storages_cm_full_opt <<< blocks, control->gpu_block_size,
                                            sizeof(cub::WarpReduce<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                            control->gpu_streams[5] >>>
                ( control->nonb_cut, *(lists[FAR_NBRS]), workspace->d_workspace->H.n,
                  workspace->d_workspace->H.n_max,
                  system->d_cm_entries, system->d_max_cm_entries, pos );
        }
        cudaCheckError( );

        GPU_Reduction_Sum( system->d_max_cm_entries, system->d_total_cm_entries,
                workspace->d_workspace->H.n_max, 5, control->gpu_streams[5] );
        sCudaMemcpyAsync( &system->total_cm_entries, system->d_total_cm_entries,
                sizeof(int), cudaMemcpyDeviceToHost, control->gpu_streams[5], __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_CM_STOP], control->gpu_streams[5] );
#endif
    }

    if ( realloc_bonds == TRUE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_START], control->gpu_streams[1] );
#endif

//        blocks = system->total_cap / control->gpu_block_size
//            + (system->total_cap % control->gpu_block_size == 0 ? 0 : 1);
        blocks = system->total_cap * WARP_SIZE / control->gpu_block_size
            + (system->total_cap * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

//        k_estimate_storage_bonds <<< blocks, control->gpu_block_size, 0,
//                                 control->gpu_streams[1] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp,
//              MIN( control->nonb_cut, control->bond_cut ), control->bond_cut, control->bo_cut,
//              *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
//              system->n, system->N, system->total_cap,
//              system->d_bonds, system->d_max_bonds );
        k_estimate_storage_bonds_opt <<< blocks, control->gpu_block_size,
                                     sizeof(cub::WarpReduce<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                     control->gpu_streams[1] >>>
            ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp, 
              MIN( control->nonb_cut, control->bond_cut ), control->bond_cut, control->bo_cut,
              *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
              system->n, system->N, system->total_cap,
              system->d_bonds, system->d_max_bonds, pos );
        cudaCheckError( );

        GPU_Reduction_Sum( system->d_max_bonds, system->d_total_bonds,
                system->total_cap, 1, control->gpu_streams[1] );
        sCudaMemcpyAsync( &system->total_bonds, system->d_total_bonds, sizeof(int), 
                cudaMemcpyDeviceToHost, control->gpu_streams[1], __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_STOP], control->gpu_streams[1] );
#endif
    }

    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && realloc_hbonds == TRUE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_START], control->gpu_streams[2] );
#endif

//        blocks = system->total_cap / control->gpu_block_size
//            + (system->total_cap % control->gpu_block_size == 0 ? 0 : 1);
        blocks = system->total_cap * WARP_SIZE / control->gpu_block_size
            + (system->total_cap * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

//        k_estimate_storage_hbonds <<< blocks, control->gpu_block_size, 0,
//                                  control->gpu_streams[2] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp,
//              control->nonb_cut, control->bond_cut, control->hbond_cut,
//              *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
//              system->n, system->N, system->total_cap,
//              system->d_hbonds, system->d_max_hbonds );
        k_estimate_storage_hbonds_opt <<< blocks, control->gpu_block_size,
                                      sizeof(cub::WarpReduce<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                      control->gpu_streams[2] >>>
            ( system->d_my_atoms, system->reax_param.d_sbp,
              control->nonb_cut, control->bond_cut, control->hbond_cut,
              *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
              system->n, system->N, system->total_cap,
              system->d_hbonds, system->d_max_hbonds,
              (GPU_Ghost_Trim_Mode( control ) == 1) ? 1 : 0, pos );
        cudaCheckError( );

        GPU_Reduction_Sum( system->d_max_hbonds, system->d_total_hbonds,
                system->total_cap, 2, control->gpu_streams[2] );
        sCudaMemcpyAsync( &system->total_hbonds, system->d_total_hbonds, sizeof(int), 
                cudaMemcpyDeviceToHost, control->gpu_streams[2], __FILE__, __LINE__ );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_STOP], control->gpu_streams[2] );
#endif
    }

    if ( realloc_cm == TRUE ) {
        cudaStreamSynchronize( control->gpu_streams[5] );

#if defined(LOG_PERFORMANCE)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_CM_START],
                control->gpu_time_events[TE_INIT_CM_STOP] ); 
        data->timing.init_cm += (real) (time_elapsed / 1000.0);
#endif
    }
    if ( realloc_bonds == TRUE ) {
        cudaStreamSynchronize( control->gpu_streams[1] );

#if defined(LOG_PERFORMANCE)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);
#endif
    }
    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && realloc_hbonds == TRUE ) {
        cudaStreamSynchronize( control->gpu_streams[2] );

#if defined(LOG_PERFORMANCE)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
                control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
        data->timing.init_hbond += (real) (time_elapsed / 1000.0);
#endif
    }
}


/* Initialize the bond list, hydrogen bond list, and charge matrix
 * data structures along with updating the pairwise distances in the
 * far neighbor (Verlet) list if required.
 *
 * NOTE: the control flow of the code follows a
 * try-compute-else-reallocate-and-retry logic which requires that
 * the initialization kernels be atomic transactions. Locks are used
 * to mark if the transaction succeeds (and thus should not be repeated).
 */
static int *d_bond_cand = NULL, *d_bond_cand_end = NULL;
/* atom index of each bond / hydrogen bond candidate (step 50) */
static int *d_bond_cand_j = NULL, *d_hbond_cand_j = NULL;
static size_t bond_cand_j_size = 0, hbond_cand_j_size = 0;
/* compact atom records of this step are packed (step 50) */
cudaEvent_t pack_ev;
static int pack_ev_ok = FALSE;
/* step 53: log of the three bond radii per pair of atom types */
static real *d_bond_ln = NULL;
static size_t bond_cand_size = 0, bond_cand_end_size = 0;
/* hop marks of the ghost atoms for k_build_bond_cand */
static int *d_bond_hop = NULL;
static size_t bond_hop_size = 0;
static int bond_hop_stamp = 0;
/* step 152, PUREMD_GHOST_TRIM: -1 not read yet, 0 off, 1 (default) trimmed bond rows for
 * the hop 3 ghost atoms (see k_build_bond_cand), 2 compare mode: every step is computed
 * with trimmed rows and then with full rows and the same charges, the forces before
 * the collection and the energies of the two passes are compared, the full pass is used;
 * 3 baseline of the compare mode: full rows in both passes, which shows how much two
 * computations of the same step differ by the order of the atomic additions alone */
static int gpu_ghost_trim = -1;
/* compare mode: 0 = the pass with trimmed rows comes next, 1 = the pass with full rows */
static int ghost_trim_pass = 0;
/* compare mode: ends of the full candidate rows */
static int *d_bond_cand_end_full = NULL;
static size_t bond_cand_end_full_size = 0;
/* compare mode: forces and energies of the trimmed pass, statistics */
static rvec *d_trim_f = NULL;
static size_t trim_f_size = 0;
static real trim_en[E_N];
static long trim_cmp_steps = 0, trim_cmp_ndiff[5] = { 0, 0, 0, 0, 0 }, trim_cmp_natom[5] = { 0, 0, 0, 0, 0 };
static long trim_cmp_en_steps = 0, trim_cmp_nviol = 0;
static double trim_cmp_max[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 }, trim_cmp_fmax[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
static double trim_cmp_en_max = 0.0;
rvec *d_bond_xref = NULL;
/* NPT: box lengths at which the bond candidates were collected (3 reals, device) */
real *d_bond_box = NULL;
/* step 47: squared half skin of the bond candidates and the result of the host side
 * displacement check of this step (-1: not checked) */
real gpu_bond_cand_thr2 = -1.0;
int gpu_bond_cand_host_flag = -1;
/* step 51: counts the bond candidate rebuilds; skin of the bond candidates when the
 * host decides the rebuilds (else negative). Read by the nonbonded pair list. */
int gpu_bond_cand_gen = 0;
real gpu_bond_cand_tight_skin = -1.0;
/* step 52: far neighbors within the cutoff plus the bond candidate skin, as atom
 * indices in far neighbor list order, for the charge matrix build */
static int *d_cm_tight = NULL, *d_cm_tight_end = NULL;
static size_t cm_tight_size = 0, cm_tight_end_size = 0;
static int cm_tight_gen_seen = -1;
static int const *cm_tight_first = NULL;
int const *gpu_cm_first = NULL;
static size_t bond_xref_size = 0;
static int *d_bond_cand_flag = NULL;
static real bond_cand_skin = -1.0;
/* largest bonding distance for each pair of atom types */
static real *d_bond_rmax = NULL;
/* hydrogen bond candidates (see k_build_hbond_cand), control keyword hbond_cand */
static int *d_hbond_cand = NULL, *d_hbond_cand_end = NULL;
static size_t hbond_cand_size = 0, hbond_cand_end_size = 0;
/* memfix: candidate rows are the far rows scaled down by 2^shift; a row that
 * overflows sets d_cand_over[0] (bonds) or [1] (hydrogen bonds), and the step is
 * retried with the candidates collected again in rows twice as large */
static int bond_cand_shift = 3, hbond_cand_shift = 1;
static int bond_cand_force = FALSE, hbond_cand_force = FALSE;
static int *d_cand_over = NULL;

static void Memfix_Init_Over( void )
{
    char const *e;

    if ( d_cand_over == NULL ) {
        if ( (e = getenv( "MEMFIX_BOND_SHIFT" )) != NULL ) {
            bond_cand_shift = atoi( e );
        }
        if ( (e = getenv( "MEMFIX_HBOND_SHIFT" )) != NULL ) {
            hbond_cand_shift = atoi( e );
        }
        sCudaMalloc( (void **) &d_cand_over, sizeof(int) * 2, __FILE__, __LINE__ );
        cudaMemset( d_cand_over, 0, sizeof(int) * 2 );
        cudaCheckError( );
    }
}


/* control keyword dist_otf: the kernels compute pair distances from the positions,
 * so the pass that refreshes the distances stored in the far neighbor list
 * is skipped; needs the bond candidates and the nonbonded half list */
static int Dist_On_The_Fly( control_params const * const control )
{
    return (control->bond_cand > 0 && control->vdw_cand > 0 && control->dist_otf > 0)
        ? TRUE : FALSE;
}


/* step 67: lets the far neighbor list build skip the dvec writes */
extern "C" int GPU_Dist_OTF_Active( control_params const * const control )
{
    return Dist_On_The_Fly( control );
}


/* pinned host copies of the reallocation flags of GPU_Init_Forces
 * (charge matrix, bonds, hydrogen bonds) */
static int *realloc_flags_pinned = NULL;

int GPU_Init_Forces( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        reax_list ** const lists, output_controls * const out_control ) 
{
    int renbr, blocks, ret;
    static int dist_done = FALSE, cm_done = FALSE, bonds_done = FALSE, hbonds_done = FALSE;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;
#endif

    renbr = IS_RENBR_STEP( control, data );

    /* step 152: trimmed ghost work in this force computation (compare mode: in the
     * first of the two passes) */
    Ghost_Trim_Dev_Init( );
    gpu_ghost_trim_now = (GPU_Ghost_Trim_Mode( control ) == 1
            || (GPU_Ghost_Trim_Mode( control ) == 2 && ghost_trim_pass == 0)) ? 1 : 0;

    /* reset reallocation flags on device */
    if ( cm_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_CM], FALSE, sizeof(int), 
                control->gpu_streams[5], __FILE__, __LINE__ );
    }
    if ( bonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_BONDS], FALSE, sizeof(int), 
                control->gpu_streams[1], __FILE__, __LINE__ );
    }
    if ( hbonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_HBONDS], FALSE, sizeof(int), 
                control->gpu_streams[2], __FILE__, __LINE__ );
    }

    /* step 50: position, type and id of all atoms in compact records, packed once
     * per call; the bond, hydrogen bond and charge matrix streams wait for it */
    if ( pack_ev_ok == FALSE ) {
        cudaEventCreateWithFlags( &pack_ev, cudaEventDisableTiming );
        pack_ev_ok = TRUE;
    }

    sCudaCheckMalloc( (void **) &d_vdw_pack, &vdw_pack_size,
            sizeof(vdw_atom) * system->total_cap, __FILE__, __LINE__ );

    k_cm_pack_atoms <<< (system->N + control->gpu_block_size - 1) / control->gpu_block_size,
                    control->gpu_block_size, 0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, d_vdw_pack, system->N );
    cudaCheckError( );
    cudaEventRecord( pack_ev, control->gpu_streams[0] );
    ++gpu_vdw_pack_gen;

    if ( renbr == FALSE && dist_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_DIST_START], control->gpu_streams[0] );
#endif

//        k_init_dist <<< control->blocks_N, control->gpu_block_size,
//                    0, control->gpu_streams[0] >>>
//            ( system->d_my_atoms, *(lists[FAR_NBRS]), system->N );

        /* the timing and stream events are still recorded when the pass is skipped */
        if ( Dist_On_The_Fly( control ) == FALSE ) {
            k_init_dist_opt <<< control->blocks_warp_N, control->gpu_block_size,
                            0, control->gpu_streams[0] >>>
                ( system->d_my_atoms, *(lists[FAR_NBRS]), system->N );
            cudaCheckError( );
        }

        cudaEventRecord( control->gpu_stream_events[SE_INIT_DIST_DONE], control->gpu_streams[0] );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_DIST_STOP], control->gpu_streams[0] );
#endif

        dist_done = TRUE;
    }

    if ( bonds_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_START], control->gpu_streams[1] );
#endif

        blocks = system->total_cap / control->gpu_block_size
            + ((system->total_cap % control->gpu_block_size == 0 ) ? 0 : 1);

        GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                control->gpu_streams[1] );

        GPU_Reset_Workspace( system, control, workspace, control->gpu_streams[1] );

        if ( renbr == FALSE ) {
            cudaStreamWaitEvent( control->gpu_streams[1], control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );
        }

//        k_init_bonds <<< control->blocks_N, control->gpu_block_size, 0, control->gpu_streams[1] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp,
//              system->reax_param.d_tbp, workspace->d_workspace->total_bond_order,
//              workspace->d_workspace->dDeltap_self, MIN( control->nonb_cut, control->bond_cut ),
//              control->bond_cut, control->bo_cut, control->reaxff_smooth, *(lists[FAR_NBRS]), *(lists[BONDS]),
//              system->n, system->N, system->reax_param.num_atom_types,
//              system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS] );
//        cudaCheckError( );

        if ( control->bond_cand > 0 ) {
            if ( bond_cand_skin < 0.0 ) {
                /* skin of the bond candidates: the Verlet buffer, or a smaller
                 * value in Angstroms (control keyword bond_cand_skin) */
                const real skin_in = control->bond_cand_skin;
                bond_cand_skin = control->vlist_cut - control->nonb_cut;
                if ( skin_in > 0.0 && skin_in < bond_cand_skin ) {
                    bond_cand_skin = skin_in;
                }
                sCudaMalloc( (void **) &d_bond_cand_flag, sizeof(int), __FILE__, __LINE__ );
                if ( control->ensemble == sNPT || control->ensemble == iNPT ) {
                    sCudaMalloc( (void **) &d_bond_box, sizeof(real) * 3, __FILE__, __LINE__ );
                }

                if ( d_bond_rmax == NULL ) {
                    /* largest distance at which the uncorrected bond order of a pair
                     * of atom types reaches bo_cut: no bond forms beyond it, so such
                     * pairs need not be bond candidates */
                    const int nt = system->reax_param.num_atom_types;
                    real * const h_rmax = (real *) malloc( sizeof(real) * nt * nt );

                    for ( int ti = 0; ti < nt; ++ti ) {
                        for ( int tj = 0; tj < nt; ++tj ) {
                            const int ix = index_tbp( ti, tj, nt );
                            single_body_parameters const * const si = &system->reax_param.sbp[ti];
                            single_body_parameters const * const sj = &system->reax_param.sbp[tj];
                            two_body_parameters const * const tw = &system->reax_param.tbp[ix];
                            real rm = 0.0;

                            for ( real r = control->bond_cut + 0.01; r > 0.0; r -= 0.001 ) {
                                real bo = 0.0;
                                if ( si->r_s > 0.0 && sj->r_s > 0.0 ) {
                                    bo += (1.0 + control->bo_cut) * exp( tw->p_bo1 * pow( r / tw->r_s, tw->p_bo2 ) );
                                }
                                if ( si->r_pi > 0.0 && sj->r_pi > 0.0 ) {
                                    bo += exp( tw->p_bo3 * pow( r / tw->r_p, tw->p_bo4 ) );
                                }
                                if ( si->r_pi_pi > 0.0 && sj->r_pi_pi > 0.0 ) {
                                    bo += exp( tw->p_bo5 * pow( r / tw->r_pp, tw->p_bo6 ) );
                                }
                                if ( bo >= control->bo_cut ) {
                                    rm = r + 0.01;
                                    break;
                                }
                            }

                            h_rmax[ix] = rm;
                        }
                    }

                    sCudaMalloc( (void **) &d_bond_rmax, sizeof(real) * nt * nt, __FILE__, __LINE__ );
                    cudaMemcpy( d_bond_rmax, h_rmax, sizeof(real) * nt * nt, cudaMemcpyHostToDevice );
                    cudaCheckError( );
                    free( h_rmax );
                }
                if ( d_bond_ln == NULL ) {
                    const int nt = system->reax_param.num_atom_types;
                    real * const h_ln = (real *) malloc( sizeof(real) * 3 * nt * nt );

                    for ( int ti = 0; ti < nt; ++ti ) {
                        for ( int tj = 0; tj < nt; ++tj ) {
                            const int ix = index_tbp( ti, tj, nt );
                            two_body_parameters const * const tw = &system->reax_param.tbp[ix];

                            h_ln[3 * ix] = (tw->r_s > 0.0) ? log( tw->r_s ) : 0.0;
                            h_ln[3 * ix + 1] = (tw->r_p > 0.0) ? log( tw->r_p ) : 0.0;
                            h_ln[3 * ix + 2] = (tw->r_pp > 0.0) ? log( tw->r_pp ) : 0.0;
                        }
                    }

                    sCudaMalloc( (void **) &d_bond_ln, sizeof(real) * 3 * nt * nt, __FILE__, __LINE__ );
                    cudaMemcpy( d_bond_ln, h_ln, sizeof(real) * 3 * nt * nt, cudaMemcpyHostToDevice );
                    cudaCheckError( );
                    free( h_ln );
                }
                if ( bond_cand_skin < control->vlist_cut - control->nonb_cut ) {
                    gpu_bond_cand_thr2 = 0.25 * bond_cand_skin * bond_cand_skin;
                }
            }

            int bond_build = TRUE;

            Memfix_Init_Over( );

            if ( renbr == TRUE || bond_cand_force == TRUE ) {
                if ( bond_cand_force == TRUE ) {
                    gpu_bond_cand_host_flag = -1;
                }
                bond_cand_force = FALSE;
                sCudaCheckMalloc( (void **) &d_bond_cand, &bond_cand_size,
                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> bond_cand_shift) + 1), __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_bond_cand_j, &bond_cand_j_size,
                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> bond_cand_shift) + 1), __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_bond_cand_end, &bond_cand_end_size,
                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_bond_xref, &bond_xref_size,
                        sizeof(rvec) * system->total_cap, __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_bond_hop, &bond_hop_size,
                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );
                sCudaMemsetAsync( d_bond_hop, 0, sizeof(int) * system->total_cap,
                        control->gpu_streams[1], __FILE__, __LINE__ );
                if ( gpu_ghost_trim >= 2 ) {
                    sCudaCheckMalloc( (void **) &d_bond_cand_end_full, &bond_cand_end_full_size,
                            sizeof(int) * system->total_cap, __FILE__, __LINE__ );
                }

                /* new neighbor list: always collect the candidates again */
                sCudaMemsetAsync( d_bond_cand_flag, 1, sizeof(int),
                        control->gpu_streams[1], __FILE__, __LINE__ );
            } else if ( gpu_bond_cand_host_flag >= 0
                        || !(bond_cand_skin < control->vlist_cut - control->nonb_cut) ) {
                /* step 47: the host already knows whether an atom has moved half the
                 * bond skin (GPU_Displacement_Exceeded); without a rebuild none of
                 * the candidate kernels is launched */
                bond_build = (gpu_bond_cand_host_flag == 1) ? TRUE : FALSE;
                gpu_bond_cand_host_flag = -1;
                sCudaMemsetAsync( d_bond_cand_flag, (bond_build == TRUE) ? 1 : 0, sizeof(int),
                        control->gpu_streams[1], __FILE__, __LINE__ );
            } else {
                sCudaMemsetAsync( d_bond_cand_flag, 0, sizeof(int),
                        control->gpu_streams[1], __FILE__, __LINE__ );

                if ( bond_cand_skin < control->vlist_cut - control->nonb_cut ) {
                    /* collect again once an atom has moved half the bond skin */
                    k_bond_cand_check <<< control->blocks_n, control->gpu_block_size,
                                      0, control->gpu_streams[1] >>>
                        ( system->d_my_atoms, d_bond_xref, system->n,
                          0.25 * bond_cand_skin * bond_cand_skin, d_bond_cand_flag,
                          d_bond_box, bond_cand_skin, system->big_box.box_norms[0],
                          system->big_box.box_norms[1], system->big_box.box_norms[2] );
                    cudaCheckError( );
                }
            }

            gpu_bond_hop_dev = d_bond_hop;

            /* a new stamp per call, so that old hop marks never match */
            bond_hop_stamp = (bond_hop_stamp > 2000000000) ? 8 : bond_hop_stamp + 8;

            gpu_bond_cand_tight_skin = (bond_cand_skin < control->vlist_cut - control->nonb_cut)
                ? bond_cand_skin : -1.0;

            if ( bond_build == TRUE ) {
            ++gpu_bond_cand_gen;
            /* native atoms, then the ghost atoms one, two and three bonds away */
            for ( int pass = 1; pass < 5; ++pass ) {
                k_build_bond_cand <<< control->blocks_warp_N, control->gpu_block_size,
                                  0, control->gpu_streams[1] >>>
                    ( system->d_my_atoms, *(lists[FAR_NBRS]), MIN( control->nonb_cut, control->bond_cut ) + bond_cand_skin,
                      d_bond_cand, d_bond_cand_end, system->N, d_bond_cand_flag,
                      d_bond_rmax, bond_cand_skin, system->reax_param.num_atom_types,
                      system->n, d_bond_hop, bond_hop_stamp, pass, d_bond_cand_j,
                      bond_cand_shift, d_cand_over, MIN( MAX( gpu_ghost_trim, 0 ), 2 ), d_bond_cand_end_full,
                      gpu_bond_stamp_dev, (gpu_ghost_trim >= 2) ? gpu_far_gg_end : NULL, gpu_trim_gg_viol );
                cudaCheckError( );
            }

            k_bond_cand_save <<< control->blocks_n, control->gpu_block_size,
                             0, control->gpu_streams[1] >>>
                ( system->d_my_atoms, d_bond_xref, system->n, d_bond_cand_flag,
                  d_bond_box, system->big_box.box_norms[0],
                  system->big_box.box_norms[1], system->big_box.box_norms[2] );
            cudaCheckError( );
            }

            cudaStreamWaitEvent( control->gpu_streams[1], pack_ev, 0 );

            k_init_bonds_cand_pack <<< LW_BLOCKS( system->N, LW_BONDS_CAND, control->gpu_block_size ), control->gpu_block_size,
                         (sizeof(cub::WarpScan<int>::TempStorage)
                          + sizeof(cub::WarpReduce<double>::TempStorage)) * (control->gpu_block_size / WARP_SIZE),
                         control->gpu_streams[1] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp,
                  system->reax_param.d_tbp, workspace->d_workspace->total_bond_order,
                  workspace->d_workspace->dDeltap_self, MIN( control->nonb_cut, control->bond_cut ),
                  control->bond_cut, control->bo_cut, control->reaxff_smooth, *(lists[FAR_NBRS]), *(lists[BONDS]),
                  system->n, system->N, system->reax_param.num_atom_types,
                  system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS],
                  d_bond_cand,
                  /* compare mode, pass with full rows: the full ends of the same candidates */
                  (gpu_ghost_trim == 3 || (gpu_ghost_trim == 2 && ghost_trim_pass == 1))
                  ? d_bond_cand_end_full : d_bond_cand_end,
                  d_vdw_pack, d_bond_cand_j,
                  d_bond_ln, bond_cand_shift );
            cudaCheckError( );
        } else {
            k_init_bonds_opt <<< control->blocks_warp_N, control->gpu_block_size,
                         (sizeof(cub::WarpScan<int>::TempStorage)
                          + sizeof(cub::WarpReduce<double>::TempStorage)) * (control->gpu_block_size / WARP_SIZE),
                         control->gpu_streams[1] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp,
                  system->reax_param.d_tbp, workspace->d_workspace->total_bond_order,
                  workspace->d_workspace->dDeltap_self, MIN( control->nonb_cut, control->bond_cut ),
                  control->bond_cut, control->bo_cut, control->reaxff_smooth, *(lists[FAR_NBRS]), *(lists[BONDS]),
                  system->n, system->N, system->reax_param.num_atom_types,
                  system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS] );
            cudaCheckError( );
        }

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_STOP], control->gpu_streams[1] );
#endif
    }

    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_START], control->gpu_streams[2] );
#endif

        GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                control->gpu_block_size, control->gpu_streams[2] );

        if ( renbr == FALSE ) {
            cudaStreamWaitEvent( control->gpu_streams[2], control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );
        }

//        k_init_hbonds <<< control->blocks_N, control->gpu_block_size, 0, control->gpu_streams[2] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp,
//              MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),
//              system->n, system->N, system->reax_param.num_atom_types,
//              system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS] );
//        cudaCheckError( );

        if ( control->hbond_cand > 0 ) {
            Memfix_Init_Over( );

            if ( renbr == TRUE || d_hbond_cand == NULL || hbond_cand_force == TRUE ) {
                hbond_cand_force = FALSE;
                /* new neighbor list: collect the hydrogen bond candidates again */
                sCudaCheckMalloc( (void **) &d_hbond_cand, &hbond_cand_size,
                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> hbond_cand_shift) + 1), __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_hbond_cand_j, &hbond_cand_j_size,
                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> hbond_cand_shift) + 1), __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &d_hbond_cand_end, &hbond_cand_end_size,
                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );

                k_build_hbond_cand <<< control->blocks_warp_N, control->gpu_block_size,
                                   0, control->gpu_streams[2] >>>
                    ( system->d_my_atoms, system->reax_param.d_sbp,
                      MIN( control->nonb_cut, control->hbond_cut ) + (control->vlist_cut - control->nonb_cut),
                      *(lists[FAR_NBRS]), system->n, system->N, d_hbond_cand, d_hbond_cand_end,
                      d_hbond_cand_j, hbond_cand_shift, d_cand_over + 1,
                      (GPU_Ghost_Trim_Mode( control ) == 1) ? 1 : 0 );
                cudaCheckError( );
            }

            cudaStreamWaitEvent( control->gpu_streams[2], pack_ev, 0 );

            k_init_hbonds_cand_pack <<< control->blocks_warp_N, control->gpu_block_size,
                              sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                              control->gpu_streams[2] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp,
                  MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),
                  system->n, system->N, system->reax_param.num_atom_types,
                  system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS],
                  d_hbond_cand, d_hbond_cand_end, d_vdw_pack, d_hbond_cand_j, hbond_cand_shift,
                  gpu_ghost_trim_now );
            cudaCheckError( );
        } else {
            k_init_hbonds_opt <<< control->blocks_warp_N, control->gpu_block_size,
                              sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                              control->gpu_streams[2] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp,
                  MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),
                  system->n, system->N, system->reax_param.num_atom_types,
                  system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS],
                  gpu_ghost_trim_now );
            cudaCheckError( );
        }

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_STOP], control->gpu_streams[2] );
#endif
    }

    /* The charge matrix kernel is launched after the bond and hydrogen bond list kernels:
     * the kernels fill the GPU and run in launch order, and the bonded chain that follows
     * the bond list is the longest of the step. */
    if ( cm_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_CM_START], control->gpu_streams[5] );
#endif

        blocks = workspace->d_workspace->H.n_max / control->gpu_block_size
            + (workspace->d_workspace->H.n_max % control->gpu_block_size == 0 ? 0 : 1);

        /* update num. rows in matrix for this GPU */
        workspace->d_workspace->H.n = system->n;

        ++gpu_cm_vals_gen;
        GPU_Init_Sparse_Matrix_Indices( system, &workspace->d_workspace->H,
                control->gpu_block_size, control->gpu_streams[5] );

        if ( renbr == FALSE ) {
            cudaStreamWaitEvent( control->gpu_streams[5], control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );
        }

        if ( workspace->d_workspace->H.format == SYM_HALF_MATRIX && control->tabulate <= 0 ) {
            k_init_cm_qeq_half_fs <<< blocks, control->gpu_block_size,
                                  0, control->gpu_streams[5] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp,
                  workspace->d_workspace->H, workspace->d_workspace->tap_coef,
                  control->nonb_cut, *(lists[FAR_NBRS]),
                  system->reax_param.num_atom_types, system->d_max_cm_entries,
                  &workspace->d_workspace->realloc[RE_CM], workspace->d_workspace->H.n_max );
        } else if ( workspace->d_workspace->H.format == SYM_HALF_MATRIX && control->tabulate > 0 ) {
            k_init_cm_qeq_half_fs_tab <<< blocks, control->gpu_block_size,
                                      0, control->gpu_streams[5] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp,
                  workspace->d_workspace->H, control->nonb_cut, *(lists[FAR_NBRS]),
                  workspace->d_workspace->LR, system->reax_param.num_atom_types,
                  system->d_max_cm_entries, &workspace->d_workspace->realloc[RE_CM],
                  workspace->d_workspace->H.n_max );
        } else if ( workspace->d_workspace->H.format == SYM_FULL_MATRIX && control->tabulate <= 0 ) {
//            k_init_cm_qeq_full_fs <<< blocks, control->gpu_block_size, 0, control->gpu_streams[5] >>>
//                ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp,
//                  workspace->d_workspace->H, workspace->d_workspace->tap_coef, control->nonb_cut,
//                  *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
//                  system->d_max_cm_entries, &workspace->d_workspace->realloc[RE_CM],
//                  workspace->d_workspace->H.n_max );

            blocks = workspace->d_workspace->H.n_max * WARP_SIZE / control->gpu_block_size
                + (workspace->d_workspace->H.n_max * WARP_SIZE % control->gpu_block_size == 0 ? 0 : 1);

            /* charge matrix from the compact atom records (step 49); pairs within the
             * cutoff plus the bond candidate skin when that is smaller than the
             * Verlet buffer (step 52) */
            cudaStreamWaitEvent( control->gpu_streams[5], pack_ev, 0 );

            gpu_cm_first = GPU_ACKS2_Row_Order( system, control );

            if ( gpu_bond_cand_tight_skin > 0.0 || gpu_cm_first != NULL ) {
                if ( renbr == TRUE || d_cm_tight == NULL
                        || cm_tight_gen_seen != gpu_bond_cand_gen
                        || cm_tight_first != gpu_cm_first ) {
                    const real tight_skin = gpu_bond_cand_tight_skin
                        * ((renbr == TRUE || cm_tight_gen_seen != gpu_bond_cand_gen) ? 1.0 : 2.0);

                    sCudaCheckMalloc( (void **) &d_cm_tight, &cm_tight_size,
                            sizeof(int) * Far_Local_Cap( lists[FAR_NBRS] ), __FILE__, __LINE__ );
                    sCudaCheckMalloc( (void **) &d_cm_tight_end, &cm_tight_end_size,
                            sizeof(int) * system->total_cap, __FILE__, __LINE__ );

                    k_build_cm_tight <<< blocks, control->gpu_block_size,
                                     0, control->gpu_streams[5] >>>
                        ( d_vdw_pack, *(lists[FAR_NBRS]), system->n,
                          d_cm_tight, d_cm_tight_end,
                          SQR( (gpu_bond_cand_tight_skin > 0.0)
                              ? control->nonb_cut + tight_skin
                              : 2.0 * control->vlist_cut ), gpu_cm_first );
                    cudaCheckError( );
                    cm_tight_gen_seen = gpu_bond_cand_gen;
                    cm_tight_first = gpu_cm_first;
                }

                k_init_cm_qeq_full_fs_tight <<< blocks, control->gpu_block_size,
                                          sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                          control->gpu_streams[5] >>>
                    ( d_vdw_pack, system->reax_param.d_sbp, system->reax_param.d_tbp,
                      workspace->d_workspace->H, workspace->d_workspace->tap_coef, control->nonb_cut,
                      *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
                      system->d_max_cm_entries, &workspace->d_workspace->realloc[RE_CM],
                      workspace->d_workspace->H.n_max,
                      (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src : gpu_cm_first,
                      d_cm_tight, d_cm_tight_end );
            } else {
                cm_tight_gen_seen = -1;
                k_init_cm_qeq_full_fs_pack <<< blocks, control->gpu_block_size,
                                          sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                                          control->gpu_streams[5] >>>
                    ( d_vdw_pack, system->reax_param.d_sbp, system->reax_param.d_tbp,
                      workspace->d_workspace->H, workspace->d_workspace->tap_coef, control->nonb_cut,
                      *(lists[FAR_NBRS]), system->reax_param.num_atom_types,
                      system->d_max_cm_entries, &workspace->d_workspace->realloc[RE_CM],
                      workspace->d_workspace->H.n_max,
                      (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src : NULL );
            }
        } else if ( workspace->d_workspace->H.format == SYM_FULL_MATRIX && control->tabulate > 0 ) {
            k_init_cm_qeq_full_fs_tab <<< blocks, control->gpu_block_size, 0,
                                      control->gpu_streams[5] >>>
                ( system->d_my_atoms, system->reax_param.d_sbp, workspace->d_workspace->H,
                  control->nonb_cut, *(lists[FAR_NBRS]), workspace->d_workspace->LR,
                  system->reax_param.num_atom_types, system->d_max_cm_entries,
                  &workspace->d_workspace->realloc[RE_CM], workspace->d_workspace->H.n_max );
        }
        cudaCheckError( );

        /* step 46: (re)build the FSAI preconditioner of the QEq solver after each
         * neighbor rebuild (the atoms are reordered there), and every fsai_every
         * steps if that is positive (control keywords qeq_fsai, fsai_rcut, fsai_k,
         * fsai_every) */
        gpu_fsai_on = (control->qeq_fsai > 0 && control->charge_method == QEQ_CM) ? 1 : 0;
        gpu_fsai_K = (control->fsai_k < 2) ? 2
            : ((control->fsai_k > FSAI_KMAX) ? FSAI_KMAX : control->fsai_k);
        if ( gpu_fsai_on == 1 && workspace->d_workspace->H.format == SYM_FULL_MATRIX
                && control->tabulate <= 0 ) {
            ++fsai_age;
            if ( renbr == TRUE || gpu_fsai_n != system->n
                    || (gpu_fsai_xr == 2 && gpu_fsai_rows != system->N)
                    || (control->fsai_every > 0 && fsai_age >= control->fsai_every) ) {
                gpu_fsai_xr = GPU_Fsai_Cross_Rank( control );
                /* mgpu step 151: with gpu_fsai_xr == 2 also the rows of the ghost atoms */
                const int fsai_rows = (gpu_fsai_xr == 2) ? system->N : system->n;
                /* diagnostic, off by default: PUREMD_FSAI_ORDER=1 orders the pattern of a
                 * single rank by the original atom ids, as it is ordered with several
                 * ranks. The factor depends on the order of the atoms, so only then a run
                 * on one rank and a run on several ranks have the same preconditioner.
                 * PUREMD_FSAI_ORDER=2 (experiment, any number of ranks): by the cell of the
                 * atom in a grid over the whole box (cells of about vlist_cut / 2, as the
                 * local order of a single rank, in the order x, y, z), then by id.
                 * Positions of periodic images are folded back, which is exact except
                 * within rounding of a cell face. */
                static real fsai_order_cell = -1.0;
                static int fsai_id_order = -1;
                fsai_cells fc;
                if ( fsai_id_order < 0 ) {
                    char const * const eo = getenv( "PUREMD_FSAI_ORDER" );
                    fsai_id_order = (eo != NULL) ? atoi( eo ) : 0;
                    if ( fsai_id_order < 0 || fsai_id_order > 2
                            || (fsai_id_order == 1 && control->nprocs > 1) ) {
                        fsai_id_order = 0;
                    }
                    fsai_order_cell = control->vlist_cut / 2.0;
                    if ( fsai_id_order == 1 && system->my_rank == MASTER_NODE ) {
                        fprintf( stderr, "[INFO] FSAI pattern ordered by the original atom ids (PUREMD_FSAI_ORDER=1)\n" );
                    } else if ( fsai_id_order == 2 && system->my_rank == MASTER_NODE ) {
                        fprintf( stderr, "[INFO] FSAI pattern ordered by cells of the whole box (%.3f A, in the order x, y, z), then atom ids (PUREMD_FSAI_ORDER=2)\n",
                                fsai_order_cell );
                    }
                }
                for ( int d = 0; d < 3; ++d ) {
                    fc.n[d] = (int) (system->big_box.box_norms[d] / fsai_order_cell);
                    if ( fc.n[d] < 1 ) {
                        fc.n[d] = 1;
                    }
                    if ( fc.n[d] > (1 << 20) ) {
                        fc.n[d] = 1 << 20;
                    }
                    fc.min[d] = system->big_box.min[d];
                    fc.inv[d] = fc.n[d] / system->big_box.box_norms[d];
                }

                sCudaCheckMalloc( (void **) &gpu_fsai_col, &fsai_col_size,
                        sizeof(int) * (size_t) FSAI_KMAX * fsai_rows, __FILE__, __LINE__ );
                sCudaCheckMalloc( (void **) &gpu_fsai_val, &fsai_val_size,
                        sizeof(real) * (size_t) FSAI_KMAX * fsai_rows, __FILE__, __LINE__ );

                k_fsai_build_warp <<< (fsai_rows + FSAI_WPB - 1) / FSAI_WPB,
                                  WARP_SIZE * FSAI_WPB, 0, control->gpu_streams[5] >>>
                    ( system->d_my_atoms, system->reax_param.d_sbp, system->reax_param.d_tbp,
                      workspace->d_workspace->tap_coef, *(lists[FAR_NBRS]),
                      system->reax_param.num_atom_types,
                      (gpu_ghost_src_ok == TRUE) ? gpu_ghost_src
                      : ((gpu_fsai_xr != FALSE) ? NULL
                      : ((gpu_fsai_src_ok == TRUE) ? gpu_fsai_src : NULL)),
                      control->fsai_rcut, control->nonb_cut, gpu_fsai_K, gpu_fsai_col, gpu_fsai_val,
                      fsai_rows,
                      (fsai_id_order >= 2 && (control->nprocs == 1 || gpu_fsai_xr != FALSE)) ? 2
                      : ((gpu_fsai_xr != FALSE || fsai_id_order == 1) ? 1 : 0),
                      (gpu_fsai_xr == 2) ? system->n : 0, system->my_box,
                      control->fsai_rcut + (control->vlist_cut - control->nonb_cut), fc,
                      (GPU_Ghost_Trim_Mode( control ) >= 2) ? gpu_far_gg_end : NULL, gpu_trim_gg_viol );
                cudaCheckError( );

                /* transposed copy for the product with G^T (gpu_spar_lin_alg.cu): a row
                 * for every column of G, ghost atoms included, when their part of p goes
                 * to the owners (Coll); rows of the native atoms only otherwise */
                GPU_Fsai_Transpose( fsai_rows, (gpu_fsai_xr == TRUE) ? system->N : system->n,
                        gpu_fsai_K, control->gpu_block_size, control->gpu_streams[5] );

                gpu_fsai_n = system->n;
                gpu_fsai_rows = fsai_rows;
                fsai_age = 0;
            }
        }

        /* version 3.7: the X block of ACKS2 on the same stream */
        if ( control->charge_method == ACKS2_CM ) {
            GPU_ACKS2_Build_X( system, control, lists[FAR_NBRS], control->gpu_streams[5] );
        }

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_CM_STOP], control->gpu_streams[5] );
#endif
    }

    /* check reallocation flags on device: the flags are copied to pinned host
     * memory, so that the copies do not block, and only their streams are waited for */
    if ( realloc_flags_pinned == NULL ) {
        cudaHostAlloc( (void **) &realloc_flags_pinned, sizeof(int) * 5, cudaHostAllocPortable );
        cudaCheckError( );
    }

    if ( cm_done == FALSE ) {
        sCudaMemcpyAsync( &realloc_flags_pinned[0],
                &workspace->d_workspace->realloc[RE_CM], sizeof(int),
                cudaMemcpyDeviceToHost, control->gpu_streams[5], __FILE__, __LINE__ );
    } else {
        realloc_flags_pinned[0] = FALSE;
    }
    if ( bonds_done == FALSE ) {
        sCudaMemcpyAsync( &realloc_flags_pinned[1],
                &workspace->d_workspace->realloc[RE_BONDS], sizeof(int),
                cudaMemcpyDeviceToHost, control->gpu_streams[1], __FILE__, __LINE__ );
    } else {
        realloc_flags_pinned[1] = FALSE;
    }
    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE ) {
        sCudaMemcpyAsync( &realloc_flags_pinned[2],
                &workspace->d_workspace->realloc[RE_HBONDS], sizeof(int),
                cudaMemcpyDeviceToHost, control->gpu_streams[2], __FILE__, __LINE__ );
    } else {
        realloc_flags_pinned[2] = FALSE;
    }

    realloc_flags_pinned[3] = FALSE;
    realloc_flags_pinned[4] = FALSE;
    if ( d_cand_over != NULL ) {
        if ( bonds_done == FALSE && control->bond_cand > 0 ) {
            sCudaMemcpyAsync( &realloc_flags_pinned[3], &d_cand_over[0], sizeof(int),
                    cudaMemcpyDeviceToHost, control->gpu_streams[1], __FILE__, __LINE__ );
        }
        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE
                && control->hbond_cand > 0 ) {
            sCudaMemcpyAsync( &realloc_flags_pinned[4], &d_cand_over[1], sizeof(int),
                    cudaMemcpyDeviceToHost, control->gpu_streams[2], __FILE__, __LINE__ );
        }
    }

    cudaStreamSynchronize( control->gpu_streams[5] );
    cudaStreamSynchronize( control->gpu_streams[1] );
    cudaStreamSynchronize( control->gpu_streams[2] );

    /* ACKS2: rows of the X block that did not fit are built again */
    if ( control->charge_method == ACKS2_CM && cm_done == FALSE ) {
        GPU_ACKS2_Check_X( system, control, control->gpu_streams[5] );
    }

    workspace->realloc[RE_CM] = realloc_flags_pinned[0];
    workspace->realloc[RE_BONDS] = realloc_flags_pinned[1];
    workspace->realloc[RE_HBONDS] = realloc_flags_pinned[2];

    ret = (workspace->realloc[RE_CM] == FALSE
            && workspace->realloc[RE_BONDS] == FALSE
            && workspace->realloc[RE_HBONDS] == FALSE ? SUCCESS : FAILURE);

    /* memfix: a candidate row overflowed: collect the candidates again in rows
     * twice as large and retry the step */
    if ( realloc_flags_pinned[3] != FALSE ) {
        ret = FAILURE;
        if ( bond_cand_shift > 0 ) {
            --bond_cand_shift;
        }
        bond_cand_force = TRUE;
        sCudaMemsetAsync( &d_cand_over[0], 0, sizeof(int),
                control->gpu_streams[1], __FILE__, __LINE__ );
        fprintf( stderr, "[INFO] memfix: bond candidate row overflow at step %d, shift now %d\n",
                data->step, bond_cand_shift );
    }
    if ( realloc_flags_pinned[4] != FALSE ) {
        ret = FAILURE;
        if ( hbond_cand_shift > 0 ) {
            --hbond_cand_shift;
        }
        hbond_cand_force = TRUE;
        sCudaMemsetAsync( &d_cand_over[1], 0, sizeof(int),
                control->gpu_streams[2], __FILE__, __LINE__ );
        fprintf( stderr, "[INFO] memfix: hydrogen bond candidate row overflow at step %d, shift now %d\n",
                data->step, hbond_cand_shift );
    }

    if ( workspace->realloc[RE_CM] == FALSE ) {
        cm_done = TRUE;
    }
#if defined(LOG_PERFORMANCE)
    else {
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_CM_START],
                control->gpu_time_events[TE_INIT_CM_STOP] ); 
        data->timing.init_cm += (real) (time_elapsed / 1000.0);
    }
#endif
    if ( workspace->realloc[RE_BONDS] == FALSE && realloc_flags_pinned[3] == FALSE ) {
        bonds_done = TRUE;
    }
#if defined(LOG_PERFORMANCE)
    else {
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);
    }
#endif
    if ( workspace->realloc[RE_HBONDS] == FALSE && realloc_flags_pinned[4] == FALSE ) {
        hbonds_done = TRUE;
    }
#if defined(LOG_PERFORMANCE)
    else if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
                control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
        data->timing.init_hbond += (real) (time_elapsed / 1000.0);
    }
#endif

    if ( ret == SUCCESS ) {
#if defined(LOG_PERFORMANCE)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);

        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_START], control->gpu_streams[1] );
#endif

//        k_update_sym_dbond_indices <<< control->blocks_N, control->gpu_block_size,
//                                   0, control->gpu_streams[1] >>> 
//            ( *(lists[BONDS]), system->N );
        k_update_sym_dbond_indices_opt <<< control->blocks_warp_N, control->gpu_block_size,
                                       0, control->gpu_streams[1] >>>
            ( *(lists[BONDS]), system->N );
        cudaCheckError( );

        cudaEventRecord( control->gpu_stream_events[SE_INIT_BOND_DONE], control->gpu_streams[1] );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_STOP], control->gpu_streams[1] );
#endif

#if !defined(GPU_KERNEL_ATOMIC)
//        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
//#if defined(LOG_PERFORMANCE)
//            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
//                    control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
//            data->timing.init_hbond += (real) (time_elapsed / 1000.0);
//
//            cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_START], control->gpu_streams[2] );
//#endif
//
//            /* make hbond_list symmetric */
//            k_update_sym_hbond_indices_opt <<< control->blocks_warp_N, control->gpu_block_size,
//                                           0, control->gpu_streams[2] >>>
//                ( system->d_my_atoms, *(lists[HBONDS]), system->N );
//            cudaCheckError( );
//
//#if defined(LOG_PERFORMANCE)
//            cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_STOP], control->gpu_streams[2] );
//#endif
//        }
#endif

        dist_done = FALSE;
        cm_done = FALSE;
        bonds_done = FALSE;
        hbonds_done = FALSE;
    } else {
        /* v3.6.2: with dist_otf on, the storage estimates compute the distances from the
         * positions (the far list stores none), so the distance refresh is gone */
        GPU_Estimate_Storages( system, control, data, workspace, lists,
               workspace->realloc[RE_CM], workspace->realloc[RE_BONDS],
               workspace->realloc[RE_HBONDS], data->step - data->prev_steps );
    }

    return ret;
}


/* Not called any more: GPU_Compute_Forces runs GPU_Init_Forces in every step (see the
 * note there). Kept for reference until the cleanup of the unused paths. */
int GPU_Init_Forces_No_Charges( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        reax_list ** const lists, output_controls * const out_control ) 
{
    int renbr, ret;
    static int dist_done = FALSE, bonds_done = FALSE, hbonds_done = FALSE;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;
#endif

    renbr = IS_RENBR_STEP( control, data );

    /* step 152: this path takes the bonds from the far neighbor list without the
     * candidates, so the hop marks are not kept current: no trimmed bond work here */
    Ghost_Trim_Dev_Init( );
    gpu_ghost_trim_now = 0;

    /* reset reallocation flags on device */
    if ( bonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_BONDS], FALSE, sizeof(int), 
                control->gpu_streams[1], __FILE__, __LINE__ );
    }
    if ( hbonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_HBONDS], FALSE, sizeof(int), 
                control->gpu_streams[2], __FILE__, __LINE__ );
    }

    if ( renbr == FALSE && dist_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_DIST_START], control->gpu_streams[0] );
#endif

//        k_init_dist <<< control->blocks_N, control->gpu_block_size,
//                    0, control->gpu_streams[0] >>>
//            ( system->d_my_atoms, *(lists[FAR_NBRS]), system->N );

        k_init_dist_opt <<< control->blocks_warp_N, control->gpu_block_size,
                        0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, *(lists[FAR_NBRS]), system->N );
        cudaCheckError( );

        cudaEventRecord( control->gpu_stream_events[SE_INIT_DIST_DONE], control->gpu_streams[0] );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_DIST_STOP], control->gpu_streams[0] );
#endif

        dist_done = TRUE;
    }

    if ( bonds_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_START], control->gpu_streams[1] );
#endif

        GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                control->gpu_streams[1] );

        GPU_Reset_Workspace( system, control, workspace, control->gpu_streams[1] );

        if ( renbr == FALSE ) {
            cudaStreamWaitEvent( control->gpu_streams[1], control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );
        }

//        k_init_bonds <<< control->blocks_N, control->gpu_block_size, 0, control->gpu_streams[1] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp,
//              system->reax_param.d_tbp, workspace->d_workspace->total_bond_order,
//              workspace->d_workspace->dDeltap_self, MIN( control->nonb_cut, control->bond_cut ),
//              control->bond_cut, control->bo_cut, control->reaxff_smooth, *(lists[FAR_NBRS]), *(lists[BONDS]),
//              system->n, system->N, system->reax_param.num_atom_types,
//              system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS] );

        k_init_bonds_opt <<< control->blocks_warp_N, control->gpu_block_size,
                     sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                     control->gpu_streams[1] >>>
            ( system->d_my_atoms, system->reax_param.d_sbp,
              system->reax_param.d_tbp, workspace->d_workspace->total_bond_order,
              workspace->d_workspace->dDeltap_self, MIN( control->nonb_cut, control->bond_cut ),
              control->bond_cut, control->bo_cut, control->reaxff_smooth, *(lists[FAR_NBRS]), *(lists[BONDS]),
              system->n, system->N, system->reax_param.num_atom_types,
              system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS] );
        cudaCheckError( );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_STOP], control->gpu_streams[1] );
#endif
    }

    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE ) {
#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_START], control->gpu_streams[2] );
#endif

        GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                control->gpu_block_size, control->gpu_streams[2] );

        if ( renbr == FALSE ) {
            cudaStreamWaitEvent( control->gpu_streams[2], control->gpu_stream_events[SE_INIT_DIST_DONE], 0 );
        }

//        k_init_hbonds <<< control->blocks_N, control->gpu_block_size, 0, control->gpu_streams[2] >>>
//            ( system->d_my_atoms, system->reax_param.d_sbp,
//              MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),
//              system->n, system->N, system->reax_param.num_atom_types,
//              system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS] );
//        cudaCheckError( );

        k_init_hbonds_opt <<< control->blocks_warp_N, control->gpu_block_size,
                          sizeof(cub::WarpScan<int>::TempStorage) * (control->gpu_block_size / WARP_SIZE),
                          control->gpu_streams[2] >>>
            ( system->d_my_atoms, system->reax_param.d_sbp,
              MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),
              system->n, system->N, system->reax_param.num_atom_types,
              system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS],
              (GPU_Ghost_Trim_Mode( control ) == 1) ? 1 : 0 );
        cudaCheckError( );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_STOP], control->gpu_streams[2] );
#endif
    }

    /* check reallocation flags on device */
    if ( bonds_done == FALSE ) {
        sCudaMemcpyAsync( &workspace->realloc[RE_BONDS],
                &workspace->d_workspace->realloc[RE_BONDS], sizeof(int), 
                cudaMemcpyDeviceToHost, control->gpu_streams[1], __FILE__, __LINE__ );
    } else {
        workspace->realloc[RE_BONDS] = FALSE;
    }
    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE ) {
        sCudaMemcpyAsync( &workspace->realloc[RE_HBONDS],
                &workspace->d_workspace->realloc[RE_HBONDS], sizeof(int), 
                cudaMemcpyDeviceToHost, control->gpu_streams[2], __FILE__, __LINE__ );
    } else {
        workspace->realloc[RE_HBONDS] = FALSE;
    }

    cudaStreamSynchronize( control->gpu_streams[0] );
    cudaStreamSynchronize( control->gpu_streams[1] );
    cudaStreamSynchronize( control->gpu_streams[2] );

    ret = (workspace->realloc[RE_BONDS] == FALSE
            && workspace->realloc[RE_HBONDS] == FALSE ? SUCCESS : FAILURE);

    if ( workspace->realloc[RE_BONDS] == FALSE ) {
        bonds_done = TRUE;
    }
#if defined(LOG_PERFORMANCE)
    else {
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);
    }
#endif
    if ( workspace->realloc[RE_HBONDS] == FALSE ) {
        hbonds_done = TRUE;
    }
#if defined(LOG_PERFORMANCE)
    else if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
                control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
        data->timing.init_hbond += (real) (time_elapsed / 1000.0);
    }
#endif

    if ( ret == SUCCESS ) {
#if defined(LOG_PERFORMANCE)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);

        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_START], control->gpu_streams[1] );
#endif

//        k_update_sym_dbond_indices <<< control->blocks_N, control->gpu_block_size,
//                                   0, control->gpu_streams[1] >>>
//            ( *(lists[BONDS]), system->N );
        k_update_sym_dbond_indices_opt <<< control->blocks_warp_N, control->gpu_block_size,
                                       0, control->gpu_streams[1] >>>
            ( *(lists[BONDS]), system->N );
        cudaCheckError( );

        cudaEventRecord( control->gpu_stream_events[SE_INIT_BOND_DONE], control->gpu_streams[1] );

#if defined(LOG_PERFORMANCE)
        cudaEventRecord( control->gpu_time_events[TE_INIT_BOND_STOP], control->gpu_streams[1] );
#endif

#if !defined(GPU_KERNEL_ATOMIC)
//        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
//#if defined(LOG_PERFORMANCE)
//            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
//                    control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
//            data->timing.init_hbond += (real) (time_elapsed / 1000.0);
//
//            cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_START], control->gpu_streams[2] );
//#endif
//
//            /* make hbond_list symmetric */
//            k_update_sym_hbond_indices_opt <<< control->blocks_warp_N, control->gpu_block_size,
//                                           0, control->gpu_streams[2] >>>
//                ( system->d_my_atoms, *(lists[HBONDS]), system->N );
//            cudaCheckError( );
//
//#if defined(LOG_PERFORMANCE)
//            cudaEventRecord( control->gpu_time_events[TE_INIT_HBOND_STOP], control->gpu_streams[2] );
//#endif
//        }
#endif

        dist_done = FALSE;
        bonds_done = FALSE;
        hbonds_done = FALSE;
    } else {
        GPU_Estimate_Storages( system, control, data, workspace, lists,
               FALSE, workspace->realloc[RE_BONDS],
               workspace->realloc[RE_HBONDS], data->step - data->prev_steps );
    }

    return ret;
}


int GPU_Compute_Bonded_Forces( reax_system * const system, control_params * const control, 
        simulation_data * const data, storage * const workspace, 
        reax_list ** const lists, output_controls * const out_control,
        mpi_datatypes * const mpi_data )
{
    int ret;
    static int compute_bonded_part1 = FALSE;

    ret = SUCCESS;

    if ( compute_bonded_part1 == FALSE ) {
        GPU_Compute_Bond_Orders( system, control, data, workspace, lists,
                out_control );

        GPU_Compute_Bonds( system, control, data, workspace, lists,
                out_control );

        GPU_Compute_Atom_Energy( system, control, data, workspace, lists,
                out_control, mpi_data );

        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
            GPU_Compute_Hydrogen_Bonds( system, control, data, workspace,
                    lists, out_control );
        }

        compute_bonded_part1 = TRUE;
    }

    ret = GPU_Compute_Valence_Angles( system, control, data, workspace,
            lists, out_control );

    if ( ret == SUCCESS ) {
        GPU_Compute_Torsion_Angles( system, control, data, workspace, lists,
                out_control );

        compute_bonded_part1 = FALSE;
    }

    return ret;
}


/* add the forces on ghost atoms [str, str + k) to their source atoms */
GPU_GLOBAL void k_self_ghost_coll_rvec( rvec * const f,
        int const * const index, int str, int k )
{
    int i;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= k )
    {
        return;
    }

    f[index[i]][0] += f[str + i][0];
    f[index[i]][1] += f[str + i][1];
    f[index[i]][2] += f[str + i][2];
}


/* Device-side equivalent of Coll for the force vector with a single MPI rank
 * and periodic boundaries (same order of operations as the self branch of
 * Coll in basic_comm.c): dimensions in reverse order; in dimension d the
 * ghosts of neighbor 2d + k are images of the atoms in egress buffer
 * 2d + 1 - k. The source atoms of one buffer are distinct and are never
 * ghosts of the same dimension, so the adds of one kernel are independent.
 *
 * f: forces (or other derivatives, three for each atom)
 *
 * returns: TRUE if the ghost forces were folded back on the device */
static int GPU_Coll_Forces_Self( reax_system const * const system,
        control_params const * const control, mpi_datatypes * const mpi_data,
        rvec * const f )
{
    int d, k, cnt, blocks;

    for ( d = 0; d < 6; ++d )
    {
        if ( mpi_data->d_out_buffers[d].cnt < 0 )
        {
            return FALSE;
        }
    }

    for ( d = 2; d >= 0; --d )
    {
        for ( k = 0; k < 2; ++k )
        {
            cnt = mpi_data->d_out_buffers[2 * d + 1 - k].cnt;

            if ( cnt == 0 )
            {
                continue;
            }

            blocks = (cnt + control->gpu_block_size - 1) / control->gpu_block_size;

            k_self_ghost_coll_rvec <<< blocks, control->gpu_block_size, 0, control->gpu_streams[0] >>>
                ( f, mpi_data->d_out_buffers[2 * d + 1 - k].index,
                  system->my_nbrs[2 * d + k].atoms_str, cnt );
            cudaCheckError( );
        }
    }

    return TRUE;
}


/* compare mode: largest difference of two passes, as a fraction of the largest force
 * component, that still counts as rounding */
#define GHOST_TRIM_CMP_TOL (1.0e-10)


/* step 152: PUREMD_GHOST_TRIM, with a note at the first force computation when the
 * variable is set (the default prints nothing) */
static void Ghost_Trim_Init( reax_system const * const system, control_params const * const control )
{
    if ( gpu_ghost_trim == -1 ) {
        gpu_ghost_trim = GPU_Ghost_Trim_Mode( control );
        if ( gpu_ghost_trim > 0 && system->my_rank == MASTER_NODE
                && getenv( "PUREMD_GHOST_TRIM" ) != NULL ) {
            fprintf( stderr, "[INFO] PUREMD_GHOST_TRIM=%d: %s (ghost-ghost pairs of the neighbor list up to %.2f A, bond rows of the ghost atoms three bonds away only toward atoms two bonds away, bond orders corrected only for bonds within one bond of this rank, no hydrogen bond rows for acceptors)\n",
                    gpu_ghost_trim,
                    (gpu_ghost_trim == 1) ? "ghost work trimmed"
                    : ((gpu_ghost_trim == 2) ? "compare mode, every step is computed with the trimmed ghost work and then with the full work, the full result is used"
                    : "baseline of the compare mode, every step is computed twice with the full ghost work"),
                    GPU_Ghost_Pair_Cutoff( control ) );
        }
    }
}


/* all work queued on the device is done */
static void Ghost_Trim_Sync( control_params const * const control )
{
    for ( int i = 0; i < MAX_GPU_STREAMS; ++i ) {
        cudaStreamSynchronize( control->gpu_streams[i] );
    }
}


/* compare mode, pass with trimmed rows: keep the forces before the collection and
 * the energies */
static void Ghost_Trim_Capture( reax_system const * const system, control_params const * const control,
        simulation_data const * const data, storage const * const workspace )
{
    Ghost_Trim_Sync( control );
    sCudaCheckMalloc( (void **) &d_trim_f, &trim_f_size,
            sizeof(rvec) * system->total_cap, __FILE__, __LINE__ );
    cudaMemcpy( d_trim_f, workspace->d_workspace->f, sizeof(rvec) * system->N,
            cudaMemcpyDeviceToDevice );
    cudaMemcpy( trim_en, data->d_my_en, sizeof(real) * E_N, cudaMemcpyDeviceToHost );
    cudaCheckError( );
}


/* compare mode, pass with full rows: compare the forces before the collection, atom by
 * atom, and the energies with those of the trimmed pass. Classes: 0 atoms of this rank,
 * 1 to 3 ghost atoms by hop mark, 4 ghost atoms without a bond row. Expected:
 * differences in the last digits only, in every class, as in the baseline (mode 3). */
static void Ghost_Trim_Compare( reax_system const * const system, control_params const * const control,
        simulation_data const * const data, storage const * const workspace )
{
    static rvec *h_a = NULL, *h_b = NULL;
    static int *h_hop = NULL;
    static size_t h_cap = 0;
    real en[E_N];
    int i, k, c, bad, base, ggv;
    static int ggv_seen = 0;
    long nd[5] = { 0, 0, 0, 0, 0 }, nv;
    double d, tol, mx[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };

    Ghost_Trim_Sync( control );
    if ( (size_t) system->N > h_cap ) {
        free( h_a );
        free( h_b );
        free( h_hop );
        h_cap = (size_t) system->total_cap;
        h_a = (rvec *) malloc( sizeof(rvec) * h_cap );
        h_b = (rvec *) malloc( sizeof(rvec) * h_cap );
        h_hop = (int *) malloc( sizeof(int) * h_cap );
    }
    cudaMemcpy( h_a, d_trim_f, sizeof(rvec) * system->N, cudaMemcpyDeviceToHost );
    cudaMemcpy( h_b, workspace->d_workspace->f, sizeof(rvec) * system->N, cudaMemcpyDeviceToHost );
    cudaMemcpy( h_hop, d_bond_hop, sizeof(int) * system->N, cudaMemcpyDeviceToHost );
    cudaMemcpy( en, data->d_my_en, sizeof(real) * E_N, cudaMemcpyDeviceToHost );
    cudaMemcpy( &ggv, gpu_trim_gg_viol, sizeof(int), cudaMemcpyDeviceToHost );
    cudaCheckError( );
    if ( ggv != ggv_seen ) {
        fprintf( stderr, "[WARNING] p%d: PUREMD_GHOST_TRIM=%d step %d: %d pairs of ghost atoms beyond the trimmed range of the neighbor list were used (bond candidates or FSAI rows)\n",
                system->my_rank, gpu_ghost_trim, data->step, ggv );
        ggv_seen = ggv;
    }

    /* the hop marks of the last candidate build share the largest stamp (a multiple
     * of 8); older marks belong to atoms that the last build did not reach */
    base = 0;
    for ( i = system->n; i < system->N; ++i ) {
        base = MAX( base, h_hop[i] & ~7 );
    }
    /* the two passes add the same terms with atomic additions in an order that is not
     * fixed, so they differ in the last digits; a difference above this fraction of
     * the largest force component is reported as a violation */
    tol = 0.0;
    for ( i = 0; i < system->n; ++i ) {
        for ( k = 0; k < 3; ++k ) {
            tol = MAX( tol, FABS( h_b[i][k] ) );
        }
    }
    tol *= GHOST_TRIM_CMP_TOL;
    nv = 0;

    for ( i = 0; i < system->N; ++i ) {
        if ( i < system->n ) {
            c = 0;
        } else {
            c = h_hop[i] - base;
            if ( base == 0 || c < 1 || c > 3 ) {
                c = 4;
            }
        }
        d = 0.0;
        for ( k = 0; k < 3; ++k ) {
            d = MAX( d, FABS( h_a[i][k] - h_b[i][k] ) );
            trim_cmp_fmax[c] = MAX( trim_cmp_fmax[c], FABS( h_b[i][k] ) );
        }
        ++trim_cmp_natom[c];
        if ( d > 0.0 || d != d ) {
            ++nd[c];
            mx[c] = (d != d) ? 1.0e300 : MAX( mx[c], d );
        }
        if ( d > tol || d != d ) {
            ++nv;
        }
    }

    bad = (nv > 0) ? TRUE : FALSE;
    for ( c = 0; c < 5; ++c ) {
        trim_cmp_ndiff[c] += nd[c];
        trim_cmp_max[c] = MAX( trim_cmp_max[c], mx[c] );
    }
    trim_cmp_nviol += nv;
    d = 0.0;
    for ( k = 0; k < E_N; ++k ) {
        /* not a number in both passes counts as equal (entries that no kernel sets) */
        if ( en[k] != trim_en[k] && !(en[k] != en[k] && trim_en[k] != trim_en[k]) ) {
            d = MAX( d, FABS( en[k] - trim_en[k] ) );
            if ( !(FABS( en[k] - trim_en[k] ) <= GHOST_TRIM_CMP_TOL * MAX( FABS( en[k] ), 1.0 )) ) {
                bad = TRUE;
            }
        }
    }
    if ( d > 0.0 ) {
        ++trim_cmp_en_steps;
        trim_cmp_en_max = MAX( trim_cmp_en_max, d );
    }
    ++trim_cmp_steps;

    if ( bad == TRUE ) {
        static int shown = 0;

        if ( shown < 20 ) {
            ++shown;
            fprintf( stderr, "[WARNING] p%d: PUREMD_GHOST_TRIM=%d step %d: %ld atoms differ by more than %.3e; atoms that differ (largest difference): owned %ld (%.3e), hop 1 %ld (%.3e), hop 2 %ld (%.3e), hop 3 %ld (%.3e), no bond row %ld (%.3e); largest energy difference %.3e\n",
                    system->my_rank, gpu_ghost_trim, data->step, nv, tol, nd[0], mx[0], nd[1], mx[1], nd[2], mx[2],
                    nd[3], mx[3], nd[4], mx[4], d );
        }
    }
    if ( trim_cmp_steps == 1 || trim_cmp_steps == 10 || trim_cmp_steps == 100
            || trim_cmp_steps % 500 == 0 ) {
        fprintf( stderr, "[INFO] p%d: PUREMD_GHOST_TRIM=%d after %ld force computations: %ld atom-steps above the tolerance (%.1e of the largest force); atom-steps that differ / compared (largest difference, largest force component): owned %ld / %ld (%.3e, %.3e); hop 1 %ld / %ld (%.3e, %.3e); hop 2 %ld / %ld (%.3e, %.3e); hop 3 %ld / %ld (%.3e, %.3e); no bond row %ld / %ld (%.3e, %.3e); steps with an energy difference %ld (largest %.3e); ghost pairs used beyond the trimmed neighbor range %d\n",
                system->my_rank, gpu_ghost_trim, trim_cmp_steps, trim_cmp_nviol, GHOST_TRIM_CMP_TOL,
                trim_cmp_ndiff[0], trim_cmp_natom[0], trim_cmp_max[0], trim_cmp_fmax[0],
                trim_cmp_ndiff[1], trim_cmp_natom[1], trim_cmp_max[1], trim_cmp_fmax[1],
                trim_cmp_ndiff[2], trim_cmp_natom[2], trim_cmp_max[2], trim_cmp_fmax[2],
                trim_cmp_ndiff[3], trim_cmp_natom[3], trim_cmp_max[3], trim_cmp_fmax[3],
                trim_cmp_ndiff[4], trim_cmp_natom[4], trim_cmp_max[4], trim_cmp_fmax[4],
                trim_cmp_en_steps, trim_cmp_en_max, ggv );
    }
}


/* Add the forces on the ghost atoms (or other derivatives, three for each atom)
 * to those of their owners, on stream 0
 *
 * f: forces of the native and ghost atoms (device) */
void GPU_Coll_Rvec( reax_system const * const system, control_params const * const control,
        storage * const workspace, mpi_datatypes * const mpi_data, rvec * const f )
{
    /* single rank, periodic: fold the ghost forces back on the device */
    if ( GPU_Coll_Forces_Self( system, control, mpi_data, f ) == TRUE )
    {
        return;
    }

    /* several ranks: fold the ghost forces back on the device (mgpu step 2a) */
    if ( GPU_Halo_Coll_Forces( system, mpi_data, f,
                control->gpu_block_size, control->gpu_streams[0] ) == TRUE )
    {
        return;
    }

    sCudaHostAllocCheck( &workspace->scratch[0], &workspace->scratch_size[0],
            sizeof(rvec) * system->N, cudaHostAllocPortable, TRUE, SAFE_ZONE,
            __FILE__, __LINE__ );
    memset( workspace->scratch[0], 0, sizeof(rvec) * system->N );

    sCudaMemcpyAsync( workspace->scratch[0], f,
            sizeof(rvec) * system->N, cudaMemcpyDeviceToHost,
            control->gpu_streams[0], __FILE__, __LINE__ );
    cudaStreamSynchronize( control->gpu_streams[0] );

    Coll( system, mpi_data, workspace->scratch[0], RVEC_PTR_TYPE,
            mpi_data->mpi_rvec );

    sCudaMemcpyAsync( f, workspace->scratch[0],
            sizeof(rvec) * system->N, cudaMemcpyHostToDevice,
            control->gpu_streams[0], __FILE__, __LINE__ );
}


static void GPU_Compute_Total_Force( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        reax_list ** const lists, mpi_datatypes * const mpi_data )
{
    GPU_Total_Forces_Part1( system, control, data, workspace, lists );

    /* step 152, compare mode: the forces before the collection */
    if ( gpu_ghost_trim >= 2 ) {
        if ( ghost_trim_pass == 0 ) {
            /* trimmed pass: kept for the comparison, not collected, not used */
            Ghost_Trim_Capture( system, control, data, workspace );
            return;
        }
        Ghost_Trim_Compare( system, control, data, workspace );
    }

    /* NPT: the virial of the forces of this rank, before the forces on the ghost
     * atoms are folded back to their owners */
    if ( control->virial == 1 ) {
        GPU_Compute_Virial( system, control, workspace, data );
    }

    /* now all forces are computed to their partially-final values
     * based on the neighbors information each processor has had.
     * final values of force on each atom needs to be computed by adding up
     * all partially-final pieces */
    GPU_Coll_Rvec( system, control, workspace, mpi_data, workspace->d_workspace->f );

    GPU_Total_Forces_Part2( system, control, workspace );
}


/* Make stream 0 wait on the device for all work queued so far on the other
 * streams.
 *
 * returns: an event on stream 0 that completes once all of that work is done */
static cudaEvent_t GPU_Join_Streams( control_params const * const control )
{
    int i;
    static cudaEvent_t join_ev[MAX_GPU_STREAMS];
    static int join_ev_ok = FALSE;

    if ( join_ev_ok == FALSE ) {
        for ( i = 0; i < MAX_GPU_STREAMS; ++i ) {
            cudaEventCreateWithFlags( &join_ev[i], cudaEventDisableTiming );
        }
        cudaCheckError( );
        join_ev_ok = TRUE;
    }

    for ( i = 1; i < MAX_GPU_STREAMS; ++i ) {
        cudaEventRecord( join_ev[i], control->gpu_streams[i] );
        cudaStreamWaitEvent( control->gpu_streams[0], join_ev[i], 0 );
    }
    cudaEventRecord( join_ev[0], control->gpu_streams[0] );

    return join_ev[0];
}


/* mgpu step 151: storage estimates before the first pass of the force setup in a
 * reneighboring step.
 *
 * The rows of the bond list, the hydrogen bond list and the charge matrix are sized per
 * atom index. A reneighboring step reorders the atoms, so some rows no longer fit: the
 * first pass of GPU_Init_Forces fails for that list, the storage is estimated from the new
 * neighbor list, and the setup of the list is computed again (for the charge matrix with
 * the preconditioner). A list whose first pass has failed in an earlier reneighboring
 * step is estimated before the first pass of the later ones: the same kernels on the
 * same neighbor list give the same row sizes, and the setup runs once. */
static int est_first_need[3] = { FALSE, FALSE, FALSE };
static int est_first_step = -1;


/* Do the ranks have to compute this step again? Call after all streams have been
 * synchronized.
 *
 * Two shortfalls are known only once the forces of the step are complete, that is,
 * after the charge solve and the collection of the forces of the ghost atoms, in which
 * all ranks have taken part: torsion records that did not fit into their arrays, and a
 * three-body list found too small by the deferred size check. A rank that computed the
 * step again alone would start a second charge solve while the other ranks are already
 * in the next step, and the MPI calls of the ranks would no longer pair. So the ranks
 * agree here, with one reduction of one integer per step, and either all of them
 * compute the step again or none does. (Shortfalls found before the charge solve are
 * handled on the rank alone: the other ranks wait for it in the solver.)
 *
 * PUREMD_TEST_REPEAT=step,rank[,kind] (diagnostic): the given rank (-1: every rank)
 * reports once, at the given step, lost torsion records (kind 0) or a three-body list
 * that was too small (kind 1), although nothing was lost.
 *
 * returns: TRUE if the step has to be computed again */
static int Repeat_Step( reax_system * const system, control_params const * const control,
        simulation_data const * const data, storage * const workspace,
        reax_list ** const lists )
{
    static int t_step = -2, t_rank = -2, t_kind = 0, t_done = FALSE;
    int mine, all, test, ret;

    if ( t_step == -2 ) {
        char const * const e = getenv( "PUREMD_TEST_REPEAT" );

        t_step = -1;
        if ( e != NULL && sscanf( e, "%d,%d,%d", &t_step, &t_rank, &t_kind ) < 2 ) {
            t_step = -1;
        }
    }

    test = -1;
    if ( t_done == FALSE && t_step >= 0 && data->step == t_step
            && (t_rank == -1 || t_rank == system->my_rank) ) {
        t_done = TRUE;
        test = (t_kind == 1) ? 1 : 0;
        fprintf( stderr, "[TEST] p%d: PUREMD_TEST_REPEAT: shortfall of kind %d reported at step %d\n",
                system->my_rank, test, data->step );
    }

    mine = 0;

    if ( GPU_Valence_Deferred_Check( system, workspace, lists, data->step,
                (test == 1) ? TRUE : FALSE ) == FALSE ) {
        mine = 1;
    }

    /* torsion records that did not fit into their arrays were not evaluated (the
     * torsion stage of the next pass then counts first and sizes its arrays) */
    if ( GPU_Torsion_Records_Lost( ) == TRUE || test == 0 ) {
        fprintf( stderr, "[INFO] p%d: torsion record arrays too small at step %d: step computed again\n",
                system->my_rank, data->step );
        mine = 1;
    }

    all = mine;
    if ( control->nprocs > 1 ) {
        ret = MPI_Allreduce( &mine, &all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }

    return (all != 0) ? TRUE : FALSE;
}


extern "C" int GPU_Compute_Forces( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int charge_flag, ret, first_pass, est_done;
    static int init_forces_done = FALSE, nonbonded_forces_part1_done = FALSE;
    /* the charges of this step are solved and the step is being computed again */
    static int charges_kept = FALSE;
    cudaEvent_t forces_done;
#if defined(LOG_PERFORMANCE)
    float time_elapsed, time_elapsed2, time_elapsed3;
    float time_elapsed4, time_elapsed5, time_elapsed6;
    float time_elapsed7, time_elapsed8, time_elapsed9;
#endif

    ret = SUCCESS;

    Ghost_Trim_Init( system, control );

    if ( control->charge_freq > 0
            && (data->step - data->prev_steps) % control->charge_freq == 0 ) {
        charge_flag = TRUE;
    } else {
        charge_flag = FALSE;
    }

    if ( init_forces_done == FALSE ) {
        /* first pass of this step, and of a reneighboring step? */
        first_pass = FALSE;
        est_done = FALSE;
        if ( data->step != est_first_step ) {
            est_first_step = data->step;
            if ( IS_RENBR_STEP( control, data ) == TRUE ) {
                first_pass = TRUE;
            }
        }

        if ( first_pass == TRUE ) {
            const int ec = est_first_need[0];
            const int eb = est_first_need[1];
            const int eh = est_first_need[2];

            if ( ec == TRUE || eb == TRUE || eh == TRUE ) {
                /* the estimate of the charge matrix counts the rows of the atoms of
                 * this rank: their number changed with the exchange of atoms, and the
                 * force setup would update it only after this estimate */
                workspace->d_workspace->H.n = system->n;

                GPU_Estimate_Storages( system, control, data, workspace, lists,
                        ec, eb, eh, data->step - data->prev_steps );

                /* storage for the new estimates, as before the second pass */
                workspace->realloc[RE_CM] = ec;
                workspace->realloc[RE_BONDS] = eb;
                workspace->realloc[RE_HBONDS] = eh;
                GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );
                est_done = TRUE;
            }
        }

        /* The setup with the charge matrix runs in every step, also in the steps
         * between two charge solves (charge_freq > 1), which skip only the solve
         * below. This setup keeps the pair candidates, the distances and the other
         * lists derived from the neighbor list current; the setup without the charge
         * matrix (GPU_Init_Forces_No_Charges, no longer called) does not: after a new
         * neighbor list it read displacement vectors that the list builder no longer
         * writes, and the next charge step found its derived lists out of date. */
        ret = GPU_Init_Forces( system, control, data,
                workspace, lists, out_control );

        if ( ret == SUCCESS ) {
            init_forces_done = TRUE;
        }

        if ( first_pass == TRUE ) {
            if ( ret != SUCCESS ) {
                /* the lists that did not fit are estimated first from the next
                 * reneighboring step on */
                if ( workspace->realloc[RE_CM] == TRUE ) {
                    est_first_need[0] = TRUE;
                }
                if ( workspace->realloc[RE_BONDS] == TRUE ) {
                    est_first_need[1] = TRUE;
                }
                if ( workspace->realloc[RE_HBONDS] == TRUE ) {
                    est_first_need[2] = TRUE;
                }
            }
        }
    }

    if ( nonbonded_forces_part1_done == FALSE ) {
        GPU_Compute_NonBonded_Forces_Part1( system, control, data, workspace,
                lists, out_control );

        nonbonded_forces_part1_done = TRUE;
    }

    if ( ret == SUCCESS ) {
        ret = GPU_Compute_Bonded_Forces( system, control, data,
                workspace, lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
#if defined(LOG_PERFORMANCE)
        real time;

        time = Get_Time( );
#endif

        /* step 152, compare mode: the pass with full rows keeps the charges of the pass
         * with trimmed rows (same positions, same charge matrix), so that the two passes
         * differ in the bond rows only */
        /* A step that is computed again (Repeat_Step below) keeps the charges of its
         * first pass: positions and charge matrix are the same. A second solve would
         * also store its solution a second time in the history of earlier solutions,
         * from which the solver extrapolates its starting guess in the next steps. */
        if ( charge_flag == TRUE && charges_kept == FALSE
                && !(gpu_ghost_trim >= 2 && ghost_trim_pass == 1) ) {
            GPU_Compute_Charges( system, control, data,
                    workspace, out_control, mpi_data, control->gpu_streams[5] );
        } else if ( charge_flag == FALSE && control->charge_method == ACKS2_CM ) {
            /* version 3.7.3: ghost charges and potentials for the ACKS2 forces */
            GPU_ACKS2_Ghosts( system, control, workspace, mpi_data,
                    control->gpu_streams[5] );
        }
    
#if defined(LOG_PERFORMANCE)
        Update_Timing_Info( &time, &data->timing.cm );
#endif

        GPU_Compute_NonBonded_Forces_Part2( system, control, data, workspace,
                lists, out_control );

        /* the total force kernels on stream 0 wait for the other streams on the
         * device, and the host waits for the forces only after launching them,
         * so that the GPU stays busy while the host checks and times the step */
        forces_done = GPU_Join_Streams( control );

        GPU_Compute_Total_Force( system, control, data, workspace, lists, mpi_data );

        cudaEventSynchronize( forces_done );

        /* forces that are not complete on one rank: all ranks compute the step again */
        if ( Repeat_Step( system, control, data, workspace, lists ) == TRUE ) {
            /* the total force kernels of this pass are still queued on stream 0
             * (the host waited only for the event recorded before them): let them
             * finish, so that they cannot add into the arrays of the next pass */
            cudaStreamSynchronize( control->gpu_streams[0] );
            init_forces_done = FALSE;
            nonbonded_forces_part1_done = FALSE;
            charges_kept = TRUE;

            return FAILURE;
        }

        /* step 152, compare mode: the pass with trimmed rows is complete and its forces
         * are kept; compute the step again with full rows */
        if ( gpu_ghost_trim >= 2 ) {
            if ( ghost_trim_pass == 0 ) {
                cudaStreamSynchronize( control->gpu_streams[0] );
                ghost_trim_pass = 1;
                init_forces_done = FALSE;
                nonbonded_forces_part1_done = FALSE;

                /* the pass with full work can ask for storage that the pass with trimmed
                 * work did not need (bond rows, hydrogen bond rows, then the angle list):
                 * it is grown here, as the step routine does between two tries, so that
                 * these tries do not add to the tries of the step, which are limited
                 * (MAX_RETRIES) and which a reneighboring step may have used already */
                for ( int t = 0; ; ++t ) {
                    ret = GPU_Compute_Forces( system, control, data, workspace, lists,
                            out_control, mpi_data );
                    if ( ret == SUCCESS || t >= MAX_RETRIES ) {
                        break;
                    }
                    GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );
                }

                return ret;
            }
            ghost_trim_pass = 0;
        }

#if defined(LOG_PERFORMANCE)
        if ( IS_RENBR_STEP( control, data ) == TRUE ) {
            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_NBRS_START],
                    control->gpu_time_events[TE_NBRS_STOP] ); 
            data->timing.nbrs += (real) (time_elapsed / 1000.0);

            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_CM_START],
                    control->gpu_time_events[TE_INIT_CM_STOP] ); 
            cudaEventElapsedTime( &time_elapsed2, control->gpu_time_events[TE_INIT_CM_START],
                    control->gpu_time_events[TE_INIT_BOND_STOP] ); 
            if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
                cudaEventElapsedTime( &time_elapsed3, control->gpu_time_events[TE_INIT_CM_START],
                        control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
            } else {
                time_elapsed3 = 0.0;
            }
            cudaEventElapsedTime( &time_elapsed4, control->gpu_time_events[TE_INIT_BOND_START],
                    control->gpu_time_events[TE_INIT_CM_STOP] ); 
            cudaEventElapsedTime( &time_elapsed5, control->gpu_time_events[TE_INIT_BOND_START],
                    control->gpu_time_events[TE_INIT_BOND_STOP] ); 
            if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
                cudaEventElapsedTime( &time_elapsed6, control->gpu_time_events[TE_INIT_BOND_START],
                        control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
                cudaEventElapsedTime( &time_elapsed7, control->gpu_time_events[TE_INIT_HBOND_START],
                        control->gpu_time_events[TE_INIT_CM_STOP] ); 
                cudaEventElapsedTime( &time_elapsed8, control->gpu_time_events[TE_INIT_HBOND_START],
                        control->gpu_time_events[TE_INIT_BOND_STOP] ); 
                cudaEventElapsedTime( &time_elapsed9, control->gpu_time_events[TE_INIT_HBOND_START],
                        control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
            } else {
                time_elapsed6 = 0.0;
                time_elapsed7 = 0.0;
                time_elapsed8 = 0.0;
                time_elapsed9 = 0.0;
            }
            data->timing.init_forces += (real) MAX3( 
                MAX3(time_elapsed / 1000.0, time_elapsed2 / 1000.0, time_elapsed3 / 1000.0),
                MAX3(time_elapsed4 / 1000.0, time_elapsed5 / 1000.0, time_elapsed6 / 1000.0),
                MAX3(time_elapsed7 / 1000.0, time_elapsed8 / 1000.0, time_elapsed9 / 1000.0) );
        } else {
            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_DIST_START],
                    control->gpu_time_events[TE_INIT_CM_STOP] ); 
            cudaEventElapsedTime( &time_elapsed2, control->gpu_time_events[TE_INIT_DIST_START],
                    control->gpu_time_events[TE_INIT_BOND_STOP] ); 
            if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
                cudaEventElapsedTime( &time_elapsed3, control->gpu_time_events[TE_INIT_DIST_START],
                        control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
            } else {
                time_elapsed3 = 0.0;
            }
            data->timing.init_forces += (real) MAX3(time_elapsed / 1000.0, time_elapsed2 / 1000.0,
                    time_elapsed3 / 1000.0);

            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_DIST_START],
                    control->gpu_time_events[TE_INIT_DIST_STOP] ); 
            data->timing.init_dist += (real) (time_elapsed / 1000.0);
        }

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_CM_START],
                control->gpu_time_events[TE_INIT_CM_STOP] ); 
        data->timing.init_cm += (real) (time_elapsed / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_BOND_START],
                control->gpu_time_events[TE_INIT_BOND_STOP] ); 
        data->timing.init_bond += (real) (time_elapsed / 1000.0);

        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_INIT_HBOND_START],
                    control->gpu_time_events[TE_INIT_HBOND_STOP] ); 
            data->timing.init_hbond += (real) (time_elapsed / 1000.0);
        }

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_BOND_ORDER_START],
                control->gpu_time_events[TE_LPOVUN_STOP] ); 
        cudaEventElapsedTime( &time_elapsed2, control->gpu_time_events[TE_BOND_ORDER_START],
                control->gpu_time_events[TE_BONDS_STOP] ); 
        cudaEventElapsedTime( &time_elapsed3, control->gpu_time_events[TE_BOND_ORDER_START],
                control->gpu_time_events[TE_TORSION_STOP] ); 
        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
            cudaEventElapsedTime( &time_elapsed4, control->gpu_time_events[TE_BOND_ORDER_START],
                    control->gpu_time_events[TE_HBONDS_STOP] ); 
        } else {
            time_elapsed4 = 0.0;
        }
        data->timing.bonded += (real) MAX(MAX3(time_elapsed / 1000.0, time_elapsed2 / 1000.0,
                time_elapsed3 / 1000.0), time_elapsed4 / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_BOND_ORDER_START],
                control->gpu_time_events[TE_BOND_ORDER_STOP] ); 
        data->timing.bond_order += (real) (time_elapsed / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_BONDS_START],
                control->gpu_time_events[TE_BONDS_STOP] ); 
        data->timing.bonds += (real) (time_elapsed / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_LPOVUN_START],
                control->gpu_time_events[TE_LPOVUN_STOP] ); 
        data->timing.lpovun += (real) (time_elapsed / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_VALENCE_START],
                control->gpu_time_events[TE_VALENCE_STOP] ); 
        data->timing.valence += (real) (time_elapsed / 1000.0);

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_TORSION_START],
                control->gpu_time_events[TE_TORSION_STOP] ); 
        data->timing.torsion += (real) (time_elapsed / 1000.0);

        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 ) {
            cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_HBONDS_START],
                    control->gpu_time_events[TE_HBONDS_STOP] ); 
            data->timing.hbonds += (real) (time_elapsed / 1000.0);
        }

#if !defined(FUSED_VDW_COULOMB)
        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_VDW_START],
                control->gpu_time_events[TE_VDW_STOP] ); 
        data->timing.nonb += (real) (time_elapsed / 1000.0);
#endif

        cudaEventElapsedTime( &time_elapsed, control->gpu_time_events[TE_COULOMB_START],
                control->gpu_time_events[TE_COULOMB_STOP] ); 
        data->timing.nonb += (real) (time_elapsed / 1000.0);
#endif

        init_forces_done = FALSE;
        nonbonded_forces_part1_done = FALSE;
        charges_kept = FALSE;
    }

    return ret;
}


/* Forces of the first step, before the step routines take over: the computation is
 * tried again while it asks for more storage. Storage that a try found too small is
 * grown before the next try, as the step routines do between their tries.
 *
 * returns: SUCCESS, or FAILURE if no try succeeded (the caller ends the run) */
extern "C" int GPU_Compute_Initial_Forces( reax_system * const system,
        control_params * const control, simulation_data * const data,
        storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int ret, retries;

    retries = 0;
    while ( (ret = GPU_Compute_Forces( system, control, data, workspace, lists,
                    out_control, mpi_data )) != SUCCESS && retries < MAX_RETRIES )
    {
        ++retries;
        GPU_Reallocate_Part2( system, control, data, workspace, lists, mpi_data );
    }

    return ret;
}
