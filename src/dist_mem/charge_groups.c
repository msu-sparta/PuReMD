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

/* Charges of groups of atoms which are set in the input:
 *  - fixed charges (charge_method 3)
 *  - groups of atoms with a constant total charge (ACKS2, charge_method 2)
 *
 * The groups come from the MOLCHARGE lines of the geometry file
 * (first atom, last atom, total charge; atoms are counted from 1),
 * see also shared_mem/init_md.c */

#if (defined(HAVE_CONFIG_H) && !defined(__CONFIG_H_))
  #define __CONFIG_H_
  #include "../common/include/config.h"
#endif

#include "charge_groups.h"

#include "comm_tools.h"
#include "ereaxff.h"
#include "tool_box.h"


/* a charge constraint with its atom range, for sorting */
typedef struct
{
    int first;
    int last;
    real charge;
} constraint_entry;


/* an atom with its charge, for sorting */
typedef struct
{
    int orig_id;
    real q;
} atom_charge;


static int Compare_Constraints( const void * const c1, const void * const c2 )
{
    const int a = ((const constraint_entry *) c1)->first;
    const int b = ((const constraint_entry *) c2)->first;

    return (a > b) - (a < b);
}


static int Compare_Atom_Charges( const void * const c1, const void * const c2 )
{
    const int a = ((const atom_charge *) c1)->orig_id;
    const int b = ((const atom_charge *) c2)->orig_id;

    return (a > b) - (a < b);
}


/* Add a charge constraint of the input files (on all ranks)
 *
 * first, last: atom range (1-based)
 * charge: total charge of the atoms */
void Add_Charge_Constraint( reax_system * const system, int first, int last,
        real charge )
{
    const int n = system->num_molec_charge_constraints;
    int max;

    if ( n >= system->max_num_molec_charge_constraints )
    {
        max = MAX( 2 * n, 64 );

        if ( system->max_num_molec_charge_constraints == 0 )
        {
            system->molec_charge_constraints = smalloc( sizeof(real) * max,
                    __FILE__, __LINE__ );
            system->molec_charge_constraint_ranges = smalloc( sizeof(int) * 2 * max,
                    __FILE__, __LINE__ );
        }
        else
        {
            system->molec_charge_constraints = srealloc( system->molec_charge_constraints,
                    sizeof(real) * max, __FILE__, __LINE__ );
            system->molec_charge_constraint_ranges = srealloc(
                    system->molec_charge_constraint_ranges,
                    sizeof(int) * 2 * max, __FILE__, __LINE__ );
        }

        system->max_num_molec_charge_constraints = max;
    }

    system->molec_charge_constraint_ranges[2 * n] = first;
    system->molec_charge_constraint_ranges[2 * n + 1] = last;
    system->molec_charge_constraints[n] = charge;
    ++system->num_molec_charge_constraints;
}


/* Charge constraints for a restart file: with fixed charges, one for every atom
 * (charges can come from the geometry file, which a restart does not read)
 *
 * ranges: first and last atom (1-based) of every constraint (output, master rank)
 * charges: total charge of every constraint (output, master rank)
 *
 * returns: number of constraints (master rank); if above 0, the caller
 * frees both arrays
 *
 * NOTE: must be called by all ranks */
int Gather_Charge_Constraints( reax_system const * const system,
        control_params const * const control, int ** const ranges,
        real ** const charges )
{
    int i, n, num, ret;
    int *counts, *displs;
    atom_charge *my_q, *all_q;

    num = 0;

    if ( control->charge_method == FIXED_CM )
    {
        counts = NULL;
        displs = NULL;
        all_q = NULL;

        my_q = smalloc( sizeof(atom_charge) * MAX( system->n, 1 ), __FILE__, __LINE__ );
        /* no undefined bytes between the entries */
        memset( my_q, 0, sizeof(atom_charge) * MAX( system->n, 1 ) );
        for ( i = 0; i < system->n; ++i )
        {
            my_q[i].orig_id = system->my_atoms[i].orig_id;
            my_q[i].q = system->my_atoms[i].q;
        }

        if ( system->my_rank == MASTER_NODE )
        {
            counts = smalloc( sizeof(int) * control->nprocs, __FILE__, __LINE__ );
            displs = smalloc( sizeof(int) * control->nprocs, __FILE__, __LINE__ );
            all_q = smalloc( sizeof(atom_charge) * MAX( system->bigN, 1 ), __FILE__, __LINE__ );
        }

        n = system->n * (int) sizeof(atom_charge);
        ret = MPI_Gather( &n, 1, MPI_INT, counts, 1, MPI_INT, MASTER_NODE, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        if ( system->my_rank == MASTER_NODE )
        {
            displs[0] = 0;
            for ( i = 1; i < control->nprocs; ++i )
            {
                displs[i] = displs[i - 1] + counts[i - 1];
            }
        }

        ret = MPI_Gatherv( my_q, n, MPI_BYTE, all_q, counts, displs, MPI_BYTE,
                MASTER_NODE, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );

        if ( system->my_rank == MASTER_NODE )
        {
            num = system->bigN;
            qsort( all_q, num, sizeof(atom_charge), Compare_Atom_Charges );

            *ranges = smalloc( sizeof(int) * 2 * MAX( num, 1 ), __FILE__, __LINE__ );
            *charges = smalloc( sizeof(real) * MAX( num, 1 ), __FILE__, __LINE__ );
            for ( i = 0; i < num; ++i )
            {
                (*ranges)[2 * i] = all_q[i].orig_id;
                (*ranges)[2 * i + 1] = all_q[i].orig_id;
                (*charges)[i] = all_q[i].q;
            }

            sfree( all_q, __FILE__, __LINE__ );
            sfree( displs, __FILE__, __LINE__ );
            sfree( counts, __FILE__, __LINE__ );
        }

        sfree( my_q, __FILE__, __LINE__ );
    }
    else if ( system->my_rank == MASTER_NODE && system->num_molec_charge_constraints > 0 )
    {
        num = system->num_molec_charge_constraints;

        *ranges = smalloc( sizeof(int) * 2 * num, __FILE__, __LINE__ );
        *charges = smalloc( sizeof(real) * num, __FILE__, __LINE__ );
        memcpy( *ranges, system->molec_charge_constraint_ranges, sizeof(int) * 2 * num );
        memcpy( *charges, system->molec_charge_constraints, sizeof(real) * num );
    }

    return num;
}


/* Check the charge constraints and sort them by their atoms */
static void Sort_Charge_Constraints( reax_system * const system )
{
    int i, first, last;
    const int num = system->num_molec_charge_constraints;
    int * const ranges = system->molec_charge_constraint_ranges;
    constraint_entry *entries;

    if ( num > 0 )
    {
        entries = smalloc( sizeof(constraint_entry) * num, __FILE__, __LINE__ );

        for ( i = 0; i < num; ++i )
        {
            first = ranges[2 * i];
            last = ranges[2 * i + 1];

            if ( first < 1 || first > last || last > system->bigN )
            {
                Input_Error( system->my_rank, "invalid atom range (%d to %d) of charge constraint %d"
                        " (MOLCHARGE)", first, last, i + 1 );
            }

            entries[i].first = first;
            entries[i].last = last;
            entries[i].charge = system->molec_charge_constraints[i];
        }

        qsort( entries, num, sizeof(constraint_entry), Compare_Constraints );

        for ( i = 0; i < num; ++i )
        {
            if ( i > 0 && entries[i].first <= entries[i - 1].last )
            {
                Input_Error( system->my_rank, "atom %d is in more than one charge constraint"
                        " (MOLCHARGE)", entries[i].first );
            }

            ranges[2 * i] = entries[i].first;
            ranges[2 * i + 1] = entries[i].last;
            system->molec_charge_constraints[i] = entries[i].charge;
        }

        sfree( entries, __FILE__, __LINE__ );
    }
}


/* Find the charge constraint of an atom (sorted constraints)
 *
 * returns: index of the constraint, -1 if there is none */
static int Find_Charge_Constraint( reax_system const * const system, int orig_id )
{
    int lo, hi, mid, ret;

    ret = -1;
    lo = 0;
    hi = system->num_molec_charge_constraints - 1;

    while ( lo <= hi )
    {
        mid = lo + (hi - lo) / 2;

        if ( orig_id < system->molec_charge_constraint_ranges[2 * mid] )
        {
            hi = mid - 1;
        }
        else if ( orig_id > system->molec_charge_constraint_ranges[2 * mid + 1] )
        {
            lo = mid + 1;
        }
        else
        {
            ret = mid;
            break;
        }
    }

    return ret;
}


/* Set the charges for charge_method 3 (fixed charges)
 *
 * The charge of a group of atoms (MOLCHARGE line in the geometry file)
 * is divided equally among its atoms. All other atoms keep the charge
 * of the geometry file, except for electrons and holes without a charge
 * there (-1 and +1). */
void Set_Fixed_Charges( reax_system * const system,
        control_params const * const control )
{
    int i, k, ret;
    real q_abs, q_abs_all;
    reax_atom *atom;

    Sort_Charge_Constraints( system );

    q_abs = 0.0;
    for ( i = 0; i < system->n; ++i )
    {
        atom = &system->my_atoms[i];
        k = Find_Charge_Constraint( system, atom->orig_id );

        if ( k >= 0 )
        {
            atom->q = system->molec_charge_constraints[k]
                / (real) (system->molec_charge_constraint_ranges[2 * k + 1]
                        - system->molec_charge_constraint_ranges[2 * k] + 1);
        }
        else if ( atom->q == 0.0 )
        {
            atom->q = Particle_Charge( system, control, atom->type );
        }

        q_abs += FABS( atom->q );
    }

    ret = MPI_Allreduce( &q_abs, &q_abs_all, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    if ( q_abs_all == 0.0 && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[WARNING] fixed charges (charge_method 3): all charges are zero\n" );
    }
}


/* Divide the atoms into groups with a constant total charge (ACKS2)
 *
 * The groups are
 *  - the MOLCHARGE lines of the geometry file,
 *  - every other electron (charge -1) and hole (charge +1) by itself,
 *  - all other atoms, which hold the rest of the system charge (cm_q_net).
 *
 * The charge of a group with a single atom is constant, so only the groups
 * with more than one atom (index 0 to num_multi - 1) are stored one by one. */
void Init_Charge_Groups( reax_system * const system,
        control_params const * const control )
{
    int i, k, size, num_single, ret;
    real q, q_sum, vals[3], sums[3];
    charge_groups * const groups = &system->q_groups;
    const int num = system->num_molec_charge_constraints;

    Sort_Charge_Constraints( system );

    /* number and charge of the electrons and holes without a constraint,
     * number of other atoms without a constraint
     * (floating-point values hold these counts exactly) */
    vals[0] = 0.0;
    vals[1] = 0.0;
    vals[2] = 0.0;
    for ( i = 0; i < system->n; ++i )
    {
        if ( Find_Charge_Constraint( system, system->my_atoms[i].orig_id ) < 0 )
        {
            q = Particle_Charge( system, control, system->my_atoms[i].type );

            if ( q != 0.0 )
            {
                vals[0] += 1.0;
                vals[1] += q;
            }
            else
            {
                vals[2] += 1.0;
            }
        }
    }

    ret = MPI_Allreduce( vals, sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    Finalize_Charge_Groups( system );

    groups->charge = smalloc( sizeof(real) * (num + 1), __FILE__, __LINE__ );
    groups->size = smalloc( sizeof(int) * (num + 1), __FILE__, __LINE__ );
    groups->range_first = smalloc( sizeof(int) * (num + 1), __FILE__, __LINE__ );
    groups->range_last = smalloc( sizeof(int) * (num + 1), __FILE__, __LINE__ );
    groups->range_group = smalloc( sizeof(int) * (num + 1), __FILE__, __LINE__ );
    groups->range_q0 = smalloc( sizeof(real) * (num + 1), __FILE__, __LINE__ );
    groups->num_ranges = num;
    groups->num_multi = 0;
    num_single = (int) sums[0];
    q_sum = sums[1];

    for ( i = 0; i < num; ++i )
    {
        groups->range_first[i] = system->molec_charge_constraint_ranges[2 * i];
        groups->range_last[i] = system->molec_charge_constraint_ranges[2 * i + 1];
        size = groups->range_last[i] - groups->range_first[i] + 1;
        q = system->molec_charge_constraints[i];

        if ( size > 1 )
        {
            k = groups->num_multi;
            groups->range_group[i] = k;
            groups->charge[k] = q;
            groups->size[k] = size;
            ++groups->num_multi;
        }
        else
        {
            groups->range_group[i] = -1;
            ++num_single;
        }

        groups->range_q0[i] = q / (real) size;
        q_sum += q;
    }

    size = (int) sums[2];
    groups->rest_group = -1;
    groups->rest_q0 = 0.0;
    if ( size > 0 )
    {
        q = control->cm_q_net - q_sum;
        groups->rest_q0 = q / (real) size;

        if ( size > 1 )
        {
            k = groups->num_multi;
            groups->rest_group = k;
            groups->charge[k] = q;
            groups->size[k] = size;
            ++groups->num_multi;
        }
        else
        {
            ++num_single;
        }
    }
    else if ( FABS( q_sum - control->cm_q_net ) > 1.0e-6 && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, "[WARNING] ACKS2: the charge constraints (MOLCHARGE) of all atoms add up"
                " to %.4f, which is used instead of cm_q_net (%.4f)\n", q_sum, control->cm_q_net );
    }

    groups->num = groups->num_multi + num_single;
    groups->active = (groups->num > 1 || num > 0) ? TRUE : FALSE;

    if ( groups->active == TRUE && control->cm_solver_type != CG_S )
    {
        Input_Error( system->my_rank, "ACKS2 with several groups of atoms with a constant charge"
                " (electrons, holes, MOLCHARGE lines) needs cm_solver_type %d (CG) on GPUs", CG_S );
    }
}


void Finalize_Charge_Groups( reax_system * const system )
{
    charge_groups * const groups = &system->q_groups;

    if ( groups->charge != NULL )
    {
        sfree( groups->charge, __FILE__, __LINE__ );
        sfree( groups->size, __FILE__, __LINE__ );
        sfree( groups->range_first, __FILE__, __LINE__ );
        sfree( groups->range_last, __FILE__, __LINE__ );
        sfree( groups->range_group, __FILE__, __LINE__ );
        sfree( groups->range_q0, __FILE__, __LINE__ );
    }

    memset( groups, 0, sizeof(charge_groups) );
}
