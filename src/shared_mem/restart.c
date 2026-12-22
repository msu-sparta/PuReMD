/*----------------------------------------------------------------------
  SerialReax - Reax Force Field Simulator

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

#include "restart.h"

#include "allocate.h"
#include "box.h"
#include "tool_box.h"
#include "vector.h"


/* fields:
 * step, system->bigN, data->therm.T, data->therm.xi,
 * data->therm.v_xi data->therm.v_xi_old data->therm.G_xi
 * system->big_box.box[0][0], [0][1], [0][2]
 * system->big_box.box[1][0], [1][1], [1][2]
 * system->big_box.box[2][0], [2][1], [2][2] */
#define RESTART_HEADER "%8u%12u%8.3f%8.3f%8.3f%8.3f%8.3f\n%15.5f%15.5f%15.5f\n%15.5f%15.5f%15.5f\n%15.5f%15.5f%15.5f\n"

/* fields:
 * id type name x y z vx vy vz */
#define RESTART_LINE "%10u%4u%8s%24.12f%24.12f%24.12f%24.12f%24.12f%24.12f\n"

/* fields:
 * first and last atom (1-based), total charge */
#define RESTART_CONSTRAINT "MOLCHARGE%10u%10u%24.12f\n"

#define READ_RESTART_HEADER " %u %u %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf %lf"
#define READ_RESTART_LINE " %u %u %s %lf %lf %lf %lf %lf %lf"
#define READ_RESTART_CONSTRAINT " MOLCHARGE %u %u %lf"


typedef struct
{
    /* current simulation step number (0-based) */
    uint32_t step;
    /* number of local (non-periodic image) atoms for the current simulation */
    uint32_t N;
    /* current temperature (in K) */
    real T;
    /* for Nose-Hoover thermostat */
    real xi;
    /* for Nose-Hoover thermostat */
    real v_xi;
    /* for Nose-Hoover thermostat */
    real v_xi_old;
    /* for Nose-Hoover thermostat */
    real G_xi;
    /* 3D coordinate vectors defining the box dimensions */
    rtensor box;
} restart_header;

typedef struct
{
    /* atom number in geometry input file (0-based) */
    uint32_t orig_id;
    /* integer representation of element type of this atom */
    uint32_t type;
    /* string representation of element type of this atom */
    char name[9];
    /* position of this atom (3D space), in Angstroms (1E-10 m) */
    rvec x;
    /* velocity of this atom, in Angstroms / ps */
    rvec v;
} restart_atom;


/* Number of charge constraints to write: with fixed charges, one for every atom
 * (charges can come from the geometry file, which a restart does not read) */
static uint32_t Num_Charge_Constraints( reax_system const * const system,
        control_params const * const control )
{
    return control->charge_method == FIXED_CM ? system->N
        : system->num_molec_charge_constraints;
}


/* Atom range (1-based) and total charge of a charge constraint to write */
static void Get_Charge_Constraint( reax_system const * const system,
        control_params const * const control, uint32_t i, uint32_t * const range,
        double * const charge )
{
    if ( control->charge_method == FIXED_CM ) {
        range[0] = i + 1;
        range[1] = i + 1;
        *charge = system->atoms[i].q;
    } else {
        range[0] = system->molec_charge_constraint_ranges[2 * i];
        range[1] = system->molec_charge_constraint_ranges[2 * i + 1];
        *charge = system->molec_charge_constraints[i];
    }
}


/* Add a charge constraint read from a restart file */
static void Add_Charge_Constraint( reax_system * const system,
        uint32_t const * const range, double charge )
{
    const uint32_t n = system->num_molec_charge_constraints;
    uint32_t max;

    if ( n >= system->max_num_molec_charge_constraints ) {
        max = MAX( 2 * n, 64 );

        if ( system->max_num_molec_charge_constraints == 0 ) {
            system->molec_charge_constraints = smalloc( sizeof(real) * max,
                    __FILE__, __LINE__ );
            system->molec_charge_constraint_ranges = smalloc( sizeof(uint32_t) * 2 * max,
                    __FILE__, __LINE__ );
        } else {
            system->molec_charge_constraints = srealloc( system->molec_charge_constraints,
                    sizeof(real) * max, __FILE__, __LINE__ );
            system->molec_charge_constraint_ranges = srealloc(
                    system->molec_charge_constraint_ranges,
                    sizeof(uint32_t) * 2 * max, __FILE__, __LINE__ );
        }

        system->max_num_molec_charge_constraints = max;
    }

    system->molec_charge_constraint_ranges[2 * n] = range[0];
    system->molec_charge_constraint_ranges[2 * n + 1] = range[1];
    system->molec_charge_constraints[n] = charge;
    ++system->num_molec_charge_constraints;
}


static void Write_Binary_Restart( reax_system const * const system, control_params const * const control,
        simulation_data const * const data, static_storage const * const workspace )
{
    uint32_t i, num, range[2];
    double charge;
    char fname[MAX_STR];
    FILE *fres;
    reax_atom *p_atom;
    restart_header res_header;
    restart_atom res_data;

    snprintf( fname, MAX_STR, "%.*s.res%u", MAX_STR - 12, control->sim_name, data->step );
    fres = sfopen( fname, "wb", __FILE__, __LINE__ );

    res_header.step = data->step;
    res_header.N = system->N;
    res_header.T = data->therm.T;
    res_header.xi = data->therm.xi;
    res_header.v_xi = data->therm.v_xi;
    res_header.v_xi_old = data->therm.v_xi_old;
    res_header.G_xi = data->therm.G_xi;
    rtensor_Copy( res_header.box, system->box.box );
    fwrite( &res_header, sizeof(restart_header), 1, fres );

    for ( i = 0; i < system->N; ++i ) {
        p_atom = &system->atoms[i];

        res_data.orig_id = workspace->orig_id[i];
        res_data.type = p_atom->type;
        strncpy( res_data.name, p_atom->name, sizeof(res_data.name) - 1 );
        res_data.name[sizeof(res_data.name) - 1] = '\0';
        rvec_Copy( res_data.x, p_atom->x );
        rvec_Copy( res_data.v, p_atom->v );
        fwrite( &res_data, sizeof(restart_atom), 1, fres );
    }

    /* charge constraints (optional last part of the file) */
    num = Num_Charge_Constraints( system, control );
    if ( num > 0 ) {
        fwrite( &num, sizeof(uint32_t), 1, fres );
        for ( i = 0; i < num; ++i ) {
            Get_Charge_Constraint( system, control, i, range, &charge );
            fwrite( range, sizeof(uint32_t), 2, fres );
            fwrite( &charge, sizeof(double), 1, fres );
        }
    }

    sfclose( fres, __FILE__, __LINE__ );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "write restart - " );
#endif
}


void Read_Binary_Restart( const char * const fname, reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace )
{
    uint32_t i, num, range[2];
    double charge;
    FILE *fres;
    reax_atom *p_atom;
    restart_header res_header;
    restart_atom res_data;

    fres = sfopen( fname, "rb", __FILE__, __LINE__ );

    /* parse header of restart file */
    if ( fread( &res_header, sizeof(restart_header), 1, fres ) != 1 ) {
        fprintf( stderr, "[ERROR] reading restart file failed\n" \
                "  [INFO] reading header info\n" );
        exit( INVALID_INPUT );
    }

    data->prev_steps = res_header.step;
    data->therm.T = res_header.T;
    data->therm.xi = res_header.xi;
    data->therm.v_xi = res_header.v_xi;
    data->therm.v_xi_old = res_header.v_xi_old;
    data->therm.G_xi = res_header.G_xi;

    rvec_MakeZero( system->box.min );
    Update_Box( res_header.box, &system->box );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart step: %u\n", data->prev_steps );
    fprintf( stderr, "restart thermostat: %10.6f %10.6f %10.6f %10.6f %10.6f\n",
             data->therm.T, data->therm.xi,
             data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi );
    fprintf( stderr, "restart box:\n" );
    fprintf( stderr, "%9.5f %9.5f %9.5f\n%9.5f %9.5f %9.5f\n%9.5f %9.5f %9.5f\n",
             system->box.box[0][0], system->box.box[0][1], system->box.box[0][2],
             system->box.box[1][0], system->box.box[1][1], system->box.box[1][2],
             system->box.box[2][0], system->box.box[2][1], system->box.box[2][2] );
#endif

    if ( system->prealloc_allocated == FALSE || res_header.N > system->N_max ) {
        PreAllocate_Space( system, control, workspace,
                (int32_t) CEIL( SAFE_ZONE * res_header.N ) );
    }
    system->N = res_header.N;

    for ( i = 0; i < MAX_ATOM_ID; ++i ) {
        workspace->map_serials[i] = -1;
    }

    for ( i = 0; i < system->N; ++i ) {
        if ( fread( &res_data, sizeof(restart_atom), 1, fres ) != 1 ) {
            fprintf( stderr, "[ERROR] reading restart file failed\n" \
                    "  [INFO] reading atom info (%u entry)\n", i );
            exit( INVALID_INPUT );
        }

        workspace->orig_id[i] = res_data.orig_id;
        workspace->map_serials[res_data.orig_id] = i;

        p_atom = &system->atoms[i];
        p_atom->type = res_data.type;
        strncpy( p_atom->name, res_data.name, sizeof(p_atom->name) - 1 );
        p_atom->name[sizeof(p_atom->name) - 1] = '\0';
        rvec_Copy( p_atom->x, res_data.x );
        rvec_Copy( p_atom->v, res_data.v );
    }

    /* charge constraints (optional last part of the file) */
    system->num_molec_charge_constraints = 0;
    if ( fread( &num, sizeof(uint32_t), 1, fres ) == 1 ) {
        for ( i = 0; i < num; ++i ) {
            if ( fread( range, sizeof(uint32_t), 2, fres ) != 2
                    || fread( &charge, sizeof(double), 1, fres ) != 1 ) {
                fprintf( stderr, "[ERROR] reading restart file failed\n" \
                        "  [INFO] reading charge constraints (%u entry)\n", i );
                exit( INVALID_INPUT );
            }
            Add_Charge_Constraint( system, range, charge );
        }
    }

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "system->N: %u, i: %u\n", system->N, i );
#endif

    sfclose( fres, __FILE__, __LINE__ );

    data->step = data->prev_steps;
    /* target num. of MD sim. steps (nsteps)
     * is updated based on the number of steps in the previous run */
    control->nsteps += data->prev_steps;
}


static void Write_ASCII_Restart( reax_system const * const system, control_params const * const control,
        simulation_data const * const data, static_storage const * const workspace )
{
    uint32_t i, range[2];
    double charge;
    char fname[MAX_STR];
    FILE *fres;
    reax_atom *p_atom;

    snprintf( fname, MAX_STR, "%.*s.res%u", MAX_STR - 12, control->sim_name, data->step );
    fres = sfopen( fname, "w", __FILE__, __LINE__ );

    fprintf( fres, RESTART_HEADER,
             data->step, system->N, data->therm.T, data->therm.xi,
             data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi,
             system->box.box[0][0], system->box.box[0][1], system->box.box[0][2],
             system->box.box[1][0], system->box.box[1][1], system->box.box[1][2],
             system->box.box[2][0], system->box.box[2][1], system->box.box[2][2]);
    fflush( fres );

    for ( i = 0; i < system->N; ++i ) {
        p_atom = &system->atoms[i];
        fprintf( fres, RESTART_LINE,
                 workspace->orig_id[i], p_atom->type, p_atom->name,
                 p_atom->x[0], p_atom->x[1], p_atom->x[2],
                 p_atom->v[0], p_atom->v[1], p_atom->v[2] );
    }

    /* charge constraints (optional last part of the file) */
    for ( i = 0; i < Num_Charge_Constraints( system, control ); ++i ) {
        Get_Charge_Constraint( system, control, i, range, &charge );
        fprintf( fres, RESTART_CONSTRAINT, range[0], range[1], charge );
    }

    sfclose( fres, __FILE__, __LINE__ );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "write restart - " );
#endif
}


void Read_ASCII_Restart( const char * const fname, reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace )
{
    uint32_t i, n, range[2];
    double charge;
    FILE *fres;
    reax_atom *p_atom;

    fres = sfopen( fname, "r", __FILE__, __LINE__ );

    /* parse header of restart file */
    if ( fscanf( fres, READ_RESTART_HEADER,
                &data->prev_steps, &n, &data->therm.T, &data->therm.xi,
                &data->therm.v_xi, &data->therm.v_xi_old, &data->therm.G_xi,
                &system->box.box[0][0], &system->box.box[0][1], &system->box.box[0][2],
                &system->box.box[1][0], &system->box.box[1][1], &system->box.box[1][2],
                &system->box.box[2][0], &system->box.box[2][1], &system->box.box[2][2] ) != 16 ) {
        fprintf( stderr, "[ERROR] reading restart file failed\n" \
                 "  [INFO] reading header info\n" );
        exit( INVALID_INPUT );
    }

    rvec_MakeZero( system->box.min );
    Make_Consistent( &system->box );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart step: %u\n", data->prev_steps );
    fprintf( stderr, "restart thermostat: %10.6f %10.6f %10.6f %10.6f %10.6f\n",
             data->therm.T, data->therm.xi,
             data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi );
    fprintf( stderr, "restart box:\n" );
    fprintf( stderr, "%9.5f %9.5f %9.5f\n%9.5f %9.5f %9.5f\n%9.5f %9.5f %9.5f\n",
             system->box.box[0][0], system->box.box[0][1], system->box.box[0][2],
             system->box.box[1][0], system->box.box[1][1], system->box.box[1][2],
             system->box.box[2][0], system->box.box[2][1], system->box.box[2][2] );
#endif

    if ( system->prealloc_allocated == FALSE || n > system->N_max ) {
        PreAllocate_Space( system, control, workspace, (uint32_t) CEIL( SAFE_ZONE * n ) );
    }
    system->N = n;

    for ( i = 0; i < MAX_ATOM_ID; ++i ) {
        workspace->map_serials[i] = -1;
    }

    for ( i = 0; i < system->N; ++i ) {
        p_atom = &system->atoms[i];
        if ( fscanf( fres, READ_RESTART_LINE,
                    &workspace->orig_id[i], &p_atom->type, p_atom->name,
                    &p_atom->x[0], &p_atom->x[1], &p_atom->x[2],
                    &p_atom->v[0], &p_atom->v[1], &p_atom->v[2] ) != 9 ) {
            fprintf( stderr, "[ERROR] reading restart file failed\n" \
                    "  [INFO] reading atom info (%u entry)\n", i );
            exit( INVALID_INPUT );
        }
        workspace->map_serials[workspace->orig_id[i]] = i;
    }

    /* charge constraints (optional last part of the file) */
    system->num_molec_charge_constraints = 0;
    while ( fscanf( fres, READ_RESTART_CONSTRAINT, &range[0], &range[1], &charge ) == 3 ) {
        Add_Charge_Constraint( system, range, charge );
    }

    sfclose( fres, __FILE__, __LINE__ );

    data->step = data->prev_steps;
    /* target num. of MD sim. steps (nsteps)
     * is updated based on the number of steps in the previous run */
    control->nsteps += data->prev_steps;
}


void Write_Restart( reax_system const * const system, control_params const * const control,
        simulation_data const * const data, static_storage const * const workspace,
        output_controls const * const out_control )
{
    switch ( out_control->restart_format ) {
    case WRITE_ASCII:
        Write_ASCII_Restart( system, control, data, workspace );
        break;

    case WRITE_BINARY:
        Write_Binary_Restart( system, control, data, workspace );
        break;

    default:
        fprintf( stderr, "[ERROR] invalid restart format\n" );
        exit( INVALID_INPUT );
    }
}
