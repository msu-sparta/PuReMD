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

#include "restart.h"

#include "allocate.h"
#include "box.h"
#include "charge_groups.h"
#include "comm_tools.h"
#include "tool_box.h"
#include "vector.h"


void Write_Binary_Restart_File( reax_system *system, control_params *control,
        simulation_data *data, output_controls *out_control,
        mpi_datatypes *mpi_data )
{
    int i, me, np, cnt, top, ret, num;
    int *ranges;
    real *charges;
    double charge;
    char fname[MAX_STR];
    FILE *fres;
    restart_header res_header;
    restart_atom *buffer;
    reax_atom *p_atom;
    MPI_Status status;

    fres = NULL;
    me = system->my_rank;
    np = control->nprocs;

    if ( me == MASTER_NODE )
    {
        /* master handles the restart file */
        snprintf( fname, sizeof(fname), "%s.res%d", control->sim_name, data->step );
        fres = sfopen( fname, "wb", __FILE__, __LINE__ );

        /* master can write the header by itself */
        res_header.step = data->step;
        res_header.bigN = system->bigN;
        res_header.T = data->therm.T;
        res_header.xi = data->therm.xi;
        res_header.v_xi = data->therm.v_xi;
        res_header.v_xi_old = data->therm.v_xi_old;
        res_header.G_xi = data->therm.G_xi;
        rtensor_Copy( res_header.box, system->big_box.box );
        fwrite( &res_header, sizeof(restart_header), 1, fres );

        /* master needs to allocate space for all atoms */
        buffer = scalloc( system->bigN, sizeof(restart_atom), __FILE__, __LINE__ );
    }
    else
    {
        buffer = scalloc( system->n, sizeof(restart_atom), __FILE__, __LINE__ );
    }

    /* fill in the buffers */
    for ( i = 0 ; i < system->n; ++i )
    {
        p_atom = &system->my_atoms[i];
        buffer[i].orig_id = p_atom->orig_id;
        buffer[i].type = p_atom->type;
        strncpy( buffer[i].name, p_atom->name, sizeof(buffer[i].name) - 1 );
        buffer[i].name[sizeof(buffer[i].name) - 1] = '\0';
        rvec_Copy( buffer[i].x, p_atom->x );
        rvec_Copy( buffer[i].v, p_atom->v );
    }

    /* gather the buffers at the master node */
    if ( me != MASTER_NODE )
    {
        ret = MPI_Send( buffer, system->n, mpi_data->restart_atom_type, MASTER_NODE,
                  np * RESTART_ATOMS + me, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    else
    {
        top = system->n;
        for ( i = 0; i < np; ++i )
        {
            if ( i != MASTER_NODE )
            {
                ret = MPI_Recv( &buffer[top], system->bigN - top, mpi_data->restart_atom_type,
                          i, np * RESTART_ATOMS + i, MPI_COMM_WORLD, &status );
                Check_MPI_Error( ret, __FILE__, __LINE__ );
                MPI_Get_count( &status, mpi_data->restart_atom_type, &cnt );
                top += cnt;
            }
        }
    }

    num = Gather_Charge_Constraints( system, control, &ranges, &charges );

    /* master node dumps out the restart file */
    if ( me == MASTER_NODE )
    {
        fwrite( buffer, system->bigN, sizeof(restart_atom), fres );

        /* charge constraints (optional last part of the file) */
        if ( num > 0 )
        {
            fwrite( &num, sizeof(int), 1, fres );
            for ( i = 0; i < num; ++i )
            {
                charge = charges[i];
                fwrite( &ranges[2 * i], sizeof(int), 2, fres );
                fwrite( &charge, sizeof(double), 1, fres );
            }

            sfree( ranges, __FILE__, __LINE__ );
            sfree( charges, __FILE__, __LINE__ );
        }

        sfclose( fres, __FILE__, __LINE__ );
    }

    sfree( buffer, __FILE__, __LINE__ );
}


/* Order of the atom lines of an ASCII restart file: by atom number (first field) */
static int Compare_Restart_Lines( const void * const a, const void * const b )
{
    const long i = strtol( (char const *) a, NULL, 10 );
    const long j = strtol( (char const *) b, NULL, 10 );

    return (i > j) - (i < j);
}


void Write_Restart_File( reax_system *system, control_params *control,
        simulation_data *data, output_controls *out_control,
        mpi_datatypes *mpi_data )
{
    int i, me, np, buffer_len, buffer_req, cnt, ret, num;
    int *ranges;
    real *charges;
    char fname[MAX_STR], *line, *buffer;
    FILE *fres;
    reax_atom *p_atom;
    MPI_Status status;

    fres = NULL;
    line = smalloc( sizeof(char) * (RESTART_LINE_LEN + 1), __FILE__, __LINE__ );
    me = system->my_rank;
    np = control->nprocs;

    if ( me == MASTER_NODE )
    {
        snprintf( fname, sizeof(fname), "%s.res%d", control->sim_name, data->step );
        fres = sfopen( fname, "w", __FILE__, __LINE__ );

        /* write the header - only master writes it */
        fprintf( fres, RESTART_HEADER,
                 data->step, system->bigN, data->therm.T, data->therm.xi,
                 data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi,
                 system->big_box.box[0][0], system->big_box.box[0][1],
                 system->big_box.box[0][2],
                 system->big_box.box[1][0], system->big_box.box[1][1],
                 system->big_box.box[1][2],
                 system->big_box.box[2][0], system->big_box.box[2][1],
                 system->big_box.box[2][2]);
#if defined(DEBUG)
        fflush( fres );
#endif

        buffer_req = system->bigN * RESTART_LINE_LEN + 1;
    }
    else
    {
        buffer_req = system->n * RESTART_LINE_LEN + 1;
    }

    buffer = smalloc( sizeof(char) * buffer_req, __FILE__, __LINE__ );
    line[0] = '\0';
    buffer[0] = '\0';

    /* fill in the buffers */
    for ( i = 0 ; i < system->n; ++i )
    {
        p_atom = &system->my_atoms[i];

        sprintf( line, RESTART_LINE,
                 p_atom->orig_id, p_atom->type, p_atom->name,
                 p_atom->x[0], p_atom->x[1], p_atom->x[2],
                 p_atom->v[0], p_atom->v[1], p_atom->v[2] );

        strncpy( &buffer[i * RESTART_LINE_LEN], line, RESTART_LINE_LEN );
    }

    /* gather the buffers at the master node */
    if ( me != MASTER_NODE )
    {
        ret = MPI_Send( buffer, buffer_req - 1, MPI_CHAR, MASTER_NODE,
                np * RESTART_LINE_LEN + me, MPI_COMM_WORLD );
        Check_MPI_Error( ret, __FILE__, __LINE__ );
    }
    else
    {
        buffer_len = system->n * RESTART_LINE_LEN;
        for ( i = 0; i < np; ++i )
        {
            if ( i != MASTER_NODE )
            {
                ret = MPI_Recv( &buffer[buffer_len], buffer_req - buffer_len,
                        MPI_CHAR, i, np * RESTART_LINE_LEN + i, MPI_COMM_WORLD, &status );
                Check_MPI_Error( ret, __FILE__, __LINE__ );
                MPI_Get_count( &status, MPI_CHAR, &cnt );
                buffer_len += cnt;
            }
        }
        buffer[buffer_len] = '\0';
    }

    num = Gather_Charge_Constraints( system, control, &ranges, &charges );

    /* master node dumps out the restart file */
    if ( me == MASTER_NODE )
    {
        /* the charge constraints refer to atom numbers in this code, and to the order of
         * the atoms in the file in the shared memory code: make the two the same */
        if ( num > 0 )
        {
            qsort( buffer, system->bigN, RESTART_LINE_LEN, Compare_Restart_Lines );
        }

        fprintf( fres, "%s", buffer );

        /* charge constraints (optional last part of the file) */
        if ( num > 0 )
        {
            for ( i = 0; i < num; ++i )
            {
                fprintf( fres, RESTART_CONSTRAINT, ranges[2 * i], ranges[2 * i + 1],
                        charges[i] );
            }

            sfree( ranges, __FILE__, __LINE__ );
            sfree( charges, __FILE__, __LINE__ );
        }

        sfclose( fres, __FILE__, __LINE__ );
    }
    sfree( buffer, __FILE__, __LINE__ );
    sfree( line, __FILE__, __LINE__ );
}


void Count_Binary_Restart_Atoms( FILE *fres, reax_system *system )
{
    int i;
    restart_atom res_atom;

    system->n = 0;
    system->N = 0;

    for ( i = 0; i < system->bigN; i++ )
    {
        fread( &res_atom, sizeof(restart_atom), 1, fres );

        /* if the point is inside my_box, add it to my lists */
        Fit_to_Periodic_Box( &system->big_box, &res_atom.x );

        if ( is_Inside_Box( &system->my_box, res_atom.x ) == TRUE )
        {
            ++system->n;
        }
    }

    system->N = system->n;

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart: p%d@count atoms:\n", system->my_rank );
    fprintf( stderr, "p%d: bigN = %d\n", system->my_rank, system->bigN );
    fprintf( stderr, "p%d: n = %d\n", system->my_rank, system->n );
    fprintf( stderr, "p%d: N = %d\n\n", system->my_rank, system->N );
#endif
}


void Read_Binary_Restart_File( const char * const res_file, reax_system *system,
        control_params *control, simulation_data *data,
        storage *workspace, mpi_datatypes *mpi_data )
{
    int i, top, num, range[2];
    double charge;
    FILE *fres;
    restart_header res_header;
    restart_atom res_atom;
    reax_atom *p_atom;

    fres = sfopen( res_file, "rb", __FILE__, __LINE__ );

    /* first read the header lines */
    fread( &res_header, sizeof(restart_header), 1, fres );
    data->prev_steps = res_header.step;
    system->bigN = res_header.bigN;
    data->therm.T = res_header.T;
    data->therm.xi = res_header.xi;
    data->therm.v_xi = res_header.v_xi;
    data->therm.v_xi_old = res_header.v_xi_old;
    data->therm.G_xi = res_header.G_xi;

    Init_Box( res_header.box, &system->big_box );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart info: %d  %d %8.3f  %8.3f  %8.3f  %8.3f  %8.3f\n %15.5f%15.5f%15.5f\n %15.5f%15.5f%15.5f\n %15.5f%15.5f%15.5f\n",
             data->prev_steps, system->bigN, data->therm.T, data->therm.xi,
             data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi,
             system->big_box.box[0][0], system->big_box.box[0][1],
             system->big_box.box[0][2],
             system->big_box.box[1][0], system->big_box.box[1][1],
             system->big_box.box[1][2],
             system->big_box.box[2][0], system->big_box.box[2][1],
             system->big_box.box[2][2]);
#endif

    /* set up box, etc. */
    Setup_Environment( system, control, mpi_data );
    Count_Binary_Restart_Atoms( fres, system );
    PreAllocate_Space( system, control, workspace );

    system->total_H_atoms = 0;

    /* go back to the start of restart file */
    rewind( fres );
    fread( &res_header, sizeof(restart_header), 1, fres );

    /* process atoms */
    top = 0;
    for ( i = 0; i < system->bigN; ++i )
    {
        fread( &res_atom, sizeof(restart_atom), 1, fres );

        if ( system->reax_param.sbp[res_atom.type].p_hbond == H_ATOM )
        {
            ++(system->total_H_atoms);
        }

        /* if the point is inside my_box, add it to my lists */
        Fit_to_Periodic_Box( &system->big_box, &res_atom.x );
        
        if ( is_Inside_Box( &system->my_box, res_atom.x ) == TRUE )
        {
            /* store orig_id, type, name and coord info of the new atom */
            p_atom = &system->my_atoms[top];
            p_atom->orig_id = res_atom.orig_id;
            p_atom->type = res_atom.type;

            strncpy( p_atom->name, res_atom.name, sizeof(p_atom->name) - 1 );
            p_atom->name[sizeof(p_atom->name) - 1] = '\0';

            rvec_Copy( p_atom->x, res_atom.x );
            rvec_Copy( p_atom->v, res_atom.v );

#if defined(DEBUG_FOCUS)
            fprintf( stderr, "atom: id = %d, orig_id = %d, type = %d,"
                   " name = %8s, x = (%f, %f, %f), v = (%f, %f, %f)\n",
                    top, p_atom->orig_id, p_atom->type, p_atom->name,
                    p_atom->x[0], p_atom->x[1], p_atom->x[2],
                    p_atom->v[0], p_atom->v[1], p_atom->v[2] );
            fflush( stderr );
#endif

            top++;
        }
    }

    /* charge constraints (optional last part of the file) */
    if ( fread( &num, sizeof(int), 1, fres ) == 1 )
    {
        for ( i = 0; i < num; ++i )
        {
            if ( fread( range, sizeof(int), 2, fres ) != 2
                    || fread( &charge, sizeof(double), 1, fres ) != 1 )
            {
                fprintf( stderr, "[ERROR] reading the charge constraints of the restart file failed"
                        " (entry %d). Terminating...\n", i );
                MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
            }

            Add_Charge_Constraint( system, range[0], range[1], charge );
        }
    }

    sfclose( fres, __FILE__, __LINE__ );

    data->step = data->prev_steps;
    /* nsteps is updated based on the number of steps in the previous run */
    control->nsteps += data->prev_steps;
}


void Count_Restart_Atoms( FILE *fres, reax_system *system )
{
    int i, orig_id_temp, type_temp;
    char name_temp[8];
    rvec x_temp, v_temp;

    i = 0;
    system->n = 0;
    system->N = 0;

    for ( i = 0; i < system->bigN; i++)
    {
        fscanf( fres, READ_RESTART_LINE,
                &orig_id_temp, &type_temp, name_temp,
                &x_temp[0], &x_temp[1], &x_temp[2],
                &v_temp[0], &v_temp[1], &v_temp[2] );

        Fit_to_Periodic_Box( &system->big_box, &x_temp );

        /* if the point is inside my_box, add it to my lists */
        if ( is_Inside_Box(&(system->my_box), x_temp) )
        {
            ++system->n;
        }
    }
    system->N = system->n;

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart: p%d@count atoms:\n", system->my_rank );
    fprintf( stderr, "p%d: bigN = %d\n", system->my_rank, system->bigN );
    fprintf( stderr, "p%d: n = %d\n", system->my_rank, system->n );
    fprintf( stderr, "p%d: N = %d\n\n", system->my_rank, system->N );
#endif
}


void Read_Restart_File( const char * const res_file, reax_system *system,
        control_params *control, simulation_data *data,
        storage *workspace, mpi_datatypes *mpi_data )
{
    int i, c, top, range[2];
    double charge;
    FILE *fres;
    char *s, **tmp;
    int orig_id_temp, type_temp;
    char name_temp[8];
    rvec x_temp, v_temp;
    rtensor box;

    fres = sfopen( res_file, "r", __FILE__, __LINE__ );

    s = smalloc( sizeof(char) * MAX_LINE, __FILE__, __LINE__ );
    tmp = smalloc( sizeof(char*) * MAX_TOKENS, __FILE__, __LINE__ );
    for ( i = 0; i < MAX_TOKENS; i++ )
    {
        tmp[i] = smalloc( sizeof(char) * MAX_LINE, __FILE__, __LINE__ );
    }

    /* read first header lines */
    fgets( s, MAX_LINE, fres );
    c = Tokenize( s, &tmp, MAX_LINE );

    if ( c != 7 )
    {
        fprintf( stderr, "[ERROR] invalid format in restart file! terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    data->prev_steps = atoi(tmp[0]);
    system->bigN = atoi(tmp[1]);
    data->therm.T = atof(tmp[2]);
    data->therm.xi = atof(tmp[3]);
    data->therm.v_xi = atof(tmp[4]);
    data->therm.v_xi_old = atof(tmp[5]);
    data->therm.G_xi = atof(tmp[6]);

    /* read box lines */
    fgets( s, MAX_LINE, fres );
    c = Tokenize( s, &tmp, MAX_LINE );

    if ( c != 3 )
    {
        fprintf( stderr, "[ERROR] invalid format in restart file! terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    box[0][0] = atof(tmp[0]);
    box[0][1] = atof(tmp[1]);
    box[0][2] = atof(tmp[2]);
    fgets( s, MAX_LINE, fres );
    c = Tokenize( s, &tmp, MAX_LINE );
    if ( c != 3 )
    {
        fprintf( stderr, "[ERROR] invalid format in restart file! terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }
    box[1][0] = atof(tmp[0]);
    box[1][1] = atof(tmp[1]);
    box[1][2] = atof(tmp[2]);
    fgets( s, MAX_LINE, fres );
    c = Tokenize( s, &tmp, MAX_LINE );

    if ( c != 3 )
    {
        fprintf( stderr, "[ERROR] invalid format in restart file! terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    box[2][0] = atof(tmp[0]);
    box[2][1] = atof(tmp[1]);
    box[2][2] = atof(tmp[2]);
    Init_Box( box, &system->big_box );

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "restart info: %d  %d %8.3f  %8.3f  %8.3f  %8.3f  %8.3f\n %15.5f%15.5f%15.5f\n %15.5f%15.5f%15.5f\n %15.5f%15.5f%15.5f\n",
             data->prev_steps, system->bigN, data->therm.T, data->therm.xi,
             data->therm.v_xi, data->therm.v_xi_old, data->therm.G_xi,
             system->big_box.box[0][0], system->big_box.box[0][1],
             system->big_box.box[0][2],
             system->big_box.box[1][0], system->big_box.box[1][1],
             system->big_box.box[1][2],
             system->big_box.box[2][0], system->big_box.box[2][1],
             system->big_box.box[2][2]);
#endif

    /* set up the simulation envirionment */
    Setup_Environment( system, control, mpi_data );
    Count_Restart_Atoms( fres, system );
    PreAllocate_Space( system, control, workspace );

    system->total_H_atoms = 0;

    /* go back to the start of file to read actual atom info */
    rewind( fres );
    for ( i = 0; i < 4; i++ )
    {
        fgets( s, MAX_LINE, fres );
    }

    /* process atoms */
    top = 0;
    for ( i = 0; i < system->bigN; ++i )
    {
        fgets( s, MAX_LINE, fres );
        c = Tokenize( s, &tmp, MAX_LINE );

        if ( c != 9 )
        {
            fprintf( stderr, "[ERROR] invalid format in restart file! terminating...\n" );
            MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
        }

        orig_id_temp = atoi(tmp[0]);
        type_temp = atoi(tmp[1]);
        strncpy( name_temp, tmp[2], sizeof(name_temp) - 1 );
        name_temp[sizeof(name_temp) - 1] = '\0';
        x_temp[0] = atof(tmp[3]);
        x_temp[1] = atof(tmp[4]);
        x_temp[2] = atof(tmp[5]);
        v_temp[0] = atof(tmp[6]);
        v_temp[1] = atof(tmp[7]);
        v_temp[2] = atof(tmp[8]);

        if ( system->reax_param.sbp[type_temp].p_hbond == H_ATOM )
        {
            ++(system->total_H_atoms);
        }

        Fit_to_Periodic_Box( &system->big_box, &x_temp );

        if ( is_Inside_Box( &system->my_box, x_temp ) )
        {
            /* store orig_id, type, name and coord info of the new atom */
            system->my_atoms[top].orig_id = orig_id_temp;
            system->my_atoms[top].type = type_temp;
            strncpy( system->my_atoms[top].name, name_temp, sizeof(system->my_atoms[top].name) - 1 );
            system->my_atoms[top].name[sizeof(system->my_atoms[top].name) - 1] = '\0';
            rvec_Copy( system->my_atoms[top].x, x_temp );
            rvec_Copy( system->my_atoms[top].v, v_temp );
            top++;
        }
    }

    /* charge constraints (optional last part of the file) */
    while ( fscanf( fres, READ_RESTART_CONSTRAINT, &range[0], &range[1], &charge ) == 3 )
    {
        Add_Charge_Constraint( system, range[0], range[1], charge );
    }

    sfclose( fres, __FILE__, __LINE__ );

    /* free memory allocations at the top */
    for ( i = 0; i < MAX_TOKENS; i++ )
    {
        sfree( tmp[i], __FILE__, __LINE__ );
    }
    sfree( tmp, __FILE__, __LINE__ );
    sfree( s, __FILE__, __LINE__ );

    data->step = data->prev_steps;
    /* nsteps is updated based on the number of steps in the previous run */
    control->nsteps += data->prev_steps;
}
