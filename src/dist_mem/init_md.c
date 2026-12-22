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

#if defined(PURE_REAX)
  #include "init_md.h"

  #include "allocate.h"
  #include "box.h"
  #include "charge_groups.h"
  #include "comm_tools.h"
  #include "control.h"
  #include "forces.h"
  #include "grid.h"
  #include "integrate.h"
  #include "io_tools.h"
  #include "list.h"
  #include "lookup.h"
  #include "neighbors.h"
  #include "random.h"
  #include "reset_tools.h"
  #include "system_props.h"
  #include "tool_box.h"
  #include "vector.h"
#elif defined(LAMMPS_REAX)
  #include "reax_init_md.h"

  #include "reax_allocate.h"
  #include "reax_forces.h"
  #include "reax_io_tools.h"
  #include "reax_list.h"
  #include "reax_lookup.h"
  #include "reax_reset_tools.h"
  #include "reax_system_props.h"
  #include "reax_tool_box.h"
  #include "reax_vector.h"
#endif

#include "smooth.h"

#include <stddef.h>


#if defined(PURE_REAX)
/************************ initialize system ************************/
static void Reposition_Atoms( reax_system * const system, control_params * const control,
        simulation_data * const data, mpi_datatypes * const mpi_data )
{
    int i;
    rvec dx;

    /* reposition atoms */
    /* fit atoms to periodic box */
    if ( control->reposition_atoms == 0 )
    {
        rvec_MakeZero( dx );
    }
    /* put center of mass to center */
    else if ( control->reposition_atoms == 1 )
    {
        rvec_Scale( dx, 0.5, system->big_box.box_norms );
        rvec_ScaledAdd( dx, -1.0, data->xcm );
    }
    /* put center of mass to origin */
    else if ( control->reposition_atoms == 2 )
    {
        rvec_Scale( dx, -1.0, data->xcm );
    }
    else
    {
        fprintf( stderr, "[ERROR] p%d: Reposition_Atoms: invalid option (%d)\n",
              system->my_rank, control->reposition_atoms );
        MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
    }

    for ( i = 0; i < system->n; ++i )
    {
//        Inc_on_T3_Gen( system->my_atoms[i].x, dx, &system->big_box );
        rvec_Add( system->my_atoms[i].x, dx );
    }
}



void Generate_Initial_Velocities( reax_system * const system,
        control_params * const control, real T )
{
    int i;
    real m, scale, norm;

    if ( T <= 0.1 || control->random_vel == FALSE )
    {
        /* warnings if conflicts between initial temperature and control file parameter */
        if ( control->random_vel == TRUE )
        {
            fprintf( stderr, "[ERROR] conflicting control file parameters\n" );
            fprintf( stderr, "[INFO] random_vel = 1 and small initial temperature (t_init = %f)\n", T );
            fprintf( stderr, "[INFO] set random_vel = 0 to resolve this (atom initial velocites set to zero)\n" );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        }
        else if ( T > 0.1 )
        {
            fprintf( stderr, "[ERROR] conflicting control file paramters\n" );
            fprintf( stderr, "[INFO] random_vel = 0 and large initial temperature (t_init = %f)\n", T );
            fprintf( stderr, "[INFO] set random_vel = 1 to resolve this (random atom initial velocites according to t_init)\n" );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        }

        for ( i = 0; i < system->n; i++ )
        {
            rvec_MakeZero( system->my_atoms[i].v );
        }
    }
    else
    {
        if ( T <= 0.0 )
        {
            fprintf( stderr, "[ERROR] random atom initial velocities specified with invalid temperature (%f). Terminating...\n",
                  T );
            MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );
        }

        Randomize( );

        for ( i = 0; i < system->n; i++ )
        {
            rvec_Random( system->my_atoms[i].v );

            norm = rvec_Norm_Sqr( system->my_atoms[i].v );
            m = system->reax_param.sbp[ system->my_atoms[i].type ].mass;
            scale = SQRT( m * norm / (3.0 * K_B * T) );

            rvec_Scale( system->my_atoms[i].v, 1.0 / scale, system->my_atoms[i].v );
        }
    }
}


void Init_System( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        mpi_datatypes * const mpi_data )
{
    int i;
    reax_atom *atom;

    Setup_New_Grid( system, control, MPI_COMM_WORLD );

    /* since all processors read in all atoms and select their local atoms
     * intially, no local atoms comm needed and just bin local atoms */
    Bin_My_Atoms( system, workspace );
    Reorder_My_Atoms( system );

    system->N = SendRecv( system, mpi_data, mpi_data->boundary_atom_type,
            &Count_Boundary_Atoms, &Sort_Boundary_Atoms,
            &Unpack_Exchange_Message, TRUE );

    system->total_cap = MAX( (int) CEIL( system->N * SAFE_ZONE ), MIN_CAP );

    Bin_Boundary_Atoms( system );
#if defined(NEUTRAL_TERRITORY)
    Estimate_NT_Atoms( system, mpi_data );
#endif

    system->num_H_atoms = 0;
    if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 )
    {
        for ( i = 0; i < system->N; ++i )
        {
            atom = &system->my_atoms[i];

            if ( system->reax_param.sbp[atom->type].p_hbond == H_ATOM )
            {
                atom->Hindex = system->num_H_atoms;
                ++(system->num_H_atoms);
            }
            else
            {
                atom->Hindex = -1;
            }
        }
    }

    /* list management */
    system->far_nbrs = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );
    system->max_far_nbrs = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );

    system->bonds = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );
    system->max_bonds = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );

    system->hbonds = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );
    system->max_hbonds = smalloc( sizeof(int) * system->total_cap,
            __FILE__, __LINE__ );

    system->cm_entries = smalloc( sizeof(int) * system->local_cap,
            __FILE__, __LINE__ );
    system->max_cm_entries = smalloc( sizeof(int) * system->local_cap,
            __FILE__, __LINE__ );
    
#if defined(DEBUG_FOCUS)
    fprintf( stderr, "p%d: n=%d, local_cap=%d\n",
             system->my_rank, system->n, system->local_cap );
    fprintf( stderr, "p%d: N=%d, total_cap=%d\n",
             system->my_rank, system->N, system->total_cap );
    fprintf( stderr, "p%d: num_H_atoms=%d\n",
             system->my_rank, system->num_H_atoms );
#endif

    Compute_Total_Mass( system, data, mpi_data->comm_mesh3D );

    Compute_Center_of_Mass( system, data, mpi_data, mpi_data->comm_mesh3D );

//    Reposition_Atoms( system, control, data, mpi_data );

    /* initialize velocities so that desired init T can be attained */
    if ( control->restart == FALSE
            || (control->restart == TRUE && control->random_vel == TRUE) )
    {
        Generate_Initial_Velocities( system, control, control->T_init );
    }

    Compute_Kinetic_Energy( system, data, mpi_data->comm_mesh3D );
}


/************************ initialize simulation data ************************/
void Init_Simulation_Data( reax_system * const system, control_params * const control,
        simulation_data * const data, mpi_datatypes * const mpi_data )
{
    data->my_en = smalloc( sizeof(real) * E_N, __FILE__, __LINE__ );
    data->sys_en = smalloc( sizeof(real) * E_N, __FILE__, __LINE__ );

    Reset_Simulation_Data( data );
    Reset_Timing( &data->timing );

    if ( !control->restart )
    {
        data->step = 0;
        data->prev_steps = 0;
    }

    switch ( control->ensemble )
    {
    case NVE:
        data->N_f = 3 * system->bigN;
        control->Evolve = &Velocity_Verlet_NVE;
        control->virial = 0;
        break;

    case bNVT:
        data->N_f = 3 * system->bigN;
        control->Evolve = &Velocity_Verlet_Berendsen_NVT;
        control->virial = 0;
        break;

    case nhNVT:
        data->N_f = 3 * system->bigN + 1;
        control->Evolve = &Velocity_Verlet_Nose_Hoover_NVT_Klein;
        control->virial = 0;
        /* the state of the thermostat is set after the switch, its force once the
         * kinetic energy of step 0 is known (Init_Nose_Hoover_Thermostat) */
        break;

    /* Semi-Isotropic NPT */
    case sNPT:
        data->N_f = 3 * system->bigN + 4;
        control->Evolve = &Velocity_Verlet_Berendsen_NPT;
        control->virial = 1;
        if ( !control->restart )
        {
            Reset_Pressures( data );
        }
        break;

    /* Isotropic NPT */
    case iNPT:
        data->N_f = 3 * system->bigN + 2;
        control->Evolve = &Velocity_Verlet_Berendsen_NPT;
        control->virial = 1;
        if ( !control->restart )
        {
            Reset_Pressures( data );
        }
        break;

    /* Anisotropic NPT */
    case NPT:
        fprintf( stderr, "[ERROR] p%d: Init_Simulation_Data: option not yet implemented (anisotropic NPT ensemble)\n",
              system->my_rank );
        MPI_Abort( MPI_COMM_WORLD,  INVALID_INPUT );

        data->N_f = 3 * system->bigN + 9;
        control->Evolve = &Velocity_Verlet_Berendsen_NPT;
        control->virial = 1;
//        if( !control->restart )
//        {
//            data->therm.G_xi = control->Tau_T
//                * (2.0 * data->my_en[E_KIN] - data->N_f * K_B * control->T );
//            data->therm.v_xi = data->therm.G_xi * control->dt;
//            data->iso_bar.eps = (1.0 / 3.0) * LOG(system->box.volume);
//            data->inv_W = 1.0
//                / ( data->N_f * K_B * control->T * SQR(control->Tau_P) );
//            Compute_Pressure( system, control, data, out_control );
//        }
        break;

    default:
        fprintf( stderr, "[ERROR] p%d: Init_Simulation_Data: ensemble not recognized\n",
              system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    /* State of the Nose-Hoover thermostat. A new run starts with the thermostat at
     * rest, and so does a restart that draws new velocities. A Nose-Hoover run that
     * continues from a restart file keeps the state that Read_Restart_File and
     * Read_Binary_Restart_File took from the file. The force G_xi is set when the
     * kinetic energy of step 0 is known (Init_Nose_Hoover_Thermostat). */
    if ( control->ensemble != nhNVT || !control->restart || control->random_vel )
    {
        data->therm.xi = 0.0;
        data->therm.v_xi = 0.0;
        data->therm.v_xi_old = 0.0;
    }
    data->therm.G_xi = 0.0;
}


#elif defined(LAMMPS_REAX)
void Init_System( reax_system * const system )
{
    system->big_box.V = 0.0;
    system->big_box.box_norms[0] = 0.0;
    system->big_box.box_norms[1] = 0.0;
    system->big_box.box_norms[2] = 0.0;

    system->local_cap = (int) CEIL( system->n * SAFE_ZONE );
    system->total_cap = (int) CEIL( system->N * SAFE_ZONE );

    system->far_nbrs = NULL;
    system->max_far_nbrs = NULL;
    system->bonds = NULL;
    system->max_bonds = NULL;
    system->hbonds = NULL;
    system->max_hbonds = NULL;
    system->cm_entries = NULL;
    system->max_cm_entries = NULL;

#if defined(DEBUG_FOCUS)
    fprintf( stderr, "p%d: local_cap=%d total_cap=%d\n",
             system->my_rank, system->local_cap, system->total_cap );
#endif

    Reallocate_System_Part1( system, system->local_cap );
    Reallocate_System_Part2( system, 0, system->total_cap );
}


void Init_Simulation_Data( reax_system * const system, control_params * const control,
        simulation_data * const data )
{
    data->my_en = smalloc( sizeof(real) * E_N, __FILE__, __LINE__ );
    data->sys_en = smalloc( sizeof(real) * E_N, __FILE__, __LINE__ );

    Reset_Simulation_Data( data );
    Reset_Timing( &data->timing );

    //if( !control->restart )
    data->step = 0;
    data->prev_steps = 0;
}
#endif


/************************ initialize workspace ************************/
/* compute the coefficients of the 7-th order polynomial taper function
 * and of its derivative
 *
 * swa, swb: lower and upper taper radius
 * tap_coef: coefficients of the taper function (TAPER_COEF_SIZE entries)
 * dtap_coef: coefficients of its derivative (DTAPER_COEF_SIZE entries) */
void Set_Taper_Coefficients( real swa, real swb, real * const tap_coef,
        real * const dtap_coef )
{
    real d1, d7;
    real swa2, swa3;
    real swb2, swb3;

    d1 = swb - swa;
    d7 = SEVENTH( d1 );
    swa2 = SQR( swa );
    swa3 = CUBE( swa );
    swb2 = SQR( swb );
    swb3 = CUBE( swb );

    tap_coef[7] =  20.0 / d7;
    tap_coef[6] = -70.0 * (swa + swb) / d7;
    tap_coef[5] =  84.0 * (swa2 + 3.0 * swa * swb + swb2) / d7;
    tap_coef[4] = -35.0 * (swa3 + 9.0 * swa2 * swb + 9.0 * swa * swb2 + swb3 ) / d7;
    tap_coef[3] = 140.0 * (swa3 * swb + 3.0 * swa2 * swb2 + swa * swb3 ) / d7;
    tap_coef[2] = -210.0 * (swa3 * swb2 + swa2 * swb3) / d7;
    tap_coef[1] = 140.0 * swa3 * swb3 / d7;
    tap_coef[0] = (-35.0 * swa3 * swb2 * swb2 + 21.0 * swa2 * swb3 * swb2
            - 7.0 * swa * swb3 * swb3 + swb3 * swb3 * swb ) / d7;

    dtap_coef[6] = 7.0 * tap_coef[7];
    dtap_coef[5] = 6.0 * tap_coef[6];
    dtap_coef[4] = 5.0 * tap_coef[5];
    dtap_coef[3] = 4.0 * tap_coef[4];
    dtap_coef[2] = 3.0 * tap_coef[3];
    dtap_coef[1] = 2.0 * tap_coef[2];
    dtap_coef[0] = tap_coef[1];
}


/* initialize coefficients of taper function and its derivative */
void Init_Taper( control_params const * const control,  storage * const workspace,
        mpi_datatypes * const mpi_data )
{
    const real swa = control->nonb_low;
    const real swb = control->nonb_cut;

    if ( FABS( swa ) > 0.01 )
    {
        fprintf( stderr, "[WARNING] non-zero lower Taper-radius cutoff in force field parameters (%f)\n", swa );
    }

    if ( swb < 0.0 )
    {
        fprintf( stderr, "[ERROR] negative upper Taper-radius cutoff in force field parameters (%f)\n", swb );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }
    else if ( swb < 5.0 )
    {
        fprintf( stderr, "[WARNING] very low Taper-radius cutoff in force field parameters (%f)\n", swb );
    }

    Set_Taper_Coefficients( swa, swb, workspace->tap_coef, workspace->dtap_coef );
}


void Init_Workspace( reax_system * const system, control_params * const control,
        storage * const workspace, mpi_datatypes * const mpi_data )
{
    Allocate_Workspace_Part1( system, control, workspace, system->local_cap );
    Allocate_Workspace_Part2( system, control, workspace, system->total_cap );

    /* one-off allocations (not to be rerun after reneighboring)
     * and not needed earlier during input file parsing (in PreAllocate_Space) */
    workspace->tap_coef = smalloc( sizeof(real) * TAPER_COEF_SIZE, __FILE__, __LINE__ );
    workspace->dtap_coef = smalloc( sizeof(real) * DTAPER_COEF_SIZE, __FILE__, __LINE__ );

    workspace->realloc[RE_FAR_NBRS] = FALSE;
    workspace->realloc[RE_CM] = FALSE;
    workspace->realloc[RE_HBONDS] = FALSE;
    workspace->realloc[RE_BONDS] = FALSE;
    workspace->realloc[RE_THBODY] = FALSE;
    workspace->realloc[RE_GCELL_ATOMS] = 0;

    if ( control->cm_solver_pre_comp_type == SAI_PC )
    {
        workspace->H_spar_patt.allocated = FALSE;
        workspace->H_spar_patt_full.allocated = FALSE;
        workspace->H_app_inv.allocated = FALSE;
    }

    Reset_Workspace( system, workspace );

    Init_Taper( control, workspace, mpi_data );
}


/* Setup communication data structures
 * */
void Init_MPI_Datatypes( reax_system * const system, storage * const workspace,
        mpi_datatypes * const mpi_data )
{
    int i, ret, block[12];
    MPI_Aint disp[12], base, lb, extent;
    MPI_Datatype type[12], temp_type;
    mpi_atom m_sample[1] = {};
    boundary_atom b_sample[1] = {};
    restart_atom r_sample[1] = {};

    /* mpi_atom */
    block[0] = 1;
    block[1] = 1;
    block[2] = 1;
    block[3] = 1;
    block[4] = 1;
    block[5] = sizeof(m_sample[0].name) / sizeof(char);
    block[6] = 3;
    block[7] = 3;
    block[8] = 3;
    block[9] = 1;
    block[10] = 4;
    block[11] = 4;

    MPI_Get_address( &m_sample[0], &base );
    MPI_Get_address( &m_sample[0].orig_id, &disp[0] );
    MPI_Get_address( &m_sample[0].imprt_id, &disp[1] );
    MPI_Get_address( &m_sample[0].type, &disp[2] );
    MPI_Get_address( &m_sample[0].num_bonds, &disp[3] );
    MPI_Get_address( &m_sample[0].num_hbonds, &disp[4] );
    MPI_Get_address( &m_sample[0].name, &disp[5] );
    MPI_Get_address( &m_sample[0].x, &disp[6] );
    MPI_Get_address( &m_sample[0].v, &disp[7] );
    MPI_Get_address( &m_sample[0].f_old, &disp[8] );
    MPI_Get_address( &m_sample[0].q, &disp[9] );
    MPI_Get_address( &m_sample[0].s, &disp[10] );
    MPI_Get_address( &m_sample[0].t, &disp[11] );
    for ( i = 0; i < 12; ++i )
    {
        disp[i] = MPI_Aint_diff( disp[i], base );
    }

    type[0] = MPI_INT;
    type[1] = MPI_INT;
    type[2] = MPI_INT;
    type[3] = MPI_INT;
    type[4] = MPI_INT;
    type[5] = MPI_CHAR;
    type[6] = MPI_DOUBLE;
    type[7] = MPI_DOUBLE;
    type[8] = MPI_DOUBLE;
    type[9] = MPI_DOUBLE;
    type[10] = MPI_DOUBLE;
    type[11] = MPI_DOUBLE;

    ret = MPI_Type_create_struct( 12, block, disp, type, &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    /* account for struct padding after members */
    ret = MPI_Type_create_resized( temp_type, 0, sizeof(mpi_atom),
            &mpi_data->mpi_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_commit( &mpi_data->mpi_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* boundary_atom */
    block[0] = 1;
    block[1] = 1;
    block[2] = 1;
    block[3] = 1;
    block[4] = 1;
    block[5] = 3;
    block[6] = 1;

    MPI_Get_address( &b_sample[0], &base );
    MPI_Get_address( &b_sample[0].orig_id, &disp[0] );
    MPI_Get_address( &b_sample[0].imprt_id, &disp[1] );
    MPI_Get_address( &b_sample[0].type, &disp[2] );
    MPI_Get_address( &b_sample[0].num_bonds, &disp[3] );
    MPI_Get_address( &b_sample[0].num_hbonds, &disp[4] );
    MPI_Get_address( &b_sample[0].x, &disp[5] );
    MPI_Get_address( &b_sample[0].q, &disp[6] );
    for ( i = 0; i < 7; ++i )
    {
        disp[i] = MPI_Aint_diff( disp[i], base );
    }

    type[0] = MPI_INT;
    type[1] = MPI_INT;
    type[2] = MPI_INT;
    type[3] = MPI_INT;
    type[4] = MPI_INT;
    type[5] = MPI_DOUBLE;
    type[6] = MPI_DOUBLE;

    ret = MPI_Type_create_struct( 7, block, disp, type, &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    /* account for struct padding after members */
    ret = MPI_Type_create_resized( temp_type, 0, sizeof(boundary_atom),
            &mpi_data->boundary_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_commit( &mpi_data->boundary_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* mpi_rvec */
    ret = MPI_Type_contiguous( 3, MPI_DOUBLE, &mpi_data->mpi_rvec );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_commit( &mpi_data->mpi_rvec );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* mpi_rvec2 */
    ret = MPI_Type_contiguous( 2, MPI_DOUBLE, &mpi_data->mpi_rvec2 );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_commit( &mpi_data->mpi_rvec2 );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    /* restart_atom */
    block[0] = 1;
    block[1] = 1 ;
    block[2] = sizeof(r_sample[0].name) / sizeof(char);
    block[3] = 3;
    block[4] = 3;

    MPI_Get_address( &r_sample[0], &base );
    MPI_Get_address( &r_sample[0].orig_id, &disp[0] );
    MPI_Get_address( &r_sample[0].type, &disp[1] );
    MPI_Get_address( &r_sample[0].name, &disp[2] );
    MPI_Get_address( &r_sample[0].x, &disp[3] );
    MPI_Get_address( &r_sample[0].v, &disp[4] );
    for ( i = 0; i < 5; ++i )
    {
        disp[i] = MPI_Aint_diff( disp[i], base );
    }

    type[0] = MPI_INT;
    type[1] = MPI_INT;
    type[2] = MPI_CHAR;
    type[3] = MPI_DOUBLE;
    type[4] = MPI_DOUBLE;

    ret = MPI_Type_create_struct( 5, block, disp, type, &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    /* account for struct padding after members */
    ret = MPI_Type_create_resized( temp_type, 0, sizeof(restart_atom),
            &mpi_data->restart_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_commit( &mpi_data->restart_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &temp_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    mpi_data->in1_buffer = NULL;
    mpi_data->in1_buffer_size = 0;
    mpi_data->in2_buffer = NULL;
    mpi_data->in2_buffer_size = 0;

    for ( i = 0; i < MAX_NBRS; ++i )
    {
        mpi_data->out_buffers[i].cnt = 0;
        mpi_data->out_buffers[i].index = NULL;
        mpi_data->out_buffers[i].index_size = 0;
        mpi_data->out_buffers[i].out_atoms = NULL;
        mpi_data->out_buffers[i].out_atoms_size = 0;
    }

#if defined(NEUTRAL_TERRITORY)
    for ( i = 0; i < MAX_NT_NBRS; ++i )
    {
        mpi_data->in_nt_buffer[i] = NULL;
    }

    for ( i = 0; i < MAX_NT_NBRS; ++i )
    {
        mpi_data->out_nt_buffers[i].cnt = 0;
        mpi_data->out_nt_buffers[i].index = NULL;
        mpi_data->out_nt_buffers[i].index_size = 0;
        mpi_data->out_nt_buffers[i].out_atoms = NULL;
        mpi_data->out_nt_buffers[i].out_atoms_size = 0;
    }
#endif
}


/* Allocate and initialize lists
 * */
void Init_Lists( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        mpi_datatypes * const mpi_data )
{
    int ret, far_nbr_list_format, cm_format, matrix_dim;

    if ( control->cm_solver_pre_comp_type == SAI_PC )
    {
        far_nbr_list_format = FULL_LIST;
        cm_format = SYM_FULL_MATRIX;
    }
    else
    {
#if defined(NEUTRAL_TERRITORY)
        far_nbr_list_format = FULL_LIST;
        cm_format = SYM_HALF_MATRIX;
#else
        far_nbr_list_format = HALF_LIST;
        cm_format = SYM_HALF_MATRIX;
#endif
    }

    Estimate_Num_Neighbors( system, control, data, far_nbr_list_format );

    Make_List( system->total_cap, system->total_far_nbrs, TYP_FAR_NEIGHBOR,
            far_nbr_list_format, lists[FAR_NBRS] );
    Init_List_Indices( lists[FAR_NBRS], system->max_far_nbrs );

    ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );
    if ( ret != SUCCESS )
    {
        fprintf( stderr, "[ERROR] p%d: failed to generate neighbor lists. Terminating...\n", system->my_rank );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }

    Estimate_Storages( system, control, lists, workspace, TRUE, TRUE,
            &matrix_dim, cm_format );
    
#if defined(NEUTRAL_TERRITORY)
    Allocate_Matrix( &workspace->H, matrix_dim, system->local_cap, system->total_cm_entries, cm_format );
#else
    Allocate_Matrix( &workspace->H, system->n, system->local_cap, system->total_cm_entries, cm_format );
#endif
    Init_Matrix_Row_Indices( &workspace->H, system->max_cm_entries );

    if ( control->hbond_cut > 0.0 )
    {
        Make_List( system->total_cap, system->total_hbonds, TYP_HBOND,
                HALF_LIST, lists[HBONDS] );
        Init_List_Indices( lists[HBONDS], system->max_hbonds );
    }

    Make_List( system->total_cap, system->total_bonds, TYP_BOND,
            HALF_LIST, lists[BONDS] );
    Init_List_Indices( lists[BONDS], system->max_bonds );

    Make_List( system->total_bonds, system->total_thbodies, TYP_THREE_BODY,
            HALF_LIST, lists[THREE_BODIES] );

#if defined(TEST_FORCES)
    Make_List( system->total_cap, system->total_bonds * 8, TYP_DDELTA,
            HALF_LIST, lists[DDELTAS] );
    Make_List( system->total_bonds, system->total_bonds * 50, TYP_DBO,
            HALF_LIST, lists[DBOS] );
#endif
}


/* reaxff_smooth 2 changes the potential of force fields fitted to canonical
 * ReaxFF (smooth.h) */
static void Warn_ReaxFF_Smooth_2020( reax_system const * const system,
        control_params const * const control )
{
    if ( control->reaxff_smooth >= REAXFF_SMOOTH_TAPER_2020
            && system->my_rank == MASTER_NODE )
    {
        fprintf( stderr, SMOOTH_2020_WARNING );
    }
}


/* tabulate_long_range > 0 is not used: the long-range interactions are
 * evaluated directly. With the table the energies of the water benchmark
 * (78,480 atoms, 10,000 points) were wrong from step 0 (-5.4e6 kcal/mol on
 * 16 ranks against -6.66e6 without the table, different for each number of
 * ranks) and the temperature rose by tens of K per step, without any
 * message. Until the fault in the table is found, the option is ignored
 * with a warning, as in the GPU builds (GPU_Initialize). */
static void Ignore_LR_Lookup_Table( reax_system const * const system,
        control_params * const control )
{
    if ( control->tabulate > 0 )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[WARNING] tabulate_long_range = %d is ignored: the long-range interactions are evaluated directly (the table gave wrong energies in tests)\n",
                    control->tabulate );
        }

        control->tabulate = 0;
    }
}


#if defined(PURE_REAX)
void Initialize( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        reax_list ** const lists, output_controls * const out_control,
        mpi_datatypes * const mpi_data )
{
    if ( control->ereaxff == TRUE )
    {
        Input_Error( system->my_rank, "eReaxFF is not implemented in puremd-mpi; it runs in puremd,"
                " puremd-openmp, puremd-mpi-cuda, and puremd-mpi-hip" );
    }

    /* EE and ACKS2 are not implemented in this program (their solver parts are
     * empty; version 3.7): they run in the shared memory programs, ACKS2 also in
     * the GPU programs */
    if ( control->charge_method != QEQ_CM )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[ERROR] puremd-mpi computes charges with QEq only (charge_method 0); EE, ACKS2, and fixed charges run in puremd and puremd-openmp, ACKS2 and fixed charges also in puremd-mpi-cuda and puremd-mpi-hip. Terminating...\n" );
        }
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

#if defined(_OPENMP)
    #pragma omp parallel default(none) shared(control)
    {
        #pragma omp single
        {
            if ( control->num_threads_set == FALSE )
            {
                /* set using OMP_NUM_THREADS environment variable */
                control->num_threads = omp_get_num_threads( );
                control->num_threads_set = TRUE;
            }
        }
    }

    omp_set_num_threads( control->num_threads );
#else
    control->num_threads = 1;
#endif

    Init_MPI_Datatypes( system, workspace, mpi_data );

    Init_Simulation_Data( system, control, data, mpi_data );

    /* early allocation before Init_Workspace for Bin_My_Atoms inside Init_System */
    workspace->realloc = smalloc( sizeof(int) * RE_N, __FILE__, __LINE__ );

    Init_System( system, control, data, workspace, mpi_data );
    /* reset for step 0 */
    Reset_Simulation_Data( data );

    Init_Workspace( system, control, workspace, mpi_data );

    Init_Lists( system, control, data, workspace, lists, mpi_data );

    /* before the output files: the trajectory header reports the option */
    Ignore_LR_Lookup_Table( system, control );
    Warn_ReaxFF_Smooth_2020( system, control );
    Warn_Unused_Control_Parameters( control, system->my_rank, FALSE );

    Init_Output_Files( system, control, out_control, mpi_data );

    if ( control->tabulate > 0 )
    {
        Make_LR_Lookup_Table( system, control, workspace, mpi_data );
    }

    Init_Force_Functions( control );
}


#elif defined(LAMMPS_REAX)
void Initialize( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace,
        reax_list ** const lists, output_controls * const out_control,
        mpi_datatypes * const mpi_data )
{
    Init_Simulation_Data( system, control, data );

    /* early allocation before Init_Workspace for Bin_My_Atoms inside Init_System */
    workspace->realloc = smalloc( sizeof(int) * RE_N, __FILE__, __LINE__ );

    Init_System( system );
    /* reset for step 0 */
    Reset_Simulation_Data( data );

    Init_Workspace( system, control, workspace );

    Init_MPI_Datatypes( system, workspace, mpi_data );

    Init_Lists( system, control, workspace, lists );

    /* before the output files: the trajectory header reports the option */
    Ignore_LR_Lookup_Table( system, control );
    Warn_ReaxFF_Smooth_2020( system, control );

    Init_Output_Files( system, control, out_control, mpi_data );

    if ( control->tabulate > 0 )
    {
        Make_LR_Lookup_Table( system, control, workspace, mpi_data );
    }

    Init_Force_Functions( );
    }
#endif


static void Finalize_System( reax_system * const system, control_params * const control,
        simulation_data * const data )
{
    reax_interaction * const reax = &system->reax_param;

    Deallocate_Grid( &system->my_grid );

    sfree( reax->gp.l, __FILE__, __LINE__ );

    sfree( reax->sbp, __FILE__, __LINE__ );
    sfree( reax->tbp, __FILE__, __LINE__ );
    sfree( reax->thbp, __FILE__, __LINE__ );
    sfree( reax->hbp, __FILE__, __LINE__ );
    sfree( reax->fbp, __FILE__, __LINE__ );

    sfree( system->far_nbrs, __FILE__, __LINE__ );
    sfree( system->max_far_nbrs, __FILE__, __LINE__ );
    sfree( system->bonds, __FILE__, __LINE__ );
    sfree( system->max_bonds, __FILE__, __LINE__ );
    sfree( system->hbonds, __FILE__, __LINE__ );
    sfree( system->max_hbonds, __FILE__, __LINE__ );
    if ( system->max_num_molec_charge_constraints > 0 )
    {
        sfree( system->molec_charge_constraints, __FILE__, __LINE__ );
        sfree( system->molec_charge_constraint_ranges, __FILE__, __LINE__ );
        system->max_num_molec_charge_constraints = 0;
        system->num_molec_charge_constraints = 0;
    }
    Finalize_Charge_Groups( system );

    sfree( system->cm_entries, __FILE__, __LINE__ );
    sfree( system->max_cm_entries, __FILE__, __LINE__ );

    sfree_pinned( system->my_atoms, __FILE__, __LINE__ );
}


static void Finalize_Simulation_Data( reax_system * const system, control_params * const control,
        simulation_data * const data, output_controls * const out_control )
{
    sfree( data->my_en, __FILE__, __LINE__ );
    sfree( data->sys_en, __FILE__, __LINE__ );
}


static void Finalize_Workspace( reax_system * const system, control_params * const control,
        storage * const workspace )
{
    sfree( workspace->total_bond_order, __FILE__, __LINE__ );
    sfree( workspace->Deltap, __FILE__, __LINE__ );
    sfree( workspace->Deltap_boc, __FILE__, __LINE__ );
    sfree( workspace->dDeltap_self, __FILE__, __LINE__ );
    sfree( workspace->Delta, __FILE__, __LINE__ );
    sfree( workspace->Delta_lp, __FILE__, __LINE__ );
    sfree( workspace->Delta_lp_temp, __FILE__, __LINE__ );
    sfree( workspace->dDelta_lp, __FILE__, __LINE__ );
    sfree( workspace->dDelta_lp_temp, __FILE__, __LINE__ );
    sfree( workspace->Delta_e, __FILE__, __LINE__ );
    sfree( workspace->Delta_boc, __FILE__, __LINE__ );
    sfree( workspace->nlp, __FILE__, __LINE__ );
    sfree( workspace->nlp_temp, __FILE__, __LINE__ );
    sfree( workspace->Clp, __FILE__, __LINE__ );
    sfree( workspace->CdDelta, __FILE__, __LINE__ );
    sfree( workspace->vlpex, __FILE__, __LINE__ );
    sfree( workspace->bond_mark, __FILE__, __LINE__ );

    Deallocate_Matrix( &workspace->H );
    if ( control->cm_solver_pre_comp_type == SAI_PC )
    {
//        Deallocate_Matrix( &workspace->H_spar_patt );
//        Deallocate_Matrix( &workspace->H_spar_patt_full );
//        Deallocate_Matrix( &workspace->H_app_inv );
    }

    if ( control->cm_solver_pre_comp_type == JACOBI_PC )
    {
        sfree( workspace->Hdia_inv, __FILE__, __LINE__ );
    }
    if ( control->cm_solver_pre_comp_type == ICHOLT_PC
            || control->cm_solver_pre_comp_type == ILUT_PC
            || control->cm_solver_pre_comp_type == ILUTP_PC
            || control->cm_solver_pre_comp_type == FG_ILUT_PC )
    {
        sfree( workspace->droptol, __FILE__, __LINE__ );
    }
    sfree( workspace->b_s, __FILE__, __LINE__ );
    sfree( workspace->b_t, __FILE__, __LINE__ );
    sfree( workspace->b_prc, __FILE__, __LINE__ );
    sfree( workspace->b_prm, __FILE__, __LINE__ );
    sfree( workspace->s, __FILE__, __LINE__ );
    sfree( workspace->t, __FILE__, __LINE__ );
    sfree( workspace->b, __FILE__, __LINE__ );
    sfree( workspace->x, __FILE__, __LINE__ );

    switch ( control->cm_solver_type )
    {
        case GMRES_S:
        case GMRES_H_S:
            sfree( workspace->y, __FILE__, __LINE__ );
            sfree( workspace->z, __FILE__, __LINE__ );
            sfree( workspace->g, __FILE__, __LINE__ );
            sfree( workspace->h, __FILE__, __LINE__ );
            sfree( workspace->hs, __FILE__, __LINE__ );
            sfree( workspace->hc, __FILE__, __LINE__ );
            sfree( workspace->v, __FILE__, __LINE__ );
            break;

        case CG_S:
            sfree( workspace->r, __FILE__, __LINE__ );
            sfree( workspace->d, __FILE__, __LINE__ );
            sfree( workspace->q, __FILE__, __LINE__ );
            sfree( workspace->p, __FILE__, __LINE__ );
#if defined(DUAL_SOLVER)
            sfree( workspace->r2, __FILE__, __LINE__ );
            sfree( workspace->d2, __FILE__, __LINE__ );
            sfree( workspace->q2, __FILE__, __LINE__ );
            sfree( workspace->p2, __FILE__, __LINE__ );
#endif
            break;

        case SDM_S:
            sfree( workspace->r, __FILE__, __LINE__ );
            sfree( workspace->d, __FILE__, __LINE__ );
            sfree( workspace->q, __FILE__, __LINE__ );
            sfree( workspace->p, __FILE__, __LINE__ );
#if defined(DUAL_SOLVER)
            sfree( workspace->r2, __FILE__, __LINE__ );
            sfree( workspace->d2, __FILE__, __LINE__ );
            sfree( workspace->q2, __FILE__, __LINE__ );
            sfree( workspace->p2, __FILE__, __LINE__ );
#endif
            break;

        case BiCGStab_S:
            sfree( workspace->y, __FILE__, __LINE__ );
            sfree( workspace->g, __FILE__, __LINE__ );
            sfree( workspace->z, __FILE__, __LINE__ );
            sfree( workspace->r, __FILE__, __LINE__ );
            sfree( workspace->d, __FILE__, __LINE__ );
            sfree( workspace->q, __FILE__, __LINE__ );
            sfree( workspace->p, __FILE__, __LINE__ );
            sfree( workspace->r_hat, __FILE__, __LINE__ );
            sfree( workspace->q_hat, __FILE__, __LINE__ );
#if defined(DUAL_SOLVER)
            sfree( workspace->y2, __FILE__, __LINE__ );
            sfree( workspace->g2, __FILE__, __LINE__ );
            sfree( workspace->z2, __FILE__, __LINE__ );
            sfree( workspace->r2, __FILE__, __LINE__ );
            sfree( workspace->d2, __FILE__, __LINE__ );
            sfree( workspace->q2, __FILE__, __LINE__ );
            sfree( workspace->p2, __FILE__, __LINE__ );
            sfree( workspace->r_hat2, __FILE__, __LINE__ );
            sfree( workspace->q_hat2, __FILE__, __LINE__ );
#endif
            break;

        case PIPECG_S:
            sfree( workspace->z, __FILE__, __LINE__ );
            sfree( workspace->r, __FILE__, __LINE__ );
            sfree( workspace->d, __FILE__, __LINE__ );
            sfree( workspace->q, __FILE__, __LINE__ );
            sfree( workspace->p, __FILE__, __LINE__ );
            sfree( workspace->m, __FILE__, __LINE__ );
            sfree( workspace->n, __FILE__, __LINE__ );
            sfree( workspace->u, __FILE__, __LINE__ );
            sfree( workspace->w, __FILE__, __LINE__ );
#if defined(DUAL_SOLVER)
            sfree( workspace->z2, __FILE__, __LINE__ );
            sfree( workspace->r2, __FILE__, __LINE__ );
            sfree( workspace->d2, __FILE__, __LINE__ );
            sfree( workspace->q2, __FILE__, __LINE__ );
            sfree( workspace->p2, __FILE__, __LINE__ );
            sfree( workspace->m2, __FILE__, __LINE__ );
            sfree( workspace->n2, __FILE__, __LINE__ );
            sfree( workspace->u2, __FILE__, __LINE__ );
            sfree( workspace->w2, __FILE__, __LINE__ );
#endif
            break;

        case PIPECR_S:
            sfree( workspace->z, __FILE__, __LINE__ );
            sfree( workspace->r, __FILE__, __LINE__ );
            sfree( workspace->d, __FILE__, __LINE__ );
            sfree( workspace->q, __FILE__, __LINE__ );
            sfree( workspace->p, __FILE__, __LINE__ );
            sfree( workspace->m, __FILE__, __LINE__ );
            sfree( workspace->n, __FILE__, __LINE__ );
            sfree( workspace->u, __FILE__, __LINE__ );
            sfree( workspace->w, __FILE__, __LINE__ );
#if defined(DUAL_SOLVER)
            sfree( workspace->z2, __FILE__, __LINE__ );
            sfree( workspace->r2, __FILE__, __LINE__ );
            sfree( workspace->d2, __FILE__, __LINE__ );
            sfree( workspace->q2, __FILE__, __LINE__ );
            sfree( workspace->p2, __FILE__, __LINE__ );
            sfree( workspace->m2, __FILE__, __LINE__ );
            sfree( workspace->n2, __FILE__, __LINE__ );
            sfree( workspace->u2, __FILE__, __LINE__ );
            sfree( workspace->w2, __FILE__, __LINE__ );
#endif
            break;

        default:
            fprintf( stderr, "[ERROR] Unknown charge method linear solver type. Terminating...\n" );
            MPI_Abort( MPI_COMM_WORLD, UNKNOWN_OPTION );
            break;
    }

    sfree( workspace->tap_coef, __FILE__, __LINE__ );
    sfree( workspace->dtap_coef, __FILE__, __LINE__ );

    /* integrator storage */
    if ( control->ensemble == nhNVT )
    {
        sfree( workspace->v_const, __FILE__, __LINE__ );
    }

    /* storage for analysis */
    if ( control->molecular_analysis || control->diffusion_coef )
    {
        sfree( workspace->mark, __FILE__, __LINE__ );
        sfree( workspace->old_mark, __FILE__, __LINE__ );
    }

    if ( control->diffusion_coef )
    {
        sfree( workspace->x_old, __FILE__, __LINE__ );
    }

    /* force-related storage */
    sfree( workspace->f, __FILE__, __LINE__ );

    /* space for keeping restriction info, if any */
    if ( control->restrict_bonds )
    {
        sfree( workspace->restricted, __FILE__, __LINE__ );
        sfree( workspace->restricted_list, __FILE__, __LINE__ );
    }

    sfree( workspace->realloc , __FILE__, __LINE__ );

#if defined(TEST_FORCES)
    sfree( workspace->dDelta, __FILE__, __LINE__ );
    sfree( workspace->f_ele, __FILE__, __LINE__ );
    sfree( workspace->f_vdw, __FILE__, __LINE__ );
    sfree( workspace->f_bo, __FILE__, __LINE__ );
    sfree( workspace->f_be, __FILE__, __LINE__ );
    sfree( workspace->f_lp, __FILE__, __LINE__ );
    sfree( workspace->f_ov, __FILE__, __LINE__ );
    sfree( workspace->f_un, __FILE__, __LINE__ );
    sfree( workspace->f_ang, __FILE__, __LINE__ );
    sfree( workspace->f_coa, __FILE__, __LINE__ );
    sfree( workspace->f_pen, __FILE__, __LINE__ );
    sfree( workspace->f_hb, __FILE__, __LINE__ );
    sfree( workspace->f_tor, __FILE__, __LINE__ );
    sfree( workspace->f_con, __FILE__, __LINE__ );
    sfree( workspace->f_tot, __FILE__, __LINE__ );

    sfree( workspace->rcounts, __FILE__, __LINE__ );
    sfree( workspace->displs, __FILE__, __LINE__ );
    sfree( workspace->id_all, __FILE__, __LINE__ );
    sfree( workspace->f_all, __FILE__, __LINE__ );
#endif
}


static void Finalize_Lists( control_params * const control, reax_list ** const lists )
{
    int i;

    for ( i = 0; i < LIST_N; ++i )
    {
        Delete_List( lists[i] );
        sfree( lists[i], __FILE__, __LINE__ );
    }
}


static void Finalize_MPI_Datatypes( mpi_datatypes * const mpi_data )
{
    int ret;

    Deallocate_MPI_Buffers( mpi_data );

    ret = MPI_Type_free( &mpi_data->mpi_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &mpi_data->boundary_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &mpi_data->mpi_rvec );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &mpi_data->mpi_rvec2 );
    Check_MPI_Error( ret, __FILE__, __LINE__ );
    ret = MPI_Type_free( &mpi_data->restart_atom_type );
    Check_MPI_Error( ret, __FILE__, __LINE__ );

    MPI_Comm_free( &mpi_data->comm_mesh3D );
}


/* Deallocate top-level data structures, close file handles, etc.
 *
 */
void Finalize( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data,
        const int output_enabled )
{
    if ( control->tabulate )
    {
        Finalize_LR_Lookup_Table( system, control, workspace, mpi_data );
    }

    if ( output_enabled == TRUE )
    {
        Finalize_Output_Files( system, control, out_control );
    }

    Finalize_Lists( control, lists );

    Finalize_Workspace( system, control, workspace );

    Finalize_Simulation_Data( system, control, data, out_control );

    Finalize_System( system, control, data );

    Finalize_MPI_Datatypes( mpi_data );
}
