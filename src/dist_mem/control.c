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
  #include "control.h"

  #include "tool_box.h"
#elif defined(LAMMPS_REAX)
  #include "reax_control.h"

  #include "reax_tool_box.h"
#endif


/* Control file parameters that are read but have no effect, so that older control
 * files still run. A run lists the ones its control file sets in one warning at the
 * start (Warn_Unused_Control_Parameters).
 *
 * No program of the distributed-memory code uses these: the box is always periodic;
 * the molecular, dipole and diffusion analyses are not called; restraints from PDB
 * CONECT lines are read but not applied; atoms are not repositioned; the net charge
 * is always 0; the GMRES solvers and the incomplete factorization preconditioners
 * do not exist here. Exception: the ACKS2 solver of the GPU programs uses cm_q_net
 * and cm_solver_restart (Warn_Unused_Control_Parameters leaves them out then). */
static char const * const unused_params_all[] =
{
    "periodic_boundaries", "reposition_atoms", "restrict_bonds", "cm_q_net",
    "ghost_cutoff", "debug_level", "test_forces", "traj_format", "traj_compress",
    "molec_anal", "molecular_analysis", "freq_molec_anal", "ignore", "restrict_type",
    "dipole_anal", "freq_dipole_anal", "diffusion_coef", "freq_diffusion_coef",
    "pt_mass", "compress", "cm_solver_restart", "cm_solver_pre_comp_droptol",
    "cm_solver_pre_comp_sweeps", "cm_solver_pre_app_type",
    "cm_solver_pre_app_jacobi_iters", NULL
};

/* used only by the GPU programs */
static char const * const unused_params_cpu[] =
{
    "gpus_per_node", "gpu_streams", "gpu_block_size", "gpu_exchange_auto",
    "qeq_fsai", "fsai_rcut", "fsai_k", "fsai_every", "bond_cand", "bond_cand_skin",
    "vdw_cand", "hbond_cand", "dist_otf", "nonb_single", "cm_single",
    "reneighbor_disp", NULL
};

/* used only by the CPU program: the GPU programs rebuild their preconditioner with
 * the neighbor lists, do not sparsify the charge matrix, and compute the pressure from
 * all forces at once (press_mode selects parts of the CPU program's sum) */
static char const * const unused_params_gpu[] =
{
    "cm_solver_pre_comp_refactor", "cm_domain_sparsity", "press_mode", NULL
};


/* TRUE if the word is a number (the values of a keyword can be followed by the words
 * of a comment) */
static int Is_Number( char const * const word )
{
    char *end;

    strtod( word, &end );

    return (end != word && *end == '\0') ? TRUE : FALSE;
}


/* appends name to the list unless it is already in it or the list is full */
static void Add_Unused_Parameter( char * const list, char const * const name )
{
    size_t len, n;
    char const *w;

    n = strlen( name );

    for ( w = list; *w != '\0'; )
    {
        len = strcspn( w, " " );
        if ( len == n && strncmp( w, name, n ) == 0 )
        {
            return;
        }
        w += len;
        while ( *w == ' ' )
        {
            ++w;
        }
    }

    len = strlen( list );
    if ( len + n + 2 <= UNUSED_PARAMS_LEN )
    {
        if ( len > 0 )
        {
            list[len++] = ' ';
        }
        memcpy( list + len, name, n + 1 );
    }
}


static void Note_Unused_Parameter( control_params * const control, char const * const name )
{
    int i, k;
    char const * const * const tables[3] =
        { unused_params_all, unused_params_cpu, unused_params_gpu };

    for ( k = 0; k < 3; ++k )
    {
        for ( i = 0; tables[k][i] != NULL; ++i )
        {
            if ( strncmp( name, tables[k][i], MAX_LINE ) == 0 )
            {
                Add_Unused_Parameter( control->unused_params[k], name );
            }
        }
    }
}


/* removes the word name from the list */
static void Drop_Unused_Parameter( char * const list, char const * const name )
{
    size_t len, n;
    char *w, *next;

    n = strlen( name );

    for ( w = list; *w != '\0'; )
    {
        len = strcspn( w, " " );
        if ( len == n && strncmp( w, name, n ) == 0 )
        {
            next = w + len;
            while ( *next == ' ' )
            {
                ++next;
            }
            memmove( w, next, strlen( next ) + 1 );

            len = strlen( list );
            while ( len > 0 && list[len - 1] == ' ' )
            {
                list[--len] = '\0';
            }
            return;
        }
        w += len;
        while ( *w == ' ' )
        {
            ++w;
        }
    }
}


/* One warning (first rank only) that lists the control file parameters that were
 * set but have no effect in this program; gpu is TRUE in the GPU programs. */
void Warn_Unused_Control_Parameters( control_params const * const control,
        int my_rank, int gpu )
{
    char all[UNUSED_PARAMS_LEN];
    char const * const prog = control->unused_params[(gpu == TRUE)
        ? UNUSED_PARAMS_GPU : UNUSED_PARAMS_CPU];

    memcpy( all, control->unused_params[UNUSED_PARAMS_ALL], UNUSED_PARAMS_LEN );
    all[UNUSED_PARAMS_LEN - 1] = '\0';

    /* the ACKS2 solver of the GPU programs (version 3.7) uses both */
    if ( gpu == TRUE && control->charge_method == ACKS2_CM )
    {
        Drop_Unused_Parameter( all, "cm_q_net" );
        Drop_Unused_Parameter( all, "cm_solver_restart" );
    }

    if ( my_rank != MASTER_NODE || (all[0] == '\0' && prog[0] == '\0') )
    {
        return;
    }

    fprintf( stderr, "[WARNING] control file parameters without effect in this program, ignored:%s%s%s%s%s%s\n",
            (all[0] != '\0') ? " " : "", all,
            (all[0] != '\0' && prog[0] != '\0') ? ";" : "",
            (prog[0] != '\0') ? " " : "", prog,
            (prog[0] == '\0') ? "" : ((gpu == TRUE) ? " (CPU program only)" : " (GPU programs only)") );
}


void Read_Control_File( const char * const control_file, control_params * const control,
        output_controls * const out_control )
{
    FILE *fp;
    char *s, **tmp;
    char const *p;
    int c, i, ival, extrap1_set;
    real val;

    fp = sfopen( control_file, "r", __FILE__, __LINE__ );
    extrap1_set = FALSE;

    /* assign default values */
    strncpy( control->sim_name, "default.sim", sizeof(control->sim_name) - 1 );
    control->sim_name[sizeof(control->sim_name) - 1] = '\0';

    control->ensemble = NVE;
    control->nsteps = 0;
    control->dt = 0.25;
    control->num_threads_set = FALSE;
    control->nprocs = 1;
    control->procs_by_dim[0] = 1;
    control->procs_by_dim[1] = 1;
    control->procs_by_dim[2] = 1;
    control->geo_format = 1;
    /* 0: not set in the control file; the GPU setup then takes the number of GPUs that
     * the process sees on its node (GPU_Setup_Environment) */
    control->gpus_per_node = 0;
    control->num_gpu_streams = MAX_GPU_STREAMS;
    control->gpu_block_size = GPU_BLOCK_SIZE;

    control->random_vel = 0;
    control->restart = 0;
    out_control->restart_format = WRITE_BINARY;
    out_control->restart_freq = 0;
    control->reposition_atoms = 0;
    control->restrict_bonds = 0;
    control->remove_CoM_vel = 25;
    out_control->debug_level = 0;
    out_control->energy_update_freq = 1;

    control->reneighbor = 1;
    control->reneighbor_disp = 1;
    control->bond_cand = 1;
    control->bond_cand_skin = 0.5;
    control->vdw_cand = 1;
    control->dist_otf = 1;
    control->hbond_cand = 1;
    control->nonb_single = 0;
    control->cm_single = 0;
    control->qeq_fsai = 1;
    control->fsai_rcut = 4.5;
    control->fsai_k = 32;
    control->fsai_every = 0;
    control->renbr_now = TRUE;
    control->bond_cut = 5.0;
    control->vlist_cut = control->nonb_cut;
    control->bg_cut = 0.3;
    control->thb_cut = 0.001;
    control->hbond_cut = 0.0;
    control->reaxff_smooth = 0;
    control->ereaxff = FALSE;
    control->gpu_exchange_auto = 0;
    for ( i = 0; i < 3; ++i )
    {
        control->unused_params[i][0] = '\0';
    }

    control->tabulate = 0;

    control->charge_method = QEQ_CM;
    control->charge_freq = 1;
    control->cm_q_net = 0.0;
    control->cm_solver_type = CG_S;
    control->cm_solver_max_iters = 1000;
    control->cm_solver_restart = 100;
    /* 3e-7 (before: 1e-6): with several ranks the FSAI preconditioner is ordered
     * differently from that of one rank, and 1e-6 then gave three times the energy
     * drift of one rank on water; at 3e-7 the drift is that of one rank, for under 1% more
     * time per step */
    control->cm_solver_q_err = 3.0e-7;
    control->cm_domain_sparsify_enabled = FALSE;
    control->cm_init_guess_extrap1 = 3;
    control->cm_init_guess_extrap2 = 2;
    control->cm_domain_sparsity = 1.0;
    control->cm_solver_pre_comp_type = JACOBI_PC;
    control->cm_solver_pre_comp_sweeps = 3;
    control->cm_solver_pre_comp_refactor = 1;
    control->cm_solver_pre_comp_droptol = 0.01;
    control->cm_solver_pre_app_type = TRI_SOLVE_PA;
    control->cm_solver_pre_app_jacobi_iters = 50;
    control->polarization_energy_enabled = TRUE;

    control->T_init = 0.0;
    control->T_final = 300.;
    /* coupling time of the thermostat: 500 fs, stored in seconds as the value of
     * the keyword t_mass is (was 500.0, that is 500 s: a thermostat without effect
     * in a run whose control file has no t_mass line) */
    control->Tau_T = 500.0 * 1.0e-15;
    control->T_mode = 0;
    control->T_rate = 1.0;
    control->T_freq = 1.0;

    control->P[0] = 0.000101325;
    control->P[1] = 0.000101325;
    control->P[2] = 0.000101325;
    control->Tau_P[0] = 500.0;
    control->Tau_P[1] = 500.0;
    control->Tau_P[2] = 500.0;
    control->Tau_PT[0] = 500.0;
    control->Tau_PT[1] = 500.0;
    control->Tau_PT[2] = 500.0;
    control->compressibility = 1.0;
    control->press_mode = 0;

    out_control->write_steps = 0;
    out_control->traj_compress = 0;
    out_control->traj_method = REG_TRAJ;
    strncpy( out_control->traj_title, "default_title", sizeof(out_control->traj_title) - 1 );
    out_control->traj_title[sizeof(out_control->traj_title) - 1] = '\0';
    out_control->atom_info = 0;
    out_control->bond_info = 0;
    out_control->angle_info = 0;

    control->molecular_analysis = 0;
    control->dipole_anal = 0;
    control->freq_dipole_anal = 0;
    control->diffusion_coef = 0;
    control->freq_diffusion_coef = 0;
    control->restrict_type = 0;

    /* memory allocations */
    s = smalloc( sizeof(char) * MAX_LINE, __FILE__, __LINE__ );
    tmp = smalloc( sizeof(char*) * MAX_TOKENS, __FILE__, __LINE__ );
    for ( i = 0; i < MAX_TOKENS; i++ )
    {
        tmp[i] = smalloc( sizeof(char) * MAX_LINE, __FILE__, __LINE__ );
    }

    /* read control parameters file */
    while ( fgets( s, MAX_LINE, fp ) )
    {
        /* comment line: the first character other than a blank is '!' or '#' */
        for ( p = s; *p == ' ' || *p == '\t'; ++p )
            ;
        if ( *p == '!' || *p == '#' )
        {
            continue;
        }

        c = Tokenize( s, &tmp, MAX_LINE );

        if ( c > 0 )
        {
            if ( strncmp(tmp[0], "simulation_name", MAX_LINE) == 0 )
            {
                strncpy( control->sim_name, tmp[1], sizeof(control->sim_name) - 1 );
                control->sim_name[sizeof(control->sim_name) - 1] = '\0';
            }
            else if ( strncmp(tmp[0], "ensemble_type", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->ensemble = ival;
            }
            else if ( strncmp(tmp[0], "nsteps", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->nsteps = ival;
            }
            else if ( strncmp(tmp[0], "dt", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->dt = val * 1.e-3;  // convert dt from fs to ps!
            }
            else if ( strncmp(tmp[0], "num_threads", MAX_LINE) == 0 )
            {
                control->num_threads = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->num_threads_set = TRUE;
            }
            else if ( strncmp(tmp[0], "gpus_per_node", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->gpus_per_node = ival;
            }
            else if ( strncmp(tmp[0], "gpu_streams", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->num_gpu_streams = ival;

                if ( control->num_gpu_streams <= 0 || control->num_gpu_streams > MAX_GPU_STREAMS )
                {
                    fprintf( stderr, "[ERROR] invalid control file value for gpu_streams (0 < gpu_streams <= %d). Terminating...\n",
                            MAX_GPU_STREAMS );
                    MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
                }
            }
            else if ( strncmp(tmp[0], "gpu_block_size", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->gpu_block_size = ival;

#if defined(HAVE_CUDA) || defined(HAVE_HIP)
                if ( control->gpu_block_size < WARP_SIZE || control->gpu_block_size % WARP_SIZE != 0 )
                {
                    fprintf( stderr, "[ERROR] invalid control file value for gpu_block_size (must be a multiple of warp size %d). Terminating...\n",
                            WARP_SIZE );
                    MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
                }
#endif
            }
            else if ( strncmp(tmp[0], "proc_by_dim", MAX_LINE) == 0 )
            {
                if ( c < 4 )
                {
                    fprintf( stderr, "[ERROR] invalid number of control file parameters (procs_by_dim). terminating!\n" );
                    MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
                }

                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->procs_by_dim[0] = ival;
                ival = sstrtol( tmp[2], __FILE__, __LINE__ );
                control->procs_by_dim[1] = ival;
                ival = sstrtol( tmp[3], __FILE__, __LINE__ );
                control->procs_by_dim[2] = ival;

                control->nprocs = control->procs_by_dim[0] * control->procs_by_dim[1] *
                        control->procs_by_dim[2];
            }
            else if ( strncmp(tmp[0], "periodic_boundaries", MAX_LINE) == 0 )
            {
                // skip since not supported in distributed memory code
                ;
            }
//            else if( strncmp(tmp[0], "restart", MAX_LINE) == 0 )
//            {
//                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
//                control->restart = ival;
//            }
//            else if( strncmp(tmp[0], "restart_from", MAX_LINE) == 0 )
//            {
//                strncpy( control->restart_from, tmp[1], sizeof(control->restart_from) - 1 );
//                control->restart_from[sizeof(control->restart_from) - 1] = '\0';
//            }
            else if ( strncmp(tmp[0], "random_vel", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->random_vel = ival;
            }
            else if ( strncmp(tmp[0], "restart_format", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->restart_format = ival;
            }
            else if ( strncmp(tmp[0], "restart_freq", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->restart_freq = ival;
            }
            else if ( strncmp(tmp[0], "reposition_atoms", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->reposition_atoms = ival;
            }
            else if ( strncmp(tmp[0], "restrict_bonds", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->restrict_bonds = ival;
            }
            else if ( strncmp(tmp[0], "remove_CoM_vel", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->remove_CoM_vel = ival;
            }
            else if ( strncmp(tmp[0], "debug_level", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->debug_level = ival;
            }
            else if ( strncmp(tmp[0], "energy_update_freq", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->energy_update_freq = ival;
            }
            else if ( strncmp(tmp[0], "qeq_fsai", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->qeq_fsai = ival;
            }
            else if ( strncmp(tmp[0], "fsai_rcut", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->fsai_rcut = val;
            }
            else if ( strncmp(tmp[0], "fsai_k", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->fsai_k = ival;
            }
            else if ( strncmp(tmp[0], "fsai_every", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->fsai_every = ival;
            }
            else if ( strncmp(tmp[0], "vdw_cand", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->vdw_cand = ival;
            }
            else if ( strncmp(tmp[0], "dist_otf", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->dist_otf = ival;
            }
            else if ( strncmp(tmp[0], "cm_single", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_single = ival;
            }
            else if ( strncmp(tmp[0], "nonb_single", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->nonb_single = ival;
            }
            else if ( strncmp(tmp[0], "hbond_cand", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->hbond_cand = ival;
            }
            else if ( strncmp(tmp[0], "bond_cand_skin", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->bond_cand_skin = val;
            }
            else if ( strncmp(tmp[0], "bond_cand", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->bond_cand = ival;
            }
            else if ( strncmp(tmp[0], "reneighbor_disp", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->reneighbor_disp = ival;
            }
            else if ( strncmp(tmp[0], "reneighbor", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->reneighbor = ival;
            }
            else if ( strncmp(tmp[0], "vlist_buffer", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->vlist_cut = val + control->nonb_cut;
            }
            else if ( strncmp(tmp[0], "nbrhood_cutoff", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->bond_cut = val;
            }
            else if ( strncmp(tmp[0], "bond_graph_cutoff", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->bg_cut = val;
            }
            else if ( strncmp(tmp[0], "thb_cutoff", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->thb_cut = val;
            }
            else if ( strncmp(tmp[0], "hbond_cutoff", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->hbond_cut = val;
            }
            else if ( strncmp(tmp[0], "reaxff_smooth", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                if ( ival < 0 || ival > 2 )
                {
                    fprintf( stderr, "[ERROR] invalid control file value for reaxff_smooth (0, 1 or 2). Terminating...\n" );
                    MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
                }
                control->reaxff_smooth = ival;
            }
            else if ( strncmp(tmp[0], "gpu_exchange_auto", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                if ( ival < 0 || ival > 1 )
                {
                    fprintf( stderr, "[ERROR] invalid control file value for gpu_exchange_auto (0 or 1). Terminating...\n" );
                    MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
                }
                control->gpu_exchange_auto = ival;
            }
            else if ( strncmp(tmp[0], "ghost_cutoff", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->user_ghost_cut = val;
            }
            else if ( strncmp(tmp[0], "tabulate_long_range", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->tabulate = ival;
            }
            else if ( strncmp(tmp[0], "ereaxff", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->ereaxff = (ival != 0) ? TRUE : FALSE;
            }
            else if ( strncmp(tmp[0], "charge_method", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->charge_method = ival;
            }
            else if ( strncmp(tmp[0], "charge_freq", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->charge_freq = ival;
            }
            else if ( strncmp(tmp[0], "cm_q_net", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->cm_q_net = val;
            }
            else if ( strncmp(tmp[0], "cm_solver_type", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_type = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_max_iters", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_max_iters = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_restart", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_restart = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_q_err", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_q_err = val;
            }
            else if ( strncmp(tmp[0], "cm_domain_sparsity", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->cm_domain_sparsity = val;
                if ( val < 1.0 )
                {
                    control->cm_domain_sparsify_enabled = TRUE;
                }
            }
            else if ( strncmp(tmp[0], "cm_init_guess_extrap1", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_init_guess_extrap1 = ival;
                extrap1_set = TRUE;
            }
            else if ( strncmp(tmp[0], "cm_init_guess_extrap2", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_init_guess_extrap2 = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_comp_type", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_comp_type = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_comp_refactor", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_comp_refactor = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_comp_droptol", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_comp_droptol = val;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_comp_sweeps", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_comp_sweeps = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_comp_sai_thres", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_comp_sai_thres = val;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_app_type", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_app_type = ival;
            }
            else if ( strncmp(tmp[0], "cm_solver_pre_app_jacobi_iters", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->cm_solver_pre_app_jacobi_iters = ival;
            }
            else if ( strncmp(tmp[0], "include_polarization_energy", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->polarization_energy_enabled = ival;
            }
            else if ( strncmp(tmp[0], "temp_init", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->T_init = val;

                if ( control->T_init < 0.001 )
                {
                    control->T_init = 0.001;
                }
            }
            else if ( strncmp(tmp[0], "temp_final", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->T_final = val;

                if ( control->T_final < 0.1 )
                {
                    control->T_final = 0.1;
                }
            }
            else if ( strncmp(tmp[0], "t_mass", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                /* coupling time of the thermostat (Berendsen and Nose-Hoover):
                 * convert from fs to s */
                control->Tau_T = val * 1.0e-15;
            }
            else if ( strncmp(tmp[0], "t_mode", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->T_mode = ival;
            }
            else if ( strncmp(tmp[0], "t_rate", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->T_rate = val;
            }
            else if ( strncmp(tmp[0], "t_freq", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->T_freq = val;
            }
            else if ( strncmp(tmp[0], "pressure", MAX_LINE) == 0 )
            {
                /* GPa: one value for all three directions, or one per direction
                 * (sNPT); read in any order relative to ensemble_type */
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->P[0] = val;
                control->P[1] = val;
                control->P[2] = val;
                if ( c >= 4 && Is_Number( tmp[2] ) == TRUE && Is_Number( tmp[3] ) == TRUE )
                {
                    control->P[1] = sstrtod( tmp[2], __FILE__, __LINE__ );
                    control->P[2] = sstrtod( tmp[3], __FILE__, __LINE__ );
                }
            }
            else if ( strncmp(tmp[0], "p_mass", MAX_LINE) == 0 )
            {
                /* coupling time of the barostat: one value or one per direction
                 * (sNPT), converted from fs to ps */
                val = sstrtod( tmp[1], __FILE__, __LINE__ ) * 1.e-3;
                control->Tau_P[0] = val;
                control->Tau_P[1] = val;
                control->Tau_P[2] = val;
                if ( c >= 4 && Is_Number( tmp[2] ) == TRUE && Is_Number( tmp[3] ) == TRUE )
                {
                    control->Tau_P[1] = sstrtod( tmp[2], __FILE__, __LINE__ ) * 1.e-3;
                    control->Tau_P[2] = sstrtod( tmp[3], __FILE__, __LINE__ ) * 1.e-3;
                }
            }
            else if ( strncmp(tmp[0], "pt_mass", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->Tau_PT[0] = control->Tau_PT[1] = control->Tau_PT[2] =
                                         val * 1.e-3;  // convert pt_mass from fs to ps
            }
            else if ( strncmp(tmp[0], "compress", MAX_LINE) == 0 )
            {
                val = sstrtod( tmp[1], __FILE__, __LINE__ );
                control->compressibility = val;
            }
            else if ( strncmp(tmp[0], "press_mode", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->press_mode = ival;
            }
            else if ( strncmp(tmp[0], "geo_format", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->geo_format = ival;
            }
            else if ( strncmp(tmp[0], "write_freq", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->write_steps = ival;
            }
            else if ( strncmp(tmp[0], "traj_compress", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->traj_compress = ival;
            }
            else if ( strncmp(tmp[0], "traj_format", MAX_LINE) == 0 )
            {
                // skip since not applicable to distributed memory code
                ;
            }
            else if ( strncmp(tmp[0], "traj_method", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->traj_method = ival;
            }
            else if ( strncmp(tmp[0], "traj_title", MAX_LINE) == 0 )
            {
                strncpy( out_control->traj_title, tmp[1], sizeof(out_control->traj_title) - 1 );
                out_control->traj_title[sizeof(out_control->traj_title) - 1] = '\0';
            }
            else if ( strncmp(tmp[0], "atom_info", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->atom_info += ival * 4;
            }
            else if ( strncmp(tmp[0], "atom_velocities", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->atom_info += ival * 2;
            }
            else if ( strncmp(tmp[0], "atom_forces", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->atom_info += ival * 1;
            }
            else if ( strncmp(tmp[0], "bond_info", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->bond_info = ival;
            }
            else if ( strncmp(tmp[0], "angle_info", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                out_control->angle_info = ival;
            }
            else if ( strncmp(tmp[0], "test_forces", MAX_LINE) == 0 )
            {
                // skip since not supported in distributed memory code
                ;
            }
            else if ( strncmp(tmp[0], "molecular_analysis", MAX_LINE) == 0 
                    || strncmp(tmp[0], "molec_anal", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->molecular_analysis = ival;
            }
            else if ( strncmp(tmp[0], "ignore", MAX_LINE) == 0 )
            {
                control->num_ignored = sstrtol( tmp[1], __FILE__, __LINE__ );
                for ( i = 0; i < control->num_ignored; ++i )
                {
                    control->ignore[sstrtol( tmp[i + 2], __FILE__, __LINE__ )] = 1;
                }
            }
            else if ( strncmp(tmp[0], "freq_molec_anal", MAX_LINE) == 0 )
            {
                // skip since not supported in distributed memory code
                ;
            }
            else if ( strncmp(tmp[0], "dipole_anal", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->dipole_anal = ival;
            }
            else if ( strncmp(tmp[0], "freq_dipole_anal", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->freq_dipole_anal = ival;
            }
            else if ( strncmp(tmp[0], "diffusion_coef", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->diffusion_coef = ival;
            }
            else if ( strncmp(tmp[0], "freq_diffusion_coef", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->freq_diffusion_coef = ival;
            }
            else if ( strncmp(tmp[0], "restrict_type", MAX_LINE) == 0 )
            {
                ival = sstrtol( tmp[1], __FILE__, __LINE__ );
                control->restrict_type = ival;
            }
            else
            {
                fprintf( stderr, "[ERROR] unknown control file parameter (%s)\n", tmp[0] );
                MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
            }

            Note_Unused_Parameter( control, tmp[0] );
        }
    }

    if ( ferror( fp ) )
    {
        fprintf( stderr, "[ERROR] parsing control file failed (I/O error). TERMINATING...\n" );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    /* determine target T */
    if ( control->T_mode == 0 )
    {
        control->T = control->T_final;
    }
    else
    {
        control->T = control->T_init;
    }

    /* charges stay at their input values */
    if ( control->charge_method == FIXED_CM )
    {
        control->charge_freq = 0;
        control->polarization_energy_enabled = FALSE;
    }

    /* the ACKS2 solver for electrons keeps more solutions for the initial guess */
    if ( extrap1_set == FALSE && control->ereaxff == TRUE
            && control->charge_method == ACKS2_CM )
    {
        control->cm_init_guess_extrap1 = 4;
    }

    /* free memory allocations at the top */
    for ( i = 0; i < MAX_TOKENS; i++ )
    {
        sfree( tmp[i], __FILE__, __LINE__ );
    }
    sfree( tmp, __FILE__, __LINE__ );
    sfree( s, __FILE__, __LINE__ );

    sfclose( fp, __FILE__, __LINE__ );
}
