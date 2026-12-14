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

#include "integrate.h"

#include "allocate.h"
#include "box.h"
#include "comm_tools.h"
#include "forces.h"
#include "grid.h"
#include "io_tools.h"
#include "neighbors.h"
#include "reset_tools.h"
#include "system_props.h"
#include "tool_box.h"
#include "vector.h"


/* Velocity Verlet integrator for microcanonical ensemble. */
int Velocity_Verlet_NVE( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int i, steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, scalar1, scalar2;
    rvec dx;
    reax_atom *atom;

    ret = SUCCESS;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;
    scalar1 = -0.5 * control->dt * F_CONV;
    scalar2 = -0.5 * SQR( control->dt ) * F_CONV;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, control->dt, atom->v, scalar2 * inv_m, atom->f );
            rvec_Add( system->my_atoms[i].x, dx );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
        }

        Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

        Reset( system, control, data, workspace, lists, renbr );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, data, lists[FAR_NBRS]->format );
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[ atom->type ].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
        }

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* Velocity Verlet integrator for constant volume and temperature
 *  with Berendsen thermostat.
 *
 * NOTE: All box dimensions are scaled by the same amount, and
 * there is no change in the angles between axes. */
int Velocity_Verlet_Berendsen_NVT( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int i, steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, scalar1, scalar2, lambda;
    rvec dx;
    reax_atom *atom;

    ret = SUCCESS;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;
    scalar1 = -0.5 * control->dt * F_CONV;
    scalar2 = -0.5 * SQR( control->dt ) * F_CONV;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, control->dt, atom->v, scalar2 * inv_m, atom->f );
            rvec_Add( atom->x, dx );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
        }

        Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        if ( renbr == TRUE ) {
            Update_Grid( system, control, MPI_COMM_WORLD );
        }

        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );
        
        Reset( system, control, data, workspace, lists, renbr );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, data, lists[FAR_NBRS]->format );
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        /* velocity verlet, 2nd part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( atom->v, scalar1 * inv_m, atom->f );
        }

        Compute_Kinetic_Energy( system, data, mpi_data->comm_mesh3D );

        /* temperature scaler */
        lambda = 1.0 + ((control->dt * 1.0e-12) / control->Tau_T)
            * (control->T / data->therm.T - 1.0);

        if ( lambda < MIN_dT ) {
            lambda = MIN_dT;
        }

        lambda = SQRT( lambda );

        if ( lambda > MAX_dT ) {
            lambda = MAX_dT;
        }

        /* Scale velocities and positions at t+dt */
        for ( i = 0; i < system->n; ++i ) {
            atom = &system->my_atoms[i];

            rvec_Scale( atom->v, lambda, atom->v );
        }

        /* update kinetic energy and temperature based on new velocities */
        Compute_Kinetic_Energy( system, data, mpi_data->comm_mesh3D );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* Velocity Verlet integrator for constant volume and constant temperature
 *  with Nose-Hoover thermostat.
 *
 * Reference: Understanding Molecular Simulation, Frenkel and Smit
 *  Academic Press Inc. San Diego, 1996 p. 388-391 */
/* Nose-Hoover thermostat: equations of motion, in the units of the code
 * (A, ps, amu; energies in amu A^2 / ps^2):
 *
 *   dx/dt    = v
 *   dv/dt    = F / m - v_xi * v
 *   dv_xi/dt = G_xi = (2 E_kin - N_f k_B T) / Q
 *   dxi/dt   = v_xi
 *
 * conserved: E_kin + E_pot + Q v_xi^2 / 2 + N_f k_B T xi
 *
 * 1 / Q, the inverse of the thermostat mass, comes from the keyword t_mass:
 * 1 / Q = t_mass * 1e-3 in 1 / (amu A^2). This is the meaning t_mass had for the
 * Nose-Hoover thermostat in the manual and in the code before 2024 (0.16666 in the
 * example control files). control->Tau_T holds t_mass in seconds, which is what
 * the Berendsen thermostat needs; used as 1 / Q, as it was after that change of
 * units, the thermostat force was smaller by twelve orders of magnitude and the
 * run was an NVE run.
 *
 * The coupling time tau = sqrt(Q / (N_f k_B T)) is the time that codes with a
 * time-based input ask for (Tdamp of fix nvt in LAMMPS, one thermostat). With a
 * given t_mass it gets shorter as the system and the temperature grow. */
real Nose_Hoover_Inv_Mass( control_params const * const control )
{
    return control->Tau_T * 1.0e12;
}


/* called once at start, after the kinetic energy of step 0 is known: thermostat
 * force of step 0 and one line on the coupling.
 *
 * G_xi follows from the velocities and the target temperature, so it is computed
 * here for a restart too and not taken from the restart file (a file written by
 * an NVE or Berendsen run holds zero). xi, v_xi and v_xi_old of a restart come
 * from the file (Init_Simulation_Data). */
void Init_Nose_Hoover_Thermostat( reax_system const * const system,
        control_params const * const control, simulation_data * const data )
{
    real inv_Q, tau;

    inv_Q = Nose_Hoover_Inv_Mass( control );

    /* sys_en[E_KIN] is in kcal/mol */
    data->therm.G_xi = inv_Q * (2.0 * data->sys_en[E_KIN] / E_CONV
            - data->N_f * K_B * control->T);

    if ( system->my_rank == MASTER_NODE )
    {
        if ( inv_Q > 0.0 && control->T > 0.0 )
        {
            /* in fs */
            tau = 1.0e3 / SQRT( inv_Q * data->N_f * K_B * control->T );

            fprintf( stderr, "[INFO] Nose-Hoover thermostat: t_mass = %g is the inverse of the thermostat mass (times 1000, in 1/(amu A^2)); for this system at %.2f K that is a coupling time of %.2f fs (%.1f steps)\n",
                    control->Tau_T * 1.0e15, control->T, tau, tau / (control->dt * 1.0e3) );

            if ( tau < 5.0 * control->dt * 1.0e3 )
            {
                fprintf( stderr, "[WARNING] Nose-Hoover thermostat: the coupling time is shorter than 5 steps, which the integrator cannot follow accurately. Use a smaller t_mass (the coupling time grows as 1/sqrt(t_mass * atoms * temperature)) or a smaller time step.\n" );
            }
        }
        else
        {
            fprintf( stderr, "[WARNING] Nose-Hoover thermostat: t_mass = %g gives no coupling: the run is an NVE run\n",
                    control->Tau_T * 1.0e15 );
        }
    }
}


/* the iteration for the velocity of the thermostat at the end of a step must
 * converge in a few passes; all ranks see the same numbers and end together */
void Check_Nose_Hoover_Iteration( reax_system const * const system,
        simulation_data const * const data, int itr, real v_xi_new, real v_xi_old )
{
    if ( !isfinite(v_xi_new) || itr >= 100 )
    {
        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[ERROR] Nose-Hoover thermostat: the iteration for the thermostat velocity did not converge at step %d (pass %d: v_xi = %g, pass before: %g). The coupling is too strong for the time step (smaller t_mass or smaller dt), or the simulation has become unstable. Terminating...\n",
                    data->step, itr, v_xi_new, v_xi_old );
            fflush( stderr );
        }
        MPI_Barrier( MPI_COMM_WORLD );
        MPI_Abort( MPI_COMM_WORLD, NUMERIC_BREAKDOWN );
    }
}


int Velocity_Verlet_Nose_Hoover_NVT_Klein( reax_system * const system,
        control_params * const control, simulation_data * const data, storage * const workspace,
        reax_list ** const lists, output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int i, itr, steps, renbr, ret, ret_mpi;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, coef_v;
    real dt, dt_sqr;
    real my_ekin, new_ekin;
    real G_xi_new, v_xi_new, v_xi_old;
    rvec dx;
    thermostat *therm;
    reax_atom *atom;

    ret = SUCCESS;
    dt = control->dt;
    therm = &data->therm;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        dt_sqr = SQR(dt);

        /* velocity verlet, 1st part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;
            /* x(t + dt) = x + dt * v + dt^2 / 2 * (F / m - v_xi * v): the friction
             * of the thermostat is part of the acceleration */
            rvec_ScaledSum( dx, dt - 0.5 * dt_sqr * therm->v_xi, atom->v,
                    -0.5 * dt_sqr * F_CONV * inv_m, atom->f );
            rvec_Add( system->my_atoms[i].x, dx );
            rvec_Copy( atom->f_old, atom->f );
        }
    
        /* Compute xi(t + dt) */
        therm->xi += therm->v_xi * dt + 0.5 * dt_sqr * therm->G_xi;

        Reallocate_Part1( system, control, data, workspace, lists, mpi_data );

        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

        Reset( system, control, data, workspace, lists, renbr );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, data, lists[FAR_NBRS]->format );
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        /* Compute iteration constants for each atom's velocity */
        for ( i = 0; i < system->n; ++i ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;
            rvec_Scale( workspace->v_const[i], 1.0 - 0.5 * dt * therm->v_xi, atom->v );
            rvec_ScaledAdd( workspace->v_const[i], -0.5 * dt * inv_m * F_CONV, atom->f_old );
            rvec_ScaledAdd( workspace->v_const[i], -0.5 * dt * inv_m * F_CONV, atom->f );
        }
    
        v_xi_new = therm->v_xi_old + 2.0 * dt * therm->G_xi;
        my_ekin = G_xi_new = v_xi_old = 0;
        itr = 0;
        do {
            itr++;
    
            /* new values become old in this iteration */
            v_xi_old = v_xi_new;
    
            my_ekin = 0;
            for ( i = 0; i < system->n; ++i ) {
                atom = &system->my_atoms[i];
                coef_v = 1.0 / (1.0 + 0.5 * dt * v_xi_old);
                rvec_Scale( atom->v, coef_v, workspace->v_const[i] );
                my_ekin += 0.5 * system->reax_param.sbp[atom->type].mass
                        * rvec_Dot( atom->v, atom->v );
            }
    
            ret_mpi = MPI_Allreduce( &my_ekin, &new_ekin, 1, MPI_DOUBLE,
                    MPI_SUM, mpi_data->comm_mesh3D  );
            Check_MPI_Error( ret_mpi, __FILE__, __LINE__ );
    
            G_xi_new = Nose_Hoover_Inv_Mass( control )
                * ( 2.0 * new_ekin - data->N_f * K_B * control->T );
            v_xi_new = therm->v_xi + 0.5 * dt * ( therm->G_xi + G_xi_new );

            Check_Nose_Hoover_Iteration( system, data, itr, v_xi_new, v_xi_old );
        } while ( FABS(v_xi_new - v_xi_old) > 1e-5 );

        therm->v_xi_old = therm->v_xi;
        therm->v_xi = v_xi_new;
        therm->G_xi = G_xi_new;

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* Velocity Verlet integrator for constant pressure and constant temperature.
 *
 * NOTE: All box dimensions are scaled by the same amount, and
 * there is no change in the angles between axes. */
int Velocity_Verlet_Berendsen_NPT( reax_system * const system, control_params * const control,
        simulation_data * const data, storage * const workspace, reax_list ** const lists,
        output_controls * const out_control, mpi_datatypes * const mpi_data )
{
    int i, steps, renbr, ret;
    static int verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, dt;
    rvec dx;
    reax_atom *atom;

    ret = SUCCESS;
    dt = control->dt;
    steps = data->step - data->prev_steps;
    renbr = steps % control->reneighbor == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, dt, atom->v, -0.5 * F_CONV * inv_m * SQR(dt), atom->f );
            rvec_Add( atom->x, dx );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( atom->v, -0.5 * F_CONV * inv_m * dt, atom->f );
        }

        if ( renbr == TRUE ) {
            Update_Grid( system, control, MPI_COMM_WORLD );
        }

        Comm_Atoms( system, control, data, workspace, mpi_data, renbr );

        Reset( system, control, data, workspace, lists, renbr );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists, mpi_data );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, data, lists[FAR_NBRS]->format );
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace,
                lists, out_control, mpi_data );
    }

    if ( ret == SUCCESS ) {
        /* velocity verlet, 2nd part */
        for ( i = 0; i < system->n; i++ ) {
            atom = &system->my_atoms[i];
            inv_m = 1.0 / system->reax_param.sbp[atom->type].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( atom->v, -0.5 * dt * F_CONV * inv_m, atom->f );
        }

        Compute_Kinetic_Energy( system, data, mpi_data->comm_mesh3D );
        Compute_Pressure( system, control, data, mpi_data );
        Scale_Box( system, control, data, mpi_data );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}
