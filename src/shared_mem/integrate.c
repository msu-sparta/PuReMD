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

#include "integrate.h"

#include "allocate.h"
#include "box.h"
#include "charges.h"
#include "forces.h"
#include "grid.h"
#include "neighbors.h"
#include "reset_tools.h"
#include "system_props.h"
#include "vector.h"


/* Velocity Verlet integrator for microcanonical ensemble. */
int32_t Velocity_Verlet_NVE( reax_system * const system, control_params * const control,
        simulation_data * const data, static_storage * const workspace,
        reax_list ** const lists, output_controls * const out_control )
{
    uint32_t i;
    bool renbr;
    int32_t ret;
    static bool verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, scalar1, scalar2;
    rvec dx;

    ret = SUCCESS;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;
    scalar1 = -0.5 * control->dt * F_CONV;
    scalar2 = -0.5 * SQR( control->dt ) * F_CONV;

    if ( verlet_part1_done == FALSE ) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar1, scalar2) private(i, inv_m, dx)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, control->dt, system->atoms[i].v,
                    scalar2 * inv_m, system->atoms[i].f );

            control->update_atom_position( system->atoms[i].x, dx,
                    system->atoms[i].rel_map, &system->box );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( system->atoms[i].v,
                    scalar1 * inv_m, system->atoms[i].f );
        }

        if ( renbr == TRUE ) {
            Reallocate_Part1( system, workspace );

            Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
            Reorder_Atoms( system, workspace, control );
#endif
        }

        Reset( system, control, data, workspace );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, workspace, lists );
            workspace->realloc.far_nbrs = TRUE;
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace, lists,
                out_control, FALSE );
    }

    if ( ret == SUCCESS ) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar1) private(i, inv_m)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( system->atoms[i].v,
                    scalar1 * inv_m, system->atoms[i].f );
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
int32_t Velocity_Verlet_Berendsen_NVT( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i;
    bool renbr;
    int32_t ret;
    static bool verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, scalar1, scalar2, lambda;
    rvec dx;

    ret = SUCCESS;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;
    scalar1 = -0.5 * control->dt * F_CONV;
    scalar2 = -0.5 * SQR( control->dt ) * F_CONV;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar1, scalar2) private(i, inv_m, dx)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, control->dt, system->atoms[i].v, scalar2 * inv_m, system->atoms[i].f );

            control->update_atom_position( system->atoms[i].x, dx, system->atoms[i].rel_map, &system->box );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( system->atoms[i].v, scalar1 * inv_m, system->atoms[i].f );
        }

        Reallocate_Part1( system, workspace );

        if ( renbr == TRUE ) {
            Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
            Reorder_Atoms( system, workspace, control );
#endif
        }

        Reset( system, control, data, workspace );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, workspace, lists );
            workspace->realloc.far_nbrs = TRUE;
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace, lists,
                out_control, FALSE );
    }

    if ( ret == SUCCESS ) {
        /* velocity verlet, 2nd part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar1) private(i, inv_m)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( system->atoms[i].v, scalar1 * inv_m, system->atoms[i].f );
        }

        Compute_Kinetic_Energy( system, data );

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
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, lambda) private(i)
#endif
        for ( i = 0; i < system->N; ++i ) {
            rvec_Scale( system->atoms[i].v, lambda, system->atoms[i].v );
        }

        /* update kinetic energy and temperature based on new velocities */
        Compute_Kinetic_Energy( system, data );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* inverse of the mass Q of the Nose-Hoover thermostat, in 1 / (amu A^2)
 *
 * The keyword t_mass is the coupling time tau of the thermostat in fs, for the
 * Nose-Hoover thermostat as for the Berendsen thermostat (control->Tau_T holds
 * it in seconds). The thermostat mass follows from it as
 *
 *   Q = N_f k_B T tau^2,   so that   G_xi = (T_now / T - 1) / tau^2
 *
 * which is the definition of Tdamp of fix nvt in LAMMPS (with one thermostat,
 * tchain 1) and the meaning of t_mass in the distributed-memory code. A coupling
 * time gives the same thermostat for a small and for a large system. Until
 * Dec 2026 t_mass was used as the inverse of the thermostat mass for this
 * ensemble (0.16666 in the example files) without the conversion from fs, so
 * the thermostat had no effect; Init_Nose_Hoover_Thermostat stops a run whose
 * t_mass is still such a number. T is the target temperature of the step, so
 * Q follows a temperature ramp, as in LAMMPS. */
static real Nose_Hoover_Inv_Mass( control_params const * const control,
        simulation_data const * const data )
{
    /* coupling time in ps */
    const real tau = control->Tau_T * 1.0e12;

    return 1.0 / (data->N_f * K_B * control->T * SQR( tau ));
}


/* called once at start, after the kinetic energy of step 0 is known: checks
 * the coupling time and sets the thermostat force of step 0.
 *
 * G_xi follows from the velocities and the target temperature, so it is computed
 * here for a restart too and not taken from the restart file (a file written by
 * an NVE or Berendsen run holds zero). xi, v_xi and v_xi_old of a restart come
 * from the file (Init_Simulation_Data). */
void Init_Nose_Hoover_Thermostat( control_params const * const control,
        simulation_data * const data )
{
    /* coupling time and time step in fs */
    const real tau = control->Tau_T * 1.0e15;
    const real dt = control->dt * 1.0e3;

    if ( !(control->T > 0.0) ) {
        fprintf( stderr, "[ERROR] Nose-Hoover thermostat: the target temperature must be positive (it is %g K). Terminating...\n",
                control->T );
        exit( INVALID_INPUT );
    }

    if ( !(tau >= 5.0 * dt) ) {
        fprintf( stderr, "[ERROR] Nose-Hoover thermostat: t_mass = %g fs is a coupling time of %.2f steps (dt = %g fs); at least 5 steps are needed, about 100 steps are usual. t_mass is the coupling time of the thermostat in fs (as Tdamp of fix nvt in LAMMPS). It used to be the inverse of the thermostat mass for this ensemble: a value such as 0.16666 from an older control file must be replaced. Terminating...\n",
                tau, tau / dt, dt );
        exit( INVALID_INPUT );
    }

    /* E_Kin is in kcal/mol */
    data->therm.G_xi = Nose_Hoover_Inv_Mass( control, data )
        * (2.0 * data->E_Kin / E_CONV - data->N_f * K_B * control->T);

    fprintf( stderr, "[INFO] Nose-Hoover thermostat: coupling time t_mass = %g fs (%.1f steps), target %.2f K\n",
            tau, tau / dt, control->T );

    if ( tau < 20.0 * dt ) {
        fprintf( stderr, "[WARNING] Nose-Hoover thermostat: a coupling time below 20 steps is a stiff thermostat (the temperature oscillates with a period of about 4.4 coupling times); about 100 steps are usual\n" );
    }
}


/* Velocity Verlet integrator for constant volume and constant temperature
 *  with Nose-Hoover thermostat.
 *
 * Reference: Understanding Molecular Simulation, Frenkel and Smit
 *  Academic Press Inc. San Diego, 1996 p. 388-391 */
int32_t Velocity_Verlet_Nose_Hoover_NVT_Klein( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i, itr;
    bool renbr;
    int32_t ret;
    static bool verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, scalar1, scalar2, scalar3, scalar4, coef_v;
    real E_kin_new, G_xi_new, v_xi_new, v_xi_old;
    rvec dx;
    thermostat *therm;

    ret = SUCCESS;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;
    scalar1 = -0.5 * control->dt * F_CONV;
    scalar2 = -0.5 * SQR( control->dt ) * F_CONV;
    scalar3 = -0.5 * control->dt;
    scalar4 = -0.5 * SQR( control->dt );
    therm = &data->therm;

    if ( verlet_part1_done == FALSE ) {
        /* Compute x(t + dt) and copy old forces */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar1, scalar2) private(i, inv_m, dx)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            rvec_ScaledSum( dx, control->dt + scalar4 * therm->v_xi, system->atoms[i].v,
                    scalar2 * inv_m, system->atoms[i].f );

            control->update_atom_position( system->atoms[i].x, dx,
                    system->atoms[i].rel_map, &system->box );

            rvec_Copy( workspace->f_old[i], system->atoms[i].f );
        }

        /* Compute xi(t + dt) */
        therm->xi += therm->v_xi * control->dt + 0.5 * SQR( control->dt ) * therm->G_xi;

        if ( renbr == TRUE ) {
            Reallocate_Part1( system, workspace );

            Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
            Reorder_Atoms( system, workspace, control );
#endif
        }

        Reset( system, control, data, workspace );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, workspace, lists );
            workspace->realloc.far_nbrs = TRUE;
        }
    }

    if ( ret == SUCCESS ) {
        /* Calculate Forces at time (t + dt) */
        ret = Compute_Forces( system, control, data, workspace, lists,
                out_control, FALSE );
    }

    if ( ret == SUCCESS ) {
        /* Compute iteration constants for each atom's velocity */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, scalar3) private(i, inv_m)
#endif
        for ( i = 0; i < system->N; ++i ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            rvec_Scale( workspace->v_const[i],
                    1.0 + scalar3 * therm->v_xi, system->atoms[i].v );
            rvec_ScaledAdd( workspace->v_const[i],
                    scalar1 * inv_m, workspace->f_old[i] );
            rvec_ScaledAdd( workspace->v_const[i],
                    scalar1 * inv_m, system->atoms[i].f );
        }

        v_xi_new = therm->v_xi_old + 2.0 * control->dt * therm->G_xi;
        E_kin_new = 0.0;
        G_xi_new = 0.0;
        v_xi_old = 0.0;
        itr = 0;
        do {
            itr++;
            v_xi_old = v_xi_new;
            coef_v = 1.0 / (1.0 + 0.5 * control->dt * v_xi_old);
            E_kin_new = 0.0;

#if defined(_OPENMP)
            #pragma omp parallel for schedule(dynamic,32) shared(system) private(i) reduction(+: E_kin_new)
#endif
            for ( i = 0; i < system->N; ++i ) {
                rvec_Scale( system->atoms[i].v, coef_v, workspace->v_const[i] );

                E_kin_new += 0.5 * system->reax_param.sbp[system->atoms[i].type].mass
                        * rvec_Dot( system->atoms[i].v, system->atoms[i].v );
            }

            /* E_kin_new is in amu A^2 / ps^2 */
            G_xi_new = Nose_Hoover_Inv_Mass( control, data )
                * (2.0 * E_kin_new - data->N_f * K_B * control->T);
            v_xi_new = therm->v_xi + 0.5 * control->dt * (therm->G_xi + G_xi_new);

            /* the iteration must converge in a few passes */
            if ( !isfinite( v_xi_new ) || itr >= 100 ) {
                fprintf( stderr, "[ERROR] Nose-Hoover thermostat: the iteration for the thermostat velocity did not converge at step %u (pass %u: v_xi = %g, pass before: %g). The coupling is too strong for the time step (larger t_mass or smaller dt), or the simulation has become unstable. Terminating...\n",
                        data->step, itr, v_xi_new, v_xi_old );
                exit( NUMERIC_BREAKDOWN );
            }
        } while ( FABS( v_xi_new - v_xi_old ) > 1.0e-5 );

        therm->v_xi_old = therm->v_xi;
        therm->v_xi = v_xi_new;
        therm->G_xi = G_xi_new;

        /* update kinetic energy and temperature based on new velocities
         * (the output of a Nose-Hoover run showed the values of step 0) */
        Compute_Kinetic_Energy( system, data );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* Velocity Verlet integrator for constant pressure and constant temperature
 * with a Berendsen thermostat.
 *
 * NOTE: All box dimensions are scaled by the same amount, and
 * there is no change in the angles between axes. */
int32_t Velocity_Verlet_Berendsen_Isotropic_NPT( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i;
    bool renbr;
    int32_t ret;
    static bool verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real inv_m, dt, lambda, mu;
    rvec dx;

    ret = SUCCESS;
    dt = control->dt;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system) private(i, inv_m, dx)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, dt, system->atoms[i].v,
                    F_CONV * inv_m * -0.5 * SQR(dt), system->atoms[i].f );

            control->update_atom_position( system->atoms[i].x, dx, system->atoms[i].rel_map, &system->box );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( system->atoms[i].v,
                    F_CONV * inv_m * -0.5 * dt, system->atoms[i].f );
        }

        if ( renbr == TRUE ) {
            Update_Grid( system );

            Reallocate_Part1( system, workspace );

            Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
            Reorder_Atoms( system, workspace, control );
#endif
        }

        Reset( system, control, data, workspace );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, workspace, lists );
            workspace->realloc.far_nbrs = TRUE;
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace, lists,
                out_control, FALSE );
    }

    if ( ret == SUCCESS ) {
        /* velocity verlet, 2nd part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system) private(i, inv_m)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute v(t + dt) */
            rvec_ScaledAdd( system->atoms[i].v,
                    -0.5 * dt * F_CONV * inv_m, system->atoms[i].f );
        }

        Compute_Kinetic_Energy( system, data );

        Compute_Pressure_Isotropic( system, control, data, out_control );

        /* pressure scaler, from the mean pressure (GPa) */
        mu = POW( 1.0 + (dt / control->Tau_P[0])
                * (data->iso_bar.P - control->P[0]), 1.0 / 3.0 );

        /* NaN (the volume factor was negative) also gives the lower limit */
        if ( !(mu >= MIN_dV) ) {
            mu = MIN_dV;
        } else if ( mu > MAX_dV ) {
            mu = MAX_dV;
        }

        /* temperature scaler */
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
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, lambda, mu) private(i)
#endif
        for ( i = 0; i < system->N; ++i ) {
            rvec_Scale( system->atoms[i].v, lambda, system->atoms[i].v );

            /* IMPORTANT: What Adri does with scaling positions first to
             * unit coordinates and then back to cartesian coordinates essentially
             * is scaling the coordinates with mu^2. However, this causes unphysical
             * modifications on the system because box dimensions
             * are being scaled with mu! We need to discuss this with Adri! */
            rvec_Scale( system->atoms[i].x, mu, system->atoms[i].x );
        }

        /* update kinetic energy and temperature based on new velocities */
        Compute_Kinetic_Energy( system, data );

        Update_Box_Isotropic( &system->box, mu );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/* Perform simulation using constant pressure and temperature (NPT ensemble)
 * with a Berendsen thermostat and the Velocity Verlet integrator. */
int32_t Velocity_Verlet_Berendsen_Semi_Isotropic_NPT( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i;
    bool renbr;
    int32_t ret;
    static bool verlet_part1_done = FALSE, gen_nbr_list = FALSE;
    real dt, inv_m, lambda;
    rvec dx, mu;

    ret = SUCCESS;
    dt = control->dt;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;

    if ( verlet_part1_done == FALSE ) {
        /* velocity verlet, 1st part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, dt) private(i, inv_m, dx)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

            /* Compute x(t + dt) */
            rvec_ScaledSum( dx, dt, system->atoms[i].v,
                    -0.5 * F_CONV * inv_m * SQR(dt), system->atoms[i].f );

            control->update_atom_position( system->atoms[i].x, dx, system->atoms[i].rel_map, &system->box );

            /* Compute v(t + dt/2) */
            rvec_ScaledAdd( system->atoms[i].v,
                    -0.5 * F_CONV * inv_m * dt, system->atoms[i].f );
        }

        if ( renbr == TRUE ) {
            Update_Grid( system );

            Reallocate_Part1( system, workspace );

            Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
            Reorder_Atoms( system, workspace, control );
#endif
        }

        Reset( system, control, data, workspace );

        verlet_part1_done = TRUE;
    }

    Reallocate_Part2( system, control, data, workspace, lists );

    if ( renbr == TRUE && gen_nbr_list == FALSE ) {
        ret = Generate_Neighbor_Lists( system, control, data, workspace, lists );

        if ( ret == SUCCESS ) {
            gen_nbr_list = TRUE;
        } else {
            Estimate_Num_Neighbors( system, control, workspace, lists );
            workspace->realloc.far_nbrs = TRUE;
        }
    }

    if ( ret == SUCCESS ) {
        ret = Compute_Forces( system, control, data, workspace, lists,
                out_control, FALSE );
    }

    if ( ret == SUCCESS ) {
        /* velocity verlet, 2nd part */
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, dt) private(i, inv_m)
#endif
        for ( i = 0; i < system->N; i++ ) {
            inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;
            /* Compute v(t + dt) */
            rvec_ScaledAdd( system->atoms[i].v,
                    -0.5 * dt * F_CONV * inv_m, system->atoms[i].f );
        }

        Compute_Kinetic_Energy( system, data );

        Compute_Pressure_Isotropic( system, control, data, out_control );

        /* pressure scaler */
        for ( i = 0; i < 3; ++i ) {
            mu[i] = POW( 1.0 + (dt / control->Tau_P[i])
                    * (data->tot_press[i] - control->P[i]), 1.0 / 3.0 );

            /* NaN (the volume factor was negative) also gives the lower limit */
            if ( !(mu[i] >= MIN_dV) ) {
                mu[i] = MIN_dV;
            } else if ( mu[i] > MAX_dV ) {
                mu[i] = MAX_dV;
            }
        }

        /* temperature scaler */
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
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, lambda, mu) private(i)
#endif
        for ( i = 0; i < system->N; ++i ) {
            rvec_Scale( system->atoms[i].v, lambda, system->atoms[i].v );

            /* IMPORTANT: What Adri does with scaling positions first to
             * unit coordinates and then back to cartesian coordinates essentially
             * is scaling the coordinates with mu^2. However, this causes unphysical
             * modifications on the system because box dimensions
             * are being scaled with mu! We need to discuss this with Adri! */
            rvec_Multiply( system->atoms[i].x, mu, system->atoms[i].x );
        }

        /* update kinetic energy and temperature based on new velocities */
        Compute_Kinetic_Energy( system, data );

        Update_Box_Semi_Isotropic( &system->box, mu );

        verlet_part1_done = FALSE;
        gen_nbr_list = FALSE;
    }

    return ret;
}


/************************************************/
/* BELOW FUNCTIONS ARE NOT BEING USED ANYMORE!  */
/************************************************/
#if defined(ANISOTROPIC)
int32_t Velocity_Verlet_Nose_Hoover_NVT( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i;
    bool renbr;
    int32_t ret;
    real inv_m;
    real dt = control->dt;
    real dt_sqr = SQR(dt);
    rvec dx;

    ret = SUCCESS;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;

#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, dt, dt_sqr) private(i, inv_m, dx)
#endif
    for ( i = 0; i < system->N; i++ ) {
        inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

        /* Compute x(t + dt) */
        rvec_ScaledSum( dx, dt, system->atoms[i].v,
                -0.5 * dt_sqr * F_CONV * inv_m, system->atoms[i].f );

        Update_Atom_Position_Triclinic( control, &system->box,
                system->atoms[i].x, dx, system->atoms[i].rel_map );

        /* Compute v(t + dt/2) */
        rvec_ScaledAdd( system->atoms[i].v,
                -0.5 * dt * data->therm.xi, system->atoms[i].v );
        rvec_ScaledAdd( system->atoms[i].v,
                -0.5 * dt * F_CONV * inv_m, system->atoms[i].f );
    }

    /* Compute zeta(t + dt/2), E_Kininetic(t + dt/2)
     * IMPORTANT: What will be the initial value of zeta? and what is g? */
    data->therm.xi += 0.5 * dt * control->Tau_T
        * (2.0 * data->E_Kin - data->N_f * K_B / F_CONV * control->T);

    if ( renbr == TRUE ) {
        Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
        Reorder_Atoms( system, workspace, control );
#endif
    }

    Generate_Neighbor_Lists( system, control, data, workspace, lists );

    fprintf(out_control->log, "nbrs-");
    fflush( out_control->log );

    Reset( system, control, data, workspace );
    fprintf(out_control->log, "reset-");
    fflush( out_control->log );

//    Compute_Charges( system, control, workspace, out_control );
//    fprintf( out_control->log, "qeq-" );
//    fflush( out_control->log );

    Compute_Forces( system, control, data, workspace, lists, out_control, FALSE );
    fprintf(out_control->log, "forces\n");
    fflush( out_control->log );

    Compute_Kinetic_Energy( system, data );

#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) shared(system, dt) private(i, inv_m)
#endif
    for ( i = 0; i < system->N; i++ ) {
        inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

        /* compute v(t + dt) */
        rvec_ScaledAdd( system->atoms[i].v,
                -0.5 * dt * data->therm.xi, system->atoms[i].v );
        rvec_ScaledAdd( system->atoms[i].v,
                -0.5 * dt * F_CONV * inv_m, system->atoms[i].f );
    }

    /* Compute zeta(t + dt) */
    data->therm.xi += 0.5 * dt * control->Tau_T
        * (2.0 * data->E_Kin - data->N_f * K_B / F_CONV * control->T);

    fprintf( out_control->log, "Xi: %8.3f %8.3f %8.3f\n",
             data->therm.xi, data->E_Kin, data->N_f * K_B / F_CONV * control->T );
    fflush( out_control->log );

    return ret;
}


int32_t Velocity_Verlet_Isotropic_NPT( reax_system * const system,
        control_params * const control, simulation_data * const data,
        static_storage * const workspace, reax_list ** const lists,
        output_controls * const out_control )
{
    uint32_t i, itr;
    bool renbr;
    int32_t ret;
    real deps, v_eps_new = 0, v_eps_old = 0, G_xi_new;
    real dxi, v_xi_new = 0, v_xi_old = 0, a_eps_new;
    real inv_m, exp_deps, inv_3V;
    real E_kin, P_int, P_int_const;
    real coef_v, coef_v_eps;
    real dt = control->dt;
    real dt_sqr = SQR( dt );
    thermostat *therm = &data->therm;
    isotropic_barostat *iso_bar = &data->iso_bar;
    simulation_box *box = &system->box;
    rvec dx, dv;

    ret = SUCCESS;
    renbr = ((data->step - data->prev_steps) % control->reneighbor) == 0 ? TRUE : FALSE;

    // Here we just calculate how much to increment eps, xi, v_eps, v_xi.
    // Commits are done after positions and velocities of atoms are updated
    // because position, velocity updates uses v_eps, v_xi terms;
    // yet we need EXP( deps ) to be able to calculate
    // positions and velocities accurately.
    iso_bar->a_eps = control->Tau_P *
                     ( 3.0 * box->volume * (iso_bar->P - control->P) +
                       6.0 * data->E_Kin / data->N_f ) - iso_bar->v_eps * therm->v_xi;
    deps = dt * iso_bar->v_eps + 0.5 * dt_sqr * iso_bar->a_eps;
    exp_deps = EXP( deps );

    therm->G_xi = control->Tau_T * ( 2.0 * data->E_Kin
            + SQR( iso_bar->v_eps ) / control->Tau_P
            - (data->N_f + 1) * K_B * control->T );
    dxi = therm->v_xi * dt + 0.5 * therm->G_xi * dt_sqr;

    fprintf(out_control->log, "a: %12.6f   eps: %12.6f   deps: %12.6f\n",
            iso_bar->a_eps, iso_bar->v_eps, iso_bar->eps);
    fprintf(out_control->log, "G: %12.6f   xi : %12.6f   dxi : %12.6f\n",
            therm->G_xi, therm->v_xi, therm->xi );

    // Update positions and velocities
    // NOTE: v_old, v_xi_old, v_eps_old are meant to be the old values
    // in the iteration not the old values at time t or before!
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic,32) \
        shared(system, workspace, data, iso_bar, therm, exp_deps, dt) private(i, inv_m, dx)
#endif
    for ( i = 0; i < system->N; i++ ) {
        inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

        /* Compute x(t + dt) */
        rvec_ScaledSum( workspace->a[i], -1.0 * F_CONV * inv_m, system->atoms[i].f,
                -1.0 * ( (2.0 + 3.0 / data->N_f) * iso_bar->v_eps + therm->v_xi ),
                system->atoms[i].v );

        rvec_ScaledSum( dx, dt, system->atoms[i].v,
                0.5 * dt_sqr, workspace->a[i] );

        control->update_atom_position( system->atoms[i].x, dx, system->atoms[i].rel_map, &system->box );

        rvec_Scale( system->atoms[i].x, exp_deps, system->atoms[i].x );
    }

    // Commit updates
    therm->xi += dxi;
    iso_bar->eps += deps;
    Update_Box_Isotropic( &system->box, EXP( 3.0 * iso_bar->eps ) );

    if ( renbr == TRUE ) {
        Bin_Atoms( system, workspace );

#if defined(REORDER_ATOMS)
        Reorder_Atoms( system, workspace, control );
#endif
    }

    /* Calculate new forces, f(t + dt) */
    Generate_Neighbor_Lists( system, control, data, workspace, lists );

    fprintf( out_control->log, "nbrs-" );
    fflush( out_control->log );

//    Compute_Charges( system, control, workspace, out_control );
//    fprintf( out_control->log, "qeq-" );
//    fflush( out_control->log );

    Reset( system, control, data, workspace );
    fprintf(out_control->log, "reset-");
    fflush( out_control->log );

    Compute_Forces( system, control, data, workspace, lists, out_control, FALSE );
    fprintf(out_control->log, "forces\n");
    fflush( out_control->log );

    // Compute iteration constants for each atom's velocity and for P_internal
    // Compute kinetic energy for initial velocities of the iteration
    P_int_const = 0.0;
    E_kin = 0.0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic,32) \
        shared(system, workspace, data, exp_deps, dt) private(i, inv_m, dv) reduction(+: E_kin, P_int_const)
#endif
    for ( i = 0; i < system->N; ++i ) {
        inv_m = 1.0 / system->reax_param.sbp[system->atoms[i].type].mass;

        rvec_ScaledSum( dv, 0.5 * dt, workspace->a[i],
                -0.5 * dt * F_CONV * inv_m, system->atoms[i].f );
        rvec_Add( dv, system->atoms[i].v );
        rvec_Scale( workspace->v_const[i], exp_deps, dv );

        P_int_const += ( -1.0 * F_CONV * rvec_Dot( system->atoms[i].f, system->atoms[i].x ) );

        E_kin += (0.5 * system->reax_param.sbp[system->atoms[i].type].mass
                * rvec_Dot( system->atoms[i].v, system->atoms[i].v ) );
    }

    // Compute initial p_int
    inv_3V = 1.0 / (3.0 * system->box.volume);
    P_int = inv_3V * ( 2.0 * E_kin + P_int_const );

    v_xi_new = therm->v_xi_old + 2.0 * dt * therm->G_xi;
    v_eps_new = iso_bar->v_eps_old + 2.0 * dt * iso_bar->a_eps;

    itr = 0;
    do {
        itr++;
        // new values become old in this iteration
        v_xi_old = v_xi_new;
        v_eps_old = v_eps_new;

#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) \
            shared(system, workspace, data, dt, exp_deps, v_eps_old, v_xi_old) private(i, coef_v)
#endif
        for ( i = 0; i < system->N; ++i ) {
            coef_v = 1.0 / (1.0 + 0.5 * dt * exp_deps *
                            ( (2.0 + 3.0 / data->N_f) * v_eps_old + v_xi_old ) );
            rvec_Scale( system->atoms[i].v, coef_v, workspace->v_const[i] );
        }


        coef_v_eps = 1.0 / (1.0 + 0.5 * dt * v_xi_old);
        a_eps_new = 3.0 * control->Tau_P *
                    ( system->box.volume * (P_int - control->P) + 2.0 * E_kin / data->N_f );
        v_eps_new = coef_v_eps * ( iso_bar->v_eps +
                                   0.5 * dt * ( iso_bar->a_eps + a_eps_new ) );

        G_xi_new = control->Tau_T * ( 2.0 * E_kin
                + SQR( v_eps_old ) / control->Tau_P
                - (data->N_f + 1) * K_B * control->T );
        v_xi_new = therm->v_xi + 0.5 * dt * ( therm->G_xi + G_xi_new );

        E_kin = 0.0;
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic,32) \
            shared(system) private(i) reduction(+: E_kin)
#endif
        for ( i = 0; i < system->N; ++i ) {
            E_kin += (0.5 * system->reax_param.sbp[system->atoms[i].type].mass *
                      rvec_Dot( system->atoms[i].v, system->atoms[i].v ) );
        }

        P_int = inv_3V * ( 2.0 * E_kin + P_int_const );

        fprintf( out_control->log,
                 "itr %d E_kin: %8.3f veps_n:%8.3f veps_o:%8.3f vxi_n:%8.3f vxi_o: %8.3f\n",
                 itr, E_kin, v_eps_new, v_eps_old, v_xi_new, v_xi_old );
    } while ( FABS(v_eps_new - v_eps_old) + FABS(v_xi_new - v_xi_old) > 2e-3 );

    therm->v_xi_old = therm->v_xi;
    therm->v_xi = v_xi_new;
    therm->G_xi = G_xi_new;

    iso_bar->v_eps_old = iso_bar->v_eps;
    iso_bar->v_eps = v_eps_new;
    iso_bar->a_eps = a_eps_new;

    fprintf( out_control->log, "V: %8.3ff\tsides{%8.3f, %8.3f, %8.3f}\n",
             system->box.volume,
             system->box.box[0][0], system->box.box[1][1], system->box.box[2][2] );
    fprintf(out_control->log, "eps:\ta- %8.3f  v- %8.3f  eps- %8.3f\n",
            iso_bar->a_eps, iso_bar->v_eps, iso_bar->eps);
    fprintf(out_control->log, "xi: \tG- %8.3f  v- %8.3f  xi - %8.3f\n",
            therm->G_xi, therm->v_xi, therm->xi);

    return ret;
}
#endif
