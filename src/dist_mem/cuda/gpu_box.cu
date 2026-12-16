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

#include "gpu_box.h"

#include "gpu_integrate.h"
#include "gpu_system_props.h"
#include "gpu_utils.h"

#include "../box.h"
#include "../comm_tools.h"


/* number of box changes so far (NPT): the grid of the next reneighboring step and the
 * displacement checks of the lists compare with it (gpu_integrate.cu) */
int gpu_box_gen = 0;


/* factor of a box length in one step of the Berendsen barostat; pressures in GPa,
 * coupling time tau_p in ps (Scale_Box in ../box.c) */
static real Berendsen_Box_Factor( real dt, real tau_p, real p, real p_target )
{
    real base, mu;

    base = 1.0 + (dt / tau_p) * (p - p_target);
    mu = (base > 0.0) ? POW( base, 1.0 / 3.0 ) : MIN_dV;

    if ( mu < MIN_dV )
    {
        mu = MIN_dV;
    }
    else if ( mu > MAX_dV )
    {
        mu = MAX_dV;
    }

    return mu;
}


/* Berendsen barostat and thermostat at the end of an NPT step (ensemble_type 3 and 4),
 * as Scale_Box in ../box.c: the pressure of the step (GPU_Compute_Pressure) gives the
 * factor of each box length, the temperature the factor of the velocities. The box
 * stays orthogonal: the positions of the native atoms and the box lengths are scaled
 * (from the origin, the lower corner of the box), the ghost atoms follow with the next
 * exchange of positions, and the domains of the ranks scale with the box. iNPT: one
 * factor from the mean pressure; sNPT: one factor per direction from the pressure in
 * that direction. */
void GPU_Scale_Box( reax_system *system, control_params *control,
        storage *workspace, simulation_data *data, mpi_datatypes *mpi_data )
{
    int d;
    real dt, lambda;
    rvec mu;

    dt = control->dt;

    /* pressure scaler */
    if ( control->ensemble == iNPT )
    {
        mu[0] = Berendsen_Box_Factor( dt, control->Tau_P[0], data->iso_bar.P, control->P[0] );
        mu[1] = mu[0];
        mu[2] = mu[0];
    }
    else
    {
        for ( d = 0; d < 3; ++d )
        {
            mu[d] = Berendsen_Box_Factor( dt, control->Tau_P[d], data->tot_press[d], control->P[d] );
        }
    }

    /* temperature scaler (Tau_T in s, dt in ps), as GPU_Thermostat_Berendsen */
    lambda = 1.0 + ((dt * 1.0e-12) / control->Tau_T)
        * (control->T / data->therm.T - 1.0);

    if ( lambda < MIN_dT )
    {
        lambda = MIN_dT;
    }

    lambda = SQRT( lambda );

    if ( lambda > MAX_dT )
    {
        lambda = MAX_dT;
    }

    /* scale velocities and positions at t + dt */
    GPU_Scale_Velocities_NPT( system, control, lambda, mu );

    GPU_Scale_Kinetic_Energy( data, lambda );

    /* update the box and the domains */
    system->big_box.box[0][0] *= mu[0];
    system->big_box.box[1][1] *= mu[1];
    system->big_box.box[2][2] *= mu[2];

    Make_Consistent( &system->big_box );
    Setup_My_Box( system, control );
    Setup_My_Ext_Box( system, control );
    Update_Comm( system );

    sCudaMemcpyAsync( system->d_big_box, &system->big_box, sizeof(simulation_box),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->d_my_box, &system->my_box, sizeof(simulation_box),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );
    sCudaMemcpyAsync( system->d_my_ext_box, &system->my_ext_box, sizeof(simulation_box),
            cudaMemcpyHostToDevice, control->gpu_streams[0], __FILE__, __LINE__ );

    ++gpu_box_gen;
}
