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

#ifndef __GPU_BOX_H_
#define __GPU_BOX_H_

#include "../reax_types.h"


extern int gpu_box_gen;


/* NPT: square of the largest displacement of an atom for which a list built with
 * the given skin at box lengths L_ref stays valid at box lengths L0, L1, L2: half of
 * the skin less the change of the box (see GPU_Displacement_Exceeded in
 * gpu_integrate.cu); negative when no margin is left, so that any displacement
 * exceeds it */
GPU_HOST_DEVICE static inline real GPU_Box_Margin_Thr2( real skin, real const * const L_ref,
        real L0, real L1, real L2 )
{
    real h;

    h = 0.5 * (skin - SQRT( SQR( L0 - L_ref[0] ) + SQR( L1 - L_ref[1] )
                + SQR( L2 - L_ref[2] ) ));

    return (h > 0.0) ? h * h : -1.0;
}


void GPU_Scale_Box( reax_system *, control_params *,
        storage *, simulation_data *, mpi_datatypes *);


#endif
