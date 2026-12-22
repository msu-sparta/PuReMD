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

#ifndef __GPU_ACKS2_H_
#define __GPU_ACKS2_H_

#include "../reax_types.h"


void GPU_ACKS2_Build_X( reax_system const * const, control_params const * const,
        reax_list const * const, cudaStream_t );

void GPU_ACKS2_Check_X( reax_system const * const, control_params const * const,
        cudaStream_t );

void GPU_ACKS2( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const, mpi_datatypes * const,
        cudaStream_t );

void GPU_ACKS2_Ghosts( reax_system const * const, control_params const * const,
        storage * const, mpi_datatypes * const, cudaStream_t );

int GPU_ACKS2_Large_Domains( reax_system const * const, control_params const * const );

int const * GPU_ACKS2_Row_Order( reax_system const * const, control_params const * const );

real const * GPU_ACKS2_Reference_Charges( reax_system const * const,
        control_params const * const, cudaStream_t );

void GPU_ACKS2_Forces( reax_system const * const, control_params const * const,
        rvec * const, int, real * const, int, cudaStream_t );


#endif
