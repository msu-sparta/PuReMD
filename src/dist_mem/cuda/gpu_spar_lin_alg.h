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

#ifndef __GPU_LIN_ALG_H_
#define __GPU_LIN_ALG_H_

#include "../reax_types.h"


void GPU_Dist_Rvec2( reax_system const * const, control_params const * const,
        storage * const, mpi_datatypes * const, rvec2 * const, cudaStream_t );

void GPU_Dist_Real( reax_system const * const, control_params const * const,
        storage * const, mpi_datatypes * const, real * const, cudaStream_t );

int GPU_dual_SDM( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_SDM( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, real const * const, real,
        real * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_dual_CG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_Dual_CG_X_Sum( real * const );

int GPU_QEq_Ghost_X( reax_system const * const, control_params const * const );

void GPU_Dual_CG_Last_Res( real * const );

int GPU_Dual_CG_Diag( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const, sparse_matrix const * const,
        rvec2 const * const, rvec2 * const, mpi_datatypes * const, real * const,
        rvec2 * const, cudaStream_t );

int GPU_Dual_CG_Tight( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, rvec2 * const, mpi_datatypes * const, cudaStream_t );

int GPU_CG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, real const * const, real,
        real * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_dual_BiCGStab( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_BiCGStab( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, real const * const, real,
        real * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_dual_PIPECG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_PIPECG( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, real const * const, real,
        real * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_dual_PIPECR( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, rvec2 const * const, real,
        rvec2 * const, mpi_datatypes * const, int, cudaStream_t );

int GPU_PIPECR( reax_system const * const, control_params const * const,
        simulation_data * const, storage * const,
        sparse_matrix const * const, real const * const, real,
        real * const, mpi_datatypes * const, int, cudaStream_t );

/* transposed copy of the FSAI factor, built when the factor is (gpu_forces.cu) */
void GPU_Fsai_Transpose( int, int, int, int, cudaStream_t );


#endif
