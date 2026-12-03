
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

/* setenv */
#if !defined(_POSIX_C_SOURCE)
  #define _POSIX_C_SOURCE 200112L
#endif

#include "reax_types.h"
#include "puremd.h"

#include <stdio.h>
#include <stdlib.h>

#define INVALID_INPUT (-1)


static void usage( char * argv[] )
{
    fprintf( stderr, "usage: ./%s geometry_file force_field_params_file control_file\n", argv[0] );
}


int main( int argc, char* argv[] )
{
    void *handle;
    int ret, ret_mpi;

#if defined(HAVE_HIP)
    /* ROCm maps the streams of a process onto GPU_MAX_HW_QUEUES hardware queues
     * (default 4).  This code uses MAX_GPU_STREAMS (6) streams that wait on each
     * other's events on the device; when two streams share a hardware queue, a
     * wait can be queued ahead of the work it waits for and the run stalls
     * (seen on MI300A, ROCm 7.0).  Ask for one hardware queue per stream unless
     * the user set the variable.  Must be done before the HIP runtime starts;
     * the variable has no effect on the NVIDIA backend. */
    setenv( "GPU_MAX_HW_QUEUES", "8", 0 );
#endif

#if defined(_OPENMP)
    int provided;

    MPI_Init_thread( &argc, &argv, MPI_THREAD_FUNNELED, &provided );

    if ( provided < MPI_THREAD_FUNNELED )
    {
        fprintf( stderr, "[ERROR] MPI_Init_threaded failure\n" );
        fprintf( stderr, "  [INFO] MPI_THREAD_FUNNELED not supported (provided = %d)\n", provided );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }
#else
    MPI_Init( &argc, &argv );
#endif

    if ( argc != 4 )
    {
        usage( argv );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    handle = setup( argv[1], argv[2], argv[3] );
    ret = PUREMD_FAILURE;

    if ( handle != NULL )
    {
        ret = simulate( handle );
    }

    if ( ret == PUREMD_SUCCESS )
    {
        ret = cleanup( handle );
    }

    MPI_Finalized( &ret_mpi );
    if ( !ret_mpi )
    { 
        MPI_Finalize( );
    }

    return (ret == PUREMD_SUCCESS) ? 0 : (-1);
}
