#ifndef __GPU_COPY_H_
#define __GPU_COPY_H_

#include "../reax_types.h"


#ifdef __cplusplus
extern "C"  {
#endif

void GPU_Copy_Atoms_Host_to_Device( reax_system * const, control_params const * const );

void GPU_Copy_Matrix_Host_to_Device( sparse_matrix const * const,
        sparse_matrix * const, cudaStream_t );

void GPU_Copy_Grid_Host_to_Device( control_params const * const, grid const * const,
        grid * const );

void GPU_Copy_System_Host_to_Device( reax_system * const, control_params const * const );

void GPU_Copy_List_Device_to_Host( control_params const * const,
        reax_list * const, reax_list * const, int );

void GPU_Copy_Atoms_Device_to_Host( reax_system * const,
        control_params const * const );

void GPU_Copy_Matrix_Device_to_Host( sparse_matrix * const,
        sparse_matrix const * const, cudaStream_t );

void GPU_Copy_Simulation_Data_Device_to_Host( control_params const * const,
        simulation_data * const );

void GPU_Copy_MPI_Data_Host_to_Device( control_params const * const, mpi_datatypes * const );

void GPU_Copy_Self_Ghost_Index_Host_to_Device( reax_system const * const,
        control_params const * const, mpi_datatypes * const );

void GPU_Halo_Setup( reax_system const * const, control_params const * const,
        mpi_datatypes * const );

extern int *gpu_fsai_src;
extern int gpu_fsai_src_ok;
extern int gpu_fsai_xr;

int GPU_Fsai_Cross_Rank( control_params const * const );

int GPU_Halo_Coll_Rvec2( reax_system const * const, mpi_datatypes * const,
        rvec2 * const, int, cudaStream_t );

void GPU_Fsai_Src_Setup( reax_system const * const, control_params const * const,
        mpi_datatypes * const );

int GPU_Halo_Dist( reax_system const * const, mpi_datatypes * const,
        void * const, int, int, cudaStream_t );

#define HALO_SUMS_CLASSES (2)
#define HALO_SUMS_NEED (1)
#define HALO_SUMS_ADD (2)

extern int *gpu_halo_first;
extern int gpu_halo_first_ok;

int GPU_Halo_Sums_Setup( reax_system const * const, control_params const * const,
        mpi_datatypes * const, int const * const, int, cudaStream_t );

void GPU_Halo_Sums( reax_system const * const, mpi_datatypes * const, int,
        real * const, int, cudaStream_t );

int GPU_Halo_Positions( reax_system * const, control_params * const,
        mpi_datatypes * const );

int GPU_Halo_Coll_Forces( reax_system const * const, mpi_datatypes * const,
        rvec * const, int, cudaStream_t );

int GPU_Halo_Setup_Epoch( void );

int GPU_Halo_Auto( void );

void GPU_Halo_Auto_Keyword( int );

int GPU_Halo_Settings_Set( void );

int GPU_Halo_Auto_Step( int );

void GPU_Halo_Auto_Iters( int );

int GPU_Halo_Auto_Queue( void );

void GPU_Halo_Auto_Queue_Used( int );

int GPU_Halo_Shm_Chain_Ok( void );

int GPU_Halo_Shm_Error( void );

void GPU_Halo_Shm_Reduce( real * const, int, cudaStream_t );

#ifdef __cplusplus
}
#endif


#endif
