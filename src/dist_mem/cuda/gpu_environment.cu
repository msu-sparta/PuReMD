#include "gpu_environment.h"

#include "gpu_utils.h"


/* compute num. of blocks required given block size and total threads */
static void compute_blocks( int *blocks, int block_size, int total_threads )
{
    *blocks = (total_threads + (block_size - 1)) / block_size;
    /* mgpu step 2d: a rank without atoms still launches valid (empty) kernels */
    if ( *blocks < 1 )
    {
        *blocks = 1;
    }
}


/* round num. of blocks up to the nearest multiple of warp size */
static void compute_nearest_multiple_warp( int blocks, int *new_blocks )
{
    *new_blocks = ((blocks + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
}


/* GPU of this rank.
 *
 * The rule so far is (rank in the process grid) modulo (GPUs per node). The MPI library
 * may number the ranks of the process grid differently from the ranks of the job
 * (MPI_Cart_create with reorder), and then this rule can put two ranks of a node on one
 * GPU and none on another (seen with cray-mpich: 8 ranks on 2 nodes, grid 2x2x2).
 * The ranks of a node therefore compare the GPUs the rule gives them: if these load
 * the GPUs of the node unevenly, the rank within the node is used instead.
 * PUREMD_GPU_ASSIGN=0 keeps the rule so far in any case, PUREMD_GPU_ASSIGN=1 uses the
 * rank within the node in any case. */
static int GPU_Device_Of_Rank( reax_system const * const system,
        control_params const * const control, int device_count )
{
    int dev, mode, node_rank, node_size, i, cmin, cmax, uneven;
    int *devs, *cnt;
    MPI_Comm node_comm;
    char const * const e = getenv( "PUREMD_GPU_ASSIGN" );

    dev = system->my_rank % control->gpus_per_node;
    mode = (e != NULL) ? atoi( e ) : -1;

    if ( mode == 0 )
    {
        return dev;
    }

    if ( MPI_Comm_split_type( MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                MPI_INFO_NULL, &node_comm ) != MPI_SUCCESS )
    {
        return dev;
    }
    MPI_Comm_rank( node_comm, &node_rank );
    MPI_Comm_size( node_comm, &node_size );

    devs = (int *) malloc( sizeof(int) * node_size );
    cnt = (int *) calloc( control->gpus_per_node, sizeof(int) );
    if ( devs == NULL || cnt == NULL )
    {
        fprintf( stderr, "[ERROR] not enough memory for the GPU assignment. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, INSUFFICIENT_MEMORY );
    }

    MPI_Allgather( &dev, 1, MPI_INT, devs, 1, MPI_INT, node_comm );

    for ( i = 0; i < node_size; ++i )
    {
        if ( devs[i] >= 0 && devs[i] < control->gpus_per_node )
        {
            ++cnt[devs[i]];
        }
    }
    cmin = cnt[0];
    cmax = cnt[0];
    for ( i = 1; i < control->gpus_per_node; ++i )
    {
        cmin = MIN( cmin, cnt[i] );
        cmax = MAX( cmax, cnt[i] );
    }
    uneven = (cmax - cmin > 1) ? TRUE : FALSE;

    if ( mode == 1 || uneven == TRUE )
    {
        dev = node_rank % control->gpus_per_node;

        if ( node_rank == 0 )
        {
            fprintf( stderr, "[INFO] p%d: GPUs assigned by the rank within the node (%d ranks on this node, %d GPUs; by the rank in the process grid a GPU would get %d to %d ranks)\n",
                    system->my_rank, node_size, control->gpus_per_node, cmin, cmax );
        }
    }

    /* more ranks than GPUs in use on this node while the node has GPUs that stay
     * unused: most often gpus_per_node is smaller than it was meant to be */
    if ( node_rank == 0 && node_size > control->gpus_per_node
            && device_count > control->gpus_per_node )
    {
        fprintf( stderr, "[WARNING] p%d: %d ranks on this node share %d GPU(s) although %d GPUs are visible (gpus_per_node = %d in the control file; without the keyword all visible GPUs are used)\n",
                system->my_rank, node_size, control->gpus_per_node, device_count,
                control->gpus_per_node );
    }

    free( cnt );
    free( devs );
    MPI_Comm_free( &node_comm );

    return dev;
}


/* GPU of this rank, chosen once (GPU_Select_Device) */
static int gpu_selected_device = -1;


/* Choose and set the GPU of this rank. Called right after the control file is read,
 * before the first pinned host allocation (the atom array, PreAllocate_Space): pinned
 * memory allocated before a device is set opens a context on the first GPU, so every
 * rank of a node held a context of about 0.4 GB on GPU 0 besides the one on its own
 * GPU. GPU_Setup_Environment calls it too, in case it was not called before. */
extern "C" void GPU_Select_Device( reax_system const * const system,
        control_params * const control )
{
    int deviceCount, dev;
    cudaError_t ret;

    if ( gpu_selected_device >= 0 )
    {
        return;
    }

    ret = cudaGetDeviceCount( &deviceCount );

    if ( ret != cudaSuccess || deviceCount < 1 )
    {
        fprintf( stderr, "[ERROR] no CUDA capable device(s) found. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }

    /* gpus_per_node not given in the control file: all GPUs that this process sees.
     * (Before, the default was 1, and all ranks of a node then used its first GPU.) With
     * one GPU bound to each rank by the scheduler this is 1, and each rank uses its GPU. */
    if ( control->gpus_per_node == 0 )
    {
        control->gpus_per_node = deviceCount;

        if ( system->my_rank == MASTER_NODE )
        {
            fprintf( stderr, "[INFO] gpus_per_node not set: the %d GPU(s) visible to a process are used\n",
                    deviceCount );
        }
    }

    if ( deviceCount < control->gpus_per_node || control->gpus_per_node < 1 )
    {
        fprintf( stderr, "[ERROR] invalid number of CUDA capable devices requested (gpus_per_node = %d). Terminating...\n",
                control->gpus_per_node );
        MPI_Abort( MPI_COMM_WORLD, INVALID_INPUT );
    }

    /* assign the GPU for each process */
    //TODO: handle condition where # CPU procs > # GPUs
    dev = GPU_Device_Of_Rank( system, control, deviceCount );
    ret = cudaSetDevice( dev );

    if ( ret == cudaErrorInvalidDevice )
    {
        fprintf( stderr, "[ERROR] invalid CUDA device ID set (%d). Terminating...\n",
              dev );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }
    else if ( ret == cudaErrorDeviceAlreadyInUse )
    {
        fprintf( stderr, "[ERROR] CUDA device with specified ID already in use (%d). Terminating...\n",
                dev );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }

    gpu_selected_device = dev;
}


extern "C" void GPU_Setup_Environment( reax_system const * const system,
        control_params * const control )
{
    int i, least_priority, greatest_priority, is_stream_priority_supported;
    int dev;
    cudaError_t ret;
#if defined(USE_CUBLAS)
    cublasStatus_t ret_cublas;
#endif

    GPU_Select_Device( system, control );
    dev = gpu_selected_device;

    ret = cudaDeviceGetAttribute( &is_stream_priority_supported,
            cudaDevAttrStreamPrioritiesSupported,
            dev );

    if ( ret != cudaSuccess )
    {
        fprintf( stderr, "[ERROR] cudaDeviceGetAttribute failure. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }

    if ( is_stream_priority_supported == 1 )
    {
        ret = cudaDeviceGetStreamPriorityRange( &least_priority, &greatest_priority );
    
        if ( ret != cudaSuccess )
        {
            fprintf( stderr, "[ERROR] CUDA stream priority query failed. Terminating...\n" );
            MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
        }
    
        /* stream assignment (default to 0 for any kernel not listed):
         * 0: init dist, (after init bonds) bond order (uncorrected/corrected), lone pair/over coord/under coord
         * 1: (after init dist) init bonds, (after bond order) bonds, valence angles, torsions
         * 2: (after init dist) init hbonds, (after bonds) hbonds
         * 3: (after init dist) van der Waals
         * 4: init CM, CM, Coulomb
         */
        for ( i = MAX_GPU_STREAMS - 1; i >= 0; --i )
        {
            if ( MAX_GPU_STREAMS - 1 - i < control->num_gpu_streams )
            {
                /* all non-CM gpu_streams of equal priority */
                if ( i != MAX_GPU_STREAMS - 1 )
                {
                    ret = cudaStreamCreateWithPriority( &control->gpu_streams[i], cudaStreamNonBlocking, least_priority );
                }
                /* CM gets highest priority due to MPI comms and cudaMemcpy's */
                else
                {
                    ret = cudaStreamCreateWithPriority( &control->gpu_streams[i], cudaStreamNonBlocking, greatest_priority );
                }
        
                if ( ret != cudaSuccess )
                {
                    fprintf( stderr, "[ERROR] cudaStreamCreateWithPriority failure (%d). Terminating...\n",
                            i );
                    MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
                }
            }
            else
            {
                control->gpu_streams[i] = control->gpu_streams[MAX_GPU_STREAMS - 1 - ((MAX_GPU_STREAMS - 1 - i) % control->num_gpu_streams)];
            }
        }
    }
    else
    {
        /* stream assignment (default to 0 for any kernel not listed):
         * 0: init dist, bond order (uncorrected/corrected), lone pair/over coord/under coord
         * 1: (after init dist) init bonds, (after bond order) bonds
         * 2: (after init dist) init hbonds, (after bond order) hbonds
         * 3: (after bond order) valence angles, torsions
         * 4: (after init dist) van der Waals
         * 5: (after init dist) init CM, CM, Coulomb
         */
        for ( i = MAX_GPU_STREAMS - 1; i >= 0; --i )
        {
            if ( MAX_GPU_STREAMS - 1 - i < control->num_gpu_streams )
            {
                ret = cudaStreamCreateWithFlags( &control->gpu_streams[i], cudaStreamNonBlocking );
        
                if ( ret != cudaSuccess )
                {
                    fprintf( stderr, "[ERROR] cudaStreamCreateWithFlags failure (%d). Terminating...\n",
                            i );
                    MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
                }
            }
            else
            {
                control->gpu_streams[i] = control->gpu_streams[MAX_GPU_STREAMS - 1 - ((MAX_GPU_STREAMS - 1 - i) % control->num_gpu_streams)];
            }
       }
    }

    for ( i = 0; i < GPU_STREAM_SYNC_EVENT_N; ++i )
    {
        ret = cudaEventCreateWithFlags( &control->gpu_stream_events[i], cudaEventDisableTiming );

        if ( ret != cudaSuccess )
        {
            fprintf( stderr, "[ERROR] cudaEventCreateWithFlags failure (%d). Terminating...\n",
                    i );
            MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
        }
    }

#if defined(LOG_PERFORMANCE)
    for ( i = 0; i < GPU_TIMING_EVENT_N; ++i )
    {
        ret = cudaEventCreate( &control->gpu_time_events[i] );

        if ( ret != cudaSuccess )
        {
            fprintf( stderr, "[ERROR] cudaEventCreate failure (%d). Terminating...\n", i );
            MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
        }
    }
#endif

#if defined(USE_CUBLAS)
    ret_cublas = cublasCreate( &control->cublas_handle );

    if ( ret_cublas != CUBLAS_STATUS_SUCCESS )
    {
        fprintf( stderr, "[ERROR] cuBLAS initialization failure. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }

    ret_cublas = cublasSetStream( control->cublas_handle, control->gpu_streams[5] );

    if ( ret_cublas != CUBLAS_STATUS_SUCCESS )
    {
        fprintf( stderr, "[ERROR] cublasSetStream failure. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }
#endif

    //TODO: revisit additional device configurations
//    cudaDeviceSetLimit( cudaLimitStackSize, 8192 );
//    cudaDeviceSetCacheConfig( cudaFuncCachePreferL1 );
}


extern "C" void GPU_Init_Block_Sizes( reax_system *system,
        control_params *control )
{
    compute_blocks( &control->blocks_n, control->gpu_block_size, system->n );
    compute_blocks( &control->blocks_warp_n, control->gpu_block_size, system->n * WARP_SIZE );
    compute_nearest_multiple_warp( control->blocks_n, &control->blocks_pow_2_n );

    compute_blocks( &control->blocks_N, control->gpu_block_size, system->N );
    compute_blocks( &control->blocks_warp_N, control->gpu_block_size, system->N * WARP_SIZE );
}


extern "C" void GPU_Cleanup_Environment( control_params const * const control )
{
    int i;
    cudaError_t ret;
#if defined(USE_CUBLAS)
    cublasStatus_t ret_cublas;
#endif

    for ( i = MAX_GPU_STREAMS - 1; i >= 0; --i )
    {
        if ( MAX_GPU_STREAMS - 1 - i < control->num_gpu_streams )
        {
            ret = cudaStreamDestroy( control->gpu_streams[i] );
    
            if ( ret != cudaSuccess )
            {
                fprintf( stderr, "[ERROR] CUDA stream destruction failed (%d). Terminating...\n",
                        i );
                MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
            }
        }
    }

    for ( i = 0; i < GPU_STREAM_SYNC_EVENT_N; ++i )
    {
        ret = cudaEventDestroy( control->gpu_stream_events[i] );

        if ( ret != cudaSuccess )
        {
            fprintf( stderr, "[ERROR] CUDA event destruction failure (%d). Terminating...\n",
                    i );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }
    }

#if defined(LOG_PERFORMANCE)
    for ( i = 0; i < GPU_TIMING_EVENT_N; ++i )
    {
        ret = cudaEventDestroy( control->gpu_time_events[i] );

        if ( ret != cudaSuccess )
        {
            fprintf( stderr, "[ERROR] CUDA event destruction failure (%d). Terminating...\n", i );
            MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
        }
    }
#endif

#if defined(USE_CUBLAS)
    ret_cublas = cublasDestroy( control->cublas_handle );

    if ( ret_cublas != CUBLAS_STATUS_SUCCESS )
    {
        fprintf( stderr, "[ERROR] cuBLAS cleanup failure. Terminating...\n" );
        MPI_Abort( MPI_COMM_WORLD, CANNOT_INITIALIZE );
    }
#endif
}


extern "C" void GPU_Print_Mem_Usage( simulation_data const * const data )
{
    int rank;
    size_t total, free;
    cudaError_t ret;

    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    ret = cudaMemGetInfo( &free, &total );

    if ( ret != cudaSuccess )
    {
        fprintf( stderr,
                "[WARNING] could not get message usage info from device\n"
                "    [INFO] CUDA API error code: %d\n",
                ret );
        return;
    }

    fprintf( stderr, "[INFO] step %d on MPI processor %d, Total: %zu bytes (%7.2f MB) Free %zu bytes (%7.2f MB)\n", 
            data->step, rank,
            total, (long long int) total / (1024.0 * 1024.0),
            free, (long long int) free / (1024.0 * 1024.0) );
    fflush( stderr );
}
