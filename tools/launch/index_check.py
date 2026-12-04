#!/usr/bin/env python3
"""Check mode for the index scan skip (GPU_INDEX_SCAN_SKIP 2): on a step where the scan
is skipped it is done anyway into a scratch array and the run stops if a start index
differs; GPU_CAP_SAFE_ZONE lets a test build use tight per-atom capacities so that
reallocations occur. Usage: index_check.py <src/dist_mem/cuda>."""
import sys, os
D = sys.argv[1]
p = os.path.join(D, "gpu_forces.cu"); s = open(p).read()
def sub(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, "%d matches, expected %d for:\n%s" % (n, cnt, old[:300])
    s = s.replace(old, new)

sub("""int gpu_fsai_on = -1;
""", """/* room above the counted interactions in the per-atom capacities of
 * GPU_Estimate_Storages (test builds: 1.0 makes reallocations frequent) */
#ifndef GPU_CAP_SAFE_ZONE
  #define GPU_CAP_SAFE_ZONE (SAFE_ZONE)
#endif

int gpu_fsai_on = -1;
""")
sub("num_cm_entries * SAFE_ZONE", "num_cm_entries * GPU_CAP_SAFE_ZONE", 3)
sub("2 * num_bonds * SAFE_ZONE", "2 * num_bonds * GPU_CAP_SAFE_ZONE", 2)
sub("num_hbonds * SAFE_ZONE", "num_hbonds * GPU_CAP_SAFE_ZONE", 2)

sub(""" * are already there, so they are skipped (GPU_INDEX_SCAN_SKIP 0: never). */
""", """ * are already there, so they are skipped (GPU_INDEX_SCAN_SKIP 0: never;
 * 2: check mode, the scan is done anyway into a scratch array and the run
 * stops if a start index differs from the stored one, see Index_Check). */
""")
sub("""    index_key * const k = &index_keys[which];

    if ( GPU_INDEX_SCAN_SKIP && renbr == FALSE && k->epoch == gpu_index_epoch
            && k->cap == cap && k->index == index && k->rows == rows && k->N == N )
    {
        return TRUE;
    }

""", """    index_key * const k = &index_keys[which];

    if ( GPU_INDEX_SCAN_SKIP && renbr == FALSE && k->epoch == gpu_index_epoch
            && k->cap == cap && k->index == index && k->rows == rows && k->N == N )
    {
        return TRUE;
    }

#if GPU_INDEX_SCAN_SKIP == 2
    if ( renbr == FALSE && k->epoch >= 0 )
    {
        fprintf( stderr, "[index check] list %d: scanned again between reneighboring steps (epoch %d -> %d, arrays %s, sizes %s), %ld skipped scans verified so far\\n",
                which, k->epoch, gpu_index_epoch,
                (k->cap == cap && k->index == index) ? "same" : "moved",
                (k->rows == rows && k->N == N) ? "same" : "changed", index_chk_count[which] );
    }
#endif

""")
sub("""int gpu_index_epoch = 0;

typedef struct
""", """int gpu_index_epoch = 0;

#if GPU_INDEX_SCAN_SKIP == 2
static long index_chk_count[3] = { 0, 0, 0 };
#endif

typedef struct
""")
sub("""/* A reallocation flag on the device that was read as FALSE is still FALSE
""", """#if GPU_INDEX_SCAN_SKIP == 2
/* check mode: expect is the scan of the capacities; for the hydrogen bond list
 * (atoms not NULL) the expected start index is that of k_init_hbond_indices */
GPU_GLOBAL void k_index_check( int const * const expect, int const * const index,
        reax_atom const * const atoms, single_body_parameters const * const sbp,
        int rows, int N, int * const bad )
{
    int i, e;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= rows )
    {
        return;
    }

    e = expect[i];

    if ( atoms != NULL )
    {
        if ( i >= N )
        {
            return;
        }

        if ( sbp[atoms[i].type].p_hbond != H_ATOM
                && sbp[atoms[i].type].p_hbond != H_BONDING_ATOM )
        {
            e = 0;
        }

        if ( index[atoms[i].Hindex] != e )
        {
            *bad = 1;
        }

        return;
    }

    if ( index[i] != e )
    {
        *bad = 1;
    }
}


/* check mode: the scan that Index_Is_Current skipped, into a scratch array,
 * compared with the stored start indices (which: 0 bonds, 1 hydrogen bonds,
 * 2 charge matrix; s_index: scan work space as in the regular scan) */
static void Index_Check( int which, int step, int * const cap, int const * const index,
        reax_atom const * const atoms, single_body_parameters const * const sbp,
        int rows, int N, int s_index, int block_size, cudaStream_t s )
{
    static int *d_expect[3] = { NULL, NULL, NULL };
    static size_t expect_size[3] = { 0, 0, 0 };
    static int *d_bad = NULL;
    int bad;

    if ( d_bad == NULL )
    {
        sCudaMalloc( (void **) &d_bad, sizeof(int) * 3, __FILE__, __LINE__ );
    }
    sCudaCheckMalloc( (void **) &d_expect[which], &expect_size[which],
            sizeof(int) * rows, __FILE__, __LINE__ );

    GPU_Scan_Excl_Sum( cap, d_expect[which], rows, s_index, s );
    sCudaMemsetAsync( &d_bad[which], 0, sizeof(int), s, __FILE__, __LINE__ );
    k_index_check <<< (rows + block_size - 1) / block_size, block_size, 0, s >>>
        ( d_expect[which], index, atoms, sbp, rows, N, &d_bad[which] );
    cudaCheckError( );
    sCudaMemcpyAsync( &bad, &d_bad[which], sizeof(int), cudaMemcpyDeviceToHost,
            s, __FILE__, __LINE__ );
    cudaStreamSynchronize( s );

    if ( bad != 0 )
    {
        fprintf( stderr, "[ERROR] index scan skip: start indices of list %d differ from a fresh scan at step %d\\n",
                which, step );
        MPI_Abort( MPI_COMM_WORLD, RUNTIME_ERROR );
    }

    ++index_chk_count[which];
    if ( index_chk_count[which] % 1000 == 0 )
    {
        fprintf( stderr, "[index check] list %d: %ld skipped scans verified\\n",
                which, index_chk_count[which] );
    }
}
#endif


/* A reallocation flag on the device that was read as FALSE is still FALSE
""")
# ---- call sites
sub("""            GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                    control->gpu_streams[1] );
        }
""", """            GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                    control->gpu_streams[1] );
        }
#if GPU_INDEX_SCAN_SKIP == 2
        else {
            Index_Check( 0, data->step, system->d_max_bonds, lists[BONDS]->index, NULL, NULL,
                    system->total_cap, system->N, 1, control->gpu_block_size,
                    control->gpu_streams[1] );
        }
#endif
""", 2)
sub("""            GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                    control->gpu_block_size, control->gpu_streams[2] );
        }
""", """            GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                    control->gpu_block_size, control->gpu_streams[2] );
        }
#if GPU_INDEX_SCAN_SKIP == 2
        else {
            Index_Check( 1, data->step, system->d_max_hbonds, lists[HBONDS]->index,
                    system->d_my_atoms, system->reax_param.d_sbp,
                    lists[HBONDS]->n, system->N, 2, control->gpu_block_size,
                    control->gpu_streams[2] );
        }
#endif
""", 2)
sub("""            GPU_Init_Sparse_Matrix_Indices( system, &workspace->d_workspace->H,
                    control->gpu_block_size, control->gpu_streams[5] );
        }
""", """            GPU_Init_Sparse_Matrix_Indices( system, &workspace->d_workspace->H,
                    control->gpu_block_size, control->gpu_streams[5] );
        }
#if GPU_INDEX_SCAN_SKIP == 2
        else {
            Index_Check( 2, data->step, system->d_max_cm_entries,
                    workspace->d_workspace->H.start, NULL, NULL,
                    workspace->d_workspace->H.n_max, system->N, 5, control->gpu_block_size,
                    control->gpu_streams[5] );
        }
#endif
""")
open(p, "w").write(s)
print("index_check.py: ok")
