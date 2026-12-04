#!/usr/bin/env python3
"""Displacement check of the neighbor list and of the bond candidates: one kernel for
both checks, and no fill of the two flags while they are known to be zero.
Usage: disp.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]
p = os.path.join(D, "gpu_integrate.cu"); s = open(p).read()
def sub(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, "%d matches, expected %d for:\n%s" % (n, cnt, old[:300])
    s = s.replace(old, new)

sub("""/* positions of the native atoms at the last neighbor list rebuild */
static rvec *d_xref = NULL;
static int *d_disp_flag = NULL;
""", """/* both displacement checks of GPU_Displacement_Exceeded in one kernel:
 * flag[0] for xref and thr2, flag[1] for xref_b and thr2_b */
GPU_GLOBAL void k_check_displacement2( reax_atom const * const my_atoms,
        rvec const * const xref, real thr2, rvec const * const xref_b, real thr2_b,
        int n, int * const flag )
{
    int i;
    real d0, d1, d2;

    i = blockIdx.x * blockDim.x + threadIdx.x;

    if ( i >= n ) {
        return;
    }

    d0 = my_atoms[i].x[0] - xref[i][0];
    d1 = my_atoms[i].x[1] - xref[i][1];
    d2 = my_atoms[i].x[2] - xref[i][2];

    if ( d0 * d0 + d1 * d1 + d2 * d2 > thr2 ) {
        flag[0] = 1;
    }

    d0 = my_atoms[i].x[0] - xref_b[i][0];
    d1 = my_atoms[i].x[1] - xref_b[i][1];
    d2 = my_atoms[i].x[2] - xref_b[i][2];

    if ( d0 * d0 + d1 * d1 + d2 * d2 > thr2_b ) {
        flag[1] = 1;
    }
}


/* positions of the native atoms at the last neighbor list rebuild */
static rvec *d_xref = NULL;
static int *d_disp_flag = NULL;
/* TRUE: both flags on the device were read as zero, so they need no reset */
static int disp_flag_clear = FALSE;
""")
sub("""        cudaMalloc( (void **) &d_disp_flag, sizeof(int) * 2 );
        cudaCheckError( );
""", """        cudaMalloc( (void **) &d_disp_flag, sizeof(int) * 2 );
        cudaCheckError( );
        disp_flag_clear = FALSE;
""")
sub("""    cudaMemsetAsync( d_disp_flag, 0, sizeof(int) * 2, control->gpu_streams[0] );
    k_check_displacement <<< control->blocks_n, control->gpu_block_size,
                         0, control->gpu_streams[0] >>>
        ( system->d_my_atoms, d_xref, half_skin * half_skin, system->n, d_disp_flag );
    if ( bchk == TRUE ) {
        k_check_displacement <<< control->blocks_n, control->gpu_block_size,
                             0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, d_bond_xref, gpu_bond_cand_thr2, system->n, d_disp_flag + 1 );
    }
    cudaCheckError( );
    cudaMemcpyAsync( flag, d_disp_flag, sizeof(int) * 2, cudaMemcpyDeviceToHost,
            control->gpu_streams[0] );
    cudaStreamSynchronize( control->gpu_streams[0] );
""", """    if ( disp_flag_clear == FALSE ) {
        cudaMemsetAsync( d_disp_flag, 0, sizeof(int) * 2, control->gpu_streams[0] );
    }
    if ( bchk == TRUE ) {
        k_check_displacement2 <<< control->blocks_n, control->gpu_block_size,
                              0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, d_xref, half_skin * half_skin,
              d_bond_xref, gpu_bond_cand_thr2, system->n, d_disp_flag );
    } else {
        k_check_displacement <<< control->blocks_n, control->gpu_block_size,
                             0, control->gpu_streams[0] >>>
            ( system->d_my_atoms, d_xref, half_skin * half_skin, system->n, d_disp_flag );
    }
    cudaCheckError( );
    cudaMemcpyAsync( flag, d_disp_flag, sizeof(int) * 2, cudaMemcpyDeviceToHost,
            control->gpu_streams[0] );
    cudaStreamSynchronize( control->gpu_streams[0] );
    disp_flag_clear = (flag[0] == 0 && flag[1] == 0) ? TRUE : FALSE;
""")
open(p, "w").write(s)
print("disp.py: ok")
