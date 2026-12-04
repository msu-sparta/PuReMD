#!/usr/bin/env python3
"""The two flags of the displacement check are reset on every step again.
Usage: disp2.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]
p = os.path.join(D, "gpu_integrate.cu"); s = open(p).read()
def sub(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, "%d matches, expected %d for:\n%s" % (n, cnt, old[:300])
    s = s.replace(old, new)
sub("""/* TRUE: both flags on the device were read as zero, so they need no reset */
static int disp_flag_clear = FALSE;
""", "")
sub("""        cudaCheckError( );
        disp_flag_clear = FALSE;
""", """        cudaCheckError( );
""")
sub("""    if ( disp_flag_clear == FALSE ) {
        cudaMemsetAsync( d_disp_flag, 0, sizeof(int) * 2, control->gpu_streams[0] );
    }
""", """    cudaMemsetAsync( d_disp_flag, 0, sizeof(int) * 2, control->gpu_streams[0] );
""")
sub("""    cudaStreamSynchronize( control->gpu_streams[0] );
    disp_flag_clear = (flag[0] == 0 && flag[1] == 0) ? TRUE : FALSE;
""", """    cudaStreamSynchronize( control->gpu_streams[0] );
""")
assert "disp_flag_clear" not in s
open(p, "w").write(s)
print("disp2.py: ok")
