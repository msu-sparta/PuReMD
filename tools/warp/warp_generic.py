#!/usr/bin/env python3
"""warp_generic.py: make the CUDA sources of PuReMD-hip64 independent of the warp width.
Lane masks get the type lane_mask_t (32 or 64 bits, from WARP_SIZE in reax_types.h),
bit counts and lane-prefix masks go through LANE_POPC / LANE_FFS / LANE_LT_MASK,
and the literal 32 (and 31, 16, 64, >> 5) used as warp width becomes WARP_SIZE.
At WARP_SIZE 32 every replacement is the same expression as before."""
import re, sys, os
D = sys.argv[1]
def sub(f, pairs, count_check=True):
    p = os.path.join(D, f); s = open(p).read(); o = s
    for a, b, n in pairs:
        if isinstance(a, re.Pattern):
            s, k = a.subn(b, s)
        else:
            k = s.count(a); s = s.replace(a, b)
        if n is not None and k != n:
            sys.exit(f'{f}: {a!r} replaced {k} times, expected {n}')
    if s != o: open(p, 'w').write(s)
    print(f'{f}: done')

R = re.compile
common = [
    ('#define FULL_WARP_MASK (0xFFFFFFFF)', '#define FULL_WARP_MASK FULL_LANE_MASK', None),
    (R(r'0xffffffff'), 'FULL_LANE_MASK', None),
    (R(r'\bconst unsigned int (wmask|en)\b'), r'const lane_mask_t \1', None),
    (R(r'^(\s*)unsigned int (mask|msk|inv|m|vm0, vm1);', re.M), r'\1lane_mask_t \2;', None),
    (R(r'\b__popc\('), 'LANE_POPC(', None),
    (R(r'\b__ffs\('), 'LANE_FFS(', None),
    (R(r'\(\(1u << (lane_id|lane|qq)\) - 1u\)'), r'LANE_LT_MASK( \1 )', None),
    (R(r'\(\(1u << \(qq - warpSize\)\) - 1u\)'), 'LANE_LT_MASK( qq - warpSize )', None),
    ('msk != 0u', 'msk != 0', None),
    ('msk &= msk - 1u;', 'msk &= msk - 1;', None),
]
files = [f for f in os.listdir(D) if f.endswith('.cu') or f.endswith('.h')]
for f in sorted(files):
    sub(f, common)

sub('gpu_forces.cu', [
    ('__launch_bounds__(32 * FSAI_WPB)', '__launch_bounds__(WARP_SIZE * FSAI_WPB)', 1),
    ('const int w = threadIdx.x / 32;', 'const int w = threadIdx.x / WARP_SIZE;', 1),
    ('const int lane = threadIdx.x % 32;', 'const int lane = threadIdx.x % WARP_SIZE;', 1),
    ('for ( base = ps; base < pe; base += 32 ) {', 'for ( base = ps; base < pe; base += WARP_SIZE ) {', 1),
    ('for ( k = lane; k < K; k += 32 ) {', 'for ( k = lane; k < K; k += WARP_SIZE ) {', 2),
    ('32 * FSAI_WPB, 0, control->gpu_streams[5] >>>', 'WARP_SIZE * FSAI_WPB, 0, control->gpu_streams[5] >>>', 1),
    ('The scan runs over 32 neighbors at a time', 'The scan runs over one warp of neighbors at a time', 1),
])
sub('gpu_nonbonded.cu', [
    ('__shared__ int q_j[VDWF_MAX_WARPS][64];', '__shared__ int q_j[VDWF_MAX_WARPS][2 * WARP_SIZE];', 1),
    ('__shared__ double q_r[VDWF_MAX_WARPS][64];', '__shared__ double q_r[VDWF_MAX_WARPS][2 * WARP_SIZE];', 1),
    ('if ( qn >= 32 ) {', 'if ( qn >= WARP_SIZE ) {', 1),
    ('if ( lane_id < qn - 32 ) {', 'if ( lane_id < qn - WARP_SIZE ) {', 1),
    ('q_j[wb][lane_id] = q_j[wb][32 + lane_id];', 'q_j[wb][lane_id] = q_j[wb][WARP_SIZE + lane_id];', 1),
    ('q_r[wb][lane_id] = q_r[wb][32 + lane_id];', 'q_r[wb][lane_id] = q_r[wb][WARP_SIZE + lane_id];', 1),
    ('qn -= 32;', 'qn -= WARP_SIZE;', 1),
    ('are queued in shared memory and evaluated 32 at a time', 'are queued in shared memory and evaluated one warp at a time', 1),
    ('Block size at most 32 * VDWF_MAX_WARPS.', 'Block size at most WARP_SIZE * VDWF_MAX_WARPS.', 1),
])
sub('gpu_torsion_angles.cu', [
    ('for ( step = 16; step > 0; step >>= 1 )', 'for ( step = WARP_SIZE / 2; step > 0; step >>= 1 )', 1),
    ('for ( int s = 1; s < 32; s <<= 1 )', 'for ( int s = 1; s < WARP_SIZE; s <<= 1 )', 1),
    ('__shfl_sync( FULL_LANE_MASK, incl, 31 );', '__shfl_sync( FULL_LANE_MASK, incl, WARP_SIZE - 1 );', 1),
    ('for ( int t0 = 0; t0 < total; t0 += 32 )', 'for ( int t0 = 0; t0 < total; t0 += WARP_SIZE )', 1),
])
sub('gpu_system_props.cu', [
    (R(r'^(\s*)unsigned int i, index, mask;', re.M), r'\1unsigned int i, index;\n\1lane_mask_t mask;', 3),
    ('(threadIdx.x >> 5)', '(threadIdx.x / WARP_SIZE)', 6),
    ('for ( offset = blockDim.x >> 6; offset > 0; offset >>= 1 )', 'for ( offset = (blockDim.x / WARP_SIZE) >> 1; offset > 0; offset >>= 1 )', 3),
])
