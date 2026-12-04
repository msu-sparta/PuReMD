#!/usr/bin/env python3
"""Skip the start-index scans of the bond list, the hydrogen bond list and the charge
matrix on steps where they would reproduce the indices that are already there, and
the resets of reallocation flags that are known to be clear.
Usage: index_scans.py <src/dist_mem/cuda>. Every edit asserts the number of matches."""
import sys, os
D = sys.argv[1]

def edit(fn, subs):
    p = os.path.join(D, fn); s = open(p).read()
    for old, new, cnt, region in subs:
        if region is None:
            a, b = 0, len(s)
        else:
            a = s.index(region[0]); b = s.index(region[1], a)
        n = s[a:b].count(old)
        assert n == cnt, "%s: %d matches, expected %d for:\n%s" % (fn, n, cnt, old[:300])
        s = s[:a] + s[a:b].replace(old, new) + s[b:]
    open(p, "w").write(s)

F1 = ("int GPU_Init_Forces( reax_system * const system", "int GPU_Init_Forces_No_Charges( reax_system * const system")

edit("gpu_forces.cu", [
# ---- state and helpers
("""/* Initialize indices for far neighbors list post reallocation
""", """/* The start indices of the bond list, the hydrogen bond list and the charge
 * matrix are the exclusive scan of the per-atom capacities (d_max_bonds,
 * d_max_hbonds, d_max_cm_entries), and the kernels that fill the lists set the
 * end index of every row they visit. The capacities are only written by
 * GPU_Estimate_Storages, and the lists only move in GPU_Reallocate_Part2;
 * both advance gpu_index_epoch. On a step without reneighboring (same atoms
 * in the same order) with the same epoch, arrays and sizes as at the last
 * scan, the scan and the kernel after it would write the start indices that
 * are already there, so they are skipped (GPU_INDEX_SCAN_SKIP 0: never). */
#ifndef GPU_INDEX_SCAN_SKIP
  #define GPU_INDEX_SCAN_SKIP (1)
#endif

int gpu_index_epoch = 0;

typedef struct
{
    int epoch;
    void const *cap;
    void const *index;
    int rows;
    int N;
} index_key;

/* 0: bonds, 1: hydrogen bonds, 2: charge matrix */
static index_key index_keys[3] = { { -1, NULL, NULL, 0, 0 },
    { -1, NULL, NULL, 0, 0 }, { -1, NULL, NULL, 0, 0 } };


/* returns: TRUE if the start indices of list which are current; FALSE if the
 * caller has to compute them (they are then recorded as current) */
static int Index_Is_Current( int which, int renbr, void const * const cap,
        void const * const index, int rows, int N )
{
    index_key * const k = &index_keys[which];

    if ( GPU_INDEX_SCAN_SKIP && renbr == FALSE && k->epoch == gpu_index_epoch
            && k->cap == cap && k->index == index && k->rows == rows && k->N == N )
    {
        return TRUE;
    }

    k->epoch = gpu_index_epoch;
    k->cap = cap;
    k->index = index;
    k->rows = rows;
    k->N = N;

    return FALSE;
}


/* A reallocation flag on the device that was read as FALSE is still FALSE
 * at the next pass over its list (only the kernel of that pass sets it), so
 * it is not reset again; the flags move with the workspace, hence the epoch.
 * 0: charge matrix, 1: bonds, 2: hydrogen bonds */
static int realloc_dev_clear[3] = { FALSE, FALSE, FALSE };
static int realloc_dev_epoch[3] = { -1, -1, -1 };


static int Realloc_Flag_Is_Clear( int which )
{
    return (GPU_INDEX_SCAN_SKIP && realloc_dev_clear[which] == TRUE
            && realloc_dev_epoch[which] == gpu_index_epoch) ? TRUE : FALSE;
}


/* Initialize indices for far neighbors list post reallocation
""", 1, None),
# ---- the capacities change in GPU_Estimate_Storages
("""        int realloc_cm, int realloc_bonds, int realloc_hbonds, int step )
{
    int blocks;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;
#endif

""", """        int realloc_cm, int realloc_bonds, int realloc_hbonds, int step )
{
    int blocks;
#if defined(LOG_PERFORMANCE)
    float time_elapsed;
#endif

    /* the per-atom capacities change: the start indices are scanned again */
    ++gpu_index_epoch;

""", 1, None),
# ---- call sites
("""        GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                control->gpu_streams[1] );
""", """        if ( Index_Is_Current( 0, renbr, system->d_max_bonds, lists[BONDS]->index,
                    system->total_cap, system->N ) == FALSE ) {
            GPU_Init_Bond_Indices( system, lists[BONDS], control->gpu_block_size,
                    control->gpu_streams[1] );
        }
""", 2, None),
("""        GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                control->gpu_block_size, control->gpu_streams[2] );
""", """        if ( Index_Is_Current( 1, renbr, system->d_max_hbonds, lists[HBONDS]->index,
                    lists[HBONDS]->n, system->N ) == FALSE ) {
            GPU_Init_HBond_Indices( system, workspace, lists[HBONDS],
                    control->gpu_block_size, control->gpu_streams[2] );
        }
""", 2, None),
("""        ++gpu_cm_vals_gen;
        GPU_Init_Sparse_Matrix_Indices( system, &workspace->d_workspace->H,
                control->gpu_block_size, control->gpu_streams[5] );
""", """        ++gpu_cm_vals_gen;
        /* half format: the end indices are set up from the row counts as well */
        if ( workspace->d_workspace->H.format != SYM_FULL_MATRIX
                || Index_Is_Current( 2, renbr, system->d_max_cm_entries,
                    workspace->d_workspace->H.start, workspace->d_workspace->H.n_max,
                    system->N ) == FALSE ) {
            GPU_Init_Sparse_Matrix_Indices( system, &workspace->d_workspace->H,
                    control->gpu_block_size, control->gpu_streams[5] );
        }
""", 1, None),
# ---- reallocation flags (GPU_Init_Forces only)
("""    if ( cm_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_CM]""",
 """    if ( cm_done == FALSE && Realloc_Flag_Is_Clear( 0 ) == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_CM]""", 1, F1),
("""    if ( bonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_BONDS]""",
 """    if ( bonds_done == FALSE && Realloc_Flag_Is_Clear( 1 ) == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_BONDS]""", 1, F1),
("""    if ( hbonds_done == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_HBONDS]""",
 """    if ( hbonds_done == FALSE && Realloc_Flag_Is_Clear( 2 ) == FALSE ) {
        sCudaMemsetAsync( &workspace->d_workspace->realloc[RE_HBONDS]""", 1, F1),
("""    workspace->realloc[RE_CM] = realloc_flags_pinned[0];
    workspace->realloc[RE_BONDS] = realloc_flags_pinned[1];
    workspace->realloc[RE_HBONDS] = realloc_flags_pinned[2];
""", """    workspace->realloc[RE_CM] = realloc_flags_pinned[0];
    workspace->realloc[RE_BONDS] = realloc_flags_pinned[1];
    workspace->realloc[RE_HBONDS] = realloc_flags_pinned[2];

    /* state of the device flags of the lists of this pass (Realloc_Flag_Is_Clear) */
    if ( cm_done == FALSE ) {
        realloc_dev_clear[0] = (realloc_flags_pinned[0] == FALSE) ? TRUE : FALSE;
        realloc_dev_epoch[0] = gpu_index_epoch;
    }
    if ( bonds_done == FALSE ) {
        realloc_dev_clear[1] = (realloc_flags_pinned[1] == FALSE) ? TRUE : FALSE;
        realloc_dev_epoch[1] = gpu_index_epoch;
    }
    if ( hbonds_done == FALSE ) {
        realloc_dev_clear[2] = (realloc_flags_pinned[2] == FALSE) ? TRUE : FALSE;
        realloc_dev_epoch[2] = gpu_index_epoch;
    }
""", 1, F1),
])

edit("gpu_allocate.cu", [
("""static void GPU_Reallocate_List( reax_list * const list, size_t n, size_t max_intrs,
""", """/* advanced whenever the list indices or the per-atom capacities may move or
 * change (see Index_Is_Current in gpu_forces.cu) */
extern int gpu_index_epoch;


static void GPU_Reallocate_List( reax_list * const list, size_t n, size_t max_intrs,
""", 1, None),
("""    if ( nflag == TRUE )
    {
        GPU_Reallocate_System_Part1( system, control, workspace, local_cap_old );
""", """    if ( nflag == TRUE || Nflag == TRUE || realloc[RE_CM] == TRUE
            || realloc[RE_BONDS] == TRUE || realloc[RE_HBONDS] == TRUE )
    {
        ++gpu_index_epoch;
    }

    if ( nflag == TRUE )
    {
        GPU_Reallocate_System_Part1( system, control, workspace, local_cap_old );
""", 1, None),
])
print("index_scans.py: ok")
