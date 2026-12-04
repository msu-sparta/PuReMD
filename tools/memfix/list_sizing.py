#!/usr/bin/env python3
"""List sizing of Nov 26, 2026 (manuscript tree PuReMD-memfix), ported to the unified code.

  - bond and hydrogen bond candidate rows are the far neighbor rows scaled down by 2^shift
    (bonds 3, hydrogen bonds 1); a row that overflows sets a flag on the device, and the step
    is retried with the candidates collected again in rows twice as large
    (test switches: environment variables MEMFIX_BOND_SHIFT, MEMFIX_HBOND_SHIFT)
  - the half list of nonbonded pairs, its tight copy and the tight charge matrix list are
    sized by the far list capacity of the native atom rows (index[n]) instead of all rows
  - bond rows are aligned to GPU_ROW_ALIGN (8) entries, three-body rows to 8 entries,
    instead of the warp size
  - the first force computation of a run is retried like the ones inside the MD loop

Usage: list_sizing.py <src/dist_mem>. Edits cuda/ and puremd.c; regenerate hip/ afterwards
with tools/cuda2hip/translate.sh. Every edit asserts the number of matches of its old text
and replaces the first one."""
import sys, os
D = sys.argv[1]
EDITS = [('cuda/gpu_forces.cu',
  ' * QEq solver, M^{-1} = G^T G, G lower triangular, stored column-major (ELL):\n'
  ' * entry k of row i is at [k * gpu_fsai_n + i] (see gpu_spar_lin_alg.cu) */\n'
  '#define FSAI_KMAX (32)\n'
  '/* set from the control keywords qeq_fsai and fsai_k in GPU_Init_Forces */\n'
  'int gpu_fsai_on = -1;\n'
  'int gpu_fsai_K = FSAI_KMAX;\n',
  ' * QEq solver, M^{-1} = G^T G, G lower triangular, stored column-major (ELL):\n'
  ' * entry k of row i is at [k * gpu_fsai_n + i] (see gpu_spar_lin_alg.cu) */\n'
  '#define FSAI_KMAX (32)\n'
  '/* memfix: row alignment of the bond list (entries) */\n'
  '#define GPU_ROW_ALIGN (8)\n'
  '/* set from the control keywords qeq_fsai and fsai_k in GPU_Init_Forces */\n'
  'int gpu_fsai_on = -1;\n'
  'int gpu_fsai_K = FSAI_KMAX;\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        reax_list far_nbr_list, real cutoff,\n'
  '        int * const cand, int * const cand_end, int N, int const * const rebuild,\n'
  '        real const * const rmax_tab, real skin, int num_atom_types,\n'
  '        int n, int * const hop, int stamp, int pass, int * const cand_j )\n'
  '{\n'
  '    int i, j, pj, lane_id, itr, start_i, end_i, top, flag;\n'
  '    real r_ij;\n'
  '    rvec x_i;\n'
  '\n',
  '        reax_list far_nbr_list, real cutoff,\n'
  '        int * const cand, int * const cand_end, int N, int const * const rebuild,\n'
  '        real const * const rmax_tab, real skin, int num_atom_types,\n'
  '        int n, int * const hop, int stamp, int pass, int * const cand_j,\n'
  '        int shift, int * const over )\n'
  '{\n'
  '    int i, j, pj, lane_id, itr, start_i, end_i, top, flag, cs, ce;\n'
  '    real r_ij;\n'
  '    rvec x_i;\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;\n'
  '    start_i = Start_Index( i, &far_nbr_list );\n'
  '    end_i = End_Index( i, &far_nbr_list );\n'
  '    top = start_i;\n'
  '\n'
  '    if ( pass == 1 ) {\n'
  '        if ( i >= n ) {\n'
  '            /* ghost atom: no candidates unless pass 2 or 3 picks it up */\n'
  '            if ( lane_id == 0 ) {\n'
  '                cand_end[i] = start_i;\n'
  '            }\n'
  '            return;\n'
  '        }\n',
  '    lane_id = (blockIdx.x * blockDim.x + threadIdx.x) % warpSize;\n'
  '    start_i = Start_Index( i, &far_nbr_list );\n'
  '    end_i = End_Index( i, &far_nbr_list );\n'
  '    /* memfix: the candidate row is the far row scaled down by 2^shift */\n'
  '    cs = start_i >> shift;\n'
  '    ce = ((i + 1 < far_nbr_list.n) ? Start_Index( i + 1, &far_nbr_list )\n'
  '            : far_nbr_list.max_intrs) >> shift;\n'
  '    top = cs;\n'
  '\n'
  '    if ( pass == 1 ) {\n'
  '        if ( i >= n ) {\n'
  '            /* ghost atom: no candidates unless pass 2 or 3 picks it up */\n'
  '            if ( lane_id == 0 ) {\n'
  '                cand_end[i] = cs;\n'
  '            }\n'
  '            return;\n'
  '        }\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        if ( flag ) {\n'
  '            cand[top + LANE_POPC( wmask & LANE_LT_MASK( lane_id ) )] = pj;\n'
  '            cand_j[top + LANE_POPC( wmask & LANE_LT_MASK( lane_id ) )] = j;\n'
  '            /* mark the ghost atoms one bond further out */\n',
  '        if ( flag ) {\n'
  '            const int pos = top + LANE_POPC( wmask & LANE_LT_MASK( lane_id ) );\n'
  '            if ( pos < ce ) {\n'
  '                cand[pos] = pj;\n'
  '                cand_j[pos] = j;\n'
  '            } else {\n'
  '                *over = 1;\n'
  '            }\n'
  '            /* mark the ghost atoms one bond further out */\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    }\n\n    if ( lane_id == 0 ) {\n        cand_end[i] = top;\n    }\n}\n\n',
  '    }\n\n    if ( lane_id == 0 ) {\n        cand_end[i] = MIN( top, ce );\n    }\n}\n\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        int num_atom_types, int * const max_bonds, int * const realloc,\n'
  '        int const * const cand, int const * const cand_end,\n'
  '        vdw_atom const * const pk, int const * const cand_j,\n'
  '        real const * const bo_ln )\n'
  '{\n'
  '    extern __shared__ cub::WarpScan<int>::TempStorage temp21[];\n'
  '    cub::WarpReduce<double>::TempStorage *temp22;\n',
  '        int num_atom_types, int * const max_bonds, int * const realloc,\n'
  '        int const * const cand, int const * const cand_end,\n'
  '        vdw_atom const * const pk, int const * const cand_j,\n'
  '        real const * const bo_ln, int shift )\n'
  '{\n'
  '    extern __shared__ cub::WarpScan<int>::TempStorage temp21[];\n'
  '    cub::WarpReduce<double>::TempStorage *temp22;\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    x_i[0] = pk[i].x[0];\n'
  '    x_i[1] = pk[i].x[1];\n'
  '    x_i[2] = pk[i].x[2];\n'
  '    start_i = Start_Index( i, &far_nbr_list );\n'
  '    end_i = cand_end[i];\n'
  '    btop_i = Start_Index( i, &bond_list );\n'
  '    total_bond_order_i = 0.0;\n',
  '    x_i[0] = pk[i].x[0];\n'
  '    x_i[1] = pk[i].x[1];\n'
  '    x_i[2] = pk[i].x[2];\n'
  '    start_i = Start_Index( i, &far_nbr_list ) >> shift;\n'
  '    end_i = cand_end[i];\n'
  '    btop_i = Start_Index( i, &bond_list );\n'
  '    total_bond_order_i = 0.0;\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        reax_list far_nbr_list, int n, int N, int * const cand, int * const cand_end,\n'
  '        int * const cand_j )\n'
  '{\n'
  '    int i, j, pj, lane_id, base, cnt, keep, start_i, end_i, ihb, jhb;\n'
  '    lane_mask_t mask;\n',
  '        reax_list far_nbr_list, int n, int N, int * const cand, int * const cand_end,\n'
  '        int * const cand_j, int shift, int * const over )\n'
  '{\n'
  '    int i, j, pj, lane_id, base, cnt, keep, start_i, end_i, ihb, jhb, cs, ce;\n'
  '    lane_mask_t mask;\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    end_i = End_Index( i, &far_nbr_list );\n'
  '    ihb = sbp[my_atoms[i].type].p_hbond;\n'
  '    rvec_Copy( x_i, my_atoms[i].x );\n'
  '    cnt = 0;\n'
  '\n'
  '    if ( (i < n && ihb == H_ATOM) || ihb == H_BONDING_ATOM ) {\n',
  '    end_i = End_Index( i, &far_nbr_list );\n'
  '    ihb = sbp[my_atoms[i].type].p_hbond;\n'
  '    rvec_Copy( x_i, my_atoms[i].x );\n'
  '    /* memfix: the candidate row is the far row scaled down by 2^shift */\n'
  '    cs = start_i >> shift;\n'
  '    ce = ((i + 1 < far_nbr_list.n) ? Start_Index( i + 1, &far_nbr_list )\n'
  '            : far_nbr_list.max_intrs) >> shift;\n'
  '    cnt = 0;\n'
  '\n'
  '    if ( (i < n && ihb == H_ATOM) || ihb == H_BONDING_ATOM ) {\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '            if ( keep ) {\n'
  '                cand[start_i + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = pj;\n'
  '                cand_j[start_i + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) )] = j;\n'
  '            }\n'
  '            cnt += LANE_POPC( mask );\n'
  '        }\n'
  '    }\n'
  '\n'
  '    if ( lane_id == 0 ) {\n'
  '        cand_end[i] = start_i + cnt;\n'
  '    }\n',
  '            if ( keep ) {\n'
  '                const int pos = cs + cnt + LANE_POPC( mask & LANE_LT_MASK( lane_id ) );\n'
  '                if ( pos < ce ) {\n'
  '                    cand[pos] = pj;\n'
  '                    cand_j[pos] = j;\n'
  '                } else {\n'
  '                    *over = 1;\n'
  '                }\n'
  '            }\n'
  '            cnt += LANE_POPC( mask );\n'
  '        }\n'
  '    }\n'
  '\n'
  '    if ( lane_id == 0 ) {\n'
  '        cand_end[i] = MIN( cs + cnt, ce );\n'
  '    }\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        reax_list far_nbr_list, reax_list hbond_list,\n'
  '        int n, int N, int num_atom_types, int * const max_hbonds, int * const realloc,\n'
  '        int const * const cand, int const * const cand_end,\n'
  '        vdw_atom const * const pk, int const * const cand_j )\n'
  '{\n'
  '    extern __shared__ cub::WarpScan<int>::TempStorage temp3[];\n'
  '    int i, j, pj, c, lane_id, itr;\n',
  '        reax_list far_nbr_list, reax_list hbond_list,\n'
  '        int n, int N, int num_atom_types, int * const max_hbonds, int * const realloc,\n'
  '        int const * const cand, int const * const cand_end,\n'
  '        vdw_atom const * const pk, int const * const cand_j, int shift )\n'
  '{\n'
  '    extern __shared__ cub::WarpScan<int>::TempStorage temp3[];\n'
  '    int i, j, pj, c, lane_id, itr;\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    x_i[0] = pk[i].x[0];\n'
  '    x_i[1] = pk[i].x[1];\n'
  '    x_i[2] = pk[i].x[2];\n'
  '    start_i = Start_Index( i, &far_nbr_list );\n'
  '    end_i = cand_end[i];\n'
  '    ihb = sbp[type_i].p_hbond;\n'
  '\n',
  '    x_i[0] = pk[i].x[0];\n'
  '    x_i[1] = pk[i].x[1];\n'
  '    x_i[2] = pk[i].x[2];\n'
  '    start_i = Start_Index( i, &far_nbr_list ) >> shift;\n'
  '    end_i = cand_end[i];\n'
  '    ihb = sbp[type_i].p_hbond;\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '     * rows can be coalesced */\n'
  '    max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)\n'
  '                + warpSize - 1) / warpSize * warpSize, MIN_BONDS );\n'
  '}\n'
  '\n'
  '\n',
  '    /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '     * rows can be coalesced */\n'
  '    max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)\n'
  '                + GPU_ROW_ALIGN - 1) / GPU_ROW_ALIGN * GPU_ROW_ALIGN, GPU_ROW_ALIGN );\n'
  '}\n'
  '\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '         * rows can be coalesced */\n'
  '        max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)\n'
  '                    + warpSize - 1) / warpSize * warpSize, MIN_BONDS );\n'
  '    }\n'
  '}\n'
  '\n',
  '        /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '         * rows can be coalesced */\n'
  '        max_bonds[i] = max( ((int) CEIL(2 * num_bonds * SAFE_ZONE)\n'
  '                    + GPU_ROW_ALIGN - 1) / GPU_ROW_ALIGN * GPU_ROW_ALIGN, GPU_ROW_ALIGN );\n'
  '    }\n'
  '}\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '/* Initialize indices for far neighbors list post reallocation\n'
  ' *\n'
  ' * system: atomic system info. */\n'
  'void GPU_Init_Neighbor_Indices( reax_system * const system,\n'
  '        control_params const * const control, reax_list * const far_nbr_list )\n'
  '{\n',
  '/* Initialize indices for far neighbors list post reallocation\n'
  ' *\n'
  ' * system: atomic system info. */\n'
  '/* memfix: far list capacity of the native atom rows (rows 0 to n - 1 come first,\n'
  ' * so this is index[n]); sizes the lists that hold native rows only */\n'
  'int gpu_far_local_cap = -1;\n'
  '\n'
  'static int Far_Local_Cap( reax_list const * const far )\n'
  '{\n'
  '    return (gpu_far_local_cap > 0 && gpu_far_local_cap <= far->max_intrs)\n'
  '        ? gpu_far_local_cap : far->max_intrs;\n'
  '}\n'
  '\n'
  '\n'
  'void GPU_Init_Neighbor_Indices( reax_system * const system,\n'
  '        control_params const * const control, reax_list * const far_nbr_list )\n'
  '{\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    GPU_Scan_Excl_Sum( system->d_max_far_nbrs, far_nbr_list->index,\n'
  '            far_nbr_list->n, 0, control->gpu_streams[0] );\n'
  '\n'
  '    /* init end_indices */\n'
  '    k_init_end_index <<< blocks, control->gpu_block_size,\n'
  '                     0, control->gpu_streams[0] >>>\n',
  '    GPU_Scan_Excl_Sum( system->d_max_far_nbrs, far_nbr_list->index,\n'
  '            far_nbr_list->n, 0, control->gpu_streams[0] );\n'
  '\n'
  '    /* memfix: one 4 byte copy per new layout (rebuild steps) */\n'
  '    if ( system->n < far_nbr_list->n ) {\n'
  '        sCudaMemcpyAsync( &gpu_far_local_cap, &far_nbr_list->index[system->n], sizeof(int),\n'
  '                cudaMemcpyDeviceToHost, control->gpu_streams[0], __FILE__, __LINE__ );\n'
  '        cudaStreamSynchronize( control->gpu_streams[0] );\n'
  '    } else {\n'
  '        gpu_far_local_cap = far_nbr_list->max_intrs;\n'
  '    }\n'
  '\n'
  '    /* init end_indices */\n'
  '    k_init_end_index <<< blocks, control->gpu_block_size,\n'
  '                     0, control->gpu_streams[0] >>>\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '/* hydrogen bond candidates (see k_build_hbond_cand), control keyword hbond_cand */\n'
  'static int *d_hbond_cand = NULL, *d_hbond_cand_end = NULL;\n'
  'static size_t hbond_cand_size = 0, hbond_cand_end_size = 0;\n'
  '\n'
  '\n'
  '/* control keyword dist_otf: the kernels compute pair distances from the positions,\n',
  '/* hydrogen bond candidates (see k_build_hbond_cand), control keyword hbond_cand */\n'
  'static int *d_hbond_cand = NULL, *d_hbond_cand_end = NULL;\n'
  'static size_t hbond_cand_size = 0, hbond_cand_end_size = 0;\n'
  '/* memfix: candidate rows are the far rows scaled down by 2^shift; a row that\n'
  ' * overflows sets d_cand_over[0] (bonds) or [1] (hydrogen bonds), and the step is\n'
  ' * retried with the candidates collected again in rows twice as large */\n'
  'static int bond_cand_shift = 3, hbond_cand_shift = 1;\n'
  'static int bond_cand_force = FALSE, hbond_cand_force = FALSE;\n'
  'static int *d_cand_over = NULL;\n'
  '\n'
  'static void Memfix_Init_Over( void )\n'
  '{\n'
  '    char const *e;\n'
  '\n'
  '    if ( d_cand_over == NULL ) {\n'
  '        if ( (e = getenv( "MEMFIX_BOND_SHIFT" )) != NULL ) {\n'
  '            bond_cand_shift = atoi( e );\n'
  '        }\n'
  '        if ( (e = getenv( "MEMFIX_HBOND_SHIFT" )) != NULL ) {\n'
  '            hbond_cand_shift = atoi( e );\n'
  '        }\n'
  '        sCudaMalloc( (void **) &d_cand_over, sizeof(int) * 2, __FILE__, __LINE__ );\n'
  '        cudaMemset( d_cand_over, 0, sizeof(int) * 2 );\n'
  '        cudaCheckError( );\n'
  '    }\n'
  '}\n'
  '\n'
  '\n'
  '/* control keyword dist_otf: the kernels compute pair distances from the positions,\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '\n'
  '            int bond_build = TRUE;\n'
  '\n'
  '            if ( renbr == TRUE ) {\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand, &bond_cand_size,\n'
  '                        sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand_j, &bond_cand_j_size,\n'
  '                        sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand_end, &bond_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_xref, &bond_xref_size,\n',
  '\n'
  '            int bond_build = TRUE;\n'
  '\n'
  '            Memfix_Init_Over( );\n'
  '\n'
  '            if ( renbr == TRUE || bond_cand_force == TRUE ) {\n'
  '                if ( bond_cand_force == TRUE ) {\n'
  '                    gpu_bond_cand_host_flag = -1;\n'
  '                }\n'
  '                bond_cand_force = FALSE;\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand, &bond_cand_size,\n'
  '                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> bond_cand_shift) + 1), __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand_j, &bond_cand_j_size,\n'
  '                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> bond_cand_shift) + 1), __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_cand_end, &bond_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_bond_xref, &bond_xref_size,\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '                    ( system->d_my_atoms, *(lists[FAR_NBRS]), MIN( control->nonb_cut, control->bond_cut ) + bond_cand_skin,\n'
  '                      d_bond_cand, d_bond_cand_end, system->N, d_bond_cand_flag,\n'
  '                      d_bond_rmax, bond_cand_skin, system->reax_param.num_atom_types,\n'
  '                      system->n, d_bond_hop, bond_hop_stamp, pass, d_bond_cand_j );\n'
  '                cudaCheckError( );\n'
  '            }\n'
  '\n',
  '                    ( system->d_my_atoms, *(lists[FAR_NBRS]), MIN( control->nonb_cut, control->bond_cut ) + bond_cand_skin,\n'
  '                      d_bond_cand, d_bond_cand_end, system->N, d_bond_cand_flag,\n'
  '                      d_bond_rmax, bond_cand_skin, system->reax_param.num_atom_types,\n'
  '                      system->n, d_bond_hop, bond_hop_stamp, pass, d_bond_cand_j,\n'
  '                      bond_cand_shift, d_cand_over );\n'
  '                cudaCheckError( );\n'
  '            }\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '                  system->n, system->N, system->reax_param.num_atom_types,\n'
  '                  system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS],\n'
  '                  d_bond_cand, d_bond_cand_end, d_vdw_pack, d_bond_cand_j,\n'
  '                  d_bond_ln );\n'
  '            cudaCheckError( );\n'
  '        } else {\n'
  '            k_init_bonds_opt <<< control->blocks_warp_N, control->gpu_block_size,\n',
  '                  system->n, system->N, system->reax_param.num_atom_types,\n'
  '                  system->d_max_bonds, &workspace->d_workspace->realloc[RE_BONDS],\n'
  '                  d_bond_cand, d_bond_cand_end, d_vdw_pack, d_bond_cand_j,\n'
  '                  d_bond_ln, bond_cand_shift );\n'
  '            cudaCheckError( );\n'
  '        } else {\n'
  '            k_init_bonds_opt <<< control->blocks_warp_N, control->gpu_block_size,\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '//        cudaCheckError( );\n'
  '\n'
  '        if ( control->hbond_cand > 0 ) {\n'
  '            if ( renbr == TRUE || d_hbond_cand == NULL ) {\n'
  '                /* new neighbor list: collect the hydrogen bond candidates again */\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand, &hbond_cand_size,\n'
  '                        sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand_j, &hbond_cand_j_size,\n'
  '                        sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand_end, &hbond_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  '//        cudaCheckError( );\n'
  '\n'
  '        if ( control->hbond_cand > 0 ) {\n'
  '            Memfix_Init_Over( );\n'
  '\n'
  '            if ( renbr == TRUE || d_hbond_cand == NULL || hbond_cand_force == TRUE ) {\n'
  '                hbond_cand_force = FALSE;\n'
  '                /* new neighbor list: collect the hydrogen bond candidates again */\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand, &hbond_cand_size,\n'
  '                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> hbond_cand_shift) + 1), __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand_j, &hbond_cand_j_size,\n'
  '                        sizeof(int) * ((lists[FAR_NBRS]->max_intrs >> hbond_cand_shift) + 1), __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_hbond_cand_end, &hbond_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '                    ( system->d_my_atoms, system->reax_param.d_sbp,\n'
  '                      MIN( control->nonb_cut, control->hbond_cut ) + (control->vlist_cut - control->nonb_cut),\n'
  '                      *(lists[FAR_NBRS]), system->n, system->N, d_hbond_cand, d_hbond_cand_end,\n'
  '                      d_hbond_cand_j );\n'
  '                cudaCheckError( );\n'
  '            }\n'
  '\n',
  '                    ( system->d_my_atoms, system->reax_param.d_sbp,\n'
  '                      MIN( control->nonb_cut, control->hbond_cut ) + (control->vlist_cut - control->nonb_cut),\n'
  '                      *(lists[FAR_NBRS]), system->n, system->N, d_hbond_cand, d_hbond_cand_end,\n'
  '                      d_hbond_cand_j, hbond_cand_shift, d_cand_over + 1 );\n'
  '                cudaCheckError( );\n'
  '            }\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '                  MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),\n'
  '                  system->n, system->N, system->reax_param.num_atom_types,\n'
  '                  system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS],\n'
  '                  d_hbond_cand, d_hbond_cand_end, d_vdw_pack, d_hbond_cand_j );\n'
  '            cudaCheckError( );\n'
  '        } else {\n'
  '            k_init_hbonds_opt <<< control->blocks_warp_N, control->gpu_block_size,\n',
  '                  MIN( control->nonb_cut, control->hbond_cut ), *(lists[FAR_NBRS]), *(lists[HBONDS]),\n'
  '                  system->n, system->N, system->reax_param.num_atom_types,\n'
  '                  system->d_max_hbonds, &workspace->d_workspace->realloc[RE_HBONDS],\n'
  '                  d_hbond_cand, d_hbond_cand_end, d_vdw_pack, d_hbond_cand_j, hbond_cand_shift );\n'
  '            cudaCheckError( );\n'
  '        } else {\n'
  '            k_init_hbonds_opt <<< control->blocks_warp_N, control->gpu_block_size,\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '                if ( renbr == TRUE || d_cm_tight == NULL\n'
  '                        || cm_tight_gen_seen != gpu_bond_cand_gen ) {\n'
  '                    sCudaCheckMalloc( (void **) &d_cm_tight, &cm_tight_size,\n'
  '                            sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                    sCudaCheckMalloc( (void **) &d_cm_tight_end, &cm_tight_end_size,\n'
  '                            sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  '                if ( renbr == TRUE || d_cm_tight == NULL\n'
  '                        || cm_tight_gen_seen != gpu_bond_cand_gen ) {\n'
  '                    sCudaCheckMalloc( (void **) &d_cm_tight, &cm_tight_size,\n'
  '                            sizeof(int) * Far_Local_Cap( lists[FAR_NBRS] ), __FILE__, __LINE__ );\n'
  '                    sCudaCheckMalloc( (void **) &d_cm_tight_end, &cm_tight_end_size,\n'
  '                            sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '    /* check reallocation flags on device: the flags are copied to pinned host\n'
  '     * memory, so that the copies do not block, and only their streams are waited for */\n'
  '    if ( realloc_flags_pinned == NULL ) {\n'
  '        cudaHostAlloc( (void **) &realloc_flags_pinned, sizeof(int) * 3, cudaHostAllocPortable );\n'
  '        cudaCheckError( );\n'
  '    }\n'
  '\n',
  '    /* check reallocation flags on device: the flags are copied to pinned host\n'
  '     * memory, so that the copies do not block, and only their streams are waited for */\n'
  '    if ( realloc_flags_pinned == NULL ) {\n'
  '        cudaHostAlloc( (void **) &realloc_flags_pinned, sizeof(int) * 5, cudaHostAllocPortable );\n'
  '        cudaCheckError( );\n'
  '    }\n'
  '\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        realloc_flags_pinned[2] = FALSE;\n'
  '    }\n'
  '\n'
  '    cudaStreamSynchronize( control->gpu_streams[5] );\n'
  '    cudaStreamSynchronize( control->gpu_streams[1] );\n'
  '    cudaStreamSynchronize( control->gpu_streams[2] );\n',
  '        realloc_flags_pinned[2] = FALSE;\n'
  '    }\n'
  '\n'
  '    realloc_flags_pinned[3] = FALSE;\n'
  '    realloc_flags_pinned[4] = FALSE;\n'
  '    if ( d_cand_over != NULL ) {\n'
  '        if ( bonds_done == FALSE && control->bond_cand > 0 ) {\n'
  '            sCudaMemcpyAsync( &realloc_flags_pinned[3], &d_cand_over[0], sizeof(int),\n'
  '                    cudaMemcpyDeviceToHost, control->gpu_streams[1], __FILE__, __LINE__ );\n'
  '        }\n'
  '        if ( system->total_H_atoms > 0 && control->hbond_cut > 0.0 && hbonds_done == FALSE\n'
  '                && control->hbond_cand > 0 ) {\n'
  '            sCudaMemcpyAsync( &realloc_flags_pinned[4], &d_cand_over[1], sizeof(int),\n'
  '                    cudaMemcpyDeviceToHost, control->gpu_streams[2], __FILE__, __LINE__ );\n'
  '        }\n'
  '    }\n'
  '\n'
  '    cudaStreamSynchronize( control->gpu_streams[5] );\n'
  '    cudaStreamSynchronize( control->gpu_streams[1] );\n'
  '    cudaStreamSynchronize( control->gpu_streams[2] );\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '            && workspace->realloc[RE_BONDS] == FALSE\n'
  '            && workspace->realloc[RE_HBONDS] == FALSE ? SUCCESS : FAILURE);\n'
  '\n'
  '    if ( workspace->realloc[RE_CM] == FALSE ) {\n'
  '        cm_done = TRUE;\n'
  '    }\n',
  '            && workspace->realloc[RE_BONDS] == FALSE\n'
  '            && workspace->realloc[RE_HBONDS] == FALSE ? SUCCESS : FAILURE);\n'
  '\n'
  '    /* memfix: a candidate row overflowed: collect the candidates again in rows\n'
  '     * twice as large and retry the step */\n'
  '    if ( realloc_flags_pinned[3] != FALSE ) {\n'
  '        ret = FAILURE;\n'
  '        if ( bond_cand_shift > 0 ) {\n'
  '            --bond_cand_shift;\n'
  '        }\n'
  '        bond_cand_force = TRUE;\n'
  '        sCudaMemsetAsync( &d_cand_over[0], 0, sizeof(int),\n'
  '                control->gpu_streams[1], __FILE__, __LINE__ );\n'
  '        fprintf( stderr, "[INFO] memfix: bond candidate row overflow at step %d, shift now %d\\n",\n'
  '                data->step, bond_cand_shift );\n'
  '    }\n'
  '    if ( realloc_flags_pinned[4] != FALSE ) {\n'
  '        ret = FAILURE;\n'
  '        if ( hbond_cand_shift > 0 ) {\n'
  '            --hbond_cand_shift;\n'
  '        }\n'
  '        hbond_cand_force = TRUE;\n'
  '        sCudaMemsetAsync( &d_cand_over[1], 0, sizeof(int),\n'
  '                control->gpu_streams[2], __FILE__, __LINE__ );\n'
  '        fprintf( stderr, "[INFO] memfix: hydrogen bond candidate row overflow at step %d, shift now %d\\n",\n'
  '                data->step, hbond_cand_shift );\n'
  '    }\n'
  '\n'
  '    if ( workspace->realloc[RE_CM] == FALSE ) {\n'
  '        cm_done = TRUE;\n'
  '    }\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        data->timing.init_cm += (real) (time_elapsed / 1000.0);\n'
  '    }\n'
  '#endif\n'
  '    if ( workspace->realloc[RE_BONDS] == FALSE ) {\n'
  '        bonds_done = TRUE;\n'
  '    }\n'
  '#if defined(LOG_PERFORMANCE)\n',
  '        data->timing.init_cm += (real) (time_elapsed / 1000.0);\n'
  '    }\n'
  '#endif\n'
  '    if ( workspace->realloc[RE_BONDS] == FALSE && realloc_flags_pinned[3] == FALSE ) {\n'
  '        bonds_done = TRUE;\n'
  '    }\n'
  '#if defined(LOG_PERFORMANCE)\n',
  1,
  0),
 ('cuda/gpu_forces.cu',
  '        data->timing.init_bond += (real) (time_elapsed / 1000.0);\n'
  '    }\n'
  '#endif\n'
  '    if ( workspace->realloc[RE_HBONDS] == FALSE ) {\n'
  '        hbonds_done = TRUE;\n'
  '    }\n'
  '#if defined(LOG_PERFORMANCE)\n',
  '        data->timing.init_bond += (real) (time_elapsed / 1000.0);\n'
  '    }\n'
  '#endif\n'
  '    if ( workspace->realloc[RE_HBONDS] == FALSE && realloc_flags_pinned[4] == FALSE ) {\n'
  '        hbonds_done = TRUE;\n'
  '    }\n'
  '#if defined(LOG_PERFORMANCE)\n',
  2,
  0),
 ('cuda/gpu_nonbonded.cu',
  'static int *d_vdw_tight = NULL, *d_vdw_tight_end = NULL;\n'
  'static size_t vdw_tight_size = 0, vdw_tight_end_size = 0;\n'
  'static int vdw_tight_gen_seen = -1;\n'
  '/* step 58: per pair-of-types constants of the nonbonded kernel, so that the\n'
  ' * pair loop needs no divisions by parameters */\n'
  'typedef struct\n',
  'static int *d_vdw_tight = NULL, *d_vdw_tight_end = NULL;\n'
  'static size_t vdw_tight_size = 0, vdw_tight_end_size = 0;\n'
  'static int vdw_tight_gen_seen = -1;\n'
  '/* memfix: far list capacity of the native atom rows (gpu_forces.cu) */\n'
  'extern int gpu_far_local_cap;\n'
  'static int Far_Local_Cap_NB( reax_list const * const far )\n'
  '{\n'
  '    return (gpu_far_local_cap > 0 && gpu_far_local_cap <= far->max_intrs)\n'
  '        ? gpu_far_local_cap : far->max_intrs;\n'
  '}\n'
  '/* step 58: per pair-of-types constants of the nonbonded kernel, so that the\n'
  ' * pair loop needs no divisions by parameters */\n'
  'typedef struct\n',
  1,
  0),
 ('cuda/gpu_nonbonded.cu',
  '                vdw_outer_rebuilt = TRUE;\n'
  '                /* new neighbor list: collect the half list of pairs again */\n'
  '                sCudaCheckMalloc( (void **) &d_vdw_cand, &vdw_cand_size,\n'
  '                        sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_vdw_cand_end, &vdw_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  '                vdw_outer_rebuilt = TRUE;\n'
  '                /* new neighbor list: collect the half list of pairs again */\n'
  '                sCudaCheckMalloc( (void **) &d_vdw_cand, &vdw_cand_size,\n'
  '                        sizeof(int) * Far_Local_Cap_NB( lists[FAR_NBRS] ), __FILE__, __LINE__ );\n'
  '                sCudaCheckMalloc( (void **) &d_vdw_cand_end, &vdw_cand_end_size,\n'
  '                        sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  1,
  0),
 ('cuda/gpu_nonbonded.cu',
  '                    if ( vdw_outer_rebuilt == TRUE || d_vdw_tight == NULL\n'
  '                            || vdw_tight_gen_seen != gpu_bond_cand_gen ) {\n'
  '                        sCudaCheckMalloc( (void **) &d_vdw_tight, &vdw_tight_size,\n'
  '                                sizeof(int) * lists[FAR_NBRS]->max_intrs, __FILE__, __LINE__ );\n'
  '                        sCudaCheckMalloc( (void **) &d_vdw_tight_end, &vdw_tight_end_size,\n'
  '                                sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  '                    if ( vdw_outer_rebuilt == TRUE || d_vdw_tight == NULL\n'
  '                            || vdw_tight_gen_seen != gpu_bond_cand_gen ) {\n'
  '                        sCudaCheckMalloc( (void **) &d_vdw_tight, &vdw_tight_size,\n'
  '                                sizeof(int) * Far_Local_Cap_NB( lists[FAR_NBRS] ), __FILE__, __LINE__ );\n'
  '                        sCudaCheckMalloc( (void **) &d_vdw_tight_end, &vdw_tight_end_size,\n'
  '                                sizeof(int) * system->total_cap, __FILE__, __LINE__ );\n'
  '\n',
  1,
  0),
 ('cuda/gpu_valence_angles.cu',
  '\n'
  '        /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '         * rows can be coalesced */\n'
  '        count[pi] = (num_thb_intrs + warpSize - 1) / warpSize * warpSize;\n'
  '    }\n'
  '\n'
  '#undef BL\n',
  '\n'
  '        /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '         * rows can be coalesced */\n'
  '        count[pi] = (num_thb_intrs + 7) / 8 * 8;\n'
  '    }\n'
  '\n'
  '#undef BL\n',
  1,
  0),
 ('cuda/gpu_valence_angles.cu',
  '\n'
  '    /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '     * rows can be coalesced */\n'
  '    const int cnt_j = (nvalid + warpSize - 1) / warpSize * warpSize;\n'
  '\n'
  '    for ( itr = 0, pi = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, pi += warpSize )\n'
  '    {\n',
  '\n'
  '    /* round up to the nearest multiple of warp size to ensure that reads along\n'
  '     * rows can be coalesced */\n'
  '    const int cnt_j = (nvalid + 7) / 8 * 8;\n'
  '\n'
  '    for ( itr = 0, pi = start_j + lane_id; itr < (nb + warpSize - 1) / warpSize; ++itr, pi += warpSize )\n'
  '    {\n',
  1,
  0),
 ('puremd.c',
  '\n'
  '        GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );\n'
  '\n'
  '        GPU_Compute_Forces( system, control, data, workspace, lists,\n'
  '                out_control, mpi_data );\n'
  '\n'
  '        GPU_Compute_Kinetic_Energy( system, control, workspace,\n'
  '                data, mpi_data->comm_mesh3D );\n'
  '\n',
  '\n'
  '        GPU_Generate_Neighbor_Lists( system, control, data, workspace, lists );\n'
  '\n'
  '        /* memfix: retry while a candidate row overflows (rows grow each time) */\n'
  '        retries = 0;\n'
  '        while ( GPU_Compute_Forces( system, control, data, workspace, lists,\n'
  '                    out_control, mpi_data ) != SUCCESS && retries < MAX_RETRIES )\n'
  '        {\n'
  '            ++retries;\n'
  '        }\n'
  '\n'
  '        GPU_Compute_Kinetic_Energy( system, control, workspace,\n'
  '                data, mpi_data->comm_mesh3D );\n'
  '\n',
  1,
  0)]
src = {}
for f, old, new, cnt, occ in EDITS:
    if f not in src:
        src[f] = open(os.path.join(D, f)).read()
    s = src[f]
    n = s.count(old)
    assert n == cnt, "%s: %d matches, expected %d for:\n%s" % (f, n, cnt, old[:400])
    src[f] = s.replace(old, new, 1)
for f, s in src.items():
    open(os.path.join(D, f), "w").write(s)
print("list_sizing.py: %d edits in %d files" % (len(EDITS), len(src)))
