# fixes applied to every file in src/dist_mem/hip after translation
# hipMemcpyKind is a typedef on the NVIDIA backend, so "enum hipMemcpyKind" does not compile there
s/\benum hipMemcpyKind\b/hipMemcpyKind/g
# upstream hip used the non-sync warp builtins, which nvcc rejects for sm_70 and newer;
# the _sync forms exist on both HIP backends (AMD: ROCm 6.2 and newer)
s/#define __SHFL_DOWN(m,v,d) __shfl_down(v,d)/#define __SHFL_DOWN(m,v,d) __shfl_down_sync(m,v,d)/
s/#define __BALLOT(m,p) __ballot(p)/#define __BALLOT(m,p) __ballot_sync(m,p)/
