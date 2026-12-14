# cuda2hip.sed: mechanical CUDA -> HIP source translation.
# Follows the naming used in the upstream src/dist_mem/hip tree.
s/#include <cub\/\(.*\)\.cuh>/#include <hipcub\/\1.hpp>/
s/\bcub::/hipcub::/g
s/\bUSE_CUBLAS\b/USE_HIPBLAS/g
s/\bCUBLAS_/HIPBLAS_/g
s/\bret_cublas\b/ret_hipblas/g
s/\bcublas/hipblas/g
s/\bcudaHostAllocPortable\b/hipHostMallocNumaUser | hipHostMallocPortable/g
s/\bcudaHostAlloc\b/hipHostMalloc/g
s/\bcudaMallocHost\b/hipHostMalloc/g
s/\bcudaFreeHost\b/hipHostFree/g
s/\bsCudaHostAlloc/sHipHostMalloc/g
s/\bsCudaFreeHost/sHipHostFree/g
s/\bcudaErrorDeviceAlreadyInUse\b/hipErrorContextAlreadyInUse/g
s/\bcudaDevAttrStreamPrioritiesSupported\b/hipDeviceAttributeStreamPrioritiesSupported/g
s/\bcudaDevAttrIntegrated\b/hipDeviceAttributeIntegrated/g
s/\b__CUDA_ARCH__\b/__HIP_ARCH__/g
s/MPIX_CUDA_AWARE_SUPPORT/OMPI_HAVE_MPI_EXT_ROCM/g
s/\bcuda\([A-Z]\)/hip\1/g
s/\bsCuda\([A-Z]\)/sHip\1/g
s/\bCuda_/Hip_/g
s/CUDA error:/HIP error:/g
s/CUDA capable/HIP capable/g
s/CUDA device/HIP device/g
s/CUDA API error/HIP API error/g
/HAVE_HIP/!s/\bHAVE_CUDA\b/HAVE_HIP/g
s/"cuda\//"hip\//g
