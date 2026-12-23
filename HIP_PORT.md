# HIP version (AMD GPUs)

The program `puremd-mpi-hip` is the HIP version of `puremd-mpi-cuda`. Both have the same
kernels, defaults and control file keywords.

## Sources

The sources in `src/dist_mem/hip` are generated from `src/dist_mem/cuda`. Make changes in
`src/dist_mem/cuda` and generate the HIP sources again with `tools/cuda2hip/translate.sh`:

- `cuda2hip.sed` renames the CUDA functions, types and headers to their HIP counterparts.
- Files that had been edited by hand for HIP before version 2.0 are merged with those edits.
  The script compares with the source of version 1.0 for this; set `UP` to the `src/dist_mem`
  directory of such a checkout (commit `7276c15`).
- `hip_post.sed` applies a few corrections to every file.

The kernels do not assume a warp (wavefront) width: `WARP_SIZE` in
`src/dist_mem/reax_types.h` is 64 on AMD GPUs and 32 on NVIDIA GPUs, and lane masks have a
matching type.

## Build

ROCm 6.2 or newer with hipCUB is needed. The code was tested with ROCm 7.0.

```bash
autoreconf -ivf
./configure --enable-serial=no --enable-mpi-hip=yes --with-hip=$ROCM_PATH \
    HIPCCFLAGS="-O3 --offload-arch=gfx942"
make -j
```

- `--offload-arch`: the architecture of the GPU; `gfx942` is the MI300 series.
- Do not add `-munsafe-fp-atomics` for the MI300 series: the compiler uses the hardware
  instructions for floating-point atomic additions without it. With ROCm 7.0 on MI300A the flag
  made the steps up to 2 % longer, and 6 to 12 % longer with ACKS2.

On Cray systems, use the compiler wrappers, and pass their include paths to `hipcc`. This is
the build that was tested on MI300A, with the modules `PrgEnv-gnu`, `rocm/7.0.0`,
`craype-accel-amd-gfx942` and `craype-x86-genoa`:

```bash
./configure --enable-serial=no --enable-mpi-hip=yes --with-hip=$ROCM_PATH \
    ac_cv_header_lapacke_h=no CC=cc CXX=CC MPICC=cc MPICXX=CC \
    HIPCCFLAGS="-O3 --offload-arch=gfx942 $(cc --cray-print-opts=cflags)" \
    CFLAGS="-O3" CXXFLAGS="-O3"
```

## Run

- Start one MPI rank per GPU (on MI300A: per APU).
- With Cray MPICH, set `MPICH_GPU_SUPPORT_ENABLED=1` so that MPI accepts device memory.
- PuReMD sets `GPU_MAX_HW_QUEUES=8` at the start unless the variable is already set. Its GPU
  streams wait for each other, and with the ROCm default of 4 hardware queues two streams can
  share a queue, which can stall a run. Do not set the variable below 6.
