<p align="right">
 <img src="https://github.com/msu-sparta/PuReMD/actions/workflows/build_test_serial.yml/badge.svg?branch=main">
</p>
<p align="right">
 <img src="https://github.com/msu-sparta/PuReMD/actions/workflows/build_test_mpi.yml/badge.svg?branch=main">
</p>

[Introduction](#introduction) |
[Build](#build) |
[Run](#run) |
[Documentation](#documentation) |
[Versions](#versions) |
[Publications](#selected-publications)

# Introduction

This repository contains the **Pu**ReMD **Re**active **M**olecular **D**ynamics
(PuReMD) project.  PuReMD is an open-source, highly performant, range-limited
atomic-level molecular dynamics code which implements the reactive force field
(ReaxFF) method coupled with a global atomic charge model for accurate
electrostatics.

The programs and the hardware they run on:

| Program | Hardware | Configure options |
| --- | --- | --- |
| `puremd` | one CPU core | `--enable-serial=yes` |
| `puremd-openmp` | the CPU cores of one node (OpenMP) | `--enable-serial=no --enable-openmp=yes` |
| `puremd-mpi` | CPUs of one or more nodes (MPI) | `--enable-serial=no --enable-mpi=yes` |
| `puremd-mpi-cuda` | one or more NVIDIA GPUs (MPI and CUDA) | `--enable-serial=no --enable-mpi-cuda=yes` |
| `puremd-mpi-hip` | one or more AMD GPUs (MPI and HIP) | `--enable-serial=no --enable-mpi-hip=yes` |

The GPU programs compute all forces, the charges and the time integration on the
GPU, for one GPU and for several GPUs on one or more nodes. They have been tested
on NVIDIA V100, A100 and H200 and on AMD MI300A.

What each code supports:

| | Shared memory (`puremd`, `puremd-openmp`) | Distributed memory, CPU (`puremd-mpi`) | Distributed memory, GPU (`puremd-mpi-cuda`, `puremd-mpi-hip`) |
| --- | --- | --- | --- |
| Charge models | QEq, EE, ACKS2, fixed charges | QEq | QEq, ACKS2, fixed charges |
| eReaxFF (explicit electrons) | yes | no | yes |
| Ensembles | NVE, NVT (Berendsen, Nose-Hoover), NPT | NVE, NVT (Berendsen, Nose-Hoover), NPT (Berendsen, isotropic and per direction) | NVE, NVT (Berendsen, Nose-Hoover), NPT (Berendsen, isotropic and per direction) |

QEq is charge equilibration, EE electronegativity equalization, and ACKS2 the
atom-condensed Kohn-Sham model approximated to second order. eReaxFF adds explicit
electrons and holes to ReaxFF (keyword `ereaxff`, see the manual).

# Build

## Requirements

- git, GNU make
- Autoconf v2.69 or newer, Automake v1.15 or newer, libtool v2.2 or newer
- C compiler with support for the C11 standard, and OpenMP v4.0+ for `puremd-openmp`
- zlib v1.2.x or newer
- MPI library (`puremd-mpi` and the GPU programs)
- `puremd-mpi-cuda`: C++14 compiler and the CUDA toolkit v11.0 or newer (tested with v12)
- `puremd-mpi-hip`: ROCm v6.2 or newer with hipCUB (tested with v7.0)

## Instructions

```bash
git clone https://github.com/msu-sparta/PuReMD.git
cd PuReMD
autoreconf -ivf
./configure --enable-serial=no --enable-mpi-cuda=yes
make -j
```

Use the configure options of the table above for the other programs. Without
options the serial program is built. The program is written to `bin/`.
`./configure --help` lists all options.

If CUDA or ROCm is not in a standard place, add `--with-cuda=<path>` or
`--with-hip=<path>`. The GPU architecture and other compiler flags are passed with
`NVCCFLAGS` (CUDA) and `HIPCCFLAGS` (HIP):

```bash
# NVIDIA A100 (sm_70 for V100, sm_90 for H200)
./configure --enable-serial=no --enable-mpi-cuda=yes NVCCFLAGS="-O3 -arch=sm_80"
# AMD MI300A
./configure --enable-serial=no --enable-mpi-hip=yes --with-hip=$ROCM_PATH \
    HIPCCFLAGS="-O3 --offload-arch=gfx942 -munsafe-fp-atomics"
```

[HIP_PORT.md](HIP_PORT.md) explains the flags of the AMD build and shows the build on a
Cray system.

# Run

Every program takes a geometry file, a force field file and a control file. For
example, for 78,480 atoms of water on four GPUs:

```bash
cd data/benchmarks/water
mpirun -np 4 ../../../bin/puremd-mpi-cuda water_78480.res ffield.water water_78480.control
```

- Use one MPI rank per GPU. By default a rank can use every GPU that it sees on its
  node; `gpus_per_node` in the control file sets the number.
- `proc_by_dim 0 0 0` in the control file lets PuReMD choose how the simulation box
  is divided among the ranks.
- The exchange between GPUs is chosen at the start from what the MPI library and the
  GPU report: device memory is passed to MPI where that works, and host memory is
  used otherwise. With `gpu_exchange_auto 1` in the control file the settings are
  chosen by timing them in the first steps instead (useful on a new machine). The
  manual lists the environment variables that change this.
- [data/benchmarks/starter_gpu.control](data/benchmarks/starter_gpu.control) and
  [data/benchmarks/starter_cpu.control](data/benchmarks/starter_cpu.control) are
  starting points for your own control files: an energy-conserving NVE run with the
  parameters grouped by topic and each one explained. A `!` or `#` starts a comment.
  A run lists the parameters of its control file that have no effect in one warning.
- The energies are written to `<simulation_name>.out` and `<simulation_name>.pot`, and
  the time per step to `<simulation_name>.log`.

The input files of the benchmark systems (300 to 340,800 atoms) are in
`data/benchmarks`. Four of them, with 56,800 to 96,512 atoms, come with a restart
file at 300 K and a control file that is ready to run, and `data/benchmarks/aln` is an
eReaxFF test input (AlN slab with explicit electrons); see
[data/benchmarks/README.md](data/benchmarks/README.md).

# Documentation

- The manual describes the input files, the control file keywords that a simulation sets,
  eReaxFF, how to run the GPU programs and the output files; a supplementary appendix
  describes the advanced options (charge solver details, GPU settings, environment
  variables): [doc/PuReMD-manual.pdf](doc/PuReMD-manual.pdf),
  built from [doc/src/manual.tex](doc/src/manual.tex). To build the PDF yourself, run
  `pdflatex manual.tex` twice in `doc/src`.
- [HIP_PORT.md](HIP_PORT.md): how the HIP sources are generated from the CUDA sources,
  and the AMD build.
- [data/benchmarks/README.md](data/benchmarks/README.md): benchmark systems and how to
  run them.
- [ChangeLog](ChangeLog): changes of each version.

# Versions

The first two numbers of a version name a development step, the third counts the
changes within it. The last commit of each step has a tag.

| Version | Content |
| --- | --- |
| 3.8 | eReaxFF (explicit electrons and holes) in the shared-memory and GPU programs, with fixed charges and ACKS2 charge groups (`MOLCHARGE`); fast ACKS2 solver for electrons (AlN slab with 73,728 particles on one A100: 70 -> 21 ms per step); fix of the binning of ghost atoms on a subdomain face (ZnO stopped at the start); intact periodic PETN benchmark; removal of unused code paths and test modes; manual with the advanced options in an appendix; van der Waals forces computed during the charge solve on several A100 GPUs (3.8.7); fix of long stretches of slow steps on MI300A (3.8.8); eReaxFF test input with an AlN slab (`data/benchmarks/aln`); fix of the pressure and of NPT in the shared-memory programs, whose `.prs` and `.out` files now give the pressure in GPa (3.8.9); fixes for NPT runs of `puremd-mpi` and the GPU programs in which the box changes a lot (3.8.12) |
| 3.7 | ACKS2 charge model on GPUs; new ACKS2 solver for GPUs and CPUs, conjugate gradient with the potentials eliminated (`cm_solver_type 2`; water with 78,480 atoms on one A100: 13.7 ms per step against 68.9 with GMRES and 8.9 with QEq); the Jacobi preconditioner of ACKS2 works again in the shared-memory code (about 28 times fewer GMRES iterations for water); `puremd-mpi` stops at the start with EE or ACKS2, which it does not implement |
| 3.6 | Less GPU memory: the GPU neighbor lists store no image offsets and, with `dist_otf 1`, no distances; each rank opens a context on its own GPU only |
| 3.5 | NPT on GPUs: Berendsen barostat with an orthogonal box, isotropic and per direction; fix of the kinetic part of the pressure (NPT results of `puremd-mpi` change) |
| 3.4 | Energy conserving ReaxFF variants behind the control keyword `reaxff_smooth` (tapers of 2019, functions of 2020) |
| 3.3 | Comprehensive code review with fixes for thermostats, safe defaults, and error checks |
| 3.2 | Faster exchange between GPUs, on one and on several nodes |
| 3.1 | The same tuned code for NVIDIA (V100, A100, H200) and AMD GPUs (AMD MI300A) |
| 3.0 | Optimized multi-GPU version |
| 2.0 | Optimized single-GPU code; HIP sources generated from the CUDA sources |
| 1.0 | Serial, OpenMP, MPI, MPI+CUDA and MPI+HIP codes (release candidate `v1.0-rc1`) |

Control files of earlier versions: since version 3.3, `t_mass` is the coupling time in
femtoseconds for the Nose-Hoover thermostat as well. It used to be the inverse of the
thermostat mass, so a value such as 0.166 must be replaced (see the manual).

# Selected Publications

Shared-Memory Versions:
- Serial, [DOI: 10.1137/100808599](https://doi.org/10.1137/100808599)
- CUDA (single GPU), [DOI: 10.1016/j.jcp.2014.04.035](http://dx.doi.org/10.1016/j.jcp.2014.04.035)
- OpenMP with charge model optimizations, [DOI: 10.1137/18M1224684](https://doi.org/10.1137/18M1224684)

Distributed-Memory Versions:
- MPI, [DOI: 10.1016/j.parco.2011.08.005](https://doi.org/10.1016/j.parco.2011.08.005)
- Hybrid MPI+OpenMP, [DOI: 10.1177/1094342017746221](https://doi.org/10.1177/1094342017746221)
- ReaxFF and charge model optimizations (MPI), [DOI: 10.1145/3330345.3330359](https://doi.org/10.1145/3330345.3330359)
- CUDA+MPI, [Purdue e-Pubs](https://docs.lib.purdue.edu/cgi/viewcontent.cgi?article=2769&context=cstech)

Applications and Integrations:
- ReaxFF force field optimization with gradients using JAX, [DOI: 10.1021/acs.jctc.2c00363](https://doi.org/10.1021/acs.jctc.2c00363)
- Embedded QM/MM calculations in Amber (Amber/ReaxFF in AmberTools), [DOI: 10.1021/acs.jpclett.2c01279](https://doi.org/10.1021/acs.jpclett.2c01279)

# License

GNU General Public License, see [COPYING](COPYING).
