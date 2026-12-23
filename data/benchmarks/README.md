# Benchmark systems

## Four systems of 56,800 to 96,512 atoms (single-GPU and multi-GPU benchmarks)

All are periodic and run with a time step of 0.25 fs.

| System | Atoms | Folder | Force field | Original structure |
| --- | --- | --- | --- | --- |
| `water_78480` | 78,480 | `water` | `ffield.water` | `water_78480.geo` |
| `petn_96512` | 96,512 | `petn` | `ffield.budzien` | `petn_96512.pdb` |
| `silica_72000` | 72,000 | `silica` | `ffield-bio` | `silica_72000.geo` |
| `bilayer_56800` | 56,800 | `bilayer` | `ffield-bio` | `bilayer_56800.pdb` |

Files of each system:

- `<system>.res`: binary restart file (`geo_format 4`) with the positions and velocities of the 300 K state
  that the benchmark runs start from. Its step counter is 300000 (750000 for PETN), so a run continues from
  there.
- `<system>.data`: the same state as a LAMMPS data file.
- `<system>.control`: control file for a run from the restart file: NVE, canonical ReaxFF, 5,000 steps,
  energies every 10 steps, charge tolerance 3e-7, no trajectory or restart output. The same file serves the GPU
  programs and the CPU program; the CPU program says in a warning that it does not use `gpus_per_node`.
- `.geo` or `.pdb`: the original structure without velocities (for PETN, the positions of the 300 K state). To
  start from it, set `geo_format` to 0 (`.geo`) or 1 (`.pdb`) in the control file.

PETN (since version 3.8.5) is a periodic crystal of 3,328 molecules (52 x 4 x 8 unit cells, 493.5 x 38.0 x
55.9 A, 1.667 g/cm3) with the PETN force field of Budzien, Thompson and Zybin, J. Phys. Chem. B 113, 13142
(2009), as distributed with LAMMPS (`ffield.budzien`). It was heated from 10 K to 300 K and held at 300 K (50 ps in
all, time step 0.1 fs); all molecules are intact and the temperature is even along the crystal. The PETN files of earlier versions (a slab with
the older `ffield.petn`, heated unevenly) held a partly decomposed state that heated up by itself in NVE in any
program. `ffield.petn` and `petn_48256.pdb` are kept for older inputs.

### How to run

The arguments are geometry, force field and control file. Use one MPI rank per GPU and set `gpus_per_node` in
the control file to the number of GPUs on each node. From the top of the repository, after the build:

```
cd data/benchmarks/water
mpirun -np 4 ../../../bin/puremd-mpi-cuda water_78480.res ffield.water water_78480.control
```

The program is `puremd-mpi-hip` in the HIP build and `puremd-mpi` in the CPU build.

### Starter control files

`starter_gpu.control` (GPU programs) and `starter_cpu.control` (CPU program) in this folder are starting points
for control files of your own. They set up an energy-conserving NVE run of `water_78480` (`reaxff_smooth 1`,
charge tolerance 1e-8, 125 ps, a restart file every 10 ps), list the parameters by topic with the ones that every
run sets first, and explain each one in a comment. To try one:

```
cd data/benchmarks/water
mpirun -np 4 ../../../bin/puremd-mpi-cuda water_78480.res ffield.water ../starter_gpu.control
```

### ACKS2 test inputs

`water/water_6540_acks2.control` and `water/water_78480_acks2.control` run water with the ACKS2 charge model
(force field `ffield_acks2.water`, from the structure in `water_6540.pdb` or `water_78480.geo`, NVE, 100
steps, conjugate gradient with the potentials eliminated, tolerance 1e-8). The same files run in the
shared-memory programs, which give the reference, and in the GPU programs (since version 3.7); `puremd-mpi`
has QEq only:

```
cd data/benchmarks/water
../../../bin/puremd water_6540.pdb ffield_acks2.water water_6540_acks2.control
mpirun -np 1 ../../../bin/puremd-mpi-cuda water_6540.pdb ffield_acks2.water water_6540_acks2.control
```

Reference for `water_6540_acks2` (shared memory, version 3.7): total energy -546,400.12 kcal/mol at step 0
and -546,436.68 kcal/mol at step 100; the solver column of the `.log` file shows 47 products with the charge
matrix at step 0 and about 19 per step after step 10. With `cm_solver_type 0` (GMRES with the Jacobi
preconditioner) the energies are the same and the solver needs about 104 products with the matrix per step.

### eReaxFF test input (AlN slab with explicit electrons)

`aln/aln_73728.bgf` is an AlN slab (12 x 12 cells, 132.3 x 152.8 A, 17.7 A thick in a box 250 A high) with
18,432 Al, 18,432 N and 36,864 explicit electrons (element `El`); `aln/aln_8192.bgf` is the same slab with 4 x 4
cells (8,192 particles). The force field `aln/ffield.aln` (eReaxFF for Al, N and electrons) comes from the group
of A. C. T. van Duin (Penn State). `aln/aln_ereaxff.control` runs eReaxFF with ACKS2 charges (CG, tolerance
3e-7), NVE from the structure at 0 K, 500 steps of 0.1 fs. The `MOLCHARGE` line of the BGF file keeps the total
charge of the Al and N atoms constant. It runs in the GPU programs and in the shared-memory program;
`puremd-mpi` stops at the start with eReaxFF:

```
cd data/benchmarks/aln
mpirun -np 4 ../../../bin/puremd-mpi-cuda aln_73728.bgf ffield.aln aln_ereaxff.control
```

Reference (version 3.8.7, A100; the same on 1 and 4 GPUs and in version 3.8.5): `aln_73728` total energy
-3,725,530.98 kcal/mol at step 0 and -3,725,974.83 kcal/mol at step 500 (59.2 K); `aln_8192` -413,947.89 and
-413,997.20 kcal/mol, and the shared-memory program gives the same energies (steps 0 and 20). About 12 s on one
A100 and 9 s on four for `aln_73728`. The force field gives one warning about inconsistent van der Waals
parameters at the start.

### Notes

- Reference for `water_78480` at the first step (300000): total energy -6,658,212 kcal/mol, potential energy
  -6,728,357 kcal/mol, temperature 299.85 K.
- Reference for `petn_96512` at the first step (750000): total energy -9,500,339 kcal/mol, potential energy
  -9,586,585 kcal/mol, temperature 299.79 K. PETN at 300 K stays intact in NVE: in 5 ps (20,000 steps of
  0.25 fs, 4 A100 GPUs) the total energy changed by +136 kcal/mol with canonical ReaxFF (tolerance 3e-7) and by
  -0.6 kcal/mol with `reaxff_smooth 1` (tolerance 1e-8). For hot, reacting PETN use a time step of 0.1 fs or
  less.
