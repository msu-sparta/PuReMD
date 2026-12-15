# Benchmark systems

## Four systems of 56,800 to 96,512 atoms (single-GPU and multi-GPU benchmarks)

All are periodic and run with a time step of 0.25 fs.

| System | Atoms | Folder | Force field | Original structure |
| --- | --- | --- | --- | --- |
| `water_78480` | 78,480 | `water` | `ffield.water` | `water_78480.geo` |
| `petn_96512` | 96,512 | `petn` | `ffield.petn` | `petn_96512.pdb` |
| `silica_72000` | 72,000 | `silica` | `ffield-bio` | `silica_72000.geo` |
| `bilayer_56800` | 56,800 | `bilayer` | `ffield-bio` | `bilayer_56800.pdb` |

Files of each system:

- `<system>.res`: binary restart file (`geo_format 4`) with the positions and velocities of the 300 K state
  that the benchmark runs start from. Its step counter is 300000, so a run continues from there.
- `<system>.data`: the same state as a LAMMPS data file.
- `<system>.control`: control file for a run from the restart file: NVE, 5,000 steps, energies every 10 steps,
  charge tolerance 3e-7, no trajectory or restart output.
- `.geo` or `.pdb`: the original structure without velocities. To start from it, set `geo_format` to 0 (`.geo`)
  or 1 (`.pdb`) in the control file.

### How to run

The arguments are geometry, force field and control file. Use one MPI rank per GPU and set `gpus_per_node` in
the control file to the number of GPUs on each node. From the top of the repository, after the build:

```
cd data/benchmarks/water
mpirun -np 4 ../../../bin/puremd-mpi-cuda water_78480.res ffield.water water_78480.control
```

The program is `puremd-mpi-hip` in the HIP build and `puremd-mpi` in the CPU build.

### Notes

- Reference for `water_78480` at the first step (300000): total energy -6,658,212 kcal/mol, potential energy
  -6,728,357 kcal/mol, temperature 299.85 K.
- PETN heats up by itself from this state, by about 1,300 kcal/mol per ps in PuReMD and in LAMMPS. That is a
  property of the input and not a fault of the run, so do not use it to judge energy conservation.
