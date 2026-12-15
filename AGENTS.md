See [README.md](./README.md) for the overview of `LingXiaoFluid.jl` (AMReX-backed parametric multi-equation finite-volume fluid/MHD and 5-/6-/10-moment Maxwell solver).

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and prefer explicit imports (`using Pkg: sym`) in `src/`.
- Preserve compile-time specialization across equation traits (`ScalarEq`, `MhdEq`..`TenMomentEq`) with zero runtime dispatch, zero `Core.Box`es, and `0 B` steady-state heap allocations on `compute_dt`, `advance!`, and `fill_ghost_cells!` ([test/test_hygiene_perf.jl](./test/test_hygiene_perf.jl); `use_threading = false` must stay `0 B` regardless of `Threads.nthreads()`).
- Keep `FluidGrid` status bitmasks (`LingXiaoBase.Bit`) and `AMReX.AmrCore` ownership compatible with `LingXiaoPIC` and `LingXiaoCoupling` shared-grid coupling; delegate status-mask and geometry helpers to `LingXiaoBase`.
- Wrap AMReX runs cleanly with `AMReX.amrex_init`, `GC.gc()`, and `AMReX.amrex_finalize()`, and keep `@compile_workload` in [src/LingXiaoFluid.jl](./src/LingXiaoFluid.jl) in sync with API changes.
- Document every exported symbol; add internal comments or docstrings only when behavior is not obvious from names and types.
- Commit titles follow `<type>: brief summary` (e.g., `feat:`, `fix:`, `perf:`, `refactor:`, `docs:`); link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `run_hygiene_checks` passing; minimum supported Julia version is `1.13`).
- Keep test-only packages (`Test`, `LingXiaoTest`) in `[extras]`/`[targets]`.

# Testing, docs, and benchmarks
- Full single-rank test suite (hygiene/perf, phase1, numerics, scalar AMR, MHD physics, multi-ion/5-moment/implicit, 6-moment, and 10-moment): `julia --project=. -e 'using Pkg; Pkg.test()'`
- Targeted suites via `test_args` (e.g., `hygiene`, `mhd`, `sixmoment`, `tenmoment`, or `--include-expensive`): `julia --project=. -e 'using Pkg; Pkg.test(; test_args=["hygiene", "mhd"])'`
- 2- and 4-rank MPI test suite ([test/test_mpi.jl](./test/test_mpi.jl), matching [`.github/workflows/mpi.yml`](./.github/workflows/mpi.yml)):
  `julia --project=. -e 'using AMReX; mpi = getfield(AMReX.jlamrex_jll, Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)); run(`$(mpi.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi.jl`)'`
- Docs ([docs/make.jl](./docs/make.jl)) and benchmarks ([benchmark/benchmarks.jl](./benchmark/benchmarks.jl), [benchmark/compare_cpp_flx.jl](./benchmark/compare_cpp_flx.jl)).
