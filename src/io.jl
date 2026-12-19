# I/O (AMReX plotfiles/checkpoints, BATS-R-US IDL .out) and Conservation Diagnostics

"""
    compute_totals(solver::FluidSolver{Eq}) -> NamedTuple

Compute volume-weighted global conservation integrals across all true leaf cells
(parallel-reduced across MPI ranks):
- `mass`: ∫ ρ dV
- `momentum`: (∫ Mx dV, ∫ My dV, ∫ Mz dV) (MHD)
- `b_energy`: ∫ ½ B₁² dV (MHD)
- `total_energy`: ∫ E dV (MHD)
- `max_div_b`: max |∇·B₁| over true leaf cells (MHD)
"""
function _totals_scalar_fab(u_arr, cs_arr, rx, ry, rz, dV::Float64)::Float64
    mass = 0.0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
        mass += u_arr[i, j, k, 1] * dV
    end
    return mass
end

function compute_totals(solver::FluidSolver{ScalarEq})
    if solver.grid.is_gpu
        return _with_gpu_stream(() -> _gpu_compute_totals_scalar(solver), solver.grid; sync_on_exit = false)
    end
    mass_ref = Ref(0.0)
    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        AMReX.each_fab(u_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            mass_ref[] += _totals_scalar_fab(u_arr, cs_arr, rx, ry, rz, dV)
        end
    end
    mass = AMReX.parallel_reduce_sum_real(mass_ref[])
    return (; mass)
end

function _totals_mhd_fab(
        u_arr, cs_arr, rx, ry, rz, dV::Float64,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool}, phys::MhdPhysics{Eq},
    ) where {Eq <: AbstractSingleFluidMhd}
    mass = 0.0
    mx_tot = 0.0; my_tot = 0.0; mz_tot = 0.0
    b_energy = 0.0
    total_energy = 0.0
    max_div_b = 0.0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
        rho = u_arr[i, j, k, iRho(Eq)]
        mx = u_arr[i, j, k, iRhoUx(Eq)]
        my = u_arr[i, j, k, iRhoUy(Eq)]
        mz = u_arr[i, j, k, iRhoUz(Eq)]
        bx = u_arr[i, j, k, iBx(Eq)]
        by = u_arr[i, j, k, iBy(Eq)]
        bz = u_arr[i, j, k, iBz(Eq)]
        p = u_arr[i, j, k, iP(Eq)]

        mass += rho * dV
        mx_tot += mx * dV; my_tot += my * dV; mz_tot += mz * dV
        eb = 0.5 * (bx * bx + by * by + bz * bz)
        ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
        ei = phys.inv_gamma_m1 * p
        if use_pe(Eq) && phys.use_electron_energy
            ei += phys.inv_gamma_e_m1 * u_arr[i, j, k, iPe(Eq)]
        end
        b_energy += eb * dV
        total_energy += (ei + ek + eb) * dV

        db = 0.0
        active[1] && (db += 0.5 * (u_arr[i + 1, j, k, iBx(Eq)] - u_arr[i - 1, j, k, iBx(Eq)]) * inv_dx[1])
        active[2] && (db += 0.5 * (u_arr[i, j + 1, k, iBy(Eq)] - u_arr[i, j - 1, k, iBy(Eq)]) * inv_dx[2])
        active[3] && (db += 0.5 * (u_arr[i, j, k + 1, iBz(Eq)] - u_arr[i, j, k - 1, iBz(Eq)]) * inv_dx[3])
        adb = abs(db)
        adb > max_div_b && (max_div_b = adb)
    end
    return (mass, mx_tot, my_tot, mz_tot, b_energy, total_energy, max_div_b)
end

function compute_totals(solver::FluidSolver{Eq}) where {Eq <: AbstractSingleFluidMhd}
    fill_ghost_cells!(solver, solver.time)
    if solver.grid.is_gpu
        return _with_gpu_stream(() -> _gpu_compute_totals_mhd(solver), solver.grid; sync_on_exit = false)
    end
    phys = solver.phys
    active = solver.grid.active_dirs
    acc = Ref((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        AMReX.each_fab(u_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            dm, dmx, dmy, dmz, deb, det, dmdb = _totals_mhd_fab(u_arr, cs_arr, rx, ry, rz, dV, inv_dx, active, phys)
            a = acc[]
            acc[] = (a[1] + dm, a[2] + dmx, a[3] + dmy, a[4] + dmz, a[5] + deb, a[6] + det, max(a[7], dmdb))
        end
    end

    mass, mx_tot, my_tot, mz_tot, b_energy, total_energy, max_div_b = acc[]
    mass = AMReX.parallel_reduce_sum_real(mass)
    mx_tot = AMReX.parallel_reduce_sum_real(mx_tot)
    my_tot = AMReX.parallel_reduce_sum_real(my_tot)
    mz_tot = AMReX.parallel_reduce_sum_real(mz_tot)
    b_energy = AMReX.parallel_reduce_sum_real(b_energy)
    total_energy = AMReX.parallel_reduce_sum_real(total_energy)
    max_div_b = AMReX.parallel_reduce_max_real(max_div_b)

    return (; mass, momentum = (mx_tot, my_tot, mz_tot), b_energy, total_energy, max_div_b)
end

function _totals_moment_fab(
        u_arr, cs_arr, rx, ry, rz, dV::Float64,
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        phys, ::Type{Eq}, inv_c2::Float64,
    ) where {Eq <: AbstractMomentMaxwellEq}
    nf = nfluid(Eq)
    mass = 0.0
    mx_tot = 0.0; my_tot = 0.0; mz_tot = 0.0
    fluid_energy = 0.0
    em_energy = 0.0
    max_div_b = 0.0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
        for f in 1:nf
            rho = u_arr[i, j, k, iFluidRho(Eq, f)]
            mx = u_arr[i, j, k, iFluidMx(Eq, f)]
            my = u_arr[i, j, k, iFluidMy(Eq, f)]
            mz = u_arr[i, j, k, iFluidMz(Eq, f)]
            mass += rho * dV
            mx_tot += mx * dV; my_tot += my * dV; mz_tot += mz * dV
            ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
            if Eq <: TenMomentEq
                ei = 0.5 * (
                    u_arr[i, j, k, iFluidPxx(Eq, f)] +
                        u_arr[i, j, k, iFluidPyy(Eq, f)] +
                        u_arr[i, j, k, iFluidPzz(Eq, f)]
                )
            else
                ei = phys.inv_gamma_m1[f] * u_arr[i, j, k, iFluidP(Eq, f)]
            end
            fluid_energy += (ei + ek) * dV
        end

        bx = u_arr[i, j, k, iBx(Eq)]
        by = u_arr[i, j, k, iBy(Eq)]
        bz = u_arr[i, j, k, iBz(Eq)]
        ex = u_arr[i, j, k, iEx(Eq)]
        ey = u_arr[i, j, k, iEy(Eq)]
        ez = u_arr[i, j, k, iEz(Eq)]
        eb = 0.5 * (bx * bx + by * by + bz * bz)
        ee = 0.5 * (ex * ex + ey * ey + ez * ez) * inv_c2
        em_energy += (eb + ee) * dV

        db = 0.0
        active[1] && (db += 0.5 * (u_arr[i + 1, j, k, iBx(Eq)] - u_arr[i - 1, j, k, iBx(Eq)]) * inv_dx[1])
        active[2] && (db += 0.5 * (u_arr[i, j + 1, k, iBy(Eq)] - u_arr[i, j - 1, k, iBy(Eq)]) * inv_dx[2])
        active[3] && (db += 0.5 * (u_arr[i, j, k + 1, iBz(Eq)] - u_arr[i, j, k - 1, iBz(Eq)]) * inv_dx[3])
        adb = abs(db)
        adb > max_div_b && (max_div_b = adb)
    end
    return (mass, mx_tot, my_tot, mz_tot, fluid_energy, em_energy, max_div_b)
end

function compute_totals(solver::FluidSolver{Eq}) where {Eq <: AbstractMomentMaxwellEq}
    fill_ghost_cells!(solver, solver.time)
    if solver.grid.is_gpu
        return _with_gpu_stream(() -> _gpu_compute_totals_moment(solver), solver.grid; sync_on_exit = false)
    end
    phys = solver.phys
    active = solver.grid.active_dirs
    inv_c2 = 1.0 / phys.c_light2
    acc = Ref((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        AMReX.each_fab(u_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            dm, dmx, dmy, dmz, dfe, dee, dmdb = _totals_moment_fab(
                u_arr, cs_arr, rx, ry, rz, dV, inv_dx, active, phys, Eq, inv_c2,
            )
            a = acc[]
            acc[] = (a[1] + dm, a[2] + dmx, a[3] + dmy, a[4] + dmz, a[5] + dfe, a[6] + dee, max(a[7], dmdb))
        end
    end

    mass, mx_tot, my_tot, mz_tot, fluid_energy, em_energy, max_div_b = acc[]
    mass = AMReX.parallel_reduce_sum_real(mass)
    mx_tot = AMReX.parallel_reduce_sum_real(mx_tot)
    my_tot = AMReX.parallel_reduce_sum_real(my_tot)
    mz_tot = AMReX.parallel_reduce_sum_real(mz_tot)
    fluid_energy = AMReX.parallel_reduce_sum_real(fluid_energy)
    em_energy = AMReX.parallel_reduce_sum_real(em_energy)
    max_div_b = AMReX.parallel_reduce_max_real(max_div_b)

    return (;
        mass,
        momentum = (mx_tot, my_tot, mz_tot),
        fluid_energy,
        em_energy,
        total_energy = fluid_energy + em_energy,
        max_div_b,
    )
end

function _totals_generic_fab(u_arr, cs_arr, rx, ry, rz, dV::Float64, ::Type{Eq})::Float64 where {Eq}
    nf = nfluid(Eq)
    mass = 0.0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
        for f in 1:nf
            mass += u_arr[i, j, k, iFluidRho(Eq, f)] * dV
        end
    end
    return mass
end

function compute_totals(solver::FluidSolver{Eq}) where {Eq}
    if solver.grid.is_gpu
        return _with_gpu_stream(() -> _gpu_compute_totals_generic(solver), solver.grid; sync_on_exit = false)
    end
    mass_ref = Ref(0.0)
    for lev in 0:(n_levels(solver.grid) - 1)
        dV = cell_volume(solver.grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        AMReX.each_fab(u_mf) do mfi, vbx, u_arr
            rx, ry, rz = AMReX.bounds(vbx)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            mass_ref[] += _totals_generic_fab(u_arr, cs_arr, rx, ry, rz, dV, Eq)
        end
    end
    mass = AMReX.parallel_reduce_sum_real(mass_ref[])
    return (; mass)
end

"""
    write_plotfile(solver::FluidSolver{Eq}, dirname::AbstractString; hdf5::Bool = false)

Write an AMReX single-level or multi-level plotfile (native or HDF5) for `state_new`.
"""
function AMReX.write_plotfile(solver::FluidSolver{Eq}, dirname::AbstractString; hdf5::Bool = false) where {Eq}
    nlev = n_levels(solver.grid)
    vnames = collect(String, var_names(Eq))
    geoms = [AMReX.geometry(solver.grid, l) for l in 0:(nlev - 1)]
    rrs = [Int(AMReX.ref_ratio_tuple(solver.grid, l)[1]) for l in 0:max(-1, nlev - 2)]
    if hdf5
        LingXiaoIO.write_amrex_plotfile_hdf5(
            String(dirname), solver.state_new, geoms;
            varnames = vnames, time = solver.time, step = solver.step, ref_ratios = rrs,
        )
    else
        LingXiaoIO.write_amrex_plotfile(
            String(dirname), solver.state_new, geoms;
            varnames = vnames, time = solver.time, step = solver.step, ref_ratios = rrs,
        )
    end
    return dirname
end

"""
    write_idl_out(
        solver::FluidSolver{Eq},
        filename::AbstractString;
        lev::Int = 0,
        format::Symbol = :ascii,
        plot_min = nothing,
        plot_max = nothing,
        params::AbstractVector{<:Pair{<:AbstractString, <:Real}} = Pair{String, Float64}[],
    )

Write a BATS-R-US / FLX IDL `.out` file for level `lev` (readable by `Batsrus.jl` and `flekspy`).
"""
function write_idl_out(
        solver::FluidSolver{Eq},
        filename::AbstractString;
        lev::Int = 0,
        format::Symbol = :ascii,
        plot_min = nothing,
        plot_max = nothing,
        params::AbstractVector{<:Pair{<:AbstractString, <:Real}} = Pair{String, Float64}[],
    ) where {Eq}
    vnames = collect(String, var_names(Eq))
    LingXiaoIO.write_amrex_swmf_out(
        String(filename),
        solver.state_new[lev + 1],
        AMReX.geometry(solver.grid, lev),
        vnames;
        step = solver.step,
        time = solver.time,
        active_dims = solver.grid.ndim,
        format = format,
        headline = "LingXiaoFluid.jl $(eq_name(Eq))",
        params = params,
        plot_min = plot_min,
        plot_max = plot_max,
    )
    return filename
end

"""
    save_checkpoint!(solver::FluidSolver{Eq}, dir::AbstractString) -> String

Save a rank-independent AMReX restart checkpoint of `solver` into directory `dir` using
`LingXiaoIO.save_amr_hierarchy` and `LingXiaoIO.write_level_mfs!`.
"""
function save_checkpoint!(solver::FluidSolver{Eq}, dir::AbstractString)::String where {Eq}
    d = String(dir)
    nlev = n_levels(solver.grid)
    LingXiaoIO.save_amr_hierarchy(d, solver.grid.amr; n_levels = nlev)
    LingXiaoIO.write_level_mfs!(d, solver.state_new, "state_new")
    LingXiaoIO.write_level_mfs!(d, solver.state_old, "state_old")
    use_ct = solver.solver_cfg.use_ct
    if use_ct
        LingXiaoIO.write_level_mfs!(d, [fb[1] for fb in solver.face_B], "face_Bx")
        LingXiaoIO.write_level_mfs!(d, [fb[2] for fb in solver.face_B], "face_By")
        LingXiaoIO.write_level_mfs!(d, [fb[3] for fb in solver.face_B], "face_Bz")
        LingXiaoIO.write_level_mfs!(d, [fb[1] for fb in solver.face_B_old], "face_Bx_old")
        LingXiaoIO.write_level_mfs!(d, [fb[2] for fb in solver.face_B_old], "face_By_old")
        LingXiaoIO.write_level_mfs!(d, [fb[3] for fb in solver.face_B_old], "face_Bz_old")
    end

    if AMReX.parallel_ioprocessor()
        hdr = joinpath(d, "Header")
        tmp = joinpath(d, ".tmp_Header_$(getpid())_$(time_ns())")
        try
            open(tmp, "w") do io
                println(io, "eq_name = ", eq_name(Eq))
                println(io, "time = ", repr(solver.time))
                println(io, "dt = ", repr(solver.dt))
                println(io, "step = ", solver.step)
                println(io, "n_levels = ", nlev)
                println(io, "use_ct = ", use_ct)
                println(io, "time_new = ", join([repr(t) for t in solver.time_new], ","))
                println(io, "time_old = ", join([repr(t) for t in solver.time_old], ","))
            end
            mv(tmp, hdr; force = true)
        catch
            rm(tmp; force = true)
            rethrow()
        end
    end
    AMReX.parallel_barrier()
    return d
end

"""
    load_checkpoint!(solver::FluidSolver{Eq}, dir::AbstractString) -> solver

Restore `solver` hierarchy, MultiFab states, ghost cells, and time metadata from a checkpoint
written by [`save_checkpoint!`](@ref). Supports restarting on a different MPI rank count.
"""
function load_checkpoint!(solver::FluidSolver{Eq}, dir::AbstractString) where {Eq}
    d = String(dir)
    hdr = joinpath(d, "Header")
    isfile(hdr) || throw(ArgumentError("Checkpoint header not found: $hdr"))

    meta = Dict{String, String}()
    for line in eachline(hdr)
        s = strip(line)
        isempty(s) && continue
        parts = split(s, '='; limit = 2)
        length(parts) == 2 && (meta[strip(parts[1])] = strip(parts[2]))
    end

    expected_eq = eq_name(Eq)
    got_eq = get(meta, "eq_name", "")
    got_eq == expected_eq || throw(ArgumentError("Checkpoint eq_name=$got_eq does not match $expected_eq"))

    nlev = LingXiaoIO.restore_amr_hierarchy!(solver.grid.amr, d)
    expected_nlev = parse(Int, meta["n_levels"])
    nlev == expected_nlev || throw(ArgumentError("Restored n_levels=$nlev does not match Header n_levels=$expected_nlev"))

    _gpu_invalidate_cache!(solver)
    invalidate_scratch_pool!(solver.scratch_pool)
    rebuild_status_masks!(solver.grid)

    nv = nvar(Eq)
    nfc = nface_comp(solver.phys)
    ng = solver.grid.config.n_ghost
    use_ct = solver.solver_cfg.use_ct
    ng_flux = use_ct ? 1 : 0

    new_state = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    new_old = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    new_fluxes = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev)
    new_regs = AMReX.JlYAFluxRegisterAllocated[]
    new_face_B = NTuple{3, AMReX.JlMultiFabAllocated}[]
    new_face_B_old = NTuple{3, AMReX.JlMultiFabAllocated}[]
    new_edge_E = NTuple{3, AMReX.JlMultiFabAllocated}[]
    new_edge_regs = AMReX.JlEdgeFluxRegisterAllocated[]

    for lev in 0:(nlev - 1)
        new_state[lev + 1] = allocate_cell_mf(solver.grid, lev, nv, ng)
        new_old[lev + 1] = allocate_cell_mf(solver.grid, lev, nv, ng)
        new_fluxes[lev + 1] = (
            allocate_face_mf(solver.grid, lev, 1, nfc, ng_flux),
            allocate_face_mf(solver.grid, lev, 2, nfc, ng_flux),
            allocate_face_mf(solver.grid, lev, 3, nfc, ng_flux),
        )
        if use_ct
            push!(
                new_face_B, (
                    allocate_face_mf(solver.grid, lev, 1, 1, 1),
                    allocate_face_mf(solver.grid, lev, 2, 1, 1),
                    allocate_face_mf(solver.grid, lev, 3, 1, 1),
                ),
            )
            push!(
                new_face_B_old, (
                    allocate_face_mf(solver.grid, lev, 1, 1, 1),
                    allocate_face_mf(solver.grid, lev, 2, 1, 1),
                    allocate_face_mf(solver.grid, lev, 3, 1, 1),
                ),
            )
            push!(
                new_edge_E, (
                    allocate_edge_mf(solver.grid, lev, 1, 1, 0),
                    allocate_edge_mf(solver.grid, lev, 2, 1, 0),
                    allocate_edge_mf(solver.grid, lev, 3, 1, 0),
                ),
            )
        end
    end
    for lev in 1:(nlev - 1)
        push!(new_regs, AMReX.YAFluxRegister(solver.grid.amr, lev, nflux(Eq)))
        if use_ct
            push!(new_edge_regs, AMReX.EdgeFluxRegister(solver.grid.amr, lev, 1))
        end
    end

    solver.state_new = new_state
    solver.state_old = new_old
    solver.fluxes = new_fluxes
    solver.flux_regs = new_regs
    solver.face_B = new_face_B
    solver.face_B_old = new_face_B_old
    solver.edge_E = new_edge_E
    solver.edge_flux_regs = new_edge_regs

    LingXiaoIO.read_level_mfs!(solver.state_new, d, "state_new")
    LingXiaoIO.read_level_mfs!(solver.state_old, d, "state_old")
    if use_ct && get(meta, "use_ct", "false") == "true"
        LingXiaoIO.read_level_mfs!([fb[1] for fb in solver.face_B], d, "face_Bx")
        LingXiaoIO.read_level_mfs!([fb[2] for fb in solver.face_B], d, "face_By")
        LingXiaoIO.read_level_mfs!([fb[3] for fb in solver.face_B], d, "face_Bz")
        LingXiaoIO.read_level_mfs!([fb[1] for fb in solver.face_B_old], d, "face_Bx_old")
        LingXiaoIO.read_level_mfs!([fb[2] for fb in solver.face_B_old], d, "face_By_old")
        LingXiaoIO.read_level_mfs!([fb[3] for fb in solver.face_B_old], d, "face_Bz_old")
        for lev in 0:(nlev - 1)
            fill_face_B_ghosts_ct!(solver.face_B[lev + 1], solver.grid, lev)
            fill_face_B_ghosts_ct!(solver.face_B_old[lev + 1], solver.grid, lev)
        end
    end

    solver.time = parse(Float64, meta["time"])
    solver.dt = parse(Float64, meta["dt"])
    solver.step = parse(Int, meta["step"])
    resize!(solver.time_new, nlev)
    resize!(solver.time_old, nlev)
    if haskey(meta, "time_new")
        vals = [parse(Float64, strip(x)) for x in split(meta["time_new"], ",") if !isempty(strip(x))]
        for i in 1:min(length(vals), nlev)
            solver.time_new[i] = vals[i]
        end
    else
        fill!(solver.time_new, solver.time)
    end
    if haskey(meta, "time_old")
        vals = [parse(Float64, strip(x)) for x in split(meta["time_old"], ",") if !isempty(strip(x))]
        for i in 1:min(length(vals), nlev)
            solver.time_old[i] = vals[i]
        end
    else
        fill!(solver.time_old, solver.time)
    end

    fill_ghost_cells!(solver, solver.time)
    return solver
end
