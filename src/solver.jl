# Core FluidSolver{Eq, Lim, Flx, Phys} (mirroring FLX FluidSolver.cpp & FluidSolverKernels.h)

"""
    FluidSolver(grid::FluidGrid, phys::AbstractPhysics{Eq};
                solver_cfg=SolverConfig(), amr_cfg=AmrConfig(), bc_cfg=BCConfig(),
                units=NormalizedUnits(), vary_bc_fn=nothing)

Multi-level finite-volume fluid/MHD solver parameterized at compile time on:
- `Eq <: AbstractEquation`: equation traits (`ScalarEq`, `MhdEq`, `MhdHypEq`, `MhdPeEq`, `MhdAnisoPEq`, ...)
- `Lim <: AbstractLimiter`: TVD slope limiter (`FirstOrderLimiter`, `MinmodLimiter`, `McLimiter`, `Mc3Limiter`)
- `Flx <: AbstractFluxScheme`: Riemann solver (`RusanovFlux`, `LindeFlux`, `SokolovFlux`, `HlldFlux`)
- `Phys <: AbstractPhysics{Eq}`: equation physics functor
"""
mutable struct FluidSolver{
        Eq <: AbstractEquation,
        Lim <: AbstractLimiter,
        Flx <: AbstractFluxScheme,
        Phys <: AbstractPhysics{Eq},
        U <: AbstractUnitSystem,
    } <: AbstractTimedObject
    grid::FluidGrid
    phys::Phys
    limiter::Lim
    flux_scheme::Flx
    solver_cfg::SolverConfig
    amr_cfg::AmrConfig
    bc_cfg::BCConfig
    units::U
    vary_bc_fn::Any
    # Per-level MultiFabs (indexed 1:n_levels(grid))
    state_new::Vector{AMReX.JlMultiFabAllocated}
    state_old::Vector{AMReX.JlMultiFabAllocated}
    fluxes::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    flux_regs::Vector{AMReX.JlYAFluxRegisterAllocated}
    scratch_pool::ScratchMultiFabPool
    # Time bookkeeping
    time::Float64
    dt::Float64
    step::Int
    time_new::Vector{Float64}
    time_old::Vector{Float64}
    # Profiling
    timer::TimerOutput
end

@inline LingXiaoBase.simulation_time(s::FluidSolver) = s.time
@inline LingXiaoBase.simulation_step(s::FluidSolver) = s.step
@inline LingXiaoBase.grid(s::FluidSolver) = s.grid
@inline LingXiaoBase.units(s::FluidSolver) = s.units

function FluidSolver(
        grid::FluidGrid, phys::Phys;
        solver_cfg::SolverConfig = SolverConfig(),
        amr_cfg::AmrConfig = AmrConfig(),
        bc_cfg::BCConfig = BCConfig(),
        units::U = NormalizedUnits(),
        vary_bc_fn = nothing,
    ) where {Eq <: AbstractEquation, Phys <: AbstractPhysics{Eq}, U <: AbstractUnitSystem}
    lim = make_limiter(solver_cfg.limiter, solver_cfg.n_order)
    flx = make_flux_scheme(solver_cfg.flux)
    nlev = n_levels(grid)
    nv = nvar(Eq)
    nfc = nface_comp(phys)
    ng = grid.config.n_ghost

    state_new = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    state_old = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    fluxes = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev)
    flux_regs = AMReX.JlYAFluxRegisterAllocated[]

    for lev in 0:(nlev - 1)
        state_new[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
        state_old[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
        fluxes[lev + 1] = (
            allocate_face_mf(grid, lev, 1, nfc, 0),
            allocate_face_mf(grid, lev, 2, nfc, 0),
            allocate_face_mf(grid, lev, 3, nfc, 0),
        )
    end
    for lev in 1:(nlev - 1)
        push!(flux_regs, AMReX.YAFluxRegister(grid.amr, lev, nflux(Eq)))
    end

    return FluidSolver{Eq, typeof(lim), typeof(flx), Phys, U}(
        grid, phys, lim, flx, solver_cfg, amr_cfg, bc_cfg, units, vary_bc_fn,
        state_new, state_old, fluxes, flux_regs, ScratchMultiFabPool(),
        0.0, 0.0, 0, zeros(Float64, nlev), zeros(Float64, nlev),
        TimerOutput(),
    )
end

"""
    init_state!(solver::FluidSolver{Eq}, ic_fn; is_primitive::Bool=true)

Initialize `state_new` and `state_old` on all AMR levels from `ic_fn(x, y, z)`.
When `is_primitive=true`, converts primitive velocity to momentum via `prim_to_cons_state`.
"""
function init_state!(solver::FluidSolver{Eq}, ic_fn; is_primitive::Bool = true) where {Eq}
    nlev = n_levels(solver.grid)
    nv = nvar(Eq)
    for lev in 0:(nlev - 1)
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        mf = solver.state_new[lev + 1]
        AMReX.each_fab(mf) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                raw = ic_fn(xc, yc, zc)
                w = SVector{nv, Float64}(raw)
                u = (is_primitive && !(Eq === ScalarEq)) ? prim_to_cons_state(solver.phys, w) : w
                for n in 1:nv
                    arr[i, j, k, n] = u[n]
                end
            end
        end
        apply_body_bc!(mf, solver.grid, lev, solver.phys)
        AMReX.copy_from!(solver.state_old[lev + 1], mf, 0, 0, nv, 0)
        solver.time_new[lev + 1] = solver.time
        solver.time_old[lev + 1] = solver.time
    end
    average_down!(solver)
    fill_ghost_cells!(solver, solver.time)
    solver.dt = compute_dt(solver)
    return solver
end

# ==============================================================================
# 1. Ghost Cell Fill (AMReX FillBoundary / FillPatch + Outer BCs + Body)
# ==============================================================================

function fill_ghost_cells_level!(solver::FluidSolver{Eq}, lev::Int, time::Float64) where {Eq}
    mf = solver.state_new[lev + 1]
    geom = AMReX.geometry(solver.grid, lev)
    if lev == 0
        AMReX.fill_boundary!(mf, geom)
    else
        c_mf = solver.state_new[lev]
        c_geom = AMReX.geometry(solver.grid, lev - 1)
        rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
        AMReX.fill_patch_two_levels!(
            mf, time, c_mf, mf,
            0, 0, nvar(Eq),
            c_geom, geom, rr,
            solver.amr_cfg.interp_type,
        )
        AMReX.fill_boundary!(mf, geom)
    end
    apply_outer_bc!(mf, solver.grid, lev, solver.bc_cfg, solver.phys; time = time, vary_fn = solver.vary_bc_fn)
    apply_body_bc!(mf, solver.grid, lev, solver.phys)
    return nothing
end

function fill_ghost_cells!(solver::FluidSolver, time::Float64)
    @timeit solver.timer "fill_ghost_cells!" begin
        for lev in 0:(n_levels(solver.grid) - 1)
            fill_ghost_cells_level!(solver, lev, time)
        end
    end
    return nothing
end

# ==============================================================================
# 2. Fused Face Reconstruction & Numerical Flux Kernel (Zero-Allocation)
# ==============================================================================

@inline function _load_svec(arr, i::Int, j::Int, k::Int, ::Val{NV})::SVector{NV, Float64} where {NV}
    return SVector{NV, Float64}(ntuple(n -> @inbounds(arr[i, j, k, n]), Val(NV)))
end

@inline function _reconstruct_vec(
        lim::Lim,
        w1::SVector{NV, Float64}, w2::SVector{NV, Float64},
        w3::SVector{NV, Float64}, w4::SVector{NV, Float64},
        beta::Float64,
    )::Tuple{SVector{NV, Float64}, SVector{NV, Float64}} where {Lim <: AbstractLimiter, NV}
    wL = MVector{NV, Float64}(undef)
    wR = MVector{NV, Float64}(undef)
    @inbounds for n in 1:NV
        l, r = reconstruct(lim, w1[n], w2[n], w3[n], w4[n], beta)
        wL[n] = l
        wR[n] = r
    end
    return SVector{NV, Float64}(wL), SVector{NV, Float64}(wR)
end

function _compute_fluxes_dir_fab!(
        u_arr, f_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        dir::Int, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, lim::Lim, flx::Flx, beta::Float64,
        ::Val{NV}, ::Val{NFC},
    ) where {Phys, Lim, Flx, NV, NFC}
    di = dir == 1 ? 1 : 0
    dj = dir == 2 ? 1 : 0
    dk = dir == 3 ? 1 : 0
    use_b0_flag = has_b0(phys)

    @inbounds for k in rz, j in ry, i in rx
        u2 = _load_svec(u_arr, i - di, j - dj, k - dk, Val(NV))
        u3 = _load_svec(u_arr, i, j, k, Val(NV))
        w2 = cons_to_prim(phys, u2)
        w3 = cons_to_prim(phys, u3)

        if Lim === FirstOrderLimiter
            wL, wR = w2, w3
        else
            u1 = _load_svec(u_arr, i - 2 * di, j - 2 * dj, k - 2 * dk, Val(NV))
            u4 = _load_svec(u_arr, i + di, j + dj, k + dk, Val(NV))
            w1 = cons_to_prim(phys, u1)
            w4 = cons_to_prim(phys, u4)
            wL, wR = _reconstruct_vec(lim, w1, w2, w3, w4, beta)
        end

        if use_b0_flag
            xf = plo[1] + (dir == 1 ? i : i + 0.5) * dx[1]
            yf = plo[2] + (dir == 2 ? j : j + 0.5) * dx[2]
            zf = plo[3] + (dir == 3 ? k : k + 0.5) * dx[3]
            b0 = eval_b0(phys, xf, yf, zf)
        else
            b0 = (0.0, 0.0, 0.0)
        end

        fdata = face_flux(phys, flx, wL, wR, dir, b0)
        for c in 1:NFC
            f_arr[i, j, k, c] = fdata[c]
        end
    end
    return nothing
end

function compute_fluxes_level!(solver::FluidSolver{Eq, Lim, Flx, Phys}, lev::Int; force_first_order::Bool = false) where {Eq, Lim, Flx, Phys}
    u_mf = solver.state_new[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    nv = Val(nvar(Eq))
    nfc = Val(nface_comp(solver.phys))
    beta = solver.solver_cfg.limiter_beta
    lim_use = force_first_order ? FirstOrderLimiter() : solver.limiter

    for dir in 1:3
        f_mf = solver.fluxes[lev + 1][dir]
        if !solver.grid.active_dirs[dir]
            AMReX.set_val!(f_mf, 0.0)
            continue
        end
        mfi = AMReX.JlMFIter(f_mf, false)
        try
            while AMReX.is_valid(mfi)
                fbx = AMReX.valid_box(mfi)
                rx, ry, rz = AMReX.bounds(fbx)
                u_arr = AMReX.array4(u_mf, mfi)
                f_arr = AMReX.array4(f_mf, mfi)
                _compute_fluxes_dir_fab!(
                    u_arr, f_arr, rx, ry, rz, dir, plo, dx,
                    solver.phys, lim_use, solver.flux_scheme, beta, nv, nfc,
                )
                AMReX.next!(mfi)
            end
        finally
            AMReX.close!(mfi)
        end
    end
    return nothing
end

function compute_fluxes!(solver::FluidSolver)
    @timeit solver.timer "compute_fluxes!" begin
        for lev in 0:(n_levels(solver.grid) - 1)
            compute_fluxes_level!(solver, lev)
        end
    end
    return nothing
end

# ==============================================================================
# 3. Coarse-Fine Flux Replacement (BATS-R-US Conservative Flux Treatment)
# ==============================================================================

function replace_coarse_fluxes!(solver::FluidSolver)
    nlev = n_levels(solver.grid)
    nlev <= 1 && return nothing
    @timeit solver.timer "replace_coarse_fluxes!" begin
        for lev in (nlev - 1):-1:1
            rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
            c_geom = AMReX.geometry(solver.grid, lev - 1)
            f_flx = solver.fluxes[lev + 1]
            c_flx = solver.fluxes[lev]
            AMReX.average_down_faces!(f_flx, c_flx, rr, c_geom)
        end
    end
    return nothing
end

# ==============================================================================
# 4. Cell Update Kernel (+ Optional First-Order Positivity Fix FOFC)
# ==============================================================================

function _update_cells_fab!(
        u0_arr, u_arr, cs_arr,
        fx_arr, fy_arr, fz_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active_dirs::NTuple{3, Bool},
        dt::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, ::Val{NV}, ::Val{NF}, ::Val{NFC},
    )::Int where {Phys, NV, NF, NFC}
    ix = active_dirs[1] ? inv_dx[1] : 0.0
    iy = active_dirs[2] ? inv_dx[2] : 0.0
    iz = active_dirs[3] ? inv_dx[3] : 0.0
    inv_dx_eff = (ix, iy, iz)
    icm = icmax(phys)
    n_bad = 0

    @inbounds for k in rz, j in ry, i in rx
        s = cs_arr[i, j, k, 1]
        Bit.is_true_leaf(s) || continue

        u0 = _load_svec(u0_arr, i, j, k, Val(NV))
        uc = _load_svec(u_arr, i, j, k, Val(NV))

        fx_lo = _load_svec(fx_arr, i, j, k, Val(NFC))
        fx_hi = _load_svec(fx_arr, i + 1, j, k, Val(NFC))
        fy_lo = _load_svec(fy_arr, i, j, k, Val(NFC))
        fy_hi = _load_svec(fy_arr, i, j + 1, k, Val(NFC))
        fz_lo = _load_svec(fz_arr, i, j, k, Val(NFC))
        fz_hi = _load_svec(fz_arr, i, j, k + 1, Val(NFC))

        R = SVector{NF, Float64}(
            ntuple(
                n -> -(fx_hi[n] - fx_lo[n]) * ix - (fy_hi[n] - fy_lo[n]) * iy - (fz_hi[n] - fz_lo[n]) * iz,
                Val(NF),
            )
        )

        # Local time stepping when !is_time_accurate
        dt_cell = dt
        if !stage.is_time_accurate
            inv_dt_loc = 0.0
            active_dirs[1] && (inv_dt_loc += max(fx_lo[icm], fx_hi[icm]) * ix)
            active_dirs[2] && (inv_dt_loc += max(fy_lo[icm], fy_hi[icm]) * iy)
            active_dirs[3] && (inv_dt_loc += max(fz_lo[icm], fz_hi[icm]) * iz)
            dt_cell = inv_dt_loc > 0.0 ? (cfl / inv_dt_loc) : dt
            if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                dt_cell *= 0.5
            end
        end

        xyz = cell_center(plo, dx, i, j, k)
        u_new, is_bad = update_cell(
            phys, u0, uc, R,
            (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi),
            inv_dx_eff, xyz, dt_cell, stage,
        )
        if is_bad
            n_bad += 1
        end
        for n in 1:NV
            u_arr[i, j, k, n] = u_new[n]
        end
    end
    return n_bad
end

function update_cells_level!(solver::FluidSolver{Eq}, lev::Int, dt_stage::Float64, stage::StageInfo)::Int where {Eq}
    u0_mf = solver.state_old[lev + 1]
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]
    fx_mf, fy_mf, fz_mf = solver.fluxes[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
    nv = Val(nvar(Eq))
    nf = Val(nflux(Eq))
    nfc = Val(nface_comp(solver.phys))

    n_bad = 0
    mfi = AMReX.JlMFIter(u_mf, false)
    try
        while AMReX.is_valid(mfi)
            vbx = AMReX.valid_box(mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            n_bad += _update_cells_fab!(
                AMReX.array4(u0_mf, mfi),
                AMReX.array4(u_mf, mfi),
                AMReX.iarray4(cs_mf, mfi),
                AMReX.array4(fx_mf, mfi),
                AMReX.array4(fy_mf, mfi),
                AMReX.array4(fz_mf, mfi),
                rx, ry, rz, plo, dx, inv_dx, solver.grid.active_dirs,
                dt_stage, solver.solver_cfg.cfl, stage,
                solver.phys, nv, nf, nfc,
            )
            AMReX.next!(mfi)
        end
    finally
        AMReX.close!(mfi)
    end
    return n_bad
end

function update_cells!(solver::FluidSolver{Eq}, dt_stage::Float64, stage::StageInfo) where {Eq}
    @timeit solver.timer "update_cells!" begin
        nlev = n_levels(solver.grid)
        nv = nvar(Eq)
        for lev in 0:(nlev - 1)
            n_bad = update_cells_level!(solver, lev, dt_stage, stage)
            # First-Order Positivity Fix (FOFC): fallback to 1st-order fluxes on level if non-physical
            if n_bad > 0 && solver.solver_cfg.use_fofc && solver.solver_cfg.n_order > 1
                AMReX.copy_from!(solver.state_new[lev + 1], solver.state_old[lev + 1], 0, 0, nv, 0)
                fill_ghost_cells_level!(solver, lev, solver.time)
                compute_fluxes_level!(solver, lev; force_first_order = true)
                update_cells_level!(solver, lev, dt_stage, stage)
            end
        end
    end
    return nothing
end

# ==============================================================================
# 5. Average Down & After-Step Operator-Split Physics
# ==============================================================================

function average_down!(solver::FluidSolver{Eq}) where {Eq}
    nlev = n_levels(solver.grid)
    nlev <= 1 && return nothing
    @timeit solver.timer "average_down!" begin
        nv = nvar(Eq)
        for lev in (nlev - 1):-1:1
            rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
            AMReX.average_down!(
                solver.state_new[lev + 1], solver.state_new[lev],
                AMReX.geometry(solver.grid, lev), AMReX.geometry(solver.grid, lev - 1),
                Int32(0), Int32(nv), Int32(rr[1]), Int32(rr[2]), Int32(rr[3]),
            )
        end
    end
    return nothing
end

function after_step!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    has_after_step(solver.phys) || return nothing
    nv = Val(nvar(Eq))
    for lev in 0:(n_levels(solver.grid) - 1)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        mfi = AMReX.JlMFIter(u_mf, false)
        try
            while AMReX.is_valid(mfi)
                vbx = AMReX.valid_box(mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                u_arr = AMReX.array4(u_mf, mfi)
                cs_arr = AMReX.iarray4(cs_mf, mfi)
                @inbounds for k in rz, j in ry, i in rx
                    Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                    uc = _load_svec(u_arr, i, j, k, nv)
                    un = after_step_cell(solver.phys, uc, dt)
                    for n in 1:nvar(Eq)
                        u_arr[i, j, k, n] = un[n]
                    end
                end
                AMReX.next!(mfi)
            end
        finally
            AMReX.close!(mfi)
        end
    end
    return nothing
end

# ==============================================================================
# 6. CFL Time Step Reduction & Full Explicit Advance
# ==============================================================================

function compute_level_dt(solver::FluidSolver{Eq}, lev::Int)::Float64 where {Eq}
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
    active = solver.grid.active_dirs
    nv = Val(nvar(Eq))
    max_rate = 0.0

    mfi = AMReX.JlMFIter(u_mf, false)
    try
        while AMReX.is_valid(mfi)
            vbx = AMReX.valid_box(mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            u_arr = AMReX.array4(u_mf, mfi)
            cs_arr = AMReX.iarray4(cs_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
                uc = _load_svec(u_arr, i, j, k, nv)
                rate = _cell_wave_rate(solver.phys, uc, plo, dx, inv_dx, active, i, j, k)
                rate > max_rate && (max_rate = rate)
            end
            AMReX.next!(mfi)
        end
    finally
        AMReX.close!(mfi)
    end
    max_rate = AMReX.parallel_reduce_max_real(max_rate)
    return max_rate > 0.0 ? (solver.solver_cfg.cfl / max_rate) : 1.0e30
end

@inline function _cell_wave_rate(
        phys::ScalarPhysics, ::SVector{1, Float64},
        ::NTuple{3, Float64}, ::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::Float64
    rate = 0.0
    active[1] && (rate += abs(phys.velocity[1]) * inv_dx[1])
    active[2] && (rate += abs(phys.velocity[2]) * inv_dx[2])
    active[3] && (rate += abs(phys.velocity[3]) * inv_dx[3])
    return rate
end

@inline function _cell_wave_rate(
        phys::MhdPhysics{Eq, NV}, uc::SVector{NV, Float64},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        i::Int, j::Int, k::Int,
    )::Float64 where {Eq, NV}
    w = cons_to_prim(phys, uc)
    b0 = has_b0(phys) ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
    rate = 0.0
    if active[1]
        c = abs(w[iRhoUx(Eq)]) + fast_speed(phys, w, 1, b0)
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[1]
    end
    if active[2]
        c = abs(w[iRhoUy(Eq)]) + fast_speed(phys, w, 2, b0)
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[2]
    end
    if active[3]
        c = abs(w[iRhoUz(Eq)]) + fast_speed(phys, w, 3, b0)
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[3]
    end
    return rate
end

function compute_dt(solver::FluidSolver)::Float64
    @timeit solver.timer "compute_dt" begin
        dt_min = 1.0e30
        for lev in 0:(n_levels(solver.grid) - 1)
            dt_l = compute_level_dt(solver, lev)
            dt_l < dt_min && (dt_min = dt_l)
        end
        return dt_min
    end
end

"""
    advance!(solver::FluidSolver, dt::Float64)

Advance all AMR levels by `dt` using either synchronized global time stepping (Half-Step or
SSP-RK2/3) or Berger-Oliger level subcycling (`solver_cfg.use_subcycling == true`).
"""
function advance!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    @timeit solver.timer "advance!" begin
        if solver.solver_cfg.use_implicit
            advance_implicit!(solver, dt)
            return solver
        end
        if solver.solver_cfg.use_subcycling && n_levels(solver.grid) > 1
            advance_subcycled!(solver, 0, solver.time, dt)
            after_step!(solver, dt)
            if solver.solver_cfg.is_time_accurate
                solver.time += dt
            end
            solver.step += 1
            return solver
        end

        nlev = n_levels(solver.grid)
        nv = nvar(Eq)
        for lev in 0:(nlev - 1)
            AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            solver.time_old[lev + 1] = solver.time
        end

        n_stage = solver.solver_cfg.n_stage
        is_half = solver.solver_cfg.is_half_step
        is_ta = solver.solver_cfg.is_time_accurate

        for i_stage in 1:n_stage
            stage = StageInfo(i_stage, n_stage, is_half, is_ta)
            t_stage = solver.time
            if is_half && n_stage == 2 && i_stage == 2
                t_stage = solver.time + 0.5 * dt
            elseif !is_half && i_stage == 2
                t_stage = solver.time + dt
            elseif !is_half && n_stage == 3 && i_stage == 3
                t_stage = solver.time + 0.5 * dt
            end

            dt_stage = (is_half && n_stage == 2 && i_stage == 1) ? (0.5 * dt) : dt

            fill_ghost_cells!(solver, t_stage)
            compute_fluxes!(solver)
            replace_coarse_fluxes!(solver)
            update_cells!(solver, dt_stage, stage)
            average_down!(solver)
        end

        after_step!(solver, dt)
        if solver.solver_cfg.use_semi_implicit && Eq <: AbstractSingleFluidMhd
            advance_semi_implicit_resistivity!(solver, dt)
        end
        if is_ta
            solver.time += dt
        end
        for lev in 0:(nlev - 1)
            solver.time_new[lev + 1] = solver.time
        end
        solver.step += 1
    end
    return solver
end

"""
    step!(solver::FluidSolver; dt=nothing) -> Float64

Compute CFL `dt` (unless provided), advance one time step, and optionally trigger adaptive regridding.
"""
function LingXiaoBase.step!(solver::FluidSolver; dt::Union{Nothing, Float64} = nothing)::Float64
    dt_use = dt === nothing ? compute_dt(solver) : dt
    solver.dt = dt_use
    advance!(solver, dt_use)
    if solver.amr_cfg.regrid_interval > 0 && solver.step % solver.amr_cfg.regrid_interval == 0
        regrid!(solver, solver.time)
    end
    return dt_use
end

"""
    run!(solver::FluidSolver; t_end=Inf, max_steps=typemax(Int), dt_fixed=nothing)

Run the fluid solver until `solver.time >= t_end` or `solver.step >= max_steps`.
"""
function run!(
        solver::FluidSolver;
        t_end::Float64 = Inf,
        max_steps::Int = typemax(Int),
        dt_fixed::Union{Nothing, Float64} = nothing,
    )
    while solver.step < max_steps && solver.time < t_end - 1.0e-14
        dt_use = dt_fixed === nothing ? compute_dt(solver) : dt_fixed
        if isfinite(t_end) && solver.time + dt_use > t_end
            dt_use = t_end - solver.time
        end
        dt_use <= 0.0 && break
        step!(solver; dt = dt_use)
    end
    return solver
end
