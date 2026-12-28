# Core FluidSolver{Eq, Phys} (mirroring FLX FluidSolver.cpp & FluidSolverKernels.h)

@noinline function _cold_call(f::F, solver, args...)::Nothing where {F}
    Base.inferencebarrier(f)(Base.inferencebarrier(solver), args...)
    return nothing
end

@noinline function _update_ionosphere_hook!(solver)::Nothing
    update_ionosphere!(solver.ionosphere, solver)
    return nothing
end

@noinline function _apply_exosphere_hook!(solver, dt::Float64)::Nothing
    apply_exosphere_sources!(solver, solver.exosphere, dt)
    return nothing
end

@noinline function _apply_ionosphere_body_bc_hook!(solver, mf, lev::Int)::Nothing
    apply_ionosphere_body_bc!(
        mf, solver.grid, lev, solver.phys, solver.ionosphere;
        use_threading = solver.solver_cfg.use_threading, tile_buf = solver._tile_buf,
    )
    return nothing
end

@noinline function _ct_save_old_hook!(solver, nlev::Int)::Nothing
    for lev in 0:(nlev - 1)
        fb = solver.face_B[lev + 1]
        fbo = solver.face_B_old[lev + 1]
        for d in 1:3
            AMReX.copy_from!(fbo[d], fb[d], 0, 0, 1, 0)
        end
    end
    return nothing
end

@noinline function _ct_pre_update_hook!(solver, nlev::Int)::Nothing
    for lev in 0:(nlev - 1)
        fill_flux_ghosts_ct!(solver, lev)
        compute_ct_edge_E_level!(solver, lev)
    end
    if nlev > 1
        for lev in (nlev - 1):-1:1
            rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
            AMReX.average_down_edges!(solver.edge_E[lev + 1], solver.edge_E[lev], rr)
        end
    end
    return nothing
end

@noinline function _ct_post_update_hook!(solver, nlev::Int, dt_stage::Float64, stage::StageInfo)::Nothing
    for lev in 0:(nlev - 1)
        update_ct_face_B_level!(solver, lev, dt_stage, stage)
    end
    if nlev > 1
        for lev in (nlev - 1):-1:1
            rr = AMReX.ref_ratio_tuple(solver.grid, lev - 1)
            cgeom = AMReX.geometry(solver.grid, lev - 1)
            AMReX.average_down_faces!(solver.face_B[lev + 1], solver.face_B[lev], rr, cgeom)
        end
    end
    for lev in 0:(nlev - 1)
        sync_cell_B_from_face_B_level!(solver, lev)
    end
    return nothing
end

@noinline function _apply_outer_bc_vary!(
        mf, grid::FluidGrid, lev::Int, bc::BCConfig, phys,
        time::Float64, vary_fn, use_threading::Bool, tile_buf,
    )::Nothing
    apply_outer_bc!(
        mf, grid, lev, bc, phys;
        time = time, vary_fn = vary_fn,
        use_threading = use_threading, tile_buf = tile_buf,
    )
    return nothing
end

"""
    FluidSolver(grid::FluidGrid, phys::AbstractPhysics{Eq};
                solver_cfg=SolverConfig(), amr_cfg=AmrConfig(), bc_cfg=BCConfig(),
                units=NormalizedUnits(), vary_bc_fn=nothing)

Multi-level finite-volume fluid/MHD solver parameterized at compile time on:
- `Eq <: AbstractEquation`: equation traits (`ScalarEq`, `MhdEq`, `MhdHypEq`, `MhdPeEq`, `MhdAnisoPEq`, ...)
- `Phys <: AbstractPhysics{Eq}`: equation physics functor

The limiter and flux scheme are dispatched once per level inside `compute_fluxes_level!`
so inner FAB and cell loops remain fully specialized with zero heap allocations while
avoiding recompiling the entire solver for every `(Limiter, Flux)` pair.
"""
mutable struct FluidSolver{
        Eq <: AbstractEquation,
        Phys <: AbstractPhysics{Eq},
    } <: AbstractTimedObject
    const grid::FluidGrid
    const phys::Phys
    const limiter::AbstractLimiter
    const flux_scheme::AbstractFluxScheme
    const solver_cfg::SolverConfig
    const amr_cfg::AmrConfig
    const bc_cfg::BCConfig
    const units::AbstractUnitSystem
    const vary_bc_fn::Any
    # Per-level MultiFabs (indexed 1:n_levels(grid))
    state_new::Vector{AMReX.JlMultiFabAllocated}
    state_old::Vector{AMReX.JlMultiFabAllocated}
    fluxes::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    flux_regs::Vector{AMReX.JlYAFluxRegisterAllocated}
    face_B::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    face_B_old::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    edge_E::Vector{NTuple{3, AMReX.JlMultiFabAllocated}}
    edge_flux_regs::Vector{AMReX.JlEdgeFluxRegisterAllocated}
    # BDF2 multi-step previous-step state storage (allocated lazily only when use_bdf2=true)
    const state_prev::Vector{AMReX.JlMultiFabAllocated}
    dt_prev::Float64
    const scratch_pool::ScratchMultiFabPool
    # Time bookkeeping
    time::Float64
    dt::Float64
    step::Int
    const time_new::Vector{Float64}
    const time_old::Vector{Float64}
    # Reusable scratch accumulators & thread tile buffers (eliminates per-step heap allocations)
    _n_bad_acc::Int
    _max_rate_acc::Float64
    const _sample_buf::Vector{Float64}
    const _tile_buf::Vector{_TileEntry}
    const _nbad_buf::Vector{Int}
    const _rate_buf::Vector{Float64}
    # Optional space-weather couplings (ionosphere electrodynamics & neutral exosphere)
    ionosphere::Any
    exosphere::Any
    # Lazily populated GPU BatchedMFDescriptor / B0 cache (zero CPU impact)
    const _gpu_cache::Base.RefValue{Any}
    # Profiling
    const timer::TimerOutput
end

@inline LingXiaoBase.simulation_time(s::FluidSolver) = s.time
@inline LingXiaoBase.simulation_step(s::FluidSolver) = s.step
@inline LingXiaoBase.grid(s::FluidSolver) = s.grid
@inline LingXiaoBase.units(s::FluidSolver) = s.units

function _allocate_level_hierarchy(grid::FluidGrid, ::Type{Eq}, phys, use_ct::Bool) where {Eq}
    nlev = n_levels(grid)
    nv = nvar(Eq)
    nfc = nface_comp(phys)
    ng = grid.config.n_ghost
    ng_flux = use_ct ? 1 : 0

    state_new = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    state_old = Vector{AMReX.JlMultiFabAllocated}(undef, nlev)
    fluxes = Vector{NTuple{3, AMReX.JlMultiFabAllocated}}(undef, nlev)
    flux_regs = AMReX.JlYAFluxRegisterAllocated[]
    face_B = NTuple{3, AMReX.JlMultiFabAllocated}[]
    face_B_old = NTuple{3, AMReX.JlMultiFabAllocated}[]
    edge_E = NTuple{3, AMReX.JlMultiFabAllocated}[]
    edge_flux_regs = AMReX.JlEdgeFluxRegisterAllocated[]

    for lev in 0:(nlev - 1)
        state_new[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
        state_old[lev + 1] = allocate_cell_mf(grid, lev, nv, ng)
        fluxes[lev + 1] = (
            allocate_face_mf(grid, lev, 1, nfc, ng_flux),
            allocate_face_mf(grid, lev, 2, nfc, ng_flux),
            allocate_face_mf(grid, lev, 3, nfc, ng_flux),
        )
        if use_ct
            push!(
                face_B, (
                    allocate_face_mf(grid, lev, 1, 1, 1),
                    allocate_face_mf(grid, lev, 2, 1, 1),
                    allocate_face_mf(grid, lev, 3, 1, 1),
                ),
            )
            push!(
                face_B_old, (
                    allocate_face_mf(grid, lev, 1, 1, 1),
                    allocate_face_mf(grid, lev, 2, 1, 1),
                    allocate_face_mf(grid, lev, 3, 1, 1),
                ),
            )
            push!(
                edge_E, (
                    allocate_edge_mf(grid, lev, 1, 1, 0),
                    allocate_edge_mf(grid, lev, 2, 1, 0),
                    allocate_edge_mf(grid, lev, 3, 1, 0),
                ),
            )
        end
    end
    for lev in 1:(nlev - 1)
        push!(flux_regs, AMReX.YAFluxRegister(grid.amr, lev, nflux(Eq)))
        if use_ct
            push!(edge_flux_regs, AMReX.EdgeFluxRegister(grid.amr, lev, 1))
        end
    end
    return (state_new, state_old, fluxes, flux_regs, face_B, face_B_old, edge_E, edge_flux_regs)
end

# Reject combinations in which one integrator would silently drop another.
function _check_integrator_options(cfg::SolverConfig, max_level::Int)::Nothing
    if cfg.use_implicit
        cfg.use_semi_implicit && throw(
            ArgumentError("use_implicit and use_semi_implicit are mutually exclusive: the implicit step skips the semi-implicit resistivity solve")
        )
        cfg.use_ct && throw(
            ArgumentError("use_implicit does not support use_ct: the implicit step does not advance the face-centered magnetic field")
        )
    elseif cfg.use_part_implicit
        throw(ArgumentError("use_part_implicit requires use_implicit = true"))
    end
    if cfg.use_ct && cfg.use_semi_implicit
        throw(ArgumentError("use_semi_implicit does not support use_ct: the resistivity solve does not update the face-centered magnetic field"))
    end
    if cfg.use_semi_implicit && cfg.use_subcycling && max_level > 0
        throw(ArgumentError("use_semi_implicit does not support use_subcycling with max_level > 0: subcycled steps skip the resistivity solve"))
    end
    return nothing
end

function FluidSolver(
        grid::FluidGrid, phys::Phys;
        solver_cfg::SolverConfig = SolverConfig(),
        amr_cfg::AmrConfig = AmrConfig(),
        bc_cfg::BCConfig = BCConfig(),
        units::U = NormalizedUnits(),
        vary_bc_fn = nothing,
        ionosphere = nothing,
        exosphere = nothing,
    ) where {Eq <: AbstractEquation, Phys <: AbstractPhysics{Eq}, U <: AbstractUnitSystem}
    lim = make_limiter(solver_cfg.limiter, solver_cfg.n_order)
    flx = make_flux_scheme(solver_cfg.flux)
    nlev = n_levels(grid)
    nv = nvar(Eq)
    ng = grid.config.n_ghost
    req_ng = required_ghosts(lim)
    ng >= req_ng || throw(
        ArgumentError("GridConfig.n_ghost = $ng is smaller than required $req_ng for $(typeof(lim))")
    )
    if solver_cfg.use_ct && !use_b(Eq)
        throw(ArgumentError("Constrained Transport (use_ct=true) requires magnetic field equations"))
    end
    _check_integrator_options(solver_cfg, Int(AMReX.max_level(grid)))

    state_new, state_old, fluxes, flux_regs, face_B, face_B_old, edge_E, edge_flux_regs =
        _allocate_level_hierarchy(grid, Eq, phys, solver_cfg.use_ct)

    return FluidSolver{Eq, Phys}(
        grid, phys, lim, flx, solver_cfg, amr_cfg, bc_cfg, units, vary_bc_fn,
        state_new, state_old, fluxes, flux_regs,
        face_B, face_B_old, edge_E, edge_flux_regs,
        AMReX.JlMultiFabAllocated[], 0.0, ScratchMultiFabPool(),
        0.0, 0.0, 0, zeros(Float64, nlev), zeros(Float64, nlev),
        0, 0.0, zeros(Float64, nv), _TileEntry[], Int[], Float64[],
        ionosphere, exosphere,
        Ref{Any}(nothing),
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
    with_amrex_stream(solver.grid; sync_on_exit = true) do
        for lev in 0:(nlev - 1)
            plo = AMReX.prob_lo(solver.grid, lev)
            dx = AMReX.cell_size(solver.grid, lev)
            mf = solver.state_new[lev + 1]
            if solver.grid.is_gpu
                mf_h = AMReX.pinned_multifab(mf)
                AMReX.each_fab(mf_h) do _, vbx, arr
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
                AMReX.copy_mf_to_device!(mf, mf_h; nghost = 0)
            else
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
            end
            if solver.solver_cfg.use_ct
                init_ct_face_B_from_ic!(solver, lev, ic_fn, plo, dx)
            end
            apply_body_bc!(mf, solver.grid, lev, solver.phys)
            AMReX.copy_from!(solver.state_old[lev + 1], mf, 0, 0, nv, 0)
            solver.time_new[lev + 1] = solver.time
            solver.time_old[lev + 1] = solver.time
        end
        if solver.solver_cfg.use_ct
            finalize_ct_init!(solver)
        end
        if !isempty(solver.state_prev)
            empty!(solver.state_prev)
        end
        solver.dt_prev = 0.0
        average_down!(solver)
        fill_ghost_cells!(solver, solver.time)
        solver.dt = compute_dt(solver)
    end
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
    if solver.vary_bc_fn === nothing
        apply_outer_bc!(
            mf, solver.grid, lev, solver.bc_cfg, solver.phys;
            time = time, vary_fn = nothing,
            use_threading = solver.solver_cfg.use_threading, tile_buf = solver._tile_buf,
        )
    else
        _apply_outer_bc_vary!(
            mf, solver.grid, lev, solver.bc_cfg, solver.phys,
            time, solver.vary_bc_fn, solver.solver_cfg.use_threading, solver._tile_buf,
        )
    end
    _fill_body_cells_level!(solver, mf, lev)
    return nothing
end

function _fill_body_cells_level!(solver::FluidSolver, mf, lev::Int)
    if solver.ionosphere === nothing || !solver.ionosphere.active
        apply_body_bc!(
            mf, solver.grid, lev, solver.phys;
            use_threading = solver.solver_cfg.use_threading, tile_buf = solver._tile_buf,
        )
    else
        _cold_call(_apply_ionosphere_body_bc_hook!, solver, mf, lev)
    end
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

@inline function _load_svec_linear(
        ptr::Ptr{T}, base::Int, stride_c::Int, ::Val{NV},
    )::SVector{NV, T} where {T, NV}
    return SVector{NV, T}(ntuple(n -> unsafe_load(ptr, base + (n - 1) * stride_c), Val(NV)))
end

@inline function _store_svec_linear!(
        ptr::Ptr{T}, base::Int, stride_c::Int, v::SVector{NC, T}, ::Val{NC},
    ) where {T, NC}
    @inbounds for c in 1:NC
        unsafe_store!(ptr, v[c], base + (c - 1) * stride_c)
    end
    return nothing
end

@inline function _load_svec(arr, i::Int, j::Int, k::Int, ::Val{NV}) where {NV}
    T = eltype(arr)
    return SVector{NV, T}(ntuple(n -> @inbounds(arr[i, j, k, n]), Val(NV)))
end

function _compute_fluxes_dir_fab!(
        u_arr::AMReX.Array4View{T}, f_arr::AMReX.Array4View{T},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{Dir}, plo::NTuple{3, T}, dx::NTuple{3, T},
        phys::Phys, lim::Lim, flx::Flx, beta::T,
        ::Val{NV}, ::Val{NFC},
    ) where {T <: AbstractFloat, Dir, Phys, Lim, Flx, NV, NFC}
    use_b0_flag = has_b0(phys)
    nx_u = u_arr.dims[1]; ny_u = u_arr.dims[2]
    stride_cu = nx_u * ny_u * u_arr.dims[3]
    lo1_u, lo2_u, lo3_u = u_arr.lo
    ptr_u = u_arr.ptr

    nx_f = f_arr.dims[1]; ny_f = f_arr.dims[2]
    stride_cf = nx_f * ny_f * f_arr.dims[3]
    lo1_f, lo2_f, lo3_f = f_arr.lo
    ptr_f = f_arr.ptr

    i0 = first(rx)
    nlen = length(rx)
    nlen <= 0 && return nothing

    if Dir == 1
        @inbounds for k in rz, j in ry
            u_row = (i0 - lo1_u) + nx_u * ((j - lo2_u) + ny_u * (k - lo3_u)) + 1
            f_row = (i0 - lo1_f) + nx_f * ((j - lo2_f) + ny_f * (k - lo3_f)) + 1
            yf = plo[2] + (j + 0.5) * dx[2]
            zf = plo[3] + (k + 0.5) * dx[3]
            if Lim === FirstOrderLimiter
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 1, stride_cu, Val(NV)))
                for ii in 0:(nlen - 1)
                    w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + ii, stride_cu, Val(NV)))
                    b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii) * dx[1], yf, zf) : (0.0, 0.0, 0.0)
                    fdata = face_flux(phys, flx, w2, w3, Val(1), b0)
                    _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
                    w2 = w3
                end
            elseif Lim === PpmLimiter
                w0 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 3, stride_cu, Val(NV)))
                w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 2, stride_cu, Val(NV)))
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 1, stride_cu, Val(NV)))
                w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row, stride_cu, Val(NV)))
                w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + 1, stride_cu, Val(NV)))
                d1 = _ppm_mc_slope_vec(w0, w1, w2)
                d2 = _ppm_mc_slope_vec(w1, w2, w3)
                d3 = _ppm_mc_slope_vec(w2, w3, w4)
                _, wL_prev = _ppm_cell_bounds_vec(w1, w2, w3, d1, d2, d3)
                for ii in 0:(nlen - 1)
                    w5 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + ii + 2, stride_cu, Val(NV)))
                    d4 = _ppm_mc_slope_vec(w3, w4, w5)
                    wR, wL_next = _ppm_cell_bounds_vec(w2, w3, w4, d2, d3, d4)
                    b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii) * dx[1], yf, zf) : (0.0, 0.0, 0.0)
                    fdata = face_flux(phys, flx, wL_prev, wR, Val(1), b0)
                    _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
                    w2 = w3
                    w3 = w4
                    w4 = w5
                    d2 = d3
                    d3 = d4
                    wL_prev = wL_next
                end
            elseif Lim === WenoZ5Limiter
                w0 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 3, stride_cu, Val(NV)))
                w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 2, stride_cu, Val(NV)))
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 1, stride_cu, Val(NV)))
                w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row, stride_cu, Val(NV)))
                w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + 1, stride_cu, Val(NV)))
                for ii in 0:(nlen - 1)
                    w5 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + ii + 2, stride_cu, Val(NV)))
                    wL, wR = _reconstruct_vec6(lim, w0, w1, w2, w3, w4, w5, beta)
                    b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii) * dx[1], yf, zf) : (0.0, 0.0, 0.0)
                    fdata = face_flux(phys, flx, wL, wR, Val(1), b0)
                    _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
                    w0 = w1
                    w1 = w2
                    w2 = w3
                    w3 = w4
                    w4 = w5
                end
            elseif Lim <: Union{MinmodLimiter, McLimiter, Mc3Limiter}
                w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 2, stride_cu, Val(NV)))
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 1, stride_cu, Val(NV)))
                w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row, stride_cu, Val(NV)))
                d21 = w2 - w1; ad21 = abs.(d21); s21 = sign_quarter.(d21)
                d32 = w3 - w2; ad32 = abs.(d32); s32 = sign_quarter.(d32)
                for ii in 0:(nlen - 1)
                    w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + ii + 1, stride_cu, Val(NV)))
                    d43 = w4 - w3; ad43 = abs.(d43); s43 = sign_quarter.(d43)
                    wL = _tvd_left_from_diffs(lim, w2, d21, d32, ad21, ad32, s21, s32, beta)
                    wR = _tvd_right_from_diffs(lim, w3, d32, d43, ad32, ad43, s32, s43, beta)
                    b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii) * dx[1], yf, zf) : (0.0, 0.0, 0.0)
                    fdata = face_flux(phys, flx, wL, wR, Val(1), b0)
                    _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
                    w2 = w3; w3 = w4
                    d21 = d32; ad21 = ad32; s21 = s32
                    d32 = d43; ad32 = ad43; s32 = s43
                end
            else
                w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 2, stride_cu, Val(NV)))
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row - 1, stride_cu, Val(NV)))
                w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row, stride_cu, Val(NV)))
                for ii in 0:(nlen - 1)
                    w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, u_row + ii + 1, stride_cu, Val(NV)))
                    wL, wR = _reconstruct_vec(lim, w1, w2, w3, w4, beta)
                    b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii) * dx[1], yf, zf) : (0.0, 0.0, 0.0)
                    fdata = face_flux(phys, flx, wL, wR, Val(1), b0)
                    _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
                    w1 = w2
                    w2 = w3
                    w3 = w4
                end
            end
        end
    else
        stride_step = Dir == 2 ? nx_u : (nx_u * ny_u)
        @inbounds for k in rz, j in ry
            u_row = (i0 - lo1_u) + nx_u * ((j - lo2_u) + ny_u * (k - lo3_u)) + 1
            f_row = (i0 - lo1_f) + nx_f * ((j - lo2_f) + ny_f * (k - lo3_f)) + 1
            yf = plo[2] + (Dir == 2 ? j : j + 0.5) * dx[2]
            zf = plo[3] + (Dir == 3 ? k : k + 0.5) * dx[3]
            for ii in 0:(nlen - 1)
                ub = u_row + ii
                w2 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub - stride_step, stride_cu, Val(NV)))
                w3 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub, stride_cu, Val(NV)))
                if Lim === FirstOrderLimiter
                    wL, wR = w2, w3
                elseif Lim <: Union{WenoZ5Limiter, PpmLimiter}
                    w0 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub - 3 * stride_step, stride_cu, Val(NV)))
                    w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub - 2 * stride_step, stride_cu, Val(NV)))
                    w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub + stride_step, stride_cu, Val(NV)))
                    w5 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub + 2 * stride_step, stride_cu, Val(NV)))
                    wL, wR = _reconstruct_vec6(lim, w0, w1, w2, w3, w4, w5, beta)
                else
                    w1 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub - 2 * stride_step, stride_cu, Val(NV)))
                    w4 = cons_to_prim(phys, _load_svec_linear(ptr_u, ub + stride_step, stride_cu, Val(NV)))
                    wL, wR = _reconstruct_vec(lim, w1, w2, w3, w4, beta)
                end
                z0 = zero(T)
                b0 = use_b0_flag ? eval_b0(phys, plo[1] + (i0 + ii + T(0.5)) * dx[1], yf, zf) : (z0, z0, z0)
                fdata = face_flux(phys, flx, wL, wR, Val(Dir), b0)
                _store_svec_linear!(ptr_f, f_row + ii, stride_cf, fdata, Val(NFC))
            end
        end
    end
    return nothing
end

function _compute_fluxes_dir_fab!(
        u_arr, f_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{Dir}, plo::NTuple{3, T}, dx::NTuple{3, T},
        phys::Phys, lim::Lim, flx::Flx, beta::T,
        ::Val{NV}, ::Val{NFC},
    ) where {T <: AbstractFloat, Dir, Phys, Lim, Flx, NV, NFC}
    di = Dir == 1 ? 1 : 0
    dj = Dir == 2 ? 1 : 0
    dk = Dir == 3 ? 1 : 0
    use_b0_flag = has_b0(phys)
    half = T(0.5)
    z0 = zero(T)

    @inbounds for k in rz, j in ry, i in rx
        u2 = _load_svec(u_arr, i - di, j - dj, k - dk, Val(NV))
        u3 = _load_svec(u_arr, i, j, k, Val(NV))
        w2 = cons_to_prim(phys, u2)
        w3 = cons_to_prim(phys, u3)

        if Lim === FirstOrderLimiter
            wL, wR = w2, w3
        elseif Lim <: Union{WenoZ5Limiter, PpmLimiter}
            w0 = cons_to_prim(phys, _load_svec(u_arr, i - 3 * di, j - 3 * dj, k - 3 * dk, Val(NV)))
            w1 = cons_to_prim(phys, _load_svec(u_arr, i - 2 * di, j - 2 * dj, k - 2 * dk, Val(NV)))
            w4 = cons_to_prim(phys, _load_svec(u_arr, i + di, j + dj, k + dk, Val(NV)))
            w5 = cons_to_prim(phys, _load_svec(u_arr, i + 2 * di, j + 2 * dj, k + 2 * dk, Val(NV)))
            wL, wR = _reconstruct_vec6(lim, w0, w1, w2, w3, w4, w5, beta)
        else
            u1 = _load_svec(u_arr, i - 2 * di, j - 2 * dj, k - 2 * dk, Val(NV))
            u4 = _load_svec(u_arr, i + di, j + dj, k + dk, Val(NV))
            w1 = cons_to_prim(phys, u1)
            w4 = cons_to_prim(phys, u4)
            wL, wR = _reconstruct_vec(lim, w1, w2, w3, w4, beta)
        end

        if use_b0_flag
            xf = plo[1] + (Dir == 1 ? T(i) : i + half) * dx[1]
            yf = plo[2] + (Dir == 2 ? T(j) : j + half) * dx[2]
            zf = plo[3] + (Dir == 3 ? T(k) : k + half) * dx[3]
            b0 = eval_b0(phys, xf, yf, zf)
        else
            b0 = (z0, z0, z0)
        end

        fdata = face_flux(phys, flx, wL, wR, Val(Dir), b0)
        for c in 1:NFC
            f_arr[i, j, k, c] = fdata[c]
        end
    end
    return nothing
end

@inline function _compute_fluxes_dir_fab!(
        u_arr, f_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        dir::Int, plo::NTuple{3, T}, dx::NTuple{3, T},
        phys::Phys, lim::Lim, flx::Flx, beta::T,
        nv::Val{NV}, nfc::Val{NFC},
    ) where {T <: AbstractFloat, Phys, Lim, Flx, NV, NFC}
    if dir == 1
        return _compute_fluxes_dir_fab!(u_arr, f_arr, rx, ry, rz, Val(1), plo, dx, phys, lim, flx, beta, nv, nfc)
    elseif dir == 2
        return _compute_fluxes_dir_fab!(u_arr, f_arr, rx, ry, rz, Val(2), plo, dx, phys, lim, flx, beta, nv, nfc)
    else
        return _compute_fluxes_dir_fab!(u_arr, f_arr, rx, ry, rz, Val(3), plo, dx, phys, lim, flx, beta, nv, nfc)
    end
end

@inline function _compute_fluxes_dir_level!(
        solver::FluidSolver{Eq, Phys}, u_mf, f_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        lim_use::LimUse, flx_use::FlxUse, beta::Float64,
        nv::Val{NV}, nfc::Val{NFC}, ::Val{Dir}, lev::Int,
    ) where {Eq, Phys, LimUse <: AbstractLimiter, FlxUse <: AbstractFluxScheme, NV, NFC, Dir}
    if !solver.grid.active_dirs[Dir]
        AMReX.set_val!(f_mf, 0.0)
        return nothing
    end
    if solver.grid.is_gpu
        return _gpu_compute_fluxes_dir_level!(solver, lev, lim_use, flx_use, Val(Dir))
    end
    _each_fab(f_mf, solver.solver_cfg.use_threading, solver._tile_buf; allow_tiling = true) do mfi, fbx, f_arr
        rx, ry, rz = AMReX.bounds(fbx)
        u_arr = AMReX.array4(u_mf, mfi)
        _compute_fluxes_dir_fab!(
            u_arr, f_arr, rx, ry, rz, Val(Dir), plo, dx,
            solver.phys, lim_use, flx_use, beta, nv, nfc,
        )
    end
    return nothing
end

function _compute_fluxes_level_typed!(
        solver::FluidSolver{Eq, Phys}, lev::Int, lim_use::LimUse, flx_use::FlxUse,
    ) where {Eq, Phys, LimUse <: AbstractLimiter, FlxUse <: AbstractFluxScheme}
    u_mf = solver.state_new[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    nv = Val(nvar(Eq))
    nfc = Val(nface_comp(solver.phys))
    beta = solver.solver_cfg.limiter_beta
    fx_mf, fy_mf, fz_mf = solver.fluxes[lev + 1]
    if solver.solver_cfg.use_ct
        solver.grid.active_dirs[1] && AMReX.set_val!(fx_mf, NaN)
        solver.grid.active_dirs[2] && AMReX.set_val!(fy_mf, NaN)
        solver.grid.active_dirs[3] && AMReX.set_val!(fz_mf, NaN)
    end

    _compute_fluxes_dir_level!(solver, u_mf, fx_mf, plo, dx, lim_use, flx_use, beta, nv, nfc, Val(1), lev)
    _compute_fluxes_dir_level!(solver, u_mf, fy_mf, plo, dx, lim_use, flx_use, beta, nv, nfc, Val(2), lev)
    _compute_fluxes_dir_level!(solver, u_mf, fz_mf, plo, dx, lim_use, flx_use, beta, nv, nfc, Val(3), lev)
    if Eq <: AbstractSingleFluidMhd &&
            (phys_uses_nonideal(solver.phys, solver.solver_cfg.use_semi_implicit))
        add_hall_resistive_fluxes_level!(solver, lev)
    end
    return nothing
end

@inline function _dispatch_flux_scheme!(
        solver::FluidSolver{Eq, Phys}, lev::Int, lim_use::LimUse, flx::AbstractFluxScheme,
    ) where {Eq, Phys, LimUse <: AbstractLimiter}
    if flx isa RusanovFlux
        return _compute_fluxes_level_typed!(solver, lev, lim_use, flx)
    elseif flx isa LindeFlux
        return _compute_fluxes_level_typed!(solver, lev, lim_use, flx)
    elseif flx isa SokolovFlux
        return _compute_fluxes_level_typed!(solver, lev, lim_use, flx)
    elseif flx isa HlldFlux
        return _compute_fluxes_level_typed!(solver, lev, lim_use, flx)
    end
    return _compute_fluxes_level_typed!(solver, lev, lim_use, flx)
end

@inline function _dispatch_limiter_and_flux!(
        solver::FluidSolver{Eq, Phys}, lev::Int, lim::AbstractLimiter, flx::AbstractFluxScheme,
    ) where {Eq, Phys}
    if lim isa FirstOrderLimiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa MinmodLimiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa McLimiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa Mc3Limiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa Weno3Limiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa WenoZ5Limiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    elseif lim isa PpmLimiter
        return _dispatch_flux_scheme!(solver, lev, lim, flx)
    end
    return _dispatch_flux_scheme!(solver, lev, lim, flx)
end

function compute_fluxes_level!(solver::FluidSolver{Eq, Phys}, lev::Int; force_first_order::Bool = false) where {Eq, Phys}
    if force_first_order
        return _dispatch_flux_scheme!(solver, lev, FirstOrderLimiter(), solver.flux_scheme)
    end
    return _dispatch_limiter_and_flux!(solver, lev, solver.limiter, solver.flux_scheme)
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

@inline function _update_cells_fab_impl!(
        u0_arr, u_arr, cs_arr,
        fx_arr, fy_arr, fz_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        ax1::Bool, ax2::Bool, ax3::Bool,
        dt::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, ::Val{NV}, ::Val{NF}, ::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {Eq, Phys <: AbstractPhysics{Eq}, NV, NF, NFC}
    ix = ax1 ? inv_dx[1] : 0.0
    iy = ax2 ? inv_dx[2] : 0.0
    iz = ax3 ? inv_dx[3] : 0.0
    inv_dx_eff = (ix, iy, iz)
    icm = icmax(phys)
    n_bad = 0
    z_face = zero(SVector{NFC, Float64})
    use_aux = needs_face_aux(phys)
    decay = _stage_decay_factors(phys, dt, stage)

    @inbounds for k in rz, j in ry, i in rx
        s = cs_arr[i, j, k, 1]
        if !Bit.is_true_leaf(s)
            if !body_fix_b && Bit.is_leaf(s)
                iblo, ibhi = _body_b_bounds(Eq)
                if iblo <= ibhi
                    add_old = add_to_old_state(stage)
                    c1 = (!add_old && stage.i_stage > 1) ? rk_old_weight(Float64, stage) : 0.0
                    c2 = 1.0 - c1
                    for n in iblo:ibhi
                        rn = 0.0
                        ax1 && (rn -= (fx_arr[i + 1, j, k, n] - fx_arr[i, j, k, n]) * ix)
                        ax2 && (rn -= (fy_arr[i, j + 1, k, n] - fy_arr[i, j, k, n]) * iy)
                        ax3 && (rn -= (fz_arr[i, j, k + 1, n] - fz_arr[i, j, k, n]) * iz)
                        base_n = add_old ? u0_arr[i, j, k, n] : u_arr[i, j, k, n]
                        bn = base_n + dt * rn
                        if !add_old && stage.i_stage > 1
                            bn = c1 * u0_arr[i, j, k, n] + c2 * bn
                        end
                        u_arr[i, j, k, n] = bn
                    end
                end
            end
            continue
        end
        if use_active_mask && !(Bit.is_kinetic_active(s) || Bit.is_kinetic_buffer(s))
            continue
        end

        u0 = _load_svec(u0_arr, i, j, k, Val(NV))
        uc = _load_svec(u_arr, i, j, k, Val(NV))

        if use_aux
            fx_lo = ax1 ? _load_svec(fx_arr, i, j, k, Val(NFC)) : z_face
            fx_hi = ax1 ? _load_svec(fx_arr, i + 1, j, k, Val(NFC)) : z_face
            fy_lo = ax2 ? _load_svec(fy_arr, i, j, k, Val(NFC)) : z_face
            fy_hi = ax2 ? _load_svec(fy_arr, i, j + 1, k, Val(NFC)) : z_face
            fz_lo = ax3 ? _load_svec(fz_arr, i, j, k, Val(NFC)) : z_face
            fz_hi = ax3 ? _load_svec(fz_arr, i, j, k + 1, Val(NFC)) : z_face

            R = SVector{NF, Float64}(
                ntuple(
                    n -> -(fx_hi[n] - fx_lo[n]) * ix - (fy_hi[n] - fy_lo[n]) * iy - (fz_hi[n] - fz_lo[n]) * iz,
                    Val(NF),
                )
            )
            dt_cell = dt
            if !stage.is_time_accurate
                inv_dt_loc = 0.0
                ax1 && (inv_dt_loc += max(fx_lo[icm], fx_hi[icm]) * ix)
                ax2 && (inv_dt_loc += max(fy_lo[icm], fy_hi[icm]) * iy)
                ax3 && (inv_dt_loc += max(fz_lo[icm], fz_hi[icm]) * iz)
                dt_cell = inv_dt_loc > 0.0 ? (cfl / inv_dt_loc) : dt
                if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                    dt_cell *= 0.5
                end
            end
            xyz = cell_center(plo, dx, i, j, k)
            u_new, is_bad = if decay === nothing
                update_cell(
                    phys, u0, uc, R,
                    (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi),
                    inv_dx_eff, xyz, dt_cell, stage,
                )
            else
                update_cell(
                    phys, u0, uc, R,
                    (fx_lo, fy_lo, fz_lo), (fx_hi, fy_hi, fz_hi),
                    inv_dx_eff, xyz, dt_cell, stage, decay,
                )
            end
        else
            nx_fx = fx_arr.dims[1]; ny_fx = fx_arr.dims[2]; sc_fx = nx_fx * ny_fx * fx_arr.dims[3]
            bx0 = (i - fx_arr.lo[1]) + nx_fx * ((j - fx_arr.lo[2]) + ny_fx * (k - fx_arr.lo[3])) + 1
            pf_x = fx_arr.ptr
            nx_fy = fy_arr.dims[1]; ny_fy = fy_arr.dims[2]; sc_fy = nx_fy * ny_fy * fy_arr.dims[3]
            by0 = (i - fy_arr.lo[1]) + nx_fy * ((j - fy_arr.lo[2]) + ny_fy * (k - fy_arr.lo[3])) + 1
            pf_y = fy_arr.ptr
            nx_fz = fz_arr.dims[1]; ny_fz = fz_arr.dims[2]; sc_fz = nx_fz * ny_fz * fz_arr.dims[3]
            bz0 = (i - fz_arr.lo[1]) + nx_fz * ((j - fz_arr.lo[2]) + ny_fz * (k - fz_arr.lo[3])) + 1
            pf_z = fz_arr.ptr
            stride_z = nx_fz * ny_fz
            R = SVector{NF, Float64}(
                ntuple(
                    n -> -(ax1 ? (unsafe_load(pf_x, bx0 + (n - 1) * sc_fx + 1) - unsafe_load(pf_x, bx0 + (n - 1) * sc_fx)) * ix : 0.0) -
                        (ax2 ? (unsafe_load(pf_y, by0 + (n - 1) * sc_fy + nx_fy) - unsafe_load(pf_y, by0 + (n - 1) * sc_fy)) * iy : 0.0) -
                        (ax3 ? (unsafe_load(pf_z, bz0 + (n - 1) * sc_fz + stride_z) - unsafe_load(pf_z, bz0 + (n - 1) * sc_fz)) * iz : 0.0),
                    Val(NF),
                ),
            )
            dt_cell = dt
            if !stage.is_time_accurate
                inv_dt_loc = 0.0
                if ax1
                    b_x = bx0 + (icm - 1) * sc_fx
                    inv_dt_loc += max(unsafe_load(pf_x, b_x), unsafe_load(pf_x, b_x + 1)) * ix
                end
                if ax2
                    b_y = by0 + (icm - 1) * sc_fy
                    inv_dt_loc += max(unsafe_load(pf_y, b_y), unsafe_load(pf_y, b_y + nx_fy)) * iy
                end
                if ax3
                    b_z = bz0 + (icm - 1) * sc_fz
                    inv_dt_loc += max(unsafe_load(pf_z, b_z), unsafe_load(pf_z, b_z + stride_z)) * iz
                end
                dt_cell = inv_dt_loc > 0.0 ? (cfl / inv_dt_loc) : dt
                if stage.is_half_step && stage.n_stage == 2 && stage.i_stage == 1
                    dt_cell *= 0.5
                end
            end
            xyz = cell_center(plo, dx, i, j, k)
            z3 = (z_face, z_face, z_face)
            u_new, is_bad = if decay === nothing
                update_cell(phys, u0, uc, R, z3, z3, inv_dx_eff, xyz, dt_cell, stage)
            else
                update_cell(phys, u0, uc, R, z3, z3, inv_dx_eff, xyz, dt_cell, stage, decay)
            end
        end
        if is_bad
            n_bad += 1
        end
        for n in 1:NV
            u_arr[i, j, k, n] = u_new[n]
        end
    end
    return n_bad
end

function _update_cells_fab!(
        u0_arr, u_arr, cs_arr,
        fx_arr, fy_arr, fz_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        ::Val{ActiveDirs},
        dt::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, nv::Val{NV}, nf::Val{NF}, nfc::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {ActiveDirs, Eq, Phys <: AbstractPhysics{Eq}, NV, NF, NFC}
    ax1, ax2, ax3 = ActiveDirs
    return _update_cells_fab_impl!(
        u0_arr, u_arr, cs_arr, fx_arr, fy_arr, fz_arr,
        rx, ry, rz, plo, dx, inv_dx, ax1, ax2, ax3,
        dt, cfl, stage, phys, nv, nf, nfc, body_fix_b, use_active_mask,
    )
end

@inline function _update_cells_fab!(
        u0_arr, u_arr, cs_arr,
        fx_arr, fy_arr, fz_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active_dirs::NTuple{3, Bool},
        dt::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, nv::Val{NV}, nf::Val{NF}, nfc::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {Phys, NV, NF, NFC}
    return _update_cells_fab_impl!(
        u0_arr, u_arr, cs_arr, fx_arr, fy_arr, fz_arr,
        rx, ry, rz, plo, dx, inv_dx,
        active_dirs[1], active_dirs[2], active_dirs[3],
        dt, cfl, stage, phys, nv, nf, nfc, body_fix_b, use_active_mask,
    )
end

function _update_cells_level_serial!(
        solver::FluidSolver, u0_mf, u_mf, cs_mf, fx_mf, fy_mf, fz_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        ::Val{ActiveDirs}, dt_stage::Float64, cfl::Float64, stage::StageInfo,
        nv::Val{NV}, nf::Val{NF}, nfc::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {ActiveDirs, NV, NF, NFC}
    solver._n_bad_acc = 0
    phys = solver.phys
    AMReX.each_fab(u_mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        solver._n_bad_acc += _update_cells_fab!(
            AMReX.array4(u0_mf, mfi),
            u_arr,
            AMReX.iarray4(cs_mf, mfi),
            AMReX.array4(fx_mf, mfi),
            AMReX.array4(fy_mf, mfi),
            AMReX.array4(fz_mf, mfi),
            rx, ry, rz, plo, dx, inv_dx, Val(ActiveDirs),
            dt_stage, cfl, stage,
            phys, nv, nf, nfc, body_fix_b, use_active_mask,
        )
    end
    return solver._n_bad_acc
end

@noinline function _update_cells_run_threaded!(
        tbuf::Vector{_TileEntry}, nbuf::Vector{Int}, ntiles::Int,
        u0_mf, cs_mf, fx_mf, fy_mf, fz_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        ::Val{ActiveDirs}, dt_stage::Float64, cfl::Float64, stage::StageInfo,
        phys::Phys, nv::Val{NV}, nf::Val{NF}, nfc::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {ActiveDirs, Phys, NV, NF, NFC}
    length(nbuf) < ntiles && resize!(nbuf, ntiles)
    Threads.@threads :static for idx in 1:ntiles
        entry = @inbounds tbuf[idx]
        th = entry[1]
        rx, ry, rz = AMReX.bounds(th.vbx)
        @inbounds nbuf[idx] = _update_cells_fab!(
            AMReX.array4(u0_mf, th),
            entry[2],
            AMReX.iarray4(cs_mf, th),
            AMReX.array4(fx_mf, th),
            AMReX.array4(fy_mf, th),
            AMReX.array4(fz_mf, th),
            rx, ry, rz, plo, dx, inv_dx, Val(ActiveDirs),
            dt_stage, cfl, stage,
            phys, nv, nf, nfc, body_fix_b, use_active_mask,
        )
    end
    total_bad = 0
    @inbounds for idx in 1:ntiles
        total_bad += nbuf[idx]
    end
    return total_bad
end

@noinline function _update_cells_level_threaded!(
        solver::FluidSolver, u0_mf, u_mf, cs_mf, fx_mf, fy_mf, fz_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        ::Val{ActiveDirs}, dt_stage::Float64, cfl::Float64, stage::StageInfo,
        nv::Val{NV}, nf::Val{NF}, nfc::Val{NFC},
        body_fix_b::Bool = true,
        use_active_mask::Bool = false,
    )::Int where {ActiveDirs, NV, NF, NFC}
    nloc = Int(AMReX.local_size(u_mf))
    nloc == 0 && return 0
    do_tile = nloc < Threads.nthreads()
    tbuf = _collect_tiles!(solver._tile_buf, u_mf, do_tile)
    ntiles = length(tbuf)
    ntiles == 0 && return 0
    if ntiles == 1
        e1 = @inbounds tbuf[1]
        th1 = e1[1]
        rx1, ry1, rz1 = AMReX.bounds(th1.vbx)
        return _update_cells_fab!(
            AMReX.array4(u0_mf, th1), e1[2], AMReX.iarray4(cs_mf, th1),
            AMReX.array4(fx_mf, th1), AMReX.array4(fy_mf, th1), AMReX.array4(fz_mf, th1),
            rx1, ry1, rz1, plo, dx, inv_dx, Val(ActiveDirs),
            dt_stage, cfl, stage, solver.phys, nv, nf, nfc, body_fix_b, use_active_mask,
        )
    end
    return _update_cells_run_threaded!(
        tbuf, solver._nbad_buf, ntiles,
        u0_mf, cs_mf, fx_mf, fy_mf, fz_mf,
        plo, dx, inv_dx, Val(ActiveDirs), dt_stage, cfl, stage,
        solver.phys, nv, nf, nfc, body_fix_b, use_active_mask,
    )
end

function _update_cells_level_typed!(
        solver::FluidSolver{Eq}, lev::Int, dt_stage::Float64, stage::StageInfo, ::Val{ActiveDirs},
    )::Int where {Eq, ActiveDirs}
    if solver.grid.is_gpu
        return _gpu_update_cells_level!(solver, lev, dt_stage, stage, Val(ActiveDirs))
    end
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
    cfl = solver.solver_cfg.cfl
    fix_b = solver.grid.config.body_fix_b
    use_active_mask = solver.solver_cfg.use_active_cell_mask

    if !solver.solver_cfg.use_threading || Threads.nthreads() <= 1
        return _update_cells_level_serial!(
            solver, u0_mf, u_mf, cs_mf, fx_mf, fy_mf, fz_mf,
            plo, dx, inv_dx, Val(ActiveDirs), dt_stage, cfl, stage, nv, nf, nfc, fix_b, use_active_mask,
        )
    end
    return _update_cells_level_threaded!(
        solver, u0_mf, u_mf, cs_mf, fx_mf, fy_mf, fz_mf,
        plo, dx, inv_dx, Val(ActiveDirs), dt_stage, cfl, stage, nv, nf, nfc, fix_b, use_active_mask,
    )
end

@noinline function _update_cells_level_general!(
        solver::FluidSolver{Eq}, lev::Int, dt_stage::Float64, stage::StageInfo, ad::NTuple{3, Bool},
    )::Int where {Eq}
    if solver.grid.is_gpu
        return _gpu_update_cells_level!(solver, lev, dt_stage, stage, Val(ad))
    end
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
    cfl = solver.solver_cfg.cfl
    fix_b = solver.grid.config.body_fix_b
    use_active_mask = solver.solver_cfg.use_active_cell_mask
    phys = solver.phys
    solver._n_bad_acc = 0
    AMReX.each_fab(u_mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        solver._n_bad_acc += _update_cells_fab_impl!(
            AMReX.array4(u0_mf, mfi),
            u_arr,
            AMReX.iarray4(cs_mf, mfi),
            AMReX.array4(fx_mf, mfi),
            AMReX.array4(fy_mf, mfi),
            AMReX.array4(fz_mf, mfi),
            rx, ry, rz, plo, dx, inv_dx, ad[1], ad[2], ad[3],
            dt_stage, cfl, stage,
            phys, nv, nf, nfc, fix_b, use_active_mask,
        )
    end
    return solver._n_bad_acc
end

function update_cells_level!(solver::FluidSolver, lev::Int, dt_stage::Float64, stage::StageInfo)::Int
    ad = solver.grid.active_dirs
    if ad == (true, true, true)
        return _update_cells_level_typed!(solver, lev, dt_stage, stage, Val((true, true, true)))
    elseif ad == (true, true, false)
        return _update_cells_level_typed!(solver, lev, dt_stage, stage, Val((true, true, false)))
    elseif ad == (true, false, false)
        return _update_cells_level_typed!(solver, lev, dt_stage, stage, Val((true, false, false)))
    end
    return _update_cells_level_general!(solver, lev, dt_stage, stage, ad)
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

function _after_step_level!(solver::FluidSolver{Eq}, lev::Int, dt::Float64, ::Val{NV}) where {Eq, NV}
    if solver.grid.is_gpu
        return _gpu_after_step_level!(solver, lev, dt, Val(NV))
    end
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]
    phys = solver.phys
    use_b0_flag = has_b0(phys)
    decay = _after_step_decay(phys, dt)
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    _each_fab(u_mf, solver.solver_cfg.use_threading, solver._tile_buf; allow_tiling = true) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        @inbounds for k in rz, j in ry, i in rx
            Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
            uc = _load_svec(u_arr, i, j, k, Val(NV))
            un = if use_b0_flag
                b0 = eval_b0(phys, cell_center(plo, dx, i, j, k)...)
                _after_step_cell_with_decay(phys, uc, dt, b0, decay)
            else
                _after_step_cell_with_decay(phys, uc, dt, decay)
            end
            for n in 1:NV
                u_arr[i, j, k, n] = un[n]
            end
        end
    end
    return nothing
end

function after_step!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    has_after = has_after_step(solver.phys)
    has_exo = solver.exosphere !== nothing
    (has_after || has_exo) || return nothing
    if has_after
        nv = Val(nvar(Eq))
        for lev in 0:(n_levels(solver.grid) - 1)
            _after_step_level!(solver, lev, dt, nv)
        end
    end
    if has_exo
        _cold_call(_apply_exosphere_hook!, solver, dt)
    end
    return nothing
end

# ==============================================================================
# 6. CFL Time Step Reduction & Full Explicit Advance
# ==============================================================================

function _level_dt_fab(
        u_arr, cs_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, phys::Phys, nv::Val{NV},
        use_active_mask::Bool = false,
    )::Float64 where {Phys, NV}
    local_max = 0.0
    @inbounds for k in rz, j in ry, i in rx
        s = cs_arr[i, j, k, 1]
        Bit.is_true_leaf(s) || continue
        if use_active_mask && !(Bit.is_kinetic_active(s) || Bit.is_kinetic_buffer(s))
            continue
        end
        uc = _load_svec(u_arr, i, j, k, nv)
        rate = _cell_wave_rate(phys, uc, plo, dx, inv_dx, active, i, j, k)
        rate > local_max && (local_max = rate)
    end
    return local_max
end

function _level_dt_serial(
        solver::FluidSolver, u_mf, cs_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, phys::Phys, nv::Val{NV},
        use_active_mask::Bool = false,
    )::Float64 where {Phys, NV}
    solver._max_rate_acc = 0.0
    AMReX.each_fab(u_mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        local_max = _level_dt_fab(u_arr, cs_arr, rx, ry, rz, plo, dx, inv_dx, active, phys, nv, use_active_mask)
        local_max > solver._max_rate_acc && (solver._max_rate_acc = local_max)
    end
    return solver._max_rate_acc
end

@noinline function _level_dt_run_threaded(
        tbuf::Vector{_TileEntry}, rbuf::Vector{Float64}, ntiles::Int,
        cs_mf, plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, phys::Phys, nv::Val{NV},
        use_active_mask::Bool = false,
    )::Float64 where {Phys, NV}
    length(rbuf) < ntiles && resize!(rbuf, ntiles)
    Threads.@threads :static for idx in 1:ntiles
        entry = @inbounds tbuf[idx]
        th = entry[1]
        rx, ry, rz = AMReX.bounds(th.vbx)
        @inbounds rbuf[idx] = _level_dt_fab(
            entry[2], AMReX.iarray4(cs_mf, th),
            rx, ry, rz, plo, dx, inv_dx, active, phys, nv, use_active_mask,
        )
    end
    m = 0.0
    @inbounds for idx in 1:ntiles
        r = rbuf[idx]
        r > m && (m = r)
    end
    return m
end

@noinline function _level_dt_threaded(
        solver::FluidSolver, u_mf, cs_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, phys::Phys, nv::Val{NV},
        use_active_mask::Bool = false,
    )::Float64 where {Phys, NV}
    nloc = Int(AMReX.local_size(u_mf))
    nloc == 0 && return 0.0
    do_tile = nloc < Threads.nthreads()
    tbuf = _collect_tiles!(solver._tile_buf, u_mf, do_tile)
    ntiles = length(tbuf)
    ntiles == 0 && return 0.0
    if ntiles == 1
        e1 = @inbounds tbuf[1]
        th1 = e1[1]
        rx1, ry1, rz1 = AMReX.bounds(th1.vbx)
        return _level_dt_fab(e1[2], AMReX.iarray4(cs_mf, th1), rx1, ry1, rz1, plo, dx, inv_dx, active, phys, nv, use_active_mask)
    end
    return _level_dt_run_threaded(tbuf, solver._rate_buf, ntiles, cs_mf, plo, dx, inv_dx, active, phys, nv, use_active_mask)
end

function compute_level_dt(solver::FluidSolver{Eq}, lev::Int)::Float64 where {Eq}
    if solver.grid.is_gpu
        return _gpu_compute_level_dt(solver, lev)
    end
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
    active = solver.grid.active_dirs
    nv = Val(nvar(Eq))
    phys = solver.phys
    use_active_mask = solver.solver_cfg.use_active_cell_mask

    max_local = if !solver.solver_cfg.use_threading || Threads.nthreads() <= 1
        _level_dt_serial(solver, u_mf, cs_mf, plo, dx, inv_dx, active, phys, nv, use_active_mask)
    else
        _level_dt_threaded(solver, u_mf, cs_mf, plo, dx, inv_dx, active, phys, nv, use_active_mask)
    end
    max_rate = AMReX.parallel_reduce_max_real(max_local)
    return max_rate > 0.0 ? (solver.solver_cfg.cfl / max_rate) : 1.0e30
end

@inline function _cell_wave_rate(
        phys::ScalarPhysics{T}, ::SVector{1, T},
        ::NTuple{3, T}, ::NTuple{3, T},
        inv_dx::NTuple{3, T}, active::NTuple{3, Bool},
        ::Int, ::Int, ::Int,
    )::T where {T <: AbstractFloat}
    rate = zero(T)
    active[1] && (rate += abs(phys.velocity[1]) * inv_dx[1])
    active[2] && (rate += abs(phys.velocity[2]) * inv_dx[2])
    active[3] && (rate += abs(phys.velocity[3]) * inv_dx[3])
    return rate
end

@inline function _cell_wave_rate(
        phys::MhdPhysics{Eq, NV, UseB0, BF, RM, T}, uc::SVector{NV, T},
        plo::NTuple{3, T}, dx::NTuple{3, T},
        inv_dx::NTuple{3, T}, active::NTuple{3, Bool},
        i::Int, j::Int, k::Int,
    )::T where {Eq, NV, UseB0, BF, RM, T <: AbstractFloat}
    w = cons_to_prim(phys, uc)
    z0 = zero(T)
    b0 = has_b0(phys) ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (z0, z0, z0)
    bmag_hall = z0
    tiny = T === Float64 ? 1.0e-30 : T(1.0e-20)
    if phys.use_hall
        fbx = w[iBx(Eq)] + b0[1]; fby = w[iBy(Eq)] + b0[2]; fbz = w[iBz(Eq)] + b0[3]
        bmag_hall = phys.hall_factor * sqrt(fbx * fbx + fby * fby + fbz * fbz) / max(tiny, w[iRho(Eq)])
    end
    pi_t = T(π)
    rate = z0
    if active[1]
        c = abs(w[iRhoUx(Eq)]) + fast_speed(phys, w, 1, b0) + bmag_hall * (pi_t * inv_dx[1])
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[1]
    end
    if active[2]
        c = abs(w[iRhoUy(Eq)]) + fast_speed(phys, w, 2, b0) + bmag_hall * (pi_t * inv_dx[2])
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[2]
    end
    if active[3]
        c = abs(w[iRhoUz(Eq)]) + fast_speed(phys, w, 3, b0) + bmag_hall * (pi_t * inv_dx[3])
        use_hyp(Eq) && phys.use_hyp && (c = max(c, phys.speed_hyp))
        rate += c * inv_dx[3]
    end
    return rate
end

@noinline function _max_resistivity_level(solver::FluidSolver{Eq}, lev::Int, rmodel)::Float64 where {Eq}
    rmodel isa UniformResistivity && return rmodel.eta0
    if solver.grid.is_gpu
        return _gpu_max_resistivity_level(solver, lev, rmodel)
    end
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]
    irho = iRho(Eq)
    ip = iP(Eq)
    max_e = Ref(0.0)
    AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        e_l = 0.0
        @inbounds for k in rz, j in ry, i in rx
            Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
            ee = max_resistivity_estimate(rmodel, u_arr[i, j, k, irho], u_arr[i, j, k, ip])
            ee > e_l && (e_l = ee)
        end
        e_l > max_e[] && (max_e[] = e_l)
    end
    return AMReX.parallel_reduce_max_real(max_e[])
end

function compute_dt(solver::FluidSolver{Eq})::Float64 where {Eq}
    @timeit solver.timer "compute_dt" begin
        return with_amrex_stream(solver.grid; sync_on_exit = false) do
            dt_min = 1.0e30
            check_res_cfl = (Eq <: AbstractSingleFluidMhd) && !solver.solver_cfg.use_semi_implicit &&
                has_resistivity(solver.phys.resistivity_model)
            active = solver.grid.active_dirs
            for lev in 0:(n_levels(solver.grid) - 1)
                dt_l = compute_level_dt(solver, lev)
                if check_res_cfl
                    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
                    inv_dx2_sum = (active[1] ? inv_dx[1]^2 : 0.0) + (active[2] ? inv_dx[2]^2 : 0.0) + (active[3] ? inv_dx[3]^2 : 0.0)
                    eta_max_l = _max_resistivity_level(solver, lev, solver.phys.resistivity_model)
                    if eta_max_l > 0.0 && inv_dx2_sum > 0.0
                        dt_res = 0.5 * solver.solver_cfg.cfl / (eta_max_l * inv_dx2_sum)
                        dt_res < dt_l && (dt_l = dt_res)
                    end
                end
                dt_l < dt_min && (dt_min = dt_l)
            end
            return dt_min
        end
    end
end

"""
    advance!(solver::FluidSolver, dt::Float64)

Advance all AMR levels by `dt` using either synchronized global time stepping (Half-Step or
SSP-RK2/3) or Berger-Oliger level subcycling (`solver_cfg.use_subcycling == true`).
"""
function advance!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    @timeit solver.timer "advance!" begin
        with_amrex_stream(solver.grid; sync_on_exit = false) do
            if solver.ionosphere !== nothing
                _cold_call(_update_ionosphere_hook!, solver)
            end

            if solver.solver_cfg.use_implicit
                _cold_call(advance_implicit!, solver, dt)
                return nothing
            end

            if solver.solver_cfg.use_subcycling && n_levels(solver.grid) > 1
                _cold_call(advance_subcycled!, solver, 0, solver.time, dt)
                after_step!(solver, dt)
                if solver.solver_cfg.is_time_accurate
                    solver.time += dt
                end
                solver.step += 1
                return nothing
            end

            nlev = n_levels(solver.grid)
            nv = nvar(Eq)
            use_ct = solver.solver_cfg.use_ct
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
                solver.time_old[lev + 1] = solver.time
            end
            use_ct && _cold_call(_ct_save_old_hook!, solver, nlev)

            n_stage = solver.solver_cfg.n_stage
            is_half = solver.solver_cfg.is_half_step
            is_ta = solver.solver_cfg.is_time_accurate

            for i_stage in 1:n_stage
                stage = StageInfo(i_stage, n_stage, is_half, is_ta)
                t_stage, dt_stage = _stage_time_and_dt(solver.time, dt, stage)

                fill_ghost_cells!(solver, t_stage)
                compute_fluxes!(solver)
                use_ct && _cold_call(_ct_pre_update_hook!, solver, nlev)
                replace_coarse_fluxes!(solver)
                update_cells!(solver, dt_stage, stage)
                average_down!(solver)
                use_ct && _cold_call(_ct_post_update_hook!, solver, nlev, dt_stage, stage)
            end

            after_step!(solver, dt)
            if solver.solver_cfg.use_semi_implicit && Eq <: AbstractSingleFluidMhd
                _cold_call(advance_semi_implicit_resistivity!, solver, dt)
            end
            if is_ta
                solver.time += dt
            end
            for lev in 0:(nlev - 1)
                solver.time_new[lev + 1] = solver.time
            end
            solver.step += 1
        end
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
        _cold_call(regrid!, solver, solver.time)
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
