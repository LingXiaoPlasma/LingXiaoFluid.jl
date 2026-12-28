# Outer boundary conditions, body boundary enforcement, and Constrained Transport (CT) GPU kernels

@inline _physics_eq(::LF.AbstractPhysics{Eq}) where {Eq} = Eq

@inline _apply_b0_float_cell!(
    ::Val{false}, arr, phys, ::Type{Eq}, i::Int, j::Int, k::Int,
    ii::Int, jj::Int, kk::Int, plo::NTuple{3, FT}, dx::NTuple{3, FT},
) where {Eq, FT <: AbstractFloat} = nothing

@inline function _apply_b0_float_cell!(
        ::Val{true}, arr, phys, ::Type{Eq}, i::Int, j::Int, k::Int,
        ii::Int, jj::Int, kk::Int, plo::NTuple{3, FT}, dx::NTuple{3, FT},
    ) where {Eq, FT <: AbstractFloat}
    ibx = LF.iBx(Eq)
    iby = LF.iBy(Eq)
    ibz = LF.iBz(Eq)
    b0_edge = LF.eval_b0(phys, LF.cell_center(plo, dx, ii, jj, kk)...)
    b0_ghost = LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
    @inbounds begin
        arr[i, j, k, ibx] += b0_edge[1] - b0_ghost[1]
        arr[i, j, k, iby] += b0_edge[2] - b0_ghost[2]
        arr[i, j, k, ibz] += b0_edge[3] - b0_ghost[3]
    end
    return nothing
end

@kernel function _outer_bc_dir_kernel!(
        mf_entries,
        @Const(max_fnz::Int),
        @Const(dlo_d::Int),
        @Const(dhi_d::Int),
        @Const(bct_lo::LF.OuterBCType),
        @Const(bct_hi::LF.OuterBCType),
        @Const(plo::NTuple{3, FT}),
        @Const(dx::NTuple{3, FT}),
        @Const(time::FT),
        @Const(fixed_u::SVector{NV, FT}),
        @Const(vary_fixed_u::SVector{NV, FT}),
        @Const(use_vary_fixed::Bool),
        @Const(signs::SVector{NV, FT}),
        vary_fn,
        @Const(phys::Phys),
        ::Val{UseB0},
        ::Val{Dir},
        ::Val{NV},
    ) where {FT <: AbstractFloat, Phys, UseB0, Dir, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_fnz + 1
    tz = (zf - 1) % max_fnz + 1

    arr = @inbounds mf_entries[fab_idx].arr
    fnx, fny, fnz, _ = size(arr)
    if tx <= fnx && ty <= fny && tz <= fnz
        lo1, lo2, lo3 = Int(arr.lo[1]), Int(arr.lo[2]), Int(arr.lo[3])
        i = lo1 + tx - 1
        j = lo2 + ty - 1
        k = lo3 + tz - 1

        coord = Dir == 1 ? i : (Dir == 2 ? j : k)
        is_lo = coord < dlo_d
        is_hi = coord > dhi_d
        if is_lo || is_hi
            bct = is_lo ? bct_lo : bct_hi
            if bct != LF.BC_PERIODIC
                edge = is_lo ? dlo_d : dhi_d
                if bct == LF.BC_FIXED || bct == LF.BC_INFLOW
                    @inbounds for n in 1:NV
                        arr[i, j, k, n] = fixed_u[n]
                    end
                elseif bct == LF.BC_VARY && use_vary_fixed
                    @inbounds for n in 1:NV
                        arr[i, j, k, n] = vary_fixed_u[n]
                    end
                elseif bct == LF.BC_VARY && vary_fn !== nothing
                    xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                    u_val = vary_fn(xc, yc, zc, time)
                    @inbounds for n in 1:NV
                        arr[i, j, k, n] = u_val[n]
                    end
                elseif bct == LF.BC_REFLECT
                    hi1 = lo1 + fnx - 1
                    hi2 = lo2 + fny - 1
                    hi3 = lo3 + fnz - 1
                    offset = is_lo ? (2 * edge - 1) : (2 * edge + 1)
                    mi = Dir == 1 ? clamp(offset - i, lo1, hi1) : i
                    mj = Dir == 2 ? clamp(offset - j, lo2, hi2) : j
                    mk = Dir == 3 ? clamp(offset - k, lo3, hi3) : k
                    @inbounds for n in 1:NV
                        arr[i, j, k, n] = signs[n] * arr[mi, mj, mk, n]
                    end
                else
                    ii = Dir == 1 ? edge : i
                    jj = Dir == 2 ? edge : j
                    kk = Dir == 3 ? edge : k
                    @inbounds for n in 1:NV
                        arr[i, j, k, n] = arr[ii, jj, kk, n]
                    end
                    Eq = _physics_eq(phys)
                    _apply_b0_float_cell!(Val(UseB0), arr, phys, Eq, i, j, k, ii, jj, kk, plo, dx)
                end
            end
        end
    end
end

function _has_host_vary_bc(grid::LF.FluidGrid, bc::LF.BCConfig, vary_fn)::Bool
    vary_fn === nothing && return false
    vary_fn isa LF.SolarWindTable && return false
    isbitstype(typeof(vary_fn)) && return false
    is_per = grid.config.is_periodic
    if !is_per[1] && (bc.xlo == LF.BC_VARY || bc.xhi == LF.BC_VARY)
        return true
    end
    if !is_per[2] && !grid.is_fake_1d && (bc.ylo == LF.BC_VARY || bc.yhi == LF.BC_VARY)
        return true
    end
    if !is_per[3] && !grid.is_fake_2d && (bc.zlo == LF.BC_VARY || bc.zhi == LF.BC_VARY)
        return true
    end
    return false
end

function _has_float_bc(grid::LF.FluidGrid, bc::LF.BCConfig)::Bool
    is_per = grid.config.is_periodic
    if !is_per[1] && (bc.xlo == LF.BC_FLOAT || bc.xhi == LF.BC_FLOAT)
        return true
    end
    if !is_per[2] && !grid.is_fake_1d && (bc.ylo == LF.BC_FLOAT || bc.yhi == LF.BC_FLOAT)
        return true
    end
    if !is_per[3] && !grid.is_fake_2d && (bc.zlo == LF.BC_FLOAT || bc.zhi == LF.BC_FLOAT)
        return true
    end
    return false
end

function LF._gpu_apply_outer_bc!(
        mf::AMReX.JlMultiFab, grid::LF.FluidGrid, lev::Int, bc::LF.BCConfig,
        phys, time::Float64, vary_fn,
    )::Nothing
    is_per = grid.config.is_periodic
    (is_per[1] && is_per[2] && is_per[3]) && return nothing

    Eq = _physics_eq(phys)
    NV = LF.nvar(Eq)
    dlo = grid.domain_lo[lev + 1]
    dhi = grid.domain_hi[lev + 1]
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    phys_dev = LF._to_precision(_AMREX_FT, phys)
    fixed_u_f64 = SVector{NV, Float64}(LF._fixed_boundary_cons(phys))

    # Pinned-host staging fallback for non-isbits user vary_fn or non-isbits B0 fields with BC_FLOAT
    if _has_host_vary_bc(grid, bc, vary_fn) || (_needs_tabulated_b0(phys) && _has_float_bc(grid, bc))
        AMReX.sync_julia_stream!()
        host_mf = AMReX.pinned_multifab(mf)
        AMReX.copy_mf_to_host!(host_mf, mf; nghost = Int32(grid.config.n_ghost))
        AMReX.each_fab(host_mf; tiling = false) do _, _, arr
            ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            if !is_per[1]
                first(ax) < dlo[1] && LF._fill_face_bc!(arr, bc.xlo, Val(1), -1, dlo[1], first(ax):(dlo[1] - 1), ay, az, plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
                last(ax) > dhi[1] && LF._fill_face_bc!(arr, bc.xhi, Val(1), +1, dhi[1], (dhi[1] + 1):last(ax), ay, az, plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
            end
            if !is_per[2] && !grid.is_fake_1d
                first(ay) < dlo[2] && LF._fill_face_bc!(arr, bc.ylo, Val(2), -1, dlo[2], ax, first(ay):(dlo[2] - 1), az, plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
                last(ay) > dhi[2] && LF._fill_face_bc!(arr, bc.yhi, Val(2), +1, dhi[2], ax, (dhi[2] + 1):last(ay), az, plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
            end
            if !is_per[3] && !grid.is_fake_2d
                first(az) < dlo[3] && LF._fill_face_bc!(arr, bc.zlo, Val(3), -1, dlo[3], ax, ay, first(az):(dlo[3] - 1), plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
                last(az) > dhi[3] && LF._fill_face_bc!(arr, bc.zhi, Val(3), +1, dhi[3], ax, ay, (dhi[3] + 1):last(az), plo, dx, time, fixed_u_f64, vary_fn, phys, Eq, Val(NV))
            end
        end
        AMReX.copy_mf_to_device!(mf, host_mf; nghost = Int32(grid.config.n_ghost))
        return nothing
    end

    desc, fdims = amrex_mf_descriptor_and_dims(mf)
    n_fabs = desc.n_fabs
    n_fabs == 0 && return nothing
    fnx, fny, fnz = Int.(fdims)
    (fnx == 0 || fny == 0 || fnz == 0) && return nothing

    plo_ft = _AMREX_FT.(plo)
    dx_ft = _AMREX_FT.(dx)
    time_ft = _AMREX_FT(time)
    fixed_u = SVector{NV, _AMREX_FT}(LF._fixed_boundary_cons(phys_dev))
    use_vary_fixed = vary_fn isa LF.SolarWindTable
    vary_fixed_u = use_vary_fixed ? SVector{NV, _AMREX_FT}(vary_fn(0.0, 0.0, 0.0, time)) : fixed_u
    vary_dev = use_vary_fixed ? nothing : vary_fn
    if _needs_tabulated_b0(phys_dev)
        phys_kern = _with_b0_field(phys_dev, _PreTabB0((zero(_AMREX_FT), zero(_AMREX_FT), zero(_AMREX_FT))))
        use_b0_kern = false
    else
        phys_kern = phys_dev
        use_b0_kern = LF.has_b0(phys_dev)
    end

    backend = KA.get_backend(desc.entries)
    mzf = fnz * n_fabs
    wg = _choose_wg(fnx, fny, mzf; max_threads = 256)

    if !is_per[1] && !(bc.xlo == LF.BC_PERIODIC && bc.xhi == LF.BC_PERIODIC)
        signs1 = SVector{NV, _AMREX_FT}(ntuple(n -> LF._reflect_sign(_AMREX_FT, Eq, 1, n), Val(NV)))
        _outer_bc_dir_kernel!(backend)(
            desc.entries, fnz, dlo[1], dhi[1], bc.xlo, bc.xhi, plo_ft, dx_ft, time_ft,
            fixed_u, vary_fixed_u, use_vary_fixed, signs1, vary_dev, phys_kern, Val(use_b0_kern), Val(1), Val(NV);
            ndrange = (fnx, fny, mzf), workgroupsize = wg,
        )
    end
    if !is_per[2] && !grid.is_fake_1d && !(bc.ylo == LF.BC_PERIODIC && bc.yhi == LF.BC_PERIODIC)
        signs2 = SVector{NV, _AMREX_FT}(ntuple(n -> LF._reflect_sign(_AMREX_FT, Eq, 2, n), Val(NV)))
        _outer_bc_dir_kernel!(backend)(
            desc.entries, fnz, dlo[2], dhi[2], bc.ylo, bc.yhi, plo_ft, dx_ft, time_ft,
            fixed_u, vary_fixed_u, use_vary_fixed, signs2, vary_dev, phys_kern, Val(use_b0_kern), Val(2), Val(NV);
            ndrange = (fnx, fny, mzf), workgroupsize = wg,
        )
    end
    if !is_per[3] && !grid.is_fake_2d && !(bc.zlo == LF.BC_PERIODIC && bc.zhi == LF.BC_PERIODIC)
        signs3 = SVector{NV, _AMREX_FT}(ntuple(n -> LF._reflect_sign(_AMREX_FT, Eq, 3, n), Val(NV)))
        _outer_bc_dir_kernel!(backend)(
            desc.entries, fnz, dlo[3], dhi[3], bc.zlo, bc.zhi, plo_ft, dx_ft, time_ft,
            fixed_u, vary_fixed_u, use_vary_fixed, signs3, vary_dev, phys_kern, Val(use_b0_kern), Val(3), Val(NV);
            ndrange = (fnx, fny, mzf), workgroupsize = wg,
        )
    end
    return nothing
end

@kernel function _body_bc_kernel!(
        mf_entries,
        @Const(cs_entries),
        @Const(max_fnz::Int),
        @Const(body_u::SVector{NV, FT}),
        @Const(fix_b::Bool),
        @Const(iblo::Int),
        @Const(ibhi::Int),
        ::Val{NV},
    ) where {FT <: AbstractFloat, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_fnz + 1
    tz = (zf - 1) % max_fnz + 1

    arr = @inbounds mf_entries[fab_idx].arr
    fnx, fny, fnz, _ = size(arr)
    if tx <= fnx && ty <= fny && tz <= fnz
        i = Int(arr.lo[1]) + tx - 1
        j = Int(arr.lo[2]) + ty - 1
        k = Int(arr.lo[3]) + tz - 1

        sarr = @inbounds cs_entries[fab_idx].arr
        if Bit.is_body(@inbounds sarr[i, j, k, 1])
            @inbounds for n in 1:NV
                (!fix_b && iblo <= n <= ibhi) && continue
                arr[i, j, k, n] = body_u[n]
            end
        end
    end
end

function LF._gpu_apply_body_bc!(
        mf::AMReX.JlMultiFab, grid::LF.FluidGrid, lev::Int, phys,
    )::Nothing
    grid.config.use_body || return nothing
    Eq = _physics_eq(phys)
    NV = LF.nvar(Eq)
    desc, fdims = amrex_mf_descriptor_and_dims(mf)
    n_fabs = desc.n_fabs
    n_fabs == 0 && return nothing
    cs_desc = amrex_mf_descriptor(grid.cell_status[lev + 1])
    fnx, fny, fnz = Int.(fdims)
    (fnx == 0 || fny == 0 || fnz == 0) && return nothing
    phys_dev = LF._to_precision(_AMREX_FT, phys)
    body_u = SVector{NV, _AMREX_FT}(LF._body_cons_state(phys_dev))
    iblo, ibhi = LF._body_b_bounds(Eq)
    backend = KA.get_backend(desc.entries)
    mzf = fnz * n_fabs
    wg = _choose_wg(fnx, fny, mzf; max_threads = 256)
    _body_bc_kernel!(backend)(
        desc.entries, cs_desc.entries, fnz, body_u, grid.config.body_fix_b, iblo, ibhi, Val(NV);
        ndrange = (fnx, fny, mzf), workgroupsize = wg,
    )
    return nothing
end

# ------------------------------------------------------------------------------
# Constrained Transport (CT) GPU Kernels
# ------------------------------------------------------------------------------

@kernel function _ct_clamp_ghosts_kernel!(
        entries,
        @Const(max_gz::Int),
        @Const(lo1::Int), @Const(hi1::Int),
        @Const(lo2::Int), @Const(hi2::Int),
        @Const(lo3::Int), @Const(hi3::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_gz + 1
    tz = (zf - 1) % max_gz + 1

    fe = @inbounds entries[fab_idx]
    vx = Int(fe.valid_dims[1])
    vy = Int(fe.valid_dims[2])
    vz = Int(fe.valid_dims[3])
    if (tx <= vx + 2 && ty <= vy + 2 && tz <= vz + 2) && !(2 <= tx <= vx + 1 && 2 <= ty <= vy + 1 && 2 <= tz <= vz + 1)
        r1a = Int(fe.valid_lo[1]); r1b = r1a + vx - 1
        r2a = Int(fe.valid_lo[2]); r2b = r2a + vy - 1
        r3a = Int(fe.valid_lo[3]); r3b = r3a + vz - 1

        i = r1a + tx - 2
        j = r2a + ty - 2
        k = r3a + tz - 2

        if i < lo1 || i > hi1 || j < lo2 || j > hi2 || k < lo3 || k > hi3
            arr = fe.arr
            @inbounds arr[i, j, k, 1] = arr[clamp(i, r1a, r1b), clamp(j, r2a, r2b), clamp(k, r3a, r3b), 1]
        end
    end
end

function LF._gpu_fill_face_B_ghosts_ct!(
        face_B::NTuple{3, AMReX.JlMultiFab}, grid::LF.FluidGrid, lev::Int,
    )::Nothing
    geom = AMReX.geometry(grid, lev)
    dlo = grid.domain_lo[lev + 1]
    dhi = grid.domain_hi[lev + 1]
    p1, p2, p3 = grid.config.is_periodic

    for d in 1:3
        mf = face_B[d]
        AMReX.fill_boundary!(mf, geom)
        if !(p1 && p2 && p3)
            desc = amrex_mf_descriptor(mf)
            n_fabs = desc.n_fabs
            n_fabs == 0 && continue
            mx, my, mz = Int.(desc.max_valid_dims)
            lo1 = p1 ? typemin(Int) : dlo[1]
            hi1 = p1 ? typemax(Int) : (dhi[1] + (d == 1 ? 1 : 0))
            lo2 = p2 ? typemin(Int) : dlo[2]
            hi2 = p2 ? typemax(Int) : (dhi[2] + (d == 2 ? 1 : 0))
            lo3 = p3 ? typemin(Int) : dlo[3]
            hi3 = p3 ? typemax(Int) : (dhi[3] + (d == 3 ? 1 : 0))
            gx = mx + 2; gy = my + 2; gz = mz + 2
            gzf = gz * n_fabs
            wg = _choose_wg(gx, gy, gzf; max_threads = 256)
            _ct_clamp_ghosts_kernel!(KA.get_backend(desc.entries))(
                desc.entries, gz, lo1, hi1, lo2, hi2, lo3, hi3;
                ndrange = (gx, gy, gzf), workgroupsize = wg,
            )
        end
    end
    return nothing
end

@kernel function _ct_nan_extrap_flux_kernel!(
        entries,
        @Const(max_gz::Int),
        @Const(nfc::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_gz + 1
    tz = (zf - 1) % max_gz + 1

    fe = @inbounds entries[fab_idx]
    vx = Int(fe.valid_dims[1])
    vy = Int(fe.valid_dims[2])
    vz = Int(fe.valid_dims[3])
    if (tx <= vx + 2 && ty <= vy + 2 && tz <= vz + 2) && !(2 <= tx <= vx + 1 && 2 <= ty <= vy + 1 && 2 <= tz <= vz + 1)
        r1a = Int(fe.valid_lo[1]); r1b = r1a + vx - 1
        r2a = Int(fe.valid_lo[2]); r2b = r2a + vy - 1
        r3a = Int(fe.valid_lo[3]); r3b = r3a + vz - 1

        i = r1a + tx - 2
        j = r2a + ty - 2
        k = r3a + tz - 2

        arr = fe.arr
        if isnan(@inbounds arr[i, j, k, 1])
            ic = clamp(i, r1a, r1b)
            jc = clamp(j, r2a, r2b)
            kc = clamp(k, r3a, r3b)
            @inbounds for c in 1:nfc
                arr[i, j, k, c] = arr[ic, jc, kc, c]
            end
        end
    end
end

function LF._gpu_fill_flux_ghosts_ct!(solver::LF.FluidSolver, lev::Int)::Nothing
    cache = _get_gpu_cache(solver)
    geom = AMReX.geometry(solver.grid, lev)
    nfc = LF.nface_comp(solver.phys)
    flxs = solver.fluxes[lev + 1]
    flx_descs = cache.fluxes[lev + 1]
    for d in 1:3
        solver.grid.active_dirs[d] || continue
        AMReX.fill_boundary!(flxs[d], geom)
        desc = flx_descs[d]
        n_fabs = desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(desc.max_valid_dims)
        gx = mx + 2; gy = my + 2; gz = mz + 2
        gzf = gz * n_fabs
        wg = _choose_wg(gx, gy, gzf; max_threads = 256)
        _ct_nan_extrap_flux_kernel!(cache.backend)(
            desc.entries, gz, nfc;
            ndrange = (gx, gy, gzf), workgroupsize = wg,
        )
    end
    return nothing
end

@kernel function _ct_edge_E_kernel!(
        ex_entries, ey_entries, ez_entries,
        @Const(fx_entries), @Const(fy_entries), @Const(fz_entries),
        @Const(mz_x::Int), @Const(mz_y::Int), @Const(mz_z::Int),
        @Const(ibx::Int), @Const(iby::Int), @Const(ibz::Int),
        @Const(ax1::Bool), @Const(ax2::Bool), @Const(ax3::Bool),
        @Const(w_yz::FT), @Const(w_xz::FT), @Const(w_xy::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)
    half = FT(0.5)
    z0 = zero(FT)

    # Edge Ex
    fab_x = (zf - 1) ÷ mz_x + 1
    tz_x = (zf - 1) % mz_x + 1
    if fab_x <= length(ex_entries)
        ee = @inbounds ex_entries[fab_x]
        if tx <= Int(ee.valid_dims[1]) && ty <= Int(ee.valid_dims[2]) && tz_x <= Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx - 1
            j = Int(ee.valid_lo[2]) + ty - 1
            k = Int(ee.valid_lo[3]) + tz_x - 1
            fy_arr = @inbounds fy_entries[fab_x].arr
            fz_arr = @inbounds fz_entries[fab_x].arr
            c2 = ax2 ? -half * (@inbounds(fy_arr[i, j, k - 1, ibz]) + @inbounds(fy_arr[i, j, k, ibz])) : z0
            c3 = ax3 ? half * (@inbounds(fz_arr[i, j - 1, k, iby]) + @inbounds(fz_arr[i, j, k, iby])) : z0
            @inbounds ee.arr[i, j, k, 1] = w_yz * (c2 + c3)
        end
    end

    # Edge Ey
    fab_y = (zf - 1) ÷ mz_y + 1
    tz_y = (zf - 1) % mz_y + 1
    if fab_y <= length(ey_entries)
        ee = @inbounds ey_entries[fab_y]
        if tx <= Int(ee.valid_dims[1]) && ty <= Int(ee.valid_dims[2]) && tz_y <= Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx - 1
            j = Int(ee.valid_lo[2]) + ty - 1
            k = Int(ee.valid_lo[3]) + tz_y - 1
            fx_arr = @inbounds fx_entries[fab_y].arr
            fz_arr = @inbounds fz_entries[fab_y].arr
            c1 = ax1 ? half * (@inbounds(fx_arr[i, j, k - 1, ibz]) + @inbounds(fx_arr[i, j, k, ibz])) : z0
            c3 = ax3 ? -half * (@inbounds(fz_arr[i - 1, j, k, ibx]) + @inbounds(fz_arr[i, j, k, ibx])) : z0
            @inbounds ee.arr[i, j, k, 1] = w_xz * (c1 + c3)
        end
    end

    # Edge Ez
    fab_z = (zf - 1) ÷ mz_z + 1
    tz_z = (zf - 1) % mz_z + 1
    if fab_z <= length(ez_entries)
        ee = @inbounds ez_entries[fab_z]
        if tx <= Int(ee.valid_dims[1]) && ty <= Int(ee.valid_dims[2]) && tz_z <= Int(ee.valid_dims[3])
            i = Int(ee.valid_lo[1]) + tx - 1
            j = Int(ee.valid_lo[2]) + ty - 1
            k = Int(ee.valid_lo[3]) + tz_z - 1
            fx_arr = @inbounds fx_entries[fab_z].arr
            fy_arr = @inbounds fy_entries[fab_z].arr
            c1 = ax1 ? -half * (@inbounds(fx_arr[i, j - 1, k, iby]) + @inbounds(fx_arr[i, j, k, iby])) : z0
            c2 = ax2 ? half * (@inbounds(fy_arr[i - 1, j, k, ibx]) + @inbounds(fy_arr[i, j, k, ibx])) : z0
            @inbounds ee.arr[i, j, k, 1] = w_xy * (c1 + c2)
        end
    end
end

function LF._gpu_compute_ct_edge_E_level!(solver::LF.FluidSolver{Eq}, lev::Int)::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    fx_d, fy_d, fz_d = cache.fluxes[l]
    ex_d, ey_d, ez_d = cache.edge_E[l]
    n_fabs = ex_d.n_fabs
    n_fabs == 0 && return nothing
    mx = max(Int(ex_d.max_valid_dims[1]), Int(ey_d.max_valid_dims[1]), Int(ez_d.max_valid_dims[1]))
    my = max(Int(ex_d.max_valid_dims[2]), Int(ey_d.max_valid_dims[2]), Int(ez_d.max_valid_dims[2]))
    mz_x = max(1, Int(ex_d.max_valid_dims[3]))
    mz_y = max(1, Int(ey_d.max_valid_dims[3]))
    mz_z = max(1, Int(ez_d.max_valid_dims[3]))
    mzf = max(mz_x, mz_y, mz_z) * n_fabs
    (mx == 0 || my == 0 || mzf == 0) && return nothing

    ax1, ax2, ax3 = solver.grid.active_dirs
    w_yz = (ax2 && ax3) ? _AMREX_FT(0.5) : one(_AMREX_FT)
    w_xz = (ax1 && ax3) ? _AMREX_FT(0.5) : one(_AMREX_FT)
    w_xy = (ax1 && ax2) ? _AMREX_FT(0.5) : one(_AMREX_FT)
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _ct_edge_E_kernel!(cache.backend)(
        ex_d.entries, ey_d.entries, ez_d.entries,
        fx_d.entries, fy_d.entries, fz_d.entries,
        mz_x, mz_y, mz_z,
        LF.iBx(Eq), LF.iBy(Eq), LF.iBz(Eq),
        ax1, ax2, ax3, w_yz, w_xz, w_xy;
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _ct_update_face_B_kernel!(
        bx_entries, by_entries, bz_entries,
        @Const(bx0_entries), @Const(by0_entries), @Const(bz0_entries),
        @Const(ex_entries), @Const(ey_entries), @Const(ez_entries),
        @Const(mz_x::Int), @Const(mz_y::Int), @Const(mz_z::Int),
        @Const(ix::FT), @Const(iy::FT), @Const(iz::FT),
        @Const(dt_stage::FT), @Const(add_old::Bool), @Const(blend::Bool),
        @Const(c1::FT), @Const(c2::FT),
    ) where {FT <: AbstractFloat}
    tx, ty, zf = @index(Global, NTuple)

    fab_x = (zf - 1) ÷ mz_x + 1
    tz_x = (zf - 1) % mz_x + 1
    if fab_x <= length(bx_entries)
        be = @inbounds bx_entries[fab_x]
        if tx <= Int(be.valid_dims[1]) && ty <= Int(be.valid_dims[2]) && tz_x <= Int(be.valid_dims[3])
            i = Int(be.valid_lo[1]) + tx - 1
            j = Int(be.valid_lo[2]) + ty - 1
            k = Int(be.valid_lo[3]) + tz_x - 1
            bx_arr = be.arr
            bx0_arr = @inbounds bx0_entries[fab_x].arr
            ey_arr = @inbounds ey_entries[fab_x].arr
            ez_arr = @inbounds ez_entries[fab_x].arr
            curl_ex = (@inbounds(ez_arr[i, j + 1, k, 1]) - @inbounds(ez_arr[i, j, k, 1])) * iy -
                (@inbounds(ey_arr[i, j, k + 1, 1]) - @inbounds(ey_arr[i, j, k, 1])) * iz
            b0 = @inbounds bx0_arr[i, j, k, 1]
            bbase = add_old ? b0 : @inbounds(bx_arr[i, j, k, 1])
            btmp = bbase - dt_stage * curl_ex
            @inbounds bx_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end

    fab_y = (zf - 1) ÷ mz_y + 1
    tz_y = (zf - 1) % mz_y + 1
    if fab_y <= length(by_entries)
        be = @inbounds by_entries[fab_y]
        if tx <= Int(be.valid_dims[1]) && ty <= Int(be.valid_dims[2]) && tz_y <= Int(be.valid_dims[3])
            i = Int(be.valid_lo[1]) + tx - 1
            j = Int(be.valid_lo[2]) + ty - 1
            k = Int(be.valid_lo[3]) + tz_y - 1
            by_arr = be.arr
            by0_arr = @inbounds by0_entries[fab_y].arr
            ex_arr = @inbounds ex_entries[fab_y].arr
            ez_arr = @inbounds ez_entries[fab_y].arr
            curl_ey = (@inbounds(ex_arr[i, j, k + 1, 1]) - @inbounds(ex_arr[i, j, k, 1])) * iz -
                (@inbounds(ez_arr[i + 1, j, k, 1]) - @inbounds(ez_arr[i, j, k, 1])) * ix
            b0 = @inbounds by0_arr[i, j, k, 1]
            bbase = add_old ? b0 : @inbounds(by_arr[i, j, k, 1])
            btmp = bbase - dt_stage * curl_ey
            @inbounds by_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end

    fab_z = (zf - 1) ÷ mz_z + 1
    tz_z = (zf - 1) % mz_z + 1
    if fab_z <= length(bz_entries)
        be = @inbounds bz_entries[fab_z]
        if tx <= Int(be.valid_dims[1]) && ty <= Int(be.valid_dims[2]) && tz_z <= Int(be.valid_dims[3])
            i = Int(be.valid_lo[1]) + tx - 1
            j = Int(be.valid_lo[2]) + ty - 1
            k = Int(be.valid_lo[3]) + tz_z - 1
            bz_arr = be.arr
            bz0_arr = @inbounds bz0_entries[fab_z].arr
            ex_arr = @inbounds ex_entries[fab_z].arr
            ey_arr = @inbounds ey_entries[fab_z].arr
            curl_ez = (@inbounds(ey_arr[i + 1, j, k, 1]) - @inbounds(ey_arr[i, j, k, 1])) * ix -
                (@inbounds(ex_arr[i, j + 1, k, 1]) - @inbounds(ex_arr[i, j, k, 1])) * iy
            b0 = @inbounds bz0_arr[i, j, k, 1]
            bbase = add_old ? b0 : @inbounds(bz_arr[i, j, k, 1])
            btmp = bbase - dt_stage * curl_ez
            @inbounds bz_arr[i, j, k, 1] = blend ? (c1 * b0 + c2 * btmp) : btmp
        end
    end
end

function LF._gpu_update_ct_face_B_level!(
        solver::LF.FluidSolver, lev::Int, dt_stage::Float64, stage::LF.StageInfo,
    )::Nothing
    cache = _get_gpu_cache(solver)
    l = lev + 1
    bx_d, by_d, bz_d = cache.face_B[l]
    bx0_d, by0_d, bz0_d = cache.face_B_old[l]
    ex_d, ey_d, ez_d = cache.edge_E[l]
    n_fabs = bx_d.n_fabs
    n_fabs == 0 && return nothing
    mx = max(Int(bx_d.max_valid_dims[1]), Int(by_d.max_valid_dims[1]), Int(bz_d.max_valid_dims[1]))
    my = max(Int(bx_d.max_valid_dims[2]), Int(by_d.max_valid_dims[2]), Int(bz_d.max_valid_dims[2]))
    mz_x = max(1, Int(bx_d.max_valid_dims[3]))
    mz_y = max(1, Int(by_d.max_valid_dims[3]))
    mz_z = max(1, Int(bz_d.max_valid_dims[3]))
    mzf = max(mz_x, mz_y, mz_z) * n_fabs
    (mx == 0 || my == 0 || mzf == 0) && return nothing

    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    ix = solver.grid.active_dirs[1] ? (one(_AMREX_FT) / dx[1]) : zero(_AMREX_FT)
    iy = solver.grid.active_dirs[2] ? (one(_AMREX_FT) / dx[2]) : zero(_AMREX_FT)
    iz = solver.grid.active_dirs[3] ? (one(_AMREX_FT) / dx[3]) : zero(_AMREX_FT)
    add_old = LF.add_to_old_state(stage)
    blend = !add_old && stage.i_stage > 1
    c1 = blend ? LF.rk_old_weight(_AMREX_FT, stage) : zero(_AMREX_FT)
    c2 = one(_AMREX_FT) - c1
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _ct_update_face_B_kernel!(cache.backend)(
        bx_d.entries, by_d.entries, bz_d.entries,
        bx0_d.entries, by0_d.entries, bz0_d.entries,
        ex_d.entries, ey_d.entries, ez_d.entries,
        mz_x, mz_y, mz_z, ix, iy, iz, _AMREX_FT(dt_stage), add_old, blend, c1, c2;
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _ct_sync_cell_B_kernel!(
        u_entries,
        @Const(bx_entries), @Const(by_entries), @Const(bz_entries),
        @Const(max_nz::Int),
        @Const(ibx::Int), @Const(iby::Int), @Const(ibz::Int),
    )
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1

    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

        u_arr = ue.arr
        bx_arr = @inbounds bx_entries[fab_idx].arr
        by_arr = @inbounds by_entries[fab_idx].arr
        bz_arr = @inbounds bz_entries[fab_idx].arr
        half = _AMREX_FT(0.5)
        @inbounds u_arr[i, j, k, ibx] = half * (bx_arr[i, j, k, 1] + bx_arr[i + 1, j, k, 1])
        @inbounds u_arr[i, j, k, iby] = half * (by_arr[i, j, k, 1] + by_arr[i, j + 1, k, 1])
        @inbounds u_arr[i, j, k, ibz] = half * (bz_arr[i, j, k, 1] + bz_arr[i, j, k + 1, 1])
    end
end

function LF._gpu_sync_cell_B_from_face_B_level!(solver::LF.FluidSolver{Eq}, lev::Int)::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    bx_d, by_d, bz_d = cache.face_B[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)
    _ct_sync_cell_B_kernel!(cache.backend)(
        u_desc.entries, bx_d.entries, by_d.entries, bz_d.entries,
        mz, LF.iBx(Eq), LF.iBy(Eq), LF.iBz(Eq);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _ct_divb_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(bx_entries), @Const(by_entries), @Const(bz_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(ix::FT), @Const(iy::FT), @Const(iz::FT),
    ) where {FT <: AbstractFloat}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)

    local_max = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            bx = bx_entries[fab_idx].arr
            by = by_entries[fab_idx].arr
            bz = bz_entries[fab_idx].arr
            db = Float64(
                abs(
                    (bx[i + 1, j, k, 1] - bx[i, j, k, 1]) * ix +
                        (by[i, j + 1, k, 1] - by[i, j, k, 1]) * iy +
                        (bz[i, j, k + 1, 1] - bz[i, j, k, 1]) * iz
                )
            )
            db > local_max && (local_max = db)
        end
        idx += stride
    end

    @inbounds smem[lid] = local_max
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            other = smem[lid + s]
            other > smem[lid] && (smem[lid] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_ct_divb(solver::LF.FluidSolver, lev::Int)::Float64
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    bx_d, by_d, bz_d = cache.face_B[l]
    n_fabs = u_desc.n_fabs
    max_local = 0.0
    if n_fabs > 0
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        if n_tot > 0
            dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
            ix = solver.grid.active_dirs[1] ? (one(_AMREX_FT) / dx[1]) : zero(_AMREX_FT)
            iy = solver.grid.active_dirs[2] ? (one(_AMREX_FT) / dx[2]) : zero(_AMREX_FT)
            iz = solver.grid.active_dirs[3] ? (one(_AMREX_FT) / dx[3]) : zero(_AMREX_FT)
            ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
            stride = ngroups * 256
            _ct_divb_pass1_kernel!(cache.backend)(
                cache.d_red, u_desc.entries, bx_d.entries, by_d.entries, bz_d.entries,
                mx, my, mz, n_tot, stride, ix, iy, iz;
                ndrange = stride, workgroupsize = 256,
            )
            if ngroups > 1
                _red_max_pass2_kernel!(cache.backend)(
                    cache.d_red, ngroups;
                    ndrange = 256, workgroupsize = 256,
                )
            end
            AMReX.sync_julia_stream!()
            max_local = Float64(Array(@view cache.d_red[1:1])[1])
        end
    end
    return AMReX.parallel_reduce_max_real(max_local)
end
