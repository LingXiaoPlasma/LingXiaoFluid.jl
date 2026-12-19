# Outer domain boundary conditions & inner body boundary handling (matching FLX OuterBc.h)

"""
    apply_outer_bc!(mf, grid::FluidGrid, lev::Int, bc::BCConfig, phys::AbstractPhysics{Eq};
                    time::Float64=0.0, vary_fn=nothing)

Fill non-periodic physical domain ghost cells of `mf` on level `lev` according to `bc`.
Supports `BC_PERIODIC`, `BC_FLOAT`, `BC_FIXED`, `BC_INFLOW`, `BC_VARY`, and `BC_REFLECT`.
"""
function apply_outer_bc!(
        mf::AMReX.JlMultiFab, grid::FluidGrid, lev::Int, bc::BCConfig,
        phys::Phys;
        time::Float64 = 0.0,
        vary_fn = nothing,
        use_threading::Bool = false,
        tile_buf::Union{Nothing, Vector{_TileEntry}} = nothing,
    ) where {Eq, Phys <: AbstractPhysics{Eq}}
    is_per = grid.config.is_periodic
    (is_per[1] && is_per[2] && is_per[3]) && return nothing

    if grid.is_gpu
        return _gpu_apply_outer_bc!(mf, grid, lev, bc, phys, time, vary_fn)
    end

    dlo = grid.domain_lo[lev + 1]
    dhi = grid.domain_hi[lev + 1]
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    nv = Val(nvar(Eq))

    fixed_u = _fixed_boundary_cons(phys)
    thread_ok = use_threading && (vary_fn === nothing || vary_fn isa SolarWindTable)

    _each_fab(mf, thread_ok, tile_buf; allow_tiling = false) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        # X boundaries
        if !is_per[1]
            if first(ax) < dlo[1]
                _fill_face_bc!(arr, bc.xlo, Val(1), -1, dlo[1], first(ax):(dlo[1] - 1), ay, az, plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
            if last(ax) > dhi[1]
                _fill_face_bc!(arr, bc.xhi, Val(1), +1, dhi[1], (dhi[1] + 1):last(ax), ay, az, plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
        end
        # Y boundaries
        if !is_per[2] && !grid.is_fake_1d
            if first(ay) < dlo[2]
                _fill_face_bc!(arr, bc.ylo, Val(2), -1, dlo[2], ax, first(ay):(dlo[2] - 1), az, plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
            if last(ay) > dhi[2]
                _fill_face_bc!(arr, bc.yhi, Val(2), +1, dhi[2], ax, (dhi[2] + 1):last(ay), az, plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
        end
        # Z boundaries
        if !is_per[3] && !grid.is_fake_2d
            if first(az) < dlo[3]
                _fill_face_bc!(arr, bc.zlo, Val(3), -1, dlo[3], ax, ay, first(az):(dlo[3] - 1), plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
            if last(az) > dhi[3]
                _fill_face_bc!(arr, bc.zhi, Val(3), +1, dhi[3], ax, ay, (dhi[3] + 1):last(az), plo, dx, time, fixed_u, vary_fn, phys, Eq, nv)
            end
        end
    end
    return nothing
end

@inline _fixed_boundary_cons(::ScalarPhysics{T}) where {T <: AbstractFloat} =
    SVector{1, T}(zero(T))
@inline _fixed_boundary_cons(phys::MhdPhysics) = prim_to_cons_state(phys, phys.solar_wind)

@inline _apply_b0_float_shift!(
    ::Val{false}, arr, phys, ::Val{Dir}, edge::Int, rx, ry, rz, plo, dx, ::Type{Eq},
) where {Dir, Eq} = nothing

@inline function _apply_b0_float_shift!(
        ::Val{true}, arr, phys, ::Val{Dir}, edge::Int,
        rx, ry, rz, plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ::Type{Eq},
    ) where {Dir, Eq}
    ibx = iBx(Eq)
    iby = iBy(Eq)
    ibz = iBz(Eq)
    if Dir == 1
        @inbounds for k in rz, j in ry
            b0_edge = eval_b0(phys, cell_center(plo, dx, edge, j, k)...)
            for i in rx
                b0_ghost = eval_b0(phys, cell_center(plo, dx, i, j, k)...)
                arr[i, j, k, ibx] += b0_edge[1] - b0_ghost[1]
                arr[i, j, k, iby] += b0_edge[2] - b0_ghost[2]
                arr[i, j, k, ibz] += b0_edge[3] - b0_ghost[3]
            end
        end
    elseif Dir == 2
        @inbounds for k in rz, i in rx
            b0_edge = eval_b0(phys, cell_center(plo, dx, i, edge, k)...)
            for j in ry
                b0_ghost = eval_b0(phys, cell_center(plo, dx, i, j, k)...)
                arr[i, j, k, ibx] += b0_edge[1] - b0_ghost[1]
                arr[i, j, k, iby] += b0_edge[2] - b0_ghost[2]
                arr[i, j, k, ibz] += b0_edge[3] - b0_ghost[3]
            end
        end
    else
        @inbounds for j in ry, i in rx
            b0_edge = eval_b0(phys, cell_center(plo, dx, i, j, edge)...)
            for k in rz
                b0_ghost = eval_b0(phys, cell_center(plo, dx, i, j, k)...)
                arr[i, j, k, ibx] += b0_edge[1] - b0_ghost[1]
                arr[i, j, k, iby] += b0_edge[2] - b0_ghost[2]
                arr[i, j, k, ibz] += b0_edge[3] - b0_ghost[3]
            end
        end
    end
    return nothing
end

function _fill_face_bc!(
        arr, bct::OuterBCType, ::Val{Dir}, side::Int, edge::Int,
        rx, ry, rz, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        time::Float64, fixed_u::SVector{NV, Float64}, vary_fn,
        phys::Phys, ::Type{Eq}, ::Val{NV},
    ) where {Dir, Eq, NV, Phys <: AbstractPhysics{Eq}}
    bct == BC_PERIODIC && return nothing

    if bct == BC_FIXED || bct == BC_INFLOW
        @inbounds for n in 1:NV
            val = fixed_u[n]
            for k in rz, j in ry, i in rx
                arr[i, j, k, n] = val
            end
        end
    elseif bct == BC_VARY && vary_fn !== nothing
        @inbounds for k in rz, j in ry, i in rx
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            u_val = vary_fn(xc, yc, zc, time)
            for n in 1:NV
                arr[i, j, k, n] = u_val[n]
            end
        end
    elseif bct == BC_REFLECT
        ax1, ax2, ax3 = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        lo1, hi1 = first(ax1), last(ax1)
        lo2, hi2 = first(ax2), last(ax2)
        lo3, hi3 = first(ax3), last(ax3)
        signs = SVector{NV, Float64}(ntuple(n -> _reflect_sign(Eq, Dir, n), Val(NV)))
        offset = side < 0 ? (2 * edge - 1) : (2 * edge + 1)
        @inbounds for k in rz, j in ry, i in rx
            mi = Dir == 1 ? clamp(offset - i, lo1, hi1) : i
            mj = Dir == 2 ? clamp(offset - j, lo2, hi2) : j
            mk = Dir == 3 ? clamp(offset - k, lo3, hi3) : k
            for n in 1:NV
                arr[i, j, k, n] = signs[n] * arr[mi, mj, mk, n]
            end
        end
    else
        # BC_FLOAT and fallback zero-gradient extrapolation (extrapolate B_tot = B1 + B0 when split)
        @inbounds for n in 1:NV
            for k in rz, j in ry, i in rx
                ii = Dir == 1 ? edge : i
                jj = Dir == 2 ? edge : j
                kk = Dir == 3 ? edge : k
                arr[i, j, k, n] = arr[ii, jj, kk, n]
            end
        end
        _apply_b0_float_shift!(Val(has_b0(phys)), arr, phys, Val(Dir), edge, rx, ry, rz, plo, dx, Eq)
    end
    return nothing
end

@inline _reflect_sign(::Type{T}, ::Type{Eq}, dir::Int, n::Int) where {T <: AbstractFloat, Eq} =
    T(_reflect_sign(Eq, dir, n))

@inline _reflect_sign(::Type{ScalarEq}, ::Int, ::Int)::Float64 = 1.0

@inline function _reflect_sign(::Type{Eq}, dir::Int, n::Int)::Float64 where {Eq <: AbstractSingleFluidMhd}
    (n == iRhoUx(Eq) + dir - 1) && return -1.0
    (n == iBx(Eq) + dir - 1) && return -1.0
    return 1.0
end

@inline _body_b_bounds(::Type{ScalarEq}) = (0, -1)
@inline _body_b_bounds(::Type{Eq}) where {Eq} = (iBx(Eq), iBz(Eq))

"""
    apply_body_bc!(mf, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq})

Enforce the fixed inner-body state inside all cells marked `Bit.is_body`.
When `grid.config.body_fix_b == false`, magnetic field perturbation components (`B1`) are left
unclamped (perfect-conductor body) while fluids, electric field, and GLM scalars are fixed.
"""
function apply_body_bc!(
        mf::AMReX.JlMultiFab, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq};
        use_threading::Bool = false,
        tile_buf::Union{Nothing, Vector{_TileEntry}} = nothing,
    ) where {Eq}
    grid.config.use_body || return nothing
    if grid.is_gpu
        return _gpu_apply_body_bc!(mf, grid, lev, phys)
    end
    cs = grid.cell_status[lev + 1]
    body_u = _body_cons_state(phys)
    nv = nvar(Eq)
    fix_b = grid.config.body_fix_b
    iblo, ibhi = _body_b_bounds(Eq)
    _each_fab(mf, use_threading, tile_buf; allow_tiling = false) do mfi, _, arr
        sarr = AMReX.iarray4(cs, mfi)
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        @inbounds for k in az, j in ay, i in ax
            if Bit.is_body(sarr[i, j, k, 1])
                for n in 1:nv
                    (!fix_b && iblo <= n <= ibhi) && continue
                    arr[i, j, k, n] = body_u[n]
                end
            end
        end
    end
    return nothing
end

@inline _body_cons_state(::ScalarPhysics) = SVector{1, Float64}(0.0)
@inline _body_cons_state(phys::MhdPhysics) = prim_to_cons_state(phys, phys.body_state)
