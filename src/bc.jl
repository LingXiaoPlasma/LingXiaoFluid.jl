# Outer domain boundary conditions & inner body boundary handling (matching FLX OuterBc.h)

"""
    apply_outer_bc!(mf, grid::FluidGrid, lev::Int, bc::BCConfig, phys::AbstractPhysics{Eq};
                    time::Float64=0.0, vary_fn=nothing)

Fill non-periodic physical domain ghost cells of `mf` on level `lev` according to `bc`.
Supports `BC_PERIODIC`, `BC_FLOAT`, `BC_FIXED`, `BC_INFLOW`, `BC_VARY`, and `BC_REFLECT`.
"""
function apply_outer_bc!(
        mf::AMReX.JlMultiFab, grid::FluidGrid, lev::Int, bc::BCConfig,
        phys::AbstractPhysics{Eq};
        time::Float64 = 0.0,
        vary_fn = nothing,
    ) where {Eq}
    is_per = grid.config.is_periodic
    (is_per[1] && is_per[2] && is_per[3]) && return nothing

    geom = AMReX.geometry(grid, lev)
    dom = AMReX.domain(geom)
    rx_d, ry_d, rz_d = AMReX.bounds(dom)
    dlo = (first(rx_d), first(ry_d), first(rz_d))
    dhi = (last(rx_d), last(ry_d), last(rz_d))
    plo = AMReX.prob_lo(grid, lev)
    dx = AMReX.cell_size(grid, lev)
    nv = nvar(Eq)

    fixed_u = _fixed_boundary_cons(phys)

    AMReX.each_fab(mf) do _, _, arr
        ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
        # X boundaries
        if !is_per[1]
            if first(ax) < dlo[1]
                _fill_face_bc!(arr, bc.xlo, 1, -1, dlo[1], first(ax):(dlo[1] - 1), ay, az, plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
            if last(ax) > dhi[1]
                _fill_face_bc!(arr, bc.xhi, 1, +1, dhi[1], (dhi[1] + 1):last(ax), ay, az, plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
        end
        # Y boundaries
        if !is_per[2] && !grid.is_fake_1d
            if first(ay) < dlo[2]
                _fill_face_bc!(arr, bc.ylo, 2, -1, dlo[2], ax, first(ay):(dlo[2] - 1), az, plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
            if last(ay) > dhi[2]
                _fill_face_bc!(arr, bc.yhi, 2, +1, dhi[2], ax, (dhi[2] + 1):last(ay), az, plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
        end
        # Z boundaries
        if !is_per[3] && !grid.is_fake_2d
            if first(az) < dlo[3]
                _fill_face_bc!(arr, bc.zlo, 3, -1, dlo[3], ax, ay, first(az):(dlo[3] - 1), plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
            if last(az) > dhi[3]
                _fill_face_bc!(arr, bc.zhi, 3, +1, dhi[3], ax, ay, (dhi[3] + 1):last(az), plo, dx, time, fixed_u, vary_fn, Eq, nv)
            end
        end
    end
    return nothing
end

@inline _fixed_boundary_cons(::ScalarPhysics) = SVector{1, Float64}(0.0)
@inline _fixed_boundary_cons(phys::MhdPhysics) = prim_to_cons_state(phys, phys.solar_wind)

function _fill_face_bc!(
        arr, bct::OuterBCType, dir::Int, side::Int, edge::Int,
        rx, ry, rz, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        time::Float64, fixed_u::SVector{NV, Float64}, vary_fn,
        ::Type{Eq}, nv::Int,
    ) where {Eq, NV}
    bct == BC_PERIODIC && return nothing

    @inbounds for k in rz, j in ry, i in rx
        if bct == BC_FLOAT
            ii = dir == 1 ? edge : i
            jj = dir == 2 ? edge : j
            kk = dir == 3 ? edge : k
            for n in 1:nv
                arr[i, j, k, n] = arr[ii, jj, kk, n]
            end
        elseif bct == BC_FIXED || bct == BC_INFLOW
            for n in 1:nv
                arr[i, j, k, n] = fixed_u[n]
            end
        elseif bct == BC_VARY && vary_fn !== nothing
            xc, yc, zc = cell_center(plo, dx, i, j, k)
            u_val = vary_fn(xc, yc, zc, time)
            for n in 1:nv
                arr[i, j, k, n] = u_val[n]
            end
        elseif bct == BC_REFLECT
            # Mirror across the boundary face:
            # for side == -1 (i < edge), mirror = 2*edge - 1 - i
            # for side == +1 (i > edge), mirror = 2*edge + 1 - i
            mi = dir == 1 ? (side < 0 ? 2 * edge - 1 - i : 2 * edge + 1 - i) : i
            mj = dir == 2 ? (side < 0 ? 2 * edge - 1 - j : 2 * edge + 1 - j) : j
            mk = dir == 3 ? (side < 0 ? 2 * edge - 1 - k : 2 * edge + 1 - k) : k
            mi = clamp(mi, first(axes(arr, 1)), last(axes(arr, 1)))
            mj = clamp(mj, first(axes(arr, 2)), last(axes(arr, 2)))
            mk = clamp(mk, first(axes(arr, 3)), last(axes(arr, 3)))
            for n in 1:nv
                sgn = _reflect_sign(Eq, dir, n)
                arr[i, j, k, n] = sgn * arr[mi, mj, mk, n]
            end
        else
            ii = dir == 1 ? edge : i
            jj = dir == 2 ? edge : j
            kk = dir == 3 ? edge : k
            for n in 1:nv
                arr[i, j, k, n] = arr[ii, jj, kk, n]
            end
        end
    end
    return nothing
end

@inline _reflect_sign(::Type{ScalarEq}, ::Int, ::Int)::Float64 = 1.0

@inline function _reflect_sign(::Type{Eq}, dir::Int, n::Int)::Float64 where {Eq <: AbstractSingleFluidMhd}
    (n == iRhoUx(Eq) + dir - 1) && return -1.0
    (n == iBx(Eq) + dir - 1) && return -1.0
    return 1.0
end

"""
    apply_body_bc!(mf, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq})

Enforce the fixed inner-body state inside all cells marked `Bit.is_body`.
"""
function apply_body_bc!(mf::AMReX.JlMultiFab, grid::FluidGrid, lev::Int, phys::AbstractPhysics{Eq}) where {Eq}
    grid.config.use_body || return nothing
    cs = grid.cell_status[lev + 1]
    body_u = _body_cons_state(phys)
    nv = nvar(Eq)
    mfi = AMReX.JlMFIter(mf, false)
    try
        while AMReX.is_valid(mfi)
            arr = AMReX.array4(mf, mfi)
            sarr = AMReX.iarray4(cs, mfi)
            ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
            @inbounds for k in az, j in ay, i in ax
                if Bit.is_body(sarr[i, j, k, 1])
                    for n in 1:nv
                        arr[i, j, k, n] = body_u[n]
                    end
                end
            end
            AMReX.next!(mfi)
        end
    finally
        AMReX.close!(mfi)
    end
    return nothing
end

@inline _body_cons_state(::ScalarPhysics) = SVector{1, Float64}(0.0)
@inline _body_cons_state(phys::MhdPhysics) = prim_to_cons_state(phys, phys.body_state)
