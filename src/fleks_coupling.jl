# Native Julia Shared-Grid Coupling Interface for LingXiaoPIC.jl (MHD-AEPIC)
#
# Because LingXiaoFluid.jl and LingXiaoPIC.jl both build on AMReX.jl and share identical Bit positions (0..9, 16..17),
# a coupled MHD-PIC simulation can share one `AMReX.JlAmrCoreAllocated` mesh hierarchy with zero C++ glue!

"""
    mark_pic_region!(grid::FluidGrid, shapes; buffer_width::Real=0.0)

Mark cells inside `shapes` with `Bit.iPicActive_` (and surrounding buffer cells within
`buffer_width` with `Bit.iPicBuffer_`) across all AMR levels of `grid.cell_status`.
"""
function mark_pic_region!(
        grid::FluidGrid,
        shapes::Union{Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}};
        buffer_width::Real = 0.0,
    )
    mark_region_bits!(
        grid.cell_status, grid, shapes;
        buffer_width = buffer_width, ndim = grid.ndim,
    )
    return grid
end

function _extract_pic_coupling_fab!(
        u_arr, b_arr, m_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq},
    ) where {Eq <: AbstractSingleFluidMhd, Phys}
    has_b = has_b0(phys)
    @inbounds for k in rz, j in ry, i in rx
        b0 = has_b ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
        b_arr[i, j, k, 1] = u_arr[i, j, k, iBx(Eq)] + b0[1]
        b_arr[i, j, k, 2] = u_arr[i, j, k, iBy(Eq)] + b0[2]
        b_arr[i, j, k, 3] = u_arr[i, j, k, iBz(Eq)] + b0[3]

        rho = max(1.0e-30, u_arr[i, j, k, iRho(Eq)])
        inv_rho = 1.0 / rho
        m_arr[i, j, k, 1] = rho
        m_arr[i, j, k, 2] = u_arr[i, j, k, iRhoUx(Eq)] * inv_rho
        m_arr[i, j, k, 3] = u_arr[i, j, k, iRhoUy(Eq)] * inv_rho
        m_arr[i, j, k, 4] = u_arr[i, j, k, iRhoUz(Eq)] * inv_rho
        m_arr[i, j, k, 5] = u_arr[i, j, k, iP(Eq)]
    end
    return nothing
end

"""
    extract_pic_coupling_state!(dst_B::AMReX.JlMultiFab, dst_moments::AMReX.JlMultiFab,
                                solver::FluidSolver{Eq}, lev::Int)

Copy MHD magnetic field `(Bx, By, Bz)` and bulk fluid moments `(Rho, ux, uy, uz, P)` on level `lev`
into PIC-side cell-centered `MultiFab`s (`dst_B`: 3 comps, `dst_moments`: 5 comps) for
one-way or two-way MHD-PIC coupling on a shared `AMReX.AmrCore` grid.
"""
function extract_pic_coupling_state!(
        dst_B::AMReX.JlMultiFab, dst_moments::AMReX.JlMultiFab,
        solver::FluidSolver{Eq}, lev::Int,
    ) where {Eq <: AbstractSingleFluidMhd}
    if solver.grid.is_gpu
        return _gpu_extract_pic_coupling_state!(dst_B, dst_moments, solver, lev)
    end
    src = solver.state_new[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    phys = solver.phys

    _each_fab(src, solver.solver_cfg.use_threading, solver._tile_buf; allow_tiling = true) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        b_arr = AMReX.array4(dst_B, mfi)
        m_arr = AMReX.array4(dst_moments, mfi)
        _extract_pic_coupling_fab!(u_arr, b_arr, m_arr, rx, ry, rz, plo, dx, phys, Eq)
    end
    return nothing
end

function _inject_pic_feedback_fab!(
        u_arr, cs_arr, b_arr, m_arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        phys::Phys, ::Type{Eq}, alpha::Float64,
    ) where {Eq <: AbstractSingleFluidMhd, Phys}
    has_b = has_b0(phys)
    om = 1.0 - alpha
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_pic_active(cs_arr[i, j, k, 1]) || continue
        b0 = has_b ? eval_b0(phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
        rho = m_arr[i, j, k, 1]
        u_arr[i, j, k, iRho(Eq)] = om * u_arr[i, j, k, iRho(Eq)] + alpha * rho
        u_arr[i, j, k, iRhoUx(Eq)] = om * u_arr[i, j, k, iRhoUx(Eq)] + alpha * rho * m_arr[i, j, k, 2]
        u_arr[i, j, k, iRhoUy(Eq)] = om * u_arr[i, j, k, iRhoUy(Eq)] + alpha * rho * m_arr[i, j, k, 3]
        u_arr[i, j, k, iRhoUz(Eq)] = om * u_arr[i, j, k, iRhoUz(Eq)] + alpha * rho * m_arr[i, j, k, 4]
        u_arr[i, j, k, iBx(Eq)] = om * u_arr[i, j, k, iBx(Eq)] + alpha * (b_arr[i, j, k, 1] - b0[1])
        u_arr[i, j, k, iBy(Eq)] = om * u_arr[i, j, k, iBy(Eq)] + alpha * (b_arr[i, j, k, 2] - b0[2])
        u_arr[i, j, k, iBz(Eq)] = om * u_arr[i, j, k, iBz(Eq)] + alpha * (b_arr[i, j, k, 3] - b0[3])
        u_arr[i, j, k, iP(Eq)] = om * u_arr[i, j, k, iP(Eq)] + alpha * m_arr[i, j, k, 5]
    end
    return nothing
end

"""
    inject_pic_feedback!(solver::FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
                         src_moments::AMReX.JlMultiFab, lev::Int; alpha::Real=1.0)

Overwrite (or relax with weight `alpha`) the MHD state inside `Bit.is_pic_active` cells on
level `lev` with kinetic PIC magnetic field and fluid moments (`Rho, ux, uy, uz, P`).
"""
function inject_pic_feedback!(
        solver::FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
        src_moments::AMReX.JlMultiFab, lev::Int; alpha::Real = 1.0,
    ) where {Eq <: AbstractSingleFluidMhd}
    if solver.grid.is_gpu
        return _gpu_inject_pic_feedback!(solver, src_B, src_moments, lev, Float64(alpha))
    end
    dst = solver.state_new[lev + 1]
    cs = solver.grid.cell_status[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    phys = solver.phys
    alpha_f = Float64(alpha)

    _each_fab(dst, solver.solver_cfg.use_threading, solver._tile_buf; allow_tiling = true) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs, mfi)
        b_arr = AMReX.array4(src_B, mfi)
        m_arr = AMReX.array4(src_moments, mfi)
        _inject_pic_feedback_fab!(u_arr, cs_arr, b_arr, m_arr, rx, ry, rz, plo, dx, phys, Eq, alpha_f)
    end
    return nothing
end
