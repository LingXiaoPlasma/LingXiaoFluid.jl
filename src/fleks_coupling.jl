# Native Julia Shared-Grid Coupling Interface for LingXiaoPIC.jl (MHD-AEPIC)
#
# Because LingXiaoFluid.jl and LingXiaoPIC.jl both build on AMReX.jl and share identical Bit positions (0..9, 16..17),
# a coupled MHD-PIC simulation can share one `AMReX.JlAmrCoreAllocated` mesh hierarchy with zero C++ glue!

"""
    mark_pic_region!(grid::FluidGrid, shapes::AbstractVector{<:AbstractGeoShape}; buffer_width::Float64=0.0)

Mark cells inside `shapes` with `Bit.iPicActive_` (and surrounding buffer cells within
`buffer_width` with `Bit.iPicBuffer_`) across all AMR levels of `grid.cell_status`.
"""
function mark_pic_region!(
        grid::FluidGrid, shapes::AbstractVector{<:AbstractGeoShape};
        buffer_width::Float64 = 0.0,
    )
    for lev in 0:(n_levels(grid) - 1)
        cs = grid.cell_status[lev + 1]
        plo = AMReX.prob_lo(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                s = Bit.remove_pic_buffer(Bit.remove_pic_active(arr[i, j, k, 1]))
                xc, yc, zc = cell_center(plo, dx, i, j, k)
                in_pic = false
                for sh in shapes
                    if contains_point(sh, xc, yc, zc)
                        in_pic = true
                        break
                    end
                end
                if in_pic
                    s = Bit.set_pic_active(s)
                elseif buffer_width > 0.0
                    # Check expanded box if BoxShape
                    for sh in shapes
                        if sh isa BoxShape
                            exp_sh = BoxShape(
                                (sh.lo[1] - buffer_width, sh.lo[2] - buffer_width, sh.lo[3] - buffer_width),
                                (sh.hi[1] + buffer_width, sh.hi[2] + buffer_width, sh.hi[3] + buffer_width),
                            )
                            if contains_point(exp_sh, xc, yc, zc)
                                s = Bit.set_pic_buffer(s)
                                break
                            end
                        end
                    end
                end
                arr[i, j, k, 1] = s
            end
        end
        AMReX.fill_boundary!(cs, AMReX.geometry(grid, lev))
    end
    return grid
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
    src = solver.state_new[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    has_b = has_b0(solver.phys)

    mfi = AMReX.JlMFIter(src, false)
    try
        while AMReX.is_valid(mfi)
            vbx = AMReX.valid_box(mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            u_arr = AMReX.array4(src, mfi)
            b_arr = AMReX.array4(dst_B, mfi)
            m_arr = AMReX.array4(dst_moments, mfi)
            @inbounds for k in rz, j in ry, i in rx
                b0 = has_b ? eval_b0(solver.phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
                b_arr[i, j, k, 1] = u_arr[i, j, k, iBx(Eq)] + b0[1]
                b_arr[i, j, k, 2] = u_arr[i, j, k, iBy(Eq)] + b0[2]
                b_arr[i, j, k, 3] = u_arr[i, j, k, iBz(Eq)] + b0[3]

                rho = max(1.0e-30, u_arr[i, j, k, iRho(Eq)])
                m_arr[i, j, k, 1] = rho
                m_arr[i, j, k, 2] = u_arr[i, j, k, iRhoUx(Eq)] / rho
                m_arr[i, j, k, 3] = u_arr[i, j, k, iRhoUy(Eq)] / rho
                m_arr[i, j, k, 4] = u_arr[i, j, k, iRhoUz(Eq)] / rho
                m_arr[i, j, k, 5] = u_arr[i, j, k, iP(Eq)]
            end
            AMReX.next!(mfi)
        end
    finally
        AMReX.close!(mfi)
    end
    return nothing
end

"""
    inject_pic_feedback!(solver::FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
                         src_moments::AMReX.JlMultiFab, lev::Int; alpha::Float64=1.0)

Overwrite (or relax with weight `alpha`) the MHD state inside `Bit.is_pic_active` cells on
level `lev` with kinetic PIC magnetic field and fluid moments (`Rho, ux, uy, uz, P`).
"""
function inject_pic_feedback!(
        solver::FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
        src_moments::AMReX.JlMultiFab, lev::Int; alpha::Float64 = 1.0,
    ) where {Eq <: AbstractSingleFluidMhd}
    dst = solver.state_new[lev + 1]
    cs = solver.grid.cell_status[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    has_b = has_b0(solver.phys)
    om = 1.0 - alpha

    mfi = AMReX.JlMFIter(dst, false)
    try
        while AMReX.is_valid(mfi)
            vbx = AMReX.valid_box(mfi)
            rx, ry, rz = AMReX.bounds(vbx)
            u_arr = AMReX.array4(dst, mfi)
            cs_arr = AMReX.iarray4(cs, mfi)
            b_arr = AMReX.array4(src_B, mfi)
            m_arr = AMReX.array4(src_moments, mfi)
            @inbounds for k in rz, j in ry, i in rx
                Bit.is_pic_active(cs_arr[i, j, k, 1]) || continue
                b0 = has_b ? eval_b0(solver.phys, cell_center(plo, dx, i, j, k)...) : (0.0, 0.0, 0.0)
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
            AMReX.next!(mfi)
        end
    finally
        AMReX.close!(mfi)
    end
    return nothing
end
