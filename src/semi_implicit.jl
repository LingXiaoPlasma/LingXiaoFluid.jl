# Semi-Implicit Resistivity Solver
# Supports both matrix-free Krylov.jl GMRES (via LingXiaoFluidKrylovExt) and
# multi-level AMReX MLMG (MLABecLaplacian) for uniform, Spitzer, and anomalous models.

struct _MatrixFreeOp{F}
    n::Int
    f!::F
end

Base.size(op::_MatrixFreeOp) = (op.n, op.n)
Base.size(op::_MatrixFreeOp, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::_MatrixFreeOp) = Float64
LinearAlgebra.mul!(y::AbstractVector, op::_MatrixFreeOp, x::AbstractVector) = op.f!(y, x)

function _krylov_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoFluid.$fn` requires `Krylov` (`using Krylov`) to load `LingXiaoFluidKrylovExt`.",
        ),
    )
end

@noinline function _krylov_gmres_workspace(n::Int, b)
    ext = Base.get_extension(LingXiaoFluid, :LingXiaoFluidKrylovExt)
    ext === nothing && _krylov_ext_missing("advance_implicit! / semi-implicit GMRES")
    return ext._create_gmres_workspace(n, b)
end

@noinline function _krylov_gmres_solve!(
        sol_out, A_op, b;
        ws = nothing, M = I, N = I,
        rtol::Float64 = 1.0e-6, atol::Float64 = 1.0e-12, itmax::Int = 100,
    )::Tuple{Int, Bool}
    ext = Base.get_extension(LingXiaoFluid, :LingXiaoFluidKrylovExt)
    ext === nothing && _krylov_ext_missing("advance_implicit! / semi-implicit GMRES")
    return ext._gmres_solve!(
        sol_out, A_op, b;
        ws = ws, M = M, N = N, rtol = rtol, atol = atol, itmax = itmax,
    )
end

@inline _vec_data(v::MPIDistVector) = v.data
@inline _vec_data(v::Vector{Float64}) = v
@inline _vec_data(v::AbstractVector{Float64}) = v

function _count_true_leaf_fab(cs_arr, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int})::Int
    cnt = 0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) && (cnt += 1)
    end
    return cnt
end

function _count_true_leaf_cells(cs_mf::AMReX.JliMultiFab)::Int
    cnt = Ref(0)
    AMReX.each_fab(cs_mf; tiling = false) do _, vbx, cs_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cnt[] += _count_true_leaf_fab(cs_arr, rx, ry, rz)
    end
    return cnt[]
end

@inline function _bc_to_linop(bc::OuterBCType)::AMReX.LinOpBCType
    bc == BC_PERIODIC && return AMReX.LOPeriodic
    (bc == BC_FIXED || bc == BC_INFLOW) && return AMReX.LODirichlet
    return AMReX.LONeumann
end

function _compute_cell_eta_level!(
        eta_mf::AMReX.JlMultiFab, u_mf::AMReX.JlMultiFab,
        grid::FluidGrid, lev::Int, phys::MhdPhysics{Eq},
    ) where {Eq}
    geom = AMReX.geometry(grid, lev)
    active = grid.active_dirs
    inv_dx = AMReX.inv_cell_size(grid, lev)
    ix = active[1] ? 0.5 * inv_dx[1] : 0.0
    iy = active[2] ? 0.5 * inv_dx[2] : 0.0
    iz = active[3] ? 0.5 * inv_dx[3] : 0.0
    irho = iRho(Eq)
    ip = iP(Eq)
    ibx = iBx(Eq)
    rmodel = phys.resistivity_model

    AMReX.each_fab(eta_mf; tiling = false) do mfi, vbx, e_arr
        u_arr = AMReX.array4(u_mf, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            rho = max(1.0e-30, u_arr[i, j, k, irho])
            p = max(1.0e-30, u_arr[i, j, k, ip])
            dBz_dy = active[2] ? (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * iy : 0.0
            dBy_dz = active[3] ? (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * iz : 0.0
            dBx_dz = active[3] ? (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * iz : 0.0
            dBz_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * ix : 0.0
            dBy_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * ix : 0.0
            dBx_dy = active[2] ? (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * iy : 0.0
            jmag = hypot(dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
            e_arr[i, j, k, 1] = eval_resistivity(rmodel, rho, p, jmag)
        end
    end
    AMReX.fill_boundary!(eta_mf, geom)

    p1, p2, p3 = grid.config.is_periodic
    if !(p1 && p2 && p3)
        dlo = grid.domain_lo[lev + 1]
        dhi = grid.domain_hi[lev + 1]
        lo1 = p1 ? typemin(Int) : dlo[1]; hi1 = p1 ? typemax(Int) : dhi[1]
        lo2 = p2 ? typemin(Int) : dlo[2]; hi2 = p2 ? typemax(Int) : dhi[2]
        lo3 = p3 ? typemin(Int) : dlo[3]; hi3 = p3 ? typemax(Int) : dhi[3]
        AMReX.each_fab(eta_mf; tiling = false) do _, vbx, e_arr
            rx, ry, rz = AMReX.bounds(vbx)
            r1a, r1b = first(rx), last(rx)
            r2a, r2b = first(ry), last(ry)
            r3a, r3b = first(rz), last(rz)
            @inbounds for k in (r3a - 1):(r3b + 1), j in (r2a - 1):(r2b + 1), i in (r1a - 1):(r1b + 1)
                (i in rx && j in ry && k in rz) && continue
                if i < lo1 || i > hi1 || j < lo2 || j > hi2 || k < lo3 || k > hi3
                    e_arr[i, j, k, 1] = e_arr[clamp(i, r1a, r1b), clamp(j, r2a, r2b), clamp(k, r3a, r3b), 1]
                end
            end
        end
    end
    return nothing
end

function _unpack_db_fab!(
        d_arr, cs_arr, vec_data::AbstractVector{Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int}, idx::Int,
    )::Int
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            d_arr[i, j, k, 1] = vec_data[idx + 1]
            d_arr[i, j, k, 2] = vec_data[idx + 2]
            d_arr[i, j, k, 3] = vec_data[idx + 3]
            idx += 3
        end
    end
    return idx
end

function _compute_var_resist_rhs_and_diag_fab!(
        rhs_data::AbstractVector{Float64}, inv_diag_data::AbstractVector{Float64},
        u_arr, eta_arr, cs_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ibx::Int, active::NTuple{3, Bool}, inv_dx2::NTuple{3, Float64},
        dt::Float64, theta_dt::Float64, idx::Int,
    )::Int
    ax1, ax2, ax3 = active
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            ec = eta_arr[i, j, k, 1]
            ex_p = ax1 ? 0.5 * (ec + eta_arr[i + 1, j, k, 1]) * inv_dx2[1] : 0.0
            ex_m = ax1 ? 0.5 * (ec + eta_arr[i - 1, j, k, 1]) * inv_dx2[1] : 0.0
            ey_p = ax2 ? 0.5 * (ec + eta_arr[i, j + 1, k, 1]) * inv_dx2[2] : 0.0
            ey_m = ax2 ? 0.5 * (ec + eta_arr[i, j - 1, k, 1]) * inv_dx2[2] : 0.0
            ez_p = ax3 ? 0.5 * (ec + eta_arr[i, j, k + 1, 1]) * inv_dx2[3] : 0.0
            ez_m = ax3 ? 0.5 * (ec + eta_arr[i, j, k - 1, 1]) * inv_dx2[3] : 0.0
            d_inv = 1.0 / (1.0 + theta_dt * (ex_p + ex_m + ey_p + ey_m + ez_p + ez_m))

            for c in 0:2
                bc = u_arr[i, j, k, ibx + c]
                divf = 0.0
                ax1 && (divf += ex_p * (u_arr[i + 1, j, k, ibx + c] - bc) - ex_m * (bc - u_arr[i - 1, j, k, ibx + c]))
                ax2 && (divf += ey_p * (u_arr[i, j + 1, k, ibx + c] - bc) - ey_m * (bc - u_arr[i, j - 1, k, ibx + c]))
                ax3 && (divf += ez_p * (u_arr[i, j, k + 1, ibx + c] - bc) - ez_m * (bc - u_arr[i, j, k - 1, ibx + c]))
                rhs_data[idx + c + 1] = dt * divf
                inv_diag_data[idx + c + 1] = d_inv
            end
            idx += 3
        end
    end
    return idx
end

function _resist_var_matvec_fab!(
        y_data::AbstractVector{Float64}, d_arr, eta_arr, cs_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        active::NTuple{3, Bool}, inv_dx2::NTuple{3, Float64},
        theta_dt::Float64, idx::Int,
    )::Int
    ax1, ax2, ax3 = active
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            ec = eta_arr[i, j, k, 1]
            ex_p = ax1 ? 0.5 * (ec + eta_arr[i + 1, j, k, 1]) * inv_dx2[1] : 0.0
            ex_m = ax1 ? 0.5 * (ec + eta_arr[i - 1, j, k, 1]) * inv_dx2[1] : 0.0
            ey_p = ax2 ? 0.5 * (ec + eta_arr[i, j + 1, k, 1]) * inv_dx2[2] : 0.0
            ey_m = ax2 ? 0.5 * (ec + eta_arr[i, j - 1, k, 1]) * inv_dx2[2] : 0.0
            ez_p = ax3 ? 0.5 * (ec + eta_arr[i, j, k + 1, 1]) * inv_dx2[3] : 0.0
            ez_m = ax3 ? 0.5 * (ec + eta_arr[i, j, k - 1, 1]) * inv_dx2[3] : 0.0

            for c in 1:3
                vc = d_arr[i, j, k, c]
                divf = 0.0
                ax1 && (divf += ex_p * (d_arr[i + 1, j, k, c] - vc) - ex_m * (vc - d_arr[i - 1, j, k, c]))
                ax2 && (divf += ey_p * (d_arr[i, j + 1, k, c] - vc) - ey_m * (vc - d_arr[i, j - 1, k, c]))
                ax3 && (divf += ez_p * (d_arr[i, j, k + 1, c] - vc) - ez_m * (vc - d_arr[i, j, k - 1, c]))
                y_data[idx + c] = vc - theta_dt * divf
            end
            idx += 3
        end
    end
    return idx
end

function _apply_resist_vec_update_fab!(
        u_arr, eta_arr, cs_arr, sol_data::AbstractVector{Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ibx::Int, ip::Int, active::NTuple{3, Bool}, inv_dx::NTuple{3, Float64},
        gm1_dt::Float64, idx::Int,
    )::Int
    # Pass 1: Ohmic heating from B^n before updating B (avoids in-place stencil race)
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            dBz_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * inv_dx[2] : 0.0
            dBy_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * inv_dx[3] : 0.0
            dBx_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * inv_dx[3] : 0.0
            dBz_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * inv_dx[1] : 0.0
            dBy_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * inv_dx[1] : 0.0
            dBx_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * inv_dx[2] : 0.0
            jx = dBz_dy - dBy_dz
            jy = dBx_dz - dBz_dx
            jz = dBy_dx - dBx_dy
            j2 = jx * jx + jy * jy + jz * jz
            u_arr[i, j, k, ip] += gm1_dt * eta_arr[i, j, k, 1] * j2
        end
    end
    # Pass 2: Apply magnetic diffusion increment ΔB₁
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            u_arr[i, j, k, ibx] += sol_data[idx + 1]
            u_arr[i, j, k, ibx + 1] += sol_data[idx + 2]
            u_arr[i, j, k, ibx + 2] += sol_data[idx + 3]
            idx += 3
        end
    end
    return idx
end

function _semi_implicit_gmres!(solver::FluidSolver{Eq}, dt::Float64) where {Eq <: AbstractSingleFluidMhd}
    if solver.grid.is_gpu
        return _gpu_semi_implicit_gmres!(solver, dt)
    end
    theta = solver.solver_cfg.semi_impl_coeff
    tol = solver.solver_cfg.semi_tol
    max_iter = solver.solver_cfg.semi_max_iter
    active = solver.grid.active_dirs
    ibx = iBx(Eq)
    ip = iP(Eq)
    theta_dt = theta * dt
    gm1_dt = solver.phys.gamma_m1 * dt

    total_iters = 0
    all_conv = true

    for lev in 0:(n_levels(solver.grid) - 1)
        u_mf = solver.state_new[lev + 1]
        cs_mf = solver.grid.cell_status[lev + 1]
        geom = AMReX.geometry(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        inv_dx2 = (
            active[1] ? inv_dx[1]^2 : 0.0,
            active[2] ? inv_dx[2]^2 : 0.0,
            active[3] ? inv_dx[3]^2 : 0.0,
        )

        n_cells = _count_true_leaf_cells(cs_mf)
        n_cells_global = Int64(AMReX.parallel_reduce_sum_long(Int64(n_cells)))
        n_cells_global == 0 && continue
        n_dof = 3 * n_cells

        lev_iters, lev_conv = with_scratch_mf!(solver.scratch_pool, solver.grid, lev, 1, 1; init_val = 0.0) do eta_mf
            fill_ghost_cells_level!(solver, lev, solver.time)
            _compute_cell_eta_level!(eta_mf, u_mf, solver.grid, lev, solver.phys)

            with_scratch_mf!(solver.scratch_pool, solver.grid, lev, 3, 1; init_val = 0.0) do db_mf
                idx_ref = Ref(0)

                function unpack_to_mf!(mf, vec::AbstractVector{Float64})
                    AMReX.set_val!(mf, 0.0)
                    vdata = _vec_data(vec)
                    idx_ref[] = 0
                    AMReX.each_fab(mf; tiling = false) do mfi, vbx, arr
                        cs_arr = AMReX.iarray4(cs_mf, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        idx_ref[] = _unpack_db_fab!(arr, cs_arr, vdata, rx, ry, rz, idx_ref[])
                    end
                    AMReX.fill_boundary!(mf, geom)
                    return nothing
                end

                rhs = MPIDistVector(zeros(Float64, n_dof))
                inv_diag = zeros(Float64, n_dof)
                rhs_data = _vec_data(rhs)
                idx_ref[] = 0
                AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    e_arr = AMReX.array4(eta_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _compute_var_resist_rhs_and_diag_fab!(
                        rhs_data, inv_diag, u_arr, e_arr, cs_arr,
                        rx, ry, rz, ibx, active, inv_dx2, dt, theta_dt, idx_ref[],
                    )
                end

                function matvec!(y::AbstractVector{Float64}, x::AbstractVector{Float64})
                    unpack_to_mf!(db_mf, x)
                    y_data = _vec_data(y)
                    idx_ref[] = 0
                    AMReX.each_fab(db_mf; tiling = false) do mfi, vbx, d_arr
                        cs_arr = AMReX.iarray4(cs_mf, mfi)
                        e_arr = AMReX.array4(eta_mf, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        idx_ref[] = _resist_var_matvec_fab!(
                            y_data, d_arr, e_arr, cs_arr, rx, ry, rz,
                            active, inv_dx2, theta_dt, idx_ref[],
                        )
                    end
                    return y
                end

                M_op = _MatrixFreeOp(n_dof, (y, x) -> (@. y = inv_diag * x))
                A_op = _MatrixFreeOp(n_dof, matvec!)

                sol = MPIDistVector(zeros(Float64, n_dof))
                ws = _krylov_gmres_workspace(n_dof, rhs)
                niter, solved = _krylov_gmres_solve!(
                    sol, A_op, rhs;
                    ws = ws, M = M_op, rtol = tol, atol = 1.0e-14, itmax = max_iter,
                )
                sol_data = _vec_data(sol)

                idx_ref[] = 0
                AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    e_arr = AMReX.array4(eta_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _apply_resist_vec_update_fab!(
                        u_arr, e_arr, cs_arr, sol_data, rx, ry, rz,
                        ibx, ip, active, inv_dx, gm1_dt, idx_ref[],
                    )
                end

                return (niter, solved)
            end
        end
        total_iters += lev_iters
        all_conv &= lev_conv
    end

    average_down!(solver)
    return (iters = total_iters, converged = all_conv)
end

function _semi_implicit_mlmg!(solver::FluidSolver{Eq}, dt::Float64) where {Eq <: AbstractSingleFluidMhd}
    if solver.grid.is_gpu
        return _gpu_semi_implicit_mlmg!(solver, dt)
    end
    grid = solver.grid
    nlev = n_levels(grid)
    theta = solver.solver_cfg.semi_impl_coeff
    tol = solver.solver_cfg.semi_tol
    max_iter = solver.solver_cfg.semi_max_iter
    active = grid.active_dirs
    ibx = iBx(Eq)
    ip = iP(Eq)
    gm1_dt = solver.phys.gamma_m1 * dt

    fill_ghost_cells!(solver, solver.time)

    eta_mfs = AMReX.JlMultiFabAllocated[]
    beta_faces = NTuple{3, AMReX.JlMultiFabAllocated}[]
    sol_mfs = AMReX.JlMultiFabAllocated[]
    rhs_mfs = AMReX.JlMultiFabAllocated[]
    db_mfs = AMReX.JlMultiFabAllocated[]
    pool = solver.scratch_pool
    all_conv = true

    try
        for lev in 0:(nlev - 1)
            u_mf = solver.state_new[lev + 1]
            eta_mf = AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 1; init_val = 0.0)
            _compute_cell_eta_level!(eta_mf, u_mf, grid, lev, solver.phys)
            push!(eta_mfs, eta_mf)

            bfx = AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 0; dirs = (true, false, false), init_val = 0.0)
            bfy = AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 0; dirs = (false, true, false), init_val = 0.0)
            bfz = AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 0; dirs = (false, false, true), init_val = 0.0)
            if active[1]
                AMReX.each_fab(bfx; tiling = false) do mfi, vbx, bx_arr
                    e_arr = AMReX.array4(eta_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        bx_arr[i, j, k, 1] = 0.5 * (e_arr[i - 1, j, k, 1] + e_arr[i, j, k, 1])
                    end
                end
            end
            if active[2]
                AMReX.each_fab(bfy; tiling = false) do mfi, vbx, by_arr
                    e_arr = AMReX.array4(eta_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        by_arr[i, j, k, 1] = 0.5 * (e_arr[i, j - 1, k, 1] + e_arr[i, j, k, 1])
                    end
                end
            end
            if active[3]
                AMReX.each_fab(bfz; tiling = false) do mfi, vbx, bz_arr
                    e_arr = AMReX.array4(eta_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        bz_arr[i, j, k, 1] = 0.5 * (e_arr[i, j, k - 1, 1] + e_arr[i, j, k, 1])
                    end
                end
            end
            push!(beta_faces, (bfx, bfy, bfz))
            push!(sol_mfs, AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 1; init_val = 0.0))
            push!(rhs_mfs, AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 1, 0; init_val = 0.0))
            push!(db_mfs, AMReX.checkout_scratch_mf!(pool, grid.amr, lev, 3, 0; init_val = 0.0))
        end

        bc = solver.bc_cfg
        p1, p2, p3 = grid.config.is_periodic
        lo_bc = (
            p1 ? AMReX.LOPeriodic : _bc_to_linop(bc.xlo),
            p2 ? AMReX.LOPeriodic : _bc_to_linop(bc.ylo),
            p3 ? AMReX.LOPeriodic : _bc_to_linop(bc.zlo),
        )
        hi_bc = (
            p1 ? AMReX.LOPeriodic : _bc_to_linop(bc.xhi),
            p2 ? AMReX.LOPeriodic : _bc_to_linop(bc.yhi),
            p3 ? AMReX.LOPeriodic : _bc_to_linop(bc.zhi),
        )

        op = AMReX.MLABecLaplacian(grid.amr; ncomp = 1)
        AMReX.set_domain_bc!(op, lo_bc, hi_bc)
        AMReX.set_scalars!(op, 1.0, theta * dt)
        for lev in 0:(nlev - 1)
            AMReX.set_a_coeffs!(op, lev, 1.0)
            AMReX.set_b_coeffs!(op, lev, beta_faces[lev + 1])
            AMReX.set_level_bc!(op, lev, nothing)
        end
        mlmg = AMReX.MLMG(op; verbose = 0, max_iter = max_iter)

        GC.@preserve op begin
            for c in 0:2
                for lev in 0:(nlev - 1)
                    u_mf = solver.state_new[lev + 1]
                    eta_mf = eta_mfs[lev + 1]
                    r_mf = rhs_mfs[lev + 1]
                    AMReX.set_val!(sol_mfs[lev + 1], 0.0)
                    inv_dx = AMReX.inv_cell_size(grid, lev)
                    inv_dx2 = (
                        active[1] ? inv_dx[1]^2 : 0.0,
                        active[2] ? inv_dx[2]^2 : 0.0,
                        active[3] ? inv_dx[3]^2 : 0.0,
                    )
                    AMReX.each_fab(r_mf; tiling = false) do mfi, vbx, r_arr
                        u_arr = AMReX.array4(u_mf, mfi)
                        e_arr = AMReX.array4(eta_mf, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        ax1, ax2, ax3 = active
                        @inbounds for k in rz, j in ry, i in rx
                            ec = e_arr[i, j, k, 1]
                            bc_v = u_arr[i, j, k, ibx + c]
                            divf = 0.0
                            if ax1
                                ep = 0.5 * (ec + e_arr[i + 1, j, k, 1]) * inv_dx2[1]
                                em = 0.5 * (ec + e_arr[i - 1, j, k, 1]) * inv_dx2[1]
                                divf += ep * (u_arr[i + 1, j, k, ibx + c] - bc_v) - em * (bc_v - u_arr[i - 1, j, k, ibx + c])
                            end
                            if ax2
                                ep = 0.5 * (ec + e_arr[i, j + 1, k, 1]) * inv_dx2[2]
                                em = 0.5 * (ec + e_arr[i, j - 1, k, 1]) * inv_dx2[2]
                                divf += ep * (u_arr[i, j + 1, k, ibx + c] - bc_v) - em * (bc_v - u_arr[i, j - 1, k, ibx + c])
                            end
                            if ax3
                                ep = 0.5 * (ec + e_arr[i, j, k + 1, 1]) * inv_dx2[3]
                                em = 0.5 * (ec + e_arr[i, j, k - 1, 1]) * inv_dx2[3]
                                divf += ep * (u_arr[i, j, k + 1, ibx + c] - bc_v) - em * (bc_v - u_arr[i, j, k - 1, ibx + c])
                            end
                            r_arr[i, j, k, 1] = dt * divf
                        end
                    end
                end
                res_norm = AMReX.solve!(mlmg, sol_mfs, rhs_mfs; reltol = tol, abstol = 1.0e-14)
                all_conv &= isfinite(res_norm)
                for lev in 0:(nlev - 1)
                    AMReX.copy_from!(db_mfs[lev + 1], sol_mfs[lev + 1], 0, c, 1, 0)
                end
            end
        end

        for lev in 0:(nlev - 1)
            u_mf = solver.state_new[lev + 1]
            eta_mf = eta_mfs[lev + 1]
            db_mf = db_mfs[lev + 1]
            inv_dx = AMReX.inv_cell_size(grid, lev)
            ix = active[1] ? 0.5 * inv_dx[1] : 0.0
            iy = active[2] ? 0.5 * inv_dx[2] : 0.0
            iz = active[3] ? 0.5 * inv_dx[3] : 0.0
            AMReX.each_fab(u_mf; tiling = false) do mfi, vbx, u_arr
                e_arr = AMReX.array4(eta_mf, mfi)
                d_arr = AMReX.array4(db_mf, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                # Pass 1: Ohmic heating from B^n before updating B
                @inbounds for k in rz, j in ry, i in rx
                    dBz_dy = active[2] ? (u_arr[i, j + 1, k, ibx + 2] - u_arr[i, j - 1, k, ibx + 2]) * iy : 0.0
                    dBy_dz = active[3] ? (u_arr[i, j, k + 1, ibx + 1] - u_arr[i, j, k - 1, ibx + 1]) * iz : 0.0
                    dBx_dz = active[3] ? (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx]) * iz : 0.0
                    dBz_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 2] - u_arr[i - 1, j, k, ibx + 2]) * ix : 0.0
                    dBy_dx = active[1] ? (u_arr[i + 1, j, k, ibx + 1] - u_arr[i - 1, j, k, ibx + 1]) * ix : 0.0
                    dBx_dy = active[2] ? (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx]) * iy : 0.0
                    jx = dBz_dy - dBy_dz
                    jy = dBx_dz - dBz_dx
                    jz = dBy_dx - dBx_dy
                    j2 = jx * jx + jy * jy + jz * jz
                    u_arr[i, j, k, ip] += gm1_dt * e_arr[i, j, k, 1] * j2
                end
                # Pass 2: Apply ΔB₁
                @inbounds for k in rz, j in ry, i in rx
                    u_arr[i, j, k, ibx] += d_arr[i, j, k, 1]
                    u_arr[i, j, k, ibx + 1] += d_arr[i, j, k, 2]
                    u_arr[i, j, k, ibx + 2] += d_arr[i, j, k, 3]
                end
            end
        end
    finally
        for i in eachindex(eta_mfs)
            AMReX.release_scratch_mf!(pool, eta_mfs[i], i - 1, 1, 1)
        end
        for i in eachindex(beta_faces)
            bfx, bfy, bfz = beta_faces[i]
            AMReX.release_scratch_mf!(pool, bfx, i - 1, 1, 0; dirs = (true, false, false))
            AMReX.release_scratch_mf!(pool, bfy, i - 1, 1, 0; dirs = (false, true, false))
            AMReX.release_scratch_mf!(pool, bfz, i - 1, 1, 0; dirs = (false, false, true))
        end
        for i in eachindex(sol_mfs)
            AMReX.release_scratch_mf!(pool, sol_mfs[i], i - 1, 1, 1)
        end
        for i in eachindex(rhs_mfs)
            AMReX.release_scratch_mf!(pool, rhs_mfs[i], i - 1, 1, 0)
        end
        for i in eachindex(db_mfs)
            AMReX.release_scratch_mf!(pool, db_mfs[i], i - 1, 3, 0)
        end
    end

    average_down!(solver)
    return (iters = 3, converged = all_conv)
end

"""
    advance_semi_implicit_resistivity!(solver::FluidSolver{Eq}, dt::Float64) -> NamedTuple

Operator-split semi-implicit magnetic diffusion step for uniform or variable resistivity
`η(ρ, P, |J|)`:
    (I - θ Δt ∇ ⋅ (η ∇)) ΔB₁ = Δt ∇ ⋅ (η ∇ B₁)
Dispatches to matrix-free `Krylov.gmres` (`solver_cfg.semi_impl_solver == :gmres`) or
multi-level AMReX `MLABecLaplacian` + `MLMG` (`:mlmg`), followed by Ohmic heating
`ΔP += (γ - 1) Δt η |∇ × B₁|²`.
"""
function advance_semi_implicit_resistivity!(solver::FluidSolver{Eq}, dt::Float64) where {Eq <: AbstractSingleFluidMhd}
    has_resistivity(solver.phys.resistivity_model) || return (iters = 0, converged = true)

    @timeit solver.timer "semi_implicit!" begin
        return _with_gpu_stream(solver.grid; sync_on_exit = false) do
            if solver.solver_cfg.semi_impl_solver === :mlmg
                return _semi_implicit_mlmg!(solver, dt)
            else
                return _semi_implicit_gmres!(solver, dt)
            end
        end
    end
end
