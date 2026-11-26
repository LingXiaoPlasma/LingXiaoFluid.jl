# Semi-Implicit Resistivity Solver via Matrix-Free Krylov.jl GMRES (matching FLX SemiImplicit.cpp)

"""
    advance_semi_implicit_resistivity!(solver::FluidSolver{Eq}, dt::Float64) -> NamedTuple

Operator-split semi-implicit magnetic diffusion step for uniform resistivity `η = phys.eta_resist`:
    (I - θ Δt η ∇²) ΔB₁ = Δt η ∇² B₁
solved matrix-free using `LinearOperators.LinearOperator` and `Krylov.gmres` with Jacobi
preconditioning, followed by Ohmic Joule heating `ΔP += (γ - 1) Δt η |∇ × B₁|²`.
"""
function advance_semi_implicit_resistivity!(solver::FluidSolver{Eq}, dt::Float64) where {Eq <: AbstractSingleFluidMhd}
    eta = solver.phys.eta_resist
    eta > 0.0 || return (iters = 0, converged = true)

    @timeit solver.timer "semi_implicit!" begin
        theta = solver.solver_cfg.semi_impl_coeff
        tol = solver.solver_cfg.semi_tol
        max_iter = solver.solver_cfg.semi_max_iter
        active = solver.grid.active_dirs
        ibx = iBx(Eq)

        # Solve on each level (level-wise semi-implicit diffusion with Dirichlet/periodic ghost BCs)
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

            # Count local true-leaf cells and build flat index map
            leaf_coords = NTuple{4, Int}[] # (fab_idx, i, j, k)
            fab_idx = 0
            AMReX.each_fab(cs_mf) do _, vbx, cs_arr
                fab_idx += 1
                rx, ry, rz = AMReX.bounds(vbx)
                @inbounds for k in rz, j in ry, i in rx
                    if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                        push!(leaf_coords, (fab_idx, i, j, k))
                    end
                end
            end
            n_cells = length(leaf_coords)
            n_cells_global = Int64(AMReX.parallel_reduce_sum_long(Int64(n_cells)))
            n_cells_global == 0 && continue
            n_dof = 3 * n_cells

            with_scratch_mf!(solver.scratch_pool, solver.grid, lev, 3, 1; init_val = 0.0) do db_mf
                function unpack_to_mf!(mf, vec::AbstractVector{Float64})
                    AMReX.set_val!(mf, 0.0)
                    idx = 0
                    f_i = 0
                    AMReX.each_fab(mf) do mfi, vbx, arr
                        f_i += 1
                        cs_arr = AMReX.iarray4(cs_mf, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        @inbounds for k in rz, j in ry, i in rx
                            if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                                arr[i, j, k, 1] = vec[idx + 1]
                                arr[i, j, k, 2] = vec[idx + 2]
                                arr[i, j, k, 3] = vec[idx + 3]
                                idx += 3
                            end
                        end
                    end
                    AMReX.fill_boundary!(mf, geom)
                    return nothing
                end

                # Compute RHS = dt * eta * Lap(B1)
                rhs = MPIDistVector(zeros(Float64, n_dof))
                fill_ghost_cells_level!(solver, lev, solver.time)
                idx = 0
                AMReX.each_fab(u_mf) do mfi, vbx, u_arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    @inbounds for k in rz, j in ry, i in rx
                        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                            for c in 0:2
                                bc = u_arr[i, j, k, ibx + c]
                                lap = 0.0
                                active[1] && (lap += (u_arr[i + 1, j, k, ibx + c] - 2.0 * bc + u_arr[i - 1, j, k, ibx + c]) * inv_dx2[1])
                                active[2] && (lap += (u_arr[i, j + 1, k, ibx + c] - 2.0 * bc + u_arr[i, j - 1, k, ibx + c]) * inv_dx2[2])
                                active[3] && (lap += (u_arr[i, j, k + 1, ibx + c] - 2.0 * bc + u_arr[i, j, k - 1, ibx + c]) * inv_dx2[3])
                                rhs[idx + c + 1] = dt * eta * lap
                            end
                            idx += 3
                        end
                    end
                end

                # Matrix-free operator y = (I - theta * dt * eta * Lap) x
                function matvec!(y::AbstractVector{Float64}, x::AbstractVector{Float64})
                    unpack_to_mf!(db_mf, x)
                    kidx = 0
                    AMReX.each_fab(db_mf) do mfi, vbx, d_arr
                        cs_arr = AMReX.iarray4(cs_mf, mfi)
                        rx, ry, rz = AMReX.bounds(vbx)
                        @inbounds for k in rz, j in ry, i in rx
                            if Bit.is_true_leaf(cs_arr[i, j, k, 1])
                                for c in 1:3
                                    vc = d_arr[i, j, k, c]
                                    lap = 0.0
                                    active[1] && (lap += (d_arr[i + 1, j, k, c] - 2.0 * vc + d_arr[i - 1, j, k, c]) * inv_dx2[1])
                                    active[2] && (lap += (d_arr[i, j + 1, k, c] - 2.0 * vc + d_arr[i, j - 1, k, c]) * inv_dx2[2])
                                    active[3] && (lap += (d_arr[i, j, k + 1, c] - 2.0 * vc + d_arr[i, j, k - 1, c]) * inv_dx2[3])
                                    y[kidx + c] = vc - theta * dt * eta * lap
                                end
                                kidx += 3
                            end
                        end
                    end
                    return y
                end

                # Diagonal Jacobi preconditioner: M^{-1} = 1 / (1 + 2 * theta * dt * eta * sum(1/dx^2))
                diag_inv = 1.0 / (1.0 + 2.0 * theta * dt * eta * (inv_dx2[1] + inv_dx2[2] + inv_dx2[3]))
                M_op = LinearOperator(Float64, n_dof, n_dof, true, true, (y, x) -> (@. y = diag_inv * x))
                A_op = LinearOperator(Float64, n_dof, n_dof, true, true, matvec!)

                sol, stats = Krylov.gmres(A_op, rhs; M = M_op, rtol = tol, atol = 1.0e-14, itmax = max_iter)
                total_iters += stats.niter
                all_conv &= stats.solved

                # Apply ΔB1 and Ohmic Joule heating
                idx = 0
                gm1 = solver.phys.gamma_m1
                AMReX.each_fab(u_mf) do mfi, vbx, u_arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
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

                            u_arr[i, j, k, ibx] += sol[idx + 1]
                            u_arr[i, j, k, ibx + 1] += sol[idx + 2]
                            u_arr[i, j, k, ibx + 2] += sol[idx + 3]
                            u_arr[i, j, k, iP(Eq)] += gm1 * dt * eta * j2
                            idx += 3
                        end
                    end
                end
            end
        end

        average_down!(solver)
        return (iters = total_iters, converged = all_conv)
    end
end
