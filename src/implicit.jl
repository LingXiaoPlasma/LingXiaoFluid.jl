# Matrix-Free Fully Implicit Backward-Euler Newton-GMRES Solver (matching FLX Implicit.cpp)

function _pack_state_fab!(
        vec_data::AbstractVector{Float64}, arr, cs_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{NV}, idx::Int,
    )::Int where {NV}
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            for n in 1:NV
                vec_data[idx + n] = arr[i, j, k, n]
            end
            idx += NV
        end
    end
    return idx
end

function _unpack_state_fab!(
        arr, cs_arr, vec_data::AbstractVector{Float64},
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        ::Val{NV}, idx::Int,
    )::Int where {NV}
    @inbounds for k in rz, j in ry, i in rx
        if Bit.is_true_leaf(cs_arr[i, j, k, 1])
            for n in 1:NV
                arr[i, j, k, n] = vec_data[idx + n]
            end
            idx += NV
        end
    end
    return idx
end

"""
    advance_implicit!(solver::FluidSolver{Eq}, dt::Float64) -> NamedTuple

Advance the fluid state by `dt` using a matrix-free Backward Euler Newton-Krylov
(`Krylov.gmres`) scheme:
    G(U) = U - Uⁿ - θ Δt R(U) = 0
where the Jacobian-vector product `J v` is approximated via Fréchet finite differences of
the spatial residual `R(U)` (`compute_fluxes!` + cell residual).
"""
function advance_implicit!(solver::FluidSolver{Eq}, dt::Float64) where {Eq}
    @timeit solver.timer "advance_implicit!" begin
        nlev = n_levels(solver.grid)
        nv = nvar(Eq)
        nv_val = Val(nv)
        theta = solver.solver_cfg.impl_coeff
        tol = solver.solver_cfg.impl_tol
        max_gmres = solver.solver_cfg.impl_max_iter
        max_newton = max(1, solver.solver_cfg.max_iter_newton)
        eps_fd = 1.0e-7

        # Save U^n
        for lev in 0:(nlev - 1)
            AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
        end

        # Pack / unpack helpers across all true-leaf cells of all levels
        n_cells = 0
        for lev in 0:(nlev - 1)
            n_cells += _count_true_leaf_cells(solver.grid.cell_status[lev + 1])
        end
        n_dof = n_cells * nv
        idx_ref = Ref(0)

        function pack_state!(vec::AbstractVector{Float64}, mfs)
            vdata = _vec_data(vec)
            idx_ref[] = 0
            for lev in 0:(nlev - 1)
                cs_mf = solver.grid.cell_status[lev + 1]
                AMReX.each_fab(mfs[lev + 1]) do mfi, vbx, arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _pack_state_fab!(vdata, arr, cs_arr, rx, ry, rz, nv_val, idx_ref[])
                end
            end
            return vec
        end

        function unpack_state!(mfs, vec::AbstractVector{Float64})
            vdata = _vec_data(vec)
            idx_ref[] = 0
            for lev in 0:(nlev - 1)
                cs_mf = solver.grid.cell_status[lev + 1]
                AMReX.each_fab(mfs[lev + 1]) do mfi, vbx, arr
                    cs_arr = AMReX.iarray4(cs_mf, mfi)
                    rx, ry, rz = AMReX.bounds(vbx)
                    idx_ref[] = _unpack_state_fab!(arr, cs_arr, vdata, rx, ry, rz, nv_val, idx_ref[])
                end
            end
            average_down!(solver)
            return nothing
        end

        # Evaluate spatial RHS R(U) via a single 1-stage explicit step with unit dt_probe
        dt_probe = 1.0e-8
        stage1 = StageInfo(1, 1, true, true)
        u_probe = MPIDistVector(zeros(Float64, n_dof))

        function eval_rhs!(rhs_out::AbstractVector{Float64}, u_vec::AbstractVector{Float64})
            unpack_state!(solver.state_new, u_vec)
            # Copy to state_old temporarily so update_cells! computes u_vec + dt_probe * R(u_vec)
            for lev in 0:(nlev - 1)
                AMReX.copy_from!(solver.state_old[lev + 1], solver.state_new[lev + 1], 0, 0, nv, 0)
            end
            fill_ghost_cells!(solver, solver.time + dt)
            compute_fluxes!(solver)
            replace_coarse_fluxes!(solver)
            update_cells!(solver, dt_probe, stage1)
            pack_state!(u_probe, solver.state_new)
            @. rhs_out = (u_probe - u_vec) / dt_probe
            return rhs_out
        end

        u_old_vec = pack_state!(MPIDistVector(zeros(Float64, n_dof)), solver.state_old)
        u_cur = copy(u_old_vec)
        r_cur = MPIDistVector(zeros(Float64, n_dof))
        r_pert = MPIDistVector(zeros(Float64, n_dof))
        u_pert = MPIDistVector(zeros(Float64, n_dof))
        g_vec = MPIDistVector(zeros(Float64, n_dof))

        total_gmres = 0
        converged = true

        for _ in 1:max_newton
            eval_rhs!(r_cur, u_cur)
            @. g_vec = -(u_cur - u_old_vec - theta * dt * r_cur)
            gnorm = norm(g_vec)
            gnorm < 1.0e-12 && break

            u_cur_scale = max(1.0, norm(u_cur))
            du, stats = let u_cur_scale = u_cur_scale
                function jv!(y::AbstractVector{Float64}, v::AbstractVector{Float64})
                    vnorm = norm(v)
                    if vnorm == 0.0
                        fill!(y, 0.0)
                        return y
                    end
                    eps_s = eps_fd * u_cur_scale / vnorm
                    @. u_pert = u_cur + eps_s * v
                    eval_rhs!(r_pert, u_pert)
                    @. y = v - theta * dt * (r_pert - r_cur) / eps_s
                    return y
                end

                J_op = LinearOperator(Float64, n_dof, n_dof, false, false, jv!)
                Krylov.gmres(J_op, g_vec; rtol = tol, atol = 1.0e-12, itmax = max_gmres)
            end
            total_gmres += stats.niter
            converged &= stats.solved
            @. u_cur += du
            norm(du) / max(1.0, norm(u_cur)) < tol && break
        end

        # Restore state_old and write converged state_new
        unpack_state!(solver.state_old, u_old_vec)
        unpack_state!(solver.state_new, u_cur)
        if solver.solver_cfg.is_time_accurate
            solver.time += dt
        end
        solver.step += 1
        return (gmres_iters = total_gmres, converged = converged)
    end
end
