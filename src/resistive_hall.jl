# Explicit Hall MHD & Resistive Face Fluxes

@inline function phys_uses_nonideal(phys::MhdPhysics, use_semi_impl::Bool)::Bool
    return phys.use_hall || (!use_semi_impl && has_resistivity(phys.resistivity_model))
end

@inline function _face_center_coords(
        plo::NTuple{3, T}, dx::NTuple{3, T},
        i::Int, j::Int, k::Int, dir::Int,
    )::NTuple{3, T} where {T <: AbstractFloat}
    half = T(0.5)
    z0 = zero(T)
    ox = dir == 1 ? z0 : half
    oy = dir == 2 ? z0 : half
    oz = dir == 3 ? z0 : half
    return (
        plo[1] + (T(i) + ox) * dx[1],
        plo[2] + (T(j) + oy) * dx[2],
        plo[3] + (T(k) + oz) * dx[3],
    )
end

@inline function _hall_reconstruct(
        lim::Union{WenoZ5Limiter, PpmLimiter}, u_arr,
        i::Int, j::Int, k::Int, comp::Int, ::Val{Dir}, beta::T,
    )::Tuple{T, T} where {Dir, T <: AbstractFloat}
    @inbounds if Dir == 1
        return reconstruct(
            lim,
            u_arr[i - 3, j, k, comp], u_arr[i - 2, j, k, comp], u_arr[i - 1, j, k, comp],
            u_arr[i, j, k, comp], u_arr[i + 1, j, k, comp], u_arr[i + 2, j, k, comp],
            beta,
        )
    elseif Dir == 2
        return reconstruct(
            lim,
            u_arr[i, j - 3, k, comp], u_arr[i, j - 2, k, comp], u_arr[i, j - 1, k, comp],
            u_arr[i, j, k, comp], u_arr[i, j + 1, k, comp], u_arr[i, j + 2, k, comp],
            beta,
        )
    else
        return reconstruct(
            lim,
            u_arr[i, j, k - 3, comp], u_arr[i, j, k - 2, comp], u_arr[i, j, k - 1, comp],
            u_arr[i, j, k, comp], u_arr[i, j, k + 1, comp], u_arr[i, j, k + 2, comp],
            beta,
        )
    end
end

@inline function _hall_reconstruct(
        lim::AbstractLimiter, u_arr,
        i::Int, j::Int, k::Int, comp::Int, ::Val{Dir}, beta::T,
    )::Tuple{T, T} where {Dir, T <: AbstractFloat}
    @inbounds if Dir == 1
        return reconstruct(
            lim,
            u_arr[i - 2, j, k, comp], u_arr[i - 1, j, k, comp],
            u_arr[i, j, k, comp], u_arr[i + 1, j, k, comp],
            beta,
        )
    elseif Dir == 2
        return reconstruct(
            lim,
            u_arr[i, j - 2, k, comp], u_arr[i, j - 1, k, comp],
            u_arr[i, j, k, comp], u_arr[i, j + 1, k, comp],
            beta,
        )
    else
        return reconstruct(
            lim,
            u_arr[i, j, k - 2, comp], u_arr[i, j, k - 1, comp],
            u_arr[i, j, k, comp], u_arr[i, j, k + 1, comp],
            beta,
        )
    end
end

function _add_hall_resist_dir_fab!(
        f_arr, u_arr,
        rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, ::Val{Dir}, phys::MhdPhysics{Eq, NV, UseB0, BF, RM},
        add_hall::Bool, add_resist::Bool,
        lim::Lim, lim_beta::Float64,
    ) where {Dir, Eq, NV, UseB0, BF, RM, Lim <: AbstractLimiter}
    ax1, ax2, ax3 = active
    irho = iRho(Eq)
    ibx = iBx(Eq); iby = iBy(Eq); ibz = iBz(Eq)
    ip = iP(Eq)
    ien = iEnergy(Eq)
    icm = icmax(phys)
    di = phys.hall_factor
    rmodel = phys.resistivity_model
    is_conserv = !phys.use_non_conservative

    di1 = Dir == 1 ? 1 : 0
    di2 = Dir == 2 ? 1 : 0
    di3 = Dir == 3 ? 1 : 0

    ix_n = ax1 ? (Dir == 1 ? inv_dx[1] : 0.25 * inv_dx[1]) : 0.0
    iy_n = ax2 ? (Dir == 2 ? inv_dx[2] : 0.25 * inv_dx[2]) : 0.0
    iz_n = ax3 ? (Dir == 3 ? inv_dx[3] : 0.25 * inv_dx[3]) : 0.0
    pi_inv_dx_d = π * inv_dx[Dir]

    @inbounds for k in rz, j in ry, i in rx
        iL = i - di1; jL = j - di2; kL = k - di3

        rho_f = max(1.0e-30, 0.5 * (u_arr[iL, jL, kL, irho] + u_arr[i, j, k, irho]))
        p_f = max(1.0e-30, 0.5 * (u_arr[iL, jL, kL, ip] + u_arr[i, j, k, ip]))
        b1xL = u_arr[iL, jL, kL, ibx]; b1xR = u_arr[i, j, k, ibx]
        b1yL = u_arr[iL, jL, kL, iby]; b1yR = u_arr[i, j, k, iby]
        b1zL = u_arr[iL, jL, kL, ibz]; b1zR = u_arr[i, j, k, ibz]
        b1x = 0.5 * (b1xL + b1xR)
        b1y = 0.5 * (b1yL + b1yR)
        b1z = 0.5 * (b1zL + b1zR)

        # Face-centered J = curl(B1)
        if Dir == 1
            dBz_dy = ax2 ? ((u_arr[i - 1, j + 1, k, ibz] - u_arr[i - 1, j - 1, k, ibz]) + (u_arr[i, j + 1, k, ibz] - u_arr[i, j - 1, k, ibz])) * iy_n : 0.0
            dBy_dz = ax3 ? ((u_arr[i - 1, j, k + 1, iby] - u_arr[i - 1, j, k - 1, iby]) + (u_arr[i, j, k + 1, iby] - u_arr[i, j, k - 1, iby])) * iz_n : 0.0
            dBx_dz = ax3 ? ((u_arr[i - 1, j, k + 1, ibx] - u_arr[i - 1, j, k - 1, ibx]) + (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx])) * iz_n : 0.0
            dBz_dx = ax1 ? (b1zR - b1zL) * ix_n : 0.0
            dBy_dx = ax1 ? (b1yR - b1yL) * ix_n : 0.0
            dBx_dy = ax2 ? ((u_arr[i - 1, j + 1, k, ibx] - u_arr[i - 1, j - 1, k, ibx]) + (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx])) * iy_n : 0.0
        elseif Dir == 2
            dBz_dy = ax2 ? (b1zR - b1zL) * iy_n : 0.0
            dBy_dz = ax3 ? ((u_arr[i, j - 1, k + 1, iby] - u_arr[i, j - 1, k - 1, iby]) + (u_arr[i, j, k + 1, iby] - u_arr[i, j, k - 1, iby])) * iz_n : 0.0
            dBx_dz = ax3 ? ((u_arr[i, j - 1, k + 1, ibx] - u_arr[i, j - 1, k - 1, ibx]) + (u_arr[i, j, k + 1, ibx] - u_arr[i, j, k - 1, ibx])) * iz_n : 0.0
            dBz_dx = ax1 ? ((u_arr[i + 1, j - 1, k, ibz] - u_arr[i - 1, j - 1, k, ibz]) + (u_arr[i + 1, j, k, ibz] - u_arr[i - 1, j, k, ibz])) * ix_n : 0.0
            dBy_dx = ax1 ? ((u_arr[i + 1, j - 1, k, iby] - u_arr[i - 1, j - 1, k, iby]) + (u_arr[i + 1, j, k, iby] - u_arr[i - 1, j, k, iby])) * ix_n : 0.0
            dBx_dy = ax2 ? (b1xR - b1xL) * iy_n : 0.0
        else
            dBz_dy = ax2 ? ((u_arr[i, j + 1, k - 1, ibz] - u_arr[i, j - 1, k - 1, ibz]) + (u_arr[i, j + 1, k, ibz] - u_arr[i, j - 1, k, ibz])) * iy_n : 0.0
            dBy_dz = ax3 ? (b1yR - b1yL) * iz_n : 0.0
            dBx_dz = ax3 ? (b1xR - b1xL) * iz_n : 0.0
            dBz_dx = ax1 ? ((u_arr[i + 1, j, k - 1, ibz] - u_arr[i - 1, j, k - 1, ibz]) + (u_arr[i + 1, j, k, ibz] - u_arr[i - 1, j, k, ibz])) * ix_n : 0.0
            dBy_dx = ax1 ? ((u_arr[i + 1, j, k - 1, iby] - u_arr[i - 1, j, k - 1, iby]) + (u_arr[i + 1, j, k, iby] - u_arr[i - 1, j, k, iby])) * ix_n : 0.0
            dBx_dy = ax2 ? ((u_arr[i, j + 1, k - 1, ibx] - u_arr[i, j - 1, k - 1, ibx]) + (u_arr[i, j + 1, k, ibx] - u_arr[i, j - 1, k, ibx])) * iy_n : 0.0
        end

        jx = dBz_dy - dBy_dz
        jy = dBx_dz - dBz_dx
        jz = dBy_dx - dBx_dy

        Ex = 0.0; Ey = 0.0; Ez = 0.0
        cw = 0.0
        if add_hall
            if UseB0
                xyz = _face_center_coords(plo, dx, i, j, k, Dir)
                b0 = eval_b0(phys, xyz[1], xyz[2], xyz[3])
            else
                b0 = (0.0, 0.0, 0.0)
            end
            fbx = b1x + b0[1]
            fby = b1y + b0[2]
            fbz = b1z + b0[3]
            coeff_h = di / rho_f
            Ex += coeff_h * (jy * fbz - jz * fby)
            Ey += coeff_h * (jz * fbx - jx * fbz)
            Ez += coeff_h * (jx * fby - jy * fbx)
            bmag = sqrt(fbx * fbx + fby * fby + fbz * fbz)
            cw = coeff_h * bmag * pi_inv_dx_d
        end

        if add_resist
            jmag = sqrt(jx * jx + jy * jy + jz * jz)
            eta_f = eval_resistivity(rmodel, rho_f, p_f, jmag)
            Ex += eta_f * jx
            Ey += eta_f * jy
            Ez += eta_f * jz
        end

        dfbx = 0.0; dfby = 0.0; dfbz = 0.0
        if Dir == 1
            by_wL, by_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, iby, Val(1), lim_beta) : (0.0, 0.0)
            bz_wL, bz_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, ibz, Val(1), lim_beta) : (0.0, 0.0)
            dfby = -Ez - 0.5 * cw * (by_wR - by_wL)
            dfbz = Ey - 0.5 * cw * (bz_wR - bz_wL)
            f_arr[i, j, k, iby] += dfby
            f_arr[i, j, k, ibz] += dfbz
        elseif Dir == 2
            bx_wL, bx_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, ibx, Val(2), lim_beta) : (0.0, 0.0)
            bz_wL, bz_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, ibz, Val(2), lim_beta) : (0.0, 0.0)
            dfbx = Ez - 0.5 * cw * (bx_wR - bx_wL)
            dfbz = -Ex - 0.5 * cw * (bz_wR - bz_wL)
            f_arr[i, j, k, ibx] += dfbx
            f_arr[i, j, k, ibz] += dfbz
        else
            bx_wL, bx_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, ibx, Val(3), lim_beta) : (0.0, 0.0)
            by_wL, by_wR = cw > 0.0 ? _hall_reconstruct(lim, u_arr, i, j, k, iby, Val(3), lim_beta) : (0.0, 0.0)
            dfbx = -Ey - 0.5 * cw * (bx_wR - bx_wL)
            dfby = Ex - 0.5 * cw * (by_wR - by_wL)
            f_arr[i, j, k, ibx] += dfbx
            f_arr[i, j, k, iby] += dfby
        end

        if is_conserv
            f_arr[i, j, k, ien] += dfbx * b1x + dfby * b1y + dfbz * b1z
        end
        if cw > 0.0 && cw > f_arr[i, j, k, icm]
            f_arr[i, j, k, icm] = cw
        end
    end
    return nothing
end

"""
    add_hall_resistive_fluxes_level!(solver::FluidSolver{Eq}, lev::Int)

Add explicit Hall electric field `E_H = (d_i / ρ) (J × B)` (with whistler Rusanov
dissipation) and/or explicit resistive electric field `E_η = η J` (including Poynting energy
flux) onto computed face fluxes on AMR level `lev`.
"""
@inline function _add_hall_resist_dir_level!(
        solver::FluidSolver, u_mf, f_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, ::Val{Dir}, phys, add_hall::Bool, add_resist::Bool,
        lim::Lim, lim_beta::Float64,
    )::Nothing where {Dir, Lim <: AbstractLimiter}
    _each_fab(f_mf, solver.solver_cfg.use_threading, solver._tile_buf; allow_tiling = false) do mfi, vbx, f_arr
        rx, ry, rz = AMReX.bounds(vbx)
        u_arr = AMReX.array4(u_mf, mfi)
        _add_hall_resist_dir_fab!(
            f_arr, u_arr, rx, ry, rz, plo, dx, inv_dx, active, Val(Dir),
            phys, add_hall, add_resist, lim, lim_beta,
        )
    end
    return nothing
end

@inline function _add_hall_resist_level_typed!(
        solver::FluidSolver{Eq}, lev::Int, add_hall::Bool, add_resist::Bool,
        lim::Lim, lim_beta::Float64,
    )::Nothing where {Eq <: AbstractSingleFluidMhd, Lim <: AbstractLimiter}
    phys = solver.phys
    u_mf = solver.state_new[lev + 1]
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
    active = solver.grid.active_dirs
    fx_mf, fy_mf, fz_mf = solver.fluxes[lev + 1]

    active[1] && _add_hall_resist_dir_level!(solver, u_mf, fx_mf, plo, dx, inv_dx, active, Val(1), phys, add_hall, add_resist, lim, lim_beta)
    active[2] && _add_hall_resist_dir_level!(solver, u_mf, fy_mf, plo, dx, inv_dx, active, Val(2), phys, add_hall, add_resist, lim, lim_beta)
    active[3] && _add_hall_resist_dir_level!(solver, u_mf, fz_mf, plo, dx, inv_dx, active, Val(3), phys, add_hall, add_resist, lim, lim_beta)
    return nothing
end

function add_hall_resistive_fluxes_level!(
        solver::FluidSolver{Eq}, lev::Int,
    ) where {Eq <: AbstractSingleFluidMhd}
    phys = solver.phys
    add_hall = phys.use_hall
    add_resist = !solver.solver_cfg.use_semi_implicit && has_resistivity(phys.resistivity_model)
    (add_hall || add_resist) || return nothing
    if solver.grid.is_gpu
        return _gpu_add_hall_resistive_fluxes_level!(solver, lev)
    end

    lim = solver.limiter
    lim_beta = solver.solver_cfg.limiter_beta
    if lim isa FirstOrderLimiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa MinmodLimiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa McLimiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa Mc3Limiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa Weno3Limiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa WenoZ5Limiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    elseif lim isa PpmLimiter
        return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
    end
    return _add_hall_resist_level_typed!(solver, lev, add_hall, add_resist, lim, lim_beta)
end
