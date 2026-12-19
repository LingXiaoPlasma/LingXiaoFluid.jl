# Diagnostics: Virtual Satellites, Ground Magnetometers (Biot-Savart), Field-Line Tracing

"""
    sample_point(solver::FluidSolver{Eq}, xyz::NTuple{3, Float64}) -> SVector{NV, Float64}

Sample the fluid state at physical coordinate `xyz` using trilinear interpolation on the
finest AMR level covering `xyz` (parallel-reduced across MPI ranks).
"""
function sample_point(solver::FluidSolver{Eq}, xyz::NTuple{3, Float64}) where {Eq}
    fill_ghost_cells!(solver, solver.time)
    return _sample_point_interior(solver, xyz)
end

function _sample_point_interior(solver::FluidSolver{Eq}, xyz::NTuple{3, Float64}) where {Eq}
    return _sample_point_interior_typed(solver, xyz, Val(nvar(Eq)))
end

function _sample_point_interior_typed(solver::FluidSolver{Eq}, xyz::NTuple{3, Float64}, ::Val{NV})::SVector{NV, Float64} where {Eq, NV}
    if solver.grid.is_gpu
        return _gpu_sample_point_interior(solver, xyz, Val(NV))
    end
    out = solver._sample_buf
    fill!(out, 0.0)
    found_ref = Ref(false)
    active = solver.grid.active_dirs

    # Search finest-to-coarsest so fine AMR level takes precedence
    for lev in (n_levels(solver.grid) - 1):-1:0
        plo = AMReX.prob_lo(solver.grid, lev)
        phi = AMReX.prob_hi(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)

        rx_rel = active[1] ? (xyz[1] - plo[1]) / dx[1] : 0.0
        ry_rel = active[2] ? (xyz[2] - plo[2]) / dx[2] : 0.0
        rz_rel = active[3] ? (xyz[3] - plo[3]) / dx[3] : 0.0

        ic = if active[1]
            c = floor(Int, rx_rel)
            xyz[1] == phi[1] ? min(c, round(Int, (phi[1] - plo[1]) / dx[1]) - 1) : c
        else
            0
        end
        jc = if active[2]
            c = floor(Int, ry_rel)
            xyz[2] == phi[2] ? min(c, round(Int, (phi[2] - plo[2]) / dx[2]) - 1) : c
        else
            0
        end
        kc = if active[3]
            c = floor(Int, rz_rel)
            xyz[3] == phi[3] ? min(c, round(Int, (phi[3] - plo[3]) / dx[3]) - 1) : c
        else
            0
        end

        fi = active[1] ? (rx_rel - 0.5) : 0.0
        fj = active[2] ? (ry_rel - 0.5) : 0.0
        fk = active[3] ? (rz_rel - 0.5) : 0.0
        i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
        wx = fi - i0; wy = fj - j0; wz = fk - k0
        i1 = active[1] ? (i0 + 1) : i0
        j1 = active[2] ? (j0 + 1) : j0
        k1 = active[3] ? (k0 + 1) : k0

        found_ref[] = false
        u_mf = solver.state_new[lev + 1]
        let ic = ic, jc = jc, kc = kc, i0 = i0, j0 = j0, k0 = k0, i1 = i1, j1 = j1, k1 = k1, wx = wx, wy = wy, wz = wz
            AMReX.each_fab(u_mf) do _, vbx, arr
                found_ref[] && return
                rx, ry, rz = AMReX.bounds(vbx)
                if ic in rx && jc in ry && kc in rz
                    @inbounds for n in 1:NV
                        c00 = (1 - wx) * arr[i0, j0, k0, n] + wx * arr[i1, j0, k0, n]
                        c10 = (1 - wx) * arr[i0, j1, k0, n] + wx * arr[i1, j1, k0, n]
                        c01 = (1 - wx) * arr[i0, j0, k1, n] + wx * arr[i1, j0, k1, n]
                        c11 = (1 - wx) * arr[i0, j1, k1, n] + wx * arr[i1, j1, k1, n]
                        c0 = (1 - wy) * c00 + wy * c10
                        c1 = (1 - wy) * c01 + wy * c11
                        out[n] = (1 - wz) * c0 + wz * c1
                    end
                    found_ref[] = true
                end
            end
        end
        found = found_ref[] ? 1.0 : 0.0
        any_found = AMReX.parallel_reduce_sum_real(found)
        if any_found > 0.0
            inv_found = 1.0 / any_found
            @inbounds for n in 1:NV
                out[n] = AMReX.parallel_reduce_sum_real(out[n]) * inv_found
            end
            return SVector{NV, Float64}(ntuple(n -> @inbounds(out[n]), Val(NV)))
        end
    end
    return zero(SVector{NV, Float64})
end

function _ground_mag_fab(
        u_arr, cs_arr, rx::UnitRange{Int}, ry::UnitRange{Int}, rz::UnitRange{Int},
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, station_xyz::NTuple{3, Float64}, rmin2::Float64,
        inv4pi_dV::Float64, ::Type{Eq},
    )::NTuple{3, Float64} where {Eq}
    dbx = 0.0; dby = 0.0; dbz = 0.0
    @inbounds for k in rz, j in ry, i in rx
        Bit.is_true_leaf(cs_arr[i, j, k, 1]) || continue
        xc, yc, zc = cell_center(plo, dx, i, j, k)
        (xc * xc + yc * yc + zc * zc < rmin2) && continue
        rx_s = station_xyz[1] - xc
        ry_s = station_xyz[2] - yc
        rz_s = station_xyz[3] - zc
        dist2 = rx_s * rx_s + ry_s * ry_s + rz_s * rz_s
        dist2 < 1.0e-12 && continue

        dBz_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, iBz(Eq)] - u_arr[i, j - 1, k, iBz(Eq)]) * inv_dx[2] : 0.0
        dBy_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, iBy(Eq)] - u_arr[i, j, k - 1, iBy(Eq)]) * inv_dx[3] : 0.0
        dBx_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, iBx(Eq)] - u_arr[i, j, k - 1, iBx(Eq)]) * inv_dx[3] : 0.0
        dBz_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, iBz(Eq)] - u_arr[i - 1, j, k, iBz(Eq)]) * inv_dx[1] : 0.0
        dBy_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, iBy(Eq)] - u_arr[i - 1, j, k, iBy(Eq)]) * inv_dx[1] : 0.0
        dBx_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, iBx(Eq)] - u_arr[i, j - 1, k, iBx(Eq)]) * inv_dx[2] : 0.0

        jx = dBz_dy - dBy_dz
        jy = dBx_dz - dBz_dx
        jz = dBy_dx - dBx_dy

        fac = inv4pi_dV / (dist2 * sqrt(dist2))
        dbx += fac * (jy * rz_s - jz * ry_s)
        dby += fac * (jz * rx_s - jx * rz_s)
        dbz += fac * (jx * ry_s - jy * rx_s)
    end
    return (dbx, dby, dbz)
end

"""
    compute_ground_mag(solver::FluidSolver{Eq}, station_xyz::NTuple{3, Float64}; r_min=0.0) -> SVector{3, Float64}

Compute magnetic perturbation `ΔB` at a ground magnetometer station `station_xyz` via
Biot-Savart integration over all true leaf cells with `r >= r_min`:
`ΔB = (1 / 4π) ∑ (J × Δr / |Δr|^3) dV` where `J = ∇ × B₁`.
"""
function _ground_mag_level_serial(
        u_mf, cs_mf, plo::NTuple{3, Float64}, dx::NTuple{3, Float64},
        inv_dx::NTuple{3, Float64}, active::NTuple{3, Bool},
        station_xyz::NTuple{3, Float64}, rmin2::Float64, inv4pi_dV::Float64, ::Type{Eq},
    )::NTuple{3, Float64} where {Eq}
    acc = Ref((0.0, 0.0, 0.0))
    AMReX.each_fab(u_mf) do mfi, vbx, u_arr
        rx, ry, rz = AMReX.bounds(vbx)
        cs_arr = AMReX.iarray4(cs_mf, mfi)
        fx, fy, fz = _ground_mag_fab(
            u_arr, cs_arr, rx, ry, rz, plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Eq,
        )
        s = acc[]
        acc[] = (s[1] + fx, s[2] + fy, s[3] + fz)
    end
    return acc[]
end

@noinline function _ground_mag_level_threaded(
        tile_buf::Vector{_TileEntry}, u_mf, cs_mf,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, inv_dx::NTuple{3, Float64},
        active::NTuple{3, Bool}, station_xyz::NTuple{3, Float64}, rmin2::Float64, inv4pi_dV::Float64, ::Type{Eq},
    )::NTuple{3, Float64} where {Eq}
    # Collect whole FABs (tiling=false) to keep cell summation order bit-identical to serial.
    tbuf = _collect_tiles!(tile_buf, u_mf, false)
    nfab = length(tbuf)
    per_fab = Vector{NTuple{3, Float64}}(undef, nfab)
    Threads.@threads :static for idx in 1:nfab
        entry = @inbounds tbuf[idx]
        th = entry[1]
        rx, ry, rz = AMReX.bounds(th.vbx)
        cs_arr = AMReX.iarray4(cs_mf, th)
        @inbounds per_fab[idx] = _ground_mag_fab(
            entry[2], cs_arr, rx, ry, rz, plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Eq,
        )
    end
    sbx = 0.0; sby = 0.0; sbz = 0.0
    @inbounds for idx in 1:nfab
        fx, fy, fz = per_fab[idx]
        sbx += fx; sby += fy; sbz += fz
    end
    return (sbx, sby, sbz)
end

function _compute_ground_mag_level(
        solver::FluidSolver{Eq}, lev::Int, station_xyz::NTuple{3, Float64},
        rmin2::Float64, inv4pi::Float64,
    )::NTuple{3, Float64} where {Eq}
    plo = AMReX.prob_lo(solver.grid, lev)
    dx = AMReX.cell_size(solver.grid, lev)
    inv_dx = AMReX.inv_cell_size(solver.grid, lev)
    inv4pi_dV = inv4pi * cell_volume(solver.grid, lev)
    active = solver.grid.active_dirs
    u_mf = solver.state_new[lev + 1]
    cs_mf = solver.grid.cell_status[lev + 1]

    if !solver.solver_cfg.use_threading || Threads.nthreads() <= 1 || Int(AMReX.local_size(u_mf)) <= 1
        return _ground_mag_level_serial(u_mf, cs_mf, plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Eq)
    end
    return _ground_mag_level_threaded(solver._tile_buf, u_mf, cs_mf, plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Eq)
end

function compute_ground_mag(
        solver::FluidSolver{Eq}, station_xyz::NTuple{3, Float64};
        r_min::Float64 = 0.0,
    )::SVector{3, Float64} where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq, AbstractMomentMaxwellEq}}
    fill_ghost_cells!(solver, solver.time)
    if solver.grid.is_gpu
        return _gpu_compute_ground_mag(solver, station_xyz, r_min)
    end
    inv4pi = 1.0 / (4π)
    rmin2 = r_min * r_min
    dbx = 0.0; dby = 0.0; dbz = 0.0

    for lev in 0:(n_levels(solver.grid) - 1)
        fx, fy, fz = _compute_ground_mag_level(solver, lev, station_xyz, rmin2, inv4pi)
        dbx += fx; dby += fy; dbz += fz
    end

    return SVector{3, Float64}(
        AMReX.parallel_reduce_sum_real(dbx),
        AMReX.parallel_reduce_sum_real(dby),
        AMReX.parallel_reduce_sum_real(dbz),
    )
end

"""
    trace_field_line(solver::FluidSolver{Eq}, start_xyz::NTuple{3, Float64};
                     ds=0.1, max_steps=200, dir=1) -> Vector{NTuple{3, Float64}}

Trace a magnetic field line (`B = B0 + B1`) from `start_xyz` using 4th-order Runge-Kutta
with arc-length step `ds` in direction `dir ∈ (+1, -1)`.
"""
function trace_field_line(
        solver::FluidSolver{Eq}, start_xyz::NTuple{3, Float64};
        ds::Float64 = 0.1, max_steps::Int = 200, dir::Int = 1,
    )::Vector{NTuple{3, Float64}} where {Eq <: Union{AbstractSingleFluidMhd, MultiIonEq, AbstractMomentMaxwellEq}}
    fill_ghost_cells!(solver, solver.time)
    plo = AMReX.prob_lo(solver.grid, 0)
    phi = AMReX.prob_hi(solver.grid, 0)
    active = solver.grid.active_dirs
    pts = NTuple{3, Float64}[start_xyz]
    pos = start_xyz
    sgn = Float64(dir >= 0 ? 1 : -1)

    function b_unit(p::NTuple{3, Float64})
        u = _sample_point_interior(solver, p)
        b0 = eval_b0(solver.phys, p[1], p[2], p[3])
        bx = u[iBx(Eq)] + b0[1]
        by = u[iBy(Eq)] + b0[2]
        bz = u[iBz(Eq)] + b0[3]
        bm = sqrt(bx * bx + by * by + bz * bz)
        bm < 1.0e-20 && return (0.0, 0.0, 0.0)
        return (sgn * bx / bm, sgn * by / bm, sgn * bz / bm)
    end

    for _ in 1:max_steps
        k1 = b_unit(pos)
        (k1 == (0.0, 0.0, 0.0)) && break
        k2 = b_unit((pos[1] + 0.5 * ds * k1[1], pos[2] + 0.5 * ds * k1[2], pos[3] + 0.5 * ds * k1[3]))
        k3 = b_unit((pos[1] + 0.5 * ds * k2[1], pos[2] + 0.5 * ds * k2[2], pos[3] + 0.5 * ds * k2[3]))
        k4 = b_unit((pos[1] + ds * k3[1], pos[2] + ds * k3[2], pos[3] + ds * k3[3]))
        nxt = (
            pos[1] + (ds / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            pos[2] + (ds / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
            pos[3] + (ds / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
        )
        in_dom = (!active[1] || (plo[1] <= nxt[1] <= phi[1])) &&
            (!active[2] || (plo[2] <= nxt[2] <= phi[2])) &&
            (!active[3] || (plo[3] <= nxt[3] <= phi[3]))
        in_dom || break
        push!(pts, nxt)
        pos = nxt
    end
    return pts
end
