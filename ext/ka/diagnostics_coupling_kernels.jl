# Conservation totals, sample_point, ground magnetometer, PIC coupling, and exosphere GPU kernels

# ------------------------------------------------------------------------------
# 1. Global Conservation Totals
# ------------------------------------------------------------------------------

@kernel function _totals_scalar_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
    )
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                acc += ue.arr[i, j, k, 1] * dV
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_totals_scalar(solver::LF.FluidSolver)::NamedTuple{(:mass,), Tuple{Float64}}
    cache = _get_gpu_cache(solver)
    mass_local = 0.0
    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        _totals_scalar_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride, dV;
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 1;
                ndrange = 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        mass_local += Float64(Array(@view cache.d_red[1:1])[1])
    end
    mass = AMReX.parallel_reduce_sum_real(mass_local)
    return (; mass)
end

@kernel function _totals_mhd_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}),
        @Const(inv_gm1::Float64),
        @Const(use_ee::Bool),
        @Const(inv_gem1::Float64),
        ::Val{Eq},
    ) where {Eq}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 7)

    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                u_arr = ue.arr
                rho = Float64(u_arr[i, j, k, LF.iRho(Eq)])
                mx = Float64(u_arr[i, j, k, LF.iRhoUx(Eq)])
                my = Float64(u_arr[i, j, k, LF.iRhoUy(Eq)])
                mz = Float64(u_arr[i, j, k, LF.iRhoUz(Eq)])
                bx = Float64(u_arr[i, j, k, LF.iBx(Eq)])
                by = Float64(u_arr[i, j, k, LF.iBy(Eq)])
                bz = Float64(u_arr[i, j, k, LF.iBz(Eq)])
                p = Float64(u_arr[i, j, k, LF.iP(Eq)])

                s1 += rho * dV
                s2 += mx * dV; s3 += my * dV; s4 += mz * dV
                eb = 0.5 * (bx * bx + by * by + bz * bz)
                ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
                ei = inv_gm1 * p
                if use_ee
                    ei += inv_gem1 * u_arr[i, j, k, LF.iPe(Eq)]
                end
                s5 += eb * dV
                s6 += (ei + ek + eb) * dV

                db = 0.0
                active[1] && (db += 0.5 * (u_arr[i + 1, j, k, LF.iBx(Eq)] - u_arr[i - 1, j, k, LF.iBx(Eq)]) * inv_dx[1])
                active[2] && (db += 0.5 * (u_arr[i, j + 1, k, LF.iBy(Eq)] - u_arr[i, j - 1, k, LF.iBy(Eq)]) * inv_dx[2])
                active[3] && (db += 0.5 * (u_arr[i, j, k + 1, LF.iBz(Eq)] - u_arr[i, j, k - 1, LF.iBz(Eq)]) * inv_dx[3])
                adb = abs(db)
                adb > s7 && (s7 = adb)
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = s1; smem[lid, 2] = s2; smem[lid, 3] = s3; smem[lid, 4] = s4
        smem[lid, 5] = s5; smem[lid, 6] = s6; smem[lid, 7] = s7
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            for c in 1:6
                smem[lid, c] += smem[lid + s, c]
            end
            other = smem[lid + s, 7]
            other > smem[lid, 7] && (smem[lid, 7] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 7
        for c in 1:7
            out[base + c] = smem[1, c]
        end
    end
end

function LF._gpu_compute_totals_mhd(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass, :momentum, :b_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    phys = solver.phys
    active = solver.grid.active_dirs
    use_ee = LF.use_pe(Eq) && phys.use_electron_energy
    m1 = 0.0; m2 = 0.0; m3 = 0.0; m4 = 0.0; m5 = 0.0; m6 = 0.0; m7 = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        _totals_mhd_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            dV, inv_dx, active, phys.inv_gamma_m1, use_ee, phys.inv_gamma_e_m1, Val(Eq);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_max_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 6, 7;
                ndrange = 7 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:7])
        m1 += h[1]; m2 += h[2]; m3 += h[3]; m4 += h[4]
        m5 += h[5]; m6 += h[6]
        h[7] > m7 && (m7 = h[7])
    end

    mass = AMReX.parallel_reduce_sum_real(m1)
    mx_tot = AMReX.parallel_reduce_sum_real(m2)
    my_tot = AMReX.parallel_reduce_sum_real(m3)
    mz_tot = AMReX.parallel_reduce_sum_real(m4)
    b_energy = AMReX.parallel_reduce_sum_real(m5)
    total_energy = AMReX.parallel_reduce_sum_real(m6)
    max_div_b = AMReX.parallel_reduce_max_real(m7)
    return (; mass, momentum = (mx_tot, my_tot, mz_tot), b_energy, total_energy, max_div_b)
end

@kernel function _totals_moment_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64),
        @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}),
        @Const(inv_gm1::NTuple{NF, Float64}),
        @Const(inv_c2::Float64),
        ::Val{Eq},
        ::Val{NF},
    ) where {Eq, NF}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 7)

    s1 = 0.0; s2 = 0.0; s3 = 0.0; s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                u_arr = ue.arr
                for f in 1:NF
                    rho = Float64(u_arr[i, j, k, LF.iFluidRho(Eq, f)])
                    mx = Float64(u_arr[i, j, k, LF.iFluidMx(Eq, f)])
                    my = Float64(u_arr[i, j, k, LF.iFluidMy(Eq, f)])
                    mz = Float64(u_arr[i, j, k, LF.iFluidMz(Eq, f)])
                    s1 += rho * dV
                    s2 += mx * dV; s3 += my * dV; s4 += mz * dV
                    ek = 0.5 * (mx * mx + my * my + mz * mz) / max(1.0e-30, rho)
                    ei = if Eq <: LF.TenMomentEq
                        0.5 * (
                            Float64(u_arr[i, j, k, LF.iFluidPxx(Eq, f)]) +
                            Float64(u_arr[i, j, k, LF.iFluidPyy(Eq, f)]) +
                            Float64(u_arr[i, j, k, LF.iFluidPzz(Eq, f)])
                        )
                    else
                        inv_gm1[f] * Float64(u_arr[i, j, k, LF.iFluidP(Eq, f)])
                    end
                    s5 += (ei + ek) * dV
                end
                bx = Float64(u_arr[i, j, k, LF.iBx(Eq)])
                by = Float64(u_arr[i, j, k, LF.iBy(Eq)])
                bz = Float64(u_arr[i, j, k, LF.iBz(Eq)])
                ex = Float64(u_arr[i, j, k, LF.iEx(Eq)])
                ey = Float64(u_arr[i, j, k, LF.iEy(Eq)])
                ez = Float64(u_arr[i, j, k, LF.iEz(Eq)])
                eb = 0.5 * (bx * bx + by * by + bz * bz)
                ee = 0.5 * (ex * ex + ey * ey + ez * ez) * inv_c2
                s6 += (eb + ee) * dV

                db = 0.0
                active[1] && (db += 0.5 * (u_arr[i + 1, j, k, LF.iBx(Eq)] - u_arr[i - 1, j, k, LF.iBx(Eq)]) * inv_dx[1])
                active[2] && (db += 0.5 * (u_arr[i, j + 1, k, LF.iBy(Eq)] - u_arr[i, j - 1, k, LF.iBy(Eq)]) * inv_dx[2])
                active[3] && (db += 0.5 * (u_arr[i, j, k + 1, LF.iBz(Eq)] - u_arr[i, j, k - 1, LF.iBz(Eq)]) * inv_dx[3])
                adb = abs(db)
                adb > s7 && (s7 = adb)
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = s1; smem[lid, 2] = s2; smem[lid, 3] = s3; smem[lid, 4] = s4
        smem[lid, 5] = s5; smem[lid, 6] = s6; smem[lid, 7] = s7
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            for c in 1:6
                smem[lid, c] += smem[lid + s, c]
            end
            other = smem[lid + s, 7]
            other > smem[lid, 7] && (smem[lid, 7] = other)
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 7
        for c in 1:7
            out[base + c] = smem[1, c]
        end
    end
end

function LF._gpu_compute_totals_moment(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass, :momentum, :fluid_energy, :em_energy, :total_energy, :max_div_b), Tuple{Float64, NTuple{3, Float64}, Float64, Float64, Float64, Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    phys = solver.phys
    nf = LF.nfluid(Eq)
    active = solver.grid.active_dirs
    inv_c2 = 1.0 / phys.c_light2
    inv_gm1 = if Eq <: LF.TenMomentEq
        NTuple{nf, Float64}(ntuple(_ -> 1.5, Val(nf)))
    else
        NTuple{nf, Float64}(ntuple(f -> Float64(phys.inv_gamma_m1[f]), Val(nf)))
    end
    m1 = 0.0; m2 = 0.0; m3 = 0.0; m4 = 0.0; m5 = 0.0; m6 = 0.0; m7 = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        _totals_moment_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            dV, inv_dx, active, inv_gm1, inv_c2, Val(Eq), Val(nf);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_max_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 6, 7;
                ndrange = 7 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:7])
        m1 += h[1]; m2 += h[2]; m3 += h[3]; m4 += h[4]
        m5 += h[5]; m6 += h[6]
        h[7] > m7 && (m7 = h[7])
    end

    mass = AMReX.parallel_reduce_sum_real(m1)
    mx_tot = AMReX.parallel_reduce_sum_real(m2)
    my_tot = AMReX.parallel_reduce_sum_real(m3)
    mz_tot = AMReX.parallel_reduce_sum_real(m4)
    fluid_energy = AMReX.parallel_reduce_sum_real(m5)
    em_energy = AMReX.parallel_reduce_sum_real(m6)
    max_div_b = AMReX.parallel_reduce_max_real(m7)
    return (; mass, momentum = (mx_tot, my_tot, mz_tot), fluid_energy, em_energy, total_energy = fluid_energy + em_energy, max_div_b)
end

@kernel function _totals_generic_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(dV::Float64), ::Val{Eq}, ::Val{NF},
    ) where {Eq, NF}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256,)
    acc = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                for f in 1:NF
                    acc += ue.arr[i, j, k, LF.iFluidRho(Eq, f)] * dV
                end
            end
        end
        idx += stride
    end
    @inbounds smem[lid] = acc
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid] += smem[lid + s]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        out[gid] = smem[1]
    end
end

function LF._gpu_compute_totals_generic(solver::LF.FluidSolver{Eq})::NamedTuple{(:mass,), Tuple{Float64}} where {Eq}
    cache = _get_gpu_cache(solver)
    nf = LF.nfluid(Eq)
    mass_local = 0.0
    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        dV = LF.cell_volume(solver.grid, lev)
        _totals_generic_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride, dV, Val(Eq), Val(nf);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 1;
                ndrange = 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        mass_local += Float64(Array(@view cache.d_red[1:1])[1])
    end
    mass = AMReX.parallel_reduce_sum_real(mass_local)
    return (; mass)
end

# ------------------------------------------------------------------------------
# 2. Virtual Satellites (sample_point) & Ground Magnetometer (Biot-Savart)
# ------------------------------------------------------------------------------

@kernel function _sample_point_kernel!(
        d_sample,
        @Const(u_entries),
        @Const(ic::Int), @Const(jc::Int), @Const(kc::Int),
        @Const(i0::Int), @Const(j0::Int), @Const(k0::Int),
        @Const(i1::Int), @Const(j1::Int), @Const(k1::Int),
        @Const(wx::Float64), @Const(wy::Float64), @Const(wz::Float64),
        ::Val{NV},
    ) where {NV}
    fab_idx = @index(Global, Linear)
    ue = @inbounds u_entries[fab_idx]
    lo1 = Int(ue.valid_lo[1]); hi1 = lo1 + Int(ue.valid_dims[1]) - 1
    lo2 = Int(ue.valid_lo[2]); hi2 = lo2 + Int(ue.valid_dims[2]) - 1
    lo3 = Int(ue.valid_lo[3]); hi3 = lo3 + Int(ue.valid_dims[3]) - 1
    if lo1 <= ic <= hi1 && lo2 <= jc <= hi2 && lo3 <= kc <= hi3
        arr = ue.arr
        @inbounds for n in 1:NV
            c00 = (1.0 - wx) * arr[i0, j0, k0, n] + wx * arr[i1, j0, k0, n]
            c10 = (1.0 - wx) * arr[i0, j1, k0, n] + wx * arr[i1, j1, k0, n]
            c01 = (1.0 - wx) * arr[i0, j0, k1, n] + wx * arr[i1, j0, k1, n]
            c11 = (1.0 - wx) * arr[i0, j1, k1, n] + wx * arr[i1, j1, k1, n]
            c0 = (1.0 - wy) * c00 + wy * c10
            c1 = (1.0 - wy) * c01 + wy * c11
            d_sample[n] = (1.0 - wz) * c0 + wz * c1
        end
        @inbounds d_sample[NV + 1] = 1.0
    end
end

function LF._gpu_sample_point_interior(
        solver::LF.FluidSolver{Eq}, xyz::NTuple{3, Float64}, ::Val{NV},
    )::SVector{NV, Float64} where {Eq, NV}
    cache = _get_gpu_cache(solver)
    active = solver.grid.active_dirs
    d_sample = cache.d_sample

    for lev in (LF.n_levels(solver.grid) - 1):-1:0
        plo = AMReX.prob_lo(solver.grid, lev)
        phi = AMReX.prob_hi(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)

        rx_rel = active[1] ? (xyz[1] - plo[1]) / dx[1] : 0.0
        ry_rel = active[2] ? (xyz[2] - plo[2]) / dx[2] : 0.0
        rz_rel = active[3] ? (xyz[3] - plo[3]) / dx[3] : 0.0

        ic = active[1] ? (c = floor(Int, rx_rel); xyz[1] == phi[1] ? min(c, round(Int, (phi[1] - plo[1]) / dx[1]) - 1) : c) : 0
        jc = active[2] ? (c = floor(Int, ry_rel); xyz[2] == phi[2] ? min(c, round(Int, (phi[2] - plo[2]) / dx[2]) - 1) : c) : 0
        kc = active[3] ? (c = floor(Int, rz_rel); xyz[3] == phi[3] ? min(c, round(Int, (phi[3] - plo[3]) / dx[3]) - 1) : c) : 0

        fi = active[1] ? (rx_rel - 0.5) : 0.0
        fj = active[2] ? (ry_rel - 0.5) : 0.0
        fk = active[3] ? (rz_rel - 0.5) : 0.0
        i0 = floor(Int, fi); j0 = floor(Int, fj); k0 = floor(Int, fk)
        wx = fi - i0; wy = fj - j0; wz = fk - k0
        i1 = active[1] ? (i0 + 1) : i0
        j1 = active[2] ? (j0 + 1) : j0
        k1 = active[3] ? (k0 + 1) : k0

        fill!(d_sample, 0.0)
        u_desc = cache.u_new[lev + 1]
        if u_desc.n_fabs > 0
            _sample_point_kernel!(cache.backend)(
                d_sample, u_desc.entries, ic, jc, kc, i0, j0, k0, i1, j1, k1, wx, wy, wz, Val(NV);
                ndrange = u_desc.n_fabs, workgroupsize = min(u_desc.n_fabs, 64),
            )
            AMReX.sync_julia_stream!()
        end
        h = Array(d_sample)
        found = h[NV + 1] > 0.0 ? 1.0 : 0.0
        any_found = AMReX.parallel_reduce_sum_real(found)
        if any_found > 0.0
            inv_found = 1.0 / any_found
            out = ntuple(n -> AMReX.parallel_reduce_sum_real(found > 0.0 ? h[n] : 0.0) * inv_found, Val(NV))
            return SVector{NV, Float64}(out)
        end
    end
    return zero(SVector{NV, Float64})
end

@kernel function _ground_mag_pass1_kernel!(
        out,
        @Const(u_entries),
        @Const(cs_entries),
        @Const(max_nx::Int), @Const(max_ny::Int), @Const(max_nz::Int),
        @Const(n_tot::Int), @Const(stride::Int),
        @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}), @Const(inv_dx::NTuple{3, Float64}),
        @Const(active::NTuple{3, Bool}), @Const(station_xyz::NTuple{3, Float64}),
        @Const(rmin2::Float64), @Const(inv4pi_dV::Float64), ::Val{Eq},
    ) where {Eq}
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    smem = @localmem Float64 (256, 3)

    dbx = 0.0; dby = 0.0; dbz = 0.0
    idx = (gid - 1) * 256 + lid
    @inbounds while idx <= n_tot
        tx0, ty0, tz0, fab_idx = _decode_linear_cell(idx - 1, max_nx, max_ny, max_nz)
        ue = u_entries[fab_idx]
        if tx0 < Int(ue.valid_dims[1]) && ty0 < Int(ue.valid_dims[2]) && tz0 < Int(ue.valid_dims[3])
            i = Int(ue.valid_lo[1]) + tx0
            j = Int(ue.valid_lo[2]) + ty0
            k = Int(ue.valid_lo[3]) + tz0
            if Bit.is_true_leaf(cs_entries[fab_idx].arr[i, j, k, 1])
                xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                if xc * xc + yc * yc + zc * zc >= rmin2
                    rx_s = station_xyz[1] - xc
                    ry_s = station_xyz[2] - yc
                    rz_s = station_xyz[3] - zc
                    dist2 = rx_s * rx_s + ry_s * ry_s + rz_s * rz_s
                    if dist2 >= 1.0e-12
                        u_arr = ue.arr
                        dBz_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, LF.iBz(Eq)] - u_arr[i, j - 1, k, LF.iBz(Eq)]) * inv_dx[2] : 0.0
                        dBy_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, LF.iBy(Eq)] - u_arr[i, j, k - 1, LF.iBy(Eq)]) * inv_dx[3] : 0.0
                        dBx_dz = active[3] ? 0.5 * (u_arr[i, j, k + 1, LF.iBx(Eq)] - u_arr[i, j, k - 1, LF.iBx(Eq)]) * inv_dx[3] : 0.0
                        dBz_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, LF.iBz(Eq)] - u_arr[i - 1, j, k, LF.iBz(Eq)]) * inv_dx[1] : 0.0
                        dBy_dx = active[1] ? 0.5 * (u_arr[i + 1, j, k, LF.iBy(Eq)] - u_arr[i - 1, j, k, LF.iBy(Eq)]) * inv_dx[1] : 0.0
                        dBx_dy = active[2] ? 0.5 * (u_arr[i, j + 1, k, LF.iBx(Eq)] - u_arr[i, j - 1, k, LF.iBx(Eq)]) * inv_dx[2] : 0.0
                        jx = dBz_dy - dBy_dz
                        jy = dBx_dz - dBz_dx
                        jz = dBy_dx - dBx_dy
                        fac = inv4pi_dV / (dist2 * sqrt(dist2))
                        dbx += fac * (jy * rz_s - jz * ry_s)
                        dby += fac * (jz * rx_s - jx * rz_s)
                        dbz += fac * (jx * ry_s - jy * rx_s)
                    end
                end
            end
        end
        idx += stride
    end

    @inbounds begin
        smem[lid, 1] = dbx; smem[lid, 2] = dby; smem[lid, 3] = dbz
    end
    @synchronize()
    s = 128
    @inbounds while s >= 1
        if lid <= s
            smem[lid, 1] += smem[lid + s, 1]
            smem[lid, 2] += smem[lid + s, 2]
            smem[lid, 3] += smem[lid + s, 3]
        end
        @synchronize()
        s >>= 1
    end
    @inbounds if lid == 1
        base = (gid - 1) * 3
        out[base + 1] = smem[1, 1]
        out[base + 2] = smem[1, 2]
        out[base + 3] = smem[1, 3]
    end
end

function LF._gpu_compute_ground_mag(
        solver::LF.FluidSolver{Eq}, station_xyz::NTuple{3, Float64}, r_min::Float64,
    )::SVector{3, Float64} where {Eq}
    cache = _get_gpu_cache(solver)
    rmin2 = r_min * r_min
    inv_4pi = 1.0 / (4.0 * π)
    active = solver.grid.active_dirs
    sx = 0.0; sy = 0.0; sz = 0.0

    for lev in 0:(LF.n_levels(solver.grid) - 1)
        l = lev + 1
        u_desc = cache.u_new[l]
        cs_desc = cache.cs[l]
        n_fabs = u_desc.n_fabs
        n_fabs == 0 && continue
        mx, my, mz = Int.(u_desc.max_valid_dims)
        n_tot = mx * my * mz * n_fabs
        n_tot == 0 && continue
        ngroups = clamp(cld(n_tot, 256), 1, _RED_MAX_GROUPS)
        stride = ngroups * 256
        plo = AMReX.prob_lo(solver.grid, lev)
        dx = AMReX.cell_size(solver.grid, lev)
        inv_dx = AMReX.inv_cell_size(solver.grid, lev)
        inv4pi_dV = inv_4pi * LF.cell_volume(solver.grid, lev)
        _ground_mag_pass1_kernel!(cache.backend)(
            cache.d_red, u_desc.entries, cs_desc.entries, mx, my, mz, n_tot, stride,
            plo, dx, inv_dx, active, station_xyz, rmin2, inv4pi_dV, Val(Eq);
            ndrange = stride, workgroupsize = 256,
        )
        if ngroups > 1
            _red_sum_pass2_kernel!(cache.backend)(
                cache.d_red, ngroups, 3;
                ndrange = 3 * 256, workgroupsize = 256,
            )
        end
        AMReX.sync_julia_stream!()
        h = Array(@view cache.d_red[1:3])
        sx += h[1]; sy += h[2]; sz += h[3]
    end
    return SVector{3, Float64}(
        AMReX.parallel_reduce_sum_real(sx),
        AMReX.parallel_reduce_sum_real(sy),
        AMReX.parallel_reduce_sum_real(sz),
    )
end

# ------------------------------------------------------------------------------
# 3. MHD-PIC Coupling Kernels
# ------------------------------------------------------------------------------

@kernel function _extract_pic_kernel!(
        b_entries, m_entries, @Const(u_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, ::Val{Eq},
    ) where {FT <: AbstractFloat, Eq}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        z0 = zero(FT)
        tiny = FT === Float64 ? 1.0e-30 : FT(1.0e-20)
        b0 = if b0_entries !== nothing
            b0_arr = @inbounds b0_entries[fab_idx].arr
            @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
        elseif LF.has_b0(phys)
            LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
        else
            (z0, z0, z0)
        end

        u_arr = ue.arr
        b_arr = @inbounds b_entries[fab_idx].arr
        m_arr = @inbounds m_entries[fab_idx].arr
        @inbounds begin
            b_arr[i, j, k, 1] = u_arr[i, j, k, LF.iBx(Eq)] + b0[1]
            b_arr[i, j, k, 2] = u_arr[i, j, k, LF.iBy(Eq)] + b0[2]
            b_arr[i, j, k, 3] = u_arr[i, j, k, LF.iBz(Eq)] + b0[3]
            rho = max(tiny, u_arr[i, j, k, LF.iRho(Eq)])
            inv_rho = one(FT) / rho
            m_arr[i, j, k, 1] = rho
            m_arr[i, j, k, 2] = u_arr[i, j, k, LF.iRhoUx(Eq)] * inv_rho
            m_arr[i, j, k, 3] = u_arr[i, j, k, LF.iRhoUy(Eq)] * inv_rho
            m_arr[i, j, k, 4] = u_arr[i, j, k, LF.iRhoUz(Eq)] * inv_rho
            m_arr[i, j, k, 5] = u_arr[i, j, k, LF.iP(Eq)]
        end
    end
end

function LF._gpu_extract_pic_coupling_state!(
        dst_B::AMReX.JlMultiFab, dst_moments::AMReX.JlMultiFab,
        solver::LF.FluidSolver{Eq}, lev::Int,
    )::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing

    b_desc = _get_desc(dst_B)
    m_desc = _get_desc(dst_moments)
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _extract_pic_kernel!(cache.backend)(
        b_desc.entries, m_desc.entries, u_desc.entries, b0_entries,
        mz, plo, dx, cache.phys_dev, Val(Eq);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

@kernel function _inject_pic_kernel!(
        u_entries, @Const(cs_entries), @Const(b_entries), @Const(m_entries), @Const(b0_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, FT}), @Const(dx::NTuple{3, FT}),
        phys, @Const(alpha::FT), ::Val{Eq},
    ) where {FT <: AbstractFloat, Eq}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        if Bit.is_pic_active(@inbounds cs_entries[fab_idx].arr[i, j, k, 1])
            z0 = zero(FT)
            b0 = if b0_entries !== nothing
                b0_arr = @inbounds b0_entries[fab_idx].arr
                @inbounds (b0_arr[i, j, k, 1], b0_arr[i, j, k, 2], b0_arr[i, j, k, 3])
            elseif LF.has_b0(phys)
                LF.eval_b0(phys, LF.cell_center(plo, dx, i, j, k)...)
            else
                (z0, z0, z0)
            end

            om = one(FT) - alpha
            u_arr = ue.arr
            b_arr = @inbounds b_entries[fab_idx].arr
            m_arr = @inbounds m_entries[fab_idx].arr
            @inbounds begin
                rho = m_arr[i, j, k, 1]
                u_arr[i, j, k, LF.iRho(Eq)] = om * u_arr[i, j, k, LF.iRho(Eq)] + alpha * rho
                u_arr[i, j, k, LF.iRhoUx(Eq)] = om * u_arr[i, j, k, LF.iRhoUx(Eq)] + alpha * rho * m_arr[i, j, k, 2]
                u_arr[i, j, k, LF.iRhoUy(Eq)] = om * u_arr[i, j, k, LF.iRhoUy(Eq)] + alpha * rho * m_arr[i, j, k, 3]
                u_arr[i, j, k, LF.iRhoUz(Eq)] = om * u_arr[i, j, k, LF.iRhoUz(Eq)] + alpha * rho * m_arr[i, j, k, 4]
                u_arr[i, j, k, LF.iBx(Eq)] = om * u_arr[i, j, k, LF.iBx(Eq)] + alpha * (b_arr[i, j, k, 1] - b0[1])
                u_arr[i, j, k, LF.iBy(Eq)] = om * u_arr[i, j, k, LF.iBy(Eq)] + alpha * (b_arr[i, j, k, 2] - b0[2])
                u_arr[i, j, k, LF.iBz(Eq)] = om * u_arr[i, j, k, LF.iBz(Eq)] + alpha * (b_arr[i, j, k, 3] - b0[3])
                u_arr[i, j, k, LF.iP(Eq)] = om * u_arr[i, j, k, LF.iP(Eq)] + alpha * m_arr[i, j, k, 5]
            end
        end
    end
end

function LF._gpu_inject_pic_feedback!(
        solver::LF.FluidSolver{Eq}, src_B::AMReX.JlMultiFab,
        src_moments::AMReX.JlMultiFab, lev::Int, alpha::Float64,
    )::Nothing where {Eq}
    cache = _get_gpu_cache(solver)
    l = lev + 1
    u_desc = cache.u_new[l]
    cs_desc = cache.cs[l]
    n_fabs = u_desc.n_fabs
    n_fabs == 0 && return nothing
    mx, my, mz = Int.(u_desc.max_valid_dims)
    (mx == 0 || my == 0 || mz == 0) && return nothing

    b_desc = _get_desc(src_B)
    m_desc = _get_desc(src_moments)
    tab_b0 = _needs_tabulated_b0(solver.phys)
    b0_entries = tab_b0 ? cache.b0_cell_descs[l].entries : nothing
    plo = _AMREX_FT.(AMReX.prob_lo(solver.grid, lev))
    dx = _AMREX_FT.(AMReX.cell_size(solver.grid, lev))
    mzf = mz * n_fabs
    wg = _choose_wg(mx, my, mzf; max_threads = 256)

    _inject_pic_kernel!(cache.backend)(
        u_desc.entries, cs_desc.entries, b_desc.entries, m_desc.entries, b0_entries,
        mz, plo, dx, cache.phys_dev, _AMREX_FT(alpha), Val(Eq);
        ndrange = (mx, my, mzf), workgroupsize = wg,
    )
    return nothing
end

# ------------------------------------------------------------------------------
# 4. Exosphere Volumetric Neutral-Plasma Sources
# ------------------------------------------------------------------------------

struct _GpuExoParams{M, C, NSP}
    model::M
    channels::C
    species_map::NTuple{NSP, Int}
    prod_map::NTuple{NSP, NTuple{2, Int}}
    m_ion::Float64
    kB::Float64
    skip_kinetic_active::Bool
    rho_floor::Float64
    p_floor::Float64
end

struct _PerSpeciesChannels{T}
    chs::T
end

@inline _exo_ch(ch, ::Int) = ch
@inline _exo_ch(ch::_PerSpeciesChannels, c::Int) = @inbounds ch.chs[c]

@kernel function _exosphere_kernel!(
        u_entries, @Const(cs_entries),
        @Const(max_nz::Int), @Const(plo::NTuple{3, Float64}), @Const(dx::NTuple{3, Float64}),
        phys, esrc::_GpuExoParams{M, C, NSP},
        @Const(t_now::Float64), @Const(dt::Float64), ::Val{Eq}, ::Val{NV},
    ) where {M, C, NSP, Eq, NV}
    tx, ty, zf = @index(Global, NTuple)
    fab_idx = (zf - 1) ÷ max_nz + 1
    tz = (zf - 1) % max_nz + 1
    ue = @inbounds u_entries[fab_idx]
    if tx <= Int(ue.valid_dims[1]) && ty <= Int(ue.valid_dims[2]) && tz <= Int(ue.valid_dims[3])
        i = Int(ue.valid_lo[1]) + tx - 1; j = Int(ue.valid_lo[2]) + ty - 1; k = Int(ue.valid_lo[3]) + tz - 1

        st = @inbounds cs_entries[fab_idx].arr[i, j, k, 1]
        if Bit.is_true_leaf(st) && !Bit.is_body(st) && !(esrc.skip_kinetic_active && Bit.is_kinetic_active(st))
            xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
            pos = SVector{3, Float64}(xc, yc, zc)
            u_arr = ue.arr
            u_vec = @inbounds LF._load_svec(u_arr, i, j, k, Val(NV))
            u = MVector{NV, Float64}(u_vec)

            if phys isa LF.MhdPhysics
                ir = LF.iRho(Eq); imx = LF.iRhoUx(Eq); imy = LF.iRhoUy(Eq); imz = LF.iRhoUz(Eq); ip = LF.iP(Eq)
                rho = max(esrc.rho_floor, @inbounds u[ir])
                inv_rho = 1.0 / rho
                mx = @inbounds u[imx]; my = @inbounds u[imy]; mz = @inbounds u[imz]
                u_vel = SVector{3, Float64}(mx * inv_rho, my * inv_rho, mz * inv_rho)
                m_i = esrc.m_ion
                n_i = rho / m_i
                p_val = max(esrc.p_floor, @inbounds u[ip])
                T_i = p_val / (max(1.0e-30, n_i) * esrc.kB)
                n_e = n_i
                T_e = LF.use_pe(Eq) ? max(esrc.p_floor, @inbounds u[LF.iPe(Eq)]) / (max(1.0e-30, n_e) * esrc.kB) : T_i
                plasma = LF.Exosphere.PlasmaState(n_i, u_vel, T_i, m_i)
                E_tot = 0.5 * (mx * mx + my * my + mz * mz) * inv_rho + p_val * phys.inv_gamma_m1
                dn_tot = 0.0
                dmom_tot = SVector{3, Float64}(0.0, 0.0, 0.0)
                dE_tot = 0.0
                for c in 1:NSP
                    ch_c = _exo_ch(esrc.channels, c)
                    ms = LF.Exosphere.couple_point!(
                        esrc.model, pos, ch_c, plasma;
                        x = pos, t = t_now, species = c, n_e = n_e, T_e = T_e, kB = esrc.kB,
                    )
                    drho_c = m_i * ms.dn * dt
                    dn_tot += ms.dn
                    dmom_tot += ms.dmom
                    dE_tot += ms.dE
                    if LF.nspecies(Eq) > 0
                        isp = @inbounds esrc.species_map[c]
                        if 1 <= isp <= LF.nspecies(Eq)
                            idx_sp = LF.iSp0(Eq) + isp - 1
                            @inbounds u[idx_sp] = max(0.0, u[idx_sp] + drho_c)
                        end
                    end
                end
                rho_new = max(esrc.rho_floor, rho + m_i * dn_tot * dt)
                mx_new = mx + dmom_tot[1] * dt; my_new = my + dmom_tot[2] * dt; mz_new = mz + dmom_tot[3] * dt
                E_new = E_tot + dE_tot * dt
                ke_new = 0.5 * (mx_new * mx_new + my_new * my_new + mz_new * mz_new) / rho_new
                p_new = max(esrc.p_floor, phys.gamma_m1 * (E_new - ke_new))
                @inbounds begin
                    u[ir] = rho_new; u[imx] = mx_new; u[imy] = my_new; u[imz] = mz_new; u[ip] = p_new
                    if LF.use_aniso(Eq)
                        u[LF.iPpar(Eq)] = max(esrc.p_floor, u[LF.iPpar(Eq)] + (p_new - p_val))
                    end
                end
            else
                NF = LF.nfluid(Eq)
                n_e = 0.0
                @inbounds for f in 1:NF
                    n_e += (max(esrc.rho_floor, u[LF.iFluidRho(Eq, f)]) / phys.mass_ion[f]) * phys.charge_ion[f]
                end
                T_e = LF.use_pe(Eq) ? max(esrc.p_floor, @inbounds u[LF.iPe(Eq)]) / (max(1.0e-30, n_e) * esrc.kB) :
                    max(esrc.p_floor, @inbounds u[LF.iFluidP(Eq, 1)]) / (max(1.0e-30, max(esrc.rho_floor, @inbounds u[LF.iFluidRho(Eq, 1)]) / phys.mass_ion[1]) * esrc.kB)
                drho_f = zero(MVector{NF, Float64})
                dmx_f = zero(MVector{NF, Float64}); dmy_f = zero(MVector{NF, Float64}); dmz_f = zero(MVector{NF, Float64})
                dE_f = zero(MVector{NF, Float64})
                for c in 1:NSP
                    f_src = clamp(@inbounds(esrc.species_map[c]), 1, NF)
                    m_i = @inbounds phys.mass_ion[f_src]
                    rho_f = max(esrc.rho_floor, @inbounds u[LF.iFluidRho(Eq, f_src)])
                    inv_rf = 1.0 / rho_f
                    u_vel = SVector{3, Float64}(@inbounds(u[LF.iFluidMx(Eq, f_src)]) * inv_rf, @inbounds(u[LF.iFluidMy(Eq, f_src)]) * inv_rf, @inbounds(u[LF.iFluidMz(Eq, f_src)]) * inv_rf)
                    n_f = rho_f / m_i
                    T_f = max(esrc.p_floor, @inbounds u[LF.iFluidP(Eq, f_src)]) / (max(1.0e-30, n_f) * esrc.kB)
                    plasma = LF.Exosphere.PlasmaState(n_f, u_vel, T_f, m_i)
                    ch_c = _exo_ch(esrc.channels, c)
                    pm = @inbounds esrc.prod_map[c]
                    if pm[1] > 0 && ch_c isa LF.Exosphere.NonResonantChargeExchange
                        f_out_n, f_dst = pm[1], pm[2]
                        res = LF.Exosphere.couple_point!(
                            esrc.model, pos, ch_c, plasma;
                            x = pos, t = t_now, species = c, product_neutral_species = f_out_n,
                            n_e = n_e, T_e = T_e, kB = esrc.kB,
                        )
                        il = res.ion_loss; ig = res.ion_gain
                        m_dst = @inbounds phys.mass_ion[f_dst]
                        @inbounds begin
                            drho_f[f_src] += m_i * il.dn * dt
                            dmx_f[f_src] += il.dmom[1] * dt; dmy_f[f_src] += il.dmom[2] * dt; dmz_f[f_src] += il.dmom[3] * dt
                            dE_f[f_src] += il.dE * dt
                            drho_f[f_dst] += m_dst * ig.dn * dt
                            dmx_f[f_dst] += ig.dmom[1] * dt; dmy_f[f_dst] += ig.dmom[2] * dt; dmz_f[f_dst] += ig.dmom[3] * dt
                            dE_f[f_dst] += ig.dE * dt
                        end
                    else
                        ms = LF.Exosphere.couple_point!(
                            esrc.model, pos, ch_c, plasma;
                            x = pos, t = t_now, species = c, n_e = n_e, T_e = T_e, kB = esrc.kB,
                        )
                        @inbounds begin
                            drho_f[f_src] += m_i * ms.dn * dt
                            dmx_f[f_src] += ms.dmom[1] * dt; dmy_f[f_src] += ms.dmom[2] * dt; dmz_f[f_src] += ms.dmom[3] * dt
                            dE_f[f_src] += ms.dE * dt
                        end
                    end
                end
                @inbounds for f in 1:NF
                    rho0 = max(esrc.rho_floor, u[LF.iFluidRho(Eq, f)])
                    mx0 = u[LF.iFluidMx(Eq, f)]; my0 = u[LF.iFluidMy(Eq, f)]; mz0 = u[LF.iFluidMz(Eq, f)]
                    p0 = max(esrc.p_floor, u[LF.iFluidP(Eq, f)])
                    E0 = 0.5 * (mx0 * mx0 + my0 * my0 + mz0 * mz0) / rho0 + p0 * phys.inv_gamma_m1[f]
                    rho1 = max(esrc.rho_floor, rho0 + drho_f[f])
                    mx1 = mx0 + dmx_f[f]; my1 = my0 + dmy_f[f]; mz1 = mz0 + dmz_f[f]
                    E1 = E0 + dE_f[f]
                    ke1 = 0.5 * (mx1 * mx1 + my1 * my1 + mz1 * mz1) / rho1
                    p1 = max(esrc.p_floor, phys.gamma_m1[f] * (E1 - ke1))
                    u[LF.iFluidRho(Eq, f)] = rho1
                    u[LF.iFluidMx(Eq, f)] = mx1; u[LF.iFluidMy(Eq, f)] = my1; u[LF.iFluidMz(Eq, f)] = mz1
                    u[LF.iFluidP(Eq, f)] = p1
                end
            end

            @inbounds for n in 1:NV
                u_arr[i, j, k, n] = u[n]
            end
        end
    end
end

function LF._gpu_apply_exosphere_sources!(
        solver::LF.FluidSolver{Eq}, src::LF.FluidExosphereSource, dt::Float64,
    )::Nothing where {Eq}
    grid = solver.grid
    phys = solver.phys
    nv = LF.nvar(Eq)
    t_now = solver.time
    skip_kin = src.skip_kinetic_active

    ch_isbits = isbitstype(typeof(src.channels)) ||
        (src.channels isa AbstractVector && length(src.channels) <= 16 && all(c -> isbitstype(typeof(c)), src.channels))
    can_gpu = isbitstype(typeof(src.model)) && ch_isbits && length(src.species_map) <= 16

    if can_gpu
        cache = _get_gpu_cache(solver)
        phys_dev = cache.phys_dev
        ch_dev = src.channels isa AbstractVector ? _PerSpeciesChannels(Tuple(src.channels)) : src.channels
        smap = Tuple(src.species_map)
        nsp = length(smap)
        pmap = ntuple(c -> get(src.product_ion_map, c, (0, 0)), nsp)
        esrc = _GpuExoParams(
            src.model, ch_dev, smap, pmap,
            src.m_ion, src.kB, skip_kin, src.rho_floor, src.p_floor,
        )
        for lev in 0:(LF.n_levels(grid) - 1)
            l = lev + 1
            u_desc = cache.u_new[l]
            cs_desc = cache.cs[l]
            n_fabs = u_desc.n_fabs
            n_fabs == 0 && continue
            mx, my, mz = Int.(u_desc.max_valid_dims)
            (mx == 0 || my == 0 || mz == 0) && continue
            plo = AMReX.prob_lo(grid, lev)
            dx = AMReX.cell_size(grid, lev)
            mzf = mz * n_fabs
            wg = _choose_wg(mx, my, mzf; max_threads = 128)
            _exosphere_kernel!(cache.backend)(
                u_desc.entries, cs_desc.entries, mz, plo, dx, phys_dev, esrc,
                t_now, dt, Val(Eq), Val(nv);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
        end
        return nothing
    end

    # Pinned-host fallback for non-isbits models (e.g. TwoWayCoupling mutable grid feedback)
    AMReX.sync_julia_stream!()
    for lev in 0:(LF.n_levels(grid) - 1)
        plo = AMReX.prob_lo(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        hu = AMReX.pinned_multifab(u_mf)
        hcs = AMReX.pinned_imultifab(cs_mf)
        AMReX.copy_mf_to_host!(hu, u_mf; nghost = Int32(0))
        AMReX.copy_mf_to_host!(hcs, cs_mf; nghost = Int32(0))
        AMReX.each_fab(hu; tiling = false) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            sarr = AMReX.iarray4(hcs, mfi)
            @inbounds for k in rz, j in ry, i in rx
                st = sarr[i, j, k, 1]
                Bit.is_true_leaf(st) || continue
                Bit.is_body(st) && continue
                skip_kin && Bit.is_kinetic_active(st) && continue
                xc, yc, zc = LF.cell_center(plo, dx, i, j, k)
                pos = SVector{3, Float64}(xc, yc, zc)
                uc = SVector{nv, Float64}(LF._load_svec(arr, i, j, k, Val(nv)))
                unew = if phys isa LF.MhdPhysics
                    LF._apply_singlefluid_exo_cell(phys, uc, pos, src, t_now, dt)
                else
                    LF._apply_multiion_exo_cell(phys, uc, pos, src, t_now, dt)
                end
                for n in 1:nv
                    arr[i, j, k, n] = unew[n]
                end
            end
        end
        AMReX.copy_mf_to_device!(u_mf, hu; nghost = Int32(0))
    end
    return nothing
end
