module LingXiaoFluidKAExosphereExt

using Adapt: Adapt
using AMReX: AMReX
using Atomix: Atomix
using Exosphere: Exosphere
using KernelAbstractions: @index, @kernel
using LingXiaoBase: Bit
using LingXiaoFluid: LingXiaoFluid
using StaticArrays: MVector, SVector

const LF = LingXiaoFluid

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
        i = Int(ue.valid_lo[1]) + tx - 1
        j = Int(ue.valid_lo[2]) + ty - 1
        k = Int(ue.valid_lo[3]) + tz - 1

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
                plasma = Exosphere.PlasmaState(n_i, u_vel, T_i, m_i)
                E_tot = 0.5 * (mx * mx + my * my + mz * mz) * inv_rho + p_val * phys.inv_gamma_m1
                dn_tot = 0.0
                dmom_tot = SVector{3, Float64}(0.0, 0.0, 0.0)
                dE_tot = 0.0
                for c in 1:NSP
                    ch_c = _exo_ch(esrc.channels, c)
                    ms = Exosphere.couple_point!(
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
                    plasma = Exosphere.PlasmaState(n_f, u_vel, T_f, m_i)
                    ch_c = _exo_ch(esrc.channels, c)
                    pm = @inbounds esrc.prod_map[c]
                    if pm[1] > 0 && ch_c isa Exosphere.NonResonantChargeExchange
                        f_out_n, f_dst = pm[1], pm[2]
                        res = Exosphere.couple_point!(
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
                        ms = Exosphere.couple_point!(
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
    ka_ext = Base.get_extension(LF, :LingXiaoFluidKAExt)
    exo_ext = Base.get_extension(LF, :LingXiaoFluidExosphereExt)
    grid = solver.grid
    phys = solver.phys
    nv = LF.nvar(Eq)
    t_now = solver.time
    skip_kin = src.skip_kinetic_active

    ch_isbits = isbitstype(typeof(src.channels)) ||
        (src.channels isa AbstractVector && length(src.channels) <= 16 && all(c -> isbitstype(typeof(c)), src.channels))
    can_gpu = isbitstype(typeof(src.model)) && ch_isbits && length(src.species_map) <= 16

    if can_gpu
        cache = ka_ext._get_gpu_cache(solver)
        phys_dev = cache.phys_dev
        ch_dev = src.channels isa AbstractVector ? _PerSpeciesChannels(Tuple(src.channels)) : src.channels
        smap = Tuple(src.species_map)
        nsp = length(smap)
        pmap = ntuple(c -> c <= length(src.product_ion_vec) ? src.product_ion_vec[c] : get(src.product_ion_map, c, (0, 0)), nsp)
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
            wg = ka_ext._choose_wg(mx, my, mzf; max_threads = 128)
            _exosphere_kernel!(cache.backend)(
                u_desc.entries, cs_desc.entries, mz, plo, dx, phys_dev, esrc,
                t_now, dt, Val(Eq), Val(nv);
                ndrange = (mx, my, mzf), workgroupsize = wg,
            )
        end
        return nothing
    end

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
                    exo_ext._apply_singlefluid_exo_cell(phys, uc, pos, src, t_now, dt)
                else
                    exo_ext._apply_multiion_exo_cell(phys, uc, pos, src, t_now, dt)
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

end # module LingXiaoFluidKAExosphereExt
