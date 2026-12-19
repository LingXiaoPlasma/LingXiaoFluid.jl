module LingXiaoFluidExosphereExt

using AMReX: AMReX
using Exosphere: Exosphere
using LingXiaoBase: Bit
using LingXiaoFluid: LingXiaoFluid, AbstractSingleFluidMhd, FluidExosphereSource,
    FluidSolver, MhdPhysics, MultiIonEq, MultiIonPhysics, _each_fab,
    _gpu_apply_exosphere_sources!, _load_svec, cell_center, iFluidMx, iFluidMy, iFluidMz,
    iFluidP, iFluidRho, iP, iPe, iPpar, iRho, iRhoUx, iRhoUy, iRhoUz, iSp0, n_levels,
    nspecies, nvar, use_aniso, use_pe
using StaticArrays: MVector, SVector

const LF = LingXiaoFluid

function LF.FluidExosphereSource(
        model::M,
        channels::C;
        species_map::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        product_ion_map::Dict{Int, Tuple{Int, Int}} = Dict{Int, Tuple{Int, Int}}(),
        m_ion::Real = 1.0,
        kB::Real = 1.0,
        skip_kinetic_active::Bool = false,
        rho_floor::Real = 1.0e-12,
        p_floor::Real = 1.0e-12,
    ) where {M <: Exosphere.AbstractNeutralModel, C}
    n_c = Exosphere.n_components(model)
    smap = species_map === nothing ? fill(1, max(1, n_c)) : Int[Int(s) for s in species_map]
    pvec = Tuple{Int, Int}[get(product_ion_map, c, (0, 0)) for c in 1:length(smap)]
    return FluidExosphereSource{M, C}(
        model,
        channels,
        smap,
        product_ion_map,
        pvec,
        Float64(m_ion),
        Float64(kB),
        skip_kinetic_active,
        Float64(rho_floor),
        Float64(p_floor),
    )
end

@inline function _channels_for_species(
        ch::Union{Exosphere.AbstractInteractionChannel, Tuple{Vararg{Exosphere.AbstractInteractionChannel}}},
        ::Int,
    )
    return ch
end
@inline function _channels_for_species(ch::AbstractVector, c::Int)
    return ch[c]
end

@inline function _apply_singlefluid_exo_cell(
        phys::MhdPhysics{Eq, NV},
        u_vec::SVector{NV, Float64},
        pos::SVector{3, Float64},
        src::FluidExosphereSource,
        t::Float64,
        dt::Float64,
    )::SVector{NV, Float64} where {Eq <: AbstractSingleFluidMhd, NV}
    u = MVector{NV, Float64}(u_vec)
    ir = iRho(Eq)
    imx, imy, imz = iRhoUx(Eq), iRhoUy(Eq), iRhoUz(Eq)
    ip = iP(Eq)

    rho = max(src.rho_floor, u[ir])
    inv_rho = 1.0 / rho
    mx, my, mz = u[imx], u[imy], u[imz]
    ux, uy, uz = mx * inv_rho, my * inv_rho, mz * inv_rho
    u_vel = SVector{3, Float64}(ux, uy, uz)
    m_i = src.m_ion
    n_i = rho / m_i
    p_val = max(src.p_floor, u[ip])
    T_i = p_val / (max(1.0e-30, n_i) * src.kB)

    n_e = n_i
    T_e = use_pe(Eq) ? max(src.p_floor, u[iPe(Eq)]) / (max(1.0e-30, n_e) * src.kB) : T_i
    plasma = Exosphere.PlasmaState(n_i, u_vel, T_i, m_i)

    E_tot = 0.5 * (mx * mx + my * my + mz * mz) * inv_rho + p_val * phys.inv_gamma_m1
    dn_tot = 0.0
    dmom_tot = SVector{3, Float64}(0.0, 0.0, 0.0)
    dE_tot = 0.0

    n_sp = length(src.species_map)
    for c in 1:n_sp
        ch_c = _channels_for_species(src.channels, c)
        ms = Exosphere.couple_point!(
            src.model, pos, ch_c, plasma;
            x = pos, t = t, species = c, n_e = n_e, T_e = T_e, kB = src.kB,
        )
        drho_c = m_i * ms.dn * dt
        dn_tot += ms.dn
        dmom_tot += ms.dmom
        dE_tot += ms.dE
        if nspecies(Eq) > 0
            isp = src.species_map[c]
            if 1 <= isp <= nspecies(Eq)
                idx_sp = iSp0(Eq) + isp - 1
                u[idx_sp] = max(0.0, u[idx_sp] + drho_c)
            end
        end
    end

    rho_new = max(src.rho_floor, rho + m_i * dn_tot * dt)
    mx_new = mx + dmom_tot[1] * dt
    my_new = my + dmom_tot[2] * dt
    mz_new = mz + dmom_tot[3] * dt
    E_new = E_tot + dE_tot * dt
    ke_new = 0.5 * (mx_new * mx_new + my_new * my_new + mz_new * mz_new) / rho_new
    p_new = max(src.p_floor, phys.gamma_m1 * (E_new - ke_new))

    u[ir] = rho_new
    u[imx] = mx_new
    u[imy] = my_new
    u[imz] = mz_new
    u[ip] = p_new
    if use_aniso(Eq)
        dp = p_new - p_val
        u[iPpar(Eq)] = max(src.p_floor, u[iPpar(Eq)] + dp)
    end
    return SVector{NV, Float64}(u)
end

@inline function _apply_multiion_exo_cell(
        phys::MultiIonPhysics{NF, UsePe, NV},
        u_vec::SVector{NV, Float64},
        pos::SVector{3, Float64},
        src::FluidExosphereSource,
        t::Float64,
        dt::Float64,
    )::SVector{NV, Float64} where {NF, UsePe, NV}
    Eq = MultiIonEq{NF, UsePe}
    u = MVector{NV, Float64}(u_vec)

    n_e = 0.0
    @inbounds for f in 1:NF
        n_e += (max(src.rho_floor, u[iFluidRho(Eq, f)]) / phys.mass_ion[f]) * phys.charge_ion[f]
    end
    T_e = UsePe ? max(src.p_floor, u[iPe(Eq)]) / (max(1.0e-30, n_e) * src.kB) :
        max(src.p_floor, u[iFluidP(Eq, 1)]) / (max(1.0e-30, max(src.rho_floor, u[iFluidRho(Eq, 1)]) / phys.mass_ion[1]) * src.kB)

    drho_f = zero(MVector{NF, Float64})
    dmx_f = zero(MVector{NF, Float64})
    dmy_f = zero(MVector{NF, Float64})
    dmz_f = zero(MVector{NF, Float64})
    dE_f = zero(MVector{NF, Float64})

    n_sp = length(src.species_map)
    for c in 1:n_sp
        f_src = clamp(src.species_map[c], 1, NF)
        m_i = phys.mass_ion[f_src]
        rho_f = max(src.rho_floor, u[iFluidRho(Eq, f_src)])
        inv_rho_f = 1.0 / rho_f
        mx_f = u[iFluidMx(Eq, f_src)]
        my_f = u[iFluidMy(Eq, f_src)]
        mz_f = u[iFluidMz(Eq, f_src)]
        u_vel = SVector{3, Float64}(mx_f * inv_rho_f, my_f * inv_rho_f, mz_f * inv_rho_f)
        n_f = rho_f / m_i
        T_f = max(src.p_floor, u[iFluidP(Eq, f_src)]) / (max(1.0e-30, n_f) * src.kB)
        plasma = Exosphere.PlasmaState(n_f, u_vel, T_f, m_i)
        ch_c = _channels_for_species(src.channels, c)

        pm = c <= length(src.product_ion_vec) ? @inbounds(src.product_ion_vec[c]) : get(src.product_ion_map, c, (0, 0))
        if pm[1] > 0 && ch_c isa Exosphere.NonResonantChargeExchange
            f_out_n, f_dst = pm[1], pm[2]
            res = Exosphere.couple_point!(
                src.model, pos, ch_c, plasma;
                x = pos, t = t, species = c, product_neutral_species = f_out_n,
                n_e = n_e, T_e = T_e, kB = src.kB,
            )
            il = res.ion_loss
            ig = res.ion_gain
            m_dst = phys.mass_ion[f_dst]
            drho_f[f_src] += m_i * il.dn * dt
            dmx_f[f_src] += il.dmom[1] * dt
            dmy_f[f_src] += il.dmom[2] * dt
            dmz_f[f_src] += il.dmom[3] * dt
            dE_f[f_src] += il.dE * dt

            drho_f[f_dst] += m_dst * ig.dn * dt
            dmx_f[f_dst] += ig.dmom[1] * dt
            dmy_f[f_dst] += ig.dmom[2] * dt
            dmz_f[f_dst] += ig.dmom[3] * dt
            dE_f[f_dst] += ig.dE * dt
        else
            ms = Exosphere.couple_point!(
                src.model, pos, ch_c, plasma;
                x = pos, t = t, species = c, n_e = n_e, T_e = T_e, kB = src.kB,
            )
            drho_f[f_src] += m_i * ms.dn * dt
            dmx_f[f_src] += ms.dmom[1] * dt
            dmy_f[f_src] += ms.dmom[2] * dt
            dmz_f[f_src] += ms.dmom[3] * dt
            dE_f[f_src] += ms.dE * dt
        end
    end

    @inbounds for f in 1:NF
        rho0 = max(src.rho_floor, u[iFluidRho(Eq, f)])
        mx0 = u[iFluidMx(Eq, f)]; my0 = u[iFluidMy(Eq, f)]; mz0 = u[iFluidMz(Eq, f)]
        p0 = max(src.p_floor, u[iFluidP(Eq, f)])
        E0 = 0.5 * (mx0 * mx0 + my0 * my0 + mz0 * mz0) / rho0 + p0 * phys.inv_gamma_m1[f]

        rho1 = max(src.rho_floor, rho0 + drho_f[f])
        mx1 = mx0 + dmx_f[f]; my1 = my0 + dmy_f[f]; mz1 = mz0 + dmz_f[f]
        E1 = E0 + dE_f[f]
        ke1 = 0.5 * (mx1 * mx1 + my1 * my1 + mz1 * mz1) / rho1
        p1 = max(src.p_floor, phys.gamma_m1[f] * (E1 - ke1))

        u[iFluidRho(Eq, f)] = rho1
        u[iFluidMx(Eq, f)] = mx1
        u[iFluidMy(Eq, f)] = my1
        u[iFluidMz(Eq, f)] = mz1
        u[iFluidP(Eq, f)] = p1
    end
    return SVector{NV, Float64}(u)
end

function LF.apply_exosphere_sources!(
        solver::FluidSolver{Eq}, src::FluidExosphereSource, dt::Float64,
    ) where {Eq}
    dt > 0.0 || return nothing
    phys = solver.phys
    (phys isa MhdPhysics || phys isa MultiIonPhysics) || return nothing
    if solver.grid.is_gpu
        return _gpu_apply_exosphere_sources!(solver, src, dt)
    end

    grid = solver.grid
    nv = Val(nvar(Eq))
    t_now = solver.time
    skip_kin = src.skip_kinetic_active
    use_thr = solver.solver_cfg.use_threading &&
        !(Exosphere.coupling_mode(src.model) === Exosphere.TwoWayCoupling())

    for lev in 0:(n_levels(grid) - 1)
        plo = AMReX.prob_lo(grid, lev)
        dx = AMReX.cell_size(grid, lev)
        u_mf = solver.state_new[lev + 1]
        cs_mf = grid.cell_status[lev + 1]
        _each_fab(u_mf, use_thr, solver._tile_buf; allow_tiling = true) do mfi, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            sarr = AMReX.iarray4(cs_mf, mfi)
            @inbounds for k in rz, j in ry, i in rx
                st = sarr[i, j, k, 1]
                Bit.is_true_leaf(st) || continue
                Bit.is_body(st) && continue
                skip_kin && Bit.is_kinetic_active(st) && continue

                xc, yc, zc = cell_center(plo, dx, i, j, k)
                pos = SVector{3, Float64}(xc, yc, zc)
                uc = _load_svec(arr, i, j, k, nv)
                unew = if phys isa MhdPhysics
                    _apply_singlefluid_exo_cell(phys, uc, pos, src, t_now, dt)
                else
                    _apply_multiion_exo_cell(phys, uc, pos, src, t_now, dt)
                end
                for n in 1:nvar(Eq)
                    arr[i, j, k, n] = unew[n]
                end
            end
        end
    end
    return nothing
end

end # module LingXiaoFluidExosphereExt
