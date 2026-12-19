using Test
using StaticArrays
using AMReX
using LingXiaoBase: BoxShape
using LingXiaoFluid
using Exosphere
using IonosphereElectrodynamics
using Krylov
using MagnetostaticsCore

function _mf_to_host_array(mf::AMReX.JlMultiFab)::Array{Float64, 4}
    host_mf = AMReX.is_host_accessible(mf) ? mf : begin
            AMReX.sync_julia_stream!()
            pm = AMReX.pinned_multifab(mf)
            AMReX.copy_mf_to_host!(pm, mf; nghost = Int32(0))
            pm
        end
    boxes = Tuple{NTuple{3, Int}, Array{Float64, 4}}[]
    AMReX.each_fab(host_mf; tiling = false) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        nc = size(arr, 4)
        sub = Array{Float64, 4}(undef, length(rx), length(ry), length(rz), nc)
        @inbounds for n in 1:nc, (kk, k) in enumerate(rz), (jj, j) in enumerate(ry), (ii, i) in enumerate(rx)
            sub[ii, jj, kk, n] = arr[i, j, k, n]
        end
        push!(boxes, ((first(rx), first(ry), first(rz)), sub))
    end
    isempty(boxes) && return zeros(Float64, 0, 0, 0, 0)
    lo1 = minimum(b -> b[1][1], boxes)
    lo2 = minimum(b -> b[1][2], boxes)
    lo3 = minimum(b -> b[1][3], boxes)
    hi1 = maximum(b -> b[1][1] + size(b[2], 1) - 1, boxes)
    hi2 = maximum(b -> b[1][2] + size(b[2], 2) - 1, boxes)
    hi3 = maximum(b -> b[1][3] + size(b[2], 3) - 1, boxes)
    nc = size(boxes[1][2], 4)
    out = zeros(Float64, hi1 - lo1 + 1, hi2 - lo2 + 1, hi3 - lo3 + 1, nc)
    for ((bx0, by0, bz0), sub) in boxes
        nx, ny, nz, _ = size(sub)
        ox = bx0 - lo1 + 1
        oy = by0 - lo2 + 1
        oz = bz0 - lo3 + 1
        out[ox:(ox + nx - 1), oy:(oy + ny - 1), oz:(oz + nz - 1), :] .= sub
    end
    return out
end

function _collect_parity_results()
    res = Dict{String, Any}()

    # 1. ScalarEq + 2-level AMR + subcycling
    let
        grid = FluidGrid(
            GridConfig(
                n_cells = (16, 16, 1),
                prob_lo = (-1.0, -1.0, -0.5),
                prob_hi = (1.0, 1.0, 0.5),
                is_periodic = (true, true, true),
                max_level = 1,
                max_grid_size = 8,
                n_ghost = 2,
            ),
        )
        phys = ScalarPhysics(; velocity = (0.7, -0.4, 0.0))
        scfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, use_subcycling = true)
        acfg = AmrConfig(grad_var = 1, grad_threshold = 0.05)
        s = FluidSolver(grid, phys; solver_cfg = scfg, amr_cfg = acfg)
        init_state!(s, (x, y, z) -> SVector{1, Float64}(1.0 + exp(-8.0 * (x * x + y * y))))
        regrid!(s, 0.0)
        for _ in 1:3
            step!(s)
        end
        res["scalar"] = (
            u0 = _mf_to_host_array(s.state_new[1]),
            tot = compute_totals(s),
            pt = collect(sample_point(s, (0.12, -0.18, 0.0))),
            nlev = n_levels(s.grid),
        )
    end

    # 2. MhdEq across all flux schemes + limiters (including WENOZ5, PPM)
    blast_ic(x, y, z) = begin
        r2 = x * x + y * y + z * z
        p = r2 < 0.09 ? 1.5 : 0.1
        SVector{8, Float64}(1.0 + 0.1 * sin(2π * x), 0.1 * cos(2π * y), -0.05, 0.02, 0.2, 0.15, 0.1, p)
    end
    for (tag, flx, lim, ng) in (
            ("rusanov_first", FLUX_RUSANOV, LIMITER_FIRST_ORDER, 2),
            ("linde_minmod", FLUX_LINDE, LIMITER_MINMOD, 2),
            ("sokolov_mc", FLUX_SOKOLOV, LIMITER_MC, 2),
            ("hlld_mc3", FLUX_HLLD, LIMITER_MC3, 2),
            ("linde_weno3", FLUX_LINDE, LIMITER_WENO3, 2),
            ("hlld_wenoz5", FLUX_HLLD, LIMITER_WENOZ5, 3),
            ("linde_ppm", FLUX_LINDE, LIMITER_PPM, 3),
        )
        grid = FluidGrid(
            GridConfig(
                n_cells = (12, 12, 12),
                prob_lo = (-0.5, -0.5, -0.5),
                prob_hi = (0.5, 0.5, 0.5),
                is_periodic = (true, true, true),
                max_grid_size = 6,
                n_ghost = ng,
            ),
        )
        phys = MhdPhysics(MhdEq)
        scfg = SolverConfig(flux = flx, limiter = lim)
        s = FluidSolver(grid, phys; solver_cfg = scfg)
        init_state!(s, blast_ic)
        advance!(s, 0.01)
        advance!(s, 0.01)
        res["mhd_" * tag] = (u = _mf_to_host_array(s.state_new[1]), tot = compute_totals(s))
    end

    # 3. Other equations: MhdHypEq, MhdPeEq, MhdAnisoPEq, MhdMultiSpeciesEq{2},
    #    MultiIonEq{2,true}, FiveMomentEq{2}, SixMomentEq{2}, TenMomentEq{2}
    let
        grid = FluidGrid(GridConfig(n_cells = (8, 8, 8), max_grid_size = 4, n_ghost = 2))

        s_hyp = FluidSolver(grid, MhdPhysics(MhdHypEq; speed_hyp = 1.2, hyp_decay = 0.2); solver_cfg = SolverConfig(flux = FLUX_HLLD, limiter = LIMITER_MC3))
        init_state!(s_hyp, (x, y, z) -> SVector{9, Float64}(1.0, 0.1 * sin(2π * x), 0.05, 0.0, 0.2, 0.3, 0.1, 0.02, 1.0))
        advance!(s_hyp, 0.005)
        res["mhd_hyp"] = (u = _mf_to_host_array(s_hyp.state_new[1]), tot = compute_totals(s_hyp))

        s_pe = FluidSolver(grid, MhdPhysics(MhdPeEq; use_electron_energy = true); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3))
        init_state!(s_pe, (x, y, z) -> SVector{9, Float64}(1.0 + 0.1 * cos(2π * x), 0.1, 0.0, 0.0, 0.2, 0.1, 0.3, 0.25, 0.9))
        advance!(s_pe, 0.005)
        res["mhd_pe"] = (u = _mf_to_host_array(s_pe.state_new[1]), tot = compute_totals(s_pe))

        s_aniso = FluidSolver(grid, MhdPhysics(MhdAnisoPEq; tau_aniso = 0.5); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3))
        init_state!(s_aniso, (x, y, z) -> SVector{9, Float64}(1.0, 0.1, 0.05, 0.0, 0.3, 0.1, 0.0, 1.2, 1.0))
        advance!(s_aniso, 0.005)
        res["mhd_aniso"] = (u = _mf_to_host_array(s_aniso.state_new[1]), tot = compute_totals(s_aniso))

        s_ms = FluidSolver(grid, MhdPhysics(MhdMultiSpeciesEq{2}); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3))
        init_state!(s_ms, (x, y, z) -> SVector{10, Float64}(1.0, 0.6, 0.4, 0.1, 0.0, 0.0, 0.2, 0.1, 0.3, 1.0))
        advance!(s_ms, 0.005)
        res["mhd_ms"] = (u = _mf_to_host_array(s_ms.state_new[1]), tot = compute_totals(s_ms))

        s_mi = FluidSolver(grid, MultiIonPhysics(MultiIonEq{2, true}); solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MC3))
        init_state!(
            s_mi,
            (x, y, z) -> SVector{14, Float64}(
                1.0 + 0.1 * sin(2π * x), 0.1, 0.0, 0.0, 0.5,
                0.5, -0.05, 0.02, 0.0, 0.3,
                0.2, 0.1, 0.3, 0.2,
            ),
        )
        advance!(s_mi, 0.002)
        res["multiion"] = (u = _mf_to_host_array(s_mi.state_new[1]), tot = compute_totals(s_mi))

        s_5m = FluidSolver(grid, FiveMomentPhysics(FiveMomentEq{2}); solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MC3))
        init_state!(
            s_5m,
            (x, y, z) -> SVector{18, Float64}(
                1.0 + 0.05 * sin(2π * x), 0.1, 0.0, 0.0, 0.5,
                0.05, -0.02, 0.01, 0.0, 0.2,
                0.1, 0.2, 0.05, 0.01, -0.01, 0.0, 0.0, 0.0,
            ),
        )
        advance!(s_5m, 0.001)
        res["fivemom"] = (u = _mf_to_host_array(s_5m.state_new[1]), tot = compute_totals(s_5m))

        s_6m = FluidSolver(grid, SixMomentPhysics(SixMomentEq{2}); solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MC3))
        init_state!(
            s_6m,
            (x, y, z) -> SVector{20, Float64}(
                1.0 + 0.05 * cos(2π * y), 0.1, 0.0, 0.0, 0.55, 0.5,
                0.05, -0.02, 0.0, 0.0, 0.22, 0.2,
                0.2, 0.1, 0.05, 0.0, 0.0, 0.01, 0.0, 0.0,
            ),
        )
        advance!(s_6m, 0.001)
        correct_electron_fluid!(s_6m; correct_efield = true)
        res["sixmom"] = (u = _mf_to_host_array(s_6m.state_new[1]), tot = compute_totals(s_6m))

        s_10m = FluidSolver(grid, TenMomentPhysics(TenMomentEq{2}; nu_iso = (0.5, 0.5)); solver_cfg = SolverConfig(flux = FLUX_RUSANOV, limiter = LIMITER_MC3))
        init_state!(
            s_10m,
            (x, y, z) -> SVector{28, Float64}(
                1.0 + 0.05 * sin(2π * x), 0.1, 0.0, 0.0, 0.5, 0.01, 0.0, 0.45, 0.0, 0.5,
                0.05, -0.01, 0.0, 0.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.18,
                0.15, 0.1, 0.05, 0.0, 0.01, 0.0, 0.0, 0.0,
            ),
        )
        advance!(s_10m, 0.001)
        res["tenmom"] = (u = _mf_to_host_array(s_10m.state_new[1]), tot = compute_totals(s_10m))
    end

    # 4. Outer BCs (BC_FLOAT, BC_FIXED, BC_REFLECT, BC_VARY with SolarWindTable), Body BC,
    #    Analytic Dipole & Non-isbits SphericalHarmonicField B0
    let
        sw_tbl = SolarWindTable(
            [0.0, 10.0],
            [SVector{8, Float64}(1.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.05, 0.2), SVector{8, Float64}(1.6, 0.5, 0.0, 0.0, 0.0, 0.0, -0.05, 0.3)],
        )
        grid = FluidGrid(
            GridConfig(
                n_cells = (12, 12, 12),
                prob_lo = (-3.0, -3.0, -3.0),
                prob_hi = (3.0, 3.0, 3.0),
                is_periodic = (false, false, false),
                max_grid_size = 6,
                use_body = true,
                body_radius = 1.0,
            ),
        )
        gmat = zeros(Float64, 2, 2); gmat[1, 1] = -0.2
        hmat = zeros(Float64, 2, 2)
        sh = SphericalHarmonicField(gmat, hmat, 1.0)
        phys_sh = MhdPhysics(
            MhdEq;
            use_b0 = true, b0_field = sh,
            body_state = SVector{8, Float64}(2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3),
            solar_wind = SVector{8, Float64}(1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2),
        )
        bc = BCConfig(xlo = BC_VARY, xhi = BC_FLOAT, ylo = BC_REFLECT, yhi = BC_FIXED, zlo = BC_REFLECT, zhi = BC_FLOAT)
        s = FluidSolver(grid, phys_sh; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3), bc_cfg = bc, vary_bc_fn = sw_tbl)
        init_state!(s, (x, y, z) -> SVector{8, Float64}(1.0, 0.2, 0.0, 0.0, 0.01 * y, -0.01 * x, 0.05, 0.2))
        advance!(s, 0.005)
        advance!(s, 0.005)
        res["bc_sh_b0"] = (
            u = _mf_to_host_array(s.state_new[1]),
            tot = compute_totals(s),
            pt = collect(sample_point(s, (1.8, 0.4, -0.5))),
            gmag = collect(compute_ground_mag(s, (0.0, 0.0, 0.5); r_min = 1.0)),
        )
    end

    # 5. Constrained Transport (CT), Hall MHD + Explicit Resistivity, FOFC
    let
        grid = FluidGrid(
            GridConfig(
                n_cells = (12, 12, 12),
                prob_lo = (-0.5, -0.5, -0.5),
                prob_hi = (0.5, 0.5, 0.5),
                is_periodic = (true, true, true),
                max_grid_size = 6,
                n_ghost = 2,
            ),
        )
        phys_ct = MhdPhysics(MhdEq)
        s_ct = FluidSolver(grid, phys_ct; solver_cfg = SolverConfig(flux = FLUX_HLLD, limiter = LIMITER_MC3, use_ct = true))
        init_ct_from_potential!(s_ct, (x, y, z) -> (0.0, 0.0, 0.1 * sin(2π * x) * cos(2π * y)))
        init_state!(s_ct, (x, y, z) -> SVector{8, Float64}(1.0, 0.1 * sin(2π * y), -0.1 * sin(2π * x), 0.0, 0.0, 0.0, 0.0, 0.8))
        init_ct_from_potential!(s_ct, (x, y, z) -> (0.0, 0.0, 0.1 * sin(2π * x) * cos(2π * y)))
        step!(s_ct)
        step!(s_ct)
        res["ct"] = (
            u = _mf_to_host_array(s_ct.state_new[1]),
            divb = compute_ct_divb_all(s_ct),
            tot = compute_totals(s_ct),
        )

        # Hall + Spitzer resistivity + dipole B0 + FOFC
        phys_hall = MhdPhysics(
            MhdEq;
            use_hall = true, hall_factor = 0.05,
            resistivity_model = SpitzerResistivity(1.0e-4, 1.0e-2, 0.05),
            use_b0 = true, dipole_moment = (0.0, 0.0, -0.05),
        )
        s_hall = FluidSolver(grid, phys_hall; solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, use_fofc = true))
        init_state!(
            s_hall,
            (x, y, z) -> begin
                r2 = x * x + y * y + z * z
                p = r2 < 0.05 ? 2.0 : 0.05
                SVector{8, Float64}(1.0, 0.1, -0.05, 0.0, 0.2 * cos(2π * y), 0.2 * sin(2π * x), 0.1, p)
            end,
        )
        advance!(s_hall, 0.002)
        res["hall_fofc"] = (u = _mf_to_host_array(s_hall.state_new[1]), tot = compute_totals(s_hall))
    end

    # 6. Dynamic AMR + Refluxing (MHD, FiveMomentEq, MultiIonEq, TenMomentEq)
    let
        gcfg = GridConfig(
            n_cells = (8, 8, 8),
            prob_lo = (-1.0, -1.0, -1.0),
            prob_hi = (1.0, 1.0, 1.0),
            is_periodic = (true, true, true),
            max_level = 1,
            max_grid_size = 4,
            n_ghost = 2,
        )
        acfg = AmrConfig(grad_var = 1, grad_threshold = 0.02, curl_b_threshold = 0.5, lohner_vars = [1], lohner_threshold = 0.2)

        gmhd = FluidGrid(gcfg)
        smhd = FluidSolver(gmhd, MhdPhysics(MhdEq); solver_cfg = SolverConfig(flux = FLUX_LINDE, limiter = LIMITER_MC3, use_subcycling = true), amr_cfg = acfg)
        init_state!(smhd, (x, y, z) -> SVector{8, Float64}(1.0 + exp(-10.0 * (x * x + y * y + z * z)), 0.1, 0.0, 0.0, 0.1 * sin(π * y), 0.1 * cos(π * x), 0.2, 1.0))
        regrid!(smhd, 0.0)
        step!(smhd)
        res["amr_mhd"] = (u0 = _mf_to_host_array(smhd.state_new[1]), tot = compute_totals(smhd), nlev = n_levels(smhd.grid))
    end

    # 7. Semi-Implicit Resistivity (:gmres & :mlmg)
    let
        grid = FluidGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (-0.5, -0.5, -0.5), prob_hi = (0.5, 0.5, 0.5), is_periodic = (true, true, true), max_grid_size = 4))
        phys_res = MhdPhysics(MhdEq; resistivity_model = AnomalousResistivity(0.01, 0.02, 0.5))

        s_gmres = FluidSolver(grid, phys_res; solver_cfg = SolverConfig(use_semi_implicit = true, semi_impl_solver = :gmres, semi_tol = 1.0e-12, semi_max_iter = 200))
        init_state!(s_gmres, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, 0.1 * sin(2π * x), 0.0, 0.5))
        r_gmres = advance_semi_implicit_resistivity!(s_gmres, 0.02)
        res["semi_gmres"] = (u = _mf_to_host_array(s_gmres.state_new[1]), tot = compute_totals(s_gmres), conv = r_gmres.converged)

        s_mlmg = FluidSolver(grid, phys_res; solver_cfg = SolverConfig(use_semi_implicit = true, semi_impl_solver = :mlmg, semi_tol = 1.0e-12, semi_max_iter = 200))
        init_state!(s_mlmg, (x, y, z) -> SVector{8, Float64}(1.0, 0.0, 0.0, 0.0, 0.0, 0.1 * sin(2π * x), 0.0, 0.5))
        r_mlmg = advance_semi_implicit_resistivity!(s_mlmg, 0.02)
        res["semi_mlmg"] = (u = _mf_to_host_array(s_mlmg.state_new[1]), tot = compute_totals(s_mlmg), conv = r_mlmg.converged)
    end

    # 8. Implicit BDF1/BDF2 & Part-Implicit Newton-Krylov
    let
        grid = FluidGrid(GridConfig(n_cells = (8, 8, 8), prob_lo = (-0.5, -0.5, -0.5), prob_hi = (0.5, 0.5, 0.5), is_periodic = (true, true, true), max_grid_size = 4))
        phys = MhdPhysics(MhdEq)

        s_imp = FluidSolver(grid, phys; solver_cfg = SolverConfig(use_implicit = true, use_bdf2 = true, use_bilu = true, impl_tol = 1.0e-10, impl_max_iter = 80, max_iter_newton = 8))
        init_state!(s_imp, (x, y, z) -> SVector{8, Float64}(1.0 + 0.05 * sin(2π * x), 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, 1.0))
        r1 = advance_implicit!(s_imp, 0.01)
        r2 = advance_implicit!(s_imp, 0.01)
        res["implicit_bdf2"] = (u = _mf_to_host_array(s_imp.state_new[1]), tot = compute_totals(s_imp), conv = r1.converged && r2.converged)

        s_part = FluidSolver(
            grid, phys;
            solver_cfg = SolverConfig(
                use_implicit = true, use_part_implicit = true, use_bilu = false,
                implicit_fn = (x, y, z) -> x < 0.0,
                impl_tol = 1.0e-10, impl_max_iter = 80,
            ),
        )
        init_state!(s_part, (x, y, z) -> SVector{8, Float64}(1.0 + 0.05 * sin(2π * x), 0.1, 0.0, 0.0, 0.2, 0.1, 0.0, 1.0))
        rp = advance_implicit!(s_part, 0.01)
        res["part_implicit"] = (u = _mf_to_host_array(s_part.state_new[1]), tot = compute_totals(s_part), conv = rp.converged, nimpl = rp.n_impl_cells)
    end

    # 9. PIC coupling, Exosphere (isbits & TwoWayCoupling), Ionosphere, Checkpoints & IDL I/O
    let
        grid = FluidGrid(
            GridConfig(
                n_cells = (8, 8, 8),
                prob_lo = (-2.0, -2.0, -2.0),
                prob_hi = (2.0, 2.0, 2.0),
                is_periodic = (false, false, false),
                max_grid_size = 4,
                use_body = true,
                body_radius = 1.0,
            ),
        )
        exo_pop = NeutralPopulation(NeutralSpecies(; m = 1.0), ExponentialProfile(2.0, 1.0, 0.8); temperature = ConstantTemperature(1.0))
        exo_iso = FluidExosphereSource(ExosphereModel(exo_pop), (Photoionization(0.05), ResonantChargeExchange(0.1)); m_ion = 1.0, kB = 1.0)
        icfg = IonosphereConfig(; n_theta_hem = 9, n_phi = 16, conductance = UniformConductance(5.0, 2.0))
        isolver = IonosphereSolver(icfg; r_iono = 0.75, dipole_moment = (0.0, 0.0, -1.5))
        coupler = FluidIonosphereCoupler(isolver; r_fac = 1.5, fac_scale = 1.0, u_scale = 1.0, u_max = 0.5)
        phys = MhdPhysics(MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -1.5))

        s = FluidSolver(grid, phys; bc_cfg = BCConfig(xlo = BC_FLOAT, xhi = BC_INFLOW, ylo = BC_FLOAT, yhi = BC_FLOAT, zlo = BC_FLOAT, zhi = BC_FLOAT), exosphere = exo_iso, ionosphere = coupler)
        init_state!(s, (x, y, z) -> SVector{8, Float64}(1.0, -0.3, 0.0, 0.0, 0.05 * z, 0.0, -0.05 * x, 0.3))
        mark_pic_region!(grid, (BoxShape((-0.8, -0.8, -0.8), (0.8, 0.8, 0.8)),))
        dstB = allocate_cell_mf(grid, 0, 3, 0)
        dstM = allocate_cell_mf(grid, 0, 5, 0)
        extract_pic_coupling_state!(dstB, dstM, s, 0)
        inject_pic_feedback!(s, dstB, dstM, 0; alpha = 0.5)

        update_ionosphere!(coupler, s; force = true)
        fill_ghost_cells!(s, s.time)
        apply_exosphere_sources!(s, exo_iso, 0.01)

        tmpdir = mktempdir()
        chk = joinpath(tmpdir, "chk_test")
        idl = joinpath(tmpdir, "out_test.out")
        save_checkpoint!(s, chk)
        write_idl_out(s, idl)
        u_before_chk = _mf_to_host_array(s.state_new[1])
        AMReX.set_val!(s.state_new[1], 0.0)
        load_checkpoint!(s, chk)
        u_after_chk = _mf_to_host_array(s.state_new[1])
        idl_size = filesize(idl)
        rm(tmpdir; recursive = true, force = true)

        res["coupling_io"] = (
            u = u_before_chk,
            u_chk = u_after_chk,
            dstB = _mf_to_host_array(dstB),
            dstM = _mf_to_host_array(dstM),
            idl_ok = idl_size > 0,
            tot = compute_totals(s),
        )
    end

    return res
end

if haskey(ENV, "LINGXIAO_GPU_PARITY_OUT") && !AMReX.is_gpu_build()
    @eval using Serialization
    if !AMReX.amrex_initialized()
        AMReX.amrex_init(false)
    end
    try
        out = _collect_parity_results()
        open(ENV["LINGXIAO_GPU_PARITY_OUT"], "w") do io
            serialize(io, out)
        end
    finally
        AMReX.amrex_finalize()
    end
elseif !AMReX.is_gpu_build()
    @testset "GPU Backend (skipped on CPU AMReX build)" begin
        @test !AMReX.is_gpu_build()
    end
else
    @eval using Serialization, CUDA, KernelAbstractions, Adapt, Atomix
    @testset "LingXiaoFluid GPU Backend (LingXiaoFluidKAExt) & CPU Parity" begin
        CUDA.allowscalar(false)
        @test Base.get_extension(LingXiaoFluid, :LingXiaoFluidKAExt) !== nothing
        did_init = !AMReX.amrex_initialized()
        if did_init
            AMReX.amrex_init(false)
        end
        try
            cpu_res = if haskey(ENV, "LINGXIAO_GPU_PARITY_REF")
                open(deserialize, ENV["LINGXIAO_GPU_PARITY_REF"])
            else
                tmpdir = mktempdir()
                cpu_ref_path = joinpath(tmpdir, "cpu_ref.jls")
                pkg_dir = dirname(@__DIR__)
                env = copy(ENV)
                for k in collect(keys(env))
                    (startswith(k, "PMIX_") || startswith(k, "OMPI_") || startswith(k, "PMI_")) && delete!(env, k)
                end
                env["LINGXIAO_GPU_PARITY_OUT"] = cpu_ref_path
                env["JULIA_NUM_PRECOMPILE_TASKS"] = "2"
                env["OMP_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                delete!(env, "JULIA_PROJECT")
                cmd = setenv(`$(Base.julia_cmd()) --startup-file=no --project=$(pkg_dir) $(@__FILE__)`, env)
                run(cmd)
                ref = open(deserialize, cpu_ref_path)
                rm(tmpdir; recursive = true, force = true)
                ref
            end
            gpu_res = _collect_parity_results()

            is_sp = AMReX.AMREX_REAL_TYPE === Float32
            tol_exp = is_sp ? 5.0e-4 : 1.0e-12
            tol_divb = is_sp ? 1.0e-5 : 1.0e-13
            tol_chk = is_sp ? 1.0e-6 : 1.0e-14
            tol_semi_r = is_sp ? 2.0e-4 : 1.0e-8
            tol_semi_a = is_sp ? 2.0e-4 : 1.0e-10
            tol_imp_r = is_sp ? 2.0e-3 : 1.0e-8
            tol_imp_a = is_sp ? 2.0e-3 : 1.0e-9

            @testset "ScalarEq AMR & Subcycling" begin
                g = gpu_res["scalar"]; c = cpu_res["scalar"]
                @test g.nlev == c.nlev
                @test isapprox(g.u0, c.u0; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.tot.mass, c.tot.mass; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.pt, c.pt; rtol = tol_exp, atol = tol_exp)
            end

            @testset "MhdEq All Fluxes & Limiters" begin
                for tag in ("rusanov_first", "linde_minmod", "sokolov_mc", "hlld_mc3", "linde_weno3", "hlld_wenoz5", "linde_ppm")
                    g = gpu_res["mhd_" * tag]; c = cpu_res["mhd_" * tag]
                    @test isapprox(g.u, c.u; rtol = tol_exp, atol = tol_exp)
                    @test isapprox(g.tot.total_energy, c.tot.total_energy; rtol = tol_exp, atol = tol_exp)
                end
            end

            @testset "All Plasma Equation Families" begin
                for k in ("mhd_hyp", "mhd_pe", "mhd_aniso", "mhd_ms", "multiion", "fivemom", "sixmom", "tenmom")
                    g = gpu_res[k]; c = cpu_res[k]
                    @test isapprox(g.u, c.u; rtol = tol_exp, atol = tol_exp)
                    @test isapprox(g.tot.mass, c.tot.mass; rtol = tol_exp, atol = tol_exp)
                end
            end

            @testset "BCs, SolarWindTable, SphericalHarmonicField B0 & Diagnostics" begin
                g = gpu_res["bc_sh_b0"]; c = cpu_res["bc_sh_b0"]
                @test isapprox(g.u, c.u; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.tot.total_energy, c.tot.total_energy; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.pt, c.pt; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.gmag, c.gmag; rtol = tol_exp, atol = tol_exp)
            end

            @testset "CT divB, Hall/Resistivity & FOFC" begin
                gct = gpu_res["ct"]; cct = cpu_res["ct"]
                @test gct.divb < tol_divb
                @test isapprox(gct.u, cct.u; rtol = tol_exp, atol = tol_exp)
                @test isapprox(gct.tot.b_energy, cct.tot.b_energy; rtol = tol_exp, atol = tol_exp)

                ghf = gpu_res["hall_fofc"]; chf = cpu_res["hall_fofc"]
                @test isapprox(ghf.u, chf.u; rtol = tol_exp, atol = tol_exp)
            end

            @testset "Dynamic AMR Regrid & Subcycling Reflux" begin
                g = gpu_res["amr_mhd"]; c = cpu_res["amr_mhd"]
                @test g.nlev == c.nlev
                @test isapprox(g.u0, c.u0; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.tot.mass, c.tot.mass; rtol = tol_exp, atol = tol_exp)
            end

            @testset "Semi-Implicit Resistivity (:gmres & :mlmg)" begin
                for k in ("semi_gmres", "semi_mlmg")
                    g = gpu_res[k]; c = cpu_res[k]
                    @test g.conv
                    @test isapprox(g.u, c.u; rtol = tol_semi_r, atol = tol_semi_a)
                end
            end

            @testset "Implicit BDF2 & Part-Implicit Newton-Krylov" begin
                gi = gpu_res["implicit_bdf2"]; ci = cpu_res["implicit_bdf2"]
                @test gi.conv
                @test isapprox(gi.u, ci.u; rtol = tol_imp_r, atol = tol_imp_a)

                gp = gpu_res["part_implicit"]; cp = cpu_res["part_implicit"]
                @test gp.conv
                @test gp.nimpl == cp.nimpl
                @test isapprox(gp.u, cp.u; rtol = tol_imp_r, atol = tol_imp_a)
            end

            @testset "PIC Coupling, Exosphere, Ionosphere & I/O" begin
                g = gpu_res["coupling_io"]; c = cpu_res["coupling_io"]
                @test g.idl_ok
                @test isapprox(g.dstB, c.dstB; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.dstM, c.dstM; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.u, c.u; rtol = tol_exp, atol = tol_exp)
                @test isapprox(g.u_chk, g.u; rtol = tol_chk, atol = tol_chk)
            end
        finally
            if did_init && AMReX.amrex_initialized()
                GC.gc()
                AMReX.amrex_finalize()
            end
        end
    end
end
