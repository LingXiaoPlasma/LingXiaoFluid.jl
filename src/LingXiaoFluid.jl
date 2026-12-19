@doc raw"""
    LingXiaoFluid

Hybrid Julia + C++ AMReX fluid and magnetohydrodynamics (MHD) solver built on
`AMReX.jl`, mirroring the package structure of `LingXiaoPIC.jl` and the numerical algorithms
of C++ `FLX` / BATS-R-US.
"""
module LingXiaoFluid

using AMReX: AMReX, MPIDistVector, ScratchMultiFabPool, build_amrcore, cache_level_geometries,
    cell_center, face_box_array, invalidate_scratch_pool!, n_levels, with_scratch_mf!,
    write_plotfile
import AMReX: allocate_cell_imf, allocate_cell_mf, allocate_face_mf
using Exosphere: Exosphere
using IonosphereElectrodynamics: AbstractIonosphereFieldModel, DipoleFieldModel, IonosphereSolver,
    eval_B0, eval_ionosphere_u_exb, ionosphere_field_view, map_fac_sample_point, solve_ionosphere!
using Krylov: Krylov
using LinearAlgebra: I, issuccess, lu, mul!, norm
using LinearOperators: LinearOperator
using LingXiaoBase: AbstractAMReXGrid, AbstractCallback, AbstractGeoShape, AbstractPlasmaSimulation,
    AbstractPlasmaUnits, AbstractTimedObject, AbstractUnitSystem, Bit, BoxShape, LingXiaoBase,
    MhdUnits, NormalizedUnits, PlanetaryMhdUnits, QUANTITY_KINDS, ShellShape, SphereShape,
    cell_volume, contains_point, in_expanded_buffer, inv_cell_volume, mark_region_bits!,
    register_refine_shape!, step!, to_code, to_physical
import LingXiaoBase: is_fake_1d, is_fake_2d, mark_refined_cells!, rebuild_status_masks!,
    update_cell_status!
using LingXiaoIO: LingXiaoIO
using MagnetostaticsCore: AbstractMagneticField
using PlasmaPopulations: C_SI, E_SI, KB_SI, ME_SI, MP_SI, MU0_SI
using PrecompileTools: @setup_workload, @compile_workload
using Printf: @printf
using StaticArrays: MVector, SMatrix, SVector
using TimerOutputs: TimerOutput, @timeit, get_timer, print_timer, reset_timer!
import Unitful

include("config.jl")
include("units.jl")
include("equations.jl")
include("grid.jl")
include("reconstruction.jl")
include("fluxes.jl")
include("physics_scalar.jl")
include("physics_mhd.jl")
include("bc.jl")
include("initial_conditions.jl")
include("solver.jl")
include("amr.jl")
include("subcycling.jl")
include("ct.jl")
include("io.jl")
include("physics_multiion.jl")
include("physics_fivemoment.jl")
include("physics_sixmoment.jl")
include("physics_tenmoment.jl")
include("planet.jl")
include("diagnostics.jl")
include("resistive_hall.jl")
include("semi_implicit.jl")
include("implicit.jl")
include("param_reader.jl")
include("fleks_coupling.jl")
include("ionosphere.jl")
include("exosphere.jl")
include("gpu_hooks.jl")

export Bit
export OuterBCType, BC_PERIODIC, BC_FLOAT, BC_FIXED, BC_VARY, BC_REFLECT, BC_INFLOW
export LimiterType, LIMITER_FIRST_ORDER, LIMITER_MINMOD, LIMITER_MC, LIMITER_MC3
export LIMITER_WENO3, LIMITER_WENOZ5, LIMITER_PPM
export FluxSchemeType, FLUX_RUSANOV, FLUX_LINDE, FLUX_SOKOLOV, FLUX_HLLD
export AbstractGeoShape, BoxShape, SphereShape, ShellShape, contains_point
export BCConfig, GridConfig, AmrConfig, SolverConfig

export AbstractUnitSystem, NormalizedUnits, MhdUnits, PlanetaryMhdUnits
export QUANTITY_KINDS, to_code, to_physical

export AbstractEquation, AbstractSingleFluidMhd, AbstractMomentMaxwellEq
export ScalarEq, MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq
export MhdMultiSpeciesEq, MhdHpOpEq
export MultiIonEq, MultiIon2Eq, MultiIonPeEq, ThreeIonFluidPeEq
export FiveMomentEq, SixMomentEq, TenMomentEq
export eq_name, nvar, nflux, nfluid, nspecies, use_b, use_hyp, use_pe, use_aniso, var_names
export iRho, iSp0, iRhoUx, iRhoUy, iRhoUz, iBx, iBy, iBz, iP, iHyp, iPe, iPpar, iEnergy
export iFluidRho, iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidPpar
export iFluidPxx, iFluidPxy, iFluidPxz, iFluidPyy, iFluidPyz, iFluidPzz
export iEx, iEy, iEz, iHypB, iHypE

export FluidGrid, n_levels, face_box_array, cell_volume, inv_cell_volume, cell_center
export allocate_cell_mf, allocate_face_mf, allocate_edge_mf, allocate_cell_imf
export rebuild_status_masks!, update_cell_status!, mark_refined_cells!

export AbstractTimedObject, get_timer, reset_timer!, print_timer

export AbstractLimiter, FirstOrderLimiter, MinmodLimiter, McLimiter, Mc3Limiter
export Weno3Limiter, WenoZ5Limiter, PpmLimiter, stencil_width, required_ghosts
export make_limiter, reconstruct
export AbstractFluxScheme, RusanovFlux, LindeFlux, SokolovFlux, HlldFlux
export make_flux_scheme, hll_combine

export AbstractPhysics, StageInfo, ScalarPhysics, MhdPhysics, MultiIonPhysics
export AbstractResistivityModel, UniformResistivity, SpitzerResistivity, AnomalousResistivity, eval_resistivity
export FiveMomentPhysics, SixMomentPhysics, TenMomentPhysics
export nface_comp, icmax, has_b0, eval_b0, cons_to_prim, prim_to_cons_state
export fast_speed, physical_flux, face_flux, update_cell, after_step_cell
export correct_electron_fluid!, is_spd_pressure, rotate_pressure_tensor

export apply_outer_bc!, apply_body_bc!
export AbstractInitialCondition, ScalarAdvectionIC, ShockTubeIC, AlfvenWaveIC
export OrszagTangIC, MhdBlastIC, GemReconnectIC, extend_mhd_prim
export SixMomentShockTubeIC, TenMomentShockTubeIC, TenMomentGemReconnectIC

export FluidSolver, init_state!, fill_ghost_cells!, compute_fluxes!, replace_coarse_fluxes!
export update_cells!, average_down!, after_step!, compute_dt, advance!, step!, run!
export regrid!, advance_subcycled!
export init_ct_from_potential!, compute_ct_divb, compute_ct_divb_all
export compute_totals, write_plotfile, write_idl_out, save_checkpoint!, load_checkpoint!

export SolarWindTable, read_solar_wind_file
export sample_point, compute_ground_mag, trace_field_line
export advance_semi_implicit_resistivity!, advance_implicit!
export ParamConfig, read_param_in
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export FluidIonosphereCoupler, FluidExosphereSource
export extract_fac!, update_ionosphere!, apply_ionosphere_body_bc!, apply_exosphere_sources!

@setup_workload begin
    @compile_workload begin
        _ = Bit.is_true_leaf(Bit.set_owner(Int32(0)))
        _ = reconstruct(Mc3Limiter(), 1.0, 1.1, 1.3, 1.6, 1.2)
        phys = MhdPhysics(MhdEq)
        wL = SVector{8, Float64}(1.0, 0.1, 0.0, 0.0, 0.75, 1.0, 0.0, 1.0)
        wR = SVector{8, Float64}(0.5, -0.1, 0.0, 0.0, 0.75, -1.0, 0.0, 0.2)
        _ = face_flux(phys, RusanovFlux(), wL, wR, 1, (0.0, 0.0, 0.0))
        _ = face_flux(phys, LindeFlux(), wL, wR, 1, (0.0, 0.0, 0.0))
        _ = face_flux(phys, SokolovFlux(), wL, wR, 1, (0.0, 0.0, 0.0))
        _ = face_flux(phys, HlldFlux(), wL, wR, 1, (0.0, 0.0, 0.0))

        phys_b0 = MhdPhysics(MhdEq; use_b0 = true, dipole_moment = (0.0, 0.0, -1.0))
        _ = face_flux(phys_b0, RusanovFlux(), wL, wR, 1, (0.0, 0.0, -0.1))
        _ = face_flux(phys_b0, HlldFlux(), wL, wR, 1, (0.0, 0.0, -0.1))

        # AMReX-free Array4View hot kernel workload
        nv_mhd = nvar(MhdEq)
        nf_mhd = nflux(MhdEq)
        nfc_mhd = nface_comp(phys)
        u_raw = zeros(Float64, 6 * 6 * 1 * nv_mhd)
        u0_raw = zeros(Float64, 6 * 6 * 1 * nv_mhd)
        fx_raw = zeros(Float64, 6 * 6 * 1 * nfc_mhd)
        fy_raw = zeros(Float64, 6 * 6 * 1 * nfc_mhd)
        fz_raw = zeros(Float64, 6 * 6 * 1 * nfc_mhd)
        cs_raw = fill(Bit.set_owner(Int32(0)), 6 * 6 * 1)
        u0 = prim_to_cons_state(phys, wL)
        for j in 1:6, i in 1:6
            idx0 = ((j - 1) * 6 + (i - 1))
            for n in 1:nv_mhd
                u_raw[idx0 + 36 * (n - 1) + 1] = u0[n]
                u0_raw[idx0 + 36 * (n - 1) + 1] = u0[n]
            end
        end
        GC.@preserve u_raw u0_raw fx_raw fy_raw fz_raw cs_raw begin
            u_v = AMReX.Array4View{Float64}(pointer(u_raw), (-1, -1, 0), (6, 6, 1, nv_mhd))
            u0_v = AMReX.Array4View{Float64}(pointer(u0_raw), (-1, -1, 0), (6, 6, 1, nv_mhd))
            fx_v = AMReX.Array4View{Float64}(pointer(fx_raw), (-1, -1, 0), (6, 6, 1, nfc_mhd))
            fy_v = AMReX.Array4View{Float64}(pointer(fy_raw), (-1, -1, 0), (6, 6, 1, nfc_mhd))
            fz_v = AMReX.Array4View{Float64}(pointer(fz_raw), (-1, -1, 0), (6, 6, 1, nfc_mhd))
            cs_v = AMReX.Array4View{Int32}(pointer(cs_raw), (-1, -1, 0), (6, 6, 1, 1))
            plo = (0.0, 0.0, 0.0)
            dx = (0.1, 0.1, 1.0)
            inv_dx = (10.0, 10.0, 1.0)
            for flx in (RusanovFlux(), LindeFlux(), HlldFlux())
                for lim_w in (MinmodLimiter(), McLimiter(), Mc3Limiter())
                    _compute_fluxes_dir_fab!(
                        u_v, fx_v, 1:3, 1:2, 0:0, Val(1), plo, dx, phys, lim_w, flx, 1.2,
                        Val(nv_mhd), Val(nfc_mhd),
                    )
                    _compute_fluxes_dir_fab!(
                        u_v, fy_v, 1:2, 1:3, 0:0, Val(2), plo, dx, phys, lim_w, flx, 1.2,
                        Val(nv_mhd), Val(nfc_mhd),
                    )
                end
            end
            nfc_b0 = nface_comp(phys_b0)
            fb0_raw = zeros(Float64, 6 * 6 * 1 * nfc_b0)
            GC.@preserve fb0_raw begin
                fb0_v = AMReX.Array4View{Float64}(pointer(fb0_raw), (-1, -1, 0), (6, 6, 1, nfc_b0))
                _compute_fluxes_dir_fab!(
                    u_v, fb0_v, 1:3, 1:2, 0:0, Val(1), plo, dx, phys_b0, Mc3Limiter(), LindeFlux(), 1.2,
                    Val(nv_mhd), Val(nfc_b0),
                )
            end
            _update_cells_fab!(
                u0_v, u_v, cs_v, fx_v, fy_v, fz_v,
                1:2, 1:2, 0:0, plo, dx, inv_dx, (true, true, false),
                0.01, 0.4, StageInfo(1, 2, true, true), phys,
                Val(nv_mhd), Val(nf_mhd), Val(nfc_mhd),
            )
        end

        precompile(FluidGrid, (GridConfig,))
        for p_item in (phys, phys_b0)
            PhysT = typeof(p_item)
            SolverT = FluidSolver{MhdEq, PhysT}
            precompile(FluidSolver, (FluidGrid, PhysT))
            precompile(Core.kwcall, (NamedTuple{(:solver_cfg,), Tuple{SolverConfig}}, Type{FluidSolver}, FluidGrid, PhysT))
            precompile(init_state!, (SolverT, OrszagTangIC))
            precompile(fill_ghost_cells!, (SolverT, Float64))
            precompile(fill_ghost_cells_level!, (SolverT, Int, Float64))
            precompile(compute_fluxes!, (SolverT,))
            precompile(compute_fluxes_level!, (SolverT, Int))
            precompile(update_cells!, (SolverT, Float64, StageInfo))
            precompile(update_cells_level!, (SolverT, Int, Float64, StageInfo))
            precompile(compute_dt, (SolverT,))
            precompile(compute_level_dt, (SolverT, Int))
            precompile(advance!, (SolverT, Float64))
            precompile(step!, (SolverT,))
            precompile(Core.kwcall, (NamedTuple{(:dt,), Tuple{Float64}}, typeof(step!), SolverT))
        end
    end
end

end # module LingXiaoFluid
