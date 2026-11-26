@doc raw"""
    LingXiaoFluid

Hybrid Julia + C++ AMReX fluid and magnetohydrodynamics (MHD) solver built on
`AMReX.jl`, mirroring the package structure of `LingXiaoPIC.jl` and the numerical algorithms
of C++ `FLX` / BATS-R-US.
"""
module LingXiaoFluid

using AMReX: AMReX, write_plotfile
using Krylov: Krylov
using LinearAlgebra: I, norm
using LinearOperators: LinearOperator
using LingXiaoAMReX: AbstractAMReXGrid, MPIDistVector, ScratchMultiFabPool, cell_center,
    invalidate_scratch_pool!, n_levels, register_refine_shape!, with_scratch_mf!,
    write_amrex_plotfile
import LingXiaoAMReX: rebuild_status_masks!, update_cell_status!, mark_refined_cells!
using LingXiaoBase: AbstractCallback, AbstractGeoShape, AbstractPlasmaSimulation,
    AbstractPlasmaUnits, AbstractTimedObject, Bit, LingXiaoBase, contains_point, step!
using LingXiaoIO: LingXiaoIO
using LingXiaoPhysics: BoxShape, C_SI, E_SI, KB_SI, ME_SI, MP_SI, MU0_SI, ShellShape, SphereShape
using PrecompileTools: @setup_workload, @compile_workload
using Printf: @printf
using StaticArrays: MMatrix, MVector, SMatrix, SVector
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
include("io.jl")
include("physics_multiion.jl")
include("physics_fivemoment.jl")
include("planet.jl")
include("diagnostics.jl")
include("semi_implicit.jl")
include("implicit.jl")
include("param_reader.jl")
include("fleks_coupling.jl")

export Bit
export OuterBCType, BC_PERIODIC, BC_FLOAT, BC_FIXED, BC_VARY, BC_REFLECT, BC_INFLOW
export LimiterType, LIMITER_FIRST_ORDER, LIMITER_MINMOD, LIMITER_MC, LIMITER_MC3
export FluxSchemeType, FLUX_RUSANOV, FLUX_LINDE, FLUX_SOKOLOV, FLUX_HLLD
export AbstractGeoShape, BoxShape, SphereShape, ShellShape, contains_point
export BCConfig, GridConfig, AmrConfig, SolverConfig

export AbstractUnitSystem, NormalizedUnits, MhdUnits, PlanetaryMhdUnits
export QUANTITY_KINDS, to_code, to_physical

export AbstractEquation, AbstractSingleFluidMhd
export ScalarEq, MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq
export MhdMultiSpeciesEq, MhdHpOpEq
export MultiIonEq, MultiIon2Eq, MultiIonPeEq, ThreeIonFluidPeEq
export FiveMomentEq
export eq_name, nvar, nflux, nfluid, nspecies, use_b, use_hyp, use_pe, use_aniso, var_names
export iRho, iSp0, iRhoUx, iRhoUy, iRhoUz, iBx, iBy, iBz, iP, iHyp, iPe, iPpar, iEnergy
export iFluidRho, iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidPpar
export iEx, iEy, iEz, iHypB, iHypE

export FluidGrid, n_levels, face_box_array, cell_volume, inv_cell_volume, cell_center
export allocate_cell_mf, allocate_face_mf, allocate_cell_imf
export rebuild_status_masks!, update_cell_status!, mark_refined_cells!

export AbstractTimedObject, get_timer, reset_timer!, print_timer

export AbstractLimiter, FirstOrderLimiter, MinmodLimiter, McLimiter, Mc3Limiter
export make_limiter, reconstruct
export AbstractFluxScheme, RusanovFlux, LindeFlux, SokolovFlux, HlldFlux
export make_flux_scheme, hll_combine

export AbstractPhysics, StageInfo, ScalarPhysics, MhdPhysics, MultiIonPhysics, FiveMomentPhysics
export nface_comp, icmax, eval_b0, cons_to_prim, prim_to_cons_state
export fast_speed, physical_flux, face_flux, update_cell, after_step_cell

export apply_outer_bc!, apply_body_bc!
export AbstractInitialCondition, ScalarAdvectionIC, ShockTubeIC, AlfvenWaveIC
export OrszagTangIC, MhdBlastIC, GemReconnectIC, extend_mhd_prim

export FluidSolver, init_state!, fill_ghost_cells!, compute_fluxes!, replace_coarse_fluxes!
export update_cells!, average_down!, after_step!, compute_dt, advance!, step!, run!
export regrid!, advance_subcycled!
export compute_totals, write_plotfile, write_idl_out

export SolarWindTable, read_solar_wind_file
export sample_point, compute_ground_mag, trace_field_line
export advance_semi_implicit_resistivity!, advance_implicit!
export ParamConfig, read_param_in
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!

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
    end
end

end # module LingXiaoFluid
