@doc raw"""
    FLX

Hybrid Julia + C++ AMReX fluid and magnetohydrodynamics (MHD) solver built on
`AMReX.jl`, mirroring the package structure of `FLEKS.jl` and the numerical algorithms
of C++ `FLX` / BATS-R-US.
"""
module FLX

using AMReX
using Krylov
using LinearAlgebra
using LinearOperators
using OffsetArrays
using PrecompileTools: @setup_workload, @compile_workload
using Printf
using StaticArrays
using TimerOutputs
import Unitful

include("bit.jl")
include("config.jl")
include("units.jl")
include("equations.jl")
include("grid.jl")
include("timing.jl")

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
export FiveMomentEq, SixMomentEq
export eq_name, nvar, nflux, nfluid, nspecies, use_b, use_hyp, use_pe, use_aniso, var_names
export iRho, iSp0, iRhoUx, iRhoUy, iRhoUz, iBx, iBy, iBz, iP, iHyp, iPe, iPpar, iEnergy
export iFluidRho, iFluidMx, iFluidMy, iFluidMz, iFluidP, iFluidPpar
export iEx, iEy, iEz, iHypB, iHypE

export FLXGrid, n_levels, face_box_array, cell_volume, inv_cell_volume, cell_center
export allocate_cell_mf, allocate_face_mf, allocate_cell_imf
export rebuild_status_masks!, update_cell_status!, mark_refined_cells!

export AbstractTimedObject, get_timer, reset_timer!, print_timer

@setup_workload begin
    @compile_workload begin
        _ = Bit.is_true_leaf(Bit.set_owner(Int32(0)))
        _ = nvar(MhdEq)
        _ = nflux(MhdHypPeEq)
        _ = to_code(PlanetaryMhdUnits(), 1.0 * Unitful.u"km", :length)
    end
end

end # module FLX
