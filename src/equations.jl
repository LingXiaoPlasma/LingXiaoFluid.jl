# Compile-time Equation Traits for LingXiaoFluid.jl (mirroring FLX include/eq/*.h)
#
# In C++ FLX, selecting an equation module requires recompiling a separate binary via
# `Config.pl -e=<Eq>`. In Julia, singleton types under `AbstractEquation` provide identical
# compile-time specialization via multiple dispatch in a single package.

"""
    AbstractEquation

Supertype for all compile-time equation descriptors. Every concrete subtype defines
compile-time traits (`nvar`, `nflux`, `nfluid`, `use_b`, `use_hyp`, `use_pe`, `use_aniso`,
`var_names`, and 1-based component indices for `OffsetArray` state access).
"""
abstract type AbstractEquation end

"""
    ScalarEq

Single scalar advection equation (`nvar = 1`: `Rho`).
"""
struct ScalarEq <: AbstractEquation end

"""
    MhdEq

Single-fluid ideal MHD (`nvar = 8`: `Rho, Mx, My, Mz, Bx, By, Bz, P`).
"""
struct MhdEq <: AbstractEquation end

"""
    MhdHypEq

Ideal MHD with hyperbolic GLM divergence cleaning (`nvar = 9`: adds `Hyp`).
"""
struct MhdHypEq <: AbstractEquation end

"""
    MhdPeEq

Ideal MHD with separate electron pressure (`nvar = 9`: adds `Pe`).
"""
struct MhdPeEq <: AbstractEquation end

"""
    MhdHypPeEq

Ideal MHD with both hyperbolic GLM cleaning and electron pressure (`nvar = 10`).
"""
struct MhdHypPeEq <: AbstractEquation end

"""
    MhdAnisoPEq

Ideal MHD with anisotropic ion pressure (`nvar = 9`: adds `Ppar`).
"""
struct MhdAnisoPEq <: AbstractEquation end

"""
    MhdMultiSpeciesEq{NS}

Single-fluid MHD carrying `NS` advected ion species densities (generalizes `MhdHpOp` for `NS = 2`).
State layout: `(Rho, Sp1..SpNS, Mx, My, Mz, Bx, By, Bz, P)`.
"""
struct MhdMultiSpeciesEq{NS} <: AbstractEquation end

"""
    MultiIonEq{NF, UsePe}

Multi-ion MHD with `NF` separate ion fluids (each with `Rho, Mx, My, Mz, P`), shared `Bx, By, Bz`,
and optional electron pressure `Pe` (`UsePe::Bool`). Generalizes `MultiIon` (`NF=2, UsePe=false`),
`MultiIonPe` (`NF=2, UsePe=true`), and `ThreeIonFluidPe` (`NF=3, UsePe=true`).
"""
struct MultiIonEq{NF, UsePe} <: AbstractEquation end

"""
    FiveMomentEq{NF}

Five-moment multi-fluid plasma coupled to Maxwell's equations (`NF` fluids + `Bx, By, Bz, Ex, Ey, Ez`
+ GLM scalars `HypB, HypE`).
"""
struct FiveMomentEq{NF} <: AbstractEquation end

"""
    SixMomentEq{NF}

Six-moment multi-fluid plasma with anisotropic parallel pressure per fluid + Maxwell's equations.
"""
struct SixMomentEq{NF} <: AbstractEquation end

"""
    TenMomentEq{NF}

Ten-moment multi-fluid plasma with full symmetric pressure tensor per fluid
(`Rho, Mx, My, Mz, Pxx, Pxy, Pxz, Pyy, Pyz, Pzz`) coupled to Maxwell's equations
(`Bx, By, Bz, Ex, Ey, Ez, HypB, HypE`), following the Gkeyll multi-fluid model.
"""
struct TenMomentEq{NF} <: AbstractEquation end

# Convenience aliases matching C++ FLX equation names
const MhdHpOpEq = MhdMultiSpeciesEq{2}
const MultiIon2Eq = MultiIonEq{2, false}
const MultiIonPeEq = MultiIonEq{2, true}
const ThreeIonFluidPeEq = MultiIonEq{3, true}
const AbstractMomentMaxwellEq = Union{FiveMomentEq, SixMomentEq, TenMomentEq}

# ==============================================================================
# Default Trait Queries (compile-time constants)
# ==============================================================================
@inline eq_name(::Type{ScalarEq}) = "Scalar"
@inline eq_name(::Type{MhdEq}) = "Ideal MHD"
@inline eq_name(::Type{MhdHypEq}) = "Ideal MHD + Hyp"
@inline eq_name(::Type{MhdPeEq}) = "Ideal MHD + Pe"
@inline eq_name(::Type{MhdHypPeEq}) = "Ideal MHD + Hyp + Pe"
@inline eq_name(::Type{MhdAnisoPEq}) = "Anisotropic MHD"
@inline eq_name(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = "MHD ($NS species)"
@inline eq_name(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = UsePe ? "MultiIon($NF)+Pe" : "MultiIon($NF)"
@inline eq_name(::Type{FiveMomentEq{NF}}) where {NF} = "FiveMoment($NF)"
@inline eq_name(::Type{SixMomentEq{NF}}) where {NF} = "SixMoment($NF)"
@inline eq_name(::Type{TenMomentEq{NF}}) where {NF} = "TenMoment($NF)"

@inline nvar(::Type{ScalarEq})::Int = 1
@inline nvar(::Type{MhdEq})::Int = 8
@inline nvar(::Type{MhdHypEq})::Int = 9
@inline nvar(::Type{MhdPeEq})::Int = 9
@inline nvar(::Type{MhdHypPeEq})::Int = 10
@inline nvar(::Type{MhdAnisoPEq})::Int = 9
@inline nvar(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 8 + NS
@inline nvar(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = 5 * NF + 3 + (UsePe ? 1 : 0)
@inline nvar(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 8
@inline nvar(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 8
@inline nvar(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 8

# Number of flux components (for MHD/multi-fluid, adds energy flux per fluid beyond nvar;
# for TenMomentEq the 6 conservative second-moment tensor fluxes already carry total energy)
@inline nflux(::Type{ScalarEq})::Int = 1
@inline nflux(::Type{MhdEq})::Int = 9
@inline nflux(::Type{MhdHypEq})::Int = 10
@inline nflux(::Type{MhdPeEq})::Int = 10
@inline nflux(::Type{MhdHypPeEq})::Int = 11
@inline nflux(::Type{MhdAnisoPEq})::Int = 10
@inline nflux(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 9 + NS
@inline nflux(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = nvar(MultiIonEq{NF, UsePe}) + NF
@inline nflux(::Type{FiveMomentEq{NF}}) where {NF} = nvar(FiveMomentEq{NF}) + NF
@inline nflux(::Type{SixMomentEq{NF}}) where {NF} = nvar(SixMomentEq{NF}) + NF
@inline nflux(::Type{TenMomentEq{NF}}) where {NF} = nvar(TenMomentEq{NF})

@inline nfluid(::Type{<:AbstractEquation})::Int = 1
@inline nfluid(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = NF
@inline nfluid(::Type{FiveMomentEq{NF}}) where {NF} = NF
@inline nfluid(::Type{SixMomentEq{NF}}) where {NF} = NF
@inline nfluid(::Type{TenMomentEq{NF}}) where {NF} = NF

@inline nspecies(::Type{<:AbstractEquation})::Int = 0
@inline nspecies(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = NS

@inline use_b(::Type{ScalarEq})::Bool = false
@inline use_b(::Type{<:AbstractEquation})::Bool = true

@inline use_hyp(::Type{<:AbstractEquation})::Bool = false
@inline use_hyp(::Type{MhdHypEq})::Bool = true
@inline use_hyp(::Type{MhdHypPeEq})::Bool = true
@inline use_hyp(::Type{FiveMomentEq{NF}}) where {NF} = true
@inline use_hyp(::Type{SixMomentEq{NF}}) where {NF} = true
@inline use_hyp(::Type{TenMomentEq{NF}}) where {NF} = true

@inline use_pe(::Type{<:AbstractEquation})::Bool = false
@inline use_pe(::Type{MhdPeEq})::Bool = true
@inline use_pe(::Type{MhdHypPeEq})::Bool = true
@inline use_pe(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = UsePe

@inline use_aniso(::Type{<:AbstractEquation})::Bool = false
@inline use_aniso(::Type{MhdAnisoPEq})::Bool = true
@inline use_aniso(::Type{SixMomentEq{NF}}) where {NF} = true
@inline use_aniso(::Type{TenMomentEq{NF}}) where {NF} = true

# ==============================================================================
# 1-Based Component Indices (for Julia OffsetArray 4th dimension)
# ==============================================================================
const AbstractSingleFluidMhd = Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq, MhdMultiSpeciesEq}

@inline iRho(::Type{ScalarEq})::Int = 1
@inline iRho(::Type{<:AbstractSingleFluidMhd})::Int = 1

@inline iSp0(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 2
@inline iSp0(::Type{<:AbstractEquation})::Int = 0

@inline iRhoUx(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 2
@inline iRhoUy(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 3
@inline iRhoUz(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 4
@inline iBx(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 5
@inline iBy(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 6
@inline iBz(::Type{<:Union{MhdEq, MhdHypEq, MhdPeEq, MhdHypPeEq, MhdAnisoPEq}})::Int = 7

@inline iRhoUx(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 2 + NS
@inline iRhoUy(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 3 + NS
@inline iRhoUz(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 4 + NS
@inline iBx(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 5 + NS
@inline iBy(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 6 + NS
@inline iBz(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 7 + NS
@inline iP(::Type{MhdMultiSpeciesEq{NS}}) where {NS} = 8 + NS

@inline iP(::Type{MhdEq})::Int = 8
@inline iHyp(::Type{MhdHypEq})::Int = 8
@inline iP(::Type{MhdHypEq})::Int = 9

@inline iPe(::Type{MhdPeEq})::Int = 8
@inline iP(::Type{MhdPeEq})::Int = 9

@inline iHyp(::Type{MhdHypPeEq})::Int = 8
@inline iPe(::Type{MhdHypPeEq})::Int = 9
@inline iP(::Type{MhdHypPeEq})::Int = 10

@inline iPpar(::Type{MhdAnisoPEq})::Int = 8
@inline iP(::Type{MhdAnisoPEq})::Int = 9

# Defaults for absent optional variables (0 = kNone)
@inline iHyp(::Type{<:AbstractEquation})::Int = 0
@inline iPe(::Type{<:AbstractEquation})::Int = 0
@inline iPpar(::Type{<:AbstractEquation})::Int = 0
@inline iEnergy(::Type{Eq}) where {Eq <: AbstractSingleFluidMhd} = nvar(Eq) + 1

# MultiIonEq{NF, UsePe} layout:
#   Fluid 1: Rho1, Mx1, My1, Mz1, P1 (1..5)
#   ...
#   Fluid NF: (5*(f-1)+1 .. 5*f)
#   Bx, By, Bz: 5*NF + 1 .. 5*NF + 3
#   Pe (if UsePe): 5*NF + 4
@inline iFluidRho(::Type{MultiIonEq{NF, UsePe}}, f::Int) where {NF, UsePe} = 5 * (f - 1) + 1
@inline iFluidMx(::Type{MultiIonEq{NF, UsePe}}, f::Int) where {NF, UsePe} = 5 * (f - 1) + 2
@inline iFluidMy(::Type{MultiIonEq{NF, UsePe}}, f::Int) where {NF, UsePe} = 5 * (f - 1) + 3
@inline iFluidMz(::Type{MultiIonEq{NF, UsePe}}, f::Int) where {NF, UsePe} = 5 * (f - 1) + 4
@inline iFluidP(::Type{MultiIonEq{NF, UsePe}}, f::Int) where {NF, UsePe} = 5 * (f - 1) + 5
@inline iBx(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = 5 * NF + 1
@inline iBy(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = 5 * NF + 2
@inline iBz(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = 5 * NF + 3
@inline iPe(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe} = UsePe ? 5 * NF + 4 : 0

# FiveMomentEq{NF} layout:
#   Fluid f in 1..NF: (5*(f-1)+1 .. 5*f) -> Rho, Mx, My, Mz, P
#   Fields: Bx, By, Bz, Ex, Ey, Ez, HypB, HypE -> 5*NF + 1 .. 5*NF + 8
@inline iFluidRho(::Type{FiveMomentEq{NF}}, f::Int) where {NF} = 5 * (f - 1) + 1
@inline iFluidMx(::Type{FiveMomentEq{NF}}, f::Int) where {NF} = 5 * (f - 1) + 2
@inline iFluidMy(::Type{FiveMomentEq{NF}}, f::Int) where {NF} = 5 * (f - 1) + 3
@inline iFluidMz(::Type{FiveMomentEq{NF}}, f::Int) where {NF} = 5 * (f - 1) + 4
@inline iFluidP(::Type{FiveMomentEq{NF}}, f::Int) where {NF} = 5 * (f - 1) + 5
@inline iBx(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 1
@inline iBy(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 2
@inline iBz(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 3
@inline iEx(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 4
@inline iEy(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 5
@inline iEz(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 6
@inline iHypB(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 7
@inline iHypE(::Type{FiveMomentEq{NF}}) where {NF} = 5 * NF + 8

# SixMomentEq{NF} layout:
#   Fluid f in 1..NF: (6*(f-1)+1 .. 6*f) -> Rho, Mx, My, Mz, Ppar, P
#   Fields: Bx, By, Bz, Ex, Ey, Ez, HypB, HypE -> 6*NF + 1 .. 6*NF + 8
@inline iFluidRho(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 1
@inline iFluidMx(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 2
@inline iFluidMy(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 3
@inline iFluidMz(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 4
@inline iFluidPpar(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 5
@inline iFluidP(::Type{SixMomentEq{NF}}, f::Int) where {NF} = 6 * (f - 1) + 6
@inline iBx(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 1
@inline iBy(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 2
@inline iBz(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 3
@inline iEx(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 4
@inline iEy(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 5
@inline iEz(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 6
@inline iHypB(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 7
@inline iHypE(::Type{SixMomentEq{NF}}) where {NF} = 6 * NF + 8

# TenMomentEq{NF} layout:
#   Fluid f in 1..NF: (10*(f-1)+1 .. 10*f) -> Rho, Mx, My, Mz, Pxx, Pxy, Pxz, Pyy, Pyz, Pzz
#   Fields: Bx, By, Bz, Ex, Ey, Ez, HypB, HypE -> 10*NF + 1 .. 10*NF + 8
@inline iFluidRho(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 1
@inline iFluidMx(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 2
@inline iFluidMy(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 3
@inline iFluidMz(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 4
@inline iFluidPxx(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 5
@inline iFluidPxy(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 6
@inline iFluidPxz(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 7
@inline iFluidPyy(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 8
@inline iFluidPyz(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 9
@inline iFluidPzz(::Type{TenMomentEq{NF}}, f::Int) where {NF} = 10 * (f - 1) + 10
@inline iBx(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 1
@inline iBy(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 2
@inline iBz(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 3
@inline iEx(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 4
@inline iEy(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 5
@inline iEz(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 6
@inline iHypB(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 7
@inline iHypE(::Type{TenMomentEq{NF}}) where {NF} = 10 * NF + 8

# Variable names for I/O (IDL .out and AMReX plotfiles)
var_names(::Type{ScalarEq}) = ("Rho",)
var_names(::Type{MhdEq}) = ("Rho", "Mx", "My", "Mz", "Bx", "By", "Bz", "p")
var_names(::Type{MhdHypEq}) = ("Rho", "Mx", "My", "Mz", "Bx", "By", "Bz", "Hyp", "p")
var_names(::Type{MhdPeEq}) = ("Rho", "Mx", "My", "Mz", "Bx", "By", "Bz", "Pe", "p")
var_names(::Type{MhdHypPeEq}) = ("Rho", "Mx", "My", "Mz", "Bx", "By", "Bz", "Hyp", "Pe", "p")
var_names(::Type{MhdAnisoPEq}) = ("Rho", "Mx", "My", "Mz", "Bx", "By", "Bz", "Ppar", "p")

function var_names(::Type{MhdMultiSpeciesEq{NS}}) where {NS}
    sp = ntuple(i -> "Sp$(i)", NS)
    return ("Rho", sp..., "Mx", "My", "Mz", "Bx", "By", "Bz", "p")
end

function var_names(::Type{MultiIonEq{NF, UsePe}}) where {NF, UsePe}
    names = String[]
    for f in 1:NF
        push!(names, "Rho$(f)", "Mx$(f)", "My$(f)", "Mz$(f)", "p$(f)")
    end
    push!(names, "Bx", "By", "Bz")
    UsePe && push!(names, "Pe")
    return Tuple(names)
end

function var_names(::Type{FiveMomentEq{NF}}) where {NF}
    names = String[]
    for f in 1:NF
        push!(names, "Rho$(f)", "Mx$(f)", "My$(f)", "Mz$(f)", "p$(f)")
    end
    push!(names, "Bx", "By", "Bz", "Ex", "Ey", "Ez", "HypB", "HypE")
    return Tuple(names)
end

function var_names(::Type{SixMomentEq{NF}}) where {NF}
    names = String[]
    for f in 1:NF
        push!(names, "Rho$(f)", "Mx$(f)", "My$(f)", "Mz$(f)", "Ppar$(f)", "p$(f)")
    end
    push!(names, "Bx", "By", "Bz", "Ex", "Ey", "Ez", "HypB", "HypE")
    return Tuple(names)
end

function var_names(::Type{TenMomentEq{NF}}) where {NF}
    names = String[]
    for f in 1:NF
        push!(
            names,
            "Rho$(f)", "Mx$(f)", "My$(f)", "Mz$(f)",
            "Pxx$(f)", "Pxy$(f)", "Pxz$(f)", "Pyy$(f)", "Pyz$(f)", "Pzz$(f)",
        )
    end
    push!(names, "Bx", "By", "Bz", "Ex", "Ey", "Ez", "HypB", "HypE")
    return Tuple(names)
end
