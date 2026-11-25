# Consistent physical unit systems for LingXiaoFluid.jl (matching FLX Units.h and LingXiaoPIC.jl units.jl)
#
# Dimensional inputs given as `Unitful.Quantity` are converted once at setup to Float64
# normalized code units. Inner solver kernels only operate on Float64.

const _MP_SI = 1.67262192369e-27   # proton mass [kg]
const _ME_SI = 9.1093837015e-31    # electron mass [kg]
const _E_SI = 1.602176634e-19      # elementary charge [C]
const _KB_SI = 1.380649e-23        # Boltzmann constant [J/K]
const _C_SI = 2.99792458e8         # speed of light [m/s]
const _MU0_SI = 4.0e-7 * pi        # vacuum permeability [H/m]
const _RE_SI = 6.371e6             # Earth radius [m]

"""
    AbstractUnitSystem

Supertype of unit systems converting between SI/planetary `Unitful.Quantity` inputs and
normalized MHD code units (`NormalizedUnits`, `MhdUnits`, `PlanetaryMhdUnits`).
"""
abstract type AbstractUnitSystem end

"""
    NormalizedUnits()

Dimensionless code-unit system where all quantities are already normalized (`mu0 = 1`).
"""
struct NormalizedUnits <: AbstractUnitSystem end

"""
    MhdUnits(; L0, rho0, U0)

Physical MHD unit system following BATS-R-US / FLX normalization (`mu0 = 1` in code units):
- `L0`: reference length [m]
- `rho0`: reference mass density [kg/m^3]
- `U0`: reference velocity [m/s]
Derived scales:
- `T0 = L0 / U0`
- `P0 = rho0 * U0^2`
- `B0 = sqrt(mu0 * P0)`
- `E0 = U0 * B0`
- `J0 = B0 / (mu0 * L0)`
"""
struct MhdUnits <: AbstractUnitSystem
    L0::Float64    # [m]
    U0::Float64    # [m/s]
    T0::Float64    # [s]
    rho0::Float64  # [kg/m^3]
    n0::Float64    # [1/m^3]
    P0::Float64    # [Pa]
    B0::Float64    # [T]
    E0::Float64    # [V/m]
    J0::Float64    # [A/m^2]
    c_no::Float64  # speed of light in code units
end

@inline function _strip_si(x, unit_target, kind::Symbol)::Float64
    if x isa Unitful.Quantity
        return Float64(Unitful.ustrip(unit_target, x))
    elseif x isa Real
        return Float64(x)
    else
        throw(ArgumentError("Expected Real or Unitful.Quantity for $kind, got $(typeof(x))"))
    end
end

function MhdUnits(;
        L0 = _RE_SI * Unitful.u"m",
        rho0 = 1.0e6 * _MP_SI * Unitful.u"kg/m^3",
        U0 = 1.0e5 * Unitful.u"m/s",
    )
    l0 = _strip_si(L0, Unitful.u"m", :length)
    r0 = _strip_si(rho0, Unitful.u"kg/m^3", :density)
    u0 = _strip_si(U0, Unitful.u"m/s", :velocity)
    (l0 > 0 && r0 > 0 && u0 > 0) || throw(ArgumentError("MhdUnits: L0, rho0, U0 must be positive"))
    t0 = l0 / u0
    p0 = r0 * u0 * u0
    b0 = sqrt(_MU0_SI * p0)
    e0 = u0 * b0
    j0 = b0 / (_MU0_SI * l0)
    n0 = r0 / _MP_SI
    c_no = _C_SI / u0
    return MhdUnits(l0, u0, t0, r0, n0, p0, b0, e0, j0, c_no)
end

"""
    PlanetaryMhdUnits(; R_planet=6371.0u"km", n_ref=1.0u"cm^-3", U_ref=100.0u"km/s")

Convenience [`MhdUnits`](@ref) constructor for planetary magnetosphere simulations
matching BATS-R-US / FLX `TypeNormalization = PLANETARY`.
"""
function PlanetaryMhdUnits(;
        R_planet = _RE_SI * Unitful.u"m",
        n_ref = 1.0e6 * Unitful.u"m^-3",
        U_ref = 1.0e5 * Unitful.u"m/s",
    )
    n0 = _strip_si(n_ref, Unitful.u"m^-3", :number_density)
    return MhdUnits(; L0 = R_planet, rho0 = (n0 * _MP_SI) * Unitful.u"kg/m^3", U0 = U_ref)
end

const QUANTITY_KINDS = (:length, :velocity, :time, :density, :number_density, :pressure, :magnetic, :electric, :current)

@inline function _unit_scale(u::MhdUnits, kind::Symbol)::Float64
    kind === :length && return u.L0
    kind === :velocity && return u.U0
    kind === :time && return u.T0
    kind === :density && return u.rho0
    kind === :number_density && return u.n0
    kind === :pressure && return u.P0
    kind === :magnetic && return u.B0
    kind === :electric && return u.E0
    kind === :current && return u.J0
    throw(ArgumentError("Unknown quantity kind: $kind"))
end

@inline function _si_unit(kind::Symbol)
    kind === :length && return Unitful.u"m"
    kind === :velocity && return Unitful.u"m/s"
    kind === :time && return Unitful.u"s"
    kind === :density && return Unitful.u"kg/m^3"
    kind === :number_density && return Unitful.u"m^-3"
    kind === :pressure && return Unitful.u"Pa"
    kind === :magnetic && return Unitful.u"T"
    kind === :electric && return Unitful.u"V/m"
    kind === :current && return Unitful.u"A/m^2"
    throw(ArgumentError("Unknown quantity kind: $kind"))
end

"""
    to_code(u::AbstractUnitSystem, val, kind::Symbol) -> Float64

Convert a physical value (SI `Real` or `Unitful.Quantity`) to normalized code units.
"""
@inline function to_code(::NormalizedUnits, val::Real, ::Symbol)::Float64
    return Float64(val)
end

@inline function to_code(::NormalizedUnits, ::Unitful.Quantity, kind::Symbol)
    throw(ArgumentError("Cannot convert Unitful.Quantity ($kind) with NormalizedUnits"))
end

@inline function to_code(u::MhdUnits, val, kind::Symbol)::Float64
    si_val = _strip_si(val, _si_unit(kind), kind)
    return si_val / _unit_scale(u, kind)
end

"""
    to_physical(u::AbstractUnitSystem, val::Real, kind::Symbol) -> Float64

Convert a normalized code value back to SI units (`Float64`).
"""
@inline to_physical(::NormalizedUnits, val::Real, ::Symbol)::Float64 = Float64(val)
@inline to_physical(u::MhdUnits, val::Real, kind::Symbol)::Float64 = Float64(val) * _unit_scale(u, kind)
