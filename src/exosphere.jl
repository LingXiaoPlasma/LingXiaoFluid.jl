# Neutral exosphere volumetric source type and stubs
# (implemented in `ext/LingXiaoFluidExosphereExt.jl` when `Exosphere` is loaded,
# and `ext/LingXiaoFluidKAExosphereExt.jl` when `KernelAbstractions`/`Adapt`/`Atomix`
# and `Exosphere` are loaded).

function _exo_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoFluid.$fn` requires `Exosphere` (`using Exosphere`) to load `LingXiaoFluidExosphereExt`.",
        ),
    )
end

"""
    FluidExosphereSource(model::Exosphere.AbstractNeutralModel, channels;
                         species_map = nothing, m_ion = 1.0, kB = 1.0,
                         skip_kinetic_active = false, rho_floor = 1.0e-12, p_floor = 1.0e-12)

Volumetric plasma-neutral interaction source attaching an `Exosphere.AbstractNeutralModel`
and one or a tuple/vector of `Exosphere.AbstractInteractionChannel`s to a [`FluidSolver`](@ref).

For `MultiIonEq{NF, UsePe}` or `MhdMultiSpeciesEq{NS}`, `species_map` maps each neutral
component `c = 1:length(species_map)` to fluid/ion-species index `species_map[c]`. For
non-resonant charge exchange (`Exosphere.NonResonantChargeExchange`), pass a `(src_sp, dst_sp)`
pair in `product_ion_map` to transfer mass/momentum/energy conservatively between two ion fluids.
Set `skip_kinetic_active = true` when coupled to `LingXiaoPIC` so active kinetic cells are
not double-counted by the fluid solver.

Requires `using Exosphere` to load `LingXiaoFluidExosphereExt`.
"""
mutable struct FluidExosphereSource{M, C}
    model::M
    channels::C
    species_map::Vector{Int}
    product_ion_map::Dict{Int, Tuple{Int, Int}}
    product_ion_vec::Vector{Tuple{Int, Int}}
    m_ion::Float64
    kB::Float64
    skip_kinetic_active::Bool
    rho_floor::Float64
    p_floor::Float64
end

FluidExosphereSource(args...; kwargs...) = _exo_ext_missing("FluidExosphereSource")

"""
    apply_exosphere_sources!(solver::FluidSolver{Eq}, src::FluidExosphereSource, dt::Float64)

Apply volumetric `Exosphere.jl` neutral-plasma interaction source terms over timestep `dt`
across all `Bit.is_true_leaf` non-body cells of `solver`. Skips cells marked
`Bit.is_kinetic_active` when `src.skip_kinetic_active == true`.

Requires `using Exosphere` to load `LingXiaoFluidExosphereExt`.
"""
function apply_exosphere_sources! end
apply_exosphere_sources!(args...; kwargs...) = _exo_ext_missing("apply_exosphere_sources!")
