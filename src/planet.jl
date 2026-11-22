# Planetary magnetosphere helpers: SolarWindTable & dipole/ionosphere setup (matching FLX SolarWindFile.h & PlanetField.h)

"""
    SolarWindTable(times, states)

Time-dependent upstream solar wind inflow table for `BC_VARY` boundaries.
Callable as `table(x, y, z, t)` returning the linearly interpolated conservative state
vector at simulation time `t`.
"""
struct SolarWindTable{NV}
    times::Vector{Float64}
    states::Vector{SVector{NV, Float64}}
end

function (sw::SolarWindTable{NV})(x::Float64, y::Float64, z::Float64, t::Float64)::SVector{NV, Float64} where {NV}
    n = length(sw.times)
    n == 1 && return sw.states[1]
    t <= sw.times[1] && return sw.states[1]
    t >= sw.times[end] && return sw.states[end]
    idx = searchsortedlast(sw.times, t)
    idx = clamp(idx, 1, n - 1)
    t0 = sw.times[idx]; t1 = sw.times[idx + 1]
    alpha = (t - t0) / max(1.0e-30, t1 - t0)
    return (1.0 - alpha) * sw.states[idx] + alpha * sw.states[idx + 1]
end

"""
    read_solar_wind_file(filename::AbstractString, phys::MhdPhysics{MhdEq}, units::AbstractUnitSystem) -> SolarWindTable{8}

Parse a simplified SWMF/BATS-R-US solar wind file (`#START` followed by rows of
`t[s] bx[nT] by[nT] bz[nT] ux[km/s] uy[km/s] uz[km/s] n[cm^-3] T[K]`).
"""
function read_solar_wind_file(filename::AbstractString, phys::MhdPhysics{MhdEq}, units::AbstractUnitSystem = NormalizedUnits())
    times = Float64[]
    states = SVector{8, Float64}[]
    in_data = false
    for raw_line in eachline(filename)
        line = strip(raw_line)
        isempty(line) && continue
        if startswith(line, "#START")
            in_data = true
            continue
        end
        in_data || continue
        parts = split(line)
        length(parts) < 9 && continue
        t = parse(Float64, parts[1])
        bx = parse(Float64, parts[2]); by = parse(Float64, parts[3]); bz = parse(Float64, parts[4])
        ux = parse(Float64, parts[5]); uy = parse(Float64, parts[6]); uz = parse(Float64, parts[7])
        rho = parse(Float64, parts[8]); p = parse(Float64, parts[9])
        if units isa MhdUnits
            t = to_code(units, t * Unitful.u"s", :time)
            bx = to_code(units, bx * Unitful.u"nT", :magnetic)
            by = to_code(units, by * Unitful.u"nT", :magnetic)
            bz = to_code(units, bz * Unitful.u"nT", :magnetic)
            ux = to_code(units, ux * Unitful.u"km/s", :velocity)
            uy = to_code(units, uy * Unitful.u"km/s", :velocity)
            uz = to_code(units, uz * Unitful.u"km/s", :velocity)
            rho = to_code(units, rho * 1.0e6 * _MP_SI * Unitful.u"kg/m^3", :density)
            p = to_code(units, p * Unitful.u"Pa", :pressure)
        end
        w = SVector{8, Float64}(rho, ux, uy, uz, bx, by, bz, p)
        push!(times, t)
        push!(states, prim_to_cons_state(phys, w))
    end
    return SolarWindTable{8}(times, states)
end
