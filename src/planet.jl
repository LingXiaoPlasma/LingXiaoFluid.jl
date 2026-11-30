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
    read_solar_wind_file(filename::AbstractString, phys::MhdPhysics{MhdEq}, units::AbstractUnitSystem = NormalizedUnits();
                         temp_is_pressure::Bool = false) -> SolarWindTable{8}

Parse a simplified SWMF/BATS-R-US solar wind file (`#START` followed by rows of
`t[s] bx[nT] by[nT] bz[nT] ux[km/s] uy[km/s] uz[km/s] n[cm^-3] T[K]`).
By default column 9 is converted from temperature `T [K]` via `P = n * k_B * T`; pass
`temp_is_pressure = true` if column 9 already contains pressure in `Pa`.
"""
function read_solar_wind_file(
        filename::AbstractString,
        phys::MhdPhysics{MhdEq},
        units::AbstractUnitSystem = NormalizedUnits();
        temp_is_pressure::Bool = false,
    )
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
        n_cc = parse(Float64, parts[8]); col9 = parse(Float64, parts[9])
        rho = n_cc
        p = temp_is_pressure ? col9 : (n_cc * 1.0e6 * KB_SI * col9)
        if units isa MhdUnits
            t = to_code(units, t * Unitful.u"s", :time)
            bx = to_code(units, bx * Unitful.u"nT", :magnetic)
            by = to_code(units, by * Unitful.u"nT", :magnetic)
            bz = to_code(units, bz * Unitful.u"nT", :magnetic)
            ux = to_code(units, ux * Unitful.u"km/s", :velocity)
            uy = to_code(units, uy * Unitful.u"km/s", :velocity)
            uz = to_code(units, uz * Unitful.u"km/s", :velocity)
            n_si = n_cc * 1.0e6
            rho = to_code(units, n_si * MP_SI * Unitful.u"kg/m^3", :density)
            p_si = temp_is_pressure ? col9 : (n_si * KB_SI * col9)
            p = to_code(units, p_si * Unitful.u"Pa", :pressure)
        end
        w = SVector{8, Float64}(rho, ux, uy, uz, bx, by, bz, p)
        push!(times, t)
        push!(states, prim_to_cons_state(phys, w))
    end
    return SolarWindTable{8}(times, states)
end
