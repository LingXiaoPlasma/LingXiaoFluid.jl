# Hierarchical Performance Profiling via TimerOutputs.jl (matching LingXiaoPIC.jl src/timing.jl)

import TimerOutputs: get_timer, reset_timer!, print_timer

"""
    AbstractTimedObject

Supertype for LingXiaoFluid.jl solver objects carrying a `TimerOutput` field (`timer`).
"""
abstract type AbstractTimedObject end

@inline TimerOutputs.get_timer(obj::AbstractTimedObject)::TimerOutput = obj.timer

function TimerOutputs.reset_timer!(obj::AbstractTimedObject)
    TimerOutputs.reset_timer!(get_timer(obj))
    return nothing
end

function TimerOutputs.print_timer(io::IO, obj::AbstractTimedObject; allocations::Bool = true, sortby::Symbol = :time)
    TimerOutputs.print_timer(io, get_timer(obj); allocations = allocations, sortby = sortby)
    println(io)
    return nothing
end

TimerOutputs.print_timer(obj::AbstractTimedObject; kwargs...) = TimerOutputs.print_timer(stdout, obj; kwargs...)
