"""
    AbstractWorkspace

Abstract supertype for reusable, single-owner inference scratch workspaces.
"""
abstract type AbstractWorkspace end

"""
    CPUWorkspace <: AbstractWorkspace
    CPUWorkspace(capacity::Int = 0)

Preallocated CPU scratch workspace guarded by an atomic single-owner lease.
"""
mutable struct CPUWorkspace <: AbstractWorkspace
    scratch::Vector{Float32}
    capacity::Int
    const in_use::Threads.Atomic{Bool}

    function CPUWorkspace(capacity::Int = 0)
        capacity >= 0 || throw(ArgumentError("Workspace capacity must be non-negative, got $capacity"))
        buf = Vector{Float32}(undef, capacity)
        return new(buf, capacity, Threads.Atomic{Bool}(false))
    end
end

@inline function _acquire_lease!(ws::CPUWorkspace)::Nothing
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("CPUWorkspace is already leased by another active call."))
    end
    return nothing
end

@inline function _release_lease!(ws::CPUWorkspace)::Nothing
    ws.in_use[] = false
    return nothing
end

@inline function _with_lease(f::F, ws::CPUWorkspace) where {F}
    _acquire_lease!(ws)
    try
        return f(ws)
    finally
        _release_lease!(ws)
    end
end

# Internal linear helper exercising LinearAlgebra.mul! cleanly with zero allocations.
@inline function _linear_project!(
    out::AbstractMatrix{Float32},
    weight::AbstractMatrix{Float32},
    input::AbstractMatrix{Float32},
)
    LinearAlgebra.mul!(out, weight, input)
    return out
end
