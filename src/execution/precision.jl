"""
    AbstractPrecision

Abstract supertype for NeuralFeatures numerical precision policies.
"""
abstract type AbstractPrecision end

"""
    FP32 <: AbstractPrecision

Full single-precision (`Float32`) weights and activations.
"""
struct FP32 <: AbstractPrecision end

"""
    FP16 <: AbstractPrecision

Half-precision (`Float16`) weights and activations where supported by the backend.
"""
struct FP16 <: AbstractPrecision end

"""
    MixedPrecision{B<:AbstractPrecision, A<:AbstractPrecision} <: AbstractPrecision
    MixedPrecision(; backbone = FP16(), sensitive = FP32())

Mixed-precision policy pairing a backbone storage/compute precision `B` (typically `FP16`)
with a higher-precision accumulation/reduction precision `A` (typically `FP32`).
"""
struct MixedPrecision{B<:AbstractPrecision, A<:AbstractPrecision} <: AbstractPrecision
    backbone::B
    sensitive::A
end

MixedPrecision(; backbone::AbstractPrecision = FP16(), sensitive::AbstractPrecision = FP32()) =
    MixedPrecision(backbone, sensitive)

"""
    InferenceContext{B<:AbstractBackend, P<:AbstractPrecision}
    InferenceContext(backend::AbstractBackend = CPU(); precision::AbstractPrecision = FP32())

Immutable execution configuration specifying the target [`AbstractBackend`](@ref)
and [`AbstractPrecision`](@ref) policy for [`prepare`](@ref).
"""
struct InferenceContext{B<:AbstractBackend, P<:AbstractPrecision}
    backend::B
    precision::P
end

InferenceContext(backend::AbstractBackend = CPU(); precision::AbstractPrecision = FP32()) =
    InferenceContext(backend, precision)

"""
    DIAGNOSTICS

Task-local `ScopedValue{Bool}` controlling diagnostic logging during inference.
"""
const DIAGNOSTICS = Base.ScopedValues.ScopedValue(false)

@inline diagnostics_enabled()::Bool = DIAGNOSTICS[]
