"""
    AbstractBackend

Abstract supertype for NeuralFeatures execution backends.
"""
abstract type AbstractBackend end

"""
    CPU <: AbstractBackend

CPU execution backend powered by pure Julia operators and `LinearAlgebra` BLAS.
"""
struct CPU <: AbstractBackend end

"""
    CUDABackend <: AbstractBackend
    CUDABackend(; device::Int = 0)

NVIDIA CUDA execution backend using `CUDA.jl` and `cuDNN.jl` via the
`NeuralFeaturesCUDAExt` package extension.
"""
struct CUDABackend <: AbstractBackend
    device::Int
    function CUDABackend(device::Int)
        device >= 0 || throw(ArgumentError("CUDABackend device index must be >= 0, got $device"))
        return new(device)
    end
end

CUDABackend(; device::Int = 0) = CUDABackend(device)

function _cuda_ext()
    return Base.get_extension(@__MODULE__, :NeuralFeaturesCUDAExt)
end

function _cuda_available()::Bool
    ext = _cuda_ext()
    ext === nothing && return false
    return Bool(Base.invokelatest(ext.cuda_available))
end

function _cuda_smoke_test(; device::Int = 0)
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Load `using CUDA, cuDNN` to enable CUDABackend (requested device $device).")
    return Base.invokelatest(ext.cuda_smoke_test; device = device)
end
