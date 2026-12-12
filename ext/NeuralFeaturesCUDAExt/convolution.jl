const _CUDA_OPERATOR_THREADS = 256

@inline _cuda_operator_index() = (Int(CUDA.blockIdx().x) - 1) * Int(CUDA.blockDim().x) + Int(CUDA.threadIdx().x)

function cuda_conv2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4},
                      w::CUDA.CuArray{T,4}, b4::Union{Nothing,CUDA.CuArray{T,4}};
                      stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(0, 0),
                      dilation::Tuple{Int,Int}=(1, 1), relu::Bool=false,
                      pedantic::Bool=true) where {T<:Union{Float32,Float16}}
    Wout, Hout = NeuralFeatures.conv2d_out_size(size(x, 1), size(x, 2), size(w, 1), size(w, 2);
                                               stride, padding, dilation)
    size(x, 3) == size(w, 3) || throw(DimensionMismatch("input and weight channel counts differ"))
    Cout = size(w, 4)
    size(out) == (Wout, Hout, Cout, size(x, 4)) || throw(DimensionMismatch("incorrect convolution output shape"))
    (b4 === nothing || size(b4) == (1, 1, Cout, 1)) || throw(DimensionMismatch("incorrect convolution bias shape"))
    cuDNN.convolution!(out, x, w; padding, stride, dilation, mode=:cross_correlation,
                       bias=b4, activation=(relu ? :relu : nothing), compute_type=Float32,
                       math_mode=(pedantic ? CUDA.PEDANTIC_MATH : CUDA.DEFAULT_MATH))
    return out
end

function _cuda_with_blas_math(f::F, pedantic::Bool) where {F}
    handle = CUDA.CUBLAS.handle()
    mode = pedantic ? CUDA.CUBLAS.CUBLAS_PEDANTIC_MATH : CUDA.CUBLAS.CUBLAS_DEFAULT_MATH
    previous = Ref{UInt32}()
    CUDA.CUBLAS.cublasGetMathMode(handle, previous)
    old_mode = reinterpret(CUDA.CUBLAS.cublasMath_t, previous[])
    old_mode == mode && return f()
    CUDA.CUBLAS.cublasSetMathMode(handle, mode)
    try
        return f()
    finally
        CUDA.CUBLAS.cublasSetMathMode(handle, old_mode)
    end
end

function _cuda_linear_epilogue!(out, bias, relu::Bool)
    i = _cuda_operator_index()
    if i <= length(out)
        @inbounds begin
            v = out[i]
            if bias !== nothing
                row = mod(i - 1, size(out, 1)) + 1
                v += bias[row]
            end
            out[i] = relu ? max(v, 0.0f0) : v
        end
    end
    return nothing
end

function cuda_linear!(out::CUDA.DenseCuMatrix{Float32}, x::CUDA.DenseCuMatrix{Float32},
                      w::CUDA.CuMatrix{Float32}, b::Union{Nothing,CUDA.CuVector{Float32}};
                      relu::Bool=false, pedantic::Bool=true)
    Dout, Din = size(w)
    size(x, 1) == Din || throw(DimensionMismatch("linear input width and weight width differ"))
    size(out) == (Dout, size(x, 2)) || throw(DimensionMismatch("incorrect linear output shape"))
    (b === nothing || length(b) == Dout) || throw(DimensionMismatch("incorrect linear bias length"))
    isempty(out) && return out

    if Din == 0
        fill!(out, 0.0f0)
    else
        _cuda_with_blas_math(pedantic) do
            LinearAlgebra.mul!(out, w, x)
        end
    end
    if b !== nothing || relu
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_linear_epilogue!(out, b, relu)
    end
    return out
end
