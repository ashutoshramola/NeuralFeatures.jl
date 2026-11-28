function _cuda_selu_kernel!(out, x)
    i = _cuda_operator_index()
    if i <= length(out)
        @inbounds out[i] = NeuralFeatures._selu_value(Float32(x[i]))
    end
    return nothing
end

function cuda_selu!(out::CUDA.CuArray{T,N}, x::CUDA.CuArray{T,N}) where {T<:Union{Float32,Float16},N}
    size(out) == size(x) || throw(DimensionMismatch("SELU input and output shapes must match"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_selu_kernel!(out, x)
    return out
end

function _cuda_deform_pad_kernel!(out, x, shift_x::Int, shift_y::Int, ::Val{Replicate}) where {Replicate}
    i = _cuda_operator_index()
    if i <= length(out)
        Wout, Hout, C, _ = size(out)
        plane, ox = divrem(i - 1, Wout)
        bc, oy = divrem(plane, Hout)
        b, c = divrem(bc, C)
        ix, iy = ox + 1 + shift_x, oy + 1 + shift_y
        if Replicate
            ix = clamp(ix, 1, size(x, 1))
            iy = clamp(iy, 1, size(x, 2))
        end
        @inbounds out[i] = x[ix, iy, c + 1, b + 1]
    end
    return nothing
end

function cuda_replicate_pad2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4},
                               pad_left::Int, pad_right::Int, pad_top::Int,
                               pad_bottom::Int) where {T<:Union{Float32,Float16}}
    NeuralFeatures._check_replicate_pad2d(size(out), size(x), pad_left, pad_right, pad_top, pad_bottom)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_deform_pad_kernel!(
        out, x, -pad_left, -pad_top, Val(true))
    return out
end

function cuda_unpad2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4},
                       pad_left::Int, pad_top::Int) where {T<:Union{Float32,Float16}}
    NeuralFeatures._check_unpad2d(size(out), size(x), pad_left, pad_top)
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_deform_pad_kernel!(
        out, x, pad_left, pad_top, Val(false))
    return out
end

function _cuda_deform_im2col_kernel!(col, x, offset, KW::Int, KH::Int, batch::Int,
                                     stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int})
    i = _cuda_operator_index()
    if i <= length(col)
        p, row = divrem(i - 1, size(col, 1))
        channel, tap = divrem(row, KW * KH)
        ky, kx = divrem(tap, KW)
        oy, ox = divrem(p, size(offset, 1))
        sx, sy = stride
        px, py = padding
        dilx, dily = dilation
        @inbounds begin
            y = Float32(oy * sy - py + ky * dily) + Float32(offset[ox + 1, oy + 1, 2tap + 1, batch])
            u = Float32(ox * sx - px + kx * dilx) + Float32(offset[ox + 1, oy + 1, 2tap + 2, batch])
            W, H = size(x, 1), size(x, 2)
            value = if NeuralFeatures._deform_inside(u, y, W, H)
                weights = NeuralFeatures._deform_weights(u, y)
                NeuralFeatures._deform_sample(x, weights, W, H, channel + 1, batch)
            else
                0.0f0
            end
            col[i] = value
        end
    end
    return nothing
end

function _cuda_deform_bias_kernel!(out, bias, positions::Int)
    i = _cuda_operator_index()
    if i <= length(out)
        c = mod(fld(i - 1, positions), size(out, 3)) + 1
        @inbounds out[i] = Float32(out[i]) + Float32(bias[c])
    end
    return nothing
end

_cuda_deform_gemm!(out::CUDA.CuMatrix{Float32}, col, w) = LinearAlgebra.mul!(out, transpose(col), w)

function _cuda_deform_gemm!(out::CUDA.CuMatrix{Float16}, col, w)
    # Supply FP32 compute explicitly, keeping the columns and output in FP16.
    return CUDA.CUBLAS.gemm!('T', 'N', 1.0f0, col, w, 0.0f0, out; compute_type=Float32)
end

function cuda_deform_conv2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4}, offset::CUDA.CuArray{T,4},
                              w::CUDA.CuArray{T,4}, b::Union{Nothing,CUDA.CuVector{T}},
                              col_buf::CUDA.CuMatrix{T}; stride::Tuple{Int,Int}=(1, 1),
                              padding::Tuple{Int,Int}=(1, 1), dilation::Tuple{Int,Int}=(1, 1),
                              pedantic::Bool=true) where {T<:Union{Float32,Float16}}
    NeuralFeatures._check_deform_conv2d(size(out), size(x), size(offset), size(w),
                                        b === nothing ? nothing : length(b), stride, padding, dilation)
    isempty(out) && return out
    Wout, Hout, Cout, B = size(out)
    KW, KH, Cin, _ = size(w)
    positions, K = Wout * Hout, KW * KH * Cin
    size(col_buf) == (K, positions) ||
        throw(DimensionMismatch("deformable convolution columns must have shape ($K, $positions)"))
    w_mat = reshape(w, K, Cout)
    threads = _CUDA_OPERATOR_THREADS
    _cuda_with_blas_math(pedantic) do
        for batch in 1:B
            CUDA.@cuda threads=threads blocks=cld(length(col_buf), threads) _cuda_deform_im2col_kernel!(
                col_buf, x, offset, KW, KH, batch, stride, padding, dilation)
            # Output is spatial-major within each channel plane, so compute col' * w.
            out_mat = reshape(view(out, :, :, :, batch), positions, Cout)
            _cuda_deform_gemm!(out_mat, col_buf, w_mat)
        end
    end
    if b !== nothing
        CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_deform_bias_kernel!(out, b, positions)
    end
    return out
end
