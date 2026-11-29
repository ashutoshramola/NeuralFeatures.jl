@inline function _cuda_tiny_roma_first!(shared, value::Int, t::Int)
    @inbounds shared[t] = value
    CUDA.sync_threads()
    offset = _CUDA_OPERATOR_THREADS ÷ 2
    while offset > 0
        if t <= offset
            @inbounds shared[t] = min(shared[t], shared[t + offset])
        end
        CUDA.sync_threads()
        offset ÷= 2
    end
    return @inbounds shared[1]
end

@inline function _cuda_tiny_roma_entry(j::Int, W::Int, H::Int, ::Val{true})
    x, y = NeuralFeatures._tiny_roma_full_xy(j, W, H)
    return j, x, y
end

@inline function _cuda_tiny_roma_entry(j::Int, W::Int, H::Int, ::Val{false})
    W_low, H_low = W ÷ 4, H ÷ 4
    row, ix, iy = NeuralFeatures._tiny_roma_stride_entry(j, W, W_low)
    return row, NeuralFeatures._tiny_roma_lr_grid(ix, W_low), NeuralFeatures._tiny_roma_lr_grid(iy, H_low)
end

function _cuda_tiny_roma_positions!(out, corr, W::Int, H::Int, scale::Float32, mode::Val{Exact}) where {Exact}
    t, i = Int(CUDA.threadIdx().x), Int(CUDA.blockIdx().x)
    threads = _CUDA_OPERATOR_THREADS
    shared = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    high, best = -Inf32, typemax(Int)
    @inbounds for j in t:threads:(W * H)
        value = corr[j, i] / scale
        corr[j, i] = value
        if value > high || (value == high && j < best)
            high, best = value, j
        end
    end
    full_high = _cuda_loftr_reduce!(shared, t, high, max)
    count = Exact ? W * H : (W ÷ 4) * (H ÷ 4)
    best_mass = 0.0f0
    if !Exact
        firsts = CUDA.CuStaticSharedArray(Int, _CUDA_OPERATOR_THREADS)
        best = _cuda_tiny_roma_first!(firsts, high == full_high ? best : typemax(Int), t)
        best_logit = Float32(best - 1)
        high = best_logit
        @inbounds for j in t:threads:count
            row, _, _ = NeuralFeatures._tiny_roma_stride_entry(j, W, W ÷ 4)
            high = max(high, corr[row, i])
        end
        full_high = _cuda_loftr_reduce!(shared, t, high, max)
        best_mass = exp(best_logit - full_high)
    end
    total = t == 1 ? best_mass : 0.0f0
    @inbounds for j in t:threads:count
        row = Exact ? j : first(NeuralFeatures._tiny_roma_stride_entry(j, W, W ÷ 4))
        total += exp(corr[row, i] - full_high)
    end
    total = _cuda_loftr_reduce!(shared, t, total, +)
    x, y = 0.0f0, 0.0f0
    @inbounds for j in t:threads:count
        row, gx, gy = _cuda_tiny_roma_entry(j, W, H, mode)
        p = exp(corr[row, i] - full_high) / total
        x += p * gx
        y += p * gy
    end
    x = _cuda_loftr_reduce!(shared, t, x, +)
    y = _cuda_loftr_reduce!(shared, t, y, +)
    if t == 1
        if !Exact
            gx, gy = NeuralFeatures._tiny_roma_full_xy(best, W, H)
            p = best_mass / total
            x, y = x + p * gx, y + p * gy
        end
        NeuralFeatures._tiny_roma_write_position!(out, i, x, y)
    end
    return nothing
end

_cuda_tiny_roma_corr!(out, a::CUDA.CuMatrix{Float32}, b::CUDA.CuMatrix{Float32}) =
    LinearAlgebra.mul!(out, b, transpose(a))

function _cuda_tiny_roma_corr!(out, a::CUDA.CuMatrix{Float16}, b::CUDA.CuMatrix{Float16})
    return CUDA.CUBLAS.gemm!('N', 'T', 1.0f0, b, a, 0.0f0, out; compute_type=Float32)
end

function cuda_tiny_roma_corr_pos_embed!(warp_out::CUDA.CuArray{Float32,4}, feat_a::CUDA.CuArray{T,4},
                                        feat_b::CUDA.CuArray{T,4}, corr_buf::CUDA.CuMatrix{Float32};
                                        exact_softmax::Bool=false) where {T<:Union{Float32,Float16}}
    L_a, L_b = NeuralFeatures._tiny_roma_corr_dims(warp_out, feat_a, feat_b, corr_buf, exact_softmax)
    C = size(feat_a, 3)
    a, b = reshape(feat_a, L_a, C), reshape(feat_b, L_b, C)
    _cuda_with_blas_math(true) do
        _cuda_tiny_roma_corr!(view(corr_buf, 1:L_b, 1:L_a), a, b)
    end
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=L_a _cuda_tiny_roma_positions!(
        warp_out, corr_buf, size(feat_b, 1), size(feat_b, 2), sqrt(Float32(C)), Val(exact_softmax))
    return warp_out
end

function _cuda_tiny_roma_pack!(out, a, b, flow, W::Int, H::Int, C::Int)
    i = _cuda_operator_index()
    if i <= W * H
        y, x = divrem(i - 1, W)
        x, y = x + 1, y + 1
        W_b, H_b = size(b, 1), size(b, 2)
        @inbounds begin
            gx, gy = flow[x, y, 1, 1], flow[x, y, 2, 1]
            u = NeuralFeatures._tiny_roma_grid_sample_index(gx, W_b)
            v = NeuralFeatures._tiny_roma_grid_sample_index(gy, H_b)
            for c in 1:C
                out[x, y, c, 1] = a[x, y, c, 1]
            end
            if NeuralFeatures._deform_inside(u, v, W_b, H_b)
                taps = NeuralFeatures._deform_weights(u, v)
                for c in 1:C
                    out[x, y, C + c, 1] = NeuralFeatures._deform_sample(b, taps, W_b, H_b, c, 1)
                end
            else
                for c in 1:C
                    out[x, y, C + c, 1] = 0.0f0
                end
            end
            out[x, y, 2C + 1, 1], out[x, y, 2C + 2, 1] = gx, gy
        end
    end
    return nothing
end

function cuda_tiny_roma_warp_and_pack!(packed_out::CUDA.CuArray{T,4}, feat_a::CUDA.CuArray{T,4},
                                       feat_b::CUDA.CuArray{T,4}, flow::CUDA.CuArray{Float32,4}) where {T<:Union{Float32,Float16}}
    W, H, C = NeuralFeatures._tiny_roma_pack_dims(packed_out, feat_a, feat_b, flow)
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(W * H, t) _cuda_tiny_roma_pack!(packed_out, feat_a, feat_b, flow, W, H, C)
    return packed_out
end

function _cuda_tiny_roma_update!(dst, base, delta, scales::NTuple{3,Float32})
    i = _cuda_operator_index()
    if i <= length(dst)
        c = mod(fld(i - 1, size(dst, 1) * size(dst, 2)), 3) + 1
        @inbounds dst[i] = CUDA.add_rn(base[i], Float32(delta[i]) * scales[c])
    end
    return nothing
end

function cuda_tiny_roma_update_matches!(dst::CUDA.CuArray{Float32,4}, base::CUDA.CuArray{Float32,4},
                                        delta::CUDA.CuArray{T,4}, w1_proc::Int, h1_proc::Int) where {T<:Union{Float32,Float16}}
    scales = NeuralFeatures._tiny_roma_update_scales(dst, base, delta, w1_proc, h1_proc)
    isempty(dst) && return dst
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(length(dst), t) _cuda_tiny_roma_update!(dst, base, delta, scales)
    return dst
end

@inline function _cuda_tiny_roma_pixel(u::Float32, extent::Float32)
    # Match the CPU rounding of the target coordinate before adding the origin.
    return CUDA.add_rn(0.5f0, 0.5f0 * (u + 1.0f0) * extent)
end

function _cuda_tiny_roma_dense!(warp, conf, flow, cert, W_b::Float32, H_b::Float32)
    i = _cuda_operator_index()
    if i <= length(conf)
        y, x = divrem(i - 1, size(conf, 1))
        x, y = x + 1, y + 1
        @inbounds begin
            warp[1, x, y] = _cuda_tiny_roma_pixel(flow[x, y, 1, 1], W_b)
            warp[2, x, y] = _cuda_tiny_roma_pixel(flow[x, y, 2, 1], H_b)
            conf[x, y] = NeuralFeatures._tiny_roma_confidence(cert[x, y, 1, 1])
        end
    end
    return nothing
end

function cuda_tiny_roma_to_dense_warp!(warp_out::CUDA.CuArray{Float32,3}, conf_out::CUDA.CuMatrix{Float32},
                                       flow_up::CUDA.CuArray{Float32,4}, cert_up::CUDA.CuArray{Float32,4},
                                       w_b::Int, h_b::Int)
    NeuralFeatures._tiny_roma_output_dims(warp_out, conf_out, flow_up, cert_up, w_b, h_b)
    isempty(conf_out) && return warp_out
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(length(conf_out), t) _cuda_tiny_roma_dense!(
        warp_out, conf_out, flow_up, cert_up, Float32(w_b), Float32(h_b))
    return warp_out
end
