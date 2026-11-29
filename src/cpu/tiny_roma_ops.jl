function _tiny_roma_corr_dims(out, a, b, corr, exact::Bool)
    W_a, H_a, C, B_a = size(a)
    W_b, H_b, C_b, B_b = size(b)
    min(W_a, H_a, W_b, H_b, C) > 0 || throw(ArgumentError("TinyRoMa feature dimensions must be positive"))
    B_a == B_b == 1 && C == C_b && size(out) == (W_a, H_a, 2, 1) ||
        throw(DimensionMismatch("incorrect TinyRoMa correlation feature or output shapes"))
    if !exact && !(W_b % 4 == 0 && H_b % 4 == 0)
        throw(ArgumentError("TinyRoMa strided position embedding requires target dimensions divisible by four"))
    end
    L_a, L_b = W_a * H_a, W_b * H_b
    size(corr, 1) >= L_b && size(corr, 2) >= L_a ||
        throw(DimensionMismatch("TinyRoMa correlation buffer needs at least ($L_b, $L_a) entries by axis"))
    return L_a, L_b
end

@inline _tiny_roma_grid(i::Int, n::Int) = -1.0f0 + Float32(2i - 1) / Float32(n)

@inline function _tiny_roma_lr_grid(i::Int, n::Int)
    n == 1 && return 0.0f0
    hi = Float32(1.0 - 1.0 / n)
    step = (2.0f0 * hi) / Float32(n - 1)
    # Evaluate the two halves from their nearest endpoint, as torch.linspace does.
    return i <= n ÷ 2 ? -hi + step * Float32(i - 1) : hi - step * Float32(n - i)
end

@inline function _tiny_roma_full_xy(j::Int, W::Int, H::Int)
    y, x = divrem(j - 1, W)
    return _tiny_roma_grid(x + 1, W), _tiny_roma_grid(y + 1, H)
end

@inline function _tiny_roma_stride_entry(j::Int, W::Int, W_low::Int)
    y, x = divrem(j - 1, W_low)
    return 4y * W + 4x + 1, x + 1, y + 1
end

@inline function _tiny_roma_write_position!(out, i::Int, x::Float32, y::Float32)
    @inbounds out[i] = x
    @inbounds out[i + size(out, 1) * size(out, 2)] = y
    return nothing
end

function _tiny_roma_position(corr, i::Int, W::Int, H::Int, best_j::Int, high::Float32, ::Val{true})
    total = 0.0f0
    @inbounds for j in 1:(W * H)
        total += exp(corr[j, i] - high)
    end
    x, y = 0.0f0, 0.0f0
    @inbounds for j in 1:(W * H)
        p = exp(corr[j, i] - high) / total
        gx, gy = _tiny_roma_full_xy(j, W, H)
        x += p * gx
        y += p * gy
    end
    return x, y
end

function _tiny_roma_position(corr, i::Int, W::Int, H::Int, best_j::Int, high::Float32, ::Val{false})
    W_low, H_low = W ÷ 4, H ÷ 4
    best_logit = Float32(best_j - 1)
    high = best_logit
    @inbounds for j in 1:(W_low * H_low)
        row, _, _ = _tiny_roma_stride_entry(j, W, W_low)
        high = max(high, corr[row, i])
    end
    total = 0.0f0
    @inbounds for j in 1:(W_low * H_low)
        row, _, _ = _tiny_roma_stride_entry(j, W, W_low)
        total += exp(corr[row, i] - high)
    end
    best_mass = exp(best_logit - high)
    total += best_mass
    x, y = 0.0f0, 0.0f0
    @inbounds for j in 1:(W_low * H_low)
        row, ix, iy = _tiny_roma_stride_entry(j, W, W_low)
        p = exp(corr[row, i] - high) / total
        x += p * _tiny_roma_lr_grid(ix, W_low)
        y += p * _tiny_roma_lr_grid(iy, H_low)
    end
    gx, gy = _tiny_roma_full_xy(best_j, W, H)
    p_best = best_mass / total
    return x + p_best * gx, y + p_best * gy
end

function _tiny_roma_positions!(out, corr, W::Int, H::Int, L_a::Int, scale::Float32, mode::Val{Exact}) where {Exact}
    @inbounds for i in 1:L_a
        high, best_j = -Inf32, 1
        for j in 1:(W * H)
            s = corr[j, i] / scale
            corr[j, i] = s
            if s > high
                high, best_j = s, j
            end
        end
        x, y = _tiny_roma_position(corr, i, W, H, best_j, high, mode)
        _tiny_roma_write_position!(out, i, x, y)
    end
    return out
end

function tiny_roma_corr_pos_embed!(warp_out::Array{Float32,4}, feat_a::Array{Float32,4}, feat_b::Array{Float32,4},
                                   corr_buf::Matrix{Float32}; exact_softmax::Bool=false)
    L_a, L_b = _tiny_roma_corr_dims(warp_out, feat_a, feat_b, corr_buf, exact_softmax)
    C = size(feat_a, 3)
    a = reshape(view(feat_a, :, :, :, :), L_a, C)
    b = reshape(view(feat_b, :, :, :, :), L_b, C)
    LinearAlgebra.mul!(view(corr_buf, 1:L_b, 1:L_a), b, transpose(a))
    W_b, H_b = size(feat_b, 1), size(feat_b, 2)
    scale = sqrt(Float32(C))
    if exact_softmax
        return _tiny_roma_positions!(warp_out, corr_buf, W_b, H_b, L_a, scale, Val(true))
    end
    return _tiny_roma_positions!(warp_out, corr_buf, W_b, H_b, L_a, scale, Val(false))
end

function _tiny_roma_pack_dims(out, a, b, flow)
    W, H, C, B = size(a)
    min(W, H, C, size(b, 1), size(b, 2)) > 0 ||
        throw(ArgumentError("TinyRoMa feature dimensions must be positive"))
    B == size(b, 4) == size(flow, 4) == 1 && size(b, 3) == C &&
        size(flow, 1) == W && size(flow, 2) == H && size(flow, 3) >= 2 &&
        size(out) == (W, H, 2C + 2, 1) || throw(DimensionMismatch("incorrect TinyRoMa refiner input shapes"))
    return W, H, C
end

@inline _tiny_roma_grid_sample_index(x::Float32, extent::Int) =
    ((x + 1.0f0) * Float32(extent) - 1.0f0) * 0.5f0

function tiny_roma_warp_and_pack!(packed_out::Array{Float32,4}, feat_a::Array{Float32,4},
                                  feat_b::Array{Float32,4}, flow::Array{Float32,4})
    W, H, C = _tiny_roma_pack_dims(packed_out, feat_a, feat_b, flow)
    W_b, H_b = size(feat_b, 1), size(feat_b, 2)
    @inbounds for y in 1:H, x in 1:W
        gx, gy = flow[x, y, 1, 1], flow[x, y, 2, 1]
        u, v = _tiny_roma_grid_sample_index(gx, W_b), _tiny_roma_grid_sample_index(gy, H_b)
        for c in 1:C
            packed_out[x, y, c, 1] = feat_a[x, y, c, 1]
        end
        if _deform_inside(u, v, W_b, H_b)
            taps = _deform_weights(u, v)
            for c in 1:C
                packed_out[x, y, C + c, 1] = _deform_sample(feat_b, taps, W_b, H_b, c, 1)
            end
        else
            for c in 1:C
                packed_out[x, y, C + c, 1] = 0.0f0
            end
        end
        packed_out[x, y, 2C + 1, 1], packed_out[x, y, 2C + 2, 1] = gx, gy
    end
    return packed_out
end

function _tiny_roma_update_scales(dst, base, delta, w::Int, h::Int)
    min(w, h) > 0 || throw(ArgumentError("TinyRoMa processed image dimensions must be positive"))
    size(dst) == size(base) == size(delta) && size(dst, 3) == 3 ||
        throw(DimensionMismatch("TinyRoMa matcher updates require matching three-channel tensors"))
    return (2.0f0 / Float32(w), 2.0f0 / Float32(h), 1.0f0)
end

function tiny_roma_update_matches!(dst::Array{Float32,4}, base::Array{Float32,4}, delta::Array{Float32,4},
                                   w1_proc::Int, h1_proc::Int)
    scales = _tiny_roma_update_scales(dst, base, delta, w1_proc, h1_proc)
    @inbounds for b in axes(dst, 4), c in axes(dst, 3), y in axes(dst, 2)
        scale = scales[c]
        @simd for x in axes(dst, 1)
            dst[x, y, c, b] = base[x, y, c, b] + delta[x, y, c, b] * scale
        end
    end
    return dst
end

function _tiny_roma_output_dims(warp, conf, flow, cert, w_b::Int, h_b::Int)
    min(w_b, h_b) > 0 || throw(ArgumentError("TinyRoMa target image dimensions must be positive"))
    W, H = size(conf)
    size(warp) == (2, W, H) && size(flow, 1) == W && size(flow, 2) == H && size(flow, 3) >= 2 &&
        size(flow, 4) == 1 && size(cert) == (W, H, 1, 1) ||
        throw(DimensionMismatch("incorrect TinyRoMa dense warp output shapes"))
    return W, H
end

@inline _tiny_roma_pixel(u::Float32, extent::Float32) = 0.5f0 + 0.5f0 * (u + 1.0f0) * extent
@inline _tiny_roma_confidence(logit::Float32) = inv(1.0f0 + exp(-logit))

function tiny_roma_to_dense_warp!(warp_out::Array{Float32,3}, conf_out::Matrix{Float32},
                                  flow_up::Array{Float32,4}, cert_up::Array{Float32,4}, w_b::Int, h_b::Int)
    W, H = _tiny_roma_output_dims(warp_out, conf_out, flow_up, cert_up, w_b, h_b)
    W_b, H_b = Float32(w_b), Float32(h_b)
    @inbounds for y in 1:H, x in 1:W
        warp_out[1, x, y] = _tiny_roma_pixel(flow_up[x, y, 1, 1], W_b)
        warp_out[2, x, y] = _tiny_roma_pixel(flow_up[x, y, 2, 1], H_b)
        conf_out[x, y] = _tiny_roma_confidence(cert_up[x, y, 1, 1])
    end
    return warp_out
end
