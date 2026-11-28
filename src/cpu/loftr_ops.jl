@inline _loftr_leaky(x::Float32, slope::Float32) = x > 0.0f0 ? x : slope * x
@inline _loftr_elu1(x::Float32) = x >= 0.0f0 ? x + 1.0f0 : exp(x)

function loftr_leaky_relu!(out::AbstractArray{Float32}, x::AbstractArray{Float32}; slope::Float32=0.01f0)
    axes(out) == axes(x) || throw(DimensionMismatch("LoFTR activation axes must match"))
    @inbounds for i in eachindex(out, x)
        out[i] = _loftr_leaky(x[i], slope)
    end
    return out
end

function loftr_elu_plus_one!(out::AbstractArray{Float32}, x::AbstractArray{Float32})
    axes(out) == axes(x) || throw(DimensionMismatch("LoFTR activation axes must match"))
    @inbounds for i in eachindex(out, x)
        out[i] = _loftr_elu1(x[i])
    end
    return out
end

function _loftr_posenc_step(dst::Tuple{Int,Int}, src::NTuple{4,Int}, fixed::Bool)
    W, H, C, B = src
    B == 1 && dst == (C, W * H) || throw(DimensionMismatch("LoFTR position encoding expects one packed feature map"))
    C > 0 && C % 4 == 0 || throw(ArgumentError("LoFTR positional encoding requires channels divisible by four"))
    return fixed ? -log(10000.0) / Float64(C ÷ 2) : fld(-log(10000.0) / Float64(C), 2.0)
end

function loftr_pack_posenc2d!(out::AbstractMatrix{Float32}, feat::Array{Float32,4}; temp_bug_fix::Bool=false)
    step = _loftr_posenc_step(size(out), size(feat), temp_bug_fix)
    Base.require_one_based_indexing(out)
    W, H, C, _ = size(feat)
    @inbounds for k in 0:(C ÷ 4 - 1)
        d = exp(Float32(2k * step))
        c = 4k + 1
        for y in 1:H
            sin_y, cos_y = sincos(Float32(y) * d)
            for x in 1:W
                sin_x, cos_x = sincos(Float32(x) * d)
                col = x + (y - 1) * W
                out[c, col] = feat[x, y, c, 1] + sin_x
                out[c + 1, col] = feat[x, y, c + 1, 1] + cos_x
                out[c + 2, col] = feat[x, y, c + 2, 1] + sin_y
                out[c + 3, col] = feat[x, y, c + 3, 1] + cos_y
            end
        end
    end
    return out
end

function _loftr_attention_dims(out, q, k, v, num_heads::Int, eps::Float32)
    D, L = size(q, 1), size(q, 2)
    S = size(k, 2)
    num_heads > 0 && D > 0 && D % num_heads == 0 ||
        throw(ArgumentError("LoFTR attention channels must be divisible by a positive head count"))
    isfinite(eps) && eps > 0 || throw(ArgumentError("LoFTR attention epsilon must be positive and finite"))
    size(out, 1) == D && size(out, 2) == L && size(k, 1) == size(v, 1) == D && size(v, 2) == S ||
        throw(DimensionMismatch("incompatible LoFTR attention tensors"))
    return D ÷ num_heads, L, S
end

function _loftr_attention_scratch(kv, ksum, z, hd::Int, heads::Int, L::Int)
    size(kv, 1) == size(kv, 2) == size(ksum, 1) == hd &&
        size(kv, 3) == size(ksum, 2) == size(z, 1) == heads && size(z, 2) >= L ||
        throw(DimensionMismatch("incorrect LoFTR attention scratch dimensions"))
    return nothing
end

function _loftr_attention_batch_count(n::Int, out, q, k, v, kv, ksum, z)
    n >= 0 || throw(ArgumentError("LoFTR match count must be nonnegative"))
    n <= min(size(out, 3), size(q, 3), size(k, 3), size(v, 3), size(kv, 4), size(ksum, 3), size(z, 3)) ||
        throw(DimensionMismatch("LoFTR attention batch capacity exceeded"))
    return nothing
end

function _loftr_linear_attention!(out, q, k, v, kv, ksum, z, hd::Int, heads::Int, L::Int, S::Int, eps::Float32)
    L == 0 && return out
    if S == 0
        fill!(out, 0.0f0)
        fill!(kv, 0.0f0)
        fill!(ksum, 0.0f0)
        fill!(view(z, :, 1:L), inv(eps))
        return out
    end
    length_scale = Float32(S)
    @inbounds for h in 1:heads
        rows = ((h - 1) * hd + 1):(h * hd)
        part = view(kv, :, :, h)
        sums = view(ksum, :, h)
        fill!(sums, 0.0f0)
        for s in 1:S
            @simd for i in 1:hd
                sums[i] += k[rows[i], s]
            end
        end
        # Stage up to L scaled value columns in the output before writing this head.
        for first in 1:L:S
            count = min(L, S - first + 1)
            values = view(out, rows, 1:count)
            for j in 1:count, i in 1:hd
                values[i, j] = v[rows[i], first + j - 1] / length_scale
            end
            LinearAlgebra.mul!(part, view(k, rows, first:(first + count - 1)), transpose(values),
                               1.0f0, first == 1 ? 0.0f0 : 1.0f0)
        end
        dst = view(out, rows, :)
        LinearAlgebra.mul!(dst, transpose(part), view(q, rows, :))
        for l in 1:L
            total = 0.0f0
            @simd for i in 1:hd
                total += q[rows[i], l] * sums[i]
            end
            z[h, l] = inv(total + eps)
            for i in 1:hd
                dst[i, l] = (dst[i, l] * z[h, l]) * length_scale
            end
        end
    end
    return out
end

# z accepts a column-prefix view of the model workspace.
function loftr_linear_attention!(out::AbstractMatrix{Float32}, phi_q::AbstractMatrix{Float32},
                                 phi_k::AbstractMatrix{Float32}, v::AbstractMatrix{Float32},
                                 kv_buf::Array{Float32,3}, ksum_buf::Matrix{Float32}, z_buf::AbstractMatrix{Float32};
                                 num_heads::Int=8, eps::Float32=1.0f-6)
    hd, L, S = _loftr_attention_dims(out, phi_q, phi_k, v, num_heads, eps)
    _loftr_attention_scratch(kv_buf, ksum_buf, z_buf, hd, num_heads, L)
    Base.require_one_based_indexing(out, phi_q, phi_k, v, z_buf)
    return _loftr_linear_attention!(out, phi_q, phi_k, v, kv_buf, ksum_buf, z_buf, hd, num_heads, L, S, eps)
end

function loftr_linear_attention_batched!(out::AbstractArray{Float32,3}, phi_q::AbstractArray{Float32,3},
                                         phi_k::AbstractArray{Float32,3}, v::AbstractArray{Float32,3},
                                         kv_buf::Array{Float32,4}, ksum_buf::Array{Float32,3},
                                         z_buf::Array{Float32,3}, n_matches::Int;
                                         num_heads::Int=8, eps::Float32=1.0f-6)
    _loftr_attention_batch_count(n_matches, out, phi_q, phi_k, v, kv_buf, ksum_buf, z_buf)
    n_matches == 0 && return out
    hd, L, S = _loftr_attention_dims(out, phi_q, phi_k, v, num_heads, eps)
    _loftr_attention_scratch(kv_buf, ksum_buf, z_buf, hd, num_heads, L)
    Base.require_one_based_indexing(out, phi_q, phi_k, v)
    for m in 1:n_matches
        _loftr_linear_attention!(view(out, :, :, m), view(phi_q, :, :, m), view(phi_k, :, :, m), view(v, :, :, m),
                                 view(kv_buf, :, :, :, m), view(ksum_buf, :, :, m), view(z_buf, :, :, m),
                                 hd, num_heads, L, S, eps)
    end
    return out
end

function _loftr_coarse_dims(conf, sim, row_max, col_max, a, b, wa::Int, ha::Int, wb::Int, hb::Int,
                             temperature::Float32, threshold::Float32, border::Int)
    min(wa, ha, wb, hb, border) >= 0 || throw(ArgumentError("LoFTR grid dimensions and border must be nonnegative"))
    isfinite(temperature) && temperature > 0 && isfinite(threshold) ||
        throw(ArgumentError("LoFTR temperature must be positive and finite and threshold must be finite"))
    D, La = size(a)
    Lb = size(b, 2)
    D > 0 && D == size(b, 1) && La == Base.checked_mul(wa, ha) && Lb == Base.checked_mul(wb, hb) ||
        throw(DimensionMismatch("LoFTR feature shapes must match their coarse grids"))
    max(La, Lb) <= typemax(Int32) || throw(ArgumentError("LoFTR coarse grid exceeds Int32 index capacity"))
    size(conf, 1) >= La && size(conf, 2) >= Lb && size(sim, 1) >= La && size(sim, 2) >= Lb &&
        length(row_max) >= La && length(col_max) >= Lb || throw(DimensionMismatch("LoFTR coarse scratch capacity exceeded"))
    # Both sides of the upstream dot product are scaled by 1 / sqrt(D).
    return La, Lb, inv(Float32(D) * temperature)
end

@inline function _loftr_interior(i::Int, w::Int, h::Int, border::Int)
    y, x = divrem(i - 1, w)
    return border <= x < w - border && border <= y < h - border
end

function _loftr_dual_softmax!(conf, sim, row_max, col_max, La::Int, Lb::Int, scale::Float32)
    @inbounds for j in 1:Lb
        high = -Inf32
        for i in 1:La
            s = sim[i, j] * scale
            sim[i, j] = s
            high = max(high, s)
        end
        total = 0.0f0
        for i in 1:La
            val = exp(sim[i, j] - high)
            conf[i, j] = val
            total += val
        end
        for i in 1:La
            conf[i, j] /= total
        end
        col_max[j] = -Inf32
    end
    @inbounds for i in 1:La
        high = -Inf32
        for j in 1:Lb
            high = max(high, sim[i, j])
        end
        total = 0.0f0
        for j in 1:Lb
            total += exp(sim[i, j] - high)
        end
        best = -Inf32
        for j in 1:Lb
            value = conf[i, j] * (exp(sim[i, j] - high) / total)
            conf[i, j] = value
            col_max[j] = max(col_max[j], value)
            best = max(best, value)
        end
        row_max[i] = best
    end
    return nothing
end

function loftr_dual_softmax_match!(idx_a::AbstractVector{Int32}, idx_b::AbstractVector{Int32},
                                   scores::AbstractVector{Float32}, conf_buf::AbstractMatrix{Float32},
                                   sim_buf::AbstractMatrix{Float32}, row_max::AbstractVector{Float32},
                                   col_max::AbstractVector{Float32}, feat_a::AbstractMatrix{Float32},
                                   feat_b::AbstractMatrix{Float32}, wa::Int, ha::Int, wb::Int, hb::Int;
                                   temperature::Float32=0.1f0, threshold::Float32=0.2f0, border_rm::Int=2)::Int
    La, Lb, scale = _loftr_coarse_dims(conf_buf, sim_buf, row_max, col_max, feat_a, feat_b,
                                      wa, ha, wb, hb, temperature, threshold, border_rm)
    (La == 0 || Lb == 0) && return 0
    Base.require_one_based_indexing(idx_a, idx_b, scores, conf_buf, sim_buf, row_max, col_max, feat_a, feat_b)
    sim = view(sim_buf, 1:La, 1:Lb)
    LinearAlgebra.mul!(sim, transpose(feat_a), feat_b)
    _loftr_dual_softmax!(conf_buf, sim, row_max, col_max, La, Lb, scale)
    capacity = min(length(idx_a), length(idx_b), length(scores))
    count = 0
    @inbounds for i in 1:La
        best = row_max[i]
        if best > threshold && _loftr_interior(i, wa, ha, border_rm)
            for j in 1:Lb
                if best == conf_buf[i, j] == col_max[j] && _loftr_interior(j, wb, hb, border_rm)
                    count < capacity || throw(DimensionMismatch("LoFTR coarse match output capacity exceeded"))
                    count += 1
                    idx_a[count], idx_b[count], scores[count] = Int32(i), Int32(j), best
                    break
                end
            end
        end
    end
    return count
end

@inline function _loftr_window_area(W::Int)
    W > 0 && isodd(W) || throw(ArgumentError("LoFTR window width must be positive and odd"))
    return Base.checked_mul(W, W)
end

function _loftr_unfold_dims(out, feat, indices, n::Int, w_c::Int, W::Int, stride::Int)
    WW = _loftr_window_area(W)
    min(w_c, stride) > 0 && n >= 0 || throw(ArgumentError("invalid LoFTR unfold geometry or match count"))
    size(feat, 4) == 1 && size(out, 1) == size(feat, 3) && size(out, 2) == WW &&
        n <= min(size(out, 3), length(indices)) || throw(DimensionMismatch("incorrect LoFTR unfold shapes"))
    return WW
end

@inline function _loftr_window_pixel(index::Int, ww::Int, w_c::Int, W::Int, stride::Int)
    cy, cx = divrem(index - 1, w_c)
    dy, dx = divrem(ww - 1, W)
    return cx * stride + dx - W ÷ 2 + 1, cy * stride + dy - W ÷ 2 + 1
end

function loftr_unfold_windows!(out::AbstractArray{Float32,3}, feat::AbstractArray{Float32,4},
                               coarse_idx::AbstractVector{Int32}, n_matches::Int, w_c::Int; W::Int=5, stride::Int=4)
    WW = _loftr_unfold_dims(out, feat, coarse_idx, n_matches, w_c, W, stride)
    Base.require_one_based_indexing(out, feat, coarse_idx)
    @inbounds for m in 1:n_matches, ww in 1:WW
        index = Int(coarse_idx[m])
        x, y = _loftr_window_pixel(index, ww, w_c, W, stride)
        valid = index > 0 && 1 <= x <= size(feat, 1) && 1 <= y <= size(feat, 2)
        for c in axes(out, 1)
            out[c, ww, m] = valid ? feat[x, y, c, 1] : 0.0f0
        end
    end
    return out
end

function _loftr_fine_dims(out, a, b, n::Int, W::Int)
    WW = _loftr_window_area(W)
    n >= 0 || throw(ArgumentError("LoFTR match count must be nonnegative"))
    C = size(a, 1)
    C > 0 && size(b, 1) == C && size(a, 2) == size(b, 2) == WW && size(out, 1) == 2 &&
        n <= min(size(a, 3), size(b, 3), size(out, 2)) || throw(DimensionMismatch("incorrect LoFTR fine match shapes"))
    return C, WW
end

@inline function _loftr_fine_logit(a, b, C::Int, center::Int, ww::Int, m::Int, scale::Float32)
    sim = 0.0f0
    @inbounds @simd for i in 1:C
        sim += a[i, center, m] * b[i, ww, m]
    end
    return sim * scale
end

@inline function _loftr_dsnt_point(ww::Int, W::Int)
    y, x = divrem(ww - 1, W)
    step = W == 1 ? 0.0f0 : 2.0f0 / Float32(W - 1)
    return Float32(x) * step - 1.0f0, Float32(y) * step - 1.0f0
end

function loftr_dsnt_fine_match!(offsets_b::AbstractMatrix{Float32}, feat_a_win::AbstractArray{Float32,3},
                                feat_b_win::AbstractArray{Float32,3}, n_matches::Int; W::Int=5)
    C, WW = _loftr_fine_dims(offsets_b, feat_a_win, feat_b_win, n_matches, W)
    Base.require_one_based_indexing(offsets_b, feat_a_win, feat_b_win)
    center, scale = WW ÷ 2 + 1, inv(sqrt(Float32(C)))
    @inbounds for m in 1:n_matches
        high = -Inf32
        for ww in 1:WW
            high = max(high, _loftr_fine_logit(feat_a_win, feat_b_win, C, center, ww, m, scale))
        end
        mass, x, y = 0.0f0, 0.0f0, 0.0f0
        for ww in 1:WW
            p = exp(_loftr_fine_logit(feat_a_win, feat_b_win, C, center, ww, m, scale) - high)
            dx, dy = _loftr_dsnt_point(ww, W)
            mass += p
            x += p * dx
            y += p * dy
        end
        offsets_b[1, m], offsets_b[2, m] = x / mass, y / mass
    end
    return offsets_b
end
