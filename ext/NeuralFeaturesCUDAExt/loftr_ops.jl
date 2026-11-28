function _cuda_loftr_activation!(out, x, slope::Float32, ::Val{ELU}) where {ELU}
    i = _cuda_operator_index()
    if i <= length(out)
        @inbounds begin
            v = Float32(x[i])
            out[i] = ELU ? NeuralFeatures._loftr_elu1(v) : NeuralFeatures._loftr_leaky(v, slope)
        end
    end
    return nothing
end

function cuda_loftr_leaky_relu!(out::CUDA.CuArray{T}, x::CUDA.CuArray{T};
                                slope::Float32=0.01f0) where {T<:Union{Float32,Float16}}
    size(out) == size(x) || throw(DimensionMismatch("LoFTR activation shapes must match"))
    isempty(out) && return out
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(length(out), t) _cuda_loftr_activation!(out, x, slope, Val(false))
    return out
end

function cuda_loftr_elu_plus_one!(out::CUDA.CuArray{Float32}, x::CUDA.CuArray{Float32})
    size(out) == size(x) || throw(DimensionMismatch("LoFTR activation shapes must match"))
    isempty(out) && return out
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(length(out), t) _cuda_loftr_activation!(out, x, 0.0f0, Val(true))
    return out
end

function _cuda_loftr_posenc!(out, feat, step::Float64)
    i = _cuda_operator_index()
    C = size(out, 1)
    groups = C ÷ 4
    if i <= groups * size(out, 2)
        col, k = divrem(i - 1, groups)
        y, x = divrem(col, size(feat, 1))
        d = exp(Float32(2k * step))
        sx, cx = sincos(Float32(x + 1) * d)
        sy, cy = sincos(Float32(y + 1) * d)
        ch = 4k + 1
        @inbounds begin
            out[ch, col + 1] = Float32(feat[x + 1, y + 1, ch, 1]) + sx
            out[ch + 1, col + 1] = Float32(feat[x + 1, y + 1, ch + 1, 1]) + cx
            out[ch + 2, col + 1] = Float32(feat[x + 1, y + 1, ch + 2, 1]) + sy
            out[ch + 3, col + 1] = Float32(feat[x + 1, y + 1, ch + 3, 1]) + cy
        end
    end
    return nothing
end

function cuda_loftr_pack_posenc2d!(out::CUDA.CuMatrix{Float32}, feat::CUDA.CuArray{T,4};
                                   temp_bug_fix::Bool=false) where {T<:Union{Float32,Float16}}
    step = NeuralFeatures._loftr_posenc_step(size(out), size(feat), temp_bug_fix)
    isempty(out) && return out
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(length(out) ÷ 4, t) _cuda_loftr_posenc!(out, feat, step)
    return out
end

function _cuda_loftr_scale_values!(out, v, first::Int, count::Int, scale::Float32)
    i = _cuda_operator_index()
    if i <= size(out, 1) * count
        @inbounds out[i] = v[i + (first - 1) * size(v, 1)] / scale
    end
    return nothing
end

function _cuda_loftr_ksum!(sums, k)
    i = _cuda_operator_index()
    if i <= length(sums)
        total = 0.0f0
        @inbounds for s in axes(k, 2)
            total += k[i, s]
        end
        @inbounds sums[i] = total
    end
    return nothing
end

function _cuda_loftr_normalize_attention!(out, q, sums, z, hd::Int, heads::Int, S::Float32, eps::Float32)
    i = _cuda_operator_index()
    if i <= heads * size(q, 2)
        l, h = divrem(i - 1, heads)
        first = h * hd
        total = 0.0f0
        @inbounds for d in 1:hd
            total += q[first + d, l + 1] * sums[d, h + 1]
        end
        factor = inv(total + eps)
        @inbounds begin
            z[h + 1, l + 1] = factor
            for d in 1:hd
                out[first + d, l + 1] = (out[first + d, l + 1] * factor) * S
            end
        end
    end
    return nothing
end

function cuda_loftr_linear_attention!(out::CUDA.DenseCuMatrix{Float32}, phi_q::CUDA.DenseCuMatrix{Float32},
                                      phi_k::CUDA.DenseCuMatrix{Float32}, v::CUDA.DenseCuMatrix{Float32},
                                      kv_buf::CUDA.CuArray{Float32,3}, ksum_buf::CUDA.CuMatrix{Float32},
                                      z_buf::CUDA.CuMatrix{Float32}; num_heads::Int=8, eps::Float32=1.0f-6)
    hd, L, S = NeuralFeatures._loftr_attention_dims(out, phi_q, phi_k, v, num_heads, eps)
    NeuralFeatures._loftr_attention_scratch(kv_buf, ksum_buf, z_buf, hd, num_heads, L)
    L == 0 && return out
    if S == 0
        fill!(out, 0.0f0)
        fill!(kv_buf, 0.0f0)
        fill!(ksum_buf, 0.0f0)
        fill!(view(z_buf, :, 1:L), inv(eps))
        return out
    end
    t = _CUDA_OPERATOR_THREADS
    length_scale = Float32(S)
    _cuda_with_blas_math(true) do
        for first in 1:L:S
            count = min(L, S - first + 1)
            CUDA.@cuda threads=t blocks=cld(size(out, 1) * count, t) _cuda_loftr_scale_values!(out, v, first, count, length_scale)
            for h in 1:num_heads
                rows = ((h - 1) * hd + 1):(h * hd)
                part = view(kv_buf, :, :, h)
                LinearAlgebra.mul!(part, view(phi_k, rows, first:(first + count - 1)), transpose(view(out, rows, 1:count)),
                                   1.0f0, first == 1 ? 0.0f0 : 1.0f0)
            end
        end
        for h in 1:num_heads
            rows = ((h - 1) * hd + 1):(h * hd)
            LinearAlgebra.mul!(view(out, rows, :), transpose(view(kv_buf, :, :, h)), view(phi_q, rows, :))
        end
    end
    CUDA.@cuda threads=t blocks=cld(length(ksum_buf), t) _cuda_loftr_ksum!(ksum_buf, phi_k)
    CUDA.@cuda threads=t blocks=cld(num_heads * L, t) _cuda_loftr_normalize_attention!(
        out, phi_q, ksum_buf, z_buf, hd, num_heads, length_scale, eps)
    return out
end

function _cuda_loftr_attention_batch!(out, q, k, v, kv, sums, z,
                                      hd::Int, heads::Int, L::Int, S::Int, eps::Float32)
    m, h = divrem(Int(CUDA.blockIdx().x) - 1, heads)
    t = Int(CUDA.threadIdx().x)
    threads = Int(CUDA.blockDim().x)
    m += 1
    first = h * hd
    h += 1
    length_scale = Float32(S)
    @inbounds for i in t:threads:hd
        total = 0.0f0
        for s in 1:S
            total += k[first + i, s, m]
        end
        sums[i, h, m] = total
    end
    @inbounds for i in t:threads:(hd * hd)
        dst, src = divrem(i - 1, hd)
        total = 0.0f0
        for s in 1:S
            total += k[first + src + 1, s, m] * (v[first + dst + 1, s, m] / length_scale)
        end
        kv[src + 1, dst + 1, h, m] = total
    end
    CUDA.sync_threads()
    @inbounds for l in t:threads:L
        total = 0.0f0
        if S > 0
            for d in 1:hd
                total += q[first + d, l, m] * sums[d, h, m]
            end
        end
        z[h, l, m] = inv(total + eps)
    end
    CUDA.sync_threads()
    @inbounds for i in t:threads:(hd * L)
        l, d = divrem(i - 1, hd)
        total = 0.0f0
        if S > 0
            for src in 1:hd
                total += kv[src, d + 1, h, m] * q[first + src, l + 1, m]
            end
            total = (total * z[h, l + 1, m]) * length_scale
        end
        out[first + d + 1, l + 1, m] = total
    end
    return nothing
end

function cuda_loftr_linear_attention_batched!(out::CUDA.CuArray{Float32,3}, phi_q::CUDA.CuArray{Float32,3},
                                              phi_k::CUDA.CuArray{Float32,3}, v::CUDA.CuArray{Float32,3},
                                              kv_buf::CUDA.CuArray{Float32,4}, ksum_buf::CUDA.CuArray{Float32,3},
                                              z_buf::CUDA.CuArray{Float32,3}, n_matches::Int;
                                              num_heads::Int=8, eps::Float32=1.0f-6)
    NeuralFeatures._loftr_attention_batch_count(n_matches, out, phi_q, phi_k, v, kv_buf, ksum_buf, z_buf)
    n_matches == 0 && return out
    hd, L, S = NeuralFeatures._loftr_attention_dims(out, phi_q, phi_k, v, num_heads, eps)
    NeuralFeatures._loftr_attention_scratch(kv_buf, ksum_buf, z_buf, hd, num_heads, L)
    L == 0 && return out
    CUDA.@cuda threads=128 blocks=(num_heads * n_matches) _cuda_loftr_attention_batch!(
        out, phi_q, phi_k, v, kv_buf, ksum_buf, z_buf, hd, num_heads, L, S, eps)
    return out
end

@inline function _cuda_loftr_reduce!(scratch, t::Int, v::Float32, op::F) where {F}
    @inbounds scratch[t] = v
    CUDA.sync_threads()
    delta = Int(CUDA.blockDim().x) ÷ 2
    while delta > 0
        if t <= delta
            @inbounds scratch[t] = op(scratch[t], scratch[t + delta])
        end
        CUDA.sync_threads()
        delta ÷= 2
    end
    value = @inbounds scratch[1]
    CUDA.sync_threads()
    return value
end

function _cuda_loftr_dual_axis!(conf, sim, maxima, La::Int, Lb::Int, scale::Float32, ::Val{Column}) where {Column}
    t = Int(CUDA.threadIdx().x)
    position = Int(CUDA.blockIdx().x)
    limit = Column ? La : Lb
    scratch = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    high = -Inf32
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:limit
        i, k = Column ? (j, position) : (position, j)
        value = sim[i, k]
        if Column
            value *= scale
            sim[i, k] = value
        end
        high = max(high, value)
    end
    high = _cuda_loftr_reduce!(scratch, t, high, max)
    denom = 0.0f0
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:limit
        i, k = Column ? (j, position) : (position, j)
        denom += exp(sim[i, k] - high)
    end
    denom = _cuda_loftr_reduce!(scratch, t, denom, +)
    best = -Inf32
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:limit
        i, k = Column ? (j, position) : (position, j)
        p = exp(sim[i, k] - high) / denom
        value = Column ? p : conf[i, k] * p
        conf[i, k] = value
        best = max(best, value)
    end
    if !Column
        best = _cuda_loftr_reduce!(scratch, t, best, max)
        t == 1 && (@inbounds maxima[position] = best)
    end
    return nothing
end

function _cuda_loftr_column_max!(maxima, conf, La::Int)
    t = Int(CUDA.threadIdx().x)
    j = Int(CUDA.blockIdx().x)
    scratch = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    best = -Inf32
    @inbounds for i in t:_CUDA_OPERATOR_THREADS:La
        best = max(best, conf[i, j])
    end
    best = _cuda_loftr_reduce!(scratch, t, best, max)
    t == 1 && (@inbounds maxima[j] = best)
    return nothing
end

function _cuda_loftr_candidate_rows!(mask, chosen, conf, ra, cb, wa::Int, ha::Int, wb::Int, hb::Int,
                                     threshold::Float32, border::Int, La::Int, Lb::Int)
    i = _cuda_operator_index()
    if i <= La
        selected = Int32(0)
        @inbounds begin
            best = ra[i]
            if best > threshold && NeuralFeatures._loftr_interior(i, wa, ha, border)
                for j in 1:Lb
                    if conf[i, j] == best == cb[j] && NeuralFeatures._loftr_interior(j, wb, hb, border)
                        selected = Int32(j)
                        break
                    end
                end
            end
            chosen[i] = selected
            mask[i] = Int32(selected != 0)
        end
    end
    return nothing
end

function _cuda_loftr_scatter_matches!(ia, ib, scores, offsets, chosen, row_max, La::Int)
    i = _cuda_operator_index()
    if i <= La
        @inbounds begin
            j = chosen[i]
            if j != 0
                dst = offsets[i]
                ia[dst], ib[dst], scores[dst] = Int32(i), j, row_max[i]
            end
        end
    end
    return nothing
end

function cuda_loftr_dual_softmax_match!(idx_a::CUDA.CuVector{Int32}, idx_b::CUDA.CuVector{Int32},
                                        scores::CUDA.CuVector{Float32}, conf_buf::CUDA.CuMatrix{Float32},
                                        sim_buf::CUDA.CuMatrix{Float32}, row_max::CUDA.CuVector{Float32},
                                        col_max::CUDA.CuVector{Float32}, cand_mask::CUDA.CuVector{Int32},
                                        cand_offsets::CUDA.CuVector{Int32}, row_best_j::CUDA.CuVector{Int32},
                                        feat_a::CUDA.CuMatrix{Float32}, feat_b::CUDA.CuMatrix{Float32},
                                        wa::Int, ha::Int, wb::Int, hb::Int;
                                        temperature::Float32=0.1f0, threshold::Float32=0.2f0, border_rm::Int=2)::Int
    La, Lb, scale = NeuralFeatures._loftr_coarse_dims(conf_buf, sim_buf, row_max, col_max, feat_a, feat_b,
                                                      wa, ha, wb, hb, temperature, threshold, border_rm)
    (La == 0 || Lb == 0) && return 0
    La <= min(length(cand_mask), length(cand_offsets), length(row_best_j)) ||
        throw(DimensionMismatch("LoFTR CUDA candidate scratch capacity exceeded"))
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(view(sim_buf, 1:La, 1:Lb), transpose(feat_a), feat_b)
    end
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=Lb _cuda_loftr_dual_axis!(conf_buf, sim_buf, row_max, La, Lb, scale, Val(true))
    CUDA.@cuda threads=t blocks=La _cuda_loftr_dual_axis!(conf_buf, sim_buf, row_max, La, Lb, scale, Val(false))
    CUDA.@cuda threads=t blocks=Lb _cuda_loftr_column_max!(col_max, conf_buf, La)
    CUDA.@cuda threads=t blocks=cld(La, t) _cuda_loftr_candidate_rows!(
        cand_mask, row_best_j, conf_buf, row_max, col_max, wa, ha, wb, hb, threshold, border_rm, La, Lb)
    count = _cuda_compaction_offsets!(view(cand_offsets, 1:La), view(cand_mask, 1:La))
    count <= min(length(idx_a), length(idx_b), length(scores)) ||
        throw(DimensionMismatch("LoFTR coarse match output capacity exceeded"))
    if count > 0
        CUDA.@cuda threads=t blocks=cld(La, t) _cuda_loftr_scatter_matches!(
            idx_a, idx_b, scores, cand_offsets, row_best_j, row_max, La)
    end
    return count
end

function _cuda_loftr_unfold_kernel!(out, feat, indices, W::Int, stride::Int, w_c::Int, active::Int)
    i = _cuda_operator_index()
    if i <= active
        C, WW, _ = size(out)
        column, c = divrem(i - 1, C)
        m, ww = divrem(column, WW)
        @inbounds begin
            index = Int(indices[m + 1])
            x, y = NeuralFeatures._loftr_window_pixel(index, ww + 1, w_c, W, stride)
            valid = index > 0 && 1 <= x <= size(feat, 1) && 1 <= y <= size(feat, 2)
            out[i] = valid ? Float32(feat[x, y, c + 1, 1]) : 0.0f0
        end
    end
    return nothing
end

function cuda_loftr_unfold_windows!(out::CUDA.CuArray{Float32,3}, feat::CUDA.CuArray{T,4},
                                    coarse_idx::CUDA.CuVector{Int32}, n_matches::Int, w_c::Int;
                                    W::Int=5, stride::Int=4) where {T<:Union{Float32,Float16}}
    WW = NeuralFeatures._loftr_unfold_dims(out, feat, coarse_idx, n_matches, w_c, W, stride)
    active = size(out, 1) * WW * n_matches
    active == 0 && return out
    t = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=t blocks=cld(active, t) _cuda_loftr_unfold_kernel!(out, feat, coarse_idx, W, stride, w_c, active)
    return out
end

function _cuda_loftr_dsnt_kernel!(out, a, b, C::Int, WW::Int, W::Int, scale::Float32)
    m, t = Int(CUDA.blockIdx().x), Int(CUDA.threadIdx().x)
    threads = Int(CUDA.blockDim().x)
    scratch = CUDA.CuStaticSharedArray(Float32, 32)
    center = WW ÷ 2 + 1
    high = -Inf32
    for ww in t:threads:WW
        high = max(high, NeuralFeatures._loftr_fine_logit(a, b, C, center, ww, m, scale))
    end
    high = _cuda_loftr_reduce!(scratch, t, high, max)
    mass, x, y = 0.0f0, 0.0f0, 0.0f0
    for ww in t:threads:WW
        p = exp(NeuralFeatures._loftr_fine_logit(a, b, C, center, ww, m, scale) - high)
        dx, dy = NeuralFeatures._loftr_dsnt_point(ww, W)
        mass += p
        x += p * dx
        y += p * dy
    end
    mass = _cuda_loftr_reduce!(scratch, t, mass, +)
    x = _cuda_loftr_reduce!(scratch, t, x, +)
    y = _cuda_loftr_reduce!(scratch, t, y, +)
    if t == 1
        @inbounds out[1, m], out[2, m] = x / mass, y / mass
    end
    return nothing
end

function cuda_loftr_dsnt_fine_match!(offsets_b::CUDA.CuMatrix{Float32}, feat_a_win::CUDA.CuArray{Float32,3},
                                     feat_b_win::CUDA.CuArray{Float32,3}, n_matches::Int; W::Int=5)
    C, WW = NeuralFeatures._loftr_fine_dims(offsets_b, feat_a_win, feat_b_win, n_matches, W)
    n_matches == 0 && return offsets_b
    scale = inv(sqrt(Float32(C)))
    CUDA.@cuda threads=32 blocks=n_matches _cuda_loftr_dsnt_kernel!(offsets_b, feat_a_win, feat_b_win, C, WW, W, scale)
    return offsets_b
end
