_cuda_empty_selection() = (CUDA.CuVector{Int32}(undef, 0), CUDA.CuVector{Int32}(undef, 0),
                           CUDA.CuVector{Float32}(undef, 0))

function _cuda_compaction_offsets!(offsets::CUDA.DenseCuVector{Int32}, mask::CUDA.DenseCuVector{Int32})
    CUDA.cumsum!(offsets, mask)
    last = length(mask)
    count = Int(only(Array(view(offsets, last:last))))
    return count
end

function _cuda_compaction_offsets(mask::CUDA.CuVector{Int32})
    offsets = CUDA.CuVector{Int32}(undef, length(mask))
    count = _cuda_compaction_offsets!(offsets, mask)
    return offsets, count
end

function _cuda_nms_mask_kernel!(mask, pool, heat, bi::Int, pooled_batch::Int,
                                threshold::Float32, suppress_origin::Bool)
    i = _cuda_operator_index()
    if i <= length(mask)
        W, H = size(heat, 1), size(heat, 2)
        row, col = divrem(i - 1, W)
        y, x = row + 1, col + 1
        best = -Inf32
        @inbounds for iy in max(1, y - 2):min(H, y + 2), ix in max(1, x - 2):min(W, x + 2)
            best = max(best, heat[ix, iy, 1, bi])
        end
        @inbounds begin
            pool[x, y, 1, pooled_batch] = best
            score = heat[x, y, 1, bi]
            mask[i] = Int32(score == best && score > threshold && !(suppress_origin && i == 1))
        end
    end
    return nothing
end

function _cuda_nms_scatter_kernel!(xs, ys, probs, mask, offsets, heat, bi::Int)
    i = _cuda_operator_index()
    if i <= length(mask) && (@inbounds mask[i] != 0)
        row, col = divrem(i - 1, size(heat, 1))
        @inbounds begin
            j = offsets[i]
            xs[j] = Int32(col)
            ys[j] = Int32(row)
            if probs !== nothing
                probs[j] = heat[col + 1, row + 1, 1, bi]
            end
        end
    end
    return nothing
end

function cuda_nms_5x5_ws!(xs_buf::CUDA.CuVector{Int32}, ys_buf::CUDA.CuVector{Int32},
                          probs_buf::Union{Nothing,CUDA.CuVector{Float32}},
                          mask_buf::CUDA.CuVector{Int32}, offsets_buf::CUDA.CuVector{Int32},
                          heatmap::CUDA.CuArray{Float32,4}, pool_buf::CUDA.CuArray{Float32,4},
                          batch_idx::Int; threshold::Float32=0.05f0, suppress_origin::Bool=true)::Int
    W, H, C, B = size(heatmap)
    C == 1 || throw(DimensionMismatch("NMS requires a single heatmap channel"))
    1 <= batch_idx <= B || throw(ArgumentError("NMS batch index is out of bounds"))
    single_batch = size(pool_buf) == (W, H, 1, 1)
    single_batch || size(pool_buf) == size(heatmap) || throw(DimensionMismatch("incorrect NMS pool buffer shape"))
    pool_buf === heatmap && throw(ArgumentError("NMS pooling buffer must be separate from the heatmap"))
    total = W * H
    total == 0 && return 0
    total <= typemax(Int32) || throw(ArgumentError("heatmap has too many pixels for Int32 compaction"))
    length(mask_buf) >= total || throw(DimensionMismatch("NMS mask buffer too small"))
    length(offsets_buf) >= total || throw(DimensionMismatch("NMS offsets buffer too small"))
    length(xs_buf) >= total || throw(DimensionMismatch("NMS xs buffer too small"))
    length(ys_buf) >= total || throw(DimensionMismatch("NMS ys buffer too small"))
    (probs_buf === nothing || length(probs_buf) >= total) || throw(DimensionMismatch("NMS probs buffer too small"))
    pooled_batch = single_batch ? 1 : batch_idx

    mask = view(mask_buf, 1:total)
    offsets = view(offsets_buf, 1:total)
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(total, threads)
    CUDA.@cuda threads=threads blocks=blocks _cuda_nms_mask_kernel!(mask, pool_buf, heatmap, batch_idx, pooled_batch, threshold, suppress_origin)
    count = _cuda_compaction_offsets!(offsets, mask)
    count == 0 && return 0
    xs = view(xs_buf, 1:count)
    ys = view(ys_buf, 1:count)
    probs = probs_buf === nothing ? nothing : view(probs_buf, 1:count)
    CUDA.@cuda threads=threads blocks=blocks _cuda_nms_scatter_kernel!(xs, ys, probs, mask, offsets, heatmap, batch_idx)
    return count
end

function cuda_nms_5x5!(heatmap::CUDA.CuArray{Float32,4}, pool_buf::CUDA.CuArray{Float32,4},
                       batch_idx::Int; threshold::Float32=0.05f0, suppress_origin::Bool=true)
    W, H, C, B = size(heatmap)
    C == 1 || throw(DimensionMismatch("NMS requires a single heatmap channel"))
    1 <= batch_idx <= B || throw(ArgumentError("NMS batch index is out of bounds"))
    single_batch = size(pool_buf) == (W, H, 1, 1)
    single_batch || size(pool_buf) == size(heatmap) || throw(DimensionMismatch("incorrect NMS pool buffer shape"))
    pool_buf === heatmap && throw(ArgumentError("NMS pooling buffer must be separate from the heatmap"))
    total = W * H
    total == 0 && return _cuda_empty_selection()
    total <= typemax(Int32) || throw(ArgumentError("heatmap has too many pixels for Int32 compaction"))
    pooled_batch = single_batch ? 1 : batch_idx

    mask = CUDA.CuVector{Int32}(undef, total)
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(total, threads)
    CUDA.@cuda threads=threads blocks=blocks _cuda_nms_mask_kernel!(mask, pool_buf, heatmap, batch_idx, pooled_batch, threshold, suppress_origin)
    offsets, count = _cuda_compaction_offsets(mask)
    count == 0 && return _cuda_empty_selection()
    xs = CUDA.CuVector{Int32}(undef, count)
    ys = CUDA.CuVector{Int32}(undef, count)
    probs = CUDA.CuVector{Float32}(undef, count)
    CUDA.@cuda threads=threads blocks=blocks _cuda_nms_scatter_kernel!(xs, ys, probs, mask, offsets, heatmap, batch_idx)
    return xs, ys, probs
end

@inline function _cuda_ordered_score(score::Float32)
    isnan(score) && return typemax(UInt32)
    # Match CPU equality for signed zeros before mapping IEEE bits to unsigned order.
    bits = score == 0.0f0 ? UInt32(0) : reinterpret(UInt32, score)
    return bits & 0x80000000 != 0 ? ~bits : bits ⊻ 0x80000000
end

function _cuda_topk_keys_kernel!(keys, scores)
    i = _cuda_operator_index()
    if i <= length(keys)
        @inbounds high = UInt64(_cuda_ordered_score(scores[i]))
        @inbounds keys[i] = (high << 32) | UInt64(~UInt32(i))
    end
    return nothing
end

function _cuda_topk_indices_kernel!(indices, keys)
    i = _cuda_operator_index()
    if i <= length(indices)
        @inbounds indices[i] = Int32(~UInt32(keys[i] & 0x00000000ffffffff))
    end
    return nothing
end

function cuda_topk_desc!(order_buf::CUDA.CuVector{Int32}, keys_buf::CUDA.CuVector{UInt64},
                         scores::CUDA.DenseCuVector{Float32}, k::Int; n::Int = length(scores))::Int
    k >= 0 || throw(ArgumentError("top-k count must be nonnegative"))
    0 <= n <= length(scores) || throw(ArgumentError("top-k input length out of bounds"))
    m = min(k, n)
    m == 0 && return 0
    n <= typemax(Int32) || throw(ArgumentError("too many scores for Int32 indices"))
    length(keys_buf) >= n || throw(DimensionMismatch("top-k keys buffer too small"))
    length(order_buf) >= m || throw(DimensionMismatch("top-k order buffer too small"))
    keys = view(keys_buf, 1:n)
    scores_n = view(scores, 1:n)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(n, threads) _cuda_topk_keys_kernel!(keys, scores_n)
    CUDA.sort!(keys; rev=true)
    indices = view(order_buf, 1:m)
    CUDA.@cuda threads=threads blocks=cld(m, threads) _cuda_topk_indices_kernel!(indices, keys)
    return m
end

function _cuda_count_positive_ordered_kernel!(out, scores, order, n_top::Int)
    thread = Int(CUDA.threadIdx().x)
    local_count = Int32(0)
    @inbounds for i in thread:_CUDA_OPERATOR_THREADS:n_top
        if scores[Int(order[i])] > 0.0f0
            local_count += Int32(1)
        end
    end
    shared = CUDA.CuStaticSharedArray(Int32, _CUDA_OPERATOR_THREADS)
    @inbounds shared[thread] = local_count
    CUDA.sync_threads()
    step = _CUDA_OPERATOR_THREADS ÷ 2
    while step > 0
        if thread <= step
            @inbounds shared[thread] += shared[thread + step]
        end
        CUDA.sync_threads()
        step ÷= 2
    end
    if thread == 1
        @inbounds out[1] = shared[1]
    end
    return nothing
end

function cuda_count_positive_ordered(cnt_buf::CUDA.CuVector{Int32},
                                     scores::CUDA.DenseCuVector{Float32},
                                     order::CUDA.DenseCuVector{Int32},
                                     n_top::Int)::Int
    n_top == 0 && return 0
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=1 _cuda_count_positive_ordered_kernel!(cnt_buf, scores, order, n_top)
    return Int(only(Array(cnt_buf)))
end

function cuda_topk_desc(scores::CUDA.DenseCuVector{Float32}, k::Int)
    k >= 0 || throw(ArgumentError("top-k count must be nonnegative"))
    n = length(scores)
    m = min(k, n)
    m == 0 && return CUDA.CuVector{Int32}(undef, 0)
    n <= typemax(Int32) || throw(ArgumentError("too many scores for Int32 indices"))
    keys = CUDA.CuVector{UInt64}(undef, n)
    indices = CUDA.CuVector{Int32}(undef, m)
    cuda_topk_desc!(indices, keys, scores, k; n)
    return indices
end

@inline function _cuda_mnn_better(score::Float32, i::Int32, best::Float32, best_index::Int32)
    return i != 0 && (score > best || (score == best && (best_index == 0 || i < best_index)))
end

function _cuda_mnn_rows_kernel!(max_a, argmax_a, stripe, first_b::Int)
    i = _cuda_operator_index()
    if i <= length(max_a)
        @inbounds best, best_index = max_a[i], argmax_a[i]
        @inbounds for q in axes(stripe, 2)
            score = stripe[i, q]
            j = Int32(first_b + q - 1)
            if _cuda_mnn_better(score, j, best, best_index)
                best, best_index = score, j
            end
        end
        @inbounds max_a[i], argmax_a[i] = best, best_index
    end
    return nothing
end

function _cuda_mnn_columns_kernel!(max_b, argmax_b, stripe, first_b::Int)
    thread = Int(CUDA.threadIdx().x)
    q = Int(CUDA.blockIdx().x)
    best, best_index = -Inf32, Int32(0)
    @inbounds for i in thread:_CUDA_OPERATOR_THREADS:size(stripe, 1)
        score = stripe[i, q]
        if _cuda_mnn_better(score, Int32(i), best, best_index)
            best, best_index = score, Int32(i)
        end
    end

    shared_scores = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    shared_indices = CUDA.CuStaticSharedArray(Int32, _CUDA_OPERATOR_THREADS)
    @inbounds shared_scores[thread], shared_indices[thread] = best, best_index
    CUDA.sync_threads()
    step = _CUDA_OPERATOR_THREADS ÷ 2
    while step > 0
        if thread <= step
            @inbounds begin
                score = shared_scores[thread + step]
                index = shared_indices[thread + step]
                if _cuda_mnn_better(score, index, shared_scores[thread], shared_indices[thread])
                    shared_scores[thread], shared_indices[thread] = score, index
                end
            end
        end
        CUDA.sync_threads()
        step ÷= 2
    end
    if thread == 1
        j = first_b + q - 1
        @inbounds max_b[j], argmax_b[j] = shared_scores[1], shared_indices[1]
    end
    return nothing
end

function _cuda_mnn_mask_kernel!(mask, max_a, argmax_a, argmax_b, min_score::Float32)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds begin
            j = argmax_a[i]
            mutual = j != 0 && argmax_b[j] == i
            mask[i] = Int32(mutual && (min_score <= -1.0f0 || max_a[i] > min_score))
        end
    end
    return nothing
end

function _cuda_mnn_scatter_kernel!(idx_a, idx_b, scores, mask, offsets, max_a, argmax_a)
    i = _cuda_operator_index()
    if i <= length(mask) && (@inbounds mask[i] != 0)
        @inbounds begin
            j = offsets[i]
            idx_a[j] = Int32(i)
            idx_b[j] = argmax_a[i]
            scores[j] = max_a[i]
        end
    end
    return nothing
end

function cuda_mnn_striped(desc_a::CUDA.DenseCuMatrix{Float32}, desc_b::CUDA.DenseCuMatrix{Float32};
                          min_score::Float32=-1.0f0, stripe_b::Int=256)
    D, M = size(desc_a)
    Db, N = size(desc_b)
    (M == 0 || N == 0) && return _cuda_empty_selection()
    D == Db || throw(DimensionMismatch("descriptor widths differ"))
    max(M, N) <= typemax(Int32) || throw(ArgumentError("too many descriptors for Int32 indices"))
    stripe_b > 0 || throw(ArgumentError("match stripe width must be positive"))
    isfinite(min_score) || throw(ArgumentError("min_score must be finite, got $min_score"))

    stripe_width = min(stripe_b, N)
    stripe = CUDA.CuMatrix{Float32}(undef, M, stripe_width)
    max_a = CUDA.fill(-Inf32, M)
    argmax_a = CUDA.zeros(Int32, M)
    max_b = CUDA.CuVector{Float32}(undef, N)
    argmax_b = CUDA.CuVector{Int32}(undef, N)
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(M, threads)
    a_t = transpose(desc_a)
    _cuda_with_blas_math(true) do
        for j0 in 1:stripe_width:N
            j1 = min(j0 + stripe_width - 1, N)
            cols = j1 - j0 + 1
            values = view(stripe, :, 1:cols)
            if D == 0
                fill!(values, 0.0f0)
            else
                LinearAlgebra.mul!(values, a_t, view(desc_b, :, j0:j1))
            end
            CUDA.@cuda threads=threads blocks=blocks _cuda_mnn_rows_kernel!(max_a, argmax_a, values, j0)
            CUDA.@cuda threads=threads blocks=cols _cuda_mnn_columns_kernel!(max_b, argmax_b, values, j0)
        end
    end

    mask = CUDA.CuVector{Int32}(undef, M)
    CUDA.@cuda threads=threads blocks=blocks _cuda_mnn_mask_kernel!(mask, max_a, argmax_a, argmax_b, min_score)
    offsets, count = _cuda_compaction_offsets(mask)
    count == 0 && return _cuda_empty_selection()
    idx_a = CUDA.CuVector{Int32}(undef, count)
    idx_b = CUDA.CuVector{Int32}(undef, count)
    scores = CUDA.CuVector{Float32}(undef, count)
    CUDA.@cuda threads=threads blocks=blocks _cuda_mnn_scatter_kernel!(idx_a, idx_b, scores, mask, offsets, max_a, argmax_a)
    return idx_a, idx_b, scores
end

function _cuda_gather_coords_kernel!(pts_a, pts_b, kpts_a, kpts_b, idx_a, idx_b, n::Int)
    i = _cuda_operator_index()
    if i <= n
        @inbounds ia = Int(idx_a[i])
        @inbounds ib = Int(idx_b[i])
        @inbounds pts_a[1, i] = kpts_a[1, ia]
        @inbounds pts_a[2, i] = kpts_a[2, ia]
        @inbounds pts_b[1, i] = kpts_b[1, ib]
        @inbounds pts_b[2, i] = kpts_b[2, ib]
    end
    return nothing
end

function gather_coordinate_matches_cuda(
    kpts_a::CUDA.AnyCuMatrix{Float32},
    kpts_b::CUDA.AnyCuMatrix{Float32},
    idx_a::CUDA.AnyCuVector{Int32},
    idx_b::CUDA.AnyCuVector{Int32},
    scores::CUDA.AnyCuVector{Float32},
)
    Base.require_one_based_indexing(kpts_a, kpts_b, idx_a, idx_b, scores)
    dev = _cuda_array_device(kpts_a)
    _cuda_array_device(kpts_b) == dev && _cuda_array_device(idx_a) == dev &&
        _cuda_array_device(idx_b) == dev && _cuda_array_device(scores) == dev ||
        throw(ArgumentError("Cannot mix CUDA arrays from different devices when gathering pipeline coordinates"))
    return CUDA.device!(dev) do
        k = length(idx_a)
        scores_dev = scores isa CUDA.CuVector{Float32} ? scores : CUDA.CuVector{Float32}(scores)
        if k == 0
            return NeuralFeatures.CoordinateMatches(
                CUDA.CuMatrix{Float32}(undef, 2, 0),
                CUDA.CuMatrix{Float32}(undef, 2, 0),
                scores_dev,
            )
        end
        ka = kpts_a isa CUDA.DenseCuMatrix{Float32} ? kpts_a : CUDA.CuMatrix{Float32}(kpts_a)
        kb = kpts_b isa CUDA.DenseCuMatrix{Float32} ? kpts_b : CUDA.CuMatrix{Float32}(kpts_b)
        ia = idx_a isa CUDA.DenseCuVector{Int32} ? idx_a : CUDA.CuVector{Int32}(idx_a)
        ib = idx_b isa CUDA.DenseCuVector{Int32} ? idx_b : CUDA.CuVector{Int32}(idx_b)
        pts_a = CUDA.CuMatrix{Float32}(undef, 2, k)
        pts_b = CUDA.CuMatrix{Float32}(undef, 2, k)
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads=threads blocks=cld(k, threads) _cuda_gather_coords_kernel!(
            pts_a, pts_b, ka, kb, ia, ib, k
        )
        return NeuralFeatures.CoordinateMatches(pts_a, pts_b, scores_dev)
    end
end
