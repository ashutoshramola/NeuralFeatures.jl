function nms_5x5!(xs::Vector{Int32}, ys::Vector{Int32}, probs::Vector{Float32},
                   heatmap::Array{Float32,4}, batch_idx::Int, pool_buf::Array{Float32,4};
                   threshold::Float32=0.05f0, suppress_origin::Bool=true)
    W, H, C, B = size(heatmap)
    C == 1 || throw(DimensionMismatch("NMS requires a single heatmap channel"))
    0 < W <= typemax(Int32) && 0 < H <= typemax(Int32) || throw(ArgumentError("invalid NMS spatial sizes"))
    1 <= batch_idx <= B || throw(ArgumentError("NMS batch index is out of bounds"))
    single_batch = size(pool_buf) == (W, H, 1, 1)
    single_batch || size(pool_buf) == size(heatmap) || throw(DimensionMismatch("incorrect NMS pool buffer shape"))
    pool_buf === heatmap && throw(ArgumentError("NMS pooling buffer must be separate from the heatmap"))
    pooled_batch = single_batch ? 1 : batch_idx
    _maxpool2d_batch!(pool_buf, heatmap, pooled_batch, batch_idx, (5, 5), (1, 1), (2, 2))

    count = 0
    capacity = min(length(xs), length(ys), length(probs))
    @inbounds for oy in 1:H
        first_x = suppress_origin && oy == 1 ? 2 : 1
        for ox in first_x:W
            v = heatmap[ox, oy, 1, batch_idx]
            if v > threshold && v == pool_buf[ox, oy, 1, pooled_batch]
                count += 1
                if count > capacity
                    length(xs) < count && resize!(xs, count)
                    length(ys) < count && resize!(ys, count)
                    length(probs) < count && resize!(probs, count)
                    capacity = min(length(xs), length(ys), length(probs))
                end
                xs[count] = Int32(ox - 1)
                ys[count] = Int32(oy - 1)
                probs[count] = v
            end
        end
    end
    return count
end

@inline function _topk_better(scores::AbstractVector{Float32}, i::Int32, j::Int32)
    a, b = @inbounds scores[i], scores[j]
    return a == b || (isnan(a) && isnan(b)) ? i < j : isless(b, a)
end

# A worst-first heap keeps the replacement candidate at its root.
function _topk_sift!(idx::Vector{Int32}, scores::AbstractVector{Float32}, root::Int, last::Int)
    @inbounds while root <= last ÷ 2
        child = 2 * root
        if child < last && _topk_better(scores, idx[child], idx[child + 1])
            child += 1
        end
        _topk_better(scores, idx[root], idx[child]) || break
        idx[root], idx[child] = idx[child], idx[root]
        root = child
    end
    return nothing
end

function topk_desc!(out_idx::Vector{Int32}, scores::AbstractVector{Float32}, k::Int;
                    n::Int=length(scores))
    Base.require_one_based_indexing(scores)
    0 <= n <= min(length(scores), typemax(Int32)) || throw(ArgumentError("invalid top-k input length"))
    k >= 0 || throw(ArgumentError("top-k count must be nonnegative"))
    m = min(k, n)
    m == 0 && return 0
    length(out_idx) < m && resize!(out_idx, m)
    @inbounds for i in 1:m
        out_idx[i] = Int32(i)
    end
    for i in (m ÷ 2):-1:1
        _topk_sift!(out_idx, scores, i, m)
    end
    @inbounds for i in (m + 1):n
        candidate = Int32(i)
        if _topk_better(scores, candidate, out_idx[1])
            out_idx[1] = candidate
            _topk_sift!(out_idx, scores, 1, m)
        end
    end
    @inbounds for i in m:-1:2
        out_idx[1], out_idx[i] = out_idx[i], out_idx[1]
        _topk_sift!(out_idx, scores, 1, i - 1)
    end
    return m
end
