function _dense_warp_shape(w::DenseWarp)
    W, H = size(w.confidence)
    size(w.warp) == (2, W, H) || throw(DimensionMismatch("warp and confidence grid sizes differ"))
    min(w.size_a..., w.size_b...) > 0 || throw(ArgumentError("dense warp image sizes must be positive"))
    length(w.confidence) <= typemax(Int32) || throw(ArgumentError("dense warp grid exceeds Int32 index capacity"))
    Base.require_one_based_indexing(w.warp, w.confidence)
    return W, H
end

@inline function _dense_warp_eligible(c::Float32, x::Float32, y::Float32, threshold::Float32,
                                      W_b::Float32, H_b::Float32)
    return isfinite(c) && c > threshold && isfinite(x) && isfinite(y) &&
        0.5f0 <= x <= W_b + 0.5f0 && 0.5f0 <= y <= H_b + 0.5f0
end

@inline function _dense_warp_bin(x::Int, y::Int, W::Int, H::Int, bx::Int, by::Int)
    return 1 + fld((x - 1) * bx, W) + bx * fld((y - 1) * by, H)
end

@inline _dense_warp_source(i::Int, image::Int, grid::Int) =
    0.5f0 + (Float32(i) - 0.5f0) * Float32(image) / Float32(grid)

function _dense_matches_cpu(n::Int)
    return CoordinateMatches(Matrix{Float32}(undef, 2, n), Matrix{Float32}(undef, 2, n), Vector{Float32}(undef, n))
end

function _sample_matches_cpu(w::DenseWarp, n::Int, threshold::Float32)
    W, H = size(w.confidence)
    isempty(w.confidence) && return _dense_matches_cpu(0)
    H_b, W_b = Float32.(w.size_b)
    scores = Vector{Float32}(undef, W * H)
    eligible = 0
    @inbounds for y in 1:H, x in 1:W
        c = w.confidence[x, y]
        valid = _dense_warp_eligible(c, w.warp[1, x, y], w.warp[2, x, y], threshold, W_b, H_b)
        scores[x + (y - 1) * W] = valid ? c : -Inf32
        eligible += valid
    end
    eligible == 0 && return _dense_matches_cpu(0)
    budget = min(n, eligible)
    order = Vector{Int32}(undef, eligible)
    topk_desc!(order, scores, eligible)

    bx, by = min(W, 16), min(H, 16)
    seen = falses(bx * by)
    selected = falses(eligible)
    count = 0
    @inbounds for r in 1:eligible
        y, x = divrem(Int(order[r]) - 1, W)
        bin = _dense_warp_bin(x + 1, y + 1, W, H, bx, by)
        if !seen[bin]
            seen[bin] = selected[r] = true
            count += 1
            count == budget && break
        end
    end
    @inbounds for r in 1:eligible
        count == budget && break
        if !selected[r]
            selected[r] = true
            count += 1
        end
    end

    out = _dense_matches_cpu(budget)
    H_a, W_a = w.size_a
    j = 0
    @inbounds for r in 1:eligible
        if selected[r]
            y, x = divrem(Int(order[r]) - 1, W)
            j += 1
            out.keypoints_a[1, j] = _dense_warp_source(x + 1, W_a, W)
            out.keypoints_a[2, j] = _dense_warp_source(y + 1, H_a, H)
            out.keypoints_b[1, j] = w.warp[1, x + 1, y + 1]
            out.keypoints_b[2, j] = w.warp[2, x + 1, y + 1]
            out.scores[j] = w.confidence[x + 1, y + 1]
        end
    end
    return out
end
