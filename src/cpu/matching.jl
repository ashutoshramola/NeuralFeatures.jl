@inline function _mnn_better(score::Float32, index::Int32, best::Float32, best_index::Int32)
    return score > best || (score == best && (best_index == 0 || index < best_index))
end

@inline function _is_mutual(candidate::Int32, i::Int, argmax_b::AbstractVector{Int32},
                            score::Float32, min_score::Float32)
    return candidate != 0 && (@inbounds argmax_b[candidate]) == i &&
           (min_score <= -1.0f0 || score > min_score)
end

function mnn_tiled!(idx_a::Vector{Int32}, idx_b::Vector{Int32}, scores::Vector{Float32},
                    desc_a::AbstractMatrix{Float32}, desc_b::AbstractMatrix{Float32},
                    scratch::Vector{Float32}; min_score::Float32=-1.0f0,
                    tile_a::Int=256, tile_b::Int=256)
    Base.require_one_based_indexing(desc_a, desc_b)
    isfinite(min_score) || throw(ArgumentError("min_score must be finite, got $min_score"))
    D, M = size(desc_a)
    Db, N = size(desc_b)
    (M == 0 || N == 0) && return 0
    D == Db || throw(DimensionMismatch("descriptor widths differ"))
    max(M, N) <= typemax(Int32) || throw(ArgumentError("too many descriptors for Int32 indices"))
    tile_a > 0 && tile_b > 0 || throw(ArgumentError("match tile sizes must be positive"))

    tile_capacity = Base.checked_mul(tile_a, tile_b)
    a_scores_end = Base.checked_add(tile_capacity, M)
    a_indices_end = Base.checked_add(a_scores_end, M)
    b_scores_end = Base.checked_add(a_indices_end, N)
    needed = Base.checked_add(b_scores_end, N)
    length(scratch) < needed && resize!(scratch, needed)
    max_a = view(scratch, (tile_capacity + 1):a_scores_end)
    argmax_a = reinterpret(Int32, view(scratch, (a_scores_end + 1):a_indices_end))
    max_b = view(scratch, (a_indices_end + 1):b_scores_end)
    argmax_b = reinterpret(Int32, view(scratch, (b_scores_end + 1):needed))
    fill!(max_a, -Inf32)
    fill!(max_b, -Inf32)
    fill!(argmax_a, Int32(0))
    fill!(argmax_b, Int32(0))

    for start_b in 1:tile_b:N, start_a in 1:tile_a:M
        P = min(tile_a, M - start_a + 1)
        Q = min(tile_b, N - start_b + 1)
        a = view(desc_a, :, start_a:(start_a + P - 1))
        b = view(desc_b, :, start_b:(start_b + Q - 1))
        tile = reshape(view(scratch, 1:(P * Q)), P, Q)
        LinearAlgebra.mul!(tile, transpose(a), b)
        @inbounds for q in 1:Q
            j = Int32(start_b + q - 1)
            for p in 1:P
                i = Int32(start_a + p - 1)
                score = tile[p, q]
                if _mnn_better(score, j, max_a[i], argmax_a[i])
                    max_a[i] = score
                    argmax_a[i] = j
                end
                if _mnn_better(score, i, max_b[j], argmax_b[j])
                    max_b[j] = score
                    argmax_b[j] = i
                end
            end
        end
    end

    count = 0
    @inbounds for i in 1:M
        count += _is_mutual(argmax_a[i], i, argmax_b, max_a[i], min_score)
    end
    length(idx_a) < count && resize!(idx_a, count)
    length(idx_b) < count && resize!(idx_b, count)
    length(scores) < count && resize!(scores, count)
    written = 0
    @inbounds for i in 1:M
        j = argmax_a[i]
        score = max_a[i]
        if _is_mutual(j, i, argmax_b, score, min_score)
            written += 1
            idx_a[written] = Int32(i)
            idx_b[written] = j
            scores[written] = score
        end
    end
    return count
end
