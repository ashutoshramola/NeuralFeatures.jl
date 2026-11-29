function _cuda_dense_warp_keys!(keys, warp, confidence, threshold::Float32, W_b::Float32, H_b::Float32)
    i = _cuda_operator_index()
    if i <= length(keys)
        y, x = divrem(i - 1, size(confidence, 1))
        @inbounds begin
            c = confidence[x + 1, y + 1]
            valid = NeuralFeatures._dense_warp_eligible(c, warp[1, x + 1, y + 1], warp[2, x + 1, y + 1],
                                                       threshold, W_b, H_b)
            # Eligible confidences are positive, so their IEEE bits sort numerically.
            keys[i] = valid ? (UInt64(reinterpret(UInt32, c)) << 32) | UInt64(~UInt32(i)) : UInt64(0)
        end
    end
    return nothing
end

@inline function _cuda_dense_warp_raster(key::UInt64, W::Int)
    pixel = Int(~UInt32(key & 0x00000000ffffffff))
    return divrem(pixel - 1, W)
end

function _cuda_dense_warp_bins!(best, mask, keys, W::Int, H::Int, bx::Int, by::Int, ::Val{Mark}) where {Mark}
    rank = _cuda_operator_index()
    if rank <= length(keys)
        key = @inbounds keys[rank]
        if key != 0
            y, x = _cuda_dense_warp_raster(key, W)
            bin = NeuralFeatures._dense_warp_bin(x + 1, y + 1, W, H, bx, by)
            if Mark
                @inbounds mask[rank] = Int32(rank == best[bin])
            else
                CUDA.atomic_min!(pointer(best, bin), Int32(rank))
            end
        elseif Mark
            @inbounds mask[rank] = 0
        end
    end
    return nothing
end

function _cuda_dense_warp_select!(mask, offsets, keys, budget::Int)
    rank = _cuda_operator_index()
    if rank <= length(keys)
        @inbounds begin
            winners = Int(offsets[end])
            winner_rank = Int(offsets[rank])
            keep = if mask[rank] != 0
                winner_rank <= budget
            else
                rank - winner_rank <= budget - winners
            end
            mask[rank] = Int32(keys[rank] != 0 && keep)
        end
    end
    return nothing
end

@inline function _cuda_dense_warp_source(i::Int, image::Int, grid::Int)
    scaled = CUDA.mul_rn(Float32(i) - 0.5f0, Float32(image))
    return CUDA.add_rn(0.5f0, CUDA.div_rn(scaled, Float32(grid)))
end

function _cuda_dense_warp_gather!(a, b, scores, warp, conf, keys, mask, offsets, W_a::Int, H_a::Int)
    rank = _cuda_operator_index()
    if rank <= length(keys) && (@inbounds mask[rank] != 0)
        W, H = size(conf)
        @inbounds begin
            y, x = _cuda_dense_warp_raster(keys[rank], W)
            dst = offsets[rank]
            a[1, dst] = _cuda_dense_warp_source(x + 1, W_a, W)
            a[2, dst] = _cuda_dense_warp_source(y + 1, H_a, H)
            b[1, dst] = warp[1, x + 1, y + 1]
            b[2, dst] = warp[2, x + 1, y + 1]
            scores[dst] = conf[x + 1, y + 1]
        end
    end
    return nothing
end

function _dense_matches_cuda(n::Int)
    return NeuralFeatures.CoordinateMatches(CUDA.CuMatrix{Float32}(undef, 2, n),
                                            CUDA.CuMatrix{Float32}(undef, 2, n),
                                            CUDA.CuVector{Float32}(undef, n))
end

_dense_warp_cuda_device(arr::CUDA.CuArray) = CUDA.device(arr)
_dense_warp_cuda_device(arr::CUDA.AnyCuArray) = _dense_warp_cuda_device(parent(arr))

function sample_matches_cuda(w::NeuralFeatures.DenseWarp, n::Int, threshold::Float32)
    w.warp isa CUDA.AnyCuArray && w.confidence isa CUDA.AnyCuArray ||
        throw(ArgumentError("warp and confidence must be on the same CUDA device"))
    device = _dense_warp_cuda_device(w.warp)
    device == _dense_warp_cuda_device(w.confidence) ||
        throw(ArgumentError("warp and confidence must be on the same CUDA device"))
    return CUDA.device!(device) do
        _sample_dense_warp_cuda(w, n, threshold)
    end
end

function _sample_dense_warp_cuda(w::NeuralFeatures.DenseWarp, n::Int, threshold::Float32)
    W, H = size(w.confidence)
    total = W * H
    total == 0 && return _dense_matches_cuda(0)
    H_b, W_b = Float32.(w.size_b)
    t = _CUDA_OPERATOR_THREADS
    blocks = cld(total, t)
    keys = CUDA.CuVector{UInt64}(undef, total)
    CUDA.@cuda threads=t blocks=blocks _cuda_dense_warp_keys!(keys, w.warp, w.confidence, threshold, W_b, H_b)
    CUDA.sort!(keys; rev=true)

    bx, by = min(W, 16), min(H, 16)
    best = CUDA.fill(typemax(Int32), bx * by)
    mask = CUDA.CuVector{Int32}(undef, total)
    offsets = similar(mask)
    CUDA.@cuda threads=t blocks=blocks _cuda_dense_warp_bins!(best, mask, keys, W, H, bx, by, Val(false))
    CUDA.@cuda threads=t blocks=blocks _cuda_dense_warp_bins!(best, mask, keys, W, H, bx, by, Val(true))
    CUDA.cumsum!(offsets, mask)
    CUDA.@cuda threads=t blocks=blocks _cuda_dense_warp_select!(mask, offsets, keys, min(n, total))
    count = _cuda_compaction_offsets!(offsets, mask)
    out = _dense_matches_cuda(count)
    if count > 0
        H_a, W_a = w.size_a
        CUDA.@cuda threads=t blocks=blocks _cuda_dense_warp_gather!(
            out.keypoints_a, out.keypoints_b, out.scores, w.warp, w.confidence, keys, mask, offsets, W_a, H_a)
    end
    return out
end
