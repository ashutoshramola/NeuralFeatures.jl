function _cuda_geometry_gather!(out_a, out_b, out_scores, a, b, scores, indices)
    i = _cuda_operator_index()
    if i <= length(indices)
        @inbounds begin
            j = indices[i]
            out_a[1, i], out_a[2, i] = a[1, j], a[2, j]
            out_b[1, i], out_b[2, i] = b[1, j], b[2, j]
            out_scores[i] = scores[j]
        end
    end
    return nothing
end

function NeuralFeatures._gather_geometry_inliers(
    matches::NeuralFeatures.CoordinateMatches{<:CUDA.AnyCuArray{Float32,2},<:CUDA.AnyCuArray{Float32,1}},
    indices::Vector{Int},
)
    device = _dense_warp_cuda_device(matches.keypoints_a)
    device == _dense_warp_cuda_device(matches.keypoints_b) == _dense_warp_cuda_device(matches.scores) ||
        throw(ArgumentError("coordinate matches must reside on the same CUDA device"))
    return CUDA.device!(device) do
        n = length(indices)
        out = _dense_matches_cuda(n)
        if n != 0
            ids = CUDA.CuArray(indices)
            threads = _CUDA_OPERATOR_THREADS
            CUDA.@cuda threads=threads blocks=cld(n, threads) _cuda_geometry_gather!(
                out.keypoints_a, out.keypoints_b, out.scores,
                matches.keypoints_a, matches.keypoints_b, matches.scores, ids,
            )
        end
        return out
    end
end
