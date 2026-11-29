const _AdaptiveCUDAResult = NeuralFeatures.CoordinateMatches{
    CUDA.CuMatrix{Float32,CUDA.CUDACore.default_memory},
    CUDA.CuVector{Float32,CUDA.CUDACore.default_memory},
}

function _adaptive_cuda_result(matches::NeuralFeatures.CoordinateMatches,
                               backend::NeuralFeatures.CUDABackend)::_AdaptiveCUDAResult
    matches isa _AdaptiveCUDAResult && return matches
    return CUDA.device!(backend.device) do
        NeuralFeatures.CoordinateMatches(
            CUDA.CuArray(matches.keypoints_a), CUDA.CuArray(matches.keypoints_b), CUDA.CuArray(matches.scores),
        )
    end
end

function NeuralFeatures.match_images(
    pipeline::NeuralFeatures.PreparedModel{<:NeuralFeatures.AdaptivePipeline,NeuralFeatures.CUDABackend},
    image_a::NeuralFeatures._InferenceImage, image_b::NeuralFeatures._InferenceImage,
)
    result = NeuralFeatures._adaptive_match_images(pipeline, image_a, image_b)::NeuralFeatures.CoordinateMatches
    return _adaptive_cuda_result(result, pipeline.context.backend)
end

function NeuralFeatures.match_images!(
    ws::NeuralFeatures.AdaptivePipelineWorkspace,
    pipeline::NeuralFeatures.PreparedModel{<:NeuralFeatures.AdaptivePipeline,NeuralFeatures.CUDABackend},
    image_a::NeuralFeatures._InferenceImage, image_b::NeuralFeatures._InferenceImage,
)
    result = NeuralFeatures._adaptive_match_images!(ws, pipeline, image_a, image_b)::NeuralFeatures.CoordinateMatches
    return _adaptive_cuda_result(result, pipeline.context.backend)
end
