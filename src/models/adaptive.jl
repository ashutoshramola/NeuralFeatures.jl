struct PreparedAdaptivePipeline{F<:PreparedModel{<:AbstractImageMatcherSpec},
                                S<:PreparedModel{<:AbstractImageMatcherSpec}}
    fast::F
    fallback::S
end

_adaptive_checkpoint_pair(::Nothing) = (nothing, nothing)

function _adaptive_checkpoint_pair(paths::NamedTuple)
    for key in keys(paths)
        key in (:fast, :fallback) || throw(ArgumentError("unknown AdaptivePipeline checkpoint key :$key"))
    end
    return get(paths, :fast, nothing), get(paths, :fallback, nothing)
end

function _adaptive_checkpoint_pair(paths)
    throw(ArgumentError("AdaptivePipeline checkpoint_path must be nothing or a NamedTuple of :fast and :fallback paths"))
end

function prepare(spec::AdaptivePipeline; context::InferenceContext=InferenceContext(), checkpoint_path=nothing)
    fast_path, fallback_path = _adaptive_checkpoint_pair(checkpoint_path)
    fast = prepare(spec.fast; context, checkpoint_path=fast_path)
    fallback = prepare(spec.fallback; context, checkpoint_path=fallback_path)
    return _prepare_adaptive(spec, fast, fallback)
end

function prepare(fast::PreparedModel{<:AbstractImageMatcherSpec,B,P},
                 fallback::PreparedModel{<:AbstractImageMatcherSpec,B,P};
                 min_inliers::Int=30, min_coverage::Real=0.15f0, geometry::Symbol=:fundamental,
                 ransac_threshold::Real=3.0f0, max_ransac_iters::Int=1000,
                 coverage_grid::Tuple{Int,Int}=(8, 8), dense_samples::Int=5000,
                 dense_threshold::Real=0.0f0) where {B<:AbstractBackend,P<:AbstractPrecision}
    spec = AdaptivePipeline(fast.spec, fallback.spec; min_inliers, min_coverage, geometry,
                            ransac_threshold, max_ransac_iters, coverage_grid, dense_samples, dense_threshold)
    return _prepare_adaptive(spec, fast, fallback)
end

function prepare(fast::PreparedModel{<:AbstractImageMatcherSpec},
                 fallback::PreparedModel{<:AbstractImageMatcherSpec}; kwargs...)
    throw(ArgumentError("AdaptivePipeline stages must use the same backend and precision"))
end

function _prepare_adaptive(spec::AdaptivePipeline, fast, fallback)
    fast.context == fallback.context || throw(ArgumentError("AdaptivePipeline stages must use the same InferenceContext"))
    return PreparedModel(spec, fast.context, PreparedAdaptivePipeline(fast, fallback))
end

struct AdaptivePipelineWorkspace{FW<:AbstractWorkspace,SW<:AbstractWorkspace} <: AbstractWorkspace
    fast::FW
    fallback::SW
    in_use::Threads.Atomic{Bool}
end

function workspace(pipeline::PreparedModel{<:AdaptivePipeline}; height::Int, width::Int, batch::Int=1)
    height > 0 && width > 0 && batch == 1 ||
        throw(ArgumentError("AdaptivePipeline workspace requires positive image sizes and batch == 1"))
    fast = workspace(pipeline.weights.fast; height, width, batch)
    fallback = workspace(pipeline.weights.fallback; height, width, batch)
    return AdaptivePipelineWorkspace(fast, fallback, Threads.Atomic{Bool}(false))
end

_as_coordinate_matches(matches::CoordinateMatches, ::AdaptivePipeline) = matches
_as_coordinate_matches(warp::DenseWarp, spec::AdaptivePipeline) =
    sample_matches(warp; num_samples=spec.dense_samples, threshold=spec.dense_threshold)

@noinline function _adaptive_log(accepted::Bool, result::GeometricVerification)
    @info "AdaptivePipeline selected $(accepted ? :fast : :fallback)" inliers=result.num_inliers coverage=result.coverage
    return nothing
end

function _adaptive_accept(spec::AdaptivePipeline, matches::CoordinateMatches, image_a, image_b)
    result = verify_matches(matches; model=spec.geometry, image_size_a=_image_hw(image_a), image_size_b=_image_hw(image_b),
                            threshold=spec.ransac_threshold, max_iters=spec.max_ransac_iters, grid=spec.coverage_grid)
    accepted = result.num_inliers >= spec.min_inliers && result.coverage >= spec.min_coverage
    DIAGNOSTICS[] === true && _adaptive_log(accepted, result)
    return accepted
end

function _adaptive_match_images(pipeline, image_a, image_b)
    spec = pipeline.spec
    fast = _as_coordinate_matches(match_images(pipeline.weights.fast, image_a, image_b), spec)
    _adaptive_accept(spec, fast, image_a, image_b) && return fast
    return _as_coordinate_matches(match_images(pipeline.weights.fallback, image_a, image_b), spec)
end

function match_images(pipeline::PreparedModel{<:AdaptivePipeline}, image_a::_InferenceImage, image_b::_InferenceImage)
    return _adaptive_match_images(pipeline, image_a, image_b)
end

function _adaptive_match_images!(ws::AdaptivePipelineWorkspace, pipeline, image_a, image_b)
    Threads.atomic_cas!(ws.in_use, false, true) && error("AdaptivePipelineWorkspace is already leased")
    try
        spec = pipeline.spec
        fast = _as_coordinate_matches(match_images!(ws.fast, pipeline.weights.fast, image_a, image_b), spec)
        _adaptive_accept(spec, fast, image_a, image_b) && return fast
        return _as_coordinate_matches(match_images!(ws.fallback, pipeline.weights.fallback, image_a, image_b), spec)
    finally
        ws.in_use[] = false
    end
end

function match_images!(ws::AdaptivePipelineWorkspace, pipeline::PreparedModel{<:AdaptivePipeline},
                       image_a::_InferenceImage, image_b::_InferenceImage)
    return _adaptive_match_images!(ws, pipeline, image_a, image_b)
end
