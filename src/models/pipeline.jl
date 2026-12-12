struct PreparedFeaturePipeline{
    E<:PreparedModel{<:AbstractExtractorSpec},
    M,
}
    extractor::E
    matcher::M
end

function _pipeline_checkpoint_pair(checkpoint_path::Nothing)
    return nothing, nothing
end

function _pipeline_checkpoint_pair(checkpoint_path::AbstractString)
    throw(
        ArgumentError(
            "FeaturePipeline requires separate checkpoint paths as a NamedTuple `(extractor = ..., matcher = ...)` rather than a single string.",
        ),
    )
end

function _pipeline_checkpoint_pair(checkpoint_path::NamedTuple)
    for k in keys(checkpoint_path)
        k === :extractor || k === :matcher || throw(
            ArgumentError("Unknown FeaturePipeline checkpoint key :$k (expected :extractor and/or :matcher)."),
        )
    end
    ext_path = hasproperty(checkpoint_path, :extractor) ? getproperty(checkpoint_path, :extractor) : nothing
    mat_path = hasproperty(checkpoint_path, :matcher) ? getproperty(checkpoint_path, :matcher) : nothing
    return ext_path, mat_path
end

function _prepare_matcher_stage(
    spec::MutualNearestNeighbors,
    ::InferenceContext,
    checkpoint_path,
)
    checkpoint_path === nothing || throw(
        ArgumentError("MutualNearestNeighbors does not accept a checkpoint_path."),
    )
    return spec
end

function _prepare_matcher_stage(
    spec::AbstractFeatureMatcherSpec,
    context::InferenceContext,
    checkpoint_path,
)
    return prepare(spec; context = context, checkpoint_path = checkpoint_path)
end

function prepare(
    spec::FeaturePipeline;
    context::InferenceContext = InferenceContext(),
    checkpoint_path = nothing,
)
    ext_path, mat_path = _pipeline_checkpoint_pair(checkpoint_path)
    prepared_extractor = prepare(spec.extractor; context = context, checkpoint_path = ext_path)
    prepared_matcher = _prepare_matcher_stage(spec.matcher, context, mat_path)
    return prepare(prepared_extractor, prepared_matcher)
end

function prepare(
    extractor::PreparedModel{<:AbstractExtractorSpec,B,P},
    matcher::PreparedModel{<:AbstractFeatureMatcherSpec,B,P},
) where {B<:AbstractBackend,P<:AbstractPrecision}
    spec = FeaturePipeline(extractor.spec, matcher.spec)
    extractor.context == matcher.context || throw(
        ArgumentError("Extractor and matcher must share an identical InferenceContext (got $(extractor.context) vs $(matcher.context))."),
    )
    return PreparedModel{typeof(spec),B,P,PreparedFeaturePipeline{typeof(extractor),typeof(matcher)}}(
        spec,
        extractor.context,
        PreparedFeaturePipeline(extractor, matcher),
    )
end

function prepare(
    extractor::PreparedModel{<:AbstractExtractorSpec,B,P},
    matcher::MutualNearestNeighbors,
) where {B<:AbstractBackend,P<:AbstractPrecision}
    spec = FeaturePipeline(extractor.spec, matcher)
    return PreparedModel{typeof(spec),B,P,PreparedFeaturePipeline{typeof(extractor),typeof(matcher)}}(
        spec,
        extractor.context,
        PreparedFeaturePipeline(extractor, matcher),
    )
end

function prepare(
    extractor::PreparedModel{<:AbstractExtractorSpec},
    matcher::PreparedModel{<:AbstractFeatureMatcherSpec},
)
    throw(
        ArgumentError(
            "Extractor and matcher must use the same backend and precision (got $(extractor.context) vs $(matcher.context)).",
        ),
    )
end

struct FeaturePipelineWorkspace{EW<:AbstractWorkspace, MW} <: AbstractWorkspace
    extractor_ws::EW
    matcher_ws::MW
    in_use::Threads.Atomic{Bool}
end

function workspace(
    pipeline::PreparedModel{<:FeaturePipeline};
    height::Int,
    width::Int,
    batch::Int = 1,
    max_keypoints_a::Int = 4096,
    max_keypoints_b::Int = max_keypoints_a,
)
    ext_ws = workspace(pipeline.weights.extractor; height = height, width = width, batch = batch)
    mat_ws = if pipeline.weights.matcher isa MutualNearestNeighbors
        nothing
    else
        workspace(
            pipeline.weights.matcher;
            max_keypoints_a = max_keypoints_a,
            max_keypoints_b = max_keypoints_b,
            height = height,
            width = width,
            batch = batch,
        )
    end
    return FeaturePipelineWorkspace(ext_ws, mat_ws, Threads.Atomic{Bool}(false))
end

@inline function _with_pipeline_lease(f::F, ws::FeaturePipelineWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("FeaturePipelineWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

function _gather_pipeline_coordinates(
    fa::Features{<:DescriptorFamily,Matrix{Float32}},
    fb::Features{<:DescriptorFamily,Matrix{Float32}},
    m::SparseMatches{Vector{Int32},Vector{Float32}},
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    return _gather_pipeline_coordinates_cpu(fa, fb, m)
end

function _gather_pipeline_coordinates_cpu(
    fa::Features,
    fb::Features,
    m::SparseMatches,
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    Base.require_one_based_indexing(fa.keypoints, fb.keypoints, m.indices_a, m.indices_b, m.scores)
    k = length(m.indices_a)
    pts_a = Matrix{Float32}(undef, 2, k)
    pts_b = Matrix{Float32}(undef, 2, k)
    @inbounds for i in 1:k
        ia = Int(m.indices_a[i])
        ib = Int(m.indices_b[i])
        pts_a[1, i] = fa.keypoints[1, ia]
        pts_a[2, i] = fa.keypoints[2, ia]
        pts_b[1, i] = fb.keypoints[1, ib]
        pts_b[2, i] = fb.keypoints[2, ib]
    end
    scores = m.scores isa Vector{Float32} ? m.scores : collect(Float32, m.scores)
    return CoordinateMatches(pts_a, pts_b, scores)
end

function _gather_pipeline_coordinates(
    fa::Features,
    fb::Features,
    m::SparseMatches,
)
    ext = _cuda_ext()
    if ext !== nothing
        cua = ext.CUDA.AnyCuArray
        has_gpu = (fa.keypoints isa cua) || (fb.keypoints isa cua) ||
                  (m.indices_a isa cua) || (m.indices_b isa cua) || (m.scores isa cua)
        if has_gpu
            (fa.keypoints isa cua && fb.keypoints isa cua &&
             m.indices_a isa cua && m.indices_b isa cua && m.scores isa cua) ||
                throw(ArgumentError("Cannot mix host and CUDA storage when gathering pipeline coordinates"))
            return Base.invokelatest(ext.gather_coordinate_matches_cuda, fa.keypoints, fb.keypoints, m.indices_a, m.indices_b, m.scores)
        end
    end
    return _gather_pipeline_coordinates_cpu(fa, fb, m)
end

function match_images(
    pipeline::PreparedModel{<:FeaturePipeline},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    fa = extract(pipeline.weights.extractor, image_a)
    fb = extract(pipeline.weights.extractor, image_b)
    m = match_features(pipeline.weights.matcher, fa, fb)
    return _gather_pipeline_coordinates(fa, fb, m)
end

function match_images!(
    ws::FeaturePipelineWorkspace,
    pipeline::PreparedModel{<:FeaturePipeline},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    return _with_pipeline_lease(ws) do leased
        fa = extract!(leased.extractor_ws, pipeline.weights.extractor, image_a)
        fb = extract!(leased.extractor_ws, pipeline.weights.extractor, image_b)
        m = leased.matcher_ws === nothing ?
            match_features(pipeline.weights.matcher, fa, fb) :
            match_features!(leased.matcher_ws, pipeline.weights.matcher, fa, fb)
        _gather_pipeline_coordinates(fa, fb, m)
    end
end
