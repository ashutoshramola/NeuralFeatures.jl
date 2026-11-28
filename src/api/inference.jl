"""
    to_host(x)

Materialize device-resident inference results (such as `Features`, `SparseMatches`,
`CoordinateMatches`, or `DenseWarp` on `CUDABackend`) onto CPU memory after synchronizing
pending device work. Acts as a zero-copy identity on host-resident results.
"""
to_host(x) = x

function to_host(f::Features)
    return Features(
        f.family,
        Array(f.keypoints),
        Array(f.scores),
        Array(f.descriptors),
        f.image_size,
    )
end

function to_host(m::SparseMatches)
    return SparseMatches(Array(m.indices_a), Array(m.indices_b), Array(m.scores))
end

function to_host(m::CoordinateMatches)
    return CoordinateMatches(Array(m.keypoints_a), Array(m.keypoints_b), Array(m.scores))
end

function to_host(w::DenseWarp)
    return DenseWarp(Array(w.warp), Array(w.confidence), w.size_a, w.size_b)
end

"""
    prepare(spec::AbstractModelSpec; context::InferenceContext = InferenceContext(), checkpoint_path = nothing)

Resolve and validate checkpoint weights, pack parameters for the target backend and precision,
and return an immutable [`PreparedModel`](@ref).
"""
function prepare(
    spec::AbstractModelSpec;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    error("`prepare` for $(typeof(spec)) is scheduled for Phase 1+ (checkpoint_path=$(repr(checkpoint_path)), backend=$(typeof(context.backend))).")
end

"""
    workspace(model::PreparedModel; height::Int, width::Int, batch::Int = 1)

Allocate a reusable [`AbstractWorkspace`](@ref) sized for `model` and the requested image shape.
"""
function workspace(model::PreparedModel; height::Int, width::Int, batch::Int = 1)
    height > 0 && width > 0 && batch > 0 || throw(ArgumentError("height, width, and batch must be positive"))
    error("`workspace` for $(typeof(model.spec)) is scheduled for Phase 1+.")
end

"""
    extract(extractor::PreparedModel{<:AbstractExtractorSpec}, image) -> Features

Extract sparse keypoints and descriptors from `image` (a grayscale matrix, [`ImageTensor`](@ref),
or supported `ImageCore` image when `ImageCore` is loaded).
"""
function extract(extractor::PreparedModel{<:AbstractExtractorSpec}, image)
    error("`extract` for $(typeof(extractor.spec)) is scheduled for Phase 1+.")
end

"""
    extract!(out::Features, ws::AbstractWorkspace, extractor::PreparedModel{<:AbstractExtractorSpec}, image) -> Features

In-place sparse feature extraction using caller-owned `out` and single-owner scratch workspace `ws`.
"""
function extract!(out::Features, ws::AbstractWorkspace, extractor::PreparedModel{<:AbstractExtractorSpec}, image)
    error("`extract!` for $(typeof(extractor.spec)) is scheduled for Phase 1+.")
end

"""
    match_features(matcher, features_a::Features, features_b::Features) -> SparseMatches

Match two extracted [`Features`](@ref) sets using a prepared matcher or [`MutualNearestNeighbors`](@ref).
"""
function match_features(matcher, features_a::Features, features_b::Features)
    error("`match_features` for $(typeof(matcher)) is scheduled for Phase 1+.")
end

"""
    match_features!(out::SparseMatches, ws::AbstractWorkspace, matcher, features_a::Features, features_b::Features) -> SparseMatches

In-place feature matching using caller-owned output `out` and scratch workspace `ws`.
"""
function match_features!(out::SparseMatches, ws::AbstractWorkspace, matcher, features_a::Features, features_b::Features)
    error("`match_features!` for $(typeof(matcher)) is scheduled for Phase 1+.")
end

"""
    match_images(matcher, image_a, image_b)

Match an image pair directly using a prepared [`FeaturePipeline`](@ref), [`AbstractImageMatcherSpec`](@ref),
or [`AdaptivePipeline`](@ref).
"""
function match_images(matcher, image_a, image_b)
    error("`match_images` for $(typeof(matcher)) is scheduled for Phase 1+.")
end

"""
    match_images!(out, ws::AbstractWorkspace, matcher, image_a, image_b)

In-place image-pair matching using caller-owned output `out` and scratch workspace `ws`.
"""
function match_images!(out, ws::AbstractWorkspace, matcher, image_a, image_b)
    error("`match_images!` for $(typeof(matcher)) is scheduled for Phase 1+.")
end

"""
    sample_matches(warp::DenseWarp; num_samples::Int = 5000, threshold::Real = 0.0f0) -> CoordinateMatches

Sample discrete [`CoordinateMatches`](@ref) from a [`DenseWarp`](@ref) field.
"""
function sample_matches(warp::DenseWarp; num_samples::Int = 5000, threshold::Real = 0.0f0)
    num_samples > 0 || throw(ArgumentError("num_samples must be positive, got $num_samples"))
    error("`sample_matches` is scheduled for Phase 3+.")
end
