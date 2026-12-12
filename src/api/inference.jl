"""
    to_host(x)

Materialize device-resident inference results (such as `Features`, `SparseMatches`,
`CoordinateMatches`, or `DenseWarp` on `CUDABackend`) onto CPU memory after synchronizing
pending device work. Dense host results backed by ordinary Julia arrays are
returned unchanged. Views and other wrappers are materialized as arrays.
"""
to_host(x) = x

to_host(f::Features{F,Matrix{Float32},Vector{Float32},Matrix{Float32}}) where {F} = f
to_host(m::SparseMatches{Vector{Int32},Vector{Float32}}) = m
to_host(w::DenseWarp{Array{Float32,3},Matrix{Float32}}) = w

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

to_host(m::CoordinateMatches{Matrix{Float32},Vector{Float32}}) = m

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
    extract!(ws::AbstractWorkspace, extractor::PreparedModel{<:AbstractExtractorSpec}, image) -> Features

Extract features using single-owner scratch workspace `ws`. The four-argument form
copies the result to caller-owned arrays in `out`, which must have the matching
descriptor family, image size, and array shapes.
"""
function extract!(out::Features, ws::AbstractWorkspace, extractor::PreparedModel{<:AbstractExtractorSpec}, image)
    result = extract!(ws, extractor, image)
    out.family === result.family || throw(ArgumentError("feature output has the wrong descriptor family"))
    out.image_size == result.image_size && size(out.keypoints) == size(result.keypoints) &&
        size(out.scores) == size(result.scores) && size(out.descriptors) == size(result.descriptors) ||
        throw(DimensionMismatch("feature output must match the extracted image and feature shapes"))
    copyto!(out.keypoints, result.keypoints)
    copyto!(out.scores, result.scores)
    copyto!(out.descriptors, result.descriptors)
    return out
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
    match_images!(ws::AbstractWorkspace, matcher, image_a, image_b)

Match an image pair using reusable scratch workspace `ws`. For matchers providing
the five-argument form, `out` is a caller-owned result buffer.
"""
function match_images!(out, ws::AbstractWorkspace, matcher, image_a, image_b)
    error("`match_images!` for $(typeof(matcher)) is scheduled for Phase 1+.")
end

const _InferenceImage = Union{AbstractMatrix{<:Real},ImageTensor}

_image_hw(img::AbstractMatrix{<:Real}) = size(img)

function _image_hw(img::ImageTensor)
    layout, data = img.layout, img.data
    if layout === :HW || layout === :HWC
        return size(data, 1), size(data, 2)
    elseif layout === :CHW
        return size(data, 2), size(data, 3)
    elseif layout === :NCHW
        return size(data, 3), size(data, 4)
    end
    return size(data, 2), size(data, 1) # :WHC and :WHCB
end

_image_batch(::AbstractMatrix{<:Real}) = 1
_image_batch(img::ImageTensor) = img.layout === :NCHW ? size(img.data, 1) :
    img.layout === :WHCB ? size(img.data, 4) : 1

"""
    sample_matches(warp::DenseWarp; num_samples::Int = 5000, threshold::Real = 0.0f0) -> CoordinateMatches

Sample up to `num_samples` correspondences from a [`DenseWarp`](@ref).
Keep finite targets within image B's pixel footprint whose confidence is
strictly above the threshold. Prefer the best candidate per occupied bin of
an up-to-16×16 source partition, then fill the remaining slots by confidence.
Return [`CoordinateMatches`](@ref) in descending confidence order, using source
raster order to break ties. Outputs stay on the device of the input warp.
"""
function sample_matches(warp::DenseWarp; num_samples::Int = 5000, threshold::Real = 0.0f0)
    num_samples > 0 || throw(ArgumentError("num_samples must be positive, got $num_samples"))
    isfinite(threshold) && 0 <= threshold <= 1 ||
        throw(ArgumentError("sample threshold must be finite and in [0, 1]"))
    _dense_warp_shape(warp)
    return _sample_dense_warp(warp, num_samples, Float32(threshold))
end

_sample_dense_warp(warp::DenseWarp{<:Array,<:Array}, n::Int, threshold::Float32) =
    _sample_matches_cpu(warp, n, threshold)

function _sample_dense_warp(warp::DenseWarp, n::Int, threshold::Float32)
    ext = _cuda_ext()
    if ext !== nothing && (warp.warp isa ext.CUDA.AnyCuArray || warp.confidence isa ext.CUDA.AnyCuArray)
        return Base.invokelatest(ext.sample_matches_cuda, warp, n, threshold)
    end
    return _sample_matches_cpu(warp, n, threshold)
end
