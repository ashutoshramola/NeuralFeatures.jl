"""
    DescriptorFamily

Abstract trait supertype identifying incompatible descriptor spaces across extractors and matchers.
"""
abstract type DescriptorFamily end

"""
    XFeatDescriptor <: DescriptorFamily

64-dimensional L2-normalized or raw XFeat descriptor family.
"""
struct XFeatDescriptor <: DescriptorFamily end

"""
    ALIKEDDescriptor <: DescriptorFamily

128-dimensional ALIKED-N16 descriptor family.
"""
struct ALIKEDDescriptor <: DescriptorFamily end

"""
    SuperPointDescriptor <: DescriptorFamily

256-dimensional SuperPoint descriptor family.
"""
struct SuperPointDescriptor <: DescriptorFamily end

"""
    AbstractModelSpec

Abstract supertype for declarative model specifications passed to [`prepare`](@ref).
"""
abstract type AbstractModelSpec end

"""
    AbstractExtractorSpec <: AbstractModelSpec

Abstract supertype for local feature extractor specifications.
"""
abstract type AbstractExtractorSpec <: AbstractModelSpec end

"""
    AbstractFeatureMatcherSpec <: AbstractModelSpec

Abstract supertype for sparse feature-to-feature matcher specifications.
"""
abstract type AbstractFeatureMatcherSpec <: AbstractModelSpec end

"""
    AbstractImageMatcherSpec <: AbstractModelSpec

Abstract supertype for end-to-end image-pair matcher specifications.
"""
abstract type AbstractImageMatcherSpec <: AbstractModelSpec end

"""
    XFeat(; top_k::Int = 4096, detection_threshold::Float32 = 0.05f0)

Specification for XFeat sparse keypoint extraction and matching.
"""
struct XFeat <: AbstractExtractorSpec
    top_k::Int
    detection_threshold::Float32
    function XFeat(; top_k::Int = 4096, detection_threshold::Real = 0.05f0)
        top_k > 0 || throw(ArgumentError("top_k must be positive, got $top_k"))
        thresh = Float32(detection_threshold)
        isfinite(thresh) && thresh >= 0.0f0 || throw(ArgumentError("detection_threshold must be finite and >= 0, got $thresh"))
        return new(top_k, thresh)
    end
end

"""
    XFeatStar(; top_k::Int = 4096, multiscale::Bool = true, confidence_threshold::Float32 = 0.25f0)

Specification for XFeat\\* semi-dense matching with dual-scale extraction and MLP offset refinement.
"""
struct XFeatStar <: AbstractImageMatcherSpec
    top_k::Int
    multiscale::Bool
    confidence_threshold::Float32
    function XFeatStar(; top_k::Int = 4096, multiscale::Bool = true, confidence_threshold::Real = 0.25f0)
        top_k > 0 || throw(ArgumentError("top_k must be positive, got $top_k"))
        conf = Float32(confidence_threshold)
        0.0f0 <= conf <= 1.0f0 || throw(ArgumentError("confidence_threshold must be in [0, 1], got $conf"))
        return new(top_k, multiscale, conf)
    end
end

"""
    ALIKED(; variant::Symbol = :n16, max_keypoints::Int = 4096, detection_threshold::Float32 = 0.2f0)

Specification for ALIKED sparse keypoint extraction (default variant `:n16`, 128-D descriptors).
Returned keypoints, scores and descriptors are always finite. Candidates affected by non-finite
input are dropped, so fewer than `max_keypoints` features may be returned.
"""
struct ALIKED <: AbstractExtractorSpec
    variant::Symbol
    max_keypoints::Int
    detection_threshold::Float32
    function ALIKED(; variant::Symbol = :n16, max_keypoints::Int = 4096, detection_threshold::Real = 0.2f0)
        variant in (:t16, :n16, :n16rot, :n32) || throw(ArgumentError("Unsupported ALIKED variant: $variant"))
        max_keypoints > 0 || throw(ArgumentError("max_keypoints must be positive, got $max_keypoints"))
        thresh = Float32(detection_threshold)
        isfinite(thresh) || throw(ArgumentError("detection_threshold must be finite, got $thresh"))
        return new(variant, max_keypoints, thresh)
    end
end

"""
    SuperPoint(; max_keypoints::Int = 2048, keypoint_threshold::Float32 = 0.005f0, nms_radius::Int = 4)

Specification for SuperPoint sparse keypoint extraction (256-D descriptors).
"""
struct SuperPoint <: AbstractExtractorSpec
    max_keypoints::Int
    keypoint_threshold::Float32
    nms_radius::Int
    function SuperPoint(; max_keypoints::Int = 2048, keypoint_threshold::Real = 0.005f0, nms_radius::Int = 4)
        max_keypoints > 0 || throw(ArgumentError("max_keypoints must be positive, got $max_keypoints"))
        thresh = Float32(keypoint_threshold)
        isfinite(thresh) && thresh >= 0.0f0 || throw(ArgumentError("keypoint_threshold must be finite and >= 0, got $thresh"))
        nms_radius >= 0 || throw(ArgumentError("nms_radius must be >= 0, got $nms_radius"))
        return new(max_keypoints, thresh, nms_radius)
    end
end

"""
    LightGlue(features::Symbol = :aliked; depth_confidence::Float32 = 0.95f0, width_confidence::Float32 = 0.99f0, filter_threshold::Float32 = 0.1f0)

Specification for LightGlue attention-based sparse matcher with 2D RoPE, early exit, and point pruning.
"""
struct LightGlue <: AbstractFeatureMatcherSpec
    features::Symbol
    depth_confidence::Float32
    width_confidence::Float32
    filter_threshold::Float32
    function LightGlue(
        features::Symbol = :aliked;
        depth_confidence::Real = 0.95f0,
        width_confidence::Real = 0.99f0,
        filter_threshold::Real = 0.1f0,
    )
        features in (:aliked, :superpoint) || throw(ArgumentError("Unsupported LightGlue feature family: $features"))
        dc = Float32(depth_confidence)
        wc = Float32(width_confidence)
        ft = Float32(filter_threshold)
        isfinite(dc) && isfinite(wc) && isfinite(ft) ||
            throw(ArgumentError("LightGlue thresholds must be finite, got ($dc, $wc, $ft)"))
        return new(features, dc, wc, ft)
    end
end

"""
    MutualNearestNeighbors(; min_score::Float32 = -1.0f0)

Specification for exact mutual nearest neighbor descriptor matching.

`min_score` must be finite in `[-1, 1]`; `-1.0f0` disables score filtering, and
values in `(-1, 1]` keep mutual matches with cosine similarity `> min_score`.
"""
struct MutualNearestNeighbors <: AbstractFeatureMatcherSpec
    min_score::Float32
    function MutualNearestNeighbors(; min_score::Real = -1.0f0)
        ms = Float32(min_score)
        isfinite(ms) && -1.0f0 <= ms <= 1.0f0 ||
            throw(ArgumentError("min_score must be finite and in [-1, 1], got $ms"))
        return new(ms)
    end
end

"""
    LoFTR(; variant::Symbol = :outdoor, match_threshold::Float32 = 0.2f0)

Specification for detector-free LoFTR coarse-to-fine Transformer matching.
"""
struct LoFTR <: AbstractImageMatcherSpec
    variant::Symbol
    match_threshold::Float32
    function LoFTR(; variant::Symbol = :outdoor, match_threshold::Real = 0.2f0)
        variant in (:outdoor, :indoor) || throw(ArgumentError("Unsupported LoFTR variant: $variant"))
        thresh = Float32(match_threshold)
        isfinite(thresh) && 0.0f0 <= thresh <= 1.0f0 ||
            throw(ArgumentError("match_threshold must be finite and in [0, 1], got $thresh"))
        return new(variant, thresh)
    end
end

"""
    EfficientLoFTR(; variant::Symbol = :outdoor, match_threshold::Float32 = 0.2f0)

Specification for EfficientLoFTR detector-free matching with aggregated attention.
"""
struct EfficientLoFTR <: AbstractImageMatcherSpec
    variant::Symbol
    match_threshold::Float32
    function EfficientLoFTR(; variant::Symbol = :outdoor, match_threshold::Real = 0.2f0)
        variant in (:outdoor, :indoor) || throw(ArgumentError("Unsupported EfficientLoFTR variant: $variant"))
        thresh = Float32(match_threshold)
        isfinite(thresh) && 0.0f0 <= thresh <= 1.0f0 ||
            throw(ArgumentError("match_threshold must be finite and in [0, 1], got $thresh"))
        return new(variant, thresh)
    end
end

"""
    TinyRoMa(; variant::Symbol = :outdoor, exact_softmax::Bool = false)

Specification for Tiny RoMa dense matching using the lightweight XFeat backbone.
Set `exact_softmax=true` to use every target location in the coarse coordinate expectation.
"""
struct TinyRoMa <: AbstractImageMatcherSpec
    variant::Symbol
    exact_softmax::Bool
    function TinyRoMa(; variant::Symbol = :outdoor, exact_softmax::Bool = false)
        variant in (:outdoor,) || throw(ArgumentError("Unsupported TinyRoMa variant: $variant"))
        return new(variant, exact_softmax)
    end
end

"""
    RoMa(; variant::Symbol = :outdoor, coarse_size::Tuple{Int,Int} = (560, 560), upsample_size::Tuple{Int,Int} = (864, 864), upsample::Bool = true)

Specification for Full RoMa dense matching (DINOv2 ViT-L/14 + VGG19-BN + GP matcher + ConvRefiners).
`coarse_size` and `upsample_size` are `(height, width)` tuples (`coarse_size` divisible by 14).
"""
struct RoMa <: AbstractImageMatcherSpec
    variant::Symbol
    coarse_size::Tuple{Int,Int}
    upsample_size::Tuple{Int,Int}
    upsample::Bool
    function RoMa(;
        variant::Symbol = :outdoor,
        coarse_size::Tuple{Int,Int} = (560, 560),
        upsample_size::Tuple{Int,Int} = (864, 864),
        upsample::Bool = true,
    )
        variant in (:outdoor, :indoor) || throw(ArgumentError("Unsupported RoMa variant: $variant"))
        (coarse_size[1] >= 14 && coarse_size[2] >= 14 && coarse_size[1] % 14 == 0 && coarse_size[2] % 14 == 0) ||
            throw(ArgumentError("RoMa coarse_size must be positive and divisible by 14, got $coarse_size"))
        (upsample_size[1] >= 8 && upsample_size[2] >= 8) ||
            throw(ArgumentError("RoMa upsample_size must be at least (8, 8), got $upsample_size"))
        return new(variant, coarse_size, upsample_size, upsample)
    end
end

descriptor_family(::XFeat) = XFeatDescriptor()
descriptor_family(spec::ALIKED) = ALIKEDDescriptor()
descriptor_family(::SuperPoint) = SuperPointDescriptor()
function descriptor_family(spec::LightGlue)
    return spec.features === :aliked ? ALIKEDDescriptor() : SuperPointDescriptor()
end

descriptor_dim(::XFeat) = 64
function descriptor_dim(spec::ALIKED)
    spec.variant === :t16 && return 64
    return 128
end
descriptor_dim(::SuperPoint) = 256
function descriptor_dim(spec::LightGlue)
    return spec.features === :aliked ? 128 : 256
end

"""
    FeaturePipeline{E<:AbstractExtractorSpec, M<:AbstractFeatureMatcherSpec} <: AbstractImageMatcherSpec
    FeaturePipeline(extractor::AbstractExtractorSpec, matcher::AbstractFeatureMatcherSpec)

Composable sparse feature extraction and matching pipeline that validates descriptor family
and dimensionality compatibility at construction time.
"""
struct FeaturePipeline{E<:AbstractExtractorSpec, M<:AbstractFeatureMatcherSpec} <: AbstractImageMatcherSpec
    extractor::E
    matcher::M
    function FeaturePipeline(extractor::E, matcher::M) where {E<:AbstractExtractorSpec, M<:AbstractFeatureMatcherSpec}
        if !(matcher isa MutualNearestNeighbors)
            efam = descriptor_family(extractor)
            mfam = descriptor_family(matcher)
            efam === mfam || throw(ArgumentError("Descriptor family mismatch: extractor produces $(typeof(efam)), matcher expects $(typeof(mfam))"))
            edim = descriptor_dim(extractor)
            mdim = descriptor_dim(matcher)
            edim == mdim || throw(ArgumentError("Descriptor dimension mismatch: extractor produces $edim, matcher expects $mdim"))
        end
        return new{E,M}(extractor, matcher)
    end
end

"""
    AdaptivePipeline{F<:AbstractImageMatcherSpec, S<:AbstractImageMatcherSpec} <: AbstractImageMatcherSpec
    AdaptivePipeline(fast, fallback; min_inliers=30, min_coverage=0.15f0,
                     geometry=:fundamental, ransac_threshold=3.0f0, max_ransac_iters=1000,
                     coverage_grid=(8, 8), dense_samples=5000, dense_threshold=0.0f0)

Two-stage cascade policy that runs `fast` first and escalates difficult pairs to `fallback`
when verified inliers or spatial coverage fall below the configured thresholds. Choose
`:fundamental` for general two-view geometry or `:homography` for planar alignment.
`ransac_threshold` is in original-image pixels. Coverage uses the smaller occupied
fraction across the two images on `coverage_grid` (columns, rows).

Both stages can be image matcher specs, including a [`FeaturePipeline`](@ref).
Dense warp results are sampled with `dense_samples` and `dense_threshold` before
verification or return. The cascade returns the selected stage's coordinate matches.
"""
struct AdaptivePipeline{F<:AbstractImageMatcherSpec, S<:AbstractImageMatcherSpec} <: AbstractImageMatcherSpec
    fast::F
    fallback::S
    min_inliers::Int
    min_coverage::Float32
    geometry::Symbol
    ransac_threshold::Float32
    max_ransac_iters::Int
    coverage_grid::Tuple{Int,Int}
    dense_samples::Int
    dense_threshold::Float32
    function AdaptivePipeline(
        fast::F,
        fallback::S;
        min_inliers::Int = 30,
        min_coverage::Real = 0.15f0,
        geometry::Symbol = :fundamental,
        ransac_threshold::Real = 3.0f0,
        max_ransac_iters::Int = 1000,
        coverage_grid::Tuple{Int,Int} = (8, 8),
        dense_samples::Int = 5000,
        dense_threshold::Real = 0.0f0,
    ) where {F<:AbstractImageMatcherSpec, S<:AbstractImageMatcherSpec}
        min_inliers >= 0 || throw(ArgumentError("min_inliers must be >= 0, got $min_inliers"))
        0 <= min_coverage <= 1 || throw(ArgumentError("min_coverage must be in [0, 1]"))
        _geometry_check_model(geometry)
        threshold = Float32(ransac_threshold)
        isfinite(threshold) && threshold > 0 || throw(ArgumentError("ransac_threshold must be positive and finite in Float32"))
        max_ransac_iters > 0 || throw(ArgumentError("max_ransac_iters must be positive"))
        min(coverage_grid...) > 0 || throw(ArgumentError("coverage_grid dimensions must be positive"))
        dense_samples > 0 || throw(ArgumentError("dense_samples must be positive"))
        0 <= dense_threshold <= 1 || throw(ArgumentError("dense_threshold must be in [0, 1]"))
        return new{F,S}(fast, fallback, min_inliers, Float32(min_coverage), geometry, threshold,
                        max_ransac_iters, coverage_grid, dense_samples, Float32(dense_threshold))
    end
end

const _VALID_IMAGE_LAYOUTS = (:HW, :HWC, :CHW, :WHC, :NCHW, :WHCB)

"""
    ImageTensor{T<:Real, N, A<:AbstractArray{T,N}}
    ImageTensor(data::AbstractArray, layout::Symbol)
    ImageTensor(gray::AbstractMatrix{<:Real})

Explicitly tagged image array container avoiding silent layout ambiguity.
Valid layouts are `:HW`, `:HWC`, `:CHW`, `:WHC`, `:NCHW`, and `:WHCB`.
"""
struct ImageTensor{T<:Real, N, A<:AbstractArray{T,N}}
    data::A
    layout::Symbol
    function ImageTensor(data::A, layout::Symbol) where {T<:Real, N, A<:AbstractArray{T,N}}
        layout in _VALID_IMAGE_LAYOUTS || throw(ArgumentError("Invalid ImageTensor layout :$layout; expected one of $_VALID_IMAGE_LAYOUTS"))
        expected_nd = layout === :HW ? 2 : (layout in (:HWC, :CHW, :WHC) ? 3 : 4)
        N == expected_nd || throw(ArgumentError("Layout :$layout requires $expected_nd dimensions, got $N"))
        if layout === :HWC || layout === :WHC
            c = size(data, 3)
            c in (1, 3) || throw(ArgumentError("Layout :$layout requires 1 or 3 channels, got $c"))
        elseif layout === :CHW
            c = size(data, 1)
            c in (1, 3) || throw(ArgumentError("Layout :CHW requires 1 or 3 channels, got $c"))
        elseif layout === :NCHW
            c = size(data, 2)
            c in (1, 3) || throw(ArgumentError("Layout :NCHW requires 1 or 3 channels, got $c"))
        elseif layout === :WHCB
            c = size(data, 3)
            c in (1, 3) || throw(ArgumentError("Layout :WHCB requires 1 or 3 channels, got $c"))
        end
        return new{T,N,A}(data, layout)
    end
end

ImageTensor(gray::AbstractMatrix{<:Real}) = ImageTensor(gray, :HW)

"""
    Features{F<:DescriptorFamily, K<:AbstractMatrix{Float32}, S<:AbstractVector{Float32}, D<:AbstractMatrix{Float32}}

Extracted sparse keypoints in original-image 1-based pixel coordinates `(1, 1)` at the top-left pixel center,
with `2×N` `keypoints`, `N` `scores`, `dim×N` `descriptors`, and `(height, width)` `image_size`.
"""
struct Features{F<:DescriptorFamily, K<:AbstractMatrix{Float32}, S<:AbstractVector{Float32}, D<:AbstractMatrix{Float32}}
    family::F
    keypoints::K
    scores::S
    descriptors::D
    image_size::Tuple{Int,Int}
end

"""
    SparseMatches{I<:AbstractVector{Int32}, S<:AbstractVector{Float32}}

Index-based sparse matches (`indices_a`, `indices_b`, 1-based) and match confidence `scores`.
"""
struct SparseMatches{I<:AbstractVector{Int32}, S<:AbstractVector{Float32}}
    indices_a::I
    indices_b::I
    scores::S
end

"""
    CoordinateMatches{K<:AbstractMatrix{Float32}, S<:AbstractVector{Float32}}

Direct coordinate-pair matches (`keypoints_a`, `keypoints_b` as `2×M` matrices in 1-based original-image coordinates)
and confidence `scores`.
"""
struct CoordinateMatches{K<:AbstractMatrix{Float32}, S<:AbstractVector{Float32}}
    keypoints_a::K
    keypoints_b::K
    scores::S
end

"""
    DenseWarp{W<:AbstractArray{Float32,3}, C<:AbstractMatrix{Float32}}

Dense A→B correspondence field. At source grid cell `(i, j)`, `warp[:, i, j]`
stores the absolute target position `(x_b, y_b)` in 1-based pixel-center
coordinates in image B. The warp has shape `(2, W_grid, H_grid)` and
`confidence` has shape `(W_grid, H_grid)` with values in `[0, 1]`.

`size_a = (H_a, W_a)` and `size_b = (H_b, W_b)` are the original image sizes.
Source grid cells span the pixel footprint of A. The x coordinate of cell
`i` is `0.5 + (i - 0.5) * W_a / W_grid`, with the analogous formula for y.
"""
struct DenseWarp{W<:AbstractArray{Float32,3}, C<:AbstractMatrix{Float32}}
    warp::W
    confidence::C
    size_a::Tuple{Int,Int}
    size_b::Tuple{Int,Int}
end

"""
    PreparedModel{S<:AbstractModelSpec, B<:AbstractBackend, P<:AbstractPrecision, W}

Immutable, task-safe prepared model holding backend-packed weights and execution configuration.
"""
struct PreparedModel{S<:AbstractModelSpec, B<:AbstractBackend, P<:AbstractPrecision, W}
    spec::S
    context::InferenceContext{B,P}
    weights::W
end
