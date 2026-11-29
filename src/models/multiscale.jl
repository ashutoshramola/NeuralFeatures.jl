"""
    MultiScaleMatcher(matcher; scales=(1.0f0, 0.75f0, 1.25f0), flip_horizontal=false,
                      merge_radius=2.0f0, max_matches=5000, verify=false, geometry=:fundamental,
                      ransac_threshold=3.0f0, max_ransac_iters=1000, dense_samples=5000,
                      dense_threshold=0.0f0)

Run an image matcher on resized pairs and optionally on horizontally flipped
pairs. Map outputs to original 1-based pixel coordinates, then greedily keep
the highest-scoring match within each `merge_radius` neighborhood in the four
coordinates `(x_a, y_a, x_b, y_b)`. Equal scores follow pass and input order.
A radius of zero merges only identical pairs.

Dense outputs are sampled using `dense_samples` and `dense_threshold`.
When `verify=true`, return only geometric inliers. The result is always
[`CoordinateMatches`](@ref) on the prepared model's device. CUDA runs the
image passes on device and transfers the sampled coordinates for host merging.

Use `prepare(MultiScaleMatcher(spec); checkpoint_path=...)` to forward checkpoint
paths to the inner matcher, or `prepare(prepared_matcher; scales=...)` to wrap
an existing prepared matcher.
"""
struct MultiScaleMatcher{M<:AbstractImageMatcherSpec} <: AbstractImageMatcherSpec
    matcher::M
    scales::Tuple{Vararg{Float32}}
    flip_horizontal::Bool
    merge_radius::Float32
    max_matches::Int
    verify::Bool
    geometry::Symbol
    ransac_threshold::Float32
    max_ransac_iters::Int
    dense_samples::Int
    dense_threshold::Float32

    function MultiScaleMatcher(matcher::M; scales=(1.0f0, 0.75f0, 1.25f0), flip_horizontal::Bool=false,
                               merge_radius::Real=2.0f0, max_matches::Int=5000, verify::Bool=false,
                               geometry::Symbol=:fundamental, ransac_threshold::Real=3.0f0,
                               max_ransac_iters::Int=1000, dense_samples::Int=5000,
                               dense_threshold::Real=0.0f0) where {M<:AbstractImageMatcherSpec}
        scales isa Tuple && !isempty(scales) && all(s -> s isa Real, scales) ||
            throw(ArgumentError("scales must be a nonempty tuple of real scale factors"))
        factors = map(Float32, scales)
        all(s -> isfinite(s) && s > 0, factors) || throw(ArgumentError("scales must be positive and finite in Float32"))
        radius, threshold = Float32(merge_radius), Float32(ransac_threshold)
        merge_radius >= 0 && isfinite(radius) || throw(ArgumentError("merge_radius must be nonnegative and finite"))
        max_matches > 0 || throw(ArgumentError("max_matches must be positive"))
        _geometry_check_model(geometry)
        threshold > 0 && isfinite(threshold) || throw(ArgumentError("ransac_threshold must be positive and finite"))
        max_ransac_iters > 0 || throw(ArgumentError("max_ransac_iters must be positive"))
        dense_samples > 0 || throw(ArgumentError("dense_samples must be positive"))
        0 <= dense_threshold <= 1 || throw(ArgumentError("dense_threshold must be in [0, 1]"))
        return new{M}(matcher, factors, flip_horizontal, radius, max_matches, verify, geometry, threshold,
                      max_ransac_iters, dense_samples, Float32(dense_threshold))
    end
end

function prepare(spec::MultiScaleMatcher; context::InferenceContext=InferenceContext(), checkpoint_path=nothing)
    inner = prepare(spec.matcher; context, checkpoint_path)
    return PreparedModel(spec, inner.context, inner)
end

function prepare(inner::PreparedModel{<:AbstractImageMatcherSpec};
                 context::InferenceContext=inner.context, checkpoint_path=nothing, kwargs...)
    context == inner.context || throw(ArgumentError("the prepared matcher already has a fixed InferenceContext"))
    checkpoint_path === nothing || throw(ArgumentError("the prepared matcher already has checkpoint weights"))
    return PreparedModel(MultiScaleMatcher(inner.spec; kwargs...), inner.context, inner)
end

struct MultiScaleWorkspace{A<:AbstractArray{Float32,4}} <: AbstractWorkspace
    size_a::Tuple{Int,Int}
    size_b::Tuple{Int,Int}
    buffers_a::Vector{A}
    buffers_b::Vector{A}
    device::Int
    in_use::Threads.Atomic{Bool}
end

function _multiscale_workspace(empty::A, n::Int, a::Tuple{Int,Int}, b::Tuple{Int,Int}, device::Int) where {A}
    min(a..., b...) > 0 || throw(ArgumentError("MultiScaleMatcher needs positive image dimensions"))
    return MultiScaleWorkspace(a, b, fill(empty, n), fill(empty, n), device, Threads.Atomic{Bool}(false))
end

function workspace(model::PreparedModel{<:MultiScaleMatcher,CPU}; height::Int, width::Int, batch::Int=1)
    batch == 1 || throw(ArgumentError("MultiScaleMatcher requires batch == 1"))
    return _multiscale_workspace(Array{Float32,4}(undef, 0, 0, 0, 0), length(model.spec.scales),
                                  (height, width), (height, width), -1)
end

@inline function _multiscale_extent(n::Int, scale::Float32)
    scaled = n * Float64(scale)
    scaled < typemax(Int) || throw(ArgumentError("scaled image extent is too large"))
    return max(32, round(Int, scaled))
end

function _multiscale_resize!(dst::Array{Float32,4}, src::Array{Float32,4})
    return resize_bilinear!(dst, src)
end

function _multiscale_flip!(image::Array{Float32,4})
    w, h, c, b = size(image)
    @inbounds for bi in 1:b, ch in 1:c, y in 1:h, x in 1:(w ÷ 2)
        other = w + 1 - x
        image[x, y, ch, bi], image[other, y, ch, bi] = image[other, y, ch, bi], image[x, y, ch, bi]
    end
    return image
end

# A wrapper resizes to the requested extent. Padding for an inner network's
# alignment or minimum input size leaves those pixel coordinates unchanged.
_multiscale_requirements(::AbstractImageMatcherSpec) = (32, 1)
_multiscale_requirements(::LoFTR) = (32, 8)
_multiscale_requirements(spec::XFeatStar) = (spec.multiscale ? 54 : 32, 1)
function _multiscale_requirements(spec::AdaptivePipeline)
    amin, astride = _multiscale_requirements(spec.fast)
    bmin, bstride = _multiscale_requirements(spec.fallback)
    return max(amin, bmin), lcm(astride, bstride)
end

_multiscale_pad!(out::Array{Float32,4}, image::Array{Float32,4}, dx::Int, dy::Int) =
    replicate_pad2d!(out, image, 0, dx, 0, dy)

function _multiscale_pad(image, min_size::Int, alignment::Int)
    w, h, c, b = size(image)
    wp, hp = cld(max(w, min_size), alignment)*alignment, cld(max(h, min_size), alignment)*alignment
    (wp, hp) == (w, h) && return image
    return _multiscale_pad!(similar(image, wp, hp, c, b), image, wp - w, hp - h)
end

function _multiscale_buffer!(buffers::Vector{A}, i::Int, image::A, scale::Float32) where {A}
    w, h, c, b = size(image)
    dims = (_multiscale_extent(w, scale), _multiscale_extent(h, scale), c, b)
    if size(buffers[i]) != dims
        buffers[i] = similar(image, dims)
    end
    return _multiscale_resize!(buffers[i], image)
end

_as_coordinate_matches(matches::CoordinateMatches, ::MultiScaleMatcher) = matches
_as_coordinate_matches(warp::DenseWarp, spec::MultiScaleMatcher) =
    sample_matches(warp; num_samples=spec.dense_samples, threshold=spec.dense_threshold)

@inline _multiscale_unscale(x::Float32, ratio::Float32) = (x - 0.5f0) * ratio + 0.5f0
@inline _multiscale_inside(x, y, h, w) = 0.5f0 <= x <= w + 0.5f0 && 0.5f0 <= y <= h + 0.5f0

function _multiscale_append!(points, scores, result::CoordinateMatches,
                             a_size, b_size, scaled_a, scaled_b, crop_a, crop_b, flipped::Bool)
    _geometry_check_matches(result)
    ha, wa = a_size
    hb, wb = b_size
    hsa, wsa = scaled_a
    hsb, wsb = scaled_b
    rx_a, ry_a = Float32(wa / wsa), Float32(ha / hsa)
    rx_b, ry_b = Float32(wb / wsb), Float32(hb / hsb)
    @inbounds for i in eachindex(result.scores)
        x, y = result.keypoints_a[1, i], result.keypoints_a[2, i]
        u, v = result.keypoints_b[1, i], result.keypoints_b[2, i]
        score = result.scores[i]
        isfinite(score) && isfinite(x) && isfinite(y) && isfinite(u) && isfinite(v) || continue
        crop_a && !_multiscale_inside(x, y, hsa, wsa) && continue
        crop_b && !_multiscale_inside(u, v, hsb, wsb) && continue
        x, u = _multiscale_unscale(x, rx_a), _multiscale_unscale(u, rx_b)
        if flipped
            x, u = Float32(wa) + 1.0f0 - x, Float32(wb) + 1.0f0 - u
        end
        push!(points, (x, _multiscale_unscale(y, ry_a), u, _multiscale_unscale(v, ry_b)))
        push!(scores, score)
    end
    return nothing
end

function _multiscale_duplicate(bins, points, p, cell, cap::Float64)
    for d4 in -1:1, d3 in -1:1, d2 in -1:1, d1 in -1:1
        near = get(bins, (cell[1] + d1, cell[2] + d2, cell[3] + d3, cell[4] + d4), nothing)
        near === nothing && continue
        @inbounds for j in near
            q = points[j]
            e = abs2(Float64(p[1]) - q[1]) + abs2(Float64(p[2]) - q[2]) +
                abs2(Float64(p[3]) - q[3]) + abs2(Float64(p[4]) - q[4])
            e <= cap && return true
        end
    end
    return false
end

function _multiscale_merge(points::Vector{NTuple{4,Float32}}, scores::Vector{Float32},
                            radius::Float32, limit::Int)
    bins = Dict{NTuple{4,Float64},Vector{Int}}()
    kept = Int[]
    cap = abs2(Float64(radius))
    for i in sortperm(scores; rev=true)
        p = points[i]
        cell = radius == 0 ? map(x -> Float64(x == 0 ? 0f0 : x), p) : map(x -> floor(Float64(x) / radius), p)
        duplicate = radius == 0 ? haskey(bins, cell) : _multiscale_duplicate(bins, points, p, cell, cap)
        duplicate && continue
        push!(get!(() -> Int[], bins, cell), i)
        push!(kept, i)
        length(kept) == limit && break
    end
    a, b = Matrix{Float32}(undef, 2, length(kept)), Matrix{Float32}(undef, 2, length(kept))
    @inbounds for (j, i) in enumerate(kept)
        a[1, j], a[2, j], b[1, j], b[2, j] = points[i]
    end
    return CoordinateMatches(a, b, scores[kept])
end

function _multiscale_run!(ws::MultiScaleWorkspace, model::PreparedModel{<:MultiScaleMatcher}, a, b)
    size(a, 4) == size(b, 4) == 1 || throw(ArgumentError("MultiScaleMatcher requires single-image batches"))
    (size(a, 2), size(a, 1)) == ws.size_a && (size(b, 2), size(b, 1)) == ws.size_b ||
        throw(DimensionMismatch("input image sizes differ from the MultiScaleMatcher workspace"))
    length(ws.buffers_a) == length(model.spec.scales) || throw(ArgumentError("workspace scale count differs from matcher"))
    Threads.atomic_cas!(ws.in_use, false, true) && error("MultiScaleMatcher workspace is already leased")
    try
        return _multiscale_passes!(ws, model, a, b)
    finally
        ws.in_use[] = false
    end
end

function _multiscale_passes!(ws, model, a, b)
    spec = model.spec
    points, scores = NTuple{4,Float32}[], Float32[]
    min_size, alignment = _multiscale_requirements(model.weights.spec)
    for i in eachindex(spec.scales)
        scale = spec.scales[i]
        ra = _multiscale_buffer!(ws.buffers_a, i, a, scale)
        rb = _multiscale_buffer!(ws.buffers_b, i, b, scale)
        sa, sb = (size(ra, 2), size(ra, 1)), (size(rb, 2), size(rb, 1))
        for pass in 1:(spec.flip_horizontal ? 2 : 1)
            if pass == 2
                _multiscale_flip!(ra)
                _multiscale_flip!(rb)
            end
            ia = _multiscale_pad(ra, min_size, alignment)
            ib = _multiscale_pad(rb, min_size, alignment)
            raw = match_images(model.weights, ImageTensor(ia, :WHCB), ImageTensor(ib, :WHCB))
            matches = to_host(_as_coordinate_matches(raw, spec))
            _multiscale_append!(points, scores, matches, ws.size_a, ws.size_b, sa, sb, ia !== ra, ib !== rb, pass == 2)
        end
    end
    result = _multiscale_merge(points, scores, spec.merge_radius, spec.max_matches)
    if spec.verify
        ver = verify_matches(result; model=spec.geometry, image_size_a=ws.size_a, image_size_b=ws.size_b,
                             threshold=spec.ransac_threshold, max_iters=spec.max_ransac_iters)
        return filter_inliers(result, ver)
    end
    return result
end

function match_images(model::PreparedModel{<:MultiScaleMatcher,CPU}, image_a::_InferenceImage, image_b::_InferenceImage)
    a, b = _to_whcb_f32(image_a), _to_whcb_f32(image_b)
    ws = _multiscale_workspace(Array{Float32,4}(undef, 0, 0, 0, 0), length(model.spec.scales),
                                (size(a, 2), size(a, 1)), (size(b, 2), size(b, 1)), -1)
    return _multiscale_run!(ws, model, a, b)
end

function match_images!(ws::MultiScaleWorkspace{Array{Float32,4}}, model::PreparedModel{<:MultiScaleMatcher,CPU},
                       image_a::_InferenceImage, image_b::_InferenceImage)
    return _multiscale_run!(ws, model, _to_whcb_f32(image_a), _to_whcb_f32(image_b))
end
