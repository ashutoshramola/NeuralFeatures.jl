"""
    EncodedImage{S,B,P,D}

Owned snapshot of the per-image `data` produced by [`encode_image`](@ref) for
the model `spec` and inference `context`. `image_size` is the original
`(height, width)`. The snapshot keeps its CPU or CUDA storage and can be
reused across pairs. Treat its feature buffers as read-only.
"""
struct EncodedImage{S<:AbstractModelSpec,B<:AbstractBackend,P<:AbstractPrecision,D}
    spec::S
    context::InferenceContext{B,P}
    image_size::Tuple{Int,Int}
    data::D
end

struct _XFeatStarEncoding{M,V}
    keypoints::M
    descriptors::M
    scales::V
end

_xfeat_dense_tuple(e::_XFeatStarEncoding) = (e.keypoints, e.descriptors, e.scales)

struct _LoFTREncoding{A}
    feat_c::A
    feat_f::A
end

struct _TinyRoMaEncoding{A,B}
    b1_0::A
    b1_2::A
    b2_1::B
    feats::B
end

struct _RoMaEncoding{A,P}
    f_p16::A
    pyr_c::P
    pyr_u::P
end

function _encoding_type(model::PreparedModel)
    throw(ArgumentError("per-image encoding is unavailable for $(typeof(model.spec)) on this backend"))
end

function _encoding_type(model::PreparedModel{<:FeaturePipeline,CPU})
    F = typeof(descriptor_family(model.spec.extractor))
    return Features{F,Matrix{Float32},Vector{Float32},Matrix{Float32}}
end
_encoding_type(::PreparedModel{XFeatStar,CPU}) = _XFeatStarEncoding{Matrix{Float32},Vector{Float32}}
_encoding_type(::PreparedModel{LoFTR,CPU}) = _LoFTREncoding{Array{Float32,4}}
_encoding_type(::PreparedModel{TinyRoMa,CPU}) = _TinyRoMaEncoding{Array{Float32,4},Array{Float32,4}}
_encoding_type(::PreparedModel{RoMa,CPU}) = _RoMaEncoding{Array{Float32,4},RoMaPyramidCPU}

function _encoding_size(image)
    w, h, _, batch = size(image)
    batch == 1 && min(w, h) > 0 || throw(ArgumentError("encode_image requires one nonempty image"))
    return h, w
end

_copy_feature_encoding(f::Features) =
    Features(f.family, copy(f.keypoints), copy(f.scores), copy(f.descriptors), f.image_size)

function _encode_cpu(model::PreparedModel{<:FeaturePipeline,CPU}, img::Array{Float32,4}, _)
    return _copy_feature_encoding(extract(model.weights.extractor, ImageTensor(img, :WHCB)))
end

function _encode_cpu(model::PreparedModel{XFeatStar,CPU}, img::Array{Float32,4}, _)
    return _XFeatStarEncoding(_xfeat_dense_extract(model.weights, img, model.spec.top_k, model.spec.multiscale)...)
end

function _check_encoded_loftr_size(h::Int, w::Int)
    min(h, w) >= 8 && rem(h, 8) == rem(w, 8) == 0 ||
        throw(ArgumentError("LoFTR encoding requires image dimensions divisible by 8 and at least 8"))
    return nothing
end

function _encode_cpu(model::PreparedModel{LoFTR,CPU}, img::Array{Float32,4}, hw)
    h, w = hw
    _check_encoded_loftr_size(h, w)
    fpn = LoFTRFPNCPU(h, w)
    _loftr_backbone_cpu!(fpn, model.weights.backbone, img, Float32[])
    return _LoFTREncoding(fpn.feat_c, fpn.feat_f)
end

function _encode_cpu(model::PreparedModel{TinyRoMa,CPU}, img::Array{Float32,4}, hw)
    bb = TinyRoMaBackboneCPU(hw...)
    _tiny_roma_backbone_cpu!(bb, model.weights, img, Float32[])
    return _TinyRoMaEncoding(bb.b1_0, bb.b1_2, bb.b2_1, bb.feats)
end

function _roma_cache_dino_cpu(w::Int, h::Int, scratch::Vector{Float32})
    wp, hp = w ÷ 14, h ÷ 14
    l = wp * hp + 1
    return (im2col_scratch=scratch,
            patch_proj=Array{Float32,4}(undef, wp, hp, 1024, 1),
            pos_interp=Array{Float32,4}(undef, wp, hp, 1024, 1),
            dino_tokens=Matrix{Float32}(undef, 1024, l),
            dino_ln=Matrix{Float32}(undef, 1024, l), dino_q=Matrix{Float32}(undef, 1024, l),
            dino_k=Matrix{Float32}(undef, 1024, l), dino_v=Matrix{Float32}(undef, 1024, l),
            dino_attn=Matrix{Float32}(undef, 1024, l), dino_mlp=Matrix{Float32}(undef, 4096, l),
            dino_sdpa_scratch=Matrix{Float32}(undef, l, min(l, 64)),
            dino_raw16=Array{Float32,4}(undef, wp, hp, 1024, 1))
end

function _encode_cpu(model::PreparedModel{RoMa,CPU}, img::Array{Float32,4}, hw)
    spec, weights = model.spec, model.weights
    hc, wc = spec.coarse_size
    h, w = hw
    scratch = Float32[]
    rgb = Array{Float32,4}(undef, w, h, 3, 1)
    coarse = Array{Float32,4}(undef, wc, hc, 3, 1)
    pyr_c = RoMaPyramidCPU(wc, hc)
    _roma_preprocess_cpu!(coarse, img, rgb)
    _roma_vgg19_proj_cpu!(pyr_c, RoMaVGGScratchCPU(wc, hc), coarse, weights, scratch)
    p16 = Array{Float32,4}(undef, wc ÷ 14, hc ÷ 14, 512, 1)
    _roma_dinov2_proj_cpu!(p16, coarse, _roma_cache_dino_cpu(wc, hc, scratch), weights)

    hu, wu = spec.upsample ? spec.upsample_size : (0, 0)
    pyr_u = RoMaPyramidCPU(wu, hu)
    if spec.upsample
        up = Array{Float32,4}(undef, wu, hu, 3, 1)
        _roma_preprocess_cpu!(up, img, rgb)
        _roma_vgg19_proj_cpu!(pyr_u, RoMaVGGScratchCPU(wu, hu), up, weights, scratch)
    end
    return _RoMaEncoding(p16, pyr_c, pyr_u)
end

function _encode_cpu(model, img, hw)
    _encoding_type(model)
    throw(ArgumentError("no CPU image encoder for $(typeof(model.spec))"))
end

"""
    encode_image(model::PreparedModel, image) -> EncodedImage
    encode_image(cache::FeatureCache, key, image) -> EncodedImage

Run one image through the prepared matcher's extractor or backbone and retain
an owned snapshot for later pairing. Supports FeaturePipeline, XFeatStar,
LoFTR, TinyRoMa, and RoMa on CPU and CUDA. The cache overload reuses the
snapshot for an existing key without reading the supplied image.
"""
function encode_image(model::PreparedModel{<:AbstractImageMatcherSpec,CPU}, image::_InferenceImage)
    img = _to_whcb_f32(image)
    hw = _encoding_size(img)
    return EncodedImage(model.spec, model.context, hw, _encode_cpu(model, img, hw))
end

function _check_encoding(model::PreparedModel, enc::EncodedImage)
    typeof(model.spec) === typeof(enc.spec) && isequal(model.spec, enc.spec) ||
        throw(ArgumentError("encoded image model specification differs from the prepared matcher"))
    model.context == enc.context ||
        throw(ArgumentError("encoded image backend, device, or precision differs from the prepared matcher"))
    enc.data isa _encoding_type(model) || throw(ArgumentError("encoded image contains incompatible feature buffers"))
    return nothing
end

_encoded_pair_workspace(model, a::EncodedImage, b::EncodedImage) =
    workspace(model; height=a.image_size[1], width=a.image_size[2], height_b=b.image_size[1], width_b=b.image_size[2])

function _check_pair_size(ws, a::EncodedImage, b::EncodedImage)
    a.image_size == (ws.height_a, ws.width_a) && b.image_size == (ws.height_b, ws.width_b) ||
        throw(DimensionMismatch("encoded image sizes do not match the pair workspace"))
    return nothing
end

function _check_roma_config(ws, spec::RoMa)
    (ws.coarse_size, ws.upsample_size, ws.upsample) == (spec.coarse_size, spec.upsample_size, spec.upsample) ||
        throw(ArgumentError("workspace RoMa resolution config differs from the model"))
    return nothing
end

function _load_loftr_encoding!(fpn, data::_LoFTREncoding)
    copyto!(fpn.feat_c, data.feat_c)
    copyto!(fpn.feat_f, data.feat_f)
    return nothing
end

function _load_tiny_roma_encoding!(bb::TinyRoMaBackboneCPU, data::_TinyRoMaEncoding)
    copyto!(bb.b1_0, data.b1_0)
    copyto!(bb.b1_2, data.b1_2)
    copyto!(bb.b2_1, data.b2_1)
    copyto!(bb.feats, data.feats)
    return nothing
end

function _load_roma_pyramid!(dst, src)
    copyto!(dst.p1, src.p1)
    copyto!(dst.p2, src.p2)
    copyto!(dst.p4, src.p4)
    copyto!(dst.p8, src.p8)
    return nothing
end

function _load_roma_pair!(ws, a::_RoMaEncoding, b::_RoMaEncoding)
    copyto!(ws.f1_p16, a.f_p16)
    copyto!(ws.f2_p16, b.f_p16)
    _load_roma_pyramid!(ws.pyr_a_c, a.pyr_c)
    _load_roma_pyramid!(ws.pyr_b_c, b.pyr_c)
    if ws.upsample
        _load_roma_pyramid!(ws.pyr_a_u, a.pyr_u)
        _load_roma_pyramid!(ws.pyr_b_u, b.pyr_u)
    end
    return nothing
end

function _match_encoded(model::PreparedModel{<:FeaturePipeline,CPU}, a::EncodedImage, b::EncodedImage)
    return _gather_pipeline_coordinates(a.data, b.data, match_features(model.weights.matcher, a.data, b.data))
end

function _match_encoded(model::PreparedModel{XFeatStar,CPU}, a::EncodedImage, b::EncodedImage)
    return _xfeat_match_dense_cpu(model, _xfeat_dense_tuple(a.data), _xfeat_dense_tuple(b.data))
end

function _reuse_encoded!(ws::LoFTRCPUWorkspace, model::PreparedModel{LoFTR,CPU}, a, b)
    _check_pair_size(ws, a, b)
    return _with_loftr_lease(ws) do leased
        _decode_encoded(leased, model, a, b)
    end
end

function _decode_encoded(ws::LoFTRCPUWorkspace, model, a, b)
    _load_loftr_encoding!(ws.fpn_a, a.data)
    _load_loftr_encoding!(ws.fpn_b, b.data)
    return _loftr_match_features_cpu(ws, model.weights, model.spec.match_threshold)
end

function _reuse_encoded!(ws::TinyRoMaCPUWorkspace, model::PreparedModel{TinyRoMa,CPU}, a, b)
    _check_pair_size(ws, a, b)
    return _with_tiny_roma_lease(ws) do leased
        _decode_encoded(leased, model, a, b)
    end
end

function _decode_encoded(ws::TinyRoMaCPUWorkspace, model, a, b)
    _load_tiny_roma_encoding!(ws.bb_a, a.data)
    _load_tiny_roma_encoding!(ws.bb_b, b.data)
    _tiny_roma_decode_cpu!(ws, model.weights, model.spec.exact_softmax)
    return _tiny_roma_dense_result_cpu(ws)
end

function _reuse_encoded!(ws::RoMaCPUWorkspace, model::PreparedModel{RoMa,CPU}, a, b)
    _check_pair_size(ws, a, b)
    _check_roma_config(ws, model.spec)
    return _with_roma_lease(ws) do leased
        _decode_encoded(leased, model, a, b)
    end
end

function _decode_encoded(ws::RoMaCPUWorkspace, model, a, b)
    _load_roma_pair!(ws, a.data, b.data)
    _roma_decode_cpu!(ws, model.weights)
    return _roma_dense_result_cpu(ws)
end

function _match_encoded(model::PreparedModel{<:Union{LoFTR,TinyRoMa,RoMa},CPU}, a::EncodedImage, b::EncodedImage)
    return _decode_encoded(_encoded_pair_workspace(model, a, b), model, a, b)
end

function _reuse_encoded!(ws::LightGlueWorkspace{B}, model::PreparedModel{<:FeaturePipeline{<:Any,LightGlue},B},
                         a, b) where {B}
    matches = match_features!(ws, model.weights.matcher, a.data, b.data)
    return _gather_pipeline_coordinates(a.data, b.data, matches)
end

_reuse_encoded!(ws::FeaturePipelineWorkspace, model::PreparedModel{<:FeaturePipeline}, a, b) =
    _reuse_encoded!(ws.matcher_ws, model, a, b)

_reuse_encoded!(ws, model, a, b) = throw(ArgumentError("incompatible workspace for cached matching with $(typeof(model.spec))"))

"""
    match_encoded!(ws, model, a::EncodedImage, b::EncodedImage)

Match two snapshots using caller-owned scratch. LoFTR, TinyRoMa and RoMa take the
same fixed-size CPU or CUDA workspace as `match_images!`. A LightGlue feature
pipeline accepts its pipeline workspace or just its LightGlue matcher workspace;
set the keypoint capacities to accommodate both snapshots. The sparse matcher
uses descriptor counts and accepts different image sizes.

Results own their buffers and may be kept across calls. Use one workspace per
concurrent match. Use [`match_encoded`](@ref) to allocate scratch automatically.
"""
function match_encoded!(ws::AbstractWorkspace, model::PreparedModel{<:AbstractImageMatcherSpec},
                        a::EncodedImage, b::EncodedImage)
    _check_encoding(model, a)
    _check_encoding(model, b)
    return _reuse_encoded!(ws, model, a, b)
end

"""
    match_encoded(model::PreparedModel, a::EncodedImage, b::EncodedImage)

Match two snapshots with a prepared matcher of the same specification, backend,
device, and precision that produced them. Runs the pair-dependent stages only.
The output has the same format and device as [`match_images`](@ref).
"""
function match_encoded(model::PreparedModel{<:AbstractImageMatcherSpec}, a::EncodedImage, b::EncodedImage)
    _check_encoding(model, a)
    _check_encoding(model, b)
    return _match_encoded(model, a, b)
end

"""
    FeatureCache(model::PreparedModel; max_entries=0)

Cache per-image encodings by application-supplied keys. A positive
`max_entries` enables FIFO eviction and zero leaves capacity unbounded.
`hits` and `misses` count lookups. `empty!` resets entries and counters.
Use one cache per task or synchronize shared access. A key must identify
the same image for as long as its encoding remains cached.
"""
mutable struct FeatureCache{M<:PreparedModel,E<:EncodedImage}
    const model::M
    const entries::Dict{Any,E}
    const order::Vector{Any}
    const max_entries::Int
    hits::Int
    misses::Int
end

function FeatureCache(model::PreparedModel{S,B,P}; max_entries::Int=0) where {S,B,P}
    max_entries >= 0 || throw(ArgumentError("max_entries must be nonnegative"))
    E = EncodedImage{S,B,P,_encoding_type(model)}
    return FeatureCache(model, Dict{Any,E}(), Any[], max_entries, 0, 0)
end

Base.length(cache::FeatureCache) = length(cache.entries)
Base.isempty(cache::FeatureCache) = isempty(cache.entries)
Base.haskey(cache::FeatureCache, key) = haskey(cache.entries, key)

function Base.empty!(cache::FeatureCache)
    empty!(cache.entries)
    empty!(cache.order)
    cache.hits = cache.misses = 0
    return cache
end

function encode_image(cache::FeatureCache{M,E}, key, image) where {M,E}
    hit = get(cache.entries, key, nothing)
    if hit !== nothing
        cache.hits += 1
        return hit
    end
    cache.misses += 1
    encoded = encode_image(cache.model, image)::E
    if cache.max_entries > 0 && length(cache) >= cache.max_entries
        # Keys can be heterogeneous. Dispatch to the Dict method even when
        # the type of the oldest key is unknown to the calling specialization.
        invoke(delete!, Tuple{Dict,Any}, cache.entries, popfirst!(cache.order))
    end
    cache.entries[key] = encoded
    push!(cache.order, key)
    return encoded
end

"""
    match_cached(cache::FeatureCache, key_a, image_a, key_b, image_b)

Retrieve or encode each keyed image and match the snapshots on the cache's
prepared model. Images are consulted only on cache misses.
"""
function match_cached(cache::FeatureCache, key_a, image_a, key_b, image_b)
    a = encode_image(cache, key_a, image_a)
    b = encode_image(cache, key_b, image_b)
    return match_encoded(cache.model, a, b)
end

"""
    match_many(model::PreparedModel, query_image, gallery_images::AbstractVector)
    match_many(cache::FeatureCache, query_key, query_image, gallery_keys, gallery_images)

Encode the query once and pair it with each gallery image in order. The cache
overload reuses query and gallery snapshots across calls. Returns a vector of
match results in the same format as [`match_images`](@ref).
"""
function match_many(model::PreparedModel, query_image, gallery_images::AbstractVector)
    query = encode_image(model, query_image)
    return [match_encoded(model, query, encode_image(model, img)) for img in gallery_images]
end

function match_many(cache::FeatureCache, query_key, query_image,
                    gallery_keys::AbstractVector, gallery_images::AbstractVector)
    length(gallery_keys) == length(gallery_images) || throw(DimensionMismatch("gallery keys and images must have equal length"))
    query = encode_image(cache, query_key, query_image)
    return [match_encoded(cache.model, query, encode_image(cache, key, img))
            for (key, img) in zip(gallery_keys, gallery_images)]
end
