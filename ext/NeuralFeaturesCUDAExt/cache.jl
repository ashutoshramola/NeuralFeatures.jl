function NeuralFeatures._encoding_type(model::NeuralFeatures.PreparedModel{<:NeuralFeatures.FeaturePipeline,NeuralFeatures.CUDABackend})
    F = typeof(NeuralFeatures.descriptor_family(model.spec.extractor))
    return NeuralFeatures.Features{F,_Phase5CuArray{Float32,2},_Phase5CuArray{Float32,1},_Phase5CuArray{Float32,2}}
end

NeuralFeatures._encoding_type(::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend}) =
    NeuralFeatures._XFeatStarEncoding{_Phase5CuArray{Float32,2},_Phase5CuArray{Float32,1}}

NeuralFeatures._encoding_type(::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend,P,LoFTRCUDAWeights{T}}) where {P,T} =
    NeuralFeatures._LoFTREncoding{_Phase5CuArray{T,4}}

NeuralFeatures._encoding_type(::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend,P,TinyRoMaCUDAWeights{T}}) where {P,T} =
    NeuralFeatures._TinyRoMaEncoding{_Phase5CuArray{T,4},_Phase5CuArray{Float32,4}}

NeuralFeatures._encoding_type(::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend}) =
    NeuralFeatures._RoMaEncoding{_Phase5CuArray{Float32,4},RoMaPyramidCUDA}

function _encode_cuda(model::NeuralFeatures.PreparedModel{<:NeuralFeatures.FeaturePipeline}, img, _)
    f = NeuralFeatures.extract(model.weights.extractor, NeuralFeatures.ImageTensor(img, :WHCB))
    return NeuralFeatures._copy_feature_encoding(f)
end

function _encode_cuda(model::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar}, img, _)
    return NeuralFeatures._XFeatStarEncoding(_xfeat_extract_dense_cuda(model, img)...)
end

function _encode_cuda(model::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,B,P,LoFTRCUDAWeights{T}}, img, hw) where {B,P,T}
    h, w = hw
    NeuralFeatures._check_encoded_loftr_size(h, w)
    fpn = LoFTRFPNCUDA(T, h, w)
    _loftr_backbone_cuda!(fpn, model.weights.backbone, img, model.weights.pedantic)
    return NeuralFeatures._LoFTREncoding(fpn.feat_c, fpn.feat_f)
end

function _encode_cuda(model::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,B,P,TinyRoMaCUDAWeights{T}}, img, hw) where {B,P,T}
    bb = TinyRoMaBackboneCUDA(T, hw...)
    _tiny_roma_backbone_cuda!(bb, model.weights, img)
    return NeuralFeatures._TinyRoMaEncoding(bb.b1_0, bb.b1_2, bb.b2_1_f32, bb.feats_f32)
end

function _roma_cache_dino_cuda(::Type{T}, w::Int, h::Int) where {T}
    wp, hp = w ÷ 14, h ÷ 14
    l = wp * hp + 1
    sdpa = CUDA.CuMatrix{Float32}(undef, l, min(l, 64))
    return (patch_proj=CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
            pos_interp=CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
            dino_tokens=CUDA.CuMatrix{T}(undef, 1024, l),
            dino_ln=CUDA.CuMatrix{T}(undef, 1024, l), dino_q=CUDA.CuMatrix{T}(undef, 1024, l),
            dino_k=CUDA.CuMatrix{T}(undef, 1024, l), dino_v=CUDA.CuMatrix{T}(undef, 1024, l),
            dino_attn=CUDA.CuMatrix{T}(undef, 1024, l), dino_mlp=CUDA.CuMatrix{T}(undef, 4096, l),
            dino_sdpa_scratch=sdpa,
            dino_sdpa_scratch_t=T === Float32 ? sdpa : CUDA.CuMatrix{T}(undef, l, min(l, 64)),
            dino_raw16=CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
            proj16_t=CUDA.CuArray{T,4}(undef, wp, hp, 512, 1))
end

function _roma_cache_pyramid_cuda!(pyr, img, rgb, w::Int, h::Int, pool_a, pool_b, weights::RoMaCUDAWeights{T}) where {T}
    fp32 = CUDA.CuArray{Float32,4}(undef, w, h, 3, 1)
    dest = T === Float32 ? fp32 : CUDA.CuArray{T,4}(undef, w, h, 3, 1)
    _roma_preprocess_cuda!(dest, fp32, img, img, img, rgb)
    _roma_vgg19_proj_cuda!(pyr, RoMaVGGScratchCUDA(pool_a, pool_b, w, h), dest, weights)
    return dest
end

function _encode_cuda(model::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,B,P,<:RoMaCUDAWeights{T}}, img, hw) where {B,P,T}
    spec, weights = model.spec, model.weights
    hc, wc = spec.coarse_size
    hu, wu = spec.upsample ? spec.upsample_size : (0, 0)
    h, w = hw
    rgb = size(img, 3) == 1 ? CUDA.CuArray{Float32,4}(undef, w, h, 3, 1) : CUDA.CuArray{Float32,4}(undef, 0, 0, 3, 1)
    # Match the ordinary VGG path by sharing just two scratch pools between resolutions.
    pool_a = CUDA.CuVector{T}(undef, 64 * max(hc * wc, hu * wu))
    pool_b = similar(pool_a)
    pyr_c, pyr_u = RoMaPyramidCUDA(wc, hc), RoMaPyramidCUDA(wu, hu)
    coarse = _roma_cache_pyramid_cuda!(pyr_c, img, rgb, wc, hc, pool_a, pool_b, weights)
    p16 = CUDA.CuArray{Float32,4}(undef, wc ÷ 14, hc ÷ 14, 512, 1)
    _roma_dinov2_proj_cuda!(p16, coarse, _roma_cache_dino_cuda(T, wc, hc), weights)
    if spec.upsample
        _roma_cache_pyramid_cuda!(pyr_u, img, rgb, wu, hu, pool_a, pool_b, weights)
    end
    return NeuralFeatures._RoMaEncoding(p16, pyr_c, pyr_u)
end

function NeuralFeatures.encode_image(
    model::NeuralFeatures.PreparedModel{<:NeuralFeatures.AbstractImageMatcherSpec,NeuralFeatures.CUDABackend},
    image::NeuralFeatures._InferenceImage,
)
    D = NeuralFeatures._encoding_type(model)
    return CUDA.device!(model.context.backend.device) do
        img = _phase5_cuda_input(image)
        hw = NeuralFeatures._encoding_size(img)
        data = _encode_cuda(model, img, hw)::D
        NeuralFeatures.EncodedImage(model.spec, model.context, hw, data)
    end
end

function NeuralFeatures._match_encoded(
    model::NeuralFeatures.PreparedModel{<:NeuralFeatures.FeaturePipeline,NeuralFeatures.CUDABackend},
    a::NeuralFeatures.EncodedImage, b::NeuralFeatures.EncodedImage,
)::_AdaptiveCUDAResult
    return CUDA.device!(model.context.backend.device) do
        m = NeuralFeatures.match_features(model.weights.matcher, a.data, b.data)
        gather_coordinate_matches_cuda(a.data.keypoints, b.data.keypoints, m.indices_a, m.indices_b, m.scores)
    end
end

function NeuralFeatures._match_encoded(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend},
    a::NeuralFeatures.EncodedImage, b::NeuralFeatures.EncodedImage,
)
    return CUDA.device!(model.context.backend.device) do
        _xfeat_match_dense_cuda(model, NeuralFeatures._xfeat_dense_tuple(a.data), NeuralFeatures._xfeat_dense_tuple(b.data))
    end
end

function _with_cached_cuda_workspace(lease, ws, model, a, b)
    NeuralFeatures._check_pair_size(ws, a, b)
    ws.device == model.context.backend.device || throw(ArgumentError("workspace CUDA device differs from the model"))
    model.spec isa NeuralFeatures.RoMa && NeuralFeatures._check_roma_config(ws, model.spec)
    return CUDA.device!(ws.device) do
        lease(ws) do leased
            try
                _decode_cached_cuda(leased, model, a, b)
            finally
                # Complete queued reads and writes before another task can lease these buffers.
                CUDA.synchronize()
            end
        end
    end
end

function NeuralFeatures._match_encoded(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend},
    a::NeuralFeatures.EncodedImage, b::NeuralFeatures.EncodedImage,
)
    return CUDA.device!(model.context.backend.device) do
        ws = loftr_cuda_workspace(model, a.image_size..., b.image_size...)
        _decode_cached_cuda(ws, model, a, b)
    end
end

function _decode_cached_cuda(ws::LoFTRCUDAWorkspace, model, a, b)
    NeuralFeatures._load_loftr_encoding!(ws.fpn_a, a.data)
    NeuralFeatures._load_loftr_encoding!(ws.fpn_b, b.data)
    _loftr_match_features_cuda(ws, model.weights, model.spec.match_threshold)
end

function NeuralFeatures._reuse_encoded!(
    ws::LoFTRCUDAWorkspace{T},
    model::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend,P,<:LoFTRCUDAWeights{T}},
    a, b,
) where {P,T}
    return _with_cached_cuda_workspace(_with_loftr_cuda_lease, ws, model, a, b)
end

function _load_tiny_roma_encoding_cuda!(bb, data)
    copyto!(bb.b1_0, data.b1_0)
    copyto!(bb.b1_2, data.b1_2)
    copyto!(bb.b2_1_f32, data.b2_1)
    copyto!(bb.feats_f32, data.feats)
    return nothing
end

function NeuralFeatures._match_encoded(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend},
    a::NeuralFeatures.EncodedImage, b::NeuralFeatures.EncodedImage,
)
    return CUDA.device!(model.context.backend.device) do
        ws = tiny_roma_cuda_workspace(model, a.image_size..., b.image_size...)
        _decode_cached_cuda(ws, model, a, b)
    end
end

function _decode_cached_cuda(ws::TinyRoMaCUDAWorkspace, model, a, b)
    _load_tiny_roma_encoding_cuda!(ws.bb_a, a.data)
    _load_tiny_roma_encoding_cuda!(ws.bb_b, b.data)
    _tiny_roma_match_features_cuda(ws, model.weights, model.spec.exact_softmax)
end

function NeuralFeatures._reuse_encoded!(
    ws::TinyRoMaCUDAWorkspace{T},
    model::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend,P,<:TinyRoMaCUDAWeights{T}},
    a, b,
) where {P,T}
    return _with_cached_cuda_workspace(_with_tiny_roma_cuda_lease, ws, model, a, b)
end

function NeuralFeatures._match_encoded(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend},
    a::NeuralFeatures.EncodedImage, b::NeuralFeatures.EncodedImage,
)
    return CUDA.device!(model.context.backend.device) do
        ws = roma_cuda_workspace(model, a.image_size..., b.image_size...)
        _decode_cached_cuda(ws, model, a, b)
    end
end

function _decode_cached_cuda(ws::RoMaCUDAWorkspace, model, a, b)
    NeuralFeatures._load_roma_pair!(ws, a.data, b.data)
    _roma_match_features_cuda(ws, model.weights)
end

function NeuralFeatures._reuse_encoded!(
    ws::RoMaCUDAWorkspace{T},
    model::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend,P,<:RoMaCUDAWeights{T}},
    a, b,
) where {P,T}
    return _with_cached_cuda_workspace(_with_roma_cuda_lease, ws, model, a, b)
end
