struct XFeatCUDAConvLayer{T<:Union{Float32,Float16}}
    weight::CUDA.CuArray{T,4}
    bias4::CUDA.CuArray{T,4}
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct XFeatCUDALinearLayer
    weight::CUDA.CuMatrix{Float32}
    bias::CUDA.CuVector{Float32}
end

struct XFeatCUDAWeights{T<:Union{Float32,Float16}}
    block1::NTuple{4,XFeatCUDAConvLayer{T}}
    skip1_weight::CUDA.CuArray{T,4}
    skip1_bias4::CUDA.CuArray{T,4}
    block2::NTuple{2,XFeatCUDAConvLayer{T}}
    block3::NTuple{3,XFeatCUDAConvLayer{T}}
    block4::NTuple{3,XFeatCUDAConvLayer{T}}
    block5::NTuple{4,XFeatCUDAConvLayer{T}}
    block_fusion::NTuple{3,XFeatCUDAConvLayer{T}}
    heatmap_head::NTuple{3,XFeatCUDAConvLayer{T}}
    keypoint_head::NTuple{4,XFeatCUDAConvLayer{T}}
    fine_matcher_hidden::NTuple{4,XFeatCUDALinearLayer}
    fine_matcher_out::XFeatCUDALinearLayer
    pedantic::Bool
end

function _to_cuda_conv(layer::NeuralFeatures.FoldedConvLayer, ::Type{T}) where {T<:Union{Float32,Float16}}
    cout = length(layer.bias)
    b4_host = reshape(T.(layer.bias), 1, 1, cout, 1)
    w_host = T === Float32 ? layer.weight : T.(layer.weight)
    return XFeatCUDAConvLayer{T}(CUDA.CuArray(w_host), CUDA.CuArray(b4_host), layer.stride, layer.padding)
end

function _to_cuda_linear(layer::NeuralFeatures.FoldedLinearLayer)
    return XFeatCUDALinearLayer(CUDA.CuMatrix(layer.weight), CUDA.CuVector(layer.bias))
end

function _cuda_precision_config(::Type{P}) where {P<:NeuralFeatures.AbstractPrecision}
    if P === NeuralFeatures.FP32
        return Float32, true
    elseif P === NeuralFeatures.FP16 || P === NeuralFeatures.MixedPrecision{NeuralFeatures.FP16,NeuralFeatures.FP32}
        return Float16, false
    end
    throw(
        ArgumentError(
            "Unsupported CUDA precision $P for XFeat (supported: FP32(), FP16(), MixedPrecision(FP16(), FP32()))",
        ),
    )
end

function _to_cuda_weights(
    cpu::NeuralFeatures.XFeatCPUWeights,
    ::Type{T} = Float32;
    pedantic::Bool = true,
)::XFeatCUDAWeights{T} where {T<:Union{Float32,Float16}}
    skip1_b4 = CUDA.CuArray(reshape(T.(cpu.skip1_bias), 1, 1, length(cpu.skip1_bias), 1))
    skip1_w = CUDA.CuArray(T === Float32 ? cpu.skip1_weight : T.(cpu.skip1_weight))
    conv_fn = layer -> _to_cuda_conv(layer, T)
    return XFeatCUDAWeights{T}(
        map(conv_fn, cpu.block1),
        skip1_w,
        skip1_b4,
        map(conv_fn, cpu.block2),
        map(conv_fn, cpu.block3),
        map(conv_fn, cpu.block4),
        map(conv_fn, cpu.block5),
        map(conv_fn, cpu.block_fusion),
        map(conv_fn, cpu.heatmap_head),
        map(conv_fn, cpu.keypoint_head),
        map(_to_cuda_linear, cpu.fine_matcher_hidden),
        _to_cuda_linear(cpu.fine_matcher_out),
        pedantic,
    )
end

function _select_cuda_device!(f::F, ctx::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend}) where {F}
    return _with_cuda_context(f, ctx)
end

function prepare_xfeat_cuda(
    spec::NeuralFeatures.XFeat,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.XFeatCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}}(
            spec,
            context,
            weights,
        )
    end
end

function prepare_xfeatstar_cuda(
    spec::NeuralFeatures.XFeatStar,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.XFeatCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}}(
            spec,
            context,
            weights,
        )
    end
end

mutable struct XFeatCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height::Int
    width::Int
    batch::Int
    top_k::Int
    img_gpu3::CUDA.CuArray{Float32,4}
    img_gpu1::CUDA.CuArray{Float32,4}
    resized3::CUDA.CuArray{Float32,4}
    resized1::CUDA.CuArray{Float32,4}
    mean_tmp::CUDA.CuArray{Float32,4}
    norm_x_f32::CUDA.CuArray{Float32,4}
    norm_x::CUDA.CuArray{T,4}
    unfolded::CUDA.CuArray{T,4}
    b1_0::CUDA.CuArray{T,4}
    b1_1::CUDA.CuArray{T,4}
    b1_2::CUDA.CuArray{T,4}
    b1_3::CUDA.CuArray{T,4}
    skip_pool::CUDA.CuArray{T,4}
    skip_proj::CUDA.CuArray{T,4}
    b2_0::CUDA.CuArray{T,4}
    b2_1::CUDA.CuArray{T,4}
    b3_0::CUDA.CuArray{T,4}
    b3_1::CUDA.CuArray{T,4}
    b3_2::CUDA.CuArray{T,4}
    b4_0::CUDA.CuArray{T,4}
    b4_1::CUDA.CuArray{T,4}
    b4_2::CUDA.CuArray{T,4}
    b5_0::CUDA.CuArray{T,4}
    b5_1::CUDA.CuArray{T,4}
    b5_2::CUDA.CuArray{T,4}
    b5_3::CUDA.CuArray{T,4}
    up4::CUDA.CuArray{T,4}
    up5::CUDA.CuArray{T,4}
    fusion_sum::CUDA.CuArray{T,4}
    fusion_0::CUDA.CuArray{T,4}
    fusion_1::CUDA.CuArray{T,4}
    feats_raw::CUDA.CuArray{T,4}
    feats_raw_f32::CUDA.CuArray{Float32,4}
    feats_norm::CUDA.CuArray{Float32,4}
    hhead_0::CUDA.CuArray{T,4}
    hhead_1::CUDA.CuArray{T,4}
    reliability::CUDA.CuArray{T,4}
    reliability_f32::CUDA.CuArray{Float32,4}
    khead_0::CUDA.CuArray{T,4}
    khead_1::CUDA.CuArray{T,4}
    khead_2::CUDA.CuArray{T,4}
    kp_logits::CUDA.CuArray{T,4}
    kp_logits_f32::CUDA.CuArray{Float32,4}
    kp_heatmap::CUDA.CuArray{Float32,4}
    nms_pool::CUDA.CuArray{Float32,4}
    nms_mask::CUDA.CuVector{Int32}
    nms_offsets::CUDA.CuVector{Int32}
    nms_xs::CUDA.CuVector{Int32}
    nms_ys::CUDA.CuVector{Int32}
    cand_grid::CUDA.CuMatrix{Float32}
    cand_kp_probs::CUDA.CuMatrix{Float32}
    cand_rel_probs::CUDA.CuMatrix{Float32}
    cand_scores::CUDA.CuVector{Float32}
    topk_keys::CUDA.CuVector{UInt64}
    topk_order::CUDA.CuVector{Int32}
    sel_grid::CUDA.CuMatrix{Float32}
    pos_count_buf::CUDA.CuVector{Int32}
    const in_use::Threads.Atomic{Bool}
end

function xfeat_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    height::Int,
    width::Int,
    batch::Int,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return CUDA.device!(model.context.backend.device) do
    wp = 32 * fld(width, 32)
    hp = 32 * fld(height, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("Input image dimensions ($height, $width) must be >= 32×32"))
    w4, h4 = wp ÷ 4, hp ÷ 4
    w8, h8 = wp ÷ 8, hp ÷ 8
    w16, h16 = wp ÷ 16, hp ÷ 16
    w32, h32 = wp ÷ 32, hp ÷ 32
    max_pts = wp * hp
    max_sel = min(max(model.spec.top_k, 1), max_pts)

    norm_x_f32 = CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch)
    norm_x = T === Float32 ? norm_x_f32 : CUDA.CuArray{T,4}(undef, wp, hp, 1, batch)
    feats_raw = CUDA.CuArray{T,4}(undef, w8, h8, 64, batch)
    feats_raw_f32 = T === Float32 ? feats_raw : CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch)
    reliability = CUDA.CuArray{T,4}(undef, w8, h8, 1, batch)
    reliability_f32 = T === Float32 ? reliability : CUDA.CuArray{Float32,4}(undef, w8, h8, 1, batch)
    kp_logits = CUDA.CuArray{T,4}(undef, w8, h8, 65, batch)
    kp_logits_f32 = T === Float32 ? kp_logits : CUDA.CuArray{Float32,4}(undef, w8, h8, 65, batch)

    return XFeatCUDAWorkspace{T}(
        model.context.backend.device,
        height,
        width,
        batch,
        model.spec.top_k,
        CUDA.CuArray{Float32,4}(undef, width, height, 3, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 3, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        norm_x_f32,
        norm_x,
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, 4, batch),
        CUDA.CuArray{T,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        CUDA.CuArray{T,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 1, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        feats_raw,
        feats_raw_f32,
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        reliability,
        reliability_f32,
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, batch),
        kp_logits,
        kp_logits_f32,
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuMatrix{Float32}(undef, 2, max_pts),
        CUDA.CuMatrix{Float32}(undef, 1, max_pts),
        CUDA.CuMatrix{Float32}(undef, 1, max_pts),
        CUDA.CuVector{Float32}(undef, max_pts),
        CUDA.CuVector{UInt64}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2, max_sel),
        CUDA.CuVector{Int32}(undef, 1),
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_cuda_lease(f::F, ws::XFeatCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("XFeatCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

@inline function _run_cuda_conv!(
    out::CUDA.CuArray{T,4},
    x::CUDA.CuArray{T,4},
    layer::XFeatCUDAConvLayer{T};
    relu::Bool,
    pedantic::Bool,
) where {T<:Union{Float32,Float16}}
    return cuda_conv2d!(
        out,
        x,
        layer.weight,
        layer.bias4;
        stride = layer.stride,
        padding = layer.padding,
        relu = relu,
        pedantic = pedantic,
    )
end

function _xfeat_cuda_preprocess!(
    ws::XFeatCUDAWorkspace{T},
    img_gpu::CUDA.CuArray{Float32,4},
)::Tuple{Float32,Float32} where {T<:Union{Float32,Float16}}
    w, h, c, b = size(img_gpu)
    wp = size(ws.norm_x, 1)
    hp = size(ws.norm_x, 2)
    rw = Float32(w / wp)
    rh = Float32(h / hp)

    resized = c == 3 ? ws.resized3 : (c == 1 ? ws.resized1 : CUDA.CuArray{Float32,4}(undef, wp, hp, c, b))
    cuda_resize_bilinear!(resized, img_gpu)
    cuda_channel_mean_instancenorm2d!(ws.norm_x_f32, resized, ws.mean_tmp; eps = 1.0f-5)
    cuda_cast!(ws.norm_x, ws.norm_x_f32)
    return rw, rh
end

function _xfeat_cuda_forward_backbone!(
    ws::XFeatCUDAWorkspace{T},
    weights::XFeatCUDAWeights{T},
)::Nothing where {T<:Union{Float32,Float16}}
    ped = weights.pedantic

    _run_cuda_conv!(ws.b1_0, ws.norm_x, weights.block1[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b1_1, ws.b1_0, weights.block1[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b1_2, ws.b1_1, weights.block1[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b1_3, ws.b1_2, weights.block1[4]; relu = true, pedantic = ped)

    cuda_avgpool2d_4x4_s4!(ws.skip_pool, ws.norm_x)
    cuda_conv2d!(ws.skip_proj, ws.skip_pool, weights.skip1_weight, weights.skip1_bias4; stride = (1, 1), padding = (0, 0), relu = false, pedantic = ped)
    cuda_add!(ws.b1_3, ws.b1_3, ws.skip_proj)

    _run_cuda_conv!(ws.b2_0, ws.b1_3, weights.block2[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b2_1, ws.b2_0, weights.block2[2]; relu = true, pedantic = ped)

    _run_cuda_conv!(ws.b3_0, ws.b2_1, weights.block3[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b3_1, ws.b3_0, weights.block3[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b3_2, ws.b3_1, weights.block3[3]; relu = true, pedantic = ped)

    _run_cuda_conv!(ws.b4_0, ws.b3_2, weights.block4[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b4_1, ws.b4_0, weights.block4[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b4_2, ws.b4_1, weights.block4[3]; relu = true, pedantic = ped)

    _run_cuda_conv!(ws.b5_0, ws.b4_2, weights.block5[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b5_1, ws.b5_0, weights.block5[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b5_2, ws.b5_1, weights.block5[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.b5_3, ws.b5_2, weights.block5[4]; relu = true, pedantic = ped)

    cuda_resize_bilinear!(ws.up4, ws.b4_2)
    cuda_resize_bilinear!(ws.up5, ws.b5_3)
    cuda_add3!(ws.fusion_sum, ws.b3_2, ws.up4, ws.up5)

    _run_cuda_conv!(ws.fusion_0, ws.fusion_sum, weights.block_fusion[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.fusion_1, ws.fusion_0, weights.block_fusion[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.feats_raw, ws.fusion_1, weights.block_fusion[3]; relu = false, pedantic = ped)

    _run_cuda_conv!(ws.hhead_0, ws.feats_raw, weights.heatmap_head[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.hhead_1, ws.hhead_0, weights.heatmap_head[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.reliability, ws.hhead_1, weights.heatmap_head[3]; relu = false, pedantic = ped)

    cuda_pixel_unshuffle_8x8!(ws.unfolded, ws.norm_x)
    _run_cuda_conv!(ws.khead_0, ws.unfolded, weights.keypoint_head[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.khead_1, ws.khead_0, weights.keypoint_head[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.khead_2, ws.khead_1, weights.keypoint_head[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.kp_logits, ws.khead_2, weights.keypoint_head[4]; relu = false, pedantic = ped)

    cuda_cast!(ws.feats_raw_f32, ws.feats_raw)
    cuda_cast!(ws.reliability_f32, ws.reliability)
    cuda_sigmoid!(ws.reliability_f32)
    cuda_cast!(ws.kp_logits_f32, ws.kp_logits)
    return nothing
end

function _normgrid_and_scores_kernel!(
    cand_grid,
    nms_xs,
    nms_ys,
    wm1::Float32,
    hm1::Float32,
    n::Int,
)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds cand_grid[1, i] = 2.0f0 * (Float32(nms_xs[i]) / wm1) - 1.0f0
        @inbounds cand_grid[2, i] = 2.0f0 * (Float32(nms_ys[i]) / hm1) - 1.0f0
    end
    return nothing
end

function _mul_scores_kernel!(scores, kp_probs, rel_probs, n::Int)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds scores[i] = kp_probs[1, i] * rel_probs[1, i]
    end
    return nothing
end

function _gather_sparse_kernel!(
    sel_grid,
    kpts_out,
    scores_out,
    cand_grid,
    nms_xs,
    nms_ys,
    cand_scores,
    order,
    rw::Float32,
    rh::Float32,
    n::Int,
)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds idx = Int(order[i])
        @inbounds sel_grid[1, i] = cand_grid[1, idx]
        @inbounds sel_grid[2, i] = cand_grid[2, idx]
        @inbounds kpts_out[1, i] = Float32(nms_xs[idx]) * rw + 1.0f0
        @inbounds kpts_out[2, i] = Float32(nms_ys[idx]) * rh + 1.0f0
        @inbounds scores_out[i] = cand_scores[idx]
    end
    return nothing
end

function _xfeat_cuda_input_gpu(ws::XFeatCUDAWorkspace, img_in::CUDA.CuArray{Float32,4})
    return _cuda_check_device(img_in, ws.device, "XFeat input tensor")
end

function _xfeat_cuda_input_gpu(ws::XFeatCUDAWorkspace, img_in::Array{Float32,4})
    w_orig, h_orig, c, b = size(img_in)
    if c == 3
        copyto!(ws.img_gpu3, img_in)
        return ws.img_gpu3
    elseif c == 1
        copyto!(ws.img_gpu1, img_in)
        return ws.img_gpu1
    else
        return CUDA.CuArray(img_in)
    end
end

function _xfeat_cuda_sparse_extract(
    ws::XFeatCUDAWorkspace{T},
    weights::XFeatCUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    top_k::Int,
    detection_threshold::Float32,
) where {T<:Union{Float32,Float16}}
    w_orig, h_orig, _, b = size(img_in)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )
    top_k <= ws.top_k || throw(
        DimensionMismatch("Workspace sized for top_k=$(ws.top_k), got $top_k"),
    )

    img_gpu = _xfeat_cuda_input_gpu(ws, img_in)
    rw, rh = _xfeat_cuda_preprocess!(ws, img_gpu)
    _xfeat_cuda_forward_backbone!(ws, weights)

    wp = size(ws.norm_x, 1)
    hp = size(ws.norm_x, 2)

    cuda_l2_normalize_channels!(ws.feats_norm, ws.feats_raw_f32; eps = 1.0f-12)
    cuda_unpack_keypoint_heatmap!(ws.kp_heatmap, ws.kp_logits_f32)

    n_cand = cuda_nms_5x5_ws!(
        ws.nms_xs,
        ws.nms_ys,
        nothing,
        ws.nms_mask,
        ws.nms_offsets,
        ws.kp_heatmap,
        ws.nms_pool,
        1;
        threshold = detection_threshold,
        suppress_origin = true,
    )
    if n_cand == 0 || top_k == 0
        return NeuralFeatures.Features(
            NeuralFeatures.XFeatDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    nms_xs = view(ws.nms_xs, 1:n_cand)
    nms_ys = view(ws.nms_ys, 1:n_cand)
    cand_grid = view(ws.cand_grid, :, 1:n_cand)
    threads = 256
    blocks = cld(n_cand, threads)
    CUDA.@cuda threads = threads blocks = blocks _normgrid_and_scores_kernel!(
        cand_grid,
        nms_xs,
        nms_ys,
        Float32(wp - 1),
        Float32(hp - 1),
        n_cand,
    )

    kp_probs = view(ws.cand_kp_probs, :, 1:n_cand)
    rel_probs = view(ws.cand_rel_probs, :, 1:n_cand)
    cuda_grid_sample_2d!(kp_probs, ws.kp_heatmap, cand_grid, 1; mode = :nearest)
    cuda_grid_sample_2d!(rel_probs, ws.reliability_f32, cand_grid, 1; mode = :bilinear)

    cand_scores = view(ws.cand_scores, 1:n_cand)
    CUDA.@cuda threads = threads blocks = blocks _mul_scores_kernel!(cand_scores, kp_probs, rel_probs, n_cand)

    n_top = cuda_topk_desc!(ws.topk_order, ws.topk_keys, cand_scores, top_k; n = n_cand)
    order = view(ws.topk_order, 1:n_top)
    n_pos = cuda_count_positive_ordered(ws.pos_count_buf, cand_scores, order, n_top)
    if n_pos == 0
        return NeuralFeatures.Features(
            NeuralFeatures.XFeatDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    sel_grid = view(ws.sel_grid, :, 1:n_pos)
    kpts_out = CUDA.CuMatrix{Float32}(undef, 2, n_pos)
    scores_out = CUDA.CuVector{Float32}(undef, n_pos)
    blocks_pos = cld(n_pos, threads)
    CUDA.@cuda threads = threads blocks = blocks_pos _gather_sparse_kernel!(
        sel_grid,
        kpts_out,
        scores_out,
        cand_grid,
        nms_xs,
        nms_ys,
        cand_scores,
        order,
        rw,
        rh,
        n_pos,
    )

    descs_out = CUDA.CuMatrix{Float32}(undef, 64, n_pos)
    cuda_grid_sample_2d!(descs_out, ws.feats_norm, sel_grid, 1; mode = :bicubic)
    cuda_l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)

    return NeuralFeatures.Features(NeuralFeatures.XFeatDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract_xfeat_cuda(
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    w, h, _, b = size(img_in)
    ws = xfeat_cuda_workspace(extractor, h, w, b)
    return _with_cuda_lease(ws) do leased
        _xfeat_cuda_sparse_extract(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function extract_xfeat_cuda!(
    ws::XFeatCUDAWorkspace{T},
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_cuda_lease(ws) do leased
        _xfeat_cuda_sparse_extract(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function match_features_cuda(
    matcher::NeuralFeatures.MutualNearestNeighbors,
    features_a::NeuralFeatures.Features{F},
    features_b::NeuralFeatures.Features{F},
) where {F<:NeuralFeatures.DescriptorFamily}
    size(features_a.descriptors, 1) == size(features_b.descriptors, 1) ||
        throw(DimensionMismatch("descriptor widths differ"))
    dev = if features_a.descriptors isa CUDA.AnyCuArray && features_b.descriptors isa CUDA.AnyCuArray
        d = _cuda_device_id(features_a.descriptors)
        _cuda_check_device(features_b.descriptors, d, "MutualNearestNeighbors second descriptor matrix")
        d
    elseif features_a.descriptors isa CUDA.AnyCuArray
        _cuda_device_id(features_a.descriptors)
    else
        _cuda_device_id(features_b.descriptors)
    end
    return CUDA.device!(dev) do
        da = features_a.descriptors isa CUDA.DenseCuMatrix{Float32} ? features_a.descriptors : CUDA.CuMatrix{Float32}(features_a.descriptors)
        db = features_b.descriptors isa CUDA.DenseCuMatrix{Float32} ? features_b.descriptors : CUDA.CuMatrix{Float32}(features_b.descriptors)
        idx_a, idx_b, scores = cuda_mnn_striped(da, db; min_score = matcher.min_score)
        NeuralFeatures.SparseMatches(idx_a, idx_b, scores)
    end
end

function _gather_matched_coords_kernel!(pts_a, pts_b, kpts_a, kpts_b, idx_a, idx_b, n::Int)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds ia = Int(idx_a[i])
        @inbounds ib = Int(idx_b[i])
        @inbounds pts_a[1, i] = kpts_a[1, ia]
        @inbounds pts_a[2, i] = kpts_a[2, ia]
        @inbounds pts_b[1, i] = kpts_b[1, ib]
        @inbounds pts_b[2, i] = kpts_b[2, ib]
    end
    return nothing
end

function match_images_xfeat_cuda(
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_cuda_context(extractor.context) do
        wa, ha, _, ba = size(img_a)
        wb, hb, _, bb = size(img_b)
        if (wa, ha, ba) == (wb, hb, bb)
            ws = xfeat_cuda_workspace(extractor, ha, wa, ba)
            fa = extract_xfeat_cuda!(ws, extractor, img_a)
            fb = extract_xfeat_cuda!(ws, extractor, img_b)
        else
            fa = extract_xfeat_cuda(extractor, img_a)
            fb = extract_xfeat_cuda(extractor, img_b)
        end
        m = match_features_cuda(NeuralFeatures.MutualNearestNeighbors(; min_score = -1.0f0), fa, fb)
        k = length(m.indices_a)
        if k == 0
            return NeuralFeatures.CoordinateMatches(
                CUDA.CuMatrix{Float32}(undef, 2, 0),
                CUDA.CuMatrix{Float32}(undef, 2, 0),
                CUDA.CuVector{Float32}(undef, 0),
            )
        end
        pts_a = CUDA.CuMatrix{Float32}(undef, 2, k)
        pts_b = CUDA.CuMatrix{Float32}(undef, 2, k)
        threads = 256
        blocks = cld(k, threads)
        CUDA.@cuda threads = threads blocks = blocks _gather_matched_coords_kernel!(
            pts_a,
            pts_b,
            fa.keypoints,
            fb.keypoints,
            m.indices_a,
            m.indices_b,
            k,
        )
        NeuralFeatures.CoordinateMatches(pts_a, pts_b, m.scores)
    end
end

function _gather_dense_cells_kernel!(
    kpts,
    descs,
    feats_raw,
    order,
    w8::Int,
    rw::Float32,
    rh::Float32,
    s_f32::Float32,
    n_sel::Int,
)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n_sel
        @inbounds lin = Int(order[i]) - 1
        iy = fld(lin, w8)
        ix = lin - iy * w8
        @inbounds kpts[1, i] = (Float32(ix * 8) * rw) / s_f32
        @inbounds kpts[2, i] = (Float32(iy * 8) * rh) / s_f32
        ix1 = ix + 1
        iy1 = iy + 1
        @inbounds for d in 1:64
            descs[d, i] = feats_raw[ix1, iy1, d, 1]
        end
    end
    return nothing
end

function _xfeat_cuda_dense_single_scale(
    weights::XFeatCUDAWeights{T},
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    img_gpu::CUDA.CuArray{Float32,4},
    top_k::Int,
    outer_scale::Float64,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    w_orig, h_orig, c, b = size(img_gpu)
    b == 1 || throw(ArgumentError("XFeatStar expects batch size 1, got $b"))
    if top_k <= 0
        return (
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 64, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
    end

    scaled_img = if outer_scale == 1.0
        img_gpu
    else
        ws_dim = floor(Int, w_orig * outer_scale)
        hs_dim = floor(Int, h_orig * outer_scale)
        (ws_dim >= 32 && hs_dim >= 32) || throw(
            ArgumentError("Scaled image size ($hs_dim, $ws_dim) at scale $outer_scale must be >= 32×32"),
        )
        out = CUDA.CuArray{Float32,4}(undef, ws_dim, hs_dim, c, 1)
        scale_f32 = Float32(outer_scale)
        cuda_resize_bilinear!(out, img_gpu; scale_x = scale_f32, scale_y = scale_f32)
        out
    end

    w_s, h_s = size(scaled_img, 1), size(scaled_img, 2)
    dummy_spec = NeuralFeatures.XFeat(; top_k = max(top_k, 1))
    dummy_model = NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}}(
        dummy_spec,
        context,
        weights,
    )
    ws = xfeat_cuda_workspace(dummy_model, h_s, w_s, 1)
    rw, rh = _xfeat_cuda_preprocess!(ws, scaled_img)
    _xfeat_cuda_forward_backbone!(ws, weights)

    w8, h8 = size(ws.feats_raw_f32, 1), size(ws.feats_raw_f32, 2)
    n_cells = w8 * h8
    budget = min(n_cells, top_k)

    rel_flat = vec(view(ws.reliability_f32, :, :, 1, 1))
    order = cuda_topk_desc(rel_flat, budget)
    n_sel = length(order)

    kpts = CUDA.CuMatrix{Float32}(undef, 2, n_sel)
    descs = CUDA.CuMatrix{Float32}(undef, 64, n_sel)
    s_f32 = Float32(outer_scale)
    scales = CUDA.fill(1.0f0 / s_f32, n_sel)

    threads = 256
    blocks = cld(n_sel, threads)
    CUDA.@cuda threads = threads blocks = blocks _gather_dense_cells_kernel!(
        kpts,
        descs,
        ws.feats_raw_f32,
        order,
        w8,
        rw,
        rh,
        s_f32,
        n_sel,
    )
    return kpts, descs, scales
end

function _concat_raw_descs_kernel!(x_in, descs_a, descs_b, idx_a, idx_b, n::Int)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds ia = Int(idx_a[i])
        @inbounds ib = Int(idx_b[i])
        @inbounds for d in 1:64
            x_in[d, i] = descs_a[d, ia]
            x_in[64 + d, i] = descs_b[d, ib]
        end
    end
    return nothing
end

function _fine_expectation_mask_kernel!(
    mask,
    dx_buf,
    dy_buf,
    conf_buf,
    logits,
    conf_thresh::Float32,
    n::Int,
)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        max_l = -Inf32
        @inbounds for c in 1:64
            v = 3.0f0 * logits[c, i]
            if v > max_l
                max_l = v
            end
        end
        sum_e = 0.0f0
        @inbounds for c in 1:64
            sum_e += CUDA.exp(3.0f0 * logits[c, i] - max_l)
        end
        inv_s = 1.0f0 / sum_e
        conf = 0.0f0
        dx_exp = 0.0f0
        dy_exp = 0.0f0
        @inbounds for dy in 0:7, dx in 0:7
            c = 1 + dx + 8 * dy
            p = CUDA.exp(3.0f0 * logits[c, i] - max_l) * inv_s
            if p > conf
                conf = p
            end
            dx_exp += Float32(dx - 4) * p
            dy_exp += Float32(dy - 4) * p
        end
        @inbounds dx_buf[i] = dx_exp
        @inbounds dy_buf[i] = dy_exp
        @inbounds conf_buf[i] = conf
        @inbounds mask[i] = conf > conf_thresh ? Int32(1) : Int32(0)
    end
    return nothing
end

function _scatter_fine_matches_kernel!(
    pts_a,
    pts_b,
    scores_out,
    kpts_a,
    kpts_b,
    scales_a,
    idx_a,
    idx_b,
    dx_buf,
    dy_buf,
    conf_buf,
    mask,
    offsets,
    n::Int,
)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inbounds if mask[i] == Int32(1)
            pos = Int(offsets[i])
            ia = Int(idx_a[i])
            ib = Int(idx_b[i])
            sc = scales_a[ia]
            pts_a[1, pos] = kpts_a[1, ia] + dx_buf[i] * sc + 1.0f0
            pts_a[2, pos] = kpts_a[2, ia] + dy_buf[i] * sc + 1.0f0
            pts_b[1, pos] = kpts_b[1, ib] + 1.0f0
            pts_b[2, pos] = kpts_b[2, ib] + 1.0f0
            scores_out[pos] = conf_buf[i]
        end
    end
    return nothing
end

function match_images_xfeatstar_cuda(
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    img_a_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_cuda_context(matcher.context) do
        a = _xfeat_extract_dense_cuda(matcher, img_a_in)
        b = _xfeat_extract_dense_cuda(matcher, img_b_in)
        _xfeat_match_dense_cuda(matcher, a, b)
    end
end

function _xfeat_extract_dense_cuda(matcher, input)
    weights = matcher.weights
    ctx = matcher.context
    input isa CUDA.AnyCuArray && _cuda_check_device(input, ctx.backend.device, "XFeatStar input tensor")
    img = input isa CUDA.CuArray{Float32,4} ? input : CUDA.CuArray(input)
    if matcher.spec.multiscale
        k1, k2 = NeuralFeatures._xfeat_multiscale_budgets(matcher.spec.top_k)
        k1 == 0 && return _xfeat_cuda_dense_single_scale(weights, ctx, img, k2, 1.3)
        k2 == 0 && return _xfeat_cuda_dense_single_scale(weights, ctx, img, k1, 0.6)
        kpts1, descs1, scales1 = _xfeat_cuda_dense_single_scale(weights, ctx, img, k1, 0.6)
        kpts2, descs2, scales2 = _xfeat_cuda_dense_single_scale(weights, ctx, img, k2, 1.3)
        return hcat(kpts1, kpts2), hcat(descs1, descs2), vcat(scales1, scales2)
    end
    return _xfeat_cuda_dense_single_scale(weights, ctx, img, matcher.spec.top_k, 1.0)
end

function _xfeat_cuda_fine_refine_with_buffers!(
    weights::XFeatCUDAWeights{T},
    kpts_a::CUDA.CuMatrix{Float32},
    descs_a::CUDA.CuMatrix{Float32},
    scales_a::CUDA.CuVector{Float32},
    kpts_b::CUDA.CuMatrix{Float32},
    descs_b::CUDA.CuMatrix{Float32},
    idx_a::CUDA.CuVector{Int32},
    idx_b::CUDA.CuVector{Int32},
    n_matches::Int,
    confidence_threshold::Float32,
    x_in::CUDA.DenseCuMatrix{Float32},
    h1::CUDA.DenseCuMatrix{Float32},
    h2::CUDA.DenseCuMatrix{Float32},
    logits::CUDA.DenseCuMatrix{Float32},
    mask::CUDA.DenseCuVector{Int32},
    dx_buf::CUDA.DenseCuVector{Float32},
    dy_buf::CUDA.DenseCuVector{Float32},
    conf_buf::CUDA.DenseCuVector{Float32},
    offsets::CUDA.DenseCuVector{Int32},
) where {T<:Union{Float32,Float16}}
    if n_matches == 0
        return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
    end

    threads = 256
    blocks = cld(n_matches, threads)
    CUDA.@cuda threads = threads blocks = blocks _concat_raw_descs_kernel!(x_in, descs_a, descs_b, idx_a, idx_b, n_matches)

    ped = weights.pedantic
    cuda_linear!(h1, x_in, weights.fine_matcher_hidden[1].weight, weights.fine_matcher_hidden[1].bias; relu = true, pedantic = ped)
    cuda_linear!(h2, h1, weights.fine_matcher_hidden[2].weight, weights.fine_matcher_hidden[2].bias; relu = true, pedantic = ped)
    cuda_linear!(h1, h2, weights.fine_matcher_hidden[3].weight, weights.fine_matcher_hidden[3].bias; relu = true, pedantic = ped)
    cuda_linear!(h2, h1, weights.fine_matcher_hidden[4].weight, weights.fine_matcher_hidden[4].bias; relu = true, pedantic = ped)
    cuda_linear!(logits, h2, weights.fine_matcher_out.weight, weights.fine_matcher_out.bias; relu = false, pedantic = ped)

    CUDA.@cuda threads = threads blocks = blocks _fine_expectation_mask_kernel!(
        mask,
        dx_buf,
        dy_buf,
        conf_buf,
        logits,
        confidence_threshold,
        n_matches,
    )

    CUDA.cumsum!(offsets, mask)
    m_kept = Int(only(Array(view(offsets, n_matches:n_matches))))
    if m_kept == 0
        return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
    end

    pts_a = CUDA.CuMatrix{Float32}(undef, 2, m_kept)
    pts_b = CUDA.CuMatrix{Float32}(undef, 2, m_kept)
    scores_out = CUDA.CuVector{Float32}(undef, m_kept)
    CUDA.@cuda threads = threads blocks = blocks _scatter_fine_matches_kernel!(
        pts_a,
        pts_b,
        scores_out,
        kpts_a,
        kpts_b,
        scales_a,
        idx_a,
        idx_b,
        dx_buf,
        dy_buf,
        conf_buf,
        mask,
        offsets,
        n_matches,
    )
    return NeuralFeatures.CoordinateMatches(pts_a, pts_b, scores_out)
end

function _xfeat_match_dense_cuda(matcher, a, b)
    kpts_a, descs_a, scales_a = a
    kpts_b, descs_b, _ = b
    idx_a, idx_b, _ = cuda_mnn_striped(descs_a, descs_b; min_score = -1.0f0)
    n_matches = length(idx_a)
    n_matches == 0 && return NeuralFeatures.CoordinateMatches(
        CUDA.CuMatrix{Float32}(undef, 2, 0),
        CUDA.CuMatrix{Float32}(undef, 2, 0),
        CUDA.CuVector{Float32}(undef, 0),
    )
    return _xfeat_cuda_fine_refine_with_buffers!(
        matcher.weights,
        kpts_a,
        descs_a,
        scales_a,
        kpts_b,
        descs_b,
        idx_a,
        idx_b,
        n_matches,
        matcher.spec.confidence_threshold,
        CUDA.CuMatrix{Float32}(undef, 128, n_matches),
        CUDA.CuMatrix{Float32}(undef, 512, n_matches),
        CUDA.CuMatrix{Float32}(undef, 512, n_matches),
        CUDA.CuMatrix{Float32}(undef, 64, n_matches),
        CUDA.CuVector{Int32}(undef, n_matches),
        CUDA.CuVector{Float32}(undef, n_matches),
        CUDA.CuVector{Float32}(undef, n_matches),
        CUDA.CuVector{Float32}(undef, n_matches),
        CUDA.CuVector{Int32}(undef, n_matches),
    )
end

mutable struct XFeatStarCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height::Int
    width::Int
    top_k::Int
    multiscale::Bool
    ws_s1::Union{Nothing,XFeatCUDAWorkspace{T}}
    ws_s2::Union{Nothing,XFeatCUDAWorkspace{T}}
    scaled_s1_1::CUDA.CuArray{Float32,4}
    scaled_s1_3::CUDA.CuArray{Float32,4}
    scaled_s2_1::CUDA.CuArray{Float32,4}
    scaled_s2_3::CUDA.CuArray{Float32,4}
    img_a_1::CUDA.CuArray{Float32,4}
    img_a_3::CUDA.CuArray{Float32,4}
    img_b_1::CUDA.CuArray{Float32,4}
    img_b_3::CUDA.CuArray{Float32,4}
    order_buf::CUDA.CuVector{Int32}
    keys_buf::CUDA.CuVector{UInt64}
    kpts_a::CUDA.CuMatrix{Float32}
    kpts_b::CUDA.CuMatrix{Float32}
    descs_a::CUDA.CuMatrix{Float32}
    descs_b::CUDA.CuMatrix{Float32}
    scales_a::CUDA.CuVector{Float32}
    scales_b::CUDA.CuVector{Float32}
    x_in::CUDA.CuMatrix{Float32}
    h1::CUDA.CuMatrix{Float32}
    h2::CUDA.CuMatrix{Float32}
    logits::CUDA.CuMatrix{Float32}
    mask::CUDA.CuVector{Int32}
    dx_buf::CUDA.CuVector{Float32}
    dy_buf::CUDA.CuVector{Float32}
    conf_buf::CUDA.CuVector{Float32}
    offsets::CUDA.CuVector{Int32}
    const in_use::Threads.Atomic{Bool}
end

@inline function _with_cuda_lease(f::F, ws::XFeatStarCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("XFeatStarCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _xfeatstar_scale_cuda_ws(
    weights::XFeatCUDAWeights{T},
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    w::Int,
    h::Int,
    scale::Float64,
    budget::Int,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    ws_dim = scale == 1.0 ? w : floor(Int, w * scale)
    hs_dim = scale == 1.0 ? h : floor(Int, h * scale)
    if budget <= 0 || ws_dim < 32 || hs_dim < 32
        empty4 = CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0)
        return nothing, empty4, empty4, 0
    end
    dummy_spec = NeuralFeatures.XFeat(; top_k = max(budget, 1))
    dummy_model = NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}}(
        dummy_spec, context, weights,
    )
    ws_scale = xfeat_cuda_workspace(dummy_model, hs_dim, ws_dim, 1)
    n_cells = size(ws_scale.feats_raw_f32, 1) * size(ws_scale.feats_raw_f32, 2)
    s1 = scale == 1.0 ? CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0) : CUDA.CuArray{Float32,4}(undef, ws_dim, hs_dim, 1, 1)
    s3 = scale == 1.0 ? CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0) : CUDA.CuArray{Float32,4}(undef, ws_dim, hs_dim, 3, 1)
    return ws_scale, s1, s3, n_cells
end

function xfeatstar_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    height::Int,
    width::Int,
    batch::Int,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return CUDA.device!(model.context.backend.device) do
    top_k = model.spec.top_k
    multiscale = model.spec.multiscale
    if !multiscale
        ws_s1, s1_1, s1_3, n1 = _xfeatstar_scale_cuda_ws(model.weights, model.context, width, height, 1.0, top_k)
        ws_s2 = nothing
        s2_1 = CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0)
        s2_3 = CUDA.CuArray{Float32,4}(undef, 0, 0, 0, 0)
        n2 = 0
    else
        k1, k2 = NeuralFeatures._xfeat_multiscale_budgets(top_k)
        ws_s1, s1_1, s1_3, n1 = _xfeatstar_scale_cuda_ws(model.weights, model.context, width, height, 0.6, k1)
        ws_s2, s2_1, s2_3, n2 = _xfeatstar_scale_cuda_ws(model.weights, model.context, width, height, 1.3, k2)
    end
    max_cells = max(n1, n2, 1)
    return XFeatStarCUDAWorkspace{T}(
        model.context.backend.device,
        height,
        width,
        top_k,
        multiscale,
        ws_s1,
        ws_s2,
        s1_1,
        s1_3,
        s2_1,
        s2_3,
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 3, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 3, batch),
        CUDA.CuVector{Int32}(undef, max_cells),
        CUDA.CuVector{UInt64}(undef, max_cells),
        CUDA.CuMatrix{Float32}(undef, 2, top_k),
        CUDA.CuMatrix{Float32}(undef, 2, top_k),
        CUDA.CuMatrix{Float32}(undef, 64, top_k),
        CUDA.CuMatrix{Float32}(undef, 64, top_k),
        CUDA.CuVector{Float32}(undef, top_k),
        CUDA.CuVector{Float32}(undef, top_k),
        CUDA.CuMatrix{Float32}(undef, 128, top_k),
        CUDA.CuMatrix{Float32}(undef, 512, top_k),
        CUDA.CuMatrix{Float32}(undef, 512, top_k),
        CUDA.CuMatrix{Float32}(undef, 64, top_k),
        CUDA.CuVector{Int32}(undef, top_k),
        CUDA.CuVector{Float32}(undef, top_k),
        CUDA.CuVector{Float32}(undef, top_k),
        CUDA.CuVector{Float32}(undef, top_k),
        CUDA.CuVector{Int32}(undef, top_k),
        Threads.Atomic{Bool}(false),
    )
    end
end

_xfeatstar_cuda_img_gpu(buf1::CUDA.CuArray{Float32,4}, ::CUDA.CuArray{Float32,4}, img::CUDA.CuArray{Float32,4}) =
    _cuda_check_device(img, _cuda_device_id(buf1), "XFeatStar input tensor")

function _xfeatstar_cuda_img_gpu(buf1::CUDA.CuArray{Float32,4}, buf3::CUDA.CuArray{Float32,4}, img::Array{Float32,4})
    c = size(img, 3)
    if c == 3
        copyto!(buf3, img)
        return buf3
    elseif c == 1
        copyto!(buf1, img)
        return buf1
    end
    return CUDA.CuArray(img)
end

function _xfeat_cuda_dense_single_scale_ws!(
    kpts_out::CUDA.CuMatrix{Float32},
    descs_out::CUDA.CuMatrix{Float32},
    scales_out::CUDA.CuVector{Float32},
    col_offset::Int,
    order_buf::CUDA.CuVector{Int32},
    keys_buf::CUDA.CuVector{UInt64},
    ws_scale::Union{Nothing,XFeatCUDAWorkspace{T}},
    scaled_1::CUDA.CuArray{Float32,4},
    scaled_3::CUDA.CuArray{Float32,4},
    weights::XFeatCUDAWeights{T},
    img_gpu::CUDA.CuArray{Float32,4},
    top_k::Int,
    outer_scale::Float64,
)::Int where {T<:Union{Float32,Float16}}
    w_orig, h_orig, c, b = size(img_gpu)
    b == 1 || throw(ArgumentError("XFeatStar expects batch size 1, got $b"))
    top_k <= 0 && return 0

    ws_dim = outer_scale == 1.0 ? w_orig : floor(Int, w_orig * outer_scale)
    hs_dim = outer_scale == 1.0 ? h_orig : floor(Int, h_orig * outer_scale)
    (ws_dim >= 32 && hs_dim >= 32) || throw(
        ArgumentError("Scaled image size ($hs_dim, $ws_dim) at scale $outer_scale must be >= 32×32"),
    )
    ws_scale === nothing && error("XFeatStarCUDAWorkspace scale buffer missing for scale $outer_scale")

    scaled_img = if outer_scale == 1.0
        img_gpu
    else
        out = c == 1 ? scaled_1 : (c == 3 ? scaled_3 : CUDA.CuArray{Float32,4}(undef, ws_dim, hs_dim, c, 1))
        scale_f32 = Float32(outer_scale)
        cuda_resize_bilinear!(out, img_gpu; scale_x = scale_f32, scale_y = scale_f32)
        out
    end

    rw, rh = _xfeat_cuda_preprocess!(ws_scale, scaled_img)
    _xfeat_cuda_forward_backbone!(ws_scale, weights)

    w8, h8 = size(ws_scale.feats_raw_f32, 1), size(ws_scale.feats_raw_f32, 2)
    n_cells = w8 * h8
    budget = min(n_cells, top_k)

    rel_flat = vec(view(ws_scale.reliability_f32, :, :, 1, 1))
    n_sel = cuda_topk_desc!(order_buf, keys_buf, rel_flat, budget; n = n_cells)
    n_sel == 0 && return 0

    s_f32 = Float32(outer_scale)
    kpts_v = view(kpts_out, :, (col_offset + 1):(col_offset + n_sel))
    descs_v = view(descs_out, :, (col_offset + 1):(col_offset + n_sel))
    fill!(view(scales_out, (col_offset + 1):(col_offset + n_sel)), 1.0f0 / s_f32)

    threads = 256
    blocks = cld(n_sel, threads)
    CUDA.@cuda threads = threads blocks = blocks _gather_dense_cells_kernel!(
        kpts_v,
        descs_v,
        ws_scale.feats_raw_f32,
        order_buf,
        w8,
        rw,
        rh,
        s_f32,
        n_sel,
    )
    return n_sel
end

function _xfeat_extract_dense_cuda_ws!(
    ws::XFeatStarCUDAWorkspace{T},
    kpts_out::CUDA.CuMatrix{Float32},
    descs_out::CUDA.CuMatrix{Float32},
    scales_out::CUDA.CuVector{Float32},
    weights::XFeatCUDAWeights{T},
    img_gpu::CUDA.CuArray{Float32,4},
    top_k::Int,
    multiscale::Bool,
)::Int where {T<:Union{Float32,Float16}}
    if !multiscale
        return _xfeat_cuda_dense_single_scale_ws!(
            kpts_out, descs_out, scales_out, 0, ws.order_buf, ws.keys_buf,
            ws.ws_s1, ws.scaled_s1_1, ws.scaled_s1_3, weights, img_gpu, top_k, 1.0,
        )
    end
    k1, k2 = NeuralFeatures._xfeat_multiscale_budgets(top_k)
    n1 = k1 == 0 ? 0 : _xfeat_cuda_dense_single_scale_ws!(
        kpts_out, descs_out, scales_out, 0, ws.order_buf, ws.keys_buf,
        ws.ws_s1, ws.scaled_s1_1, ws.scaled_s1_3, weights, img_gpu, k1, 0.6,
    )
    n2 = k2 == 0 ? 0 : _xfeat_cuda_dense_single_scale_ws!(
        kpts_out, descs_out, scales_out, n1, ws.order_buf, ws.keys_buf,
        ws.ws_s2, ws.scaled_s2_1, ws.scaled_s2_3, weights, img_gpu, k2, 1.3,
    )
    return n1 + n2
end

function match_images_xfeatstar_cuda!(
    ws::XFeatStarCUDAWorkspace{T},
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights{T}},
    img_a_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a_in)
    wb, hb, _, bb = size(img_b_in)
    (ha == ws.height && wa == ws.width && hb == ws.height && wb == ws.width) || throw(
        DimensionMismatch("XFeatStar workspace requires both images to have shape ($(ws.height), $(ws.width))"),
    )
    (ba == 1 && bb == 1) || throw(ArgumentError("XFeatStar workspace requires single-image batches"))
    matcher.spec.multiscale == ws.multiscale || throw(ArgumentError(
        "XFeatStar workspace multiscale=$(ws.multiscale) does not match matcher multiscale=$(matcher.spec.multiscale)",
    ))
    matcher.spec.top_k <= ws.top_k || throw(DimensionMismatch(
        "XFeatStar workspace sized for top_k=$(ws.top_k), got $(matcher.spec.top_k)",
    ))

    return _with_cuda_lease(ws) do leased
        img_a = _xfeatstar_cuda_img_gpu(leased.img_a_1, leased.img_a_3, img_a_in)
        img_b = _xfeatstar_cuda_img_gpu(leased.img_b_1, leased.img_b_3, img_b_in)
        na = _xfeat_extract_dense_cuda_ws!(
            leased,
            leased.kpts_a,
            leased.descs_a,
            leased.scales_a,
            matcher.weights,
            img_a,
            matcher.spec.top_k,
            matcher.spec.multiscale,
        )
        nb = _xfeat_extract_dense_cuda_ws!(
            leased,
            leased.kpts_b,
            leased.descs_b,
            leased.scales_b,
            matcher.weights,
            img_b,
            matcher.spec.top_k,
            matcher.spec.multiscale,
        )
        (na == 0 || nb == 0) && return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
        idx_a, idx_b, _ = cuda_mnn_striped(
            view(leased.descs_a, :, 1:na),
            view(leased.descs_b, :, 1:nb);
            min_score = -1.0f0,
        )
        n_matches = length(idx_a)
        n_matches == 0 && return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
        return _xfeat_cuda_fine_refine_with_buffers!(
            matcher.weights,
            leased.kpts_a,
            leased.descs_a,
            leased.scales_a,
            leased.kpts_b,
            leased.descs_b,
            idx_a,
            idx_b,
            n_matches,
            matcher.spec.confidence_threshold,
            view(leased.x_in, :, 1:n_matches),
            view(leased.h1, :, 1:n_matches),
            view(leased.h2, :, 1:n_matches),
            view(leased.logits, :, 1:n_matches),
            view(leased.mask, 1:n_matches),
            view(leased.dx_buf, 1:n_matches),
            view(leased.dy_buf, 1:n_matches),
            view(leased.conf_buf, 1:n_matches),
            view(leased.offsets, 1:n_matches),
        )
    end
end
