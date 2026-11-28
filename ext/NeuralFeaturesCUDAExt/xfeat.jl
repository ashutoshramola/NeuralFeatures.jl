struct XFeatCUDAConvLayer
    weight::CUDA.CuArray{Float32,4}
    bias4::CUDA.CuArray{Float32,4}
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct XFeatCUDALinearLayer
    weight::CUDA.CuMatrix{Float32}
    bias::CUDA.CuVector{Float32}
end

struct XFeatCUDAWeights
    block1::NTuple{4,XFeatCUDAConvLayer}
    skip1_weight::CUDA.CuArray{Float32,4}
    skip1_bias4::CUDA.CuArray{Float32,4}
    block2::NTuple{2,XFeatCUDAConvLayer}
    block3::NTuple{3,XFeatCUDAConvLayer}
    block4::NTuple{3,XFeatCUDAConvLayer}
    block5::NTuple{4,XFeatCUDAConvLayer}
    block_fusion::NTuple{3,XFeatCUDAConvLayer}
    heatmap_head::NTuple{3,XFeatCUDAConvLayer}
    keypoint_head::NTuple{4,XFeatCUDAConvLayer}
    fine_matcher_hidden::NTuple{4,XFeatCUDALinearLayer}
    fine_matcher_out::XFeatCUDALinearLayer
    pedantic::Bool
end

function _to_cuda_conv(layer::NeuralFeatures.FoldedConvLayer)
    cout = length(layer.bias)
    b4 = CUDA.CuArray(reshape(layer.bias, 1, 1, cout, 1))
    return XFeatCUDAConvLayer(CUDA.CuArray(layer.weight), b4, layer.stride, layer.padding)
end

function _to_cuda_linear(layer::NeuralFeatures.FoldedLinearLayer)
    return XFeatCUDALinearLayer(CUDA.CuMatrix(layer.weight), CUDA.CuVector(layer.bias))
end

function _to_cuda_weights(cpu::NeuralFeatures.XFeatCPUWeights; pedantic::Bool = true)::XFeatCUDAWeights
    skip1_b4 = CUDA.CuArray(reshape(cpu.skip1_bias, 1, 1, length(cpu.skip1_bias), 1))
    return XFeatCUDAWeights(
        map(_to_cuda_conv, cpu.block1),
        CUDA.CuArray(cpu.skip1_weight),
        skip1_b4,
        map(_to_cuda_conv, cpu.block2),
        map(_to_cuda_conv, cpu.block3),
        map(_to_cuda_conv, cpu.block4),
        map(_to_cuda_conv, cpu.block5),
        map(_to_cuda_conv, cpu.block_fusion),
        map(_to_cuda_conv, cpu.heatmap_head),
        map(_to_cuda_conv, cpu.keypoint_head),
        map(_to_cuda_linear, cpu.fine_matcher_hidden),
        _to_cuda_linear(cpu.fine_matcher_out),
        pedantic,
    )
end

function _select_cuda_device!(ctx::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend})
    CUDA.functional() || error("CUDA is not functional on this host.")
    cuDNN.functional() || error("cuDNN is not functional on this host.")
    CUDA.device!(ctx.backend.device)
    return nothing
end

function prepare_xfeat_cuda(
    spec::NeuralFeatures.XFeat,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.XFeatCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    _select_cuda_device!(context)
    pedantic = P === NeuralFeatures.FP32
    weights = _to_cuda_weights(cpu_weights; pedantic = pedantic)
    return NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights}(
        spec,
        context,
        weights,
    )
end

function prepare_xfeatstar_cuda(
    spec::NeuralFeatures.XFeatStar,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.XFeatCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    _select_cuda_device!(context)
    pedantic = P === NeuralFeatures.FP32
    weights = _to_cuda_weights(cpu_weights; pedantic = pedantic)
    return NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights}(
        spec,
        context,
        weights,
    )
end

mutable struct XFeatCUDAWorkspace <: NeuralFeatures.AbstractWorkspace
    device::Int
    height::Int
    width::Int
    batch::Int
    top_k::Int
    resized3::CUDA.CuArray{Float32,4}
    resized1::CUDA.CuArray{Float32,4}
    mean_tmp::CUDA.CuArray{Float32,4}
    norm_x::CUDA.CuArray{Float32,4}
    unfolded::CUDA.CuArray{Float32,4}
    b1_0::CUDA.CuArray{Float32,4}
    b1_1::CUDA.CuArray{Float32,4}
    b1_2::CUDA.CuArray{Float32,4}
    b1_3::CUDA.CuArray{Float32,4}
    skip_pool::CUDA.CuArray{Float32,4}
    skip_proj::CUDA.CuArray{Float32,4}
    b2_0::CUDA.CuArray{Float32,4}
    b2_1::CUDA.CuArray{Float32,4}
    b3_0::CUDA.CuArray{Float32,4}
    b3_1::CUDA.CuArray{Float32,4}
    b3_2::CUDA.CuArray{Float32,4}
    b4_0::CUDA.CuArray{Float32,4}
    b4_1::CUDA.CuArray{Float32,4}
    b4_2::CUDA.CuArray{Float32,4}
    b5_0::CUDA.CuArray{Float32,4}
    b5_1::CUDA.CuArray{Float32,4}
    b5_2::CUDA.CuArray{Float32,4}
    b5_3::CUDA.CuArray{Float32,4}
    up4::CUDA.CuArray{Float32,4}
    up5::CUDA.CuArray{Float32,4}
    fusion_sum::CUDA.CuArray{Float32,4}
    fusion_0::CUDA.CuArray{Float32,4}
    fusion_1::CUDA.CuArray{Float32,4}
    feats_raw::CUDA.CuArray{Float32,4}
    feats_norm::CUDA.CuArray{Float32,4}
    hhead_0::CUDA.CuArray{Float32,4}
    hhead_1::CUDA.CuArray{Float32,4}
    reliability::CUDA.CuArray{Float32,4}
    khead_0::CUDA.CuArray{Float32,4}
    khead_1::CUDA.CuArray{Float32,4}
    khead_2::CUDA.CuArray{Float32,4}
    kp_logits::CUDA.CuArray{Float32,4}
    kp_heatmap::CUDA.CuArray{Float32,4}
    nms_pool::CUDA.CuArray{Float32,4}
    const in_use::Threads.Atomic{Bool}
end

function xfeat_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights},
    height::Int,
    width::Int,
    batch::Int,
) where {P<:NeuralFeatures.AbstractPrecision}
    CUDA.device!(model.context.backend.device)
    wp = 32 * fld(width, 32)
    hp = 32 * fld(height, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("Input image dimensions ($height, $width) must be >= 32×32"))
    w4, h4 = wp ÷ 4, hp ÷ 4
    w8, h8 = wp ÷ 8, hp ÷ 8
    w16, h16 = wp ÷ 16, hp ÷ 16
    w32, h32 = wp ÷ 32, hp ÷ 32

    return XFeatCUDAWorkspace(
        model.context.backend.device,
        height,
        width,
        batch,
        model.spec.top_k,
        CUDA.CuArray{Float32,4}(undef, wp, hp, 3, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 4, batch),
        CUDA.CuArray{Float32,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        CUDA.CuArray{Float32,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        CUDA.CuArray{Float32,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{Float32,4}(undef, w4, h4, 1, batch),
        CUDA.CuArray{Float32,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{Float32,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{Float32,4}(undef, w4, h4, 24, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w16, h16, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{Float32,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{Float32,4}(undef, w32, h32, 128, batch),
        CUDA.CuArray{Float32,4}(undef, w32, h32, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 1, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 64, batch),
        CUDA.CuArray{Float32,4}(undef, w8, h8, 65, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_cuda_lease(f::F, ws::XFeatCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("XFeatCUDAWorkspace is already leased by another active call."))
    end
    try
        CUDA.device!(ws.device)
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

@inline function _run_cuda_conv!(
    out::CUDA.CuArray{Float32,4},
    x::CUDA.CuArray{Float32,4},
    layer::XFeatCUDAConvLayer;
    relu::Bool,
    pedantic::Bool,
)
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

function _xfeat_cuda_preprocess!(ws::XFeatCUDAWorkspace, img_gpu::CUDA.CuArray{Float32,4})::Tuple{Float32,Float32}
    w, h, c, b = size(img_gpu)
    wp = size(ws.norm_x, 1)
    hp = size(ws.norm_x, 2)
    rw = Float32(w / wp)
    rh = Float32(h / hp)

    resized = c == 3 ? ws.resized3 : (c == 1 ? ws.resized1 : CUDA.CuArray{Float32,4}(undef, wp, hp, c, b))
    cuda_resize_bilinear!(resized, img_gpu)
    cuda_channel_mean_instancenorm2d!(ws.norm_x, resized, ws.mean_tmp; eps = 1.0f-5)
    return rw, rh
end

function _xfeat_cuda_forward_backbone!(ws::XFeatCUDAWorkspace, weights::XFeatCUDAWeights)::Nothing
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
    cuda_sigmoid!(ws.reliability)

    cuda_pixel_unshuffle_8x8!(ws.unfolded, ws.norm_x)
    _run_cuda_conv!(ws.khead_0, ws.unfolded, weights.keypoint_head[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.khead_1, ws.khead_0, weights.keypoint_head[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.khead_2, ws.khead_1, weights.keypoint_head[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.kp_logits, ws.khead_2, weights.keypoint_head[4]; relu = false, pedantic = ped)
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

function _xfeat_cuda_sparse_extract(
    ws::XFeatCUDAWorkspace,
    weights::XFeatCUDAWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    detection_threshold::Float32,
)
    w_orig, h_orig, _, b = size(img_whcb)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )

    img_gpu = CUDA.CuArray(img_whcb)
    rw, rh = _xfeat_cuda_preprocess!(ws, img_gpu)
    _xfeat_cuda_forward_backbone!(ws, weights)

    wp = size(ws.norm_x, 1)
    hp = size(ws.norm_x, 2)

    cuda_l2_normalize_channels!(ws.feats_norm, ws.feats_raw; eps = 1.0f-12)
    cuda_unpack_keypoint_heatmap!(ws.kp_heatmap, ws.kp_logits)

    nms_xs, nms_ys, _ = cuda_nms_5x5!(
        ws.kp_heatmap,
        ws.nms_pool,
        1;
        threshold = detection_threshold,
        suppress_origin = true,
    )
    n_cand = length(nms_xs)
    if n_cand == 0
        return NeuralFeatures.Features(
            NeuralFeatures.XFeatDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    cand_grid = CUDA.CuMatrix{Float32}(undef, 2, n_cand)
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

    kp_probs = CUDA.CuMatrix{Float32}(undef, 1, n_cand)
    rel_probs = CUDA.CuMatrix{Float32}(undef, 1, n_cand)
    cuda_grid_sample_2d!(kp_probs, ws.kp_heatmap, cand_grid, 1; mode = :nearest)
    cuda_grid_sample_2d!(rel_probs, ws.reliability, cand_grid, 1; mode = :bilinear)

    cand_scores = CUDA.CuVector{Float32}(undef, n_cand)
    CUDA.@cuda threads = threads blocks = blocks _mul_scores_kernel!(cand_scores, kp_probs, rel_probs, n_cand)

    order = cuda_topk_desc(cand_scores, top_k)
    n_top = length(order)
    # Filter strictly positive scores using device mask sum (safe under allowscalar(false))
    ordered_scores = cand_scores[order]
    n_pos = Int(CUDA.sum(ordered_scores .> 0.0f0))
    if n_pos == 0
        return NeuralFeatures.Features(
            NeuralFeatures.XFeatDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    sel_grid = CUDA.CuMatrix{Float32}(undef, 2, n_pos)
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
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights},
    img_whcb::Array{Float32,4},
) where {P<:NeuralFeatures.AbstractPrecision}
    w, h, _, b = size(img_whcb)
    ws = xfeat_cuda_workspace(extractor, h, w, b)
    return _with_cuda_lease(ws) do leased
        _xfeat_cuda_sparse_extract(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function extract_xfeat_cuda!(
    ws::XFeatCUDAWorkspace,
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights},
    img_whcb::Array{Float32,4},
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_lease(ws) do leased
        _xfeat_cuda_sparse_extract(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function match_features_cuda(
    matcher::NeuralFeatures.MutualNearestNeighbors,
    features_a::NeuralFeatures.Features{NeuralFeatures.XFeatDescriptor},
    features_b::NeuralFeatures.Features{NeuralFeatures.XFeatDescriptor},
)
    da = features_a.descriptors isa CUDA.CuMatrix{Float32} ? features_a.descriptors : CUDA.CuMatrix{Float32}(features_a.descriptors)
    db = features_b.descriptors isa CUDA.CuMatrix{Float32} ? features_b.descriptors : CUDA.CuMatrix{Float32}(features_b.descriptors)
    idx_a, idx_b, scores = cuda_mnn_striped(da, db; min_score = matcher.min_score)
    return NeuralFeatures.SparseMatches(idx_a, idx_b, scores)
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
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights},
    img_a::Array{Float32,4},
    img_b::Array{Float32,4},
) where {P<:NeuralFeatures.AbstractPrecision}
    fa = extract_xfeat_cuda(extractor, img_a)
    fb = extract_xfeat_cuda(extractor, img_b)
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
    return NeuralFeatures.CoordinateMatches(pts_a, pts_b, m.scores)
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
    weights::XFeatCUDAWeights,
    device::Int,
    img_gpu::CUDA.CuArray{Float32,4},
    top_k::Int,
    outer_scale::Float64,
)
    w_orig, h_orig, c, b = size(img_gpu)
    b == 1 || throw(ArgumentError("XFeatStar expects batch size 1, got $b"))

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
    dummy_ctx = NeuralFeatures.InferenceContext(NeuralFeatures.CUDABackend(; device = device); precision = NeuralFeatures.FP32())
    dummy_model = NeuralFeatures.PreparedModel{NeuralFeatures.XFeat,NeuralFeatures.CUDABackend,NeuralFeatures.FP32,XFeatCUDAWeights}(
        dummy_spec,
        dummy_ctx,
        weights,
    )
    ws = xfeat_cuda_workspace(dummy_model, h_s, w_s, 1)
    rw, rh = _xfeat_cuda_preprocess!(ws, scaled_img)
    _xfeat_cuda_forward_backbone!(ws, weights)

    w8, h8 = size(ws.feats_raw, 1), size(ws.feats_raw, 2)
    n_cells = w8 * h8
    budget = top_k < 1 ? n_cells : min(n_cells, top_k)

    rel_flat = vec(view(ws.reliability, :, :, 1, 1))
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
        ws.feats_raw,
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
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.XFeatStar,NeuralFeatures.CUDABackend,P,XFeatCUDAWeights},
    img_a_cpu::Array{Float32,4},
    img_b_cpu::Array{Float32,4},
) where {P<:NeuralFeatures.AbstractPrecision}
    _select_cuda_device!(matcher.context)
    weights = matcher.weights
    dev = matcher.context.backend.device
    img_a = CUDA.CuArray(img_a_cpu)
    img_b = CUDA.CuArray(img_b_cpu)

    kpts_a, descs_a, scales_a = if matcher.spec.multiscale
        k1 = trunc(Int, matcher.spec.top_k * 0.20)
        k2 = trunc(Int, matcher.spec.top_k * 0.80)
        ka1, da1, sa1 = _xfeat_cuda_dense_single_scale(weights, dev, img_a, k1, 0.6)
        ka2, da2, sa2 = _xfeat_cuda_dense_single_scale(weights, dev, img_a, k2, 1.3)
        (hcat(ka1, ka2), hcat(da1, da2), vcat(sa1, sa2))
    else
        _xfeat_cuda_dense_single_scale(weights, dev, img_a, matcher.spec.top_k, 1.0)
    end

    kpts_b, descs_b, _ = if matcher.spec.multiscale
        k1 = trunc(Int, matcher.spec.top_k * 0.20)
        k2 = trunc(Int, matcher.spec.top_k * 0.80)
        kb1, db1, _ = _xfeat_cuda_dense_single_scale(weights, dev, img_b, k1, 0.6)
        kb2, db2, _ = _xfeat_cuda_dense_single_scale(weights, dev, img_b, k2, 1.3)
        (hcat(kb1, kb2), hcat(db1, db2), nothing)
    else
        _xfeat_cuda_dense_single_scale(weights, dev, img_b, matcher.spec.top_k, 1.0)
    end

    idx_a, idx_b, _ = cuda_mnn_striped(descs_a, descs_b; min_score = -1.0f0)
    n_matches = length(idx_a)
    if n_matches == 0
        return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
    end

    threads = 256
    blocks = cld(n_matches, threads)
    x_in = CUDA.CuMatrix{Float32}(undef, 128, n_matches)
    CUDA.@cuda threads = threads blocks = blocks _concat_raw_descs_kernel!(x_in, descs_a, descs_b, idx_a, idx_b, n_matches)

    ped = weights.pedantic
    h1 = CUDA.CuMatrix{Float32}(undef, 512, n_matches)
    h2 = CUDA.CuMatrix{Float32}(undef, 512, n_matches)
    cuda_linear!(h1, x_in, weights.fine_matcher_hidden[1].weight, weights.fine_matcher_hidden[1].bias; relu = true, pedantic = ped)
    cuda_linear!(h2, h1, weights.fine_matcher_hidden[2].weight, weights.fine_matcher_hidden[2].bias; relu = true, pedantic = ped)
    cuda_linear!(h1, h2, weights.fine_matcher_hidden[3].weight, weights.fine_matcher_hidden[3].bias; relu = true, pedantic = ped)
    cuda_linear!(h2, h1, weights.fine_matcher_hidden[4].weight, weights.fine_matcher_hidden[4].bias; relu = true, pedantic = ped)

    logits = CUDA.CuMatrix{Float32}(undef, 64, n_matches)
    cuda_linear!(logits, h2, weights.fine_matcher_out.weight, weights.fine_matcher_out.bias; relu = false, pedantic = ped)

    mask = CUDA.CuVector{Int32}(undef, n_matches)
    dx_buf = CUDA.CuVector{Float32}(undef, n_matches)
    dy_buf = CUDA.CuVector{Float32}(undef, n_matches)
    conf_buf = CUDA.CuVector{Float32}(undef, n_matches)
    CUDA.@cuda threads = threads blocks = blocks _fine_expectation_mask_kernel!(
        mask,
        dx_buf,
        dy_buf,
        conf_buf,
        logits,
        matcher.spec.confidence_threshold,
        n_matches,
    )

    offsets = CUDA.cumsum(mask)
    m_kept = Int(Array(view(offsets, n_matches:n_matches))[1])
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
