struct SuperPointCUDAWeights{T<:Union{Float32,Float16}}
    conv1a::XFeatCUDAConvLayer{T}
    conv1b::XFeatCUDAConvLayer{T}
    conv2a::XFeatCUDAConvLayer{T}
    conv2b::XFeatCUDAConvLayer{T}
    conv3a::XFeatCUDAConvLayer{T}
    conv3b::XFeatCUDAConvLayer{T}
    conv4a::XFeatCUDAConvLayer{T}
    conv4b::XFeatCUDAConvLayer{T}
    convPa::XFeatCUDAConvLayer{T}
    convPb::XFeatCUDAConvLayer{T}
    convDa::XFeatCUDAConvLayer{T}
    convDb::XFeatCUDAConvLayer{T}
    pedantic::Bool
end

function _to_superpoint_cuda_weights(
    cpu::NeuralFeatures.SuperPointCPUWeights,
    ::Type{T};
    pedantic::Bool,
)::SuperPointCUDAWeights{T} where {T<:Union{Float32,Float16}}
    conv = layer -> _to_cuda_conv(layer, T)
    return SuperPointCUDAWeights{T}(
        conv(cpu.conv1a),
        conv(cpu.conv1b),
        conv(cpu.conv2a),
        conv(cpu.conv2b),
        conv(cpu.conv3a),
        conv(cpu.conv3b),
        conv(cpu.conv4a),
        conv(cpu.conv4b),
        conv(cpu.convPa),
        conv(cpu.convPb),
        conv(cpu.convDa),
        conv(cpu.convDb),
        pedantic,
    )
end

function prepare_superpoint_cuda(
    spec::NeuralFeatures.SuperPoint,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.SuperPointCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_superpoint_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{
            NeuralFeatures.SuperPoint,
            NeuralFeatures.CUDABackend,
            P,
            SuperPointCUDAWeights{T},
        }(
            spec,
            context,
            weights,
        )
    end
end

mutable struct SuperPointCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height::Int
    width::Int
    batch::Int
    max_keypoints::Int
    img_gpu3::CUDA.CuArray{Float32,4}
    img_gpu1::CUDA.CuArray{Float32,4}
    gray::CUDA.CuArray{T,4}
    e1a::CUDA.CuArray{T,4}
    e1b::CUDA.CuArray{T,4}
    p1::CUDA.CuArray{T,4}
    e2a::CUDA.CuArray{T,4}
    e2b::CUDA.CuArray{T,4}
    p2::CUDA.CuArray{T,4}
    e3a::CUDA.CuArray{T,4}
    e3b::CUDA.CuArray{T,4}
    p3::CUDA.CuArray{T,4}
    e4a::CUDA.CuArray{T,4}
    e4b::CUDA.CuArray{T,4}
    pa::CUDA.CuArray{T,4}
    det_logits::CUDA.CuArray{T,4}
    det_logits_f32::CUDA.CuArray{Float32,4}
    det_heatmap::CUDA.CuArray{Float32,4}
    nms_pool::CUDA.CuArray{Float32,4}
    nms_mask::CUDA.CuArray{Float32,4}
    nms_supp::CUDA.CuArray{Float32,4}
    nms_blocked::CUDA.CuArray{UInt8,4}
    da::CUDA.CuArray{T,4}
    desc_raw::CUDA.CuArray{T,4}
    desc_raw_f32::CUDA.CuArray{Float32,4}
    desc_map::CUDA.CuArray{Float32,4}
    cand_mask::CUDA.CuVector{Int32}
    cand_offsets::CUDA.CuVector{Int32}
    cand_xs::CUDA.CuVector{Int32}
    cand_ys::CUDA.CuVector{Int32}
    cand_scores::CUDA.CuVector{Float32}
    topk_keys::CUDA.CuVector{UInt64}
    topk_order::CUDA.CuVector{Int32}
    sel_grid::CUDA.CuMatrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function superpoint_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.SuperPoint,NeuralFeatures.CUDABackend,P,SuperPointCUDAWeights{T}},
    height::Int,
    width::Int,
    batch::Int,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    height >= 8 && width >= 8 || throw(ArgumentError("SuperPoint requires height and width >= 8, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("SuperPoint batch > 1 is not yet enabled (got batch=$batch)"))
    CUDA.device!(model.context.backend.device) do
    w2, h2 = width ÷ 2, height ÷ 2
    w4, h4 = w2 ÷ 2, h2 ÷ 2
    w8, h8 = w4 ÷ 2, h4 ÷ 2
    wdet, hdet = 8 * w8, 8 * h8
    max_pts = wdet * hdet
    max_sel = min(model.spec.max_keypoints, max_pts)

    det_logits = CUDA.CuArray{T,4}(undef, w8, h8, 65, batch)
    det_logits_f32 = T === Float32 ? det_logits : CUDA.CuArray{Float32,4}(undef, w8, h8, 65, batch)
    desc_raw = CUDA.CuArray{T,4}(undef, w8, h8, 256, batch)
    desc_raw_f32 = T === Float32 ? desc_raw : CUDA.CuArray{Float32,4}(undef, w8, h8, 256, batch)

    return SuperPointCUDAWorkspace{T}(
        model.context.backend.device,
        height,
        width,
        batch,
        model.spec.max_keypoints,
        CUDA.CuArray{Float32,4}(undef, width, height, 3, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{T,4}(undef, width, height, 1, batch),
        CUDA.CuArray{T,4}(undef, width, height, 64, batch),
        CUDA.CuArray{T,4}(undef, width, height, 64, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, 64, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, 64, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, 64, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 64, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 128, batch),
        CUDA.CuArray{T,4}(undef, w4, h4, 128, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 128, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 128, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 128, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 256, batch),
        det_logits,
        det_logits_f32,
        CUDA.CuArray{Float32,4}(undef, wdet, hdet, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wdet, hdet, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wdet, hdet, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wdet, hdet, 1, batch),
        CUDA.CuArray{UInt8,4}(undef, wdet, hdet, 1, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 256, batch),
        desc_raw,
        desc_raw_f32,
        CUDA.CuArray{Float32,4}(undef, w8, h8, 256, batch),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Float32}(undef, max_pts),
        CUDA.CuVector{UInt64}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2, max_sel),
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_sp_cuda_lease(f::F, ws::SuperPointCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("SuperPointCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _sp_init_nms_mask_kernel!(mask, heat, pool)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds mask[i] = ifelse(heat[i] == pool[i], 1.0f0, 0.0f0)
    end
    return nothing
end

function _sp_nms_suppress_kernel!(blocked, supp, pool, heat)
    i = _cuda_operator_index()
    if i <= length(supp)
        @inbounds begin
            is_b = pool[i] > 0.0f0
            blocked[i] = UInt8(is_b)
            supp[i] = ifelse(is_b, 0.0f0, heat[i])
        end
    end
    return nothing
end

function _sp_nms_update_kernel!(mask, blocked, supp, pool)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds if blocked[i] == UInt8(0) && supp[i] == pool[i]
            mask[i] = 1.0f0
        end
    end
    return nothing
end

function _sp_apply_nms_border_kernel!(heat, mask, w::Int, h::Int, pad::Int, use_nms::Bool)
    i = _cuda_operator_index()
    total = w * h
    if i <= total
        row, col = divrem(i - 1, w)
        x, y = col + 1, row + 1
        @inbounds begin
            in_border = pad > 0 && (x <= pad || x > w - pad || y <= pad || y > h - pad)
            if in_border
                heat[i] = -1.0f0
            elseif use_nms && mask[i] == 0.0f0
                heat[i] = 0.0f0
            end
        end
    end
    return nothing
end

function _sp_cand_mask_kernel!(mask, heat, threshold::Float32)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds mask[i] = Int32(heat[i] > threshold)
    end
    return nothing
end

function _sp_cand_scatter_kernel!(xs, ys, scores, mask, offsets, heat, w::Int)
    i = _cuda_operator_index()
    if i <= length(mask) && (@inbounds mask[i] != 0)
        row, col = divrem(i - 1, w)
        @inbounds begin
            j = offsets[i]
            xs[j] = Int32(col)
            ys[j] = Int32(row)
            scores[j] = heat[i]
        end
    end
    return nothing
end

function _sp_gather_kpts_kernel!(
    sel_grid,
    kpts_out,
    scores_out,
    cand_xs,
    cand_ys,
    cand_scores,
    order,
    use_order::Bool,
    denom_x::Float32,
    denom_y::Float32,
    n::Int,
)
    i = _cuda_operator_index()
    if i <= n
        @inbounds idx = use_order ? Int(order[i]) : i
        @inbounds x0 = Float32(cand_xs[idx])
        @inbounds y0 = Float32(cand_ys[idx])
        @inbounds sel_grid[1, i] = ((x0 - 3.5f0) / denom_x) * 2.0f0 - 1.0f0
        @inbounds sel_grid[2, i] = ((y0 - 3.5f0) / denom_y) * 2.0f0 - 1.0f0
        @inbounds kpts_out[1, i] = x0 + 1.0f0
        @inbounds kpts_out[2, i] = y0 + 1.0f0
        @inbounds scores_out[i] = cand_scores[idx]
    end
    return nothing
end

function _sp_input_gpu(ws::SuperPointCUDAWorkspace, img_in::CUDA.CuArray{Float32,4})
    return _cuda_check_device(img_in, ws.device, "SuperPoint input tensor")
end

function _sp_input_gpu(ws::SuperPointCUDAWorkspace, img_in::Array{Float32,4})
    c = size(img_in, 3)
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

function _superpoint_extract_cuda(
    ws::SuperPointCUDAWorkspace{T},
    weights::SuperPointCUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    max_keypoints::Int,
    keypoint_threshold::Float32,
    nms_radius::Int,
) where {T<:Union{Float32,Float16}}
    w_orig, h_orig, _, b = size(img_in)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )
    max_keypoints <= ws.max_keypoints || throw(
        DimensionMismatch("Workspace sized for max_keypoints=$(ws.max_keypoints), got $max_keypoints"),
    )

    ped = weights.pedantic
    img_gpu = _sp_input_gpu(ws, img_in)
    cuda_rgb_to_bt601_gray!(ws.gray, img_gpu)

    _run_cuda_conv!(ws.e1a, ws.gray, weights.conv1a; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.e1b, ws.e1a, weights.conv1b; relu = true, pedantic = ped)
    cuda_maxpool2d!(ws.p1, ws.e1b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_cuda_conv!(ws.e2a, ws.p1, weights.conv2a; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.e2b, ws.e2a, weights.conv2b; relu = true, pedantic = ped)
    cuda_maxpool2d!(ws.p2, ws.e2b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_cuda_conv!(ws.e3a, ws.p2, weights.conv3a; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.e3b, ws.e3a, weights.conv3b; relu = true, pedantic = ped)
    cuda_maxpool2d!(ws.p3, ws.e3b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_cuda_conv!(ws.e4a, ws.p3, weights.conv4a; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.e4b, ws.e4a, weights.conv4b; relu = true, pedantic = ped)

    _run_cuda_conv!(ws.pa, ws.e4b, weights.convPa; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.det_logits, ws.pa, weights.convPb; relu = false, pedantic = ped)
    _run_cuda_conv!(ws.da, ws.e4b, weights.convDa; relu = true, pedantic = ped)
    _run_cuda_conv!(ws.desc_raw, ws.da, weights.convDb; relu = false, pedantic = ped)

    cuda_cast!(ws.det_logits_f32, ws.det_logits)
    cuda_cast!(ws.desc_raw_f32, ws.desc_raw)
    cuda_unpack_keypoint_heatmap!(ws.det_heatmap, ws.det_logits_f32)
    cuda_l2_normalize_channels!(ws.desc_map, ws.desc_raw_f32; eps = 1.0f-12)

    wdet, hdet = size(ws.det_heatmap, 1), size(ws.det_heatmap, 2)
    total = wdet * hdet
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(total, threads)

    if nms_radius > 0
        k = 2 * nms_radius + 1
        kern = (k, k)
        pad = (nms_radius, nms_radius)
        cuda_maxpool2d!(ws.nms_pool, ws.det_heatmap; kernel = kern, stride = (1, 1), padding = pad)
        CUDA.@cuda threads = threads blocks = blocks _sp_init_nms_mask_kernel!(ws.nms_mask, ws.det_heatmap, ws.nms_pool)
        for _ in 1:2
            cuda_maxpool2d!(ws.nms_pool, ws.nms_mask; kernel = kern, stride = (1, 1), padding = pad)
            CUDA.@cuda threads = threads blocks = blocks _sp_nms_suppress_kernel!(
                ws.nms_blocked, ws.nms_supp, ws.nms_pool, ws.det_heatmap
            )
            cuda_maxpool2d!(ws.nms_pool, ws.nms_supp; kernel = kern, stride = (1, 1), padding = pad)
            CUDA.@cuda threads = threads blocks = blocks _sp_nms_update_kernel!(
                ws.nms_mask, ws.nms_blocked, ws.nms_supp, ws.nms_pool
            )
        end
    end

    CUDA.@cuda threads = threads blocks = blocks _sp_apply_nms_border_kernel!(
        ws.det_heatmap, ws.nms_mask, wdet, hdet, 4, nms_radius > 0
    )

    CUDA.@cuda threads = threads blocks = blocks _sp_cand_mask_kernel!(ws.cand_mask, ws.det_heatmap, keypoint_threshold)
    n_cand = _cuda_compaction_offsets!(ws.cand_offsets, ws.cand_mask)
    if n_cand == 0
        return NeuralFeatures.Features(
            NeuralFeatures.SuperPointDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, 256, 0),
            (h_orig, w_orig),
        )
    end

    cand_xs = view(ws.cand_xs, 1:n_cand)
    cand_ys = view(ws.cand_ys, 1:n_cand)
    cand_scores = view(ws.cand_scores, 1:n_cand)
    CUDA.@cuda threads = threads blocks = blocks _sp_cand_scatter_kernel!(
        cand_xs, cand_ys, cand_scores, ws.cand_mask, ws.cand_offsets, ws.det_heatmap, wdet
    )

    use_topk = max_keypoints < n_cand
    n_sel = use_topk ? cuda_topk_desc!(ws.topk_order, ws.topk_keys, cand_scores, max_keypoints; n = n_cand) : n_cand

    w8, h8 = size(ws.desc_map, 1), size(ws.desc_map, 2)
    denom_x = Float32(w8 * 8) - 4.5f0
    denom_y = Float32(h8 * 8) - 4.5f0
    sel_grid = view(ws.sel_grid, :, 1:n_sel)
    kpts_out = CUDA.CuMatrix{Float32}(undef, 2, n_sel)
    scores_out = CUDA.CuVector{Float32}(undef, n_sel)
    order = view(ws.topk_order, 1:min(n_sel, length(ws.topk_order)))

    CUDA.@cuda threads = threads blocks = cld(n_sel, threads) _sp_gather_kpts_kernel!(
        sel_grid, kpts_out, scores_out, cand_xs, cand_ys, cand_scores, order, use_topk, denom_x, denom_y, n_sel
    )

    descs_out = CUDA.CuMatrix{Float32}(undef, 256, n_sel)
    cuda_grid_sample_2d!(descs_out, ws.desc_map, sel_grid, 1; mode = :bilinear, align_corners = true)
    cuda_l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)

    return NeuralFeatures.Features(NeuralFeatures.SuperPointDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract_superpoint_cuda(
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.SuperPoint,NeuralFeatures.CUDABackend,P,SuperPointCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    w, h, _, b = size(img_in)
    ws = superpoint_cuda_workspace(extractor, h, w, b)
    return _with_sp_cuda_lease(ws) do leased
        _superpoint_extract_cuda(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.max_keypoints,
            extractor.spec.keypoint_threshold,
            extractor.spec.nms_radius,
        )
    end
end

function extract_superpoint_cuda!(
    ws::SuperPointCUDAWorkspace{T},
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.SuperPoint,NeuralFeatures.CUDABackend,P,SuperPointCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_sp_cuda_lease(ws) do leased
        _superpoint_extract_cuda(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.max_keypoints,
            extractor.spec.keypoint_threshold,
            extractor.spec.nms_radius,
        )
    end
end
