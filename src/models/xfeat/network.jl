@inline _img_f32(v::UInt8) = Float32(v) * (1.0f0 / 255.0f0)
@inline _img_f32(v::Real) = Float32(v)

function _whcb_dims(data::AbstractArray, layout::Symbol)::NTuple{4,Int}
    if layout === :HW
        return (size(data, 2), size(data, 1), 1, 1)
    elseif layout === :HWC
        return (size(data, 2), size(data, 1), size(data, 3), 1)
    elseif layout === :CHW
        return (size(data, 3), size(data, 2), size(data, 1), 1)
    elseif layout === :WHC
        return (size(data, 1), size(data, 2), size(data, 3), 1)
    elseif layout === :WHCB
        return (size(data, 1), size(data, 2), size(data, 3), size(data, 4))
    else # :NCHW
        return (size(data, 4), size(data, 3), size(data, 2), size(data, 1))
    end
end

function _copy_to_whcb_f32!(out::Array{Float32,4}, data::AbstractArray, layout::Symbol)::Array{Float32,4}
    if layout === :HW
        @inbounds for (y, ay) in enumerate(axes(data, 1)), (x, ax) in enumerate(axes(data, 2))
            out[x, y, 1, 1] = _img_f32(data[ay, ax])
        end
    elseif layout === :HWC
        @inbounds for (ci, ac) in enumerate(axes(data, 3)),
            (y, ay) in enumerate(axes(data, 1)),
            (x, ax) in enumerate(axes(data, 2))
            out[x, y, ci, 1] = _img_f32(data[ay, ax, ac])
        end
    elseif layout === :CHW
        @inbounds for (ci, ac) in enumerate(axes(data, 1)),
            (y, ay) in enumerate(axes(data, 2)),
            (x, ax) in enumerate(axes(data, 3))
            out[x, y, ci, 1] = _img_f32(data[ac, ay, ax])
        end
    elseif layout === :WHC
        @inbounds for (ci, ac) in enumerate(axes(data, 3)),
            (y, ay) in enumerate(axes(data, 2)),
            (x, ax) in enumerate(axes(data, 1))
            out[x, y, ci, 1] = _img_f32(data[ax, ay, ac])
        end
    elseif layout === :WHCB
        @inbounds for (bi, ab) in enumerate(axes(data, 4)),
            (ci, ac) in enumerate(axes(data, 3)),
            (y, ay) in enumerate(axes(data, 2)),
            (x, ax) in enumerate(axes(data, 1))
            out[x, y, ci, bi] = _img_f32(data[ax, ay, ac, ab])
        end
    else # :NCHW
        @inbounds for (bi, ab) in enumerate(axes(data, 1)),
            (ci, ac) in enumerate(axes(data, 2)),
            (y, ay) in enumerate(axes(data, 3)),
            (x, ax) in enumerate(axes(data, 4))
            out[x, y, ci, bi] = _img_f32(data[ab, ac, ay, ax])
        end
    end
    return out
end

function _to_whcb_f32(img::AbstractMatrix{<:Real})::Array{Float32,4}
    out = Array{Float32,4}(undef, size(img, 2), size(img, 1), 1, 1)
    return _copy_to_whcb_f32!(out, img, :HW)
end

function _to_whcb_f32_convert(data::AbstractArray, layout::Symbol)::Array{Float32,4}
    out = Array{Float32,4}(undef, _whcb_dims(data, layout)...)
    return _copy_to_whcb_f32!(out, data, layout)
end

@inline function _to_whcb_f32(it::ImageTensor)::Array{Float32,4}
    data = it.data
    if it.layout === :WHCB && data isa Array{Float32,4}
        return data
    end
    return _to_whcb_f32_convert(data, it.layout)
end

@inline function _to_whcb_f32!(buf1::Array{Float32,4}, ::Array{Float32,4}, img::AbstractMatrix{<:Real})::Array{Float32,4}
    if (size(img, 2), size(img, 1), 1, 1) == size(buf1)
        return _copy_to_whcb_f32!(buf1, img, :HW)
    end
    return _to_whcb_f32(img)
end

@inline function _to_whcb_f32!(buf1::Array{Float32,4}, buf3::Array{Float32,4}, it::ImageTensor)::Array{Float32,4}
    data = it.data
    if it.layout === :WHCB && data isa Array{Float32,4}
        return data
    end
    dims = _whcb_dims(data, it.layout)
    if dims == size(buf1)
        return _copy_to_whcb_f32!(buf1, data, it.layout)
    elseif dims == size(buf3)
        return _copy_to_whcb_f32!(buf3, data, it.layout)
    end
    return _to_whcb_f32_convert(data, it.layout)
end

@inline _cuda_img_input(image::ImageTensor) = _to_whcb_f32(image)
@inline _cuda_img_input(image::AbstractMatrix{<:Real}) = _to_whcb_f32(image)

function _channel_mean!(out::Array{Float32,4}, x::Array{Float32,4})
    w, h, c, b = size(x)
    size(out) == (w, h, 1, b) || throw(DimensionMismatch("Expected output size $((w, h, 1, b)), got $(size(out))"))
    if c == 1
        copyto!(out, x)
        return out
    end
    inv_c = 1.0f0 / Float32(c)
    @inbounds for bi in 1:b, y in 1:h, x_i in 1:w
        s = 0.0f0
        for ci in 1:c
            s += x[x_i, y, ci, bi]
        end
        out[x_i, y, 1, bi] = s * inv_c
    end
    return out
end

mutable struct XFeatCPUWorkspace <: AbstractWorkspace
    height::Int
    width::Int
    batch::Int
    top_k::Int
    im2col_scratch::Vector{Float32}
    mnn_scratch::Vector{Float32}
    # Preprocessing buffers
    resized::Array{Float32,4}
    mean_buf::Array{Float32,4}
    norm_x::Array{Float32,4}
    unfolded::Array{Float32,4}
    # Backbone activation buffers
    b1_0::Array{Float32,4}
    b1_1::Array{Float32,4}
    b1_2::Array{Float32,4}
    b1_3::Array{Float32,4}
    skip_pool::Array{Float32,4}
    skip_proj::Array{Float32,4}
    b2_0::Array{Float32,4}
    b2_1::Array{Float32,4}
    b3_0::Array{Float32,4}
    b3_1::Array{Float32,4}
    b3_2::Array{Float32,4}
    b4_0::Array{Float32,4}
    b4_1::Array{Float32,4}
    b4_2::Array{Float32,4}
    b5_0::Array{Float32,4}
    b5_1::Array{Float32,4}
    b5_2::Array{Float32,4}
    b5_3::Array{Float32,4}
    up4::Array{Float32,4}
    up5::Array{Float32,4}
    fusion_sum::Array{Float32,4}
    fusion_0::Array{Float32,4}
    fusion_1::Array{Float32,4}
    feats_raw::Array{Float32,4}
    feats_norm::Array{Float32,4}
    hhead_0::Array{Float32,4}
    hhead_1::Array{Float32,4}
    reliability::Array{Float32,4}
    khead_0::Array{Float32,4}
    khead_1::Array{Float32,4}
    khead_2::Array{Float32,4}
    kp_logits::Array{Float32,4}
    kp_heatmap::Array{Float32,4}
    nms_pool::Array{Float32,4}
    # Sparse selection scratch
    nms_xs::Vector{Int32}
    nms_ys::Vector{Int32}
    nms_probs::Vector{Float32}
    cand_grid::Matrix{Float32}
    cand_kpts_probs::Matrix{Float32}
    cand_rel_probs::Matrix{Float32}
    cand_scores::Vector{Float32}
    topk_order::Vector{Int32}
    sel_grid::Matrix{Float32}
    sel_descs::Matrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function XFeatCPUWorkspace(height::Int, width::Int; batch::Int = 1, top_k::Int = 4096)
    wp = 32 * fld(width, 32)
    hp = 32 * fld(height, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("Input image dimensions ($height, $width) must be at least 32×32"))
    w4, h4 = wp ÷ 4, hp ÷ 4
    w8, h8 = wp ÷ 8, hp ÷ 8
    w16, h16 = wp ÷ 16, hp ÷ 16
    w32, h32 = wp ÷ 32, hp ÷ 32
    max_pts = wp * hp
    max_sel = min(top_k, max_pts)

    return XFeatCPUWorkspace(
        height,
        width,
        batch,
        top_k,
        Vector{Float32}(undef, 256 * 128 * 9 + 256 * 128),
        Vector{Float32}(undef, 256 * 256 + 4 * max(top_k, 4096)),
        Array{Float32,4}(undef, wp, hp, 3, batch),
        Array{Float32,4}(undef, wp, hp, 1, batch),
        Array{Float32,4}(undef, wp, hp, 1, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, wp, hp, 4, batch),
        Array{Float32,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        Array{Float32,4}(undef, wp ÷ 2, hp ÷ 2, 8, batch),
        Array{Float32,4}(undef, w4, h4, 24, batch),
        Array{Float32,4}(undef, w4, h4, 1, batch),
        Array{Float32,4}(undef, w4, h4, 24, batch),
        Array{Float32,4}(undef, w4, h4, 24, batch),
        Array{Float32,4}(undef, w4, h4, 24, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w16, h16, 64, batch),
        Array{Float32,4}(undef, w16, h16, 64, batch),
        Array{Float32,4}(undef, w16, h16, 64, batch),
        Array{Float32,4}(undef, w32, h32, 128, batch),
        Array{Float32,4}(undef, w32, h32, 128, batch),
        Array{Float32,4}(undef, w32, h32, 128, batch),
        Array{Float32,4}(undef, w32, h32, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 1, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 64, batch),
        Array{Float32,4}(undef, w8, h8, 65, batch),
        Array{Float32,4}(undef, wp, hp, 1, batch),
        Array{Float32,4}(undef, wp, hp, 1, batch),
        Vector{Int32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Vector{Float32}(undef, max_pts),
        Matrix{Float32}(undef, 2, max_pts),
        Matrix{Float32}(undef, 1, max_pts),
        Matrix{Float32}(undef, 1, max_pts),
        Vector{Float32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Matrix{Float32}(undef, 2, max_sel),
        Matrix{Float32}(undef, 64, max_sel),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _acquire_lease!(ws::XFeatCPUWorkspace)::Nothing
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("XFeatCPUWorkspace is already leased by another active call."))
    end
    return nothing
end

@inline function _release_lease!(ws::XFeatCPUWorkspace)::Nothing
    ws.in_use[] = false
    return nothing
end

@inline function _with_lease(f::F, ws::XFeatCPUWorkspace) where {F}
    _acquire_lease!(ws)
    try
        return f(ws)
    finally
        _release_lease!(ws)
    end
end

function _xfeat_preprocess!(ws::XFeatCPUWorkspace, img_whcb::Array{Float32,4})::Tuple{Float32,Float32}
    w, h, c, b = size(img_whcb)
    wp = 32 * fld(w, 32)
    hp = 32 * fld(h, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("Input image dimensions ($h, $w) must be at least 32×32"))
    rw = Float32(w / wp)
    rh = Float32(h / hp)

    resized = if c == 3
        ws.resized
    else
        # Reuse mean_buf as 1-channel resize target when input is grayscale
        ws.mean_buf
    end
    size(resized) == (wp, hp, c, b) || (resized = Array{Float32,4}(undef, wp, hp, c, b))
    resize_bilinear!(resized, img_whcb)
    _channel_mean!(ws.mean_buf, resized)
    instancenorm2d!(ws.norm_x, ws.mean_buf; eps = 1.0f-5)
    return rw, rh
end

@inline function _run_folded_conv!(
    out::Array{Float32,4},
    x::Array{Float32,4},
    layer::FoldedConvLayer,
    scratch::Vector{Float32};
    relu::Bool,
)
    return conv2d!(out, x, layer.weight, layer.bias, scratch; stride = layer.stride, padding = layer.padding, relu = relu)
end

function _xfeat_forward_backbone!(ws::XFeatCPUWorkspace, weights::XFeatWeights)::Nothing
    sc = ws.im2col_scratch

    # block1 + skip1
    _run_folded_conv!(ws.b1_0, ws.norm_x, weights.block1[1], sc; relu = true)
    _run_folded_conv!(ws.b1_1, ws.b1_0, weights.block1[2], sc; relu = true)
    _run_folded_conv!(ws.b1_2, ws.b1_1, weights.block1[3], sc; relu = true)
    _run_folded_conv!(ws.b1_3, ws.b1_2, weights.block1[4], sc; relu = true)

    avgpool2d!(ws.skip_pool, ws.norm_x; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    conv2d!(ws.skip_proj, ws.skip_pool, weights.skip1_weight, weights.skip1_bias, sc; stride = (1, 1), padding = (0, 0), relu = false)
    @inbounds for i in eachindex(ws.b1_3, ws.skip_proj)
        ws.b1_3[i] += ws.skip_proj[i]
    end

    # block2 -> block3 -> block4 -> block5
    _run_folded_conv!(ws.b2_0, ws.b1_3, weights.block2[1], sc; relu = true)
    _run_folded_conv!(ws.b2_1, ws.b2_0, weights.block2[2], sc; relu = true)

    _run_folded_conv!(ws.b3_0, ws.b2_1, weights.block3[1], sc; relu = true)
    _run_folded_conv!(ws.b3_1, ws.b3_0, weights.block3[2], sc; relu = true)
    _run_folded_conv!(ws.b3_2, ws.b3_1, weights.block3[3], sc; relu = true)

    _run_folded_conv!(ws.b4_0, ws.b3_2, weights.block4[1], sc; relu = true)
    _run_folded_conv!(ws.b4_1, ws.b4_0, weights.block4[2], sc; relu = true)
    _run_folded_conv!(ws.b4_2, ws.b4_1, weights.block4[3], sc; relu = true)

    _run_folded_conv!(ws.b5_0, ws.b4_2, weights.block5[1], sc; relu = true)
    _run_folded_conv!(ws.b5_1, ws.b5_0, weights.block5[2], sc; relu = true)
    _run_folded_conv!(ws.b5_2, ws.b5_1, weights.block5[3], sc; relu = true)
    _run_folded_conv!(ws.b5_3, ws.b5_2, weights.block5[4], sc; relu = true)

    # Multi-scale descriptor fusion
    resize_bilinear!(ws.up4, ws.b4_2)
    resize_bilinear!(ws.up5, ws.b5_3)
    @inbounds for i in eachindex(ws.fusion_sum, ws.b3_2, ws.up4, ws.up5)
        ws.fusion_sum[i] = (ws.b3_2[i] + ws.up4[i]) + ws.up5[i]
    end
    _run_folded_conv!(ws.fusion_0, ws.fusion_sum, weights.block_fusion[1], sc; relu = true)
    _run_folded_conv!(ws.fusion_1, ws.fusion_0, weights.block_fusion[2], sc; relu = true)
    _run_folded_conv!(ws.feats_raw, ws.fusion_1, weights.block_fusion[3], sc; relu = false)

    # Reliability heatmap head (from raw features + sigmoid)
    _run_folded_conv!(ws.hhead_0, ws.feats_raw, weights.heatmap_head[1], sc; relu = true)
    _run_folded_conv!(ws.hhead_1, ws.hhead_0, weights.heatmap_head[2], sc; relu = true)
    _run_folded_conv!(ws.reliability, ws.hhead_1, weights.heatmap_head[3], sc; relu = false)
    @inbounds for i in eachindex(ws.reliability)
        ws.reliability[i] = 1.0f0 / (1.0f0 + exp(-ws.reliability[i]))
    end

    # Keypoint detection head (from unfolded normalized input)
    pixel_unshuffle_8x8!(ws.unfolded, ws.norm_x)
    _run_folded_conv!(ws.khead_0, ws.unfolded, weights.keypoint_head[1], sc; relu = true)
    _run_folded_conv!(ws.khead_1, ws.khead_0, weights.keypoint_head[2], sc; relu = true)
    _run_folded_conv!(ws.khead_2, ws.khead_1, weights.keypoint_head[3], sc; relu = true)
    _run_folded_conv!(ws.kp_logits, ws.khead_2, weights.keypoint_head[4], sc; relu = false)

    return nothing
end
