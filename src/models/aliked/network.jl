function _aliked_pad_amounts(w::Int, h::Int)
    pad_w = mod(-w, 32)
    pad_h = mod(-h, 32)
    pad_left = pad_w ÷ 2
    pad_right = pad_w - pad_left
    pad_top = pad_h ÷ 2
    pad_bottom = pad_h - pad_top
    return pad_left, pad_right, pad_top, pad_bottom, w + pad_w, h + pad_h
end

function _aliked_rgb!(out::Array{Float32,4}, x::Array{Float32,4})
    w, h, c, b = size(x)
    size(out) == (w, h, 3, b) || throw(DimensionMismatch("Expected output size $((w, h, 3, b)), got $(size(out))"))
    if c == 3
        copyto!(out, x)
    elseif c == 1
        @inbounds for bi in 1:b, ch in 1:3, y in 1:h, x_i in 1:w
            out[x_i, y, ch, bi] = x[x_i, y, 1, bi]
        end
    else
        throw(DimensionMismatch("Expected 1 or 3 channels, got $c"))
    end
    return out
end

mutable struct ALIKEDCPUWorkspace <: AbstractWorkspace
    height::Int
    width::Int
    batch::Int
    max_keypoints::Int
    variant::Symbol
    dim::Int
    K::Int
    n_pos::Int
    im2col_scratch::Vector{Float32}
    rgb_orig::Array{Float32,4}
    padded_in::Array{Float32,4}
    x1_a::Array{Float32,4}
    x1::Array{Float32,4}
    p2::Array{Float32,4}
    x2_a::Array{Float32,4}
    x2::Array{Float32,4}
    x2_skip::Array{Float32,4}
    p4a::Array{Float32,4}
    dcn3_off::Array{Float32,4}
    x3_a::Array{Float32,4}
    x3::Array{Float32,4}
    x3_skip::Array{Float32,4}
    p4b::Array{Float32,4}
    dcn4_off::Array{Float32,4}
    x4_a::Array{Float32,4}
    x4::Array{Float32,4}
    x4_skip::Array{Float32,4}
    c1_out::Array{Float32,4}
    c2_out::Array{Float32,4}
    c3_out::Array{Float32,4}
    c4_out::Array{Float32,4}
    up_buf::Array{Float32,4}
    x1234::Array{Float32,4}
    sh0::Array{Float32,4}
    sh1::Array{Float32,4}
    sh2::Array{Float32,4}
    score_pad::Array{Float32,4}
    score_map::Array{Float32,4}
    fmap_norm_pad::Array{Float32,4}
    feature_map::Array{Float32,4}
    # DKD buffers
    nms_pool::Array{Float32,4}
    nms_mask::Array{Float32,4}
    nms_supp::Array{Float32,4}
    nms_blocked::Array{UInt8,4}
    cand_xs::Vector{Int32}
    cand_ys::Vector{Int32}
    cand_scores::Vector{Float32}
    topk_order::Vector{Int32}
    kpts_norm_01::Matrix{Float32}
    kpts_px::Matrix{Float32}
    kpt_scores_buf::Matrix{Float32}
    # SDDH sparse buffers
    patches::Matrix{Float32}
    off_h::Matrix{Float32}
    offsets::Matrix{Float32}
    sddh_grid::Matrix{Float32}
    sddh_sampled::Matrix{Float32}
    sddh_sf::Matrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function ALIKEDCPUWorkspace(height::Int, width::Int; batch::Int = 1, max_keypoints::Int = 4096, variant::Symbol = :n16)
    height >= 8 && width >= 8 || throw(ArgumentError("ALIKED requires height and width >= 8, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("ALIKED batch > 1 is not yet enabled (got batch=$batch)"))
    max_keypoints > 0 || throw(ArgumentError("max_keypoints must be positive, got $max_keypoints"))
    c1, c2, c3, c4, dim, K, n_pos = _aliked_config(variant)
    d4 = dim ÷ 4
    _, _, _, _, wp, hp = _aliked_pad_amounts(width, height)
    w2, h2 = wp ÷ 2, hp ÷ 2
    w8, h8 = wp ÷ 8, hp ÷ 8
    w32, h32 = wp ÷ 32, hp ÷ 32
    max_pts = width * height
    max_sel = min(max_keypoints, max_pts)

    scratch_len = max(9 * c4 * 256, 9 * dim * 256, 1024)
    return ALIKEDCPUWorkspace(
        height,
        width,
        batch,
        max_keypoints,
        variant,
        dim,
        K,
        n_pos,
        Vector{Float32}(undef, scratch_len),
        Array{Float32,4}(undef, width, height, 3, batch),
        Array{Float32,4}(undef, wp, hp, 3, batch),
        Array{Float32,4}(undef, wp, hp, c1, batch),
        Array{Float32,4}(undef, wp, hp, c1, batch),
        Array{Float32,4}(undef, w2, h2, c1, batch),
        Array{Float32,4}(undef, w2, h2, c2, batch),
        Array{Float32,4}(undef, w2, h2, c2, batch),
        Array{Float32,4}(undef, w2, h2, c2, batch),
        Array{Float32,4}(undef, w8, h8, c2, batch),
        Array{Float32,4}(undef, w8, h8, 18, batch),
        Array{Float32,4}(undef, w8, h8, c3, batch),
        Array{Float32,4}(undef, w8, h8, c3, batch),
        Array{Float32,4}(undef, w8, h8, c3, batch),
        Array{Float32,4}(undef, w32, h32, c3, batch),
        Array{Float32,4}(undef, w32, h32, 18, batch),
        Array{Float32,4}(undef, w32, h32, c4, batch),
        Array{Float32,4}(undef, w32, h32, c4, batch),
        Array{Float32,4}(undef, w32, h32, c4, batch),
        Array{Float32,4}(undef, wp, hp, d4, batch),
        Array{Float32,4}(undef, w2, h2, d4, batch),
        Array{Float32,4}(undef, w8, h8, d4, batch),
        Array{Float32,4}(undef, w32, h32, d4, batch),
        Array{Float32,4}(undef, wp, hp, d4, batch),
        Array{Float32,4}(undef, wp, hp, dim, batch),
        Array{Float32,4}(undef, wp, hp, 8, batch),
        Array{Float32,4}(undef, wp, hp, 4, batch),
        Array{Float32,4}(undef, wp, hp, 4, batch),
        Array{Float32,4}(undef, wp, hp, 1, batch),
        Array{Float32,4}(undef, width, height, 1, batch),
        Array{Float32,4}(undef, wp, hp, dim, batch),
        Array{Float32,4}(undef, width, height, dim, batch),
        Array{Float32,4}(undef, width, height, 1, batch),
        Array{Float32,4}(undef, width, height, 1, batch),
        Array{Float32,4}(undef, width, height, 1, batch),
        Array{UInt8,4}(undef, width, height, 1, batch),
        Vector{Int32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Vector{Float32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Matrix{Float32}(undef, 2, max_sel),
        Matrix{Float32}(undef, 2, max_sel),
        Matrix{Float32}(undef, 1, max_sel),
        Matrix{Float32}(undef, K * K * dim, max_sel),
        Matrix{Float32}(undef, 2 * n_pos, max_sel),
        Matrix{Float32}(undef, 2 * n_pos, max_sel),
        Matrix{Float32}(undef, 2, n_pos * max_sel),
        Matrix{Float32}(undef, dim, n_pos * max_sel),
        Matrix{Float32}(undef, dim, n_pos * max_sel),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_aliked_lease(f::F, ws::ALIKEDCPUWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("ALIKEDCPUWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

@inline function _run_aliked_conv!(
    out::Array{Float32,4},
    x::Array{Float32,4},
    layer::ALIKEDConvLayer,
    scratch::Vector{Float32};
    selu::Bool = false,
)
    conv2d!(out, x, layer.weight, layer.bias, scratch; stride = layer.stride, padding = layer.padding, relu = false)
    selu && selu!(out, out)
    return out
end

@inline function _run_aliked_dcn!(
    out::Array{Float32,4},
    off_buf::Array{Float32,4},
    x::Array{Float32,4},
    layer::ALIKEDDeformConvLayer{Array{Float32,4},Vector{Float32}},
    scratch::Vector{Float32},
    max_off::Float32;
    selu::Bool = false,
)
    _run_aliked_conv!(off_buf, x, layer.offset_conv, scratch; selu = false)
    @inbounds for i in eachindex(off_buf)
        off_buf[i] = clamp(off_buf[i], -max_off, max_off)
    end
    deform_conv2d!(
        out,
        x,
        off_buf,
        layer.regular.weight,
        layer.regular.bias,
        scratch;
        stride = layer.regular.stride,
        padding = layer.regular.padding,
    )
    selu && selu!(out, out)
    return out
end

function _aliked_forward_cpu!(
    ws::ALIKEDCPUWorkspace,
    weights::ALIKEDCPUWeights,
    img_whcb::Array{Float32,4},
)::Nothing
    w, h, _, _ = size(img_whcb)
    pad_left, pad_right, pad_top, pad_bottom, wp, hp = _aliked_pad_amounts(w, h)
    sc = ws.im2col_scratch

    _aliked_rgb!(ws.rgb_orig, img_whcb)
    replicate_pad2d!(ws.padded_in, ws.rgb_orig, pad_left, pad_right, pad_top, pad_bottom)

    # block1
    _run_aliked_conv!(ws.x1_a, ws.padded_in, weights.block1.conv1, sc; selu = true)
    _run_aliked_conv!(ws.x1, ws.x1_a, weights.block1.conv2, sc; selu = true)

    # pool2 + block2
    avgpool2d!(ws.p2, ws.x1; kernel = (2, 2), stride = (2, 2), padding = (0, 0), count_include_pad = true)
    _run_aliked_conv!(ws.x2_a, ws.p2, weights.block2.conv1, sc; selu = true)
    _run_aliked_conv!(ws.x2, ws.x2_a, weights.block2.conv2, sc; selu = false)
    _run_aliked_conv!(ws.x2_skip, ws.p2, weights.block2.downsample, sc; selu = false)
    @inbounds for i in eachindex(ws.x2, ws.x2_skip)
        ws.x2[i] += ws.x2_skip[i]
    end
    selu!(ws.x2, ws.x2)

    # pool4 + block3 (DCN)
    avgpool2d!(ws.p4a, ws.x2; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    max_off3 = Float32(max(size(ws.p4a, 1), size(ws.p4a, 2))) / 4.0f0
    _run_aliked_dcn!(ws.x3_a, ws.dcn3_off, ws.p4a, weights.block3.conv1, sc, max_off3; selu = true)
    _run_aliked_dcn!(ws.x3, ws.dcn3_off, ws.x3_a, weights.block3.conv2, sc, max_off3; selu = false)
    _run_aliked_conv!(ws.x3_skip, ws.p4a, weights.block3.downsample, sc; selu = false)
    @inbounds for i in eachindex(ws.x3, ws.x3_skip)
        ws.x3[i] += ws.x3_skip[i]
    end
    selu!(ws.x3, ws.x3)

    # pool4 + block4 (DCN)
    avgpool2d!(ws.p4b, ws.x3; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    max_off4 = Float32(max(size(ws.p4b, 1), size(ws.p4b, 2))) / 4.0f0
    _run_aliked_dcn!(ws.x4_a, ws.dcn4_off, ws.p4b, weights.block4.conv1, sc, max_off4; selu = true)
    _run_aliked_dcn!(ws.x4, ws.dcn4_off, ws.x4_a, weights.block4.conv2, sc, max_off4; selu = false)
    _run_aliked_conv!(ws.x4_skip, ws.p4b, weights.block4.downsample, sc; selu = false)
    @inbounds for i in eachindex(ws.x4, ws.x4_skip)
        ws.x4[i] += ws.x4_skip[i]
    end
    selu!(ws.x4, ws.x4)

    # Feature aggregation
    _run_aliked_conv!(ws.c1_out, ws.x1, weights.conv1, sc; selu = true)
    _run_aliked_conv!(ws.c2_out, ws.x2, weights.conv2, sc; selu = true)
    _run_aliked_conv!(ws.c3_out, ws.x3, weights.conv3, sc; selu = true)
    _run_aliked_conv!(ws.c4_out, ws.x4, weights.conv4, sc; selu = true)

    d4 = weights.dim ÷ 4
    plane_len = wp * hp * d4
    copyto!(ws.x1234, 1, ws.c1_out, 1, plane_len)
    resize_bilinear!(ws.up_buf, ws.c2_out; align_corners = true)
    copyto!(ws.x1234, plane_len + 1, ws.up_buf, 1, plane_len)
    resize_bilinear!(ws.up_buf, ws.c3_out; align_corners = true)
    copyto!(ws.x1234, 2 * plane_len + 1, ws.up_buf, 1, plane_len)
    resize_bilinear!(ws.up_buf, ws.c4_out; align_corners = true)
    copyto!(ws.x1234, 3 * plane_len + 1, ws.up_buf, 1, plane_len)

    # Score head + sigmoid
    _run_aliked_conv!(ws.sh0, ws.x1234, weights.score_head[1], sc; selu = true)
    _run_aliked_conv!(ws.sh1, ws.sh0, weights.score_head[2], sc; selu = true)
    _run_aliked_conv!(ws.sh2, ws.sh1, weights.score_head[3], sc; selu = true)
    _run_aliked_conv!(ws.score_pad, ws.sh2, weights.score_head[4], sc; selu = false)
    @inbounds for i in eachindex(ws.score_pad)
        ws.score_pad[i] = 1.0f0 / (1.0f0 + exp(-ws.score_pad[i]))
    end
    unpad2d!(ws.score_map, ws.score_pad, pad_left, pad_top)

    # Normalized dense feature map
    l2_normalize_channels!(ws.fmap_norm_pad, ws.x1234; eps = 1.0f-12)
    unpad2d!(ws.feature_map, ws.fmap_norm_pad, pad_left, pad_top)
    return nothing
end
