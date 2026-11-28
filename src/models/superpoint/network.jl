function _rgb_to_bt601_gray!(out::Array{Float32,4}, x::Array{Float32,4})
    w, h, c, b = size(x)
    size(out) == (w, h, 1, b) || throw(DimensionMismatch("Expected output size $((w, h, 1, b)), got $(size(out))"))
    if c == 1
        copyto!(out, x)
        return out
    end
    @inbounds for bi in 1:b, y in 1:h, x_i in 1:w
        out[x_i, y, 1, bi] = 0.299f0 * x[x_i, y, 1, bi] + 0.587f0 * x[x_i, y, 2, bi] + 0.114f0 * x[x_i, y, 3, bi]
    end
    return out
end

mutable struct SuperPointCPUWorkspace <: AbstractWorkspace
    height::Int
    width::Int
    batch::Int
    max_keypoints::Int
    im2col_scratch::Vector{Float32}
    gray::Array{Float32,4}
    e1a::Array{Float32,4}
    e1b::Array{Float32,4}
    p1::Array{Float32,4}
    e2a::Array{Float32,4}
    e2b::Array{Float32,4}
    p2::Array{Float32,4}
    e3a::Array{Float32,4}
    e3b::Array{Float32,4}
    p3::Array{Float32,4}
    e4a::Array{Float32,4}
    e4b::Array{Float32,4}
    pa::Array{Float32,4}
    det_logits::Array{Float32,4}
    det_heatmap::Array{Float32,4}
    nms_pool::Array{Float32,4}
    nms_mask::Array{Float32,4}
    nms_supp::Array{Float32,4}
    nms_blocked::Array{UInt8,4}
    da::Array{Float32,4}
    desc_raw::Array{Float32,4}
    desc_map::Array{Float32,4}
    cand_xs::Vector{Int32}
    cand_ys::Vector{Int32}
    cand_scores::Vector{Float32}
    topk_order::Vector{Int32}
    sel_grid::Matrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function SuperPointCPUWorkspace(height::Int, width::Int; batch::Int = 1, max_keypoints::Int = 2048)
    height >= 8 && width >= 8 || throw(ArgumentError("SuperPoint requires height and width >= 8, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("SuperPoint batch > 1 is not yet enabled (got batch=$batch)"))
    max_keypoints > 0 || throw(ArgumentError("max_keypoints must be positive, got $max_keypoints"))

    w2, h2 = width ÷ 2, height ÷ 2
    w4, h4 = w2 ÷ 2, h2 ÷ 2
    w8, h8 = w4 ÷ 2, h4 ÷ 2
    wdet, hdet = 8 * w8, 8 * h8
    max_pts = wdet * hdet
    max_sel = min(max_keypoints, max_pts)

    scratch_len = max(9 * 256 * min(256, max(1, height * width)), 1024)
    return SuperPointCPUWorkspace(
        height,
        width,
        batch,
        max_keypoints,
        Vector{Float32}(undef, scratch_len),
        Array{Float32,4}(undef, width, height, 1, batch),
        Array{Float32,4}(undef, width, height, 64, batch),
        Array{Float32,4}(undef, width, height, 64, batch),
        Array{Float32,4}(undef, w2, h2, 64, batch),
        Array{Float32,4}(undef, w2, h2, 64, batch),
        Array{Float32,4}(undef, w2, h2, 64, batch),
        Array{Float32,4}(undef, w4, h4, 64, batch),
        Array{Float32,4}(undef, w4, h4, 128, batch),
        Array{Float32,4}(undef, w4, h4, 128, batch),
        Array{Float32,4}(undef, w8, h8, 128, batch),
        Array{Float32,4}(undef, w8, h8, 128, batch),
        Array{Float32,4}(undef, w8, h8, 128, batch),
        Array{Float32,4}(undef, w8, h8, 256, batch),
        Array{Float32,4}(undef, w8, h8, 65, batch),
        Array{Float32,4}(undef, wdet, hdet, 1, batch),
        Array{Float32,4}(undef, wdet, hdet, 1, batch),
        Array{Float32,4}(undef, wdet, hdet, 1, batch),
        Array{Float32,4}(undef, wdet, hdet, 1, batch),
        Array{UInt8,4}(undef, wdet, hdet, 1, batch),
        Array{Float32,4}(undef, w8, h8, 256, batch),
        Array{Float32,4}(undef, w8, h8, 256, batch),
        Array{Float32,4}(undef, w8, h8, 256, batch),
        Vector{Int32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Vector{Float32}(undef, max_pts),
        Vector{Int32}(undef, max_pts),
        Matrix{Float32}(undef, 2, max_sel),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_sp_lease(f::F, ws::SuperPointCPUWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("SuperPointCPUWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

@inline function _run_sp_conv!(
    out::Array{Float32,4},
    x::Array{Float32,4},
    layer::FoldedConvLayer{Array{Float32,4},Vector{Float32}},
    scratch::Vector{Float32};
    relu::Bool,
)
    return conv2d!(out, x, layer.weight, layer.bias, scratch; stride = layer.stride, padding = layer.padding, relu = relu)
end

function _superpoint_simple_nms!(ws::SuperPointCPUWorkspace, nms_radius::Int)::Nothing
    nms_radius == 0 && return nothing
    k = 2 * nms_radius + 1
    kern = (k, k)
    pad = (nms_radius, nms_radius)
    heat = ws.det_heatmap
    pool = ws.nms_pool
    mask = ws.nms_mask
    supp = ws.nms_supp
    blocked = ws.nms_blocked

    maxpool2d!(pool, heat; kernel = kern, stride = (1, 1), padding = pad)
    @inbounds for i in eachindex(heat, pool, mask)
        mask[i] = ifelse(heat[i] == pool[i], 1.0f0, 0.0f0)
    end

    for _ in 1:2
        maxpool2d!(pool, mask; kernel = kern, stride = (1, 1), padding = pad)
        @inbounds for i in eachindex(pool, heat, supp, blocked)
            is_blocked = pool[i] > 0.0f0
            blocked[i] = UInt8(is_blocked)
            supp[i] = ifelse(is_blocked, 0.0f0, heat[i])
        end
        maxpool2d!(pool, supp; kernel = kern, stride = (1, 1), padding = pad)
        @inbounds for i in eachindex(mask, blocked, supp, pool)
            if blocked[i] == UInt8(0) && supp[i] == pool[i]
                mask[i] = 1.0f0
            end
        end
    end

    @inbounds for i in eachindex(heat, mask)
        if mask[i] == 0.0f0
            heat[i] = 0.0f0
        end
    end
    return nothing
end

function _superpoint_remove_borders!(heat::Array{Float32,4}, pad::Int)::Nothing
    pad <= 0 && return nothing
    w, h = size(heat, 1), size(heat, 2)
    px = min(pad, w)
    py = min(pad, h)
    @inbounds begin
        heat[1:px, :, 1, 1] .= -1.0f0
        heat[(w - px + 1):w, :, 1, 1] .= -1.0f0
        heat[:, 1:py, 1, 1] .= -1.0f0
        heat[:, (h - py + 1):h, 1, 1] .= -1.0f0
    end
    return nothing
end

function _superpoint_forward_cpu!(
    ws::SuperPointCPUWorkspace,
    weights::SuperPointCPUWeights,
    img_whcb::Array{Float32,4},
    nms_radius::Int,
    remove_borders::Int,
)::Nothing
    sc = ws.im2col_scratch
    _rgb_to_bt601_gray!(ws.gray, img_whcb)

    _run_sp_conv!(ws.e1a, ws.gray, weights.conv1a, sc; relu = true)
    _run_sp_conv!(ws.e1b, ws.e1a, weights.conv1b, sc; relu = true)
    maxpool2d!(ws.p1, ws.e1b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_sp_conv!(ws.e2a, ws.p1, weights.conv2a, sc; relu = true)
    _run_sp_conv!(ws.e2b, ws.e2a, weights.conv2b, sc; relu = true)
    maxpool2d!(ws.p2, ws.e2b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_sp_conv!(ws.e3a, ws.p2, weights.conv3a, sc; relu = true)
    _run_sp_conv!(ws.e3b, ws.e3a, weights.conv3b, sc; relu = true)
    maxpool2d!(ws.p3, ws.e3b; kernel = (2, 2), stride = (2, 2), padding = (0, 0))

    _run_sp_conv!(ws.e4a, ws.p3, weights.conv4a, sc; relu = true)
    _run_sp_conv!(ws.e4b, ws.e4a, weights.conv4b, sc; relu = true)

    _run_sp_conv!(ws.pa, ws.e4b, weights.convPa, sc; relu = true)
    _run_sp_conv!(ws.det_logits, ws.pa, weights.convPb, sc; relu = false)
    unpack_keypoint_heatmap!(ws.det_heatmap, ws.det_logits)
    _superpoint_simple_nms!(ws, nms_radius)
    _superpoint_remove_borders!(ws.det_heatmap, remove_borders)

    _run_sp_conv!(ws.da, ws.e4b, weights.convDa, sc; relu = true)
    _run_sp_conv!(ws.desc_raw, ws.da, weights.convDb, sc; relu = false)
    l2_normalize_channels!(ws.desc_map, ws.desc_raw; eps = 1.0f-12)
    return nothing
end
