mutable struct TinyRoMaBackboneCPU
    resized3::Array{Float32,4}
    resized1::Array{Float32,4}
    mean_buf::Array{Float32,4}
    norm_x::Array{Float32,4}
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
    feats::Array{Float32,4}
end

function TinyRoMaBackboneCPU(h::Int, w::Int)
    wp = 32 * fld(w, 32)
    hp = 32 * fld(h, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("TinyRoMa requires image dimensions >= 32×32, got ($h, $w)"))
    w2, h2 = wp ÷ 2, hp ÷ 2
    w4, h4 = wp ÷ 4, hp ÷ 4
    w8, h8 = wp ÷ 8, hp ÷ 8
    w16, h16 = wp ÷ 16, hp ÷ 16
    w32, h32 = wp ÷ 32, hp ÷ 32
    return TinyRoMaBackboneCPU(
        Array{Float32,4}(undef, wp, hp, 3, 1),
        Array{Float32,4}(undef, wp, hp, 1, 1),
        Array{Float32,4}(undef, wp, hp, 1, 1),
        Array{Float32,4}(undef, wp, hp, 1, 1),
        Array{Float32,4}(undef, wp, hp, 4, 1),
        Array{Float32,4}(undef, w2, h2, 8, 1),
        Array{Float32,4}(undef, w2, h2, 8, 1),
        Array{Float32,4}(undef, w4, h4, 24, 1),
        Array{Float32,4}(undef, w4, h4, 1, 1),
        Array{Float32,4}(undef, w4, h4, 24, 1),
        Array{Float32,4}(undef, w4, h4, 24, 1),
        Array{Float32,4}(undef, w4, h4, 24, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w16, h16, 64, 1),
        Array{Float32,4}(undef, w16, h16, 64, 1),
        Array{Float32,4}(undef, w16, h16, 64, 1),
        Array{Float32,4}(undef, w32, h32, 128, 1),
        Array{Float32,4}(undef, w32, h32, 128, 1),
        Array{Float32,4}(undef, w32, h32, 128, 1),
        Array{Float32,4}(undef, w32, h32, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
        Array{Float32,4}(undef, w8, h8, 64, 1),
    )
end

mutable struct TinyRoMaCPUWorkspace <: AbstractWorkspace
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    batch::Int
    im2col_scratch::Vector{Float32}
    bb_a::TinyRoMaBackboneCPU
    bb_b::TinyRoMaBackboneCPU
    corr_buf::Matrix{Float32}
    coarse_warp::Array{Float32,4}
    coarse_matches::Array{Float32,4}
    packed_coarse::Array{Float32,4}
    coarse_h0::Array{Float32,4}
    coarse_h1::Array{Float32,4}
    coarse_h2::Array{Float32,4}
    coarse_h3::Array{Float32,4}
    delta_8::Array{Float32,4}
    coarse_matches_up::Array{Float32,4}
    packed_fine::Array{Float32,4}
    fine_h0::Array{Float32,4}
    fine_h1::Array{Float32,4}
    fine_h2::Array{Float32,4}
    fine_h3::Array{Float32,4}
    delta_4::Array{Float32,4}
    fine_matches::Array{Float32,4}
    flow_4::Array{Float32,4}
    cert_4::Array{Float32,4}
    flow_up::Array{Float32,4}
    cert_up::Array{Float32,4}
    const in_use::Threads.Atomic{Bool}
end

function TinyRoMaCPUWorkspace(height_a::Int, width_a::Int, height_b::Int = height_a, width_b::Int = width_a; batch::Int = 1)
    batch == 1 || throw(ArgumentError("TinyRoMa batch > 1 is not yet enabled (got batch=$batch)"))
    bb_a = TinyRoMaBackboneCPU(height_a, width_a)
    bb_b = TinyRoMaBackboneCPU(height_b, width_b)
    w4a, h4a = size(bb_a.b2_1, 1), size(bb_a.b2_1, 2)
    w8a, h8a = size(bb_a.feats, 1), size(bb_a.feats, 2)
    w8b, h8b = size(bb_b.feats, 1), size(bb_b.feats, 2)

    scratch_len = max(256 * 256 * 9 + 256 * 256, 130 * 256 * 9 + 256 * 256)
    return TinyRoMaCPUWorkspace(
        height_a,
        width_a,
        height_b,
        width_b,
        batch,
        Vector{Float32}(undef, scratch_len),
        bb_a,
        bb_b,
        Matrix{Float32}(undef, w8b * h8b, w8a * h8a),
        Array{Float32,4}(undef, w8a, h8a, 2, 1),
        Array{Float32,4}(undef, w8a, h8a, 3, 1),
        Array{Float32,4}(undef, w8a, h8a, 130, 1),
        Array{Float32,4}(undef, w8a, h8a, 256, 1),
        Array{Float32,4}(undef, w8a, h8a, 256, 1),
        Array{Float32,4}(undef, w8a, h8a, 256, 1),
        Array{Float32,4}(undef, w8a, h8a, 256, 1),
        Array{Float32,4}(undef, w8a, h8a, 3, 1),
        Array{Float32,4}(undef, w4a, h4a, 3, 1),
        Array{Float32,4}(undef, w4a, h4a, 50, 1),
        Array{Float32,4}(undef, w4a, h4a, 64, 1),
        Array{Float32,4}(undef, w4a, h4a, 64, 1),
        Array{Float32,4}(undef, w4a, h4a, 64, 1),
        Array{Float32,4}(undef, w4a, h4a, 64, 1),
        Array{Float32,4}(undef, w4a, h4a, 3, 1),
        Array{Float32,4}(undef, w4a, h4a, 3, 1),
        Array{Float32,4}(undef, w4a, h4a, 2, 1),
        Array{Float32,4}(undef, w4a, h4a, 1, 1),
        Array{Float32,4}(undef, width_a, height_a, 2, 1),
        Array{Float32,4}(undef, width_a, height_a, 1, 1),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_tiny_roma_lease(f::F, ws::TinyRoMaCPUWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("TinyRoMaCPUWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

function _tiny_roma_backbone_cpu!(
    bb::TinyRoMaBackboneCPU,
    weights::TinyRoMaCPUWeights,
    img_whcb::Array{Float32,4},
    sc::Vector{Float32},
)::Nothing
    c = size(img_whcb, 3)
    resized = c == 3 ? bb.resized3 : (c == 1 ? bb.resized1 : Array{Float32,4}(undef, size(bb.norm_x, 1), size(bb.norm_x, 2), c, 1))
    resize_bilinear!(resized, img_whcb; align_corners = false)
    _channel_mean!(bb.mean_buf, resized)
    instancenorm2d!(bb.norm_x, bb.mean_buf; eps = 1.0f-5)

    _run_folded_conv!(bb.b1_0, bb.norm_x, weights.block1[1], sc; relu = true)
    _run_folded_conv!(bb.b1_1, bb.b1_0, weights.block1[2], sc; relu = true)
    _run_folded_conv!(bb.b1_2, bb.b1_1, weights.block1[3], sc; relu = true)
    _run_folded_conv!(bb.b1_3, bb.b1_2, weights.block1[4], sc; relu = true)

    avgpool2d!(bb.skip_pool, bb.norm_x; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    conv2d!(bb.skip_proj, bb.skip_pool, weights.skip1_weight, weights.skip1_bias, sc; stride = (1, 1), padding = (0, 0), relu = false)
    @inbounds for i in eachindex(bb.b1_3, bb.skip_proj)
        bb.b1_3[i] += bb.skip_proj[i]
    end

    _run_folded_conv!(bb.b2_0, bb.b1_3, weights.block2[1], sc; relu = true)
    _run_folded_conv!(bb.b2_1, bb.b2_0, weights.block2[2], sc; relu = true)

    _run_folded_conv!(bb.b3_0, bb.b2_1, weights.block3[1], sc; relu = true)
    _run_folded_conv!(bb.b3_1, bb.b3_0, weights.block3[2], sc; relu = true)
    _run_folded_conv!(bb.b3_2, bb.b3_1, weights.block3[3], sc; relu = true)

    _run_folded_conv!(bb.b4_0, bb.b3_2, weights.block4[1], sc; relu = true)
    _run_folded_conv!(bb.b4_1, bb.b4_0, weights.block4[2], sc; relu = true)
    _run_folded_conv!(bb.b4_2, bb.b4_1, weights.block4[3], sc; relu = true)

    _run_folded_conv!(bb.b5_0, bb.b4_2, weights.block5[1], sc; relu = true)
    _run_folded_conv!(bb.b5_1, bb.b5_0, weights.block5[2], sc; relu = true)
    _run_folded_conv!(bb.b5_2, bb.b5_1, weights.block5[3], sc; relu = true)
    _run_folded_conv!(bb.b5_3, bb.b5_2, weights.block5[4], sc; relu = true)

    resize_bilinear!(bb.up4, bb.b4_2; align_corners = false)
    resize_bilinear!(bb.up5, bb.b5_3; align_corners = false)
    @inbounds for i in eachindex(bb.fusion_sum, bb.b3_2, bb.up4, bb.up5)
        bb.fusion_sum[i] = bb.b3_2[i] + bb.up4[i] + bb.up5[i]
    end

    _run_folded_conv!(bb.fusion_0, bb.fusion_sum, weights.block_fusion[1], sc; relu = true)
    _run_folded_conv!(bb.fusion_1, bb.fusion_0, weights.block_fusion[2], sc; relu = true)
    _run_folded_conv!(bb.feats, bb.fusion_1, weights.block_fusion[3], sc; relu = false)
    return nothing
end

function _tiny_roma_forward_cpu!(
    ws::TinyRoMaCPUWorkspace,
    weights::TinyRoMaCPUWeights,
    img_a::Array{Float32,4},
    img_b::Array{Float32,4},
    exact_softmax::Bool,
)::Nothing
    sc = ws.im2col_scratch
    _tiny_roma_backbone_cpu!(ws.bb_a, weights, img_a, sc)
    _tiny_roma_backbone_cpu!(ws.bb_b, weights, img_b, sc)
    return _tiny_roma_decode_cpu!(ws, weights, exact_softmax)
end

function _tiny_roma_decode_cpu!(ws::TinyRoMaCPUWorkspace, weights::TinyRoMaCPUWeights, exact_softmax::Bool)
    sc = ws.im2col_scratch
    wpb, hpb = size(ws.bb_b.norm_x, 1), size(ws.bb_b.norm_x, 2)
    w8a, h8a = size(ws.bb_a.feats, 1), size(ws.bb_a.feats, 2)
    w4a, h4a = size(ws.bb_a.b2_1, 1), size(ws.bb_a.b2_1, 2)

    tiny_roma_corr_pos_embed!(ws.coarse_warp, ws.bb_a.feats, ws.bb_b.feats, ws.corr_buf; exact_softmax = exact_softmax)
    plane8 = w8a * h8a
    copyto!(ws.coarse_matches, 1, ws.coarse_warp, 1, 2 * plane8)
    fill!(view(ws.coarse_matches, :, :, 3:3, 1), 0.0f0)

    tiny_roma_warp_and_pack!(ws.packed_coarse, ws.bb_a.feats, ws.bb_b.feats, ws.coarse_matches)
    _run_folded_conv!(ws.coarse_h0, ws.packed_coarse, weights.coarse_hidden[1], sc; relu = true)
    _run_folded_conv!(ws.coarse_h1, ws.coarse_h0, weights.coarse_hidden[2], sc; relu = true)
    _run_folded_conv!(ws.coarse_h2, ws.coarse_h1, weights.coarse_hidden[3], sc; relu = true)
    _run_folded_conv!(ws.coarse_h3, ws.coarse_h2, weights.coarse_hidden[4], sc; relu = true)
    _run_folded_conv!(ws.delta_8, ws.coarse_h3, weights.coarse_out, sc; relu = false)
    tiny_roma_update_matches!(ws.coarse_matches, ws.coarse_matches, ws.delta_8, wpb, hpb)

    resize_bilinear!(ws.coarse_matches_up, ws.coarse_matches; align_corners = false)
    tiny_roma_warp_and_pack!(ws.packed_fine, ws.bb_a.b2_1, ws.bb_b.b2_1, ws.coarse_matches_up)
    _run_folded_conv!(ws.fine_h0, ws.packed_fine, weights.fine_hidden[1], sc; relu = true)
    _run_folded_conv!(ws.fine_h1, ws.fine_h0, weights.fine_hidden[2], sc; relu = true)
    _run_folded_conv!(ws.fine_h2, ws.fine_h1, weights.fine_hidden[3], sc; relu = true)
    _run_folded_conv!(ws.fine_h3, ws.fine_h2, weights.fine_hidden[4], sc; relu = true)
    _run_folded_conv!(ws.delta_4, ws.fine_h3, weights.fine_out, sc; relu = false)
    tiny_roma_update_matches!(ws.fine_matches, ws.coarse_matches_up, ws.delta_4, wpb, hpb)

    plane4 = w4a * h4a
    copyto!(ws.flow_4, 1, ws.fine_matches, 1, 2 * plane4)
    copyto!(ws.cert_4, 1, ws.fine_matches, 2 * plane4 + 1, plane4)
    resize_bilinear!(ws.flow_up, ws.flow_4; align_corners = false)
    resize_bilinear!(ws.cert_up, ws.cert_4; align_corners = false)
    return nothing
end
