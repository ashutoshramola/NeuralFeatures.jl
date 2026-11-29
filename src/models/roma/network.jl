mutable struct RoMaVGGScratchCPU
    s1_a::Array{Float32,4}
    s1_b::Array{Float32,4}
    s2_in::Array{Float32,4}
    s2_a::Array{Float32,4}
    s2_b::Array{Float32,4}
    s4_in::Array{Float32,4}
    s4_a::Array{Float32,4}
    s4_b::Array{Float32,4}
    s8_in::Array{Float32,4}
    s8_a::Array{Float32,4}
    s8_b::Array{Float32,4}
end

function RoMaVGGScratchCPU(w::Int, h::Int)
    w2, h2 = w ÷ 2, h ÷ 2
    w4, h4 = w ÷ 4, h ÷ 4
    w8, h8 = w ÷ 8, h ÷ 8
    return RoMaVGGScratchCPU(
        Array{Float32,4}(undef, w, h, 64, 1),
        Array{Float32,4}(undef, w, h, 64, 1),
        Array{Float32,4}(undef, w2, h2, 64, 1),
        Array{Float32,4}(undef, w2, h2, 128, 1),
        Array{Float32,4}(undef, w2, h2, 128, 1),
        Array{Float32,4}(undef, w4, h4, 128, 1),
        Array{Float32,4}(undef, w4, h4, 256, 1),
        Array{Float32,4}(undef, w4, h4, 256, 1),
        Array{Float32,4}(undef, w8, h8, 256, 1),
        Array{Float32,4}(undef, w8, h8, 512, 1),
        Array{Float32,4}(undef, w8, h8, 512, 1),
    )
end

mutable struct RoMaPyramidCPU
    p1::Array{Float32,4}
    p2::Array{Float32,4}
    p4::Array{Float32,4}
    p8::Array{Float32,4}
end

function RoMaPyramidCPU(w::Int, h::Int)
    return RoMaPyramidCPU(
        Array{Float32,4}(undef, w, h, 9, 1),
        Array{Float32,4}(undef, w ÷ 2, h ÷ 2, 64, 1),
        Array{Float32,4}(undef, w ÷ 4, h ÷ 4, 256, 1),
        Array{Float32,4}(undef, w ÷ 8, h ÷ 8, 512, 1),
    )
end

mutable struct RoMaRefinerScratchCPU
    packed::Array{Float32,4}
    cur::Array{Float32,4}
    tmp::Array{Float32,4}
    delta::Array{Float32,4}
    flow::Array{Float32,4}
    cert::Array{Float32,4}
end

function RoMaRefinerScratchCPU(w::Int, h::Int, ch::Int)
    return RoMaRefinerScratchCPU(
        Array{Float32,4}(undef, w, h, ch, 1),
        Array{Float32,4}(undef, w, h, ch, 1),
        Array{Float32,4}(undef, w, h, ch, 1),
        Array{Float32,4}(undef, w, h, 3, 1),
        Array{Float32,4}(undef, w, h, 2, 1),
        Array{Float32,4}(undef, w, h, 1, 1),
    )
end

mutable struct RoMaCPUWorkspace <: AbstractWorkspace
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    coarse_size::Tuple{Int,Int}
    upsample_size::Tuple{Int,Int}
    upsample::Bool
    batch::Int
    im2col_scratch::Vector{Float32}
    rgb_a_tmp::Array{Float32,4}
    rgb_b_tmp::Array{Float32,4}
    in_a_c::Array{Float32,4}
    in_b_c::Array{Float32,4}
    in_a_u::Array{Float32,4}
    in_b_u::Array{Float32,4}
    vgg_c::RoMaVGGScratchCPU
    vgg_u::RoMaVGGScratchCPU
    pyr_a_c::RoMaPyramidCPU
    pyr_b_c::RoMaPyramidCPU
    pyr_a_u::RoMaPyramidCPU
    pyr_b_u::RoMaPyramidCPU
    patch_proj::Array{Float32,4}
    pos_interp::Array{Float32,4}
    dino_tokens::Matrix{Float32}
    dino_ln::Matrix{Float32}
    dino_q::Matrix{Float32}
    dino_k::Matrix{Float32}
    dino_v::Matrix{Float32}
    dino_attn::Matrix{Float32}
    dino_sdpa_scratch::Matrix{Float32}
    dino_mlp::Matrix{Float32}
    dino_raw16::Array{Float32,4}
    f1_p16::Array{Float32,4}
    f2_p16::Array{Float32,4}
    gp_kyy::Matrix{Float32}
    gp_kxy::Matrix{Float32}
    gp_rhs::Matrix{Float32}
    gp_norm1::Vector{Float32}
    gp_norm2::Vector{Float32}
    gp_post::Array{Float32,4}
    dec_tokens::Matrix{Float32}
    dec_ln::Matrix{Float32}
    dec_q::Matrix{Float32}
    dec_k::Matrix{Float32}
    dec_v::Matrix{Float32}
    dec_attn::Matrix{Float32}
    dec_sdpa_scratch::Matrix{Float32}
    dec_mlp::Matrix{Float32}
    dec_logits::Matrix{Float32}
    ref_c16::RoMaRefinerScratchCPU
    ref_c8::RoMaRefinerScratchCPU
    ref_c4::RoMaRefinerScratchCPU
    ref_c2::RoMaRefinerScratchCPU
    ref_c1::RoMaRefinerScratchCPU
    ref_u8::RoMaRefinerScratchCPU
    ref_u4::RoMaRefinerScratchCPU
    ref_u2::RoMaRefinerScratchCPU
    ref_u1::RoMaRefinerScratchCPU
    cert16_saved::Array{Float32,4}
    cert16_up::Array{Float32,4}
    const in_use::Threads.Atomic{Bool}
end

function RoMaCPUWorkspace(
    spec::RoMa,
    height_a::Int,
    width_a::Int,
    height_b::Int = height_a,
    width_b::Int = width_a;
    batch::Int = 1,
)
    batch == 1 || throw(ArgumentError("RoMa batch > 1 is not yet enabled (got batch=$batch)"))
    (height_a > 0 && width_a > 0 && height_b > 0 && width_b > 0) ||
        throw(ArgumentError("RoMa image dimensions must be positive"))
    hc, wc = spec.coarse_size
    hu, wu = spec.upsample ? spec.upsample_size : spec.coarse_size
    wp, hp = wc ÷ 14, hc ÷ 14
    lp = wp * hp
    ntok = lp + 1

    vgg_c = RoMaVGGScratchCPU(wc, hc)
    vgg_u = (spec.upsample && (wu != wc || hu != hc)) ? RoMaVGGScratchCPU(wu, hu) : vgg_c

    in_a_u = spec.upsample ? Array{Float32,4}(undef, wu, hu, 3, 1) : Array{Float32,4}(undef, 0, 0, 3, 1)
    in_b_u = spec.upsample ? Array{Float32,4}(undef, wu, hu, 3, 1) : Array{Float32,4}(undef, 0, 0, 3, 1)
    pyr_a_u = spec.upsample ? RoMaPyramidCPU(wu, hu) : RoMaPyramidCPU(0, 0)
    pyr_b_u = spec.upsample ? RoMaPyramidCPU(wu, hu) : RoMaPyramidCPU(0, 0)

    ref_u8 = spec.upsample ? RoMaRefinerScratchCPU(wu ÷ 8, hu ÷ 8, 1137) : RoMaRefinerScratchCPU(0, 0, 0)
    ref_u4 = spec.upsample ? RoMaRefinerScratchCPU(wu ÷ 4, hu ÷ 4, 569) : RoMaRefinerScratchCPU(0, 0, 0)
    ref_u2 = spec.upsample ? RoMaRefinerScratchCPU(wu ÷ 2, hu ÷ 2, 144) : RoMaRefinerScratchCPU(0, 0, 0)
    ref_u1 = spec.upsample ? RoMaRefinerScratchCPU(wu, hu, 24) : RoMaRefinerScratchCPU(0, 0, 0)

    return RoMaCPUWorkspace(
        height_a,
        width_a,
        height_b,
        width_b,
        spec.coarse_size,
        spec.upsample_size,
        spec.upsample,
        batch,
        Vector{Float32}(undef, 1_500_000),
        Array{Float32,4}(undef, width_a, height_a, 3, 1),
        Array{Float32,4}(undef, width_b, height_b, 3, 1),
        Array{Float32,4}(undef, wc, hc, 3, 1),
        Array{Float32,4}(undef, wc, hc, 3, 1),
        in_a_u,
        in_b_u,
        vgg_c,
        vgg_u,
        RoMaPyramidCPU(wc, hc),
        RoMaPyramidCPU(wc, hc),
        pyr_a_u,
        pyr_b_u,
        Array{Float32,4}(undef, wp, hp, 1024, 1),
        Array{Float32,4}(undef, wp, hp, 1024, 1),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, 1024, ntok),
        Matrix{Float32}(undef, ntok, min(ntok, 64)),
        Matrix{Float32}(undef, 4096, ntok),
        Array{Float32,4}(undef, wp, hp, 1024, 1),
        Array{Float32,4}(undef, wp, hp, 512, 1),
        Array{Float32,4}(undef, wp, hp, 512, 1),
        Matrix{Float32}(undef, lp, lp),
        Matrix{Float32}(undef, lp, lp),
        Matrix{Float32}(undef, lp, 512),
        Vector{Float32}(undef, lp),
        Vector{Float32}(undef, lp),
        Array{Float32,4}(undef, wp, hp, 512, 1),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, 1024, lp),
        Matrix{Float32}(undef, lp, min(lp, 64)),
        Matrix{Float32}(undef, 4096, lp),
        Matrix{Float32}(undef, 4097, lp),
        RoMaRefinerScratchCPU(wp, hp, 1377),
        RoMaRefinerScratchCPU(wc ÷ 8, hc ÷ 8, 1137),
        RoMaRefinerScratchCPU(wc ÷ 4, hc ÷ 4, 569),
        RoMaRefinerScratchCPU(wc ÷ 2, hc ÷ 2, 144),
        RoMaRefinerScratchCPU(wc, hc, 24),
        ref_u8,
        ref_u4,
        ref_u2,
        ref_u1,
        Array{Float32,4}(undef, wp, hp, 1, 1),
        Array{Float32,4}(undef, wu, hu, 1, 1),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_roma_lease(f::F, ws::RoMaCPUWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("RoMaCPUWorkspace is already in use by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

function _roma_imagenet_normalize!(dst::Array{Float32,4})
    W, H, C, B = size(dst)
    C == 3 || throw(DimensionMismatch("Expected 3 RGB channels for ImageNet normalization, got $C"))
    means = (0.485f0, 0.456f0, 0.406f0)
    inv_stds = (1.0f0 / 0.229f0, 1.0f0 / 0.224f0, 1.0f0 / 0.225f0)
    @inbounds for bi in 1:B, c in 1:3
        m = means[c]
        s = inv_stds[c]
        for y in 1:H, x in 1:W
            dst[x, y, c, bi] = (dst[x, y, c, bi] - m) * s
        end
    end
    return dst
end

function _roma_preprocess_cpu!(dst::Array{Float32,4}, src_whcb::Array{Float32,4}, rgb_tmp::Array{Float32,4})
    src_rgb = if size(src_whcb, 3) == 3
        src_whcb
    elseif size(src_whcb, 3) == 1
        W, H = size(src_whcb, 1), size(src_whcb, 2)
        @inbounds for c in 1:3, y in 1:H, x in 1:W
            rgb_tmp[x, y, c, 1] = src_whcb[x, y, 1, 1]
        end
        rgb_tmp
    else
        throw(DimensionMismatch("RoMa expects 1 or 3 image channels, got $(size(src_whcb, 3))"))
    end
    resize_bicubic!(dst, src_rgb)
    return _roma_imagenet_normalize!(dst)
end

function _roma_vgg_stage_cpu!(
    raw_out::Array{Float32,4},
    raw_alt::Array{Float32,4},
    inp::Array{Float32,4},
    convs::NTuple{N,FoldedConvLayer{Array{Float32,4},Vector{Float32}}},
    scratch::Vector{Float32},
) where {N}
    conv2d!(raw_alt, inp, convs[1].weight, convs[1].bias, scratch; stride = convs[1].stride, padding = convs[1].padding, relu = true)
    conv2d!(raw_out, raw_alt, convs[2].weight, convs[2].bias, scratch; stride = convs[2].stride, padding = convs[2].padding, relu = true)
    if N == 4
        conv2d!(raw_alt, raw_out, convs[3].weight, convs[3].bias, scratch; stride = convs[3].stride, padding = convs[3].padding, relu = true)
        conv2d!(raw_out, raw_alt, convs[4].weight, convs[4].bias, scratch; stride = convs[4].stride, padding = convs[4].padding, relu = true)
    end
    return raw_out
end

function _roma_vgg19_proj_cpu!(
    pyr::RoMaPyramidCPU,
    vgg::RoMaVGGScratchCPU,
    img::Array{Float32,4},
    weights::RoMaCPUWeights,
    scratch::Vector{Float32},
)
    _roma_vgg_stage_cpu!(vgg.s1_a, vgg.s1_b, img, weights.vgg.stage1, scratch)
    conv2d!(pyr.p1, vgg.s1_a, weights.proj1.weight, weights.proj1.bias, scratch; stride = (1, 1), padding = (0, 0), relu = false)
    maxpool2d!(vgg.s2_in, vgg.s1_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cpu!(vgg.s2_a, vgg.s2_b, vgg.s2_in, weights.vgg.stage2, scratch)
    conv2d!(pyr.p2, vgg.s2_a, weights.proj2.weight, weights.proj2.bias, scratch; stride = (1, 1), padding = (0, 0), relu = false)
    maxpool2d!(vgg.s4_in, vgg.s2_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cpu!(vgg.s4_a, vgg.s4_b, vgg.s4_in, weights.vgg.stage3, scratch)
    conv2d!(pyr.p4, vgg.s4_a, weights.proj4.weight, weights.proj4.bias, scratch; stride = (1, 1), padding = (0, 0), relu = false)
    maxpool2d!(vgg.s8_in, vgg.s4_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cpu!(vgg.s8_a, vgg.s8_b, vgg.s8_in, weights.vgg.stage4, scratch)
    conv2d!(pyr.p8, vgg.s8_a, weights.proj8.weight, weights.proj8.bias, scratch; stride = (1, 1), padding = (0, 0), relu = false)
    return pyr
end

function _roma_residual_add_cpu!(dst::Matrix{Float32}, src::Matrix{Float32}, gamma::Nothing)
    @inbounds for j in axes(dst, 2)
        @simd for i in axes(dst, 1)
            dst[i, j] += src[i, j]
        end
    end
    return dst
end

function _roma_residual_add_cpu!(dst::Matrix{Float32}, src::Matrix{Float32}, gamma::Vector{Float32})
    @inbounds for j in axes(dst, 2)
        @simd for i in axes(dst, 1)
            dst[i, j] += gamma[i] * src[i, j]
        end
    end
    return dst
end

function _roma_transformer_block_cpu!(
    tokens::Matrix{Float32},
    ln_buf::Matrix{Float32},
    q_buf::Matrix{Float32},
    k_buf::Matrix{Float32},
    v_buf::Matrix{Float32},
    attn_buf::Matrix{Float32},
    sdpa_scratch::Matrix{Float32},
    mlp_buf::Matrix{Float32},
    blk::RoMaTransformerBlockWeights,
    num_heads::Int,
    scale::Float32,
    eps::Float32,
)
    layernorm!(ln_buf, tokens, blk.norm1_w, blk.norm1_b; eps = eps)
    linear!(q_buf, ln_buf, blk.q_w, blk.q_b)
    linear!(k_buf, ln_buf, blk.k_w, blk.k_b)
    linear!(v_buf, ln_buf, blk.v_w, blk.v_b)
    sdpa!(attn_buf, q_buf, k_buf, v_buf, sdpa_scratch; num_heads = num_heads, scale = scale)
    linear!(ln_buf, attn_buf, blk.proj_w, blk.proj_b)
    _roma_residual_add_cpu!(tokens, ln_buf, blk.ls1_gamma)

    layernorm!(ln_buf, tokens, blk.norm2_w, blk.norm2_b; eps = eps)
    linear!(mlp_buf, ln_buf, blk.fc1_w, blk.fc1_b)
    gelu!(mlp_buf, mlp_buf)
    linear!(ln_buf, mlp_buf, blk.fc2_w, blk.fc2_b)
    _roma_residual_add_cpu!(tokens, ln_buf, blk.ls2_gamma)
    return tokens
end

function _roma_dinov2_proj_cpu!(
    proj16_out::Array{Float32,4},
    img_c::Array{Float32,4},
    ws,
    weights::RoMaCPUWeights,
)
    dino = weights.dinov2
    conv2d!(ws.patch_proj, img_c, dino.patch_weight, dino.patch_bias, ws.im2col_scratch; stride = (14, 14), padding = (0, 0), relu = false)
    wp, hp, dim, _ = size(ws.patch_proj)
    pos_patch = if wp == 37 && hp == 37
        dino.pos_embed_patch
    else
        resize_bicubic!(ws.pos_interp, dino.pos_embed_patch; scale_x = (Float64(wp) + 0.1) / 37.0, scale_y = (Float64(hp) + 0.1) / 37.0)
        ws.pos_interp
    end

    tokens = ws.dino_tokens
    @inbounds for d in 1:dim
        tokens[d, 1] = dino.cls_token[d] + dino.pos_embed_cls[d]
    end
    @inbounds for y in 1:hp, x in 1:wp
        col = (y - 1) * wp + x + 1
        for d in 1:dim
            tokens[d, col] = ws.patch_proj[x, y, d, 1] + pos_patch[x, y, d, 1]
        end
    end

    for blk in dino.blocks
        _roma_transformer_block_cpu!(
            tokens,
            ws.dino_ln,
            ws.dino_q,
            ws.dino_k,
            ws.dino_v,
            ws.dino_attn,
            ws.dino_sdpa_scratch,
            ws.dino_mlp,
            blk,
            16,
            0.125f0,
            1.0f-6,
        )
    end
    layernorm!(ws.dino_ln, tokens, dino.norm_w, dino.norm_b; eps = 1.0f-6)

    raw16 = ws.dino_raw16
    @inbounds for y in 1:hp, x in 1:wp
        col = (y - 1) * wp + x + 1
        for d in 1:dim
            raw16[x, y, d, 1] = ws.dino_ln[d, col]
        end
    end
    conv2d!(proj16_out, raw16, weights.proj16.weight, weights.proj16.bias, ws.im2col_scratch; stride = (1, 1), padding = (0, 0), relu = false)
    return proj16_out
end

function _roma_transformer_decoder_cpu!(
    flow16::Array{Float32,4},
    cert16::Array{Float32,4},
    ws::RoMaCPUWorkspace,
    weights::RoMaCPUWeights,
)
    wp, hp, _, _ = size(ws.gp_post)
    lp = wp * hp
    dec = ws.dec_tokens
    @inbounds for y in 1:hp, x in 1:wp
        col = (y - 1) * wp + x
        for d in 1:512
            dec[d, col] = ws.gp_post[x, y, d, 1]
            dec[512 + d, col] = ws.f1_p16[x, y, d, 1]
        end
    end

    scale = inv(sqrt(128.0f0))
    for blk in weights.dec_blocks
        _roma_transformer_block_cpu!(
            dec,
            ws.dec_ln,
            ws.dec_q,
            ws.dec_k,
            ws.dec_v,
            ws.dec_attn,
            ws.dec_sdpa_scratch,
            ws.dec_mlp,
            blk,
            8,
            scale,
            1.0f-5,
        )
    end
    linear!(ws.dec_logits, dec, weights.dec_to_out_w, weights.dec_to_out_b)
    roma_cls_to_flow_refine!(flow16, cert16, ws.dec_logits; res = 64)
    return flow16, cert16
end

function _roma_conv_refiner_cpu!(
    ref_sc::RoMaRefinerScratchCPU,
    f1_s::Array{Float32,4},
    f2_s::Array{Float32,4},
    refiner::RoMaConvRefinerWeights{Array{Float32,4},Matrix{Float32},Vector{Float32}},
    scale::Int,
    W_full::Int,
    H_full::Int,
    scale_factor::Float32,
    im2col_scratch::Vector{Float32},
)
    roma_conv_refiner_pack!(
        ref_sc.packed,
        f1_s,
        f2_s,
        ref_sc.flow,
        refiner.disp_w,
        refiner.disp_b,
        scale_factor;
        local_corr_radius = refiner.local_corr_radius,
    )
    b1 = refiner.block1
    depthwise_conv2d!(ref_sc.tmp, ref_sc.packed, b1.dw_conv.weight, b1.dw_conv.bias; stride = b1.dw_conv.stride, padding = b1.dw_conv.padding, relu = true)
    conv2d!(ref_sc.cur, ref_sc.tmp, b1.pw_conv.weight, b1.pw_conv.bias, im2col_scratch; stride = b1.pw_conv.stride, padding = b1.pw_conv.padding, relu = false)

    for hb in refiner.hidden_blocks
        depthwise_conv2d!(ref_sc.tmp, ref_sc.cur, hb.dw_conv.weight, hb.dw_conv.bias; stride = hb.dw_conv.stride, padding = hb.dw_conv.padding, relu = true)
        conv2d!(ref_sc.cur, ref_sc.tmp, hb.pw_conv.weight, hb.pw_conv.bias, im2col_scratch; stride = hb.pw_conv.stride, padding = hb.pw_conv.padding, relu = false)
    end

    oc = refiner.out_conv
    conv2d!(ref_sc.delta, ref_sc.cur, oc.weight, oc.bias, im2col_scratch; stride = oc.stride, padding = oc.padding, relu = false)
    roma_update_flow_cert!(ref_sc.flow, ref_sc.cert, ref_sc.delta, scale, W_full, H_full)
    return ref_sc
end

@inline function _roma_step_refiner_cpu!(
    sc_cur::RoMaRefinerScratchCPU,
    sc_next::Union{Nothing,RoMaRefinerScratchCPU},
    f1_s::Array{Float32,4},
    f2_s::Array{Float32,4},
    refiner::RoMaConvRefinerWeights{Array{Float32,4},Matrix{Float32},Vector{Float32}},
    scale::Int,
    W_full::Int,
    H_full::Int,
    scale_factor::Float32,
    scratch::Vector{Float32},
)
    _roma_conv_refiner_cpu!(sc_cur, f1_s, f2_s, refiner, scale, W_full, H_full, scale_factor, scratch)
    if sc_next !== nothing
        resize_bilinear!(sc_next.flow, sc_cur.flow; align_corners = false)
        resize_bilinear!(sc_next.cert, sc_cur.cert; align_corners = false)
    end
    return nothing
end

function _roma_forward_cpu!(
    ws::RoMaCPUWorkspace,
    weights::RoMaCPUWeights,
    img_a_whcb::Array{Float32,4},
    img_b_whcb::Array{Float32,4},
)
    _roma_preprocess_cpu!(ws.in_a_c, img_a_whcb, ws.rgb_a_tmp)
    _roma_preprocess_cpu!(ws.in_b_c, img_b_whcb, ws.rgb_b_tmp)

    _roma_vgg19_proj_cpu!(ws.pyr_a_c, ws.vgg_c, ws.in_a_c, weights, ws.im2col_scratch)
    _roma_vgg19_proj_cpu!(ws.pyr_b_c, ws.vgg_c, ws.in_b_c, weights, ws.im2col_scratch)
    _roma_dinov2_proj_cpu!(ws.f1_p16, ws.in_a_c, ws, weights)
    _roma_dinov2_proj_cpu!(ws.f2_p16, ws.in_b_c, ws, weights)
    if ws.upsample
        _roma_preprocess_cpu!(ws.in_a_u, img_a_whcb, ws.rgb_a_tmp)
        _roma_preprocess_cpu!(ws.in_b_u, img_b_whcb, ws.rgb_b_tmp)
        _roma_vgg19_proj_cpu!(ws.pyr_a_u, ws.vgg_u, ws.in_a_u, weights, ws.im2col_scratch)
        _roma_vgg19_proj_cpu!(ws.pyr_b_u, ws.vgg_u, ws.in_b_u, weights, ws.im2col_scratch)
    end
    return _roma_decode_cpu!(ws, weights)
end

function _roma_decode_cpu!(ws::RoMaCPUWorkspace, weights::RoMaCPUWeights)
    hc, wc = ws.coarse_size
    hu, wu = ws.upsample ? ws.upsample_size : ws.coarse_size

    roma_gp_posterior!(
        ws.gp_post,
        ws.f1_p16,
        ws.f2_p16,
        weights.gp_pos_w,
        weights.gp_pos_b,
        ws.gp_kyy,
        ws.gp_kxy,
        ws.gp_rhs,
        ws.gp_norm1,
        ws.gp_norm2,
    )
    _roma_transformer_decoder_cpu!(ws.ref_c16.flow, ws.ref_c16.cert, ws, weights)

    scale_c = sqrt(Float32(hc * wc) / Float32(560 * 560))
    _roma_conv_refiner_cpu!(ws.ref_c16, ws.f1_p16, ws.f2_p16, weights.refiner16, 16, wc, hc, scale_c, ws.im2col_scratch)
    copyto!(ws.cert16_saved, ws.ref_c16.cert)
    resize_bilinear!(ws.ref_c8.flow, ws.ref_c16.flow; align_corners = false)
    resize_bilinear!(ws.ref_c8.cert, ws.ref_c16.cert; align_corners = false)

    _roma_step_refiner_cpu!(ws.ref_c8, ws.ref_c4, ws.pyr_a_c.p8, ws.pyr_b_c.p8, weights.refiner8, 8, wc, hc, scale_c, ws.im2col_scratch)
    _roma_step_refiner_cpu!(ws.ref_c4, ws.ref_c2, ws.pyr_a_c.p4, ws.pyr_b_c.p4, weights.refiner4, 4, wc, hc, scale_c, ws.im2col_scratch)
    _roma_step_refiner_cpu!(ws.ref_c2, ws.ref_c1, ws.pyr_a_c.p2, ws.pyr_b_c.p2, weights.refiner2, 2, wc, hc, scale_c, ws.im2col_scratch)
    _roma_step_refiner_cpu!(ws.ref_c1, nothing, ws.pyr_a_c.p1, ws.pyr_b_c.p1, weights.refiner1, 1, wc, hc, scale_c, ws.im2col_scratch)

    if ws.upsample
        resize_bilinear!(ws.ref_u8.flow, ws.ref_c1.flow; align_corners = false)
        resize_bilinear!(ws.ref_u8.cert, ws.ref_c1.cert; align_corners = false)

        scale_u = sqrt(Float32(hu * wu) / Float32(560 * 560))
        _roma_step_refiner_cpu!(ws.ref_u8, ws.ref_u4, ws.pyr_a_u.p8, ws.pyr_b_u.p8, weights.refiner8, 8, wu, hu, scale_u, ws.im2col_scratch)
        _roma_step_refiner_cpu!(ws.ref_u4, ws.ref_u2, ws.pyr_a_u.p4, ws.pyr_b_u.p4, weights.refiner4, 4, wu, hu, scale_u, ws.im2col_scratch)
        _roma_step_refiner_cpu!(ws.ref_u2, ws.ref_u1, ws.pyr_a_u.p2, ws.pyr_b_u.p2, weights.refiner2, 2, wu, hu, scale_u, ws.im2col_scratch)
        _roma_step_refiner_cpu!(ws.ref_u1, nothing, ws.pyr_a_u.p1, ws.pyr_b_u.p1, weights.refiner1, 1, wu, hu, scale_u, ws.im2col_scratch)
    end

    resize_bilinear!(ws.cert16_up, ws.cert16_saved; align_corners = false)
    return ws
end
