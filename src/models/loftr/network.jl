mutable struct LoFTRFPNCPU
    gray::Array{Float32,4}
    x0::Array{Float32,4}
    b1_a::Array{Float32,4}
    b1_b::Array{Float32,4}
    x1::Array{Float32,4}
    b2_a::Array{Float32,4}
    b2_b::Array{Float32,4}
    b2_skip::Array{Float32,4}
    x2::Array{Float32,4}
    c_a::Array{Float32,4}
    c_b::Array{Float32,4}
    c_skip::Array{Float32,4}
    x3::Array{Float32,4}
    feat_c::Array{Float32,4}
    fpn2_up::Array{Float32,4}
    fpn2_sum::Array{Float32,4}
    fpn2_mid::Array{Float32,4}
    fpn2_out::Array{Float32,4}
    fpn1_up::Array{Float32,4}
    fpn1_sum::Array{Float32,4}
    fpn1_mid::Array{Float32,4}
    feat_f::Array{Float32,4}
end

function LoFTRFPNCPU(h::Int, w::Int)
    wf, hf = w ÷ 2, h ÷ 2
    w4, h4 = w ÷ 4, h ÷ 4
    wc, hc = w ÷ 8, h ÷ 8
    return LoFTRFPNCPU(
        Array{Float32,4}(undef, w, h, 1, 1),
        Array{Float32,4}(undef, wf, hf, 128, 1),
        Array{Float32,4}(undef, wf, hf, 128, 1),
        Array{Float32,4}(undef, wf, hf, 128, 1),
        Array{Float32,4}(undef, wf, hf, 128, 1),
        Array{Float32,4}(undef, w4, h4, 196, 1),
        Array{Float32,4}(undef, w4, h4, 196, 1),
        Array{Float32,4}(undef, w4, h4, 196, 1),
        Array{Float32,4}(undef, w4, h4, 196, 1),
        Array{Float32,4}(undef, wc, hc, 256, 1),
        Array{Float32,4}(undef, wc, hc, 256, 1),
        Array{Float32,4}(undef, wc, hc, 256, 1),
        Array{Float32,4}(undef, wc, hc, 256, 1),
        Array{Float32,4}(undef, wc, hc, 256, 1),
        Array{Float32,4}(undef, w4, h4, 256, 1),
        Array{Float32,4}(undef, w4, h4, 256, 1),
        Array{Float32,4}(undef, w4, h4, 256, 1),
        Array{Float32,4}(undef, w4, h4, 196, 1),
        Array{Float32,4}(undef, wf, hf, 196, 1),
        Array{Float32,4}(undef, wf, hf, 196, 1),
        Array{Float32,4}(undef, wf, hf, 196, 1),
        Array{Float32,4}(undef, wf, hf, 128, 1),
    )
end

mutable struct LoFTRCPUWorkspace <: AbstractWorkspace
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    batch::Int
    im2col_scratch::Vector{Float32}
    fpn_a::LoFTRFPNCPU
    fpn_b::LoFTRFPNCPU
    # Coarse transformer
    feat_c0_tok::Matrix{Float32}
    feat_c1_tok::Matrix{Float32}
    q_c::Matrix{Float32}
    k_c::Matrix{Float32}
    v_c::Matrix{Float32}
    attn_c::Matrix{Float32}
    msg_c::Matrix{Float32}
    cat_c::Matrix{Float32}
    mlp_c::Matrix{Float32}
    out_c::Matrix{Float32}
    kv_c::Array{Float32,3}
    ksum_c::Matrix{Float32}
    z_c::Matrix{Float32}
    # Coarse matching
    sim_buf::Matrix{Float32}
    conf_buf::Matrix{Float32}
    row_max::Vector{Float32}
    col_max::Vector{Float32}
    idx_a::Vector{Int32}
    idx_b::Vector{Int32}
    mconf::Vector{Float32}
    # Fine preprocess & transformer
    win_a::Array{Float32,3}
    win_b::Array{Float32,3}
    c_sel_a::Matrix{Float32}
    c_sel_b::Matrix{Float32}
    c_proj_a::Matrix{Float32}
    c_proj_b::Matrix{Float32}
    cat_cf::Matrix{Float32}
    q_f::Array{Float32,3}
    k_f::Array{Float32,3}
    v_f::Array{Float32,3}
    attn_f::Array{Float32,3}
    msg_f::Array{Float32,3}
    cat_f::Matrix{Float32}
    mlp_f::Matrix{Float32}
    out_f::Matrix{Float32}
    kv_f::Array{Float32,4}
    ksum_f::Array{Float32,3}
    z_f::Array{Float32,3}
    offsets_b::Matrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function LoFTRCPUWorkspace(height_a::Int, width_a::Int, height_b::Int = height_a, width_b::Int = width_a; batch::Int = 1)
    for (name, h, w) in (("image A", height_a, width_a), ("image B", height_b, width_b))
        (h >= 8 && w >= 8 && h % 8 == 0 && w % 8 == 0) ||
            throw(ArgumentError("LoFTR requires $name dimensions divisible by 8 and >= 8, got ($h, $w)"))
    end
    batch == 1 || throw(ArgumentError("LoFTR batch > 1 is not yet enabled (got batch=$batch)"))

    wac, hac = width_a ÷ 8, height_a ÷ 8
    wbc, hbc = width_b ÷ 8, height_b ÷ 8
    la = wac * hac
    lb = wbc * hbc
    max_l = max(la, lb)
    max_matches = min(la, lb)
    scratch_len = max(49 * 256, 256 * 256, 65536)

    return LoFTRCPUWorkspace(
        height_a,
        width_a,
        height_b,
        width_b,
        batch,
        Vector{Float32}(undef, scratch_len),
        LoFTRFPNCPU(height_a, width_a),
        LoFTRFPNCPU(height_b, width_b),
        Matrix{Float32}(undef, 256, la),
        Matrix{Float32}(undef, 256, lb),
        Matrix{Float32}(undef, 256, max_l),
        Matrix{Float32}(undef, 256, max_l),
        Matrix{Float32}(undef, 256, max_l),
        Matrix{Float32}(undef, 256, max_l),
        Matrix{Float32}(undef, 256, max_l),
        Matrix{Float32}(undef, 512, max_l),
        Matrix{Float32}(undef, 512, max_l),
        Matrix{Float32}(undef, 256, max_l),
        Array{Float32,3}(undef, 32, 32, 8),
        Matrix{Float32}(undef, 32, 8),
        Matrix{Float32}(undef, 8, max_l),
        Matrix{Float32}(undef, la, lb),
        Matrix{Float32}(undef, la, lb),
        Vector{Float32}(undef, la),
        Vector{Float32}(undef, lb),
        Vector{Int32}(undef, max_matches),
        Vector{Int32}(undef, max_matches),
        Vector{Float32}(undef, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Matrix{Float32}(undef, 256, max_matches),
        Matrix{Float32}(undef, 256, max_matches),
        Matrix{Float32}(undef, 128, max_matches),
        Matrix{Float32}(undef, 128, max_matches),
        Matrix{Float32}(undef, 256, 25 * max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Array{Float32,3}(undef, 128, 25, max_matches),
        Matrix{Float32}(undef, 256, 25 * max_matches),
        Matrix{Float32}(undef, 256, 25 * max_matches),
        Matrix{Float32}(undef, 128, 25 * max_matches),
        Array{Float32,4}(undef, 16, 16, 8, max_matches),
        Array{Float32,3}(undef, 16, 8, max_matches),
        Array{Float32,3}(undef, 8, 25, max_matches),
        Matrix{Float32}(undef, 2, max_matches),
        Threads.Atomic{Bool}(false),
    )
end

@inline function _with_loftr_lease(f::F, ws::LoFTRCPUWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("LoFTRCPUWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

function _loftr_to_gray!(out::Array{Float32,4}, img::Array{Float32,4})
    w, h, c, b = size(img)
    size(out) == (w, h, 1, b) || throw(DimensionMismatch("Expected grayscale size $((w, h, 1, b)), got $(size(out))"))
    if c == 1
        copyto!(out, img)
    elseif c == 3
        @inbounds for bi in 1:b, y in 1:h, x in 1:w
            out[x, y, 1, bi] = 0.299f0 * img[x, y, 1, bi] + 0.587f0 * img[x, y, 2, bi] + 0.114f0 * img[x, y, 3, bi]
        end
    else
        throw(DimensionMismatch("Expected 1 or 3 image channels, got $c"))
    end
    return out
end

@inline function _run_loftr_conv!(
    out::Array{Float32,4},
    x::Array{Float32,4},
    layer::LoFTRConvLayer{Array{Float32,4},B},
    scratch::Vector{Float32};
    relu::Bool = false,
) where {B}
    return conv2d!(out, x, layer.weight, layer.bias, scratch; stride = layer.stride, padding = layer.padding, relu = relu)
end

@inline function _loftr_add_relu!(dst::Array{Float32,4}, a::Array{Float32,4}, b::Array{Float32,4})
    @inbounds for i in eachindex(dst, a, b)
        v = a[i] + b[i]
        dst[i] = v > 0.0f0 ? v : 0.0f0
    end
    return dst
end

function _loftr_backbone_cpu!(
    fpn::LoFTRFPNCPU,
    w::LoFTRFPN82Weights{Array{Float32,4},Vector{Float32}},
    img_whcb::Array{Float32,4},
    sc::Vector{Float32},
)::Nothing
    _loftr_to_gray!(fpn.gray, img_whcb)
    _run_loftr_conv!(fpn.x0, fpn.gray, w.conv1, sc; relu = true)

    # layer1.0 (stride 1, no downsample)
    _run_loftr_conv!(fpn.b1_a, fpn.x0, w.layer1[1].conv1, sc; relu = true)
    _run_loftr_conv!(fpn.b1_b, fpn.b1_a, w.layer1[1].conv2, sc; relu = false)
    _loftr_add_relu!(fpn.b1_a, fpn.x0, fpn.b1_b)
    # layer1.1
    _run_loftr_conv!(fpn.b1_b, fpn.b1_a, w.layer1[2].conv1, sc; relu = true)
    _run_loftr_conv!(fpn.x1, fpn.b1_b, w.layer1[2].conv2, sc; relu = false)
    _loftr_add_relu!(fpn.x1, fpn.b1_a, fpn.x1)

    # layer2.0 (stride 2, downsample)
    _run_loftr_conv!(fpn.b2_a, fpn.x1, w.layer2_0.conv1, sc; relu = true)
    _run_loftr_conv!(fpn.b2_b, fpn.b2_a, w.layer2_0.conv2, sc; relu = false)
    _run_loftr_conv!(fpn.b2_skip, fpn.x1, w.layer2_0.downsample, sc; relu = false)
    _loftr_add_relu!(fpn.b2_a, fpn.b2_skip, fpn.b2_b)
    # layer2.1
    _run_loftr_conv!(fpn.b2_b, fpn.b2_a, w.layer2_1.conv1, sc; relu = true)
    _run_loftr_conv!(fpn.x2, fpn.b2_b, w.layer2_1.conv2, sc; relu = false)
    _loftr_add_relu!(fpn.x2, fpn.b2_a, fpn.x2)

    # layer3.0 (stride 2, downsample)
    _run_loftr_conv!(fpn.c_a, fpn.x2, w.layer3_0.conv1, sc; relu = true)
    _run_loftr_conv!(fpn.c_b, fpn.c_a, w.layer3_0.conv2, sc; relu = false)
    _run_loftr_conv!(fpn.c_skip, fpn.x2, w.layer3_0.downsample, sc; relu = false)
    _loftr_add_relu!(fpn.c_a, fpn.c_skip, fpn.c_b)
    # layer3.1
    _run_loftr_conv!(fpn.c_b, fpn.c_a, w.layer3_1.conv1, sc; relu = true)
    _run_loftr_conv!(fpn.x3, fpn.c_b, w.layer3_1.conv2, sc; relu = false)
    _loftr_add_relu!(fpn.x3, fpn.c_a, fpn.x3)

    # FPN upsample
    _run_loftr_conv!(fpn.feat_c, fpn.x3, w.layer3_outconv, sc; relu = false)

    resize_bilinear!(fpn.fpn2_up, fpn.feat_c; align_corners = true)
    _run_loftr_conv!(fpn.fpn2_sum, fpn.x2, w.layer2_outconv, sc; relu = false)
    @inbounds for i in eachindex(fpn.fpn2_sum, fpn.fpn2_up)
        fpn.fpn2_sum[i] += fpn.fpn2_up[i]
    end
    _run_loftr_conv!(fpn.fpn2_mid, fpn.fpn2_sum, w.layer2_outconv2_0, sc; relu = false)
    loftr_leaky_relu!(fpn.fpn2_mid, fpn.fpn2_mid; slope = 0.01f0)
    _run_loftr_conv!(fpn.fpn2_out, fpn.fpn2_mid, w.layer2_outconv2_3, sc; relu = false)

    resize_bilinear!(fpn.fpn1_up, fpn.fpn2_out; align_corners = true)
    _run_loftr_conv!(fpn.fpn1_sum, fpn.x1, w.layer1_outconv, sc; relu = false)
    @inbounds for i in eachindex(fpn.fpn1_sum, fpn.fpn1_up)
        fpn.fpn1_sum[i] += fpn.fpn1_up[i]
    end
    _run_loftr_conv!(fpn.fpn1_mid, fpn.fpn1_sum, w.layer1_outconv2_0, sc; relu = false)
    loftr_leaky_relu!(fpn.fpn1_mid, fpn.fpn1_mid; slope = 0.01f0)
    _run_loftr_conv!(fpn.feat_f, fpn.fpn1_mid, w.layer1_outconv2_3, sc; relu = false)
    return nothing
end

function _loftr_coarse_layer_cpu!(
    ws::LoFTRCPUWorkspace,
    x::Matrix{Float32},
    src::Matrix{Float32},
    layer::LoFTREncoderLayerWeights{Matrix{Float32},Vector{Float32}},
)::Nothing
    lx = size(x, 2)
    ls = size(src, 2)
    q = view(ws.q_c, :, 1:lx)
    k = view(ws.k_c, :, 1:ls)
    v = view(ws.v_c, :, 1:ls)
    attn = view(ws.attn_c, :, 1:lx)
    msg = view(ws.msg_c, :, 1:lx)
    cat = view(ws.cat_c, :, 1:lx)
    mlp_h = view(ws.mlp_c, :, 1:lx)
    out = view(ws.out_c, :, 1:lx)
    z = view(ws.z_c, :, 1:lx)

    LinearAlgebra.mul!(q, layer.q_proj_w, x)
    LinearAlgebra.mul!(k, layer.k_proj_w, src)
    LinearAlgebra.mul!(v, layer.v_proj_w, src)
    loftr_elu_plus_one!(q, q)
    loftr_elu_plus_one!(k, k)
    loftr_linear_attention!(attn, q, k, v, ws.kv_c, ws.ksum_c, z; num_heads = 8, eps = 1.0f-6)

    LinearAlgebra.mul!(msg, layer.merge_w, attn)
    layernorm!(msg, msg, layer.norm1_w, layer.norm1_b; eps = 1.0f-5)

    @inbounds for j in 1:lx
        for i in 1:256
            cat[i, j] = x[i, j]
        end
        for i in 1:256
            cat[256 + i, j] = msg[i, j]
        end
    end
    linear!(mlp_h, cat, layer.mlp0_w, nothing; relu = true)
    LinearAlgebra.mul!(out, layer.mlp2_w, mlp_h)
    layernorm!(out, out, layer.norm2_w, layer.norm2_b; eps = 1.0f-5)
    @inbounds for i in eachindex(x, out)
        x[i] += out[i]
    end
    return nothing
end

function _loftr_coarse_transformer_cpu!(ws::LoFTRCPUWorkspace, weights::LoFTRCPUWeights)::Nothing
    loftr_pack_posenc2d!(ws.feat_c0_tok, ws.fpn_a.feat_c; temp_bug_fix = false)
    loftr_pack_posenc2d!(ws.feat_c1_tok, ws.fpn_b.feat_c; temp_bug_fix = false)
    for i in 1:8
        layer = weights.coarse_layers[i]
        if weights.coarse_is_self[i]
            _loftr_coarse_layer_cpu!(ws, ws.feat_c0_tok, ws.feat_c0_tok, layer)
            _loftr_coarse_layer_cpu!(ws, ws.feat_c1_tok, ws.feat_c1_tok, layer)
        else
            _loftr_coarse_layer_cpu!(ws, ws.feat_c0_tok, ws.feat_c1_tok, layer)
            _loftr_coarse_layer_cpu!(ws, ws.feat_c1_tok, ws.feat_c0_tok, layer)
        end
    end
    return nothing
end

function _loftr_coarse_match_cpu!(ws::LoFTRCPUWorkspace, threshold::Float32)::Int
    wac, hac = ws.width_a ÷ 8, ws.height_a ÷ 8
    wbc, hbc = ws.width_b ÷ 8, ws.height_b ÷ 8
    return loftr_dual_softmax_match!(
        ws.idx_a,
        ws.idx_b,
        ws.mconf,
        ws.conf_buf,
        ws.sim_buf,
        ws.row_max,
        ws.col_max,
        ws.feat_c0_tok,
        ws.feat_c1_tok,
        wac,
        hac,
        wbc,
        hbc;
        temperature = 0.1f0,
        threshold = threshold,
        border_rm = 2,
    )
end

@inline function _loftr_merge_coarse_fine_cpu!(
    win::AbstractArray{Float32,3},
    c_proj::AbstractMatrix{Float32},
    cat_cf::AbstractMatrix{Float32},
    merge_w::Matrix{Float32},
    merge_b::Vector{Float32},
    n_matches::Int,
)
    cols = 25 * n_matches
    cat_v = view(cat_cf, :, 1:cols)
    @inbounds for m in 1:n_matches, w in 1:25
        col = (m - 1) * 25 + w
        for i in 1:128
            cat_v[i, col] = win[i, w, m]
        end
        for i in 1:128
            cat_v[128 + i, col] = c_proj[i, m]
        end
    end
    win_mat = reshape(view(win, :, :, 1:n_matches), 128, cols)
    linear!(win_mat, cat_v, merge_w, merge_b; relu = false)
    return nothing
end

function _loftr_fine_layer_cpu!(
    ws::LoFTRCPUWorkspace,
    x3::SubArray{Float32,3},
    src3::SubArray{Float32,3},
    layer::LoFTREncoderLayerWeights{Matrix{Float32},Vector{Float32}},
    n_matches::Int,
)::Nothing
    cols = 25 * n_matches
    x2 = reshape(x3, 128, cols)
    src2 = reshape(src3, 128, cols)
    q3 = view(ws.q_f, :, :, 1:n_matches)
    k3 = view(ws.k_f, :, :, 1:n_matches)
    v3 = view(ws.v_f, :, :, 1:n_matches)
    attn3 = view(ws.attn_f, :, :, 1:n_matches)
    msg3 = view(ws.msg_f, :, :, 1:n_matches)
    q2 = reshape(q3, 128, cols)
    k2 = reshape(k3, 128, cols)
    v2 = reshape(v3, 128, cols)
    attn2 = reshape(attn3, 128, cols)
    msg2 = reshape(msg3, 128, cols)
    cat = view(ws.cat_f, :, 1:cols)
    mlp_h = view(ws.mlp_f, :, 1:cols)
    out = view(ws.out_f, :, 1:cols)

    LinearAlgebra.mul!(q2, layer.q_proj_w, x2)
    LinearAlgebra.mul!(k2, layer.k_proj_w, src2)
    LinearAlgebra.mul!(v2, layer.v_proj_w, src2)
    loftr_elu_plus_one!(q2, q2)
    loftr_elu_plus_one!(k2, k2)

    loftr_linear_attention_batched!(attn3, q3, k3, v3, ws.kv_f, ws.ksum_f, ws.z_f, n_matches; num_heads = 8, eps = 1.0f-6)

    LinearAlgebra.mul!(msg2, layer.merge_w, attn2)
    layernorm!(msg2, msg2, layer.norm1_w, layer.norm1_b; eps = 1.0f-5)

    @inbounds for j in 1:cols
        for i in 1:128
            cat[i, j] = x2[i, j]
        end
        for i in 1:128
            cat[128 + i, j] = msg2[i, j]
        end
    end
    linear!(mlp_h, cat, layer.mlp0_w, nothing; relu = true)
    LinearAlgebra.mul!(out, layer.mlp2_w, mlp_h)
    layernorm!(out, out, layer.norm2_w, layer.norm2_b; eps = 1.0f-5)
    @inbounds for j in 1:cols, i in 1:128
        x2[i, j] += out[i, j]
    end
    return nothing
end

function _loftr_fine_match_cpu!(ws::LoFTRCPUWorkspace, weights::LoFTRCPUWeights, n_matches::Int)::Nothing
    wac = ws.width_a ÷ 8
    wbc = ws.width_b ÷ 8
    loftr_unfold_windows!(ws.win_a, ws.fpn_a.feat_f, ws.idx_a, n_matches, wac; W = 5, stride = 4)
    loftr_unfold_windows!(ws.win_b, ws.fpn_b.feat_f, ws.idx_b, n_matches, wbc; W = 5, stride = 4)

    fp = weights.fine_preprocess
    c_sel_a = view(ws.c_sel_a, :, 1:n_matches)
    c_sel_b = view(ws.c_sel_b, :, 1:n_matches)
    @inbounds for m in 1:n_matches
        ia = Int(ws.idx_a[m])
        ib = Int(ws.idx_b[m])
        for c in 1:256
            c_sel_a[c, m] = ws.feat_c0_tok[c, ia]
            c_sel_b[c, m] = ws.feat_c1_tok[c, ib]
        end
    end
    c_proj_a = view(ws.c_proj_a, :, 1:n_matches)
    c_proj_b = view(ws.c_proj_b, :, 1:n_matches)
    linear!(c_proj_a, c_sel_a, fp.down_proj_w, fp.down_proj_b; relu = false)
    linear!(c_proj_b, c_sel_b, fp.down_proj_w, fp.down_proj_b; relu = false)

    _loftr_merge_coarse_fine_cpu!(ws.win_a, c_proj_a, ws.cat_cf, fp.merge_feat_w, fp.merge_feat_b, n_matches)
    _loftr_merge_coarse_fine_cpu!(ws.win_b, c_proj_b, ws.cat_cf, fp.merge_feat_w, fp.merge_feat_b, n_matches)

    wa3 = view(ws.win_a, :, :, 1:n_matches)
    wb3 = view(ws.win_b, :, :, 1:n_matches)
    for i in 1:2
        layer = weights.fine_layers[i]
        if weights.fine_is_self[i]
            _loftr_fine_layer_cpu!(ws, wa3, wa3, layer, n_matches)
            _loftr_fine_layer_cpu!(ws, wb3, wb3, layer, n_matches)
        else
            _loftr_fine_layer_cpu!(ws, wa3, wb3, layer, n_matches)
            _loftr_fine_layer_cpu!(ws, wb3, wa3, layer, n_matches)
        end
    end

    loftr_dsnt_fine_match!(ws.offsets_b, ws.win_a, ws.win_b, n_matches; W = 5)
    return nothing
end
