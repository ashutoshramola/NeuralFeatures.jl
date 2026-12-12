function prepare(
    spec::XFeatStar;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_xfeatstar(spec, context, checkpoint_path)
end

function _prepare_xfeatstar(
    spec::XFeatStar,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(:xfeat)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_xfeat_weights(resolved)
    return PreparedModel{XFeatStar,CPU,FP32,XFeatCPUWeights}(spec, context, weights)
end

function _prepare_xfeatstar(
    spec::XFeatStar,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare XFeatStar on CUDABackend.")
    ckpt = checkpoint_info(:xfeat)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_xfeat_weights(resolved)
    return Base.invokelatest(ext.prepare_xfeatstar_cuda, spec, context, cpu_weights)
end

mutable struct XFeatStarWorkspace <: AbstractWorkspace
    height::Int
    width::Int
    top_k::Int
    multiscale::Bool
    ws_s1::Union{Nothing,XFeatCPUWorkspace}
    ws_s2::Union{Nothing,XFeatCPUWorkspace}
    scaled_s1_1::Array{Float32,4}
    scaled_s1_3::Array{Float32,4}
    scaled_s2_1::Array{Float32,4}
    scaled_s2_3::Array{Float32,4}
    img_a_1::Array{Float32,4}
    img_a_3::Array{Float32,4}
    img_b_1::Array{Float32,4}
    img_b_3::Array{Float32,4}
    order_buf::Vector{Int32}
    kpts_a::Matrix{Float32}
    kpts_b::Matrix{Float32}
    descs_a::Matrix{Float32}
    descs_b::Matrix{Float32}
    scales_a::Vector{Float32}
    scales_b::Vector{Float32}
    idx_a::Vector{Int32}
    idx_b::Vector{Int32}
    mnn_scores::Vector{Float32}
    mnn_scratch::Vector{Float32}
    x_in::Matrix{Float32}
    h1::Matrix{Float32}
    h2::Matrix{Float32}
    logits::Matrix{Float32}
    probs::Vector{Float32}
    kept_x1::Vector{Float32}
    kept_y1::Vector{Float32}
    kept_x2::Vector{Float32}
    kept_y2::Vector{Float32}
    kept_conf::Vector{Float32}
    const in_use::Threads.Atomic{Bool}
end

@inline function _with_xfeatstar_lease(f::F, ws::XFeatStarWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("XFeatStarWorkspace is already leased by another active call."))
    end
    try
        return f(ws)
    finally
        ws.in_use[] = false
    end
end

function _xfeatstar_scale_cpu_ws(w::Int, h::Int, scale::Float64, budget::Int)
    ws_dim = scale == 1.0 ? w : floor(Int, w * scale)
    hs_dim = scale == 1.0 ? h : floor(Int, h * scale)
    if budget <= 0 || ws_dim < 32 || hs_dim < 32
        empty4 = Array{Float32,4}(undef, 0, 0, 0, 0)
        return nothing, empty4, empty4, 0
    end
    ws_scale = XFeatCPUWorkspace(hs_dim, ws_dim; batch = 1, top_k = max(budget, 1))
    n_cells = size(ws_scale.feats_raw, 1) * size(ws_scale.feats_raw, 2)
    s1 = scale == 1.0 ? Array{Float32,4}(undef, 0, 0, 0, 0) : Array{Float32,4}(undef, ws_dim, hs_dim, 1, 1)
    s3 = scale == 1.0 ? Array{Float32,4}(undef, 0, 0, 0, 0) : Array{Float32,4}(undef, ws_dim, hs_dim, 3, 1)
    return ws_scale, s1, s3, n_cells
end

function _check_xfeatstar_workspace(spec::XFeatStar, height::Int, width::Int, batch::Int)
    # A zero budget skips the 0.6x pass entirely.
    small_budget, _ = _xfeat_multiscale_budgets(spec.top_k)
    min_extent = spec.multiscale && small_budget > 0 ? 54 : 32
    min(height, width) >= min_extent && batch == 1 ||
        throw(ArgumentError("XFeatStar workspace requires height and width ≥ $min_extent and batch == 1"))
    return nothing
end

function workspace(matcher::PreparedModel{XFeatStar,CPU,FP32,XFeatCPUWeights}; height::Int, width::Int, batch::Int=1)
    _check_xfeatstar_workspace(matcher.spec, height, width, batch)
    top_k = matcher.spec.top_k
    multiscale = matcher.spec.multiscale
    if !multiscale
        ws_s1, s1_1, s1_3, n1 = _xfeatstar_scale_cpu_ws(width, height, 1.0, top_k)
        ws_s2 = nothing
        s2_1 = Array{Float32,4}(undef, 0, 0, 0, 0)
        s2_3 = Array{Float32,4}(undef, 0, 0, 0, 0)
        n2 = 0
    else
        k1, k2 = _xfeat_multiscale_budgets(top_k)
        ws_s1, s1_1, s1_3, n1 = _xfeatstar_scale_cpu_ws(width, height, 0.6, k1)
        ws_s2, s2_1, s2_3, n2 = _xfeatstar_scale_cpu_ws(width, height, 1.3, k2)
    end
    kept_x1 = Float32[]; sizehint!(kept_x1, top_k)
    kept_y1 = Float32[]; sizehint!(kept_y1, top_k)
    kept_x2 = Float32[]; sizehint!(kept_x2, top_k)
    kept_y2 = Float32[]; sizehint!(kept_y2, top_k)
    kept_conf = Float32[]; sizehint!(kept_conf, top_k)

    return XFeatStarWorkspace(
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
        Array{Float32,4}(undef, width, height, 1, 1),
        Array{Float32,4}(undef, width, height, 3, 1),
        Array{Float32,4}(undef, width, height, 1, 1),
        Array{Float32,4}(undef, width, height, 3, 1),
        Vector{Int32}(undef, max(n1, n2, 1)),
        Matrix{Float32}(undef, 2, top_k),
        Matrix{Float32}(undef, 2, top_k),
        Matrix{Float32}(undef, 64, top_k),
        Matrix{Float32}(undef, 64, top_k),
        Vector{Float32}(undef, top_k),
        Vector{Float32}(undef, top_k),
        Vector{Int32}(undef, top_k),
        Vector{Int32}(undef, top_k),
        Vector{Float32}(undef, top_k),
        Vector{Float32}(undef, 256 * 256 + 4 * max(top_k, 1)),
        Matrix{Float32}(undef, 128, top_k),
        Matrix{Float32}(undef, 512, top_k),
        Matrix{Float32}(undef, 512, top_k),
        Matrix{Float32}(undef, 64, top_k),
        Vector{Float32}(undef, 64),
        kept_x1,
        kept_y1,
        kept_x2,
        kept_y2,
        kept_conf,
        Threads.Atomic{Bool}(false),
    )
end

function workspace(matcher::PreparedModel{XFeatStar,CUDABackend,P,W}; height::Int, width::Int, batch::Int=1) where {P,W}
    _check_xfeatstar_workspace(matcher.spec, height, width, batch)
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    return Base.invokelatest(ext.xfeatstar_cuda_workspace, matcher, height, width, batch)
end

function match_images!(ws::XFeatStarWorkspace, matcher::PreparedModel{XFeatStar,CPU,FP32,XFeatCPUWeights},
                       image_a::_InferenceImage, image_b::_InferenceImage)
    expected = (ws.height, ws.width)
    _image_hw(image_a) == _image_hw(image_b) == expected || throw(DimensionMismatch(
        "XFeatStar workspace requires both images to have shape $expected",
    ))
    _image_batch(image_a) == _image_batch(image_b) == 1 ||
        throw(ArgumentError("XFeatStar workspace requires single-image batches"))
    matcher.spec.multiscale == ws.multiscale || throw(ArgumentError(
        "XFeatStar workspace multiscale=$(ws.multiscale) does not match matcher multiscale=$(matcher.spec.multiscale)",
    ))
    matcher.spec.top_k <= ws.top_k || throw(DimensionMismatch(
        "XFeatStar workspace sized for top_k=$(ws.top_k), got $(matcher.spec.top_k)",
    ))
    return _with_xfeatstar_lease(ws) do leased
        img_a = _to_whcb_f32!(leased.img_a_1, leased.img_a_3, image_a)
        img_b = _to_whcb_f32!(leased.img_b_1, leased.img_b_3, image_b)
        na = _xfeat_dense_extract_ws!(
            leased,
            leased.kpts_a,
            leased.descs_a,
            leased.scales_a,
            matcher.weights,
            img_a,
            matcher.spec.top_k,
            matcher.spec.multiscale,
        )
        nb = _xfeat_dense_extract_ws!(
            leased,
            leased.kpts_b,
            leased.descs_b,
            leased.scales_b,
            matcher.weights,
            img_b,
            matcher.spec.top_k,
            matcher.spec.multiscale,
        )
        n_matches = (na == 0 || nb == 0) ? 0 : mnn_tiled!(
            leased.idx_a,
            leased.idx_b,
            leased.mnn_scores,
            view(leased.descs_a, :, 1:na),
            view(leased.descs_b, :, 1:nb),
            leased.mnn_scratch;
            min_score = -1.0f0,
        )
        return _fine_refine_ws!(leased, matcher.weights, n_matches, matcher.spec.confidence_threshold)
    end
end

function match_images!(ws::AbstractWorkspace, matcher::PreparedModel{XFeatStar,CUDABackend,P,W},
                       image_a::_InferenceImage, image_b::_InferenceImage) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_a = _cuda_img_input(image_a)
    img_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_xfeatstar_cuda!, ws, matcher, img_a, img_b)
end

function _xfeat_dense_single_scale(
    weights::XFeatCPUWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    outer_scale::Float64,
)::Tuple{Matrix{Float32},Matrix{Float32},Vector{Float32}}
    w_orig, h_orig, c, b = size(img_whcb)
    b == 1 || throw(ArgumentError("XFeatStar expects batch size 1, got $b"))
    if top_k <= 0
        return (
            Matrix{Float32}(undef, 2, 0),
            Matrix{Float32}(undef, 64, 0),
            Vector{Float32}(undef, 0),
        )
    end

    scaled_img = if outer_scale == 1.0
        img_whcb
    else
        ws_dim = floor(Int, w_orig * outer_scale)
        hs_dim = floor(Int, h_orig * outer_scale)
        (ws_dim >= 32 && hs_dim >= 32) || throw(
            ArgumentError("Scaled image size ($hs_dim, $ws_dim) at scale $outer_scale must be >= 32×32"),
        )
        out = Array{Float32,4}(undef, ws_dim, hs_dim, c, 1)
        scale_f32 = Float32(outer_scale)
        resize_bilinear!(out, img_whcb; scale_x = scale_f32, scale_y = scale_f32)
        out
    end

    w_s, h_s = size(scaled_img, 1), size(scaled_img, 2)
    ws = XFeatCPUWorkspace(h_s, w_s; batch = 1, top_k = max(top_k, 1))
    rw, rh = _xfeat_preprocess!(ws, scaled_img)
    _xfeat_forward_backbone!(ws, weights)

    w8, h8 = size(ws.feats_raw, 1), size(ws.feats_raw, 2)
    n_cells = w8 * h8
    budget = min(n_cells, top_k)

    # Flatten reliability in raster order (x fastest, y slower) matching PyTorch permute(0,2,3,1).reshape(B, -1)
    rel_flat = vec(view(ws.reliability, :, :, 1, 1))
    order = Vector{Int32}(undef, n_cells)
    n_sel = topk_desc!(order, rel_flat, budget; n = n_cells)

    kpts = Matrix{Float32}(undef, 2, n_sel)
    descs = Matrix{Float32}(undef, 64, n_sel)
    inv_s = 1.0f0 / Float32(outer_scale)
    scales = fill(inv_s, n_sel)

    feats_mat = reshape(view(ws.feats_raw, :, :, :, 1), n_cells, 64)
    s_f32 = Float32(outer_scale)

    @inbounds for i in 1:n_sel
        lin = Int(order[i])
        iy = fld(lin - 1, w8)
        ix = (lin - 1) - iy * w8
        kpts[1, i] = (Float32(ix * 8) * rw) / s_f32
        kpts[2, i] = (Float32(iy * 8) * rh) / s_f32
        for d in 1:64
            descs[d, i] = feats_mat[lin, d]
        end
    end
    return kpts, descs, scales
end

@inline function _xfeat_multiscale_budgets(top_k::Int)::Tuple{Int,Int}
    k1 = trunc(Int, top_k * 0.20)
    return k1, top_k - k1
end

function _xfeat_dense_extract(
    weights::XFeatCPUWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    multiscale::Bool,
)::Tuple{Matrix{Float32},Matrix{Float32},Vector{Float32}}
    if !multiscale
        return _xfeat_dense_single_scale(weights, img_whcb, top_k, 1.0)
    end
    k1, k2 = _xfeat_multiscale_budgets(top_k)
    k1 == 0 && return _xfeat_dense_single_scale(weights, img_whcb, k2, 1.3)
    k2 == 0 && return _xfeat_dense_single_scale(weights, img_whcb, k1, 0.6)
    kpts1, descs1, sc1 = _xfeat_dense_single_scale(weights, img_whcb, k1, 0.6)
    kpts2, descs2, sc2 = _xfeat_dense_single_scale(weights, img_whcb, k2, 1.3)
    return hcat(kpts1, kpts2), hcat(descs1, descs2), vcat(sc1, sc2)
end

function _xfeat_dense_single_scale_ws!(
    kpts_out::Matrix{Float32},
    descs_out::Matrix{Float32},
    scales_out::Vector{Float32},
    col_offset::Int,
    order_buf::Vector{Int32},
    ws_scale::Union{Nothing,XFeatCPUWorkspace},
    scaled_buf_1::Array{Float32,4},
    scaled_buf_3::Array{Float32,4},
    weights::XFeatCPUWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    outer_scale::Float64,
)::Int
    w_orig, h_orig, c, b = size(img_whcb)
    b == 1 || throw(ArgumentError("XFeatStar expects batch size 1, got $b"))
    top_k <= 0 && return 0

    ws_dim = outer_scale == 1.0 ? w_orig : floor(Int, w_orig * outer_scale)
    hs_dim = outer_scale == 1.0 ? h_orig : floor(Int, h_orig * outer_scale)
    (ws_dim >= 32 && hs_dim >= 32) || throw(
        ArgumentError("Scaled image size ($hs_dim, $ws_dim) at scale $outer_scale must be >= 32×32"),
    )
    ws_scale === nothing && error("XFeatStar workspace scale buffer missing for scale $outer_scale")

    scaled_img = if outer_scale == 1.0
        img_whcb
    else
        out = c == 1 ? scaled_buf_1 : (c == 3 ? scaled_buf_3 : Array{Float32,4}(undef, ws_dim, hs_dim, c, 1))
        scale_f32 = Float32(outer_scale)
        resize_bilinear!(out, img_whcb; scale_x = scale_f32, scale_y = scale_f32)
        out
    end

    rw, rh = _xfeat_preprocess!(ws_scale, scaled_img)
    _xfeat_forward_backbone!(ws_scale, weights)

    w8, h8 = size(ws_scale.feats_raw, 1), size(ws_scale.feats_raw, 2)
    n_cells = w8 * h8
    budget = min(n_cells, top_k)

    n_sel = topk_desc!(order_buf, vec(ws_scale.reliability), budget; n = n_cells)
    s_f32 = Float32(outer_scale)
    inv_s = 1.0f0 / s_f32
    feats_raw = ws_scale.feats_raw

    @inbounds for i in 1:n_sel
        dst = col_offset + i
        lin = Int(order_buf[i])
        iy = fld(lin - 1, w8)
        ix = (lin - 1) - iy * w8
        kpts_out[1, dst] = (Float32(ix * 8) * rw) / s_f32
        kpts_out[2, dst] = (Float32(iy * 8) * rh) / s_f32
        scales_out[dst] = inv_s
        ix1 = ix + 1
        iy1 = iy + 1
        for d in 1:64
            descs_out[d, dst] = feats_raw[ix1, iy1, d, 1]
        end
    end
    return n_sel
end

function _xfeat_dense_extract_ws!(
    ws::XFeatStarWorkspace,
    kpts_out::Matrix{Float32},
    descs_out::Matrix{Float32},
    scales_out::Vector{Float32},
    weights::XFeatCPUWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    multiscale::Bool,
)::Int
    if !multiscale
        return _xfeat_dense_single_scale_ws!(
            kpts_out, descs_out, scales_out, 0, ws.order_buf,
            ws.ws_s1, ws.scaled_s1_1, ws.scaled_s1_3, weights, img_whcb, top_k, 1.0,
        )
    end
    k1, k2 = _xfeat_multiscale_budgets(top_k)
    n1 = k1 == 0 ? 0 : _xfeat_dense_single_scale_ws!(
        kpts_out, descs_out, scales_out, 0, ws.order_buf,
        ws.ws_s1, ws.scaled_s1_1, ws.scaled_s1_3, weights, img_whcb, k1, 0.6,
    )
    n2 = k2 == 0 ? 0 : _xfeat_dense_single_scale_ws!(
        kpts_out, descs_out, scales_out, n1, ws.order_buf,
        ws.ws_s2, ws.scaled_s2_1, ws.scaled_s2_3, weights, img_whcb, k2, 1.3,
    )
    return n1 + n2
end

function _fine_refine_with_buffers!(
    weights::XFeatCPUWeights,
    kpts_a::Matrix{Float32},
    descs_a::Matrix{Float32},
    scales_a::Vector{Float32},
    kpts_b::Matrix{Float32},
    descs_b::Matrix{Float32},
    idx_a::Vector{Int32},
    idx_b::Vector{Int32},
    n_matches::Int,
    confidence_threshold::Float32,
    x_in::AbstractMatrix{Float32},
    h1::AbstractMatrix{Float32},
    h2::AbstractMatrix{Float32},
    logits::AbstractMatrix{Float32},
    probs::Vector{Float32},
    kept_x1::Vector{Float32},
    kept_y1::Vector{Float32},
    kept_x2::Vector{Float32},
    kept_y2::Vector{Float32},
    kept_conf::Vector{Float32},
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    if n_matches == 0
        return CoordinateMatches(
            Matrix{Float32}(undef, 2, 0),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
        )
    end

    @inbounds for i in 1:n_matches
        ia = Int(idx_a[i])
        ib = Int(idx_b[i])
        for d in 1:64
            x_in[d, i] = descs_a[d, ia]
            x_in[64 + d, i] = descs_b[d, ib]
        end
    end

    linear!(h1, x_in, weights.fine_matcher_hidden[1].weight, weights.fine_matcher_hidden[1].bias; relu = true)
    linear!(h2, h1, weights.fine_matcher_hidden[2].weight, weights.fine_matcher_hidden[2].bias; relu = true)
    linear!(h1, h2, weights.fine_matcher_hidden[3].weight, weights.fine_matcher_hidden[3].bias; relu = true)
    linear!(h2, h1, weights.fine_matcher_hidden[4].weight, weights.fine_matcher_hidden[4].bias; relu = true)
    linear!(logits, h2, weights.fine_matcher_out.weight, weights.fine_matcher_out.bias; relu = false)

    empty!(kept_x1)
    empty!(kept_y1)
    empty!(kept_x2)
    empty!(kept_y2)
    empty!(kept_conf)

    @inbounds for i in 1:n_matches
        max_l = -Inf32
        for c in 1:64
            v = 3.0f0 * logits[c, i]
            logits[c, i] = v
            if v > max_l
                max_l = v
            end
        end
        sum_e = 0.0f0
        for c in 1:64
            e = exp(logits[c, i] - max_l)
            probs[c] = e
            sum_e += e
        end
        inv_s = 1.0f0 / sum_e
        conf = 0.0f0
        dx_exp = 0.0f0
        dy_exp = 0.0f0
        for dy in 0:7, dx in 0:7
            c = 1 + dx + 8 * dy
            p = probs[c] * inv_s
            if p > conf
                conf = p
            end
            dx_exp += Float32(dx - 4) * p
            dy_exp += Float32(dy - 4) * p
        end

        if conf > confidence_threshold
            ia = Int(idx_a[i])
            ib = Int(idx_b[i])
            sc = scales_a[ia]
            push!(kept_x1, kpts_a[1, ia] + dx_exp * sc + 1.0f0)
            push!(kept_y1, kpts_a[2, ia] + dy_exp * sc + 1.0f0)
            push!(kept_x2, kpts_b[1, ib] + 1.0f0)
            push!(kept_y2, kpts_b[2, ib] + 1.0f0)
            push!(kept_conf, conf)
        end
    end

    m = length(kept_conf)
    pts_a = Matrix{Float32}(undef, 2, m)
    pts_b = Matrix{Float32}(undef, 2, m)
    scores_out = Vector{Float32}(undef, m)
    @inbounds for i in 1:m
        pts_a[1, i] = kept_x1[i]
        pts_a[2, i] = kept_y1[i]
        pts_b[1, i] = kept_x2[i]
        pts_b[2, i] = kept_y2[i]
        scores_out[i] = kept_conf[i]
    end
    return CoordinateMatches(pts_a, pts_b, scores_out)
end

function _fine_refine_ws!(
    ws::XFeatStarWorkspace,
    weights::XFeatCPUWeights,
    n_matches::Int,
    confidence_threshold::Float32,
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    return _fine_refine_with_buffers!(
        weights,
        ws.kpts_a,
        ws.descs_a,
        ws.scales_a,
        ws.kpts_b,
        ws.descs_b,
        ws.idx_a,
        ws.idx_b,
        n_matches,
        confidence_threshold,
        view(ws.x_in, :, 1:n_matches),
        view(ws.h1, :, 1:n_matches),
        view(ws.h2, :, 1:n_matches),
        view(ws.logits, :, 1:n_matches),
        ws.probs,
        ws.kept_x1,
        ws.kept_y1,
        ws.kept_x2,
        ws.kept_y2,
        ws.kept_conf,
    )
end

function _fine_refine(
    weights::XFeatCPUWeights,
    kpts_a::Matrix{Float32},
    descs_a::Matrix{Float32},
    scales_a::Vector{Float32},
    kpts_b::Matrix{Float32},
    descs_b::Matrix{Float32},
    idx_a::Vector{Int32},
    idx_b::Vector{Int32},
    n_matches::Int,
    confidence_threshold::Float32,
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    if n_matches == 0
        return CoordinateMatches(
            Matrix{Float32}(undef, 2, 0),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
        )
    end
    return _fine_refine_with_buffers!(
        weights,
        kpts_a,
        descs_a,
        scales_a,
        kpts_b,
        descs_b,
        idx_a,
        idx_b,
        n_matches,
        confidence_threshold,
        Matrix{Float32}(undef, 128, n_matches),
        Matrix{Float32}(undef, 512, n_matches),
        Matrix{Float32}(undef, 512, n_matches),
        Matrix{Float32}(undef, 64, n_matches),
        Vector{Float32}(undef, 64),
        Float32[],
        Float32[],
        Float32[],
        Float32[],
        Float32[],
    )
end

function match_images(
    matcher::PreparedModel{XFeatStar,CPU,FP32,XFeatCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)

    a = _xfeat_dense_extract(
        matcher.weights,
        img_a,
        matcher.spec.top_k,
        matcher.spec.multiscale,
    )
    b = _xfeat_dense_extract(
        matcher.weights,
        img_b,
        matcher.spec.top_k,
        matcher.spec.multiscale,
    )
    return _xfeat_match_dense_cpu(matcher, a, b)
end

function _xfeat_match_dense_cpu(matcher, a, b)
    kpts_a, descs_a, scales_a = a
    kpts_b, descs_b, _ = b
    m = size(descs_a, 2)
    n = size(descs_b, 2)
    cap = min(m, n)
    idx_a = Vector{Int32}(undef, cap)
    idx_b = Vector{Int32}(undef, cap)
    scores = Vector{Float32}(undef, cap)
    scratch = Vector{Float32}(undef, 256 * 256 + 4 * max(m, n, 1))
    n_matches = mnn_tiled!(idx_a, idx_b, scores, descs_a, descs_b, scratch; min_score = -1.0f0)

    return _fine_refine(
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
    )
end

function match_images(
    matcher::PreparedModel{XFeatStar,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_a = _cuda_img_input(image_a)
    img_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_xfeatstar_cuda, matcher, img_a, img_b)
end
