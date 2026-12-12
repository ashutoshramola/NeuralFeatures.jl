function prepare(
    spec::XFeat;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_xfeat(spec, context, checkpoint_path)
end

function _prepare_xfeat(
    spec::XFeat,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(:xfeat)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_xfeat_weights(resolved)
    return PreparedModel{XFeat,CPU,FP32,XFeatCPUWeights}(spec, context, weights)
end

function _prepare_xfeat(
    spec::XFeat,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare XFeat on CUDABackend.")
    ckpt = checkpoint_info(:xfeat)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_xfeat_weights(resolved)
    return Base.invokelatest(ext.prepare_xfeat_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{XFeat,CPU,FP32,XFeatCPUWeights};
    height::Int,
    width::Int,
    batch::Int = 1,
)
    height >= 32 && width >= 32 || throw(ArgumentError("XFeat requires image height and width >= 32, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("Batch > 1 workspace for XFeat is not yet enabled (got batch=$batch)"))
    return XFeatCPUWorkspace(height, width; batch = batch, top_k = model.spec.top_k)
end

function workspace(
    model::PreparedModel{XFeat,CUDABackend,P,W};
    height::Int,
    width::Int,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    height >= 32 && width >= 32 || throw(ArgumentError("XFeat requires image height and width >= 32, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("Batch > 1 workspace for XFeat is not yet enabled (got batch=$batch)"))
    return Base.invokelatest(ext.xfeat_cuda_workspace, model, height, width, batch)
end

function _xfeat_sparse_extract(
    ws::XFeatCPUWorkspace,
    weights::XFeatCPUWeights,
    img_whcb::Array{Float32,4},
    top_k::Int,
    detection_threshold::Float32,
)::Features{XFeatDescriptor,Matrix{Float32},Vector{Float32},Matrix{Float32}}
    w_orig, h_orig, _, b = size(img_whcb)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )

    rw, rh = _xfeat_preprocess!(ws, img_whcb)
    _xfeat_forward_backbone!(ws, weights)

    wp = size(ws.norm_x, 1)
    hp = size(ws.norm_x, 2)

    l2_normalize_channels!(ws.feats_norm, ws.feats_raw; eps = 1.0f-12)
    unpack_keypoint_heatmap!(ws.kp_heatmap, ws.kp_logits)

    n_cand = nms_5x5!(
        ws.nms_xs,
        ws.nms_ys,
        ws.nms_probs,
        ws.kp_heatmap,
        1,
        ws.nms_pool;
        threshold = detection_threshold,
        suppress_origin = true,
    )

    if n_cand == 0
        return Features(
            XFeatDescriptor(),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
            Matrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    # Normalized grid coordinates matching InterpolateSparse2d.normgrid:
    # g = 2 * (x / (Wp - 1)) - 1 (must divide rather than multiply by reciprocal for exact half-integer ties at borders)
    wm1 = Float32(wp - 1)
    hm1 = Float32(hp - 1)
    cand_grid = view(ws.cand_grid, :, 1:n_cand)
    @inbounds for i in 1:n_cand
        cand_grid[1, i] = 2.0f0 * (Float32(ws.nms_xs[i]) / wm1) - 1.0f0
        cand_grid[2, i] = 2.0f0 * (Float32(ws.nms_ys[i]) / hm1) - 1.0f0
    end

    kp_probs = view(ws.cand_kpts_probs, :, 1:n_cand)
    rel_probs = view(ws.cand_rel_probs, :, 1:n_cand)
    grid_sample_2d!(kp_probs, ws.kp_heatmap, cand_grid, 1; mode = :nearest)
    grid_sample_2d!(rel_probs, ws.reliability, cand_grid, 1; mode = :bilinear)

    cand_scores = view(ws.cand_scores, 1:n_cand)
    @inbounds for i in 1:n_cand
        cand_scores[i] = kp_probs[1, i] * rel_probs[1, i]
    end

    n_top = topk_desc!(ws.topk_order, cand_scores, top_k; n = n_cand)
    n_pos = 0
    @inbounds for i in 1:n_top
        idx = Int(ws.topk_order[i])
        if cand_scores[idx] > 0.0f0
            n_pos += 1
        else
            break
        end
    end

    if n_pos == 0
        return Features(
            XFeatDescriptor(),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
            Matrix{Float32}(undef, 64, 0),
            (h_orig, w_orig),
        )
    end

    sel_grid = view(ws.sel_grid, :, 1:n_pos)
    kpts_out = Matrix{Float32}(undef, 2, n_pos)
    scores_out = Vector{Float32}(undef, n_pos)
    @inbounds for i in 1:n_pos
        idx = Int(ws.topk_order[i])
        x0 = Float32(ws.nms_xs[idx])
        y0 = Float32(ws.nms_ys[idx])
        sel_grid[1, i] = cand_grid[1, idx]
        sel_grid[2, i] = cand_grid[2, idx]
        # Rescale back to original image pixels and convert to 1-based Julia pixel centers
        kpts_out[1, i] = x0 * rw + 1.0f0
        kpts_out[2, i] = y0 * rh + 1.0f0
        scores_out[i] = cand_scores[idx]
    end

    descs_out = Matrix{Float32}(undef, 64, n_pos)
    grid_sample_2d!(descs_out, ws.feats_norm, sel_grid, 1; mode = :bicubic)
    l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)

    return Features(XFeatDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract(
    extractor::PreparedModel{XFeat,CPU,FP32,XFeatCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    w, h, _, b = size(img_whcb)
    ws = workspace(extractor; height = h, width = w, batch = b)
    return _with_lease(ws) do leased
        _xfeat_sparse_extract(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function extract(
    extractor::PreparedModel{XFeat,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_xfeat_cuda, extractor, img_in)
end

function extract!(
    ws::XFeatCPUWorkspace,
    extractor::PreparedModel{XFeat,CPU,FP32,XFeatCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    return _with_lease(ws) do leased
        _xfeat_sparse_extract(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.top_k,
            extractor.spec.detection_threshold,
        )
    end
end

function extract!(
    ws::AbstractWorkspace,
    extractor::PreparedModel{XFeat,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_xfeat_cuda!, ws, extractor, img_in)
end

function match_features(
    matcher::MutualNearestNeighbors,
    features_a::Features{F,Matrix{Float32},Vector{Float32},Matrix{Float32}},
    features_b::Features{F,Matrix{Float32},Vector{Float32},Matrix{Float32}},
)::SparseMatches{Vector{Int32},Vector{Float32}} where {F<:DescriptorFamily}
    da, db = features_a.descriptors, features_b.descriptors
    size(da, 1) == size(db, 1) || throw(DimensionMismatch("descriptor widths differ"))
    m = size(da, 2)
    n = size(db, 2)
    cap = min(m, n)
    idx_a = Vector{Int32}(undef, cap)
    idx_b = Vector{Int32}(undef, cap)
    scores = Vector{Float32}(undef, cap)
    scratch = Vector{Float32}(undef, 256 * 256 + 4 * max(m, n, 1))
    cnt = mnn_tiled!(
        idx_a,
        idx_b,
        scores,
        da,
        db,
        scratch;
        min_score = matcher.min_score,
    )
    resize!(idx_a, cnt)
    resize!(idx_b, cnt)
    resize!(scores, cnt)
    return SparseMatches(idx_a, idx_b, scores)
end

function match_features(
    matcher::MutualNearestNeighbors,
    features_a::Features{F},
    features_b::Features{F},
) where {F<:DescriptorFamily}
    size(features_a.descriptors, 1) == size(features_b.descriptors, 1) ||
        throw(DimensionMismatch("descriptor widths differ"))
    ext = _cuda_ext()
    if ext !== nothing && (features_a.descriptors isa ext.CUDA.AnyCuArray ||
                           features_b.descriptors isa ext.CUDA.AnyCuArray)
        return Base.invokelatest(ext.match_features_cuda, matcher, features_a, features_b)
    end
    return match_features(matcher, to_host(features_a), to_host(features_b))
end

function match_features(
    ::MutualNearestNeighbors,
    features_a::Features{F1},
    features_b::Features{F2},
) where {F1<:DescriptorFamily,F2<:DescriptorFamily}
    throw(ArgumentError("MutualNearestNeighbors requires matching descriptor families (got $F1 and $F2)"))
end

function match_images(
    extractor::PreparedModel{XFeat,CPU,FP32,XFeatCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    fa = extract(extractor, image_a)
    fb = extract(extractor, image_b)
    m = match_features(MutualNearestNeighbors(; min_score = -1.0f0), fa, fb)
    k = length(m.indices_a)
    pts_a = Matrix{Float32}(undef, 2, k)
    pts_b = Matrix{Float32}(undef, 2, k)
    @inbounds for i in 1:k
        ia = Int(m.indices_a[i])
        ib = Int(m.indices_b[i])
        pts_a[1, i] = fa.keypoints[1, ia]
        pts_a[2, i] = fa.keypoints[2, ia]
        pts_b[1, i] = fb.keypoints[1, ib]
        pts_b[2, i] = fb.keypoints[2, ib]
    end
    return CoordinateMatches(pts_a, pts_b, m.scores)
end

function match_images(
    extractor::PreparedModel{XFeat,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_a = _cuda_img_input(image_a)
    img_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_xfeat_cuda, extractor, img_a, img_b)
end
