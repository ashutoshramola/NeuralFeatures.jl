function prepare(
    spec::SuperPoint;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_superpoint(spec, context, checkpoint_path)
end

function _prepare_superpoint(
    spec::SuperPoint,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(:superpoint)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_superpoint_weights(resolved)
    return PreparedModel{SuperPoint,CPU,FP32,SuperPointCPUWeights}(spec, context, weights)
end

function _prepare_superpoint(
    spec::SuperPoint,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare SuperPoint on CUDABackend.")
    ckpt = checkpoint_info(:superpoint)
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_superpoint_weights(resolved)
    return Base.invokelatest(ext.prepare_superpoint_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{SuperPoint,CPU,FP32,SuperPointCPUWeights};
    height::Int,
    width::Int,
    batch::Int = 1,
)
    return SuperPointCPUWorkspace(height, width; batch = batch, max_keypoints = model.spec.max_keypoints)
end

function workspace(
    model::PreparedModel{SuperPoint,CUDABackend,P,W};
    height::Int,
    width::Int,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    return Base.invokelatest(ext.superpoint_cuda_workspace, model, height, width, batch)
end

function _superpoint_extract_cpu(
    ws::SuperPointCPUWorkspace,
    weights::SuperPointCPUWeights,
    img_whcb::Array{Float32,4},
    max_keypoints::Int,
    keypoint_threshold::Float32,
    nms_radius::Int,
)::Features{SuperPointDescriptor,Matrix{Float32},Vector{Float32},Matrix{Float32}}
    w_orig, h_orig, _, b = size(img_whcb)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )
    max_keypoints <= ws.max_keypoints || throw(
        DimensionMismatch("Workspace sized for max_keypoints=$(ws.max_keypoints), got $max_keypoints"),
    )

    _superpoint_forward_cpu!(ws, weights, img_whcb, nms_radius, 4)

    wdet, hdet = size(ws.det_heatmap, 1), size(ws.det_heatmap, 2)
    n_cand = 0
    @inbounds for y in 1:hdet, x in 1:wdet
        sc = ws.det_heatmap[x, y, 1, 1]
        if sc > keypoint_threshold
            n_cand += 1
            ws.cand_xs[n_cand] = Int32(x - 1)
            ws.cand_ys[n_cand] = Int32(y - 1)
            ws.cand_scores[n_cand] = sc
        end
    end

    if n_cand == 0
        return Features(
            SuperPointDescriptor(),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
            Matrix{Float32}(undef, 256, 0),
            (h_orig, w_orig),
        )
    end

    use_topk = max_keypoints < n_cand
    n_sel = if use_topk
        topk_desc!(ws.topk_order, view(ws.cand_scores, 1:n_cand), max_keypoints; n = n_cand)
    else
        n_cand
    end

    w8, h8 = size(ws.desc_map, 1), size(ws.desc_map, 2)
    denom_x = Float32(w8 * 8) - 4.5f0
    denom_y = Float32(h8 * 8) - 4.5f0
    sel_grid = view(ws.sel_grid, :, 1:n_sel)
    kpts_out = Matrix{Float32}(undef, 2, n_sel)
    scores_out = Vector{Float32}(undef, n_sel)

    @inbounds for i in 1:n_sel
        idx = use_topk ? Int(ws.topk_order[i]) : i
        x0 = Float32(ws.cand_xs[idx])
        y0 = Float32(ws.cand_ys[idx])
        sel_grid[1, i] = ((x0 - 3.5f0) / denom_x) * 2.0f0 - 1.0f0
        sel_grid[2, i] = ((y0 - 3.5f0) / denom_y) * 2.0f0 - 1.0f0
        kpts_out[1, i] = x0 + 1.0f0
        kpts_out[2, i] = y0 + 1.0f0
        scores_out[i] = ws.cand_scores[idx]
    end

    descs_out = Matrix{Float32}(undef, 256, n_sel)
    grid_sample_2d!(descs_out, ws.desc_map, sel_grid, 1; mode = :bilinear, align_corners = true)
    l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)

    return Features(SuperPointDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract(
    extractor::PreparedModel{SuperPoint,CPU,FP32,SuperPointCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    w, h, _, b = size(img_whcb)
    ws = workspace(extractor; height = h, width = w, batch = b)
    return _with_sp_lease(ws) do leased
        _superpoint_extract_cpu(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.max_keypoints,
            extractor.spec.keypoint_threshold,
            extractor.spec.nms_radius,
        )
    end
end

function extract(
    extractor::PreparedModel{SuperPoint,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_superpoint_cuda, extractor, img_in)
end

function extract!(
    ws::SuperPointCPUWorkspace,
    extractor::PreparedModel{SuperPoint,CPU,FP32,SuperPointCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    return _with_sp_lease(ws) do leased
        _superpoint_extract_cpu(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.max_keypoints,
            extractor.spec.keypoint_threshold,
            extractor.spec.nms_radius,
        )
    end
end

function extract!(
    ws::AbstractWorkspace,
    extractor::PreparedModel{SuperPoint,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_superpoint_cuda!, ws, extractor, img_in)
end
