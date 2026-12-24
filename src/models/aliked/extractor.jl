function prepare(
    spec::ALIKED;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_aliked(spec, context, checkpoint_path)
end

function _aliked_checkpoint_id(variant::Symbol)
    variant === :n16 && return :aliked_n16
    throw(ArgumentError("Default checkpoint registry currently supports variant=:n16 (got :$variant)"))
end

function _prepare_aliked(
    spec::ALIKED,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(_aliked_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_aliked_weights(resolved, spec.variant)
    return PreparedModel{ALIKED,CPU,FP32,ALIKEDCPUWeights}(spec, context, weights)
end

function _prepare_aliked(
    spec::ALIKED,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare ALIKED on CUDABackend.")
    ckpt = checkpoint_info(_aliked_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_aliked_weights(resolved, spec.variant)
    return Base.invokelatest(ext.prepare_aliked_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{ALIKED,CPU,FP32,ALIKEDCPUWeights};
    height::Int,
    width::Int,
    batch::Int = 1,
)
    return ALIKEDCPUWorkspace(height, width; batch = batch, max_keypoints = model.spec.max_keypoints, variant = model.spec.variant)
end

function workspace(
    model::PreparedModel{ALIKED,CUDABackend,P,W};
    height::Int,
    width::Int,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    return Base.invokelatest(ext.aliked_cuda_workspace, model, height, width, batch)
end

function _aliked_dkd_simple_nms!(ws::ALIKEDCPUWorkspace, nms_radius::Int)::Nothing
    heat = ws.score_map
    pool = ws.nms_pool
    mask = ws.nms_mask
    supp = ws.nms_supp
    blocked = ws.nms_blocked

    k = 2 * nms_radius + 1
    kern = (k, k)
    pad = (nms_radius, nms_radius)
    maxpool2d!(pool, heat; kernel = kern, stride = (1, 1), padding = pad)
    @inbounds for i in eachindex(heat, pool, mask)
        mask[i] = ifelse(heat[i] == pool[i], 1.0f0, 0.0f0)
    end
    for _ in 1:2
        maxpool2d!(pool, mask; kernel = kern, stride = (1, 1), padding = pad)
        @inbounds for i in eachindex(pool, heat, supp, blocked)
            is_b = pool[i] > 0.0f0
            blocked[i] = UInt8(is_b)
            supp[i] = ifelse(is_b, 0.0f0, heat[i])
        end
        maxpool2d!(pool, supp; kernel = kern, stride = (1, 1), padding = pad)
        @inbounds for i in eachindex(mask, blocked, supp, pool)
            if blocked[i] == UInt8(0) && supp[i] == pool[i]
                mask[i] = 1.0f0
            end
        end
    end

    w, h = size(heat, 1), size(heat, 2)
    rx = min(nms_radius, w)
    ry = min(nms_radius, h)
    @inbounds begin
        for i in eachindex(supp, heat, mask)
            supp[i] = ifelse(mask[i] != 0.0f0, heat[i], 0.0f0)
        end
        if nms_radius > 0
            supp[1:rx, :, 1, 1] .= 0.0f0
            supp[(w - rx + 1):w, :, 1, 1] .= 0.0f0
            supp[:, 1:ry, 1, 1] .= 0.0f0
            supp[:, (h - ry + 1):h, 1, 1] .= 0.0f0
        end
    end
    return nothing
end

function _aliked_dkd_extract_cpu!(
    ws::ALIKEDCPUWorkspace,
    max_keypoints::Int,
    detection_threshold::Float32,
    nms_radius::Int,
)::Int
    _aliked_dkd_simple_nms!(ws, nms_radius)
    nms_scores = ws.nms_supp
    score_map = ws.score_map
    w, h = size(score_map, 1), size(score_map, 2)

    n_cand = 0
    if detection_threshold > 0.0f0
        @inbounds for y in 1:h, x in 1:w
            s = nms_scores[x, y, 1, 1]
            if s > detection_threshold
                n_cand += 1
                ws.cand_xs[n_cand] = Int32(x - 1)
                ws.cand_ys[n_cand] = Int32(y - 1)
                ws.cand_scores[n_cand] = score_map[x, y, 1, 1]
            end
        end
        if n_cand == 0
            total_sum = 0.0f0
            @inbounds for i in eachindex(score_map)
                total_sum += score_map[i]
            end
            th = total_sum / Float32(w * h)
            @inbounds for y in 1:h, x in 1:w
                s = nms_scores[x, y, 1, 1]
                if s > th
                    n_cand += 1
                    ws.cand_xs[n_cand] = Int32(x - 1)
                    ws.cand_ys[n_cand] = Int32(y - 1)
                    ws.cand_scores[n_cand] = score_map[x, y, 1, 1]
                end
            end
        end
        n_cand == 0 && return 0
        if n_cand > max_keypoints
            n_sel = topk_desc!(ws.topk_order, view(ws.cand_scores, 1:n_cand), max_keypoints; n = n_cand)
            use_order = true
        else
            n_sel = n_cand
            use_order = false
        end
    else
        # NMS writes 0 for a suppressed NaN, so the raw score has to be checked too.
        @inbounds for y in 1:h, x in 1:w
            s = nms_scores[x, y, 1, 1]
            if isfinite(s) && isfinite(score_map[x, y, 1, 1])
                n_cand += 1
                ws.cand_xs[n_cand] = Int32(x - 1)
                ws.cand_ys[n_cand] = Int32(y - 1)
                ws.cand_scores[n_cand] = s
            end
        end
        n_cand == 0 && return 0
        n_sel = topk_desc!(ws.topk_order, view(ws.cand_scores, 1:n_cand), max_keypoints; n = n_cand)
        use_order = true
    end

    wm1 = Float32(w - 1)
    hm1 = Float32(h - 1)
    norm_xy = view(ws.kpts_norm_01, :, 1:n_sel)
    px_xy = view(ws.kpts_px, :, 1:n_sel)

    @inbounds for i in 1:n_sel
        idx = use_order ? Int(ws.topk_order[i]) : i
        x0 = Int(ws.cand_xs[idx])
        y0 = Int(ws.cand_ys[idx])
        ix = x0 + 1
        iy = y0 + 1

        max_v = -Inf32
        for dy in -nms_radius:nms_radius, dx in -nms_radius:nms_radius
            qx = ix + dx
            qy = iy + dy
            if 1 <= qx <= w && 1 <= qy <= h
                v = score_map[qx, qy, 1, 1]
                if isfinite(v) && v > max_v
                    max_v = v
                end
            end
        end

        sum_e = 0.0f0
        sum_x = 0.0f0
        sum_y = 0.0f0
        if isfinite(max_v)
            for dy in -nms_radius:nms_radius, dx in -nms_radius:nms_radius
                qx = ix + dx
                qy = iy + dy
                s_val = if 1 <= qx <= w && 1 <= qy <= h
                    raw = score_map[qx, qy, 1, 1]
                    ifelse(isfinite(raw), raw, 0.0f0)
                else
                    0.0f0
                end
                e = exp((s_val - max_v) / 0.1f0)
                sum_e += e
                sum_x += Float32(dx) * e
                sum_y += Float32(dy) * e
            end
        end
        px = Float32(x0)
        py = Float32(y0)
        if sum_e > 0.0f0 && isfinite(sum_x) && isfinite(sum_y)
            px += sum_x / sum_e
            py += sum_y / sum_e
        end
        px_xy[1, i] = px
        px_xy[2, i] = py
        norm_xy[1, i] = (px / wm1) * 2.0f0 - 1.0f0
        norm_xy[2, i] = (py / hm1) * 2.0f0 - 1.0f0
    end

    score_view = view(ws.kpt_scores_buf, :, 1:n_sel)
    grid_sample_2d!(score_view, score_map, norm_xy, 1; mode = :bilinear, align_corners = true)
    return n_sel
end

function _aliked_sddh_extract_cpu!(
    ws::ALIKEDCPUWorkspace,
    weights::ALIKEDCPUWeights,
    n_sel::Int,
)
    fmap = ws.feature_map
    w, h, dim, _ = size(fmap)
    K = weights.K
    n_pos = weights.n_pos
    px_xy = view(ws.kpts_px, :, 1:n_sel)

    patches = view(ws.patches, :, 1:n_sel)
    @inbounds for i in 1:n_sel
        px = clamp(ifelse(isfinite(px_xy[1, i]), px_xy[1, i], 0.0f0), 0.0f0, Float32(w - 1))
        py = clamp(ifelse(isfinite(px_xy[2, i]), px_xy[2, i], 0.0f0), 0.0f0, Float32(h - 1))
        ix = unsafe_trunc(Int, px)
        iy = unsafe_trunc(Int, py)
        cx0 = clamp(unsafe_trunc(Int, Float32(ix) - Float32(K) * 0.5f0 + 1.0f0), 0, w - 1 - K)
        cy0 = clamp(unsafe_trunc(Int, Float32(iy) - Float32(K) * 0.5f0 + 1.0f0), 0, h - 1 - K)
        row = 0
        for c in 1:dim, ky in 1:K, kx in 1:K
            row += 1
            patches[row, i] = fmap[cx0 + kx, cy0 + ky, c, 1]
        end
    end

    off_h = view(ws.off_h, :, 1:n_sel)
    w0_mat = transpose(reshape(weights.offset_conv0.weight, K * K * dim, 2 * n_pos))
    LinearAlgebra.mul!(off_h, w0_mat, patches)
    b0 = weights.offset_conv0.bias
    @inbounds for j in 1:n_sel, i in 1:(2 * n_pos)
        off_h[i, j] += b0[i]
    end
    selu!(off_h, off_h)

    offsets = view(ws.offsets, :, 1:n_sel)
    w2_mat = transpose(reshape(weights.offset_conv2.weight, 2 * n_pos, 2 * n_pos))
    LinearAlgebra.mul!(offsets, w2_mat, off_h)
    b2 = weights.offset_conv2.bias
    max_off = Float32(max(h, w)) / 4.0f0
    @inbounds for j in 1:n_sel, i in 1:(2 * n_pos)
        offsets[i, j] = clamp(offsets[i, j] + b2[i], -max_off, max_off)
    end

    wm1 = Float32(w - 1)
    hm1 = Float32(h - 1)
    sddh_grid = view(ws.sddh_grid, :, 1:(n_pos * n_sel))
    @inbounds for i in 1:n_sel
        px = px_xy[1, i]
        py = px_xy[2, i]
        base = (i - 1) * n_pos
        for p in 1:n_pos
            col = base + p
            sddh_grid[1, col] = 2.0f0 * (px + offsets[p, i]) / wm1 - 1.0f0
            sddh_grid[2, col] = 2.0f0 * (py + offsets[n_pos + p, i]) / hm1 - 1.0f0
        end
    end

    sampled = view(ws.sddh_sampled, :, 1:(n_pos * n_sel))
    grid_sample_2d!(sampled, fmap, sddh_grid, 1; mode = :bilinear, align_corners = true)

    sf = view(ws.sddh_sf, :, 1:(n_pos * n_sel))
    LinearAlgebra.mul!(sf, weights.sf_conv_w, sampled)
    selu!(sf, sf)

    descs_out = Matrix{Float32}(undef, dim, n_sel)
    LinearAlgebra.mul!(descs_out, weights.agg_weights, reshape(sf, dim * n_pos, n_sel))
    l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)
    return descs_out
end

# Sampling can reach a NaN next to a finite keypoint. Drop such features, and return the
# inputs themselves when there are none.
function _aliked_finite_features(kpts::Matrix{Float32}, scores::Vector{Float32}, descs::Matrix{Float32})
    finite(i) = isfinite(scores[i]) && all(isfinite, view(kpts, :, i)) && all(isfinite, view(descs, :, i))
    all(finite, eachindex(scores)) && return kpts, scores, descs
    keep = filter(finite, eachindex(scores))
    return kpts[:, keep], scores[keep], descs[:, keep]
end

function _aliked_extract_cpu(
    ws::ALIKEDCPUWorkspace,
    weights::ALIKEDCPUWeights,
    img_whcb::Array{Float32,4},
    max_keypoints::Int,
    detection_threshold::Float32,
)::Features{ALIKEDDescriptor,Matrix{Float32},Vector{Float32},Matrix{Float32}}
    w_orig, h_orig, _, b = size(img_whcb)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )
    max_keypoints <= ws.max_keypoints || throw(
        DimensionMismatch("Workspace sized for max_keypoints=$(ws.max_keypoints), got $max_keypoints"),
    )

    _aliked_forward_cpu!(ws, weights, img_whcb)
    n_sel = _aliked_dkd_extract_cpu!(ws, max_keypoints, detection_threshold, 2)
    if n_sel == 0
        return Features(
            ALIKEDDescriptor(),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
            Matrix{Float32}(undef, weights.dim, 0),
            (h_orig, w_orig),
        )
    end

    descs_out = _aliked_sddh_extract_cpu!(ws, weights, n_sel)
    kpts_out = Matrix{Float32}(undef, 2, n_sel)
    scores_out = Vector{Float32}(undef, n_sel)
    @inbounds for i in 1:n_sel
        kpts_out[1, i] = ws.kpts_px[1, i] + 1.0f0
        kpts_out[2, i] = ws.kpts_px[2, i] + 1.0f0
        scores_out[i] = ws.kpt_scores_buf[1, i]
    end
    kpts_out, scores_out, descs_out = _aliked_finite_features(kpts_out, scores_out, descs_out)
    return Features(ALIKEDDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract(
    extractor::PreparedModel{ALIKED,CPU,FP32,ALIKEDCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    w, h, _, b = size(img_whcb)
    ws = workspace(extractor; height = h, width = w, batch = b)
    return _with_aliked_lease(ws) do leased
        _aliked_extract_cpu(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.max_keypoints,
            extractor.spec.detection_threshold,
        )
    end
end

function extract(
    extractor::PreparedModel{ALIKED,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_aliked_cuda, extractor, img_in)
end

function extract!(
    ws::ALIKEDCPUWorkspace,
    extractor::PreparedModel{ALIKED,CPU,FP32,ALIKEDCPUWeights},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_whcb = _to_whcb_f32(image)
    return _with_aliked_lease(ws) do leased
        _aliked_extract_cpu(
            leased,
            extractor.weights,
            img_whcb,
            extractor.spec.max_keypoints,
            extractor.spec.detection_threshold,
        )
    end
end

function extract!(
    ws::AbstractWorkspace,
    extractor::PreparedModel{ALIKED,CUDABackend,P,W},
    image::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    img_in = _cuda_img_input(image)
    return Base.invokelatest(ext.extract_aliked_cuda!, ws, extractor, img_in)
end
