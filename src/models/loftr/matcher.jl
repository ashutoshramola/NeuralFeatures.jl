function prepare(
    spec::LoFTR;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_loftr(spec, context, checkpoint_path)
end

function _loftr_checkpoint_id(variant::Symbol)
    variant === :outdoor && return :loftr_outdoor
    throw(ArgumentError("Default checkpoint registry currently supports variant=:outdoor (got :$variant)"))
end

function _prepare_loftr(
    spec::LoFTR,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(_loftr_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_loftr_weights(resolved)
    return PreparedModel{LoFTR,CPU,FP32,LoFTRCPUWeights}(spec, context, weights)
end

function _prepare_loftr(
    spec::LoFTR,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare LoFTR on CUDABackend.")
    ckpt = checkpoint_info(_loftr_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_loftr_weights(resolved)
    return Base.invokelatest(ext.prepare_loftr_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{LoFTR,CPU,FP32,LoFTRCPUWeights};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
)
    return LoFTRCPUWorkspace(height, width, height_b, width_b; batch = batch)
end

function workspace(
    model::PreparedModel{LoFTR,CUDABackend,P,W};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    return Base.invokelatest(ext.loftr_cuda_workspace, model, height, width, height_b, width_b, batch)
end

function _loftr_match_images_cpu(
    ws::LoFTRCPUWorkspace,
    weights::LoFTRCPUWeights,
    img_a_whcb::Array{Float32,4},
    img_b_whcb::Array{Float32,4},
    threshold::Float32,
)::CoordinateMatches{Matrix{Float32},Vector{Float32}}
    wa, ha, _, ba = size(img_a_whcb)
    wb, hb, _, bb = size(img_b_whcb)
    (ba == 1 && bb == 1) || throw(ArgumentError("LoFTR match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )

    _loftr_backbone_cpu!(ws.fpn_a, weights.backbone, img_a_whcb, ws.im2col_scratch)
    _loftr_backbone_cpu!(ws.fpn_b, weights.backbone, img_b_whcb, ws.im2col_scratch)
    return _loftr_match_features_cpu(ws, weights, threshold)
end

function _loftr_match_features_cpu(ws::LoFTRCPUWorkspace, weights::LoFTRCPUWeights, threshold::Float32)
    _loftr_coarse_transformer_cpu!(ws, weights)
    n_matches = _loftr_coarse_match_cpu!(ws, threshold)

    if n_matches == 0
        return CoordinateMatches(
            Matrix{Float32}(undef, 2, 0),
            Matrix{Float32}(undef, 2, 0),
            Vector{Float32}(undef, 0),
        )
    end

    _loftr_fine_match_cpu!(ws, weights, n_matches)

    wac = ws.width_a ÷ 8
    wbc = ws.width_b ÷ 8
    kpts_a = Matrix{Float32}(undef, 2, n_matches)
    kpts_b = Matrix{Float32}(undef, 2, n_matches)
    scores = Vector{Float32}(undef, n_matches)
    @inbounds for m in 1:n_matches
        ia0 = Int(ws.idx_a[m]) - 1
        ib0 = Int(ws.idx_b[m]) - 1
        xa = Float32(mod(ia0, wac)) * 8.0f0 + 1.0f0
        ya = Float32(fld(ia0, wac)) * 8.0f0 + 1.0f0
        xb = Float32(mod(ib0, wbc)) * 8.0f0 + 4.0f0 * ws.offsets_b[1, m] + 1.0f0
        yb = Float32(fld(ib0, wbc)) * 8.0f0 + 4.0f0 * ws.offsets_b[2, m] + 1.0f0
        kpts_a[1, m] = xa
        kpts_a[2, m] = ya
        kpts_b[1, m] = xb
        kpts_b[2, m] = yb
        scores[m] = ws.mconf[m]
    end
    return CoordinateMatches(kpts_a, kpts_b, scores)
end

function match_images(
    matcher::PreparedModel{LoFTR,CPU,FP32,LoFTRCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = workspace(matcher; height = ha, width = wa, height_b = hb, width_b = wb, batch = max(ba, bb))
    return _with_loftr_lease(ws) do leased
        _loftr_match_images_cpu(leased, matcher.weights, img_a, img_b, matcher.spec.match_threshold)
    end
end

function match_images(
    matcher::PreparedModel{LoFTR,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_loftr_cuda, matcher, in_a, in_b)
end

function match_images!(
    ws::LoFTRCPUWorkspace,
    matcher::PreparedModel{LoFTR,CPU,FP32,LoFTRCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    return _with_loftr_lease(ws) do leased
        _loftr_match_images_cpu(leased, matcher.weights, img_a, img_b, matcher.spec.match_threshold)
    end
end

function match_images!(
    ws::AbstractWorkspace,
    matcher::PreparedModel{LoFTR,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_loftr_cuda!, ws, matcher, in_a, in_b)
end
