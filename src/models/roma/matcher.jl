function prepare(
    spec::RoMa;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_roma(spec, context, checkpoint_path)
end

function _roma_checkpoint_id(variant::Symbol)
    variant === :outdoor && return :roma_outdoor
    throw(ArgumentError("Default checkpoint registry currently supports variant=:outdoor (got :$variant)"))
end

function _prepare_roma(
    spec::RoMa,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(_roma_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_roma_weights(resolved)
    return PreparedModel{RoMa,CPU,FP32,RoMaCPUWeights}(spec, context, weights)
end

function _prepare_roma(
    spec::RoMa,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare RoMa on CUDABackend.")
    ckpt = checkpoint_info(_roma_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_roma_weights(resolved)
    return Base.invokelatest(ext.prepare_roma_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{RoMa,CPU,FP32,RoMaCPUWeights};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
)
    return RoMaCPUWorkspace(model.spec, height, width, height_b, width_b; batch = batch)
end

function workspace(
    model::PreparedModel{RoMa,CUDABackend,P,W};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    return Base.invokelatest(ext.roma_cuda_workspace, model, height, width, height_b, width_b, batch)
end

function _roma_match_images_cpu(
    ws::RoMaCPUWorkspace,
    weights::RoMaCPUWeights,
    spec::RoMa,
    img_a_whcb::Array{Float32,4},
    img_b_whcb::Array{Float32,4},
)::DenseWarp{Array{Float32,3},Matrix{Float32}}
    wa, ha, _, ba = size(img_a_whcb)
    wb, hb, _, bb = size(img_b_whcb)
    (ba == 1 && bb == 1) || throw(ArgumentError("RoMa match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )
    (ws.coarse_size == spec.coarse_size && ws.upsample_size == spec.upsample_size && ws.upsample == spec.upsample) ||
        throw(ArgumentError("Workspace RoMa resolution config does not match model spec"))

    _roma_forward_cpu!(ws, weights, img_a_whcb, img_b_whcb)
    return _roma_dense_result_cpu(ws)
end

function _roma_dense_result_cpu(ws::RoMaCPUWorkspace)
    ha, wa, hb, wb = ws.height_a, ws.width_a, ws.height_b, ws.width_b
    final_ref = ws.upsample ? ws.ref_u1 : ws.ref_c1
    w_out, h_out = size(final_ref.flow, 1), size(final_ref.flow, 2)
    warp_out = Array{Float32,3}(undef, 2, w_out, h_out)
    conf_out = Matrix{Float32}(undef, w_out, h_out)
    roma_finalize_dense_warp!(warp_out, conf_out, final_ref.flow, final_ref.cert, ws.cert16_up, wb, hb; attenuate_cert = true)
    return DenseWarp(warp_out, conf_out, (ha, wa), (hb, wb))
end

function match_images(
    matcher::PreparedModel{RoMa,CPU,FP32,RoMaCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = workspace(matcher; height = ha, width = wa, height_b = hb, width_b = wb, batch = max(ba, bb))
    return _with_roma_lease(ws) do leased
        _roma_match_images_cpu(leased, matcher.weights, matcher.spec, img_a, img_b)
    end
end

function match_images(
    matcher::PreparedModel{RoMa,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_roma_cuda, matcher, in_a, in_b)
end

function match_images!(
    ws::RoMaCPUWorkspace,
    matcher::PreparedModel{RoMa,CPU,FP32,RoMaCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    return _with_roma_lease(ws) do leased
        _roma_match_images_cpu(leased, matcher.weights, matcher.spec, img_a, img_b)
    end
end

function match_images!(
    ws::AbstractWorkspace,
    matcher::PreparedModel{RoMa,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_roma_cuda!, ws, matcher, in_a, in_b)
end
