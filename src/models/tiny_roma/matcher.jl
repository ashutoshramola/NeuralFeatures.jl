function prepare(
    spec::TinyRoMa;
    context::InferenceContext = InferenceContext(),
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
)
    return _prepare_tiny_roma(spec, context, checkpoint_path)
end

function _tiny_roma_checkpoint_id(variant::Symbol)
    variant === :outdoor && return :tiny_roma
    throw(ArgumentError("Default checkpoint registry currently supports variant=:outdoor (got :$variant)"))
end

function _prepare_tiny_roma(
    spec::TinyRoMa,
    context::InferenceContext{CPU,FP32},
    checkpoint_path::Union{Nothing,AbstractString},
)
    ckpt = checkpoint_info(_tiny_roma_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    weights = load_tiny_roma_weights(resolved)
    return PreparedModel{TinyRoMa,CPU,FP32,TinyRoMaCPUWeights}(spec, context, weights)
end

function _prepare_tiny_roma(
    spec::TinyRoMa,
    context::InferenceContext{CUDABackend,P},
    checkpoint_path::Union{Nothing,AbstractString},
) where {P<:AbstractPrecision}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` to prepare TinyRoMa on CUDABackend.")
    ckpt = checkpoint_info(_tiny_roma_checkpoint_id(spec.variant))
    resolved = resolve_checkpoint(ckpt; path = checkpoint_path, verify_hash = true)
    cpu_weights = load_tiny_roma_weights(resolved)
    return Base.invokelatest(ext.prepare_tiny_roma_cuda, spec, context, cpu_weights)
end

function workspace(
    model::PreparedModel{TinyRoMa,CPU,FP32,TinyRoMaCPUWeights};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
)
    return TinyRoMaCPUWorkspace(height, width, height_b, width_b; batch = batch)
end

function workspace(
    model::PreparedModel{TinyRoMa,CUDABackend,P,W};
    height::Int,
    width::Int,
    height_b::Int = height,
    width_b::Int = width,
    batch::Int = 1,
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded. Run `using CUDA, cuDNN` before allocating CUDA workspaces.")
    return Base.invokelatest(ext.tiny_roma_cuda_workspace, model, height, width, height_b, width_b, batch)
end

function _tiny_roma_match_images_cpu(
    ws::TinyRoMaCPUWorkspace,
    weights::TinyRoMaCPUWeights,
    img_a_whcb::Array{Float32,4},
    img_b_whcb::Array{Float32,4},
    exact_softmax::Bool,
)::DenseWarp{Array{Float32,3},Matrix{Float32}}
    wa, ha, _, ba = size(img_a_whcb)
    wb, hb, _, bb = size(img_b_whcb)
    (ba == 1 && bb == 1) || throw(ArgumentError("TinyRoMa match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )

    _tiny_roma_forward_cpu!(ws, weights, img_a_whcb, img_b_whcb, exact_softmax)
    return _tiny_roma_dense_result_cpu(ws)
end

function _tiny_roma_dense_result_cpu(ws::TinyRoMaCPUWorkspace)
    ha, wa, hb, wb = ws.height_a, ws.width_a, ws.height_b, ws.width_b
    warp_out = Array{Float32,3}(undef, 2, wa, ha)
    conf_out = Matrix{Float32}(undef, wa, ha)
    tiny_roma_to_dense_warp!(warp_out, conf_out, ws.flow_up, ws.cert_up, wb, hb)
    return DenseWarp(warp_out, conf_out, (ha, wa), (hb, wb))
end

function match_images(
    matcher::PreparedModel{TinyRoMa,CPU,FP32,TinyRoMaCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = workspace(matcher; height = ha, width = wa, height_b = hb, width_b = wb, batch = max(ba, bb))
    return _with_tiny_roma_lease(ws) do leased
        _tiny_roma_match_images_cpu(leased, matcher.weights, img_a, img_b, matcher.spec.exact_softmax)
    end
end

function match_images(
    matcher::PreparedModel{TinyRoMa,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_tiny_roma_cuda, matcher, in_a, in_b)
end

function match_images!(
    ws::TinyRoMaCPUWorkspace,
    matcher::PreparedModel{TinyRoMa,CPU,FP32,TinyRoMaCPUWeights},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
)
    img_a = _to_whcb_f32(image_a)
    img_b = _to_whcb_f32(image_b)
    return _with_tiny_roma_lease(ws) do leased
        _tiny_roma_match_images_cpu(leased, matcher.weights, img_a, img_b, matcher.spec.exact_softmax)
    end
end

function match_images!(
    ws::AbstractWorkspace,
    matcher::PreparedModel{TinyRoMa,CUDABackend,P,W},
    image_a::Union{AbstractMatrix{<:Real},ImageTensor},
    image_b::Union{AbstractMatrix{<:Real},ImageTensor},
) where {P<:AbstractPrecision,W}
    ext = _cuda_ext()
    ext === nothing && error("CUDA extension not loaded.")
    in_a = _cuda_img_input(image_a)
    in_b = _cuda_img_input(image_b)
    return Base.invokelatest(ext.match_images_tiny_roma_cuda!, ws, matcher, in_a, in_b)
end
