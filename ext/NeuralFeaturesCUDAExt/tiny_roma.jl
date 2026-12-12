struct TinyRoMaCUDAWeights{T<:Union{Float32,Float16}}
    block1::NTuple{4,XFeatCUDAConvLayer{T}}
    skip1_weight::CUDA.CuArray{T,4}
    skip1_bias4::CUDA.CuArray{T,4}
    block2::NTuple{2,XFeatCUDAConvLayer{T}}
    block3::NTuple{3,XFeatCUDAConvLayer{T}}
    block4::NTuple{3,XFeatCUDAConvLayer{T}}
    block5::NTuple{4,XFeatCUDAConvLayer{T}}
    block_fusion::NTuple{3,XFeatCUDAConvLayer{T}}
    coarse_hidden::NTuple{4,XFeatCUDAConvLayer{Float32}}
    coarse_out::XFeatCUDAConvLayer{Float32}
    fine_hidden::NTuple{4,XFeatCUDAConvLayer{Float32}}
    fine_out::XFeatCUDAConvLayer{Float32}
    pedantic::Bool
end

function _to_tiny_roma_cuda_weights(
    cpu::NeuralFeatures.TinyRoMaCPUWeights,
    ::Type{T};
    pedantic::Bool,
)::TinyRoMaCUDAWeights{T} where {T<:Union{Float32,Float16}}
    skip1_b4 = CUDA.CuArray(reshape(T.(cpu.skip1_bias), 1, 1, length(cpu.skip1_bias), 1))
    skip1_w = CUDA.CuArray(T === Float32 ? cpu.skip1_weight : T.(cpu.skip1_weight))
    conv = layer -> _to_cuda_conv(layer, T)
    conv32 = layer -> _to_cuda_conv(layer, Float32)
    return TinyRoMaCUDAWeights{T}(
        map(conv, cpu.block1),
        skip1_w,
        skip1_b4,
        map(conv, cpu.block2),
        map(conv, cpu.block3),
        map(conv, cpu.block4),
        map(conv, cpu.block5),
        map(conv, cpu.block_fusion),
        map(conv32, cpu.coarse_hidden),
        conv32(cpu.coarse_out),
        map(conv32, cpu.fine_hidden),
        conv32(cpu.fine_out),
        pedantic,
    )
end

function prepare_tiny_roma_cuda(
    spec::NeuralFeatures.TinyRoMa,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.TinyRoMaCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_tiny_roma_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{
            NeuralFeatures.TinyRoMa,
            NeuralFeatures.CUDABackend,
            P,
            TinyRoMaCUDAWeights{T},
        }(
            spec,
            context,
            weights,
        )
    end
end

mutable struct TinyRoMaBackboneCUDA{T<:Union{Float32,Float16}}
    img_gpu3::CUDA.CuArray{Float32,4}
    img_gpu1::CUDA.CuArray{Float32,4}
    resized3::CUDA.CuArray{Float32,4}
    resized1::CUDA.CuArray{Float32,4}
    mean_tmp::CUDA.CuArray{Float32,4}
    norm_x_f32::CUDA.CuArray{Float32,4}
    norm_x::CUDA.CuArray{T,4}
    b1_0::CUDA.CuArray{T,4}
    b1_1::CUDA.CuArray{T,4}
    b1_2::CUDA.CuArray{T,4}
    b1_3::CUDA.CuArray{T,4}
    skip_pool::CUDA.CuArray{T,4}
    skip_proj::CUDA.CuArray{T,4}
    b2_0::CUDA.CuArray{T,4}
    b2_1::CUDA.CuArray{T,4}
    b2_1_f32::CUDA.CuArray{Float32,4}
    b3_0::CUDA.CuArray{T,4}
    b3_1::CUDA.CuArray{T,4}
    b3_2::CUDA.CuArray{T,4}
    b4_0::CUDA.CuArray{T,4}
    b4_1::CUDA.CuArray{T,4}
    b4_2::CUDA.CuArray{T,4}
    b5_0::CUDA.CuArray{T,4}
    b5_1::CUDA.CuArray{T,4}
    b5_2::CUDA.CuArray{T,4}
    b5_3::CUDA.CuArray{T,4}
    up4::CUDA.CuArray{T,4}
    up5::CUDA.CuArray{T,4}
    fusion_sum::CUDA.CuArray{T,4}
    fusion_0::CUDA.CuArray{T,4}
    fusion_1::CUDA.CuArray{T,4}
    feats::CUDA.CuArray{T,4}
    feats_f32::CUDA.CuArray{Float32,4}
end

function TinyRoMaBackboneCUDA(::Type{T}, h::Int, w::Int) where {T<:Union{Float32,Float16}}
    wp = 32 * fld(w, 32)
    hp = 32 * fld(h, 32)
    (wp > 0 && hp > 0) || throw(ArgumentError("TinyRoMa requires image dimensions >= 32×32, got ($h, $w)"))
    w2, h2 = wp ÷ 2, hp ÷ 2
    w4, h4 = wp ÷ 4, hp ÷ 4
    w8, h8 = wp ÷ 8, hp ÷ 8
    w16, h16 = wp ÷ 16, hp ÷ 16
    w32, h32 = wp ÷ 32, hp ÷ 32
    norm_x_f32 = CUDA.CuArray{Float32,4}(undef, wp, hp, 1, 1)
    norm_x = T === Float32 ? norm_x_f32 : CUDA.CuArray{T,4}(undef, wp, hp, 1, 1)
    b2_1 = CUDA.CuArray{T,4}(undef, w4, h4, 24, 1)
    b2_1_f32 = T === Float32 ? b2_1 : CUDA.CuArray{Float32,4}(undef, w4, h4, 24, 1)
    feats = CUDA.CuArray{T,4}(undef, w8, h8, 64, 1)
    feats_f32 = T === Float32 ? feats : CUDA.CuArray{Float32,4}(undef, w8, h8, 64, 1)
    return TinyRoMaBackboneCUDA{T}(
        CUDA.CuArray{Float32,4}(undef, w, h, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w, h, 1, 1),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 3, 1),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, 1),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, 1),
        norm_x_f32,
        norm_x,
        CUDA.CuArray{T,4}(undef, wp, hp, 4, 1),
        CUDA.CuArray{T,4}(undef, w2, h2, 8, 1),
        CUDA.CuArray{T,4}(undef, w2, h2, 8, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 1, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 24, 1),
        b2_1,
        b2_1_f32,
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, 1),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, 1),
        CUDA.CuArray{T,4}(undef, w16, h16, 64, 1),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, 1),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, 1),
        CUDA.CuArray{T,4}(undef, w32, h32, 128, 1),
        CUDA.CuArray{T,4}(undef, w32, h32, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        CUDA.CuArray{T,4}(undef, w8, h8, 64, 1),
        feats,
        feats_f32,
    )
end

mutable struct TinyRoMaCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    batch::Int
    bb_a::TinyRoMaBackboneCUDA{T}
    bb_b::TinyRoMaBackboneCUDA{T}
    corr_buf::CUDA.CuMatrix{Float32}
    coarse_warp::CUDA.CuArray{Float32,4}
    coarse_matches::CUDA.CuArray{Float32,4}
    packed_coarse::CUDA.CuArray{Float32,4}
    coarse_h0::CUDA.CuArray{Float32,4}
    coarse_h1::CUDA.CuArray{Float32,4}
    coarse_h2::CUDA.CuArray{Float32,4}
    coarse_h3::CUDA.CuArray{Float32,4}
    delta_8::CUDA.CuArray{Float32,4}
    coarse_matches_up::CUDA.CuArray{Float32,4}
    packed_fine::CUDA.CuArray{Float32,4}
    fine_h0::CUDA.CuArray{Float32,4}
    fine_h1::CUDA.CuArray{Float32,4}
    fine_h2::CUDA.CuArray{Float32,4}
    fine_h3::CUDA.CuArray{Float32,4}
    delta_4::CUDA.CuArray{Float32,4}
    fine_matches::CUDA.CuArray{Float32,4}
    flow_4::CUDA.CuArray{Float32,4}
    cert_4::CUDA.CuArray{Float32,4}
    flow_up::CUDA.CuArray{Float32,4}
    cert_up::CUDA.CuArray{Float32,4}
    const in_use::Threads.Atomic{Bool}
end

function tiny_roma_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend,P,TinyRoMaCUDAWeights{T}},
    height_a::Int,
    width_a::Int,
    height_b::Int = height_a,
    width_b::Int = width_a,
    batch::Int = 1,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    batch == 1 || throw(ArgumentError("TinyRoMa batch > 1 is not yet enabled (got batch=$batch)"))
    CUDA.device!(model.context.backend.device) do
    bb_a = TinyRoMaBackboneCUDA(T, height_a, width_a)
    bb_b = TinyRoMaBackboneCUDA(T, height_b, width_b)
    w4a, h4a = size(bb_a.b2_1, 1), size(bb_a.b2_1, 2)
    w8a, h8a = size(bb_a.feats, 1), size(bb_a.feats, 2)
    w8b, h8b = size(bb_b.feats, 1), size(bb_b.feats, 2)

    return TinyRoMaCUDAWorkspace{T}(
        model.context.backend.device,
        height_a,
        width_a,
        height_b,
        width_b,
        batch,
        bb_a,
        bb_b,
        CUDA.CuMatrix{Float32}(undef, w8b * h8b, w8a * h8a),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 2, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 130, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 256, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 256, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 256, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 256, 1),
        CUDA.CuArray{Float32,4}(undef, w8a, h8a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 50, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 64, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 64, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 64, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 64, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 2, 1),
        CUDA.CuArray{Float32,4}(undef, w4a, h4a, 1, 1),
        CUDA.CuArray{Float32,4}(undef, width_a, height_a, 2, 1),
        CUDA.CuArray{Float32,4}(undef, width_a, height_a, 1, 1),
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_tiny_roma_cuda_lease(f::F, ws::TinyRoMaCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("TinyRoMaCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _tiny_roma_input_gpu(bb::TinyRoMaBackboneCUDA, img_in::CUDA.CuArray{Float32,4})
    return _cuda_check_device(img_in, _cuda_device_id(bb.img_gpu3), "TinyRoMa input tensor")
end

function _tiny_roma_input_gpu(bb::TinyRoMaBackboneCUDA, img_in::Array{Float32,4})
    c = size(img_in, 3)
    if c == 3
        copyto!(bb.img_gpu3, img_in)
        return bb.img_gpu3
    elseif c == 1
        copyto!(bb.img_gpu1, img_in)
        return bb.img_gpu1
    else
        return CUDA.CuArray(img_in)
    end
end

function _tiny_roma_backbone_cuda!(
    bb::TinyRoMaBackboneCUDA{T},
    weights::TinyRoMaCUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
)::Nothing where {T<:Union{Float32,Float16}}
    img_gpu = _tiny_roma_input_gpu(bb, img_in)
    c = size(img_gpu, 3)
    wp, hp = size(bb.norm_x, 1), size(bb.norm_x, 2)
    resized = c == 3 ? bb.resized3 : (c == 1 ? bb.resized1 : CUDA.CuArray{Float32,4}(undef, wp, hp, c, 1))
    cuda_resize_bilinear!(resized, img_gpu; align_corners = false)
    cuda_channel_mean_instancenorm2d!(bb.norm_x_f32, resized, bb.mean_tmp; eps = 1.0f-5)
    cuda_cast!(bb.norm_x, bb.norm_x_f32)

    ped = weights.pedantic
    _run_cuda_conv!(bb.b1_0, bb.norm_x, weights.block1[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b1_1, bb.b1_0, weights.block1[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b1_2, bb.b1_1, weights.block1[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b1_3, bb.b1_2, weights.block1[4]; relu = true, pedantic = ped)

    cuda_avgpool2d_4x4_s4!(bb.skip_pool, bb.norm_x)
    cuda_conv2d!(bb.skip_proj, bb.skip_pool, weights.skip1_weight, weights.skip1_bias4; stride = (1, 1), padding = (0, 0), relu = false, pedantic = ped)
    cuda_add!(bb.b1_3, bb.b1_3, bb.skip_proj)

    _run_cuda_conv!(bb.b2_0, bb.b1_3, weights.block2[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b2_1, bb.b2_0, weights.block2[2]; relu = true, pedantic = ped)

    _run_cuda_conv!(bb.b3_0, bb.b2_1, weights.block3[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b3_1, bb.b3_0, weights.block3[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b3_2, bb.b3_1, weights.block3[3]; relu = true, pedantic = ped)

    _run_cuda_conv!(bb.b4_0, bb.b3_2, weights.block4[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b4_1, bb.b4_0, weights.block4[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b4_2, bb.b4_1, weights.block4[3]; relu = true, pedantic = ped)

    _run_cuda_conv!(bb.b5_0, bb.b4_2, weights.block5[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b5_1, bb.b5_0, weights.block5[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b5_2, bb.b5_1, weights.block5[3]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.b5_3, bb.b5_2, weights.block5[4]; relu = true, pedantic = ped)

    cuda_resize_bilinear!(bb.up4, bb.b4_2; align_corners = false)
    cuda_resize_bilinear!(bb.up5, bb.b5_3; align_corners = false)
    cuda_add3!(bb.fusion_sum, bb.b3_2, bb.up4, bb.up5)

    _run_cuda_conv!(bb.fusion_0, bb.fusion_sum, weights.block_fusion[1]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.fusion_1, bb.fusion_0, weights.block_fusion[2]; relu = true, pedantic = ped)
    _run_cuda_conv!(bb.feats, bb.fusion_1, weights.block_fusion[3]; relu = false, pedantic = ped)
    if T !== Float32
        cuda_cast!(bb.b2_1_f32, bb.b2_1)
        cuda_cast!(bb.feats_f32, bb.feats)
    end
    return nothing
end

function _tiny_roma_zero_tail_kernel!(arr, offset::Int, n::Int)
    i = _cuda_operator_index()
    if i <= n
        @inbounds arr[offset + i] = 0.0f0
    end
    return nothing
end

function _tiny_roma_match_images_cuda(
    ws::TinyRoMaCUDAWorkspace{T},
    weights::TinyRoMaCUDAWeights{T},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    exact_softmax::Bool,
) where {T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    (ba == 1 && bb == 1) || throw(ArgumentError("TinyRoMa match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )

    _tiny_roma_backbone_cuda!(ws.bb_a, weights, img_a)
    _tiny_roma_backbone_cuda!(ws.bb_b, weights, img_b)
    return _tiny_roma_match_features_cuda(ws, weights, exact_softmax)
end

function _tiny_roma_match_features_cuda(ws::TinyRoMaCUDAWorkspace, weights::TinyRoMaCUDAWeights, exact_softmax::Bool)
    ha, wa, hb, wb = ws.height_a, ws.width_a, ws.height_b, ws.width_b
    wpb, hpb = size(ws.bb_b.norm_x, 1), size(ws.bb_b.norm_x, 2)
    w8a, h8a = size(ws.bb_a.feats, 1), size(ws.bb_a.feats, 2)
    w4a, h4a = size(ws.bb_a.b2_1, 1), size(ws.bb_a.b2_1, 2)
    threads = _CUDA_OPERATOR_THREADS

    cuda_tiny_roma_corr_pos_embed!(ws.coarse_warp, ws.bb_a.feats_f32, ws.bb_b.feats_f32, ws.corr_buf; exact_softmax = exact_softmax)
    plane8 = w8a * h8a
    copyto!(ws.coarse_matches, 1, ws.coarse_warp, 1, 2 * plane8)
    CUDA.@cuda threads = threads blocks = cld(plane8, threads) _tiny_roma_zero_tail_kernel!(ws.coarse_matches, 2 * plane8, plane8)

    cuda_tiny_roma_warp_and_pack!(ws.packed_coarse, ws.bb_a.feats_f32, ws.bb_b.feats_f32, ws.coarse_matches)
    _run_cuda_conv!(ws.coarse_h0, ws.packed_coarse, weights.coarse_hidden[1]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.coarse_h1, ws.coarse_h0, weights.coarse_hidden[2]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.coarse_h2, ws.coarse_h1, weights.coarse_hidden[3]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.coarse_h3, ws.coarse_h2, weights.coarse_hidden[4]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.delta_8, ws.coarse_h3, weights.coarse_out; relu = false, pedantic = true)
    cuda_tiny_roma_update_matches!(ws.coarse_matches, ws.coarse_matches, ws.delta_8, wpb, hpb)

    cuda_resize_bilinear!(ws.coarse_matches_up, ws.coarse_matches; align_corners = false)
    cuda_tiny_roma_warp_and_pack!(ws.packed_fine, ws.bb_a.b2_1_f32, ws.bb_b.b2_1_f32, ws.coarse_matches_up)
    _run_cuda_conv!(ws.fine_h0, ws.packed_fine, weights.fine_hidden[1]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.fine_h1, ws.fine_h0, weights.fine_hidden[2]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.fine_h2, ws.fine_h1, weights.fine_hidden[3]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.fine_h3, ws.fine_h2, weights.fine_hidden[4]; relu = true, pedantic = true)
    _run_cuda_conv!(ws.delta_4, ws.fine_h3, weights.fine_out; relu = false, pedantic = true)
    cuda_tiny_roma_update_matches!(ws.fine_matches, ws.coarse_matches_up, ws.delta_4, wpb, hpb)

    plane4 = w4a * h4a
    copyto!(ws.flow_4, 1, ws.fine_matches, 1, 2 * plane4)
    copyto!(ws.cert_4, 1, ws.fine_matches, 2 * plane4 + 1, plane4)
    cuda_resize_bilinear!(ws.flow_up, ws.flow_4; align_corners = false)
    cuda_resize_bilinear!(ws.cert_up, ws.cert_4; align_corners = false)

    warp_out = CUDA.CuArray{Float32,3}(undef, 2, wa, ha)
    conf_out = CUDA.CuMatrix{Float32}(undef, wa, ha)
    cuda_tiny_roma_to_dense_warp!(warp_out, conf_out, ws.flow_up, ws.cert_up, wb, hb)
    return NeuralFeatures.DenseWarp(warp_out, conf_out, (ha, wa), (hb, wb))
end

function match_images_tiny_roma_cuda(
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend,P,TinyRoMaCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = tiny_roma_cuda_workspace(matcher, ha, wa, hb, wb, max(ba, bb))
    return _with_tiny_roma_cuda_lease(ws) do leased
        _tiny_roma_match_images_cuda(leased, matcher.weights, img_a, img_b, matcher.spec.exact_softmax)
    end
end

function match_images_tiny_roma_cuda!(
    ws::TinyRoMaCUDAWorkspace{T},
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.TinyRoMa,NeuralFeatures.CUDABackend,P,TinyRoMaCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_tiny_roma_cuda_lease(ws) do leased
        _tiny_roma_match_images_cuda(leased, matcher.weights, img_a, img_b, matcher.spec.exact_softmax)
    end
end
