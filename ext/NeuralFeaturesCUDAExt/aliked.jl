struct ALIKEDCUDAConvLayer{T<:Union{Float32,Float16},B<:Union{Nothing,CUDA.CuArray{T,4}}}
    weight::CUDA.CuArray{T,4}
    bias4::B
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct ALIKEDCUDADeformConvLayer{T<:Union{Float32,Float16}}
    offset_weight::CUDA.CuArray{T,4}
    offset_bias4::CUDA.CuArray{T,4}
    regular_weight::CUDA.CuArray{T,4}
    regular_bias::CUDA.CuVector{T}
end

struct ALIKEDCUDABlock1{T<:Union{Float32,Float16}}
    conv1::ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}}
    conv2::ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}}
end

struct ALIKEDCUDAResBlock{C1,C2,T<:Union{Float32,Float16}}
    conv1::C1
    conv2::C2
    downsample::ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}}
end

struct ALIKEDCUDAWeights{T<:Union{Float32,Float16}}
    c1::Int
    c2::Int
    c3::Int
    c4::Int
    dim::Int
    K::Int
    n_pos::Int
    block1::ALIKEDCUDABlock1{T}
    block2::ALIKEDCUDAResBlock{ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}},ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}},T}
    block3::ALIKEDCUDAResBlock{ALIKEDCUDADeformConvLayer{T},ALIKEDCUDADeformConvLayer{T},T}
    block4::ALIKEDCUDAResBlock{ALIKEDCUDADeformConvLayer{T},ALIKEDCUDADeformConvLayer{T},T}
    conv1::ALIKEDCUDAConvLayer{T,Nothing}
    conv2::ALIKEDCUDAConvLayer{T,Nothing}
    conv3::ALIKEDCUDAConvLayer{T,Nothing}
    conv4::ALIKEDCUDAConvLayer{T,Nothing}
    score_head::NTuple{4,ALIKEDCUDAConvLayer{T,Nothing}}
    offset_w0_t::CUDA.CuMatrix{Float32}
    offset_b0::CUDA.CuVector{Float32}
    offset_w2_t::CUDA.CuMatrix{Float32}
    offset_b2::CUDA.CuVector{Float32}
    sf_conv_w::CUDA.CuMatrix{Float32}
    agg_weights::CUDA.CuMatrix{Float32}
    pedantic::Bool
end

function _to_aliked_cuda_conv(
    layer::NeuralFeatures.ALIKEDConvLayer{Array{Float32,4},Vector{Float32}},
    ::Type{T},
)::ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}} where {T<:Union{Float32,Float16}}
    cout = length(layer.bias)
    b4 = CUDA.CuArray(reshape(T.(layer.bias), 1, 1, cout, 1))
    w = CUDA.CuArray(T === Float32 ? layer.weight : T.(layer.weight))
    return ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}}(w, b4, layer.stride, layer.padding)
end

function _to_aliked_cuda_conv(
    layer::NeuralFeatures.ALIKEDConvLayer{Array{Float32,4},Nothing},
    ::Type{T},
)::ALIKEDCUDAConvLayer{T,Nothing} where {T<:Union{Float32,Float16}}
    w = CUDA.CuArray(T === Float32 ? layer.weight : T.(layer.weight))
    return ALIKEDCUDAConvLayer{T,Nothing}(w, nothing, layer.stride, layer.padding)
end

function _to_aliked_cuda_dcn(
    layer::NeuralFeatures.ALIKEDDeformConvLayer{Array{Float32,4},Vector{Float32}},
    ::Type{T},
)::ALIKEDCUDADeformConvLayer{T} where {T<:Union{Float32,Float16}}
    off_w = CUDA.CuArray(T === Float32 ? layer.offset_conv.weight : T.(layer.offset_conv.weight))
    off_b4 = CUDA.CuArray(reshape(T.(layer.offset_conv.bias), 1, 1, length(layer.offset_conv.bias), 1))
    reg_w = CUDA.CuArray(T === Float32 ? layer.regular.weight : T.(layer.regular.weight))
    reg_b = CUDA.CuVector(T === Float32 ? layer.regular.bias : T.(layer.regular.bias))
    return ALIKEDCUDADeformConvLayer{T}(off_w, off_b4, reg_w, reg_b)
end

function _to_aliked_cuda_weights(
    cpu::NeuralFeatures.ALIKEDCPUWeights,
    ::Type{T};
    pedantic::Bool,
)::ALIKEDCUDAWeights{T} where {T<:Union{Float32,Float16}}
    conv = layer -> _to_aliked_cuda_conv(layer, T)
    dcn = layer -> _to_aliked_cuda_dcn(layer, T)
    in0 = cpu.K * cpu.K * cpu.dim
    n2 = 2 * cpu.n_pos
    w0_t = Matrix{Float32}(transpose(reshape(cpu.offset_conv0.weight, in0, n2)))
    w2_t = Matrix{Float32}(transpose(reshape(cpu.offset_conv2.weight, n2, n2)))

    return ALIKEDCUDAWeights{T}(
        cpu.c1,
        cpu.c2,
        cpu.c3,
        cpu.c4,
        cpu.dim,
        cpu.K,
        cpu.n_pos,
        ALIKEDCUDABlock1{T}(conv(cpu.block1.conv1), conv(cpu.block1.conv2)),
        ALIKEDCUDAResBlock{ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}},ALIKEDCUDAConvLayer{T,CUDA.CuArray{T,4}},T}(
            conv(cpu.block2.conv1),
            conv(cpu.block2.conv2),
            conv(cpu.block2.downsample),
        ),
        ALIKEDCUDAResBlock{ALIKEDCUDADeformConvLayer{T},ALIKEDCUDADeformConvLayer{T},T}(
            dcn(cpu.block3.conv1),
            dcn(cpu.block3.conv2),
            conv(cpu.block3.downsample),
        ),
        ALIKEDCUDAResBlock{ALIKEDCUDADeformConvLayer{T},ALIKEDCUDADeformConvLayer{T},T}(
            dcn(cpu.block4.conv1),
            dcn(cpu.block4.conv2),
            conv(cpu.block4.downsample),
        ),
        conv(cpu.conv1),
        conv(cpu.conv2),
        conv(cpu.conv3),
        conv(cpu.conv4),
        (
            conv(cpu.score_head[1]),
            conv(cpu.score_head[2]),
            conv(cpu.score_head[3]),
            conv(cpu.score_head[4]),
        ),
        CUDA.CuMatrix(w0_t),
        CUDA.CuVector(cpu.offset_conv0.bias),
        CUDA.CuMatrix(w2_t),
        CUDA.CuVector(cpu.offset_conv2.bias),
        CUDA.CuMatrix(cpu.sf_conv_w),
        CUDA.CuMatrix(cpu.agg_weights),
        pedantic,
    )
end

function prepare_aliked_cuda(
    spec::NeuralFeatures.ALIKED,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.ALIKEDCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_aliked_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{
            NeuralFeatures.ALIKED,
            NeuralFeatures.CUDABackend,
            P,
            ALIKEDCUDAWeights{T},
        }(
            spec,
            context,
            weights,
        )
    end
end

mutable struct ALIKEDCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height::Int
    width::Int
    batch::Int
    max_keypoints::Int
    variant::Symbol
    dim::Int
    K::Int
    n_pos::Int
    img_gpu3::CUDA.CuArray{Float32,4}
    img_gpu1::CUDA.CuArray{Float32,4}
    rgb_orig::CUDA.CuArray{T,4}
    padded_in::CUDA.CuArray{T,4}
    x1_a::CUDA.CuArray{T,4}
    x1::CUDA.CuArray{T,4}
    p2::CUDA.CuArray{T,4}
    x2_a::CUDA.CuArray{T,4}
    x2::CUDA.CuArray{T,4}
    x2_skip::CUDA.CuArray{T,4}
    p4a::CUDA.CuArray{T,4}
    dcn3_off::CUDA.CuArray{T,4}
    dcn3_col1::CUDA.CuMatrix{T}
    dcn3_col2::CUDA.CuMatrix{T}
    x3_a::CUDA.CuArray{T,4}
    x3::CUDA.CuArray{T,4}
    x3_skip::CUDA.CuArray{T,4}
    p4b::CUDA.CuArray{T,4}
    dcn4_off::CUDA.CuArray{T,4}
    dcn4_col1::CUDA.CuMatrix{T}
    dcn4_col2::CUDA.CuMatrix{T}
    x4_a::CUDA.CuArray{T,4}
    x4::CUDA.CuArray{T,4}
    x4_skip::CUDA.CuArray{T,4}
    c1_out::CUDA.CuArray{T,4}
    c2_out::CUDA.CuArray{T,4}
    c3_out::CUDA.CuArray{T,4}
    c4_out::CUDA.CuArray{T,4}
    up_buf::CUDA.CuArray{T,4}
    x1234::CUDA.CuArray{T,4}
    x1234_f32::CUDA.CuArray{Float32,4}
    sh0::CUDA.CuArray{T,4}
    sh1::CUDA.CuArray{T,4}
    sh2::CUDA.CuArray{T,4}
    score_pad::CUDA.CuArray{T,4}
    score_pad_f32::CUDA.CuArray{Float32,4}
    score_map::CUDA.CuArray{Float32,4}
    fmap_norm_pad::CUDA.CuArray{Float32,4}
    feature_map::CUDA.CuArray{Float32,4}
    # DKD buffers
    nms_pool::CUDA.CuArray{Float32,4}
    nms_mask::CUDA.CuArray{Float32,4}
    nms_supp::CUDA.CuArray{Float32,4}
    nms_blocked::CUDA.CuArray{UInt8,4}
    cand_mask::CUDA.CuVector{Int32}
    cand_offsets::CUDA.CuVector{Int32}
    cand_xs::CUDA.CuVector{Int32}
    cand_ys::CUDA.CuVector{Int32}
    cand_scores::CUDA.CuVector{Float32}
    topk_keys::CUDA.CuVector{UInt64}
    topk_order::CUDA.CuVector{Int32}
    kpts_norm_01::CUDA.CuMatrix{Float32}
    kpts_px::CUDA.CuMatrix{Float32}
    # SDDH buffers
    patches::CUDA.CuMatrix{Float32}
    off_h::CUDA.CuMatrix{Float32}
    offsets::CUDA.CuMatrix{Float32}
    sddh_grid::CUDA.CuMatrix{Float32}
    sddh_sampled::CUDA.CuMatrix{Float32}
    sddh_sf::CUDA.CuMatrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function aliked_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.ALIKED,NeuralFeatures.CUDABackend,P,ALIKEDCUDAWeights{T}},
    height::Int,
    width::Int,
    batch::Int,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    height >= 8 && width >= 8 || throw(ArgumentError("ALIKED requires height and width >= 8, got ($height, $width)"))
    batch == 1 || throw(ArgumentError("ALIKED batch > 1 is not yet enabled (got batch=$batch)"))
    CUDA.device!(model.context.backend.device) do
    w_ref = model.weights
    c1, c2, c3, c4 = w_ref.c1, w_ref.c2, w_ref.c3, w_ref.c4
    dim, K, n_pos = w_ref.dim, w_ref.K, w_ref.n_pos
    d4 = dim ÷ 4
    _, _, _, _, wp, hp = NeuralFeatures._aliked_pad_amounts(width, height)
    w2, h2 = wp ÷ 2, hp ÷ 2
    w8, h8 = wp ÷ 8, hp ÷ 8
    w32, h32 = wp ÷ 32, hp ÷ 32
    max_pts = width * height
    max_sel = min(model.spec.max_keypoints, max_pts)

    x1234 = CUDA.CuArray{T,4}(undef, wp, hp, dim, batch)
    x1234_f32 = T === Float32 ? x1234 : CUDA.CuArray{Float32,4}(undef, wp, hp, dim, batch)
    score_pad = CUDA.CuArray{T,4}(undef, wp, hp, 1, batch)
    score_pad_f32 = T === Float32 ? score_pad : CUDA.CuArray{Float32,4}(undef, wp, hp, 1, batch)

    return ALIKEDCUDAWorkspace{T}(
        model.context.backend.device,
        height,
        width,
        batch,
        model.spec.max_keypoints,
        model.spec.variant,
        dim,
        K,
        n_pos,
        CUDA.CuArray{Float32,4}(undef, width, height, 3, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{T,4}(undef, width, height, 3, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, 3, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, c1, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, c1, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, c1, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, c2, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, c2, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, c2, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, c2, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, 18, batch),
        CUDA.CuMatrix{T}(undef, 9 * c2, w8 * h8),
        CUDA.CuMatrix{T}(undef, 9 * c3, w8 * h8),
        CUDA.CuArray{T,4}(undef, w8, h8, c3, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, c3, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, c3, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, c3, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, 18, batch),
        CUDA.CuMatrix{T}(undef, 9 * c3, w32 * h32),
        CUDA.CuMatrix{T}(undef, 9 * c4, w32 * h32),
        CUDA.CuArray{T,4}(undef, w32, h32, c4, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, c4, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, c4, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, d4, batch),
        CUDA.CuArray{T,4}(undef, w2, h2, d4, batch),
        CUDA.CuArray{T,4}(undef, w8, h8, d4, batch),
        CUDA.CuArray{T,4}(undef, w32, h32, d4, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, d4, batch),
        x1234,
        x1234_f32,
        CUDA.CuArray{T,4}(undef, wp, hp, 8, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, 4, batch),
        CUDA.CuArray{T,4}(undef, wp, hp, 4, batch),
        score_pad,
        score_pad_f32,
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, wp, hp, dim, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, dim, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{Float32,4}(undef, width, height, 1, batch),
        CUDA.CuArray{UInt8,4}(undef, width, height, 1, batch),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_pts),
        CUDA.CuVector{Float32}(undef, max_pts),
        CUDA.CuVector{UInt64}(undef, max_pts),
        CUDA.CuVector{Int32}(undef, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2, max_sel),
        CUDA.CuMatrix{Float32}(undef, K * K * dim, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2 * n_pos, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2 * n_pos, max_sel),
        CUDA.CuMatrix{Float32}(undef, 2, n_pos * max_sel),
        CUDA.CuMatrix{Float32}(undef, dim, n_pos * max_sel),
        CUDA.CuMatrix{Float32}(undef, dim, n_pos * max_sel),
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_aliked_cuda_lease(f::F, ws::ALIKEDCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("ALIKEDCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _aliked_input_gpu(ws::ALIKEDCUDAWorkspace, img_in::CUDA.CuArray{Float32,4})
    return _cuda_check_device(img_in, ws.device, "ALIKED input tensor")
end

function _aliked_input_gpu(ws::ALIKEDCUDAWorkspace, img_in::Array{Float32,4})
    c = size(img_in, 3)
    if c == 3
        copyto!(ws.img_gpu3, img_in)
        return ws.img_gpu3
    elseif c == 1
        copyto!(ws.img_gpu1, img_in)
        return ws.img_gpu1
    else
        return CUDA.CuArray(img_in)
    end
end

function _aliked_clamp_kernel!(x, lim::Float32)
    i = _cuda_operator_index()
    if i <= length(x)
        @inbounds x[i] = eltype(x)(clamp(Float32(x[i]), -lim, lim))
    end
    return nothing
end

@inline function _run_cuda_aliked_conv!(
    out::CUDA.CuArray{T,4},
    x::CUDA.CuArray{T,4},
    layer::ALIKEDCUDAConvLayer{T,B};
    selu::Bool = false,
    pedantic::Bool = true,
) where {T<:Union{Float32,Float16},B}
    cuda_conv2d!(out, x, layer.weight, layer.bias4; stride = layer.stride, padding = layer.padding, relu = false, pedantic = pedantic)
    selu && cuda_selu!(out, out)
    return out
end

@inline function _run_cuda_aliked_dcn!(
    out::CUDA.CuArray{T,4},
    off_buf::CUDA.CuArray{T,4},
    col_buf::CUDA.CuMatrix{T},
    x::CUDA.CuArray{T,4},
    layer::ALIKEDCUDADeformConvLayer{T},
    max_off::Float32;
    selu::Bool = false,
    pedantic::Bool = true,
) where {T<:Union{Float32,Float16}}
    cuda_conv2d!(off_buf, x, layer.offset_weight, layer.offset_bias4; stride = (1, 1), padding = (1, 1), relu = false, pedantic = pedantic)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(length(off_buf), threads) _aliked_clamp_kernel!(off_buf, max_off)
    cuda_deform_conv2d!(
        out,
        x,
        off_buf,
        layer.regular_weight,
        layer.regular_bias,
        col_buf;
        stride = (1, 1),
        padding = (1, 1),
        dilation = (1, 1),
        pedantic = pedantic,
    )
    selu && cuda_selu!(out, out)
    return out
end

function _aliked_forward_cuda!(
    ws::ALIKEDCUDAWorkspace{T},
    weights::ALIKEDCUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
)::Nothing where {T<:Union{Float32,Float16}}
    w, h, _, _ = size(img_in)
    pad_left, pad_right, pad_top, pad_bottom, wp, hp = NeuralFeatures._aliked_pad_amounts(w, h)
    ped = weights.pedantic

    img_gpu = _aliked_input_gpu(ws, img_in)
    cuda_grayscale_to_rgb!(ws.rgb_orig, img_gpu)
    cuda_replicate_pad2d!(ws.padded_in, ws.rgb_orig, pad_left, pad_right, pad_top, pad_bottom)

    # block1
    _run_cuda_aliked_conv!(ws.x1_a, ws.padded_in, weights.block1.conv1; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.x1, ws.x1_a, weights.block1.conv2; selu = true, pedantic = ped)

    # pool2 + block2
    cuda_avgpool2d!(ws.p2, ws.x1; kernel = (2, 2), stride = (2, 2), padding = (0, 0), count_include_pad = true)
    _run_cuda_aliked_conv!(ws.x2_a, ws.p2, weights.block2.conv1; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.x2, ws.x2_a, weights.block2.conv2; selu = false, pedantic = ped)
    _run_cuda_aliked_conv!(ws.x2_skip, ws.p2, weights.block2.downsample; selu = false, pedantic = ped)
    cuda_add!(ws.x2, ws.x2, ws.x2_skip)
    cuda_selu!(ws.x2, ws.x2)

    # pool4 + block3 (DCN)
    cuda_avgpool2d!(ws.p4a, ws.x2; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    max_off3 = Float32(max(size(ws.p4a, 1), size(ws.p4a, 2))) / 4.0f0
    _run_cuda_aliked_dcn!(ws.x3_a, ws.dcn3_off, ws.dcn3_col1, ws.p4a, weights.block3.conv1, max_off3; selu = true, pedantic = ped)
    _run_cuda_aliked_dcn!(ws.x3, ws.dcn3_off, ws.dcn3_col2, ws.x3_a, weights.block3.conv2, max_off3; selu = false, pedantic = ped)
    _run_cuda_aliked_conv!(ws.x3_skip, ws.p4a, weights.block3.downsample; selu = false, pedantic = ped)
    cuda_add!(ws.x3, ws.x3, ws.x3_skip)
    cuda_selu!(ws.x3, ws.x3)

    # pool4 + block4 (DCN)
    cuda_avgpool2d!(ws.p4b, ws.x3; kernel = (4, 4), stride = (4, 4), padding = (0, 0), count_include_pad = true)
    max_off4 = Float32(max(size(ws.p4b, 1), size(ws.p4b, 2))) / 4.0f0
    _run_cuda_aliked_dcn!(ws.x4_a, ws.dcn4_off, ws.dcn4_col1, ws.p4b, weights.block4.conv1, max_off4; selu = true, pedantic = ped)
    _run_cuda_aliked_dcn!(ws.x4, ws.dcn4_off, ws.dcn4_col2, ws.x4_a, weights.block4.conv2, max_off4; selu = false, pedantic = ped)
    _run_cuda_aliked_conv!(ws.x4_skip, ws.p4b, weights.block4.downsample; selu = false, pedantic = ped)
    cuda_add!(ws.x4, ws.x4, ws.x4_skip)
    cuda_selu!(ws.x4, ws.x4)

    # Feature aggregation
    _run_cuda_aliked_conv!(ws.c1_out, ws.x1, weights.conv1; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.c2_out, ws.x2, weights.conv2; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.c3_out, ws.x3, weights.conv3; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.c4_out, ws.x4, weights.conv4; selu = true, pedantic = ped)

    d4 = weights.dim ÷ 4
    plane_len = wp * hp * d4
    copyto!(ws.x1234, 1, ws.c1_out, 1, plane_len)
    cuda_resize_bilinear!(ws.up_buf, ws.c2_out; align_corners = true)
    copyto!(ws.x1234, plane_len + 1, ws.up_buf, 1, plane_len)
    cuda_resize_bilinear!(ws.up_buf, ws.c3_out; align_corners = true)
    copyto!(ws.x1234, 2 * plane_len + 1, ws.up_buf, 1, plane_len)
    cuda_resize_bilinear!(ws.up_buf, ws.c4_out; align_corners = true)
    copyto!(ws.x1234, 3 * plane_len + 1, ws.up_buf, 1, plane_len)

    # Score head + sigmoid
    _run_cuda_aliked_conv!(ws.sh0, ws.x1234, weights.score_head[1]; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.sh1, ws.sh0, weights.score_head[2]; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.sh2, ws.sh1, weights.score_head[3]; selu = true, pedantic = ped)
    _run_cuda_aliked_conv!(ws.score_pad, ws.sh2, weights.score_head[4]; selu = false, pedantic = ped)
    cuda_cast!(ws.score_pad_f32, ws.score_pad)
    cuda_sigmoid!(ws.score_pad_f32)
    cuda_unpad2d!(ws.score_map, ws.score_pad_f32, pad_left, pad_top)

    # Normalized dense feature map (Float32 for SDDH)
    cuda_cast!(ws.x1234_f32, ws.x1234)
    cuda_l2_normalize_channels!(ws.fmap_norm_pad, ws.x1234_f32; eps = 1.0f-12)
    cuda_unpad2d!(ws.feature_map, ws.fmap_norm_pad, pad_left, pad_top)
    return nothing
end

function _aliked_nms_border_kernel!(supp, heat, mask, w::Int, h::Int, pad::Int)
    i = _cuda_operator_index()
    total = w * h
    if i <= total
        row, col = divrem(i - 1, w)
        x, y = col + 1, row + 1
        @inbounds begin
            in_border = pad > 0 && (x <= pad || x > w - pad || y <= pad || y > h - pad)
            supp[i] = (in_border || mask[i] == 0.0f0) ? 0.0f0 : heat[i]
        end
    end
    return nothing
end

function _aliked_finite_cand_mask_kernel!(mask, nms_scores, score_map)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds mask[i] = Int32(isfinite(nms_scores[i]) && isfinite(score_map[i]))
    end
    return nothing
end

function _aliked_finite_feature_mask_kernel!(mask, kpts, scores, descs)
    i = _cuda_operator_index()
    if i <= length(mask)
        @inbounds begin
            ok = isfinite(scores[i]) && isfinite(kpts[1, i]) && isfinite(kpts[2, i])
            for c in axes(descs, 1)
                ok &= isfinite(descs[c, i])
            end
            mask[i] = Int32(ok)
        end
    end
    return nothing
end

function _aliked_compact_features_kernel!(kpts_out, scores_out, descs_out, kpts, scores, descs, mask, offsets)
    i = _cuda_operator_index()
    if i <= length(mask) && (@inbounds mask[i] != 0)
        @inbounds begin
            j = offsets[i]
            kpts_out[1, j] = kpts[1, i]
            kpts_out[2, j] = kpts[2, i]
            scores_out[j] = scores[i]
            for c in axes(descs, 1)
                descs_out[c, j] = descs[c, i]
            end
        end
    end
    return nothing
end

# Device counterpart of `NeuralFeatures._aliked_finite_features`.
function _aliked_finite_features_cuda!(
    ws::ALIKEDCUDAWorkspace,
    kpts::CUDA.CuMatrix{Float32},
    scores::CUDA.CuVector{Float32},
    descs::CUDA.CuMatrix{Float32},
)
    n = length(scores)
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(n, threads)
    mask = view(ws.cand_mask, 1:n)
    offsets = view(ws.cand_offsets, 1:n)
    CUDA.@cuda threads = threads blocks = blocks _aliked_finite_feature_mask_kernel!(mask, kpts, scores, descs)
    n_keep = _cuda_compaction_offsets!(offsets, mask)
    n_keep == n && return kpts, scores, descs
    kpts_out = CUDA.CuMatrix{Float32}(undef, 2, n_keep)
    scores_out = CUDA.CuVector{Float32}(undef, n_keep)
    descs_out = CUDA.CuMatrix{Float32}(undef, size(descs, 1), n_keep)
    if n_keep > 0
        CUDA.@cuda threads = threads blocks = blocks _aliked_compact_features_kernel!(
            kpts_out, scores_out, descs_out, kpts, scores, descs, mask, offsets
        )
    end
    return kpts_out, scores_out, descs_out
end

function _aliked_dkd_softargmax_kernel!(
    norm_xy,
    px_xy,
    kpts_out,
    score_map,
    cand_xs,
    cand_ys,
    order,
    use_order::Bool,
    nms_radius::Int,
    wm1::Float32,
    hm1::Float32,
    w::Int,
    h::Int,
    n_sel::Int,
)
    i = _cuda_operator_index()
    if i <= n_sel
        @inbounds begin
            idx = use_order ? Int(order[i]) : i
            x0 = Int(cand_xs[idx])
            y0 = Int(cand_ys[idx])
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
            kpts_out[1, i] = px + 1.0f0
            kpts_out[2, i] = py + 1.0f0
        end
    end
    return nothing
end

function _aliked_dkd_extract_cuda!(
    ws::ALIKEDCUDAWorkspace,
    max_keypoints::Int,
    detection_threshold::Float32,
    nms_radius::Int,
)
    w, h = size(ws.score_map, 1), size(ws.score_map, 2)
    total = w * h
    threads = _CUDA_OPERATOR_THREADS
    blocks = cld(total, threads)

    k = 2 * nms_radius + 1
    kern = (k, k)
    pad = (nms_radius, nms_radius)
    cuda_maxpool2d!(ws.nms_pool, ws.score_map; kernel = kern, stride = (1, 1), padding = pad)
    CUDA.@cuda threads = threads blocks = blocks _sp_init_nms_mask_kernel!(ws.nms_mask, ws.score_map, ws.nms_pool)
    for _ in 1:2
        cuda_maxpool2d!(ws.nms_pool, ws.nms_mask; kernel = kern, stride = (1, 1), padding = pad)
        CUDA.@cuda threads = threads blocks = blocks _sp_nms_suppress_kernel!(ws.nms_blocked, ws.nms_supp, ws.nms_pool, ws.score_map)
        cuda_maxpool2d!(ws.nms_pool, ws.nms_supp; kernel = kern, stride = (1, 1), padding = pad)
        CUDA.@cuda threads = threads blocks = blocks _sp_nms_update_kernel!(ws.nms_mask, ws.nms_blocked, ws.nms_supp, ws.nms_pool)
    end
    CUDA.@cuda threads = threads blocks = blocks _aliked_nms_border_kernel!(ws.nms_supp, ws.score_map, ws.nms_mask, w, h, nms_radius)

    if detection_threshold > 0.0f0
        CUDA.@cuda threads = threads blocks = blocks _sp_cand_mask_kernel!(ws.cand_mask, ws.nms_supp, detection_threshold)
        n_cand = _cuda_compaction_offsets!(ws.cand_offsets, ws.cand_mask)
        if n_cand == 0
            th = CUDA.sum(ws.score_map) / Float32(total)
            CUDA.@cuda threads = threads blocks = blocks _sp_cand_mask_kernel!(ws.cand_mask, ws.nms_supp, th)
            n_cand = _cuda_compaction_offsets!(ws.cand_offsets, ws.cand_mask)
        end
        if n_cand == 0
            return 0, CUDA.CuMatrix{Float32}(undef, 2, 0), CUDA.CuVector{Float32}(undef, 0)
        end
        cand_xs = view(ws.cand_xs, 1:n_cand)
        cand_ys = view(ws.cand_ys, 1:n_cand)
        cand_scores = view(ws.cand_scores, 1:n_cand)
        CUDA.@cuda threads = threads blocks = blocks _sp_cand_scatter_kernel!(
            cand_xs, cand_ys, cand_scores, ws.cand_mask, ws.cand_offsets, ws.score_map, w
        )
        use_order = n_cand > max_keypoints
        n_sel = use_order ? cuda_topk_desc!(ws.topk_order, ws.topk_keys, cand_scores, max_keypoints; n = n_cand) : n_cand
    else
        # NMS writes 0 for a suppressed NaN, so the raw score has to be checked too.
        CUDA.@cuda threads = threads blocks = blocks _aliked_finite_cand_mask_kernel!(ws.cand_mask, ws.nms_supp, ws.score_map)
        n_cand = _cuda_compaction_offsets!(ws.cand_offsets, ws.cand_mask)
        if n_cand == 0
            return 0, CUDA.CuMatrix{Float32}(undef, 2, 0), CUDA.CuVector{Float32}(undef, 0)
        end
        cand_xs = view(ws.cand_xs, 1:n_cand)
        cand_ys = view(ws.cand_ys, 1:n_cand)
        cand_scores = view(ws.cand_scores, 1:n_cand)
        CUDA.@cuda threads = threads blocks = blocks _sp_cand_scatter_kernel!(
            cand_xs, cand_ys, cand_scores, ws.cand_mask, ws.cand_offsets, ws.nms_supp, w
        )
        use_order = true
        n_sel = cuda_topk_desc!(ws.topk_order, ws.topk_keys, cand_scores, max_keypoints; n = n_cand)
    end

    wm1 = Float32(w - 1)
    hm1 = Float32(h - 1)
    norm_xy = view(ws.kpts_norm_01, :, 1:n_sel)
    px_xy = view(ws.kpts_px, :, 1:n_sel)
    kpts_out = CUDA.CuMatrix{Float32}(undef, 2, n_sel)
    order = view(ws.topk_order, 1:min(n_sel, length(ws.topk_order)))

    CUDA.@cuda threads = threads blocks = cld(n_sel, threads) _aliked_dkd_softargmax_kernel!(
        norm_xy, px_xy, kpts_out, ws.score_map, cand_xs, cand_ys, order, use_order, nms_radius, wm1, hm1, w, h, n_sel
    )

    scores_out = CUDA.CuVector{Float32}(undef, n_sel)
    scores_mat = reshape(scores_out, 1, n_sel)
    cuda_grid_sample_2d!(scores_mat, ws.score_map, norm_xy, 1; mode = :bilinear, align_corners = true)
    return n_sel, kpts_out, scores_out
end

function _aliked_gather_patches_kernel!(patches, fmap, px_xy, K::Int, dim::Int, w::Int, h::Int, n_sel::Int)
    idx = _cuda_operator_index()
    total = dim * n_sel
    if idx <= total
        i0, c0 = divrem(idx - 1, dim)
        i = i0 + 1
        c = c0 + 1
        @inbounds begin
            px = clamp(ifelse(isfinite(px_xy[1, i]), px_xy[1, i], 0.0f0), 0.0f0, Float32(w - 1))
            py = clamp(ifelse(isfinite(px_xy[2, i]), px_xy[2, i], 0.0f0), 0.0f0, Float32(h - 1))
            ix = unsafe_trunc(Int, px)
            iy = unsafe_trunc(Int, py)
            cx0 = clamp(unsafe_trunc(Int, Float32(ix) - Float32(K) * 0.5f0 + 1.0f0), 0, w - 1 - K)
            cy0 = clamp(unsafe_trunc(Int, Float32(iy) - Float32(K) * 0.5f0 + 1.0f0), 0, h - 1 - K)
            row_base = (c - 1) * (K * K)
            r = 0
            for ky in 1:K, kx in 1:K
                r += 1
                patches[row_base + r, i] = fmap[cx0 + kx, cy0 + ky, c, 1]
            end
        end
    end
    return nothing
end

function _aliked_add_bias_kernel!(mat, bias)
    idx = _cuda_operator_index()
    nrows, ncols = size(mat)
    if idx <= nrows * ncols
        col0, row0 = divrem(idx - 1, nrows)
        @inbounds mat[row0 + 1, col0 + 1] += bias[row0 + 1]
    end
    return nothing
end

function _aliked_add_bias_clamp_kernel!(mat, bias, lim::Float32)
    idx = _cuda_operator_index()
    nrows, ncols = size(mat)
    if idx <= nrows * ncols
        col0, row0 = divrem(idx - 1, nrows)
        @inbounds begin
            v = mat[row0 + 1, col0 + 1] + bias[row0 + 1]
            mat[row0 + 1, col0 + 1] = clamp(v, -lim, lim)
        end
    end
    return nothing
end

function _aliked_sddh_grid_kernel!(sddh_grid, px_xy, offsets, n_pos::Int, wm1::Float32, hm1::Float32, n_sel::Int)
    col = _cuda_operator_index()
    if col <= n_pos * n_sel
        i0, p0 = divrem(col - 1, n_pos)
        i = i0 + 1
        p = p0 + 1
        @inbounds begin
            px = px_xy[1, i]
            py = px_xy[2, i]
            sddh_grid[1, col] = 2.0f0 * (px + offsets[p, i]) / wm1 - 1.0f0
            sddh_grid[2, col] = 2.0f0 * (py + offsets[n_pos + p, i]) / hm1 - 1.0f0
        end
    end
    return nothing
end

function _aliked_sddh_extract_cuda!(
    ws::ALIKEDCUDAWorkspace,
    weights::ALIKEDCUDAWeights,
    n_sel::Int,
)::CUDA.CuMatrix{Float32}
    w, h, dim, _ = size(ws.feature_map)
    K = weights.K
    n_pos = weights.n_pos
    threads = _CUDA_OPERATOR_THREADS

    px_xy = view(ws.kpts_px, :, 1:n_sel)
    patches = view(ws.patches, :, 1:n_sel)
    CUDA.@cuda threads = threads blocks = cld(dim * n_sel, threads) _aliked_gather_patches_kernel!(
        patches, ws.feature_map, px_xy, K, dim, w, h, n_sel
    )

    off_h = view(ws.off_h, :, 1:n_sel)
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(off_h, weights.offset_w0_t, patches)
    end
    CUDA.@cuda threads = threads blocks = cld(length(off_h), threads) _aliked_add_bias_kernel!(off_h, weights.offset_b0)
    cuda_selu!(off_h, off_h)

    offsets = view(ws.offsets, :, 1:n_sel)
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(offsets, weights.offset_w2_t, off_h)
    end
    max_off = Float32(max(h, w)) / 4.0f0
    CUDA.@cuda threads = threads blocks = cld(length(offsets), threads) _aliked_add_bias_clamp_kernel!(
        offsets, weights.offset_b2, max_off
    )

    wm1 = Float32(w - 1)
    hm1 = Float32(h - 1)
    sddh_grid = view(ws.sddh_grid, :, 1:(n_pos * n_sel))
    CUDA.@cuda threads = threads blocks = cld(n_pos * n_sel, threads) _aliked_sddh_grid_kernel!(
        sddh_grid, px_xy, offsets, n_pos, wm1, hm1, n_sel
    )

    sampled = view(ws.sddh_sampled, :, 1:(n_pos * n_sel))
    cuda_grid_sample_2d!(sampled, ws.feature_map, sddh_grid, 1; mode = :bilinear, align_corners = true)

    sf = view(ws.sddh_sf, :, 1:(n_pos * n_sel))
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(sf, weights.sf_conv_w, sampled)
    end
    cuda_selu!(sf, sf)

    descs_out = CUDA.CuMatrix{Float32}(undef, dim, n_sel)
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(descs_out, weights.agg_weights, reshape(sf, dim * n_pos, n_sel))
    end
    cuda_l2_normalize_cols!(descs_out, descs_out; eps = 1.0f-12)
    return descs_out
end

function _aliked_extract_cuda(
    ws::ALIKEDCUDAWorkspace{T},
    weights::ALIKEDCUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    max_keypoints::Int,
    detection_threshold::Float32,
) where {T<:Union{Float32,Float16}}
    w_orig, h_orig, _, b = size(img_in)
    b == 1 || throw(ArgumentError("extract expects batch size 1, got $b"))
    (ws.width == w_orig && ws.height == h_orig) || throw(
        DimensionMismatch("Workspace sized for ($(ws.height), $(ws.width)), got ($h_orig, $w_orig)"),
    )
    max_keypoints <= ws.max_keypoints || throw(
        DimensionMismatch("Workspace sized for max_keypoints=$(ws.max_keypoints), got $max_keypoints"),
    )

    _aliked_forward_cuda!(ws, weights, img_in)
    n_sel, kpts_out, scores_out = _aliked_dkd_extract_cuda!(ws, max_keypoints, detection_threshold, 2)
    if n_sel == 0
        return NeuralFeatures.Features(
            NeuralFeatures.ALIKEDDescriptor(),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
            CUDA.CuMatrix{Float32}(undef, weights.dim, 0),
            (h_orig, w_orig),
        )
    end

    descs_out = _aliked_sddh_extract_cuda!(ws, weights, n_sel)
    kpts_out, scores_out, descs_out = _aliked_finite_features_cuda!(ws, kpts_out, scores_out, descs_out)
    return NeuralFeatures.Features(NeuralFeatures.ALIKEDDescriptor(), kpts_out, scores_out, descs_out, (h_orig, w_orig))
end

function extract_aliked_cuda(
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.ALIKED,NeuralFeatures.CUDABackend,P,ALIKEDCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    w, h, _, b = size(img_in)
    ws = aliked_cuda_workspace(extractor, h, w, b)
    return _with_aliked_cuda_lease(ws) do leased
        _aliked_extract_cuda(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.max_keypoints,
            extractor.spec.detection_threshold,
        )
    end
end

function extract_aliked_cuda!(
    ws::ALIKEDCUDAWorkspace{T},
    extractor::NeuralFeatures.PreparedModel{NeuralFeatures.ALIKED,NeuralFeatures.CUDABackend,P,ALIKEDCUDAWeights{T}},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_aliked_cuda_lease(ws) do leased
        _aliked_extract_cuda(
            leased,
            extractor.weights,
            img_in,
            extractor.spec.max_keypoints,
            extractor.spec.detection_threshold,
        )
    end
end
