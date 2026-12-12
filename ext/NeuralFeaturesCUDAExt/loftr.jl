struct LoFTRCUDAConvLayer{T<:Union{Float32,Float16},B<:Union{Nothing,CUDA.CuArray{T,4}}}
    weight::CUDA.CuArray{T,4}
    bias4::B
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct LoFTRCUDABasicBlock{T<:Union{Float32,Float16},D}
    conv1::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}
    conv2::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}
    downsample::D
end

struct LoFTRFPN82CUDAWeights{T<:Union{Float32,Float16}}
    conv1::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}
    layer1::NTuple{2,LoFTRCUDABasicBlock{T,Nothing}}
    layer2_0::LoFTRCUDABasicBlock{T,LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}}
    layer2_1::LoFTRCUDABasicBlock{T,Nothing}
    layer3_0::LoFTRCUDABasicBlock{T,LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}}
    layer3_1::LoFTRCUDABasicBlock{T,Nothing}
    layer3_outconv::LoFTRCUDAConvLayer{T,Nothing}
    layer2_outconv::LoFTRCUDAConvLayer{T,Nothing}
    layer2_outconv2_0::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}
    layer2_outconv2_3::LoFTRCUDAConvLayer{T,Nothing}
    layer1_outconv::LoFTRCUDAConvLayer{T,Nothing}
    layer1_outconv2_0::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}
    layer1_outconv2_3::LoFTRCUDAConvLayer{T,Nothing}
end

struct LoFTREncoderLayerCUDAWeights
    q_proj_w::CUDA.CuMatrix{Float32}
    k_proj_w::CUDA.CuMatrix{Float32}
    v_proj_w::CUDA.CuMatrix{Float32}
    merge_w::CUDA.CuMatrix{Float32}
    mlp0_w::CUDA.CuMatrix{Float32}
    mlp2_w::CUDA.CuMatrix{Float32}
    norm1_w::CUDA.CuVector{Float32}
    norm1_b::CUDA.CuVector{Float32}
    norm2_w::CUDA.CuVector{Float32}
    norm2_b::CUDA.CuVector{Float32}
end

struct LoFTRFinePreprocessCUDAWeights
    down_proj_w::CUDA.CuMatrix{Float32}
    down_proj_b::CUDA.CuVector{Float32}
    merge_feat_w::CUDA.CuMatrix{Float32}
    merge_feat_b::CUDA.CuVector{Float32}
end

struct LoFTRCUDAWeights{T<:Union{Float32,Float16}}
    backbone::LoFTRFPN82CUDAWeights{T}
    coarse_layers::NTuple{8,LoFTREncoderLayerCUDAWeights}
    coarse_is_self::NTuple{8,Bool}
    fine_preprocess::LoFTRFinePreprocessCUDAWeights
    fine_layers::NTuple{2,LoFTREncoderLayerCUDAWeights}
    fine_is_self::NTuple{2,Bool}
    pedantic::Bool
end

function _to_loftr_cuda_conv(
    layer::NeuralFeatures.LoFTRConvLayer{Array{Float32,4},Vector{Float32}},
    ::Type{T},
)::LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}} where {T<:Union{Float32,Float16}}
    cout = length(layer.bias)
    b4 = CUDA.CuArray(reshape(T.(layer.bias), 1, 1, cout, 1))
    w = CUDA.CuArray(T === Float32 ? layer.weight : T.(layer.weight))
    return LoFTRCUDAConvLayer{T,CUDA.CuArray{T,4}}(w, b4, layer.stride, layer.padding)
end

function _to_loftr_cuda_conv(
    layer::NeuralFeatures.LoFTRConvLayer{Array{Float32,4},Nothing},
    ::Type{T},
)::LoFTRCUDAConvLayer{T,Nothing} where {T<:Union{Float32,Float16}}
    w = CUDA.CuArray(T === Float32 ? layer.weight : T.(layer.weight))
    return LoFTRCUDAConvLayer{T,Nothing}(w, nothing, layer.stride, layer.padding)
end

function _to_loftr_cuda_block(block::NeuralFeatures.LoFTRBasicBlock, ::Type{T}) where {T<:Union{Float32,Float16}}
    ds = block.downsample === nothing ? nothing : _to_loftr_cuda_conv(block.downsample, T)
    return LoFTRCUDABasicBlock{T,typeof(ds)}(
        _to_loftr_cuda_conv(block.conv1, T),
        _to_loftr_cuda_conv(block.conv2, T),
        ds,
    )
end

function _to_loftr_cuda_enc_layer(layer::NeuralFeatures.LoFTREncoderLayerWeights)
    return LoFTREncoderLayerCUDAWeights(
        CUDA.CuMatrix(layer.q_proj_w),
        CUDA.CuMatrix(layer.k_proj_w),
        CUDA.CuMatrix(layer.v_proj_w),
        CUDA.CuMatrix(layer.merge_w),
        CUDA.CuMatrix(layer.mlp0_w),
        CUDA.CuMatrix(layer.mlp2_w),
        CUDA.CuVector(layer.norm1_w),
        CUDA.CuVector(layer.norm1_b),
        CUDA.CuVector(layer.norm2_w),
        CUDA.CuVector(layer.norm2_b),
    )
end

function _to_loftr_cuda_weights(
    cpu::NeuralFeatures.LoFTRCPUWeights,
    ::Type{T};
    pedantic::Bool,
)::LoFTRCUDAWeights{T} where {T<:Union{Float32,Float16}}
    b = cpu.backbone
    fpn_cuda = LoFTRFPN82CUDAWeights{T}(
        _to_loftr_cuda_conv(b.conv1, T),
        (_to_loftr_cuda_block(b.layer1[1], T), _to_loftr_cuda_block(b.layer1[2], T)),
        _to_loftr_cuda_block(b.layer2_0, T),
        _to_loftr_cuda_block(b.layer2_1, T),
        _to_loftr_cuda_block(b.layer3_0, T),
        _to_loftr_cuda_block(b.layer3_1, T),
        _to_loftr_cuda_conv(b.layer3_outconv, T),
        _to_loftr_cuda_conv(b.layer2_outconv, T),
        _to_loftr_cuda_conv(b.layer2_outconv2_0, T),
        _to_loftr_cuda_conv(b.layer2_outconv2_3, T),
        _to_loftr_cuda_conv(b.layer1_outconv, T),
        _to_loftr_cuda_conv(b.layer1_outconv2_0, T),
        _to_loftr_cuda_conv(b.layer1_outconv2_3, T),
    )
    fp = cpu.fine_preprocess
    fp_cuda = LoFTRFinePreprocessCUDAWeights(
        CUDA.CuMatrix(fp.down_proj_w),
        CUDA.CuVector(fp.down_proj_b),
        CUDA.CuMatrix(fp.merge_feat_w),
        CUDA.CuVector(fp.merge_feat_b),
    )
    return LoFTRCUDAWeights{T}(
        fpn_cuda,
        map(_to_loftr_cuda_enc_layer, cpu.coarse_layers),
        cpu.coarse_is_self,
        fp_cuda,
        map(_to_loftr_cuda_enc_layer, cpu.fine_layers),
        cpu.fine_is_self,
        pedantic,
    )
end

function prepare_loftr_cuda(
    spec::NeuralFeatures.LoFTR,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.LoFTRCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_loftr_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{
            NeuralFeatures.LoFTR,
            NeuralFeatures.CUDABackend,
            P,
            LoFTRCUDAWeights{T},
        }(
            spec,
            context,
            weights,
        )
    end
end

mutable struct LoFTRFPNCUDA{T<:Union{Float32,Float16}}
    img_gpu3::CUDA.CuArray{Float32,4}
    img_gpu1::CUDA.CuArray{Float32,4}
    gray::CUDA.CuArray{T,4}
    x0::CUDA.CuArray{T,4}
    b1_a::CUDA.CuArray{T,4}
    b1_b::CUDA.CuArray{T,4}
    x1::CUDA.CuArray{T,4}
    b2_a::CUDA.CuArray{T,4}
    b2_b::CUDA.CuArray{T,4}
    b2_skip::CUDA.CuArray{T,4}
    x2::CUDA.CuArray{T,4}
    c_a::CUDA.CuArray{T,4}
    c_b::CUDA.CuArray{T,4}
    c_skip::CUDA.CuArray{T,4}
    x3::CUDA.CuArray{T,4}
    feat_c::CUDA.CuArray{T,4}
    fpn2_up::CUDA.CuArray{T,4}
    fpn2_sum::CUDA.CuArray{T,4}
    fpn2_mid::CUDA.CuArray{T,4}
    fpn2_out::CUDA.CuArray{T,4}
    fpn1_up::CUDA.CuArray{T,4}
    fpn1_sum::CUDA.CuArray{T,4}
    fpn1_mid::CUDA.CuArray{T,4}
    feat_f::CUDA.CuArray{T,4}
end

function LoFTRFPNCUDA(::Type{T}, h::Int, w::Int) where {T<:Union{Float32,Float16}}
    wf, hf = w ÷ 2, h ÷ 2
    w4, h4 = w ÷ 4, h ÷ 4
    wc, hc = w ÷ 8, h ÷ 8
    return LoFTRFPNCUDA{T}(
        CUDA.CuArray{Float32,4}(undef, w, h, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w, h, 1, 1),
        CUDA.CuArray{T,4}(undef, w, h, 1, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 128, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 128, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 128, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 128, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 196, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 196, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 196, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 196, 1),
        CUDA.CuArray{T,4}(undef, wc, hc, 256, 1),
        CUDA.CuArray{T,4}(undef, wc, hc, 256, 1),
        CUDA.CuArray{T,4}(undef, wc, hc, 256, 1),
        CUDA.CuArray{T,4}(undef, wc, hc, 256, 1),
        CUDA.CuArray{T,4}(undef, wc, hc, 256, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 256, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 256, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 256, 1),
        CUDA.CuArray{T,4}(undef, w4, h4, 196, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 196, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 196, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 196, 1),
        CUDA.CuArray{T,4}(undef, wf, hf, 128, 1),
    )
end

mutable struct LoFTRCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    batch::Int
    fpn_a::LoFTRFPNCUDA{T}
    fpn_b::LoFTRFPNCUDA{T}
    # Coarse transformer
    feat_c0_tok::CUDA.CuMatrix{Float32}
    feat_c1_tok::CUDA.CuMatrix{Float32}
    q_c::CUDA.CuMatrix{Float32}
    k_c::CUDA.CuMatrix{Float32}
    v_c::CUDA.CuMatrix{Float32}
    attn_c::CUDA.CuMatrix{Float32}
    msg_c::CUDA.CuMatrix{Float32}
    cat_c::CUDA.CuMatrix{Float32}
    mlp_c::CUDA.CuMatrix{Float32}
    out_c::CUDA.CuMatrix{Float32}
    kv_c::CUDA.CuArray{Float32,3}
    ksum_c::CUDA.CuMatrix{Float32}
    z_c::CUDA.CuMatrix{Float32}
    # Coarse matching
    sim_buf::CUDA.CuMatrix{Float32}
    conf_buf::CUDA.CuMatrix{Float32}
    row_max::CUDA.CuVector{Float32}
    col_max::CUDA.CuVector{Float32}
    cand_mask::CUDA.CuVector{Int32}
    cand_offsets::CUDA.CuVector{Int32}
    row_best_j::CUDA.CuVector{Int32}
    idx_a::CUDA.CuVector{Int32}
    idx_b::CUDA.CuVector{Int32}
    mconf::CUDA.CuVector{Float32}
    # Fine preprocess & transformer (3D for batched linear attention + 2D aliases sharing GPU memory)
    win_a::CUDA.CuArray{Float32,3}
    win_b::CUDA.CuArray{Float32,3}
    win_a_mat::CUDA.CuMatrix{Float32}
    win_b_mat::CUDA.CuMatrix{Float32}
    c_sel_a::CUDA.CuMatrix{Float32}
    c_sel_b::CUDA.CuMatrix{Float32}
    c_proj_a::CUDA.CuMatrix{Float32}
    c_proj_b::CUDA.CuMatrix{Float32}
    cat_cf::CUDA.CuMatrix{Float32}
    q_f::CUDA.CuArray{Float32,3}
    k_f::CUDA.CuArray{Float32,3}
    v_f::CUDA.CuArray{Float32,3}
    attn_f::CUDA.CuArray{Float32,3}
    msg_f::CUDA.CuArray{Float32,3}
    q_f_mat::CUDA.CuMatrix{Float32}
    k_f_mat::CUDA.CuMatrix{Float32}
    v_f_mat::CUDA.CuMatrix{Float32}
    attn_f_mat::CUDA.CuMatrix{Float32}
    msg_f_mat::CUDA.CuMatrix{Float32}
    cat_f::CUDA.CuMatrix{Float32}
    mlp_f::CUDA.CuMatrix{Float32}
    out_f::CUDA.CuMatrix{Float32}
    kv_f::CUDA.CuArray{Float32,4}
    ksum_f::CUDA.CuArray{Float32,3}
    z_f::CUDA.CuArray{Float32,3}
    offsets_b::CUDA.CuMatrix{Float32}
    const in_use::Threads.Atomic{Bool}
end

function loftr_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend,P,LoFTRCUDAWeights{T}},
    height_a::Int,
    width_a::Int,
    height_b::Int = height_a,
    width_b::Int = width_a,
    batch::Int = 1,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    for (name, h, w) in (("image A", height_a, width_a), ("image B", height_b, width_b))
        (h >= 8 && w >= 8 && h % 8 == 0 && w % 8 == 0) ||
            throw(ArgumentError("LoFTR requires $name dimensions divisible by 8 and >= 8, got ($h, $w)"))
    end
    batch == 1 || throw(ArgumentError("LoFTR batch > 1 is not yet enabled (got batch=$batch)"))
    CUDA.device!(model.context.backend.device) do
    wac, hac = width_a ÷ 8, height_a ÷ 8
    wbc, hbc = width_b ÷ 8, height_b ÷ 8
    la = wac * hac
    lb = wbc * hbc
    max_l = max(la, lb)
    max_matches = min(la, lb)

    win_a = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    win_b = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    q_f = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    k_f = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    v_f = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    attn_f = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)
    msg_f = CUDA.CuArray{Float32,3}(undef, 128, 25, max_matches)

    return LoFTRCUDAWorkspace{T}(
        model.context.backend.device,
        height_a,
        width_a,
        height_b,
        width_b,
        batch,
        LoFTRFPNCUDA(T, height_a, width_a),
        LoFTRFPNCUDA(T, height_b, width_b),
        CUDA.CuMatrix{Float32}(undef, 256, la),
        CUDA.CuMatrix{Float32}(undef, 256, lb),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuMatrix{Float32}(undef, 512, max_l),
        CUDA.CuMatrix{Float32}(undef, 512, max_l),
        CUDA.CuMatrix{Float32}(undef, 256, max_l),
        CUDA.CuArray{Float32,3}(undef, 32, 32, 8),
        CUDA.CuMatrix{Float32}(undef, 32, 8),
        CUDA.CuMatrix{Float32}(undef, 8, max_l),
        CUDA.CuMatrix{Float32}(undef, la, lb),
        CUDA.CuMatrix{Float32}(undef, la, lb),
        CUDA.CuVector{Float32}(undef, la),
        CUDA.CuVector{Float32}(undef, lb),
        CUDA.CuVector{Int32}(undef, la),
        CUDA.CuVector{Int32}(undef, la),
        CUDA.CuVector{Int32}(undef, la),
        CUDA.CuVector{Int32}(undef, max_matches),
        CUDA.CuVector{Int32}(undef, max_matches),
        CUDA.CuVector{Float32}(undef, max_matches),
        win_a,
        win_b,
        reshape(win_a, 128, 25 * max_matches),
        reshape(win_b, 128, 25 * max_matches),
        CUDA.CuMatrix{Float32}(undef, 256, max_matches),
        CUDA.CuMatrix{Float32}(undef, 256, max_matches),
        CUDA.CuMatrix{Float32}(undef, 128, max_matches),
        CUDA.CuMatrix{Float32}(undef, 128, max_matches),
        CUDA.CuMatrix{Float32}(undef, 256, 25 * max_matches),
        q_f,
        k_f,
        v_f,
        attn_f,
        msg_f,
        reshape(q_f, 128, 25 * max_matches),
        reshape(k_f, 128, 25 * max_matches),
        reshape(v_f, 128, 25 * max_matches),
        reshape(attn_f, 128, 25 * max_matches),
        reshape(msg_f, 128, 25 * max_matches),
        CUDA.CuMatrix{Float32}(undef, 256, 25 * max_matches),
        CUDA.CuMatrix{Float32}(undef, 256, 25 * max_matches),
        CUDA.CuMatrix{Float32}(undef, 128, 25 * max_matches),
        CUDA.CuArray{Float32,4}(undef, 16, 16, 8, max_matches),
        CUDA.CuArray{Float32,3}(undef, 16, 8, max_matches),
        CUDA.CuArray{Float32,3}(undef, 8, 25, max_matches),
        CUDA.CuMatrix{Float32}(undef, 2, max_matches),
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_loftr_cuda_lease(f::F, ws::LoFTRCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("LoFTRCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _loftr_input_gpu(fpn::LoFTRFPNCUDA, img_in::CUDA.CuArray{Float32,4})
    return _cuda_check_device(img_in, _cuda_device_id(fpn.img_gpu3), "LoFTR input tensor")
end

function _loftr_input_gpu(fpn::LoFTRFPNCUDA, img_in::Array{Float32,4})
    c = size(img_in, 3)
    if c == 3
        copyto!(fpn.img_gpu3, img_in)
        return fpn.img_gpu3
    elseif c == 1
        copyto!(fpn.img_gpu1, img_in)
        return fpn.img_gpu1
    else
        return CUDA.CuArray(img_in)
    end
end

function _loftr_add_relu_kernel!(dst, a, b)
    i = _cuda_operator_index()
    if i <= length(dst)
        @inbounds begin
            v = Float32(a[i]) + Float32(b[i])
            dst[i] = eltype(dst)(v > 0.0f0 ? v : 0.0f0)
        end
    end
    return nothing
end

function _loftr_add_relu_cuda!(dst::CUDA.CuArray{T,4}, a::CUDA.CuArray{T,4}, b::CUDA.CuArray{T,4}) where {T<:Union{Float32,Float16}}
    isempty(dst) && return dst
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(length(dst), threads) _loftr_add_relu_kernel!(dst, a, b)
    return dst
end

@inline function _run_cuda_loftr_conv!(
    out::CUDA.CuArray{T,4},
    x::CUDA.CuArray{T,4},
    layer::LoFTRCUDAConvLayer{T,B};
    relu::Bool = false,
    pedantic::Bool = true,
) where {T<:Union{Float32,Float16},B}
    return cuda_conv2d!(out, x, layer.weight, layer.bias4; stride = layer.stride, padding = layer.padding, relu = relu, pedantic = pedantic)
end

function _loftr_backbone_cuda!(
    fpn::LoFTRFPNCUDA{T},
    w::LoFTRFPN82CUDAWeights{T},
    img_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    ped::Bool,
)::Nothing where {T<:Union{Float32,Float16}}
    img_gpu = _loftr_input_gpu(fpn, img_in)
    cuda_rgb_to_bt601_gray!(fpn.gray, img_gpu)
    _run_cuda_loftr_conv!(fpn.x0, fpn.gray, w.conv1; relu = true, pedantic = ped)

    # layer1.0
    _run_cuda_loftr_conv!(fpn.b1_a, fpn.x0, w.layer1[1].conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.b1_b, fpn.b1_a, w.layer1[1].conv2; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.b1_a, fpn.x0, fpn.b1_b)
    # layer1.1
    _run_cuda_loftr_conv!(fpn.b1_b, fpn.b1_a, w.layer1[2].conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.x1, fpn.b1_b, w.layer1[2].conv2; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.x1, fpn.b1_a, fpn.x1)

    # layer2.0
    _run_cuda_loftr_conv!(fpn.b2_a, fpn.x1, w.layer2_0.conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.b2_b, fpn.b2_a, w.layer2_0.conv2; relu = false, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.b2_skip, fpn.x1, w.layer2_0.downsample; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.b2_a, fpn.b2_skip, fpn.b2_b)
    # layer2.1
    _run_cuda_loftr_conv!(fpn.b2_b, fpn.b2_a, w.layer2_1.conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.x2, fpn.b2_b, w.layer2_1.conv2; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.x2, fpn.b2_a, fpn.x2)

    # layer3.0
    _run_cuda_loftr_conv!(fpn.c_a, fpn.x2, w.layer3_0.conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.c_b, fpn.c_a, w.layer3_0.conv2; relu = false, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.c_skip, fpn.x2, w.layer3_0.downsample; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.c_a, fpn.c_skip, fpn.c_b)
    # layer3.1
    _run_cuda_loftr_conv!(fpn.c_b, fpn.c_a, w.layer3_1.conv1; relu = true, pedantic = ped)
    _run_cuda_loftr_conv!(fpn.x3, fpn.c_b, w.layer3_1.conv2; relu = false, pedantic = ped)
    _loftr_add_relu_cuda!(fpn.x3, fpn.c_a, fpn.x3)

    # FPN upsample
    _run_cuda_loftr_conv!(fpn.feat_c, fpn.x3, w.layer3_outconv; relu = false, pedantic = ped)

    cuda_resize_bilinear!(fpn.fpn2_up, fpn.feat_c; align_corners = true)
    _run_cuda_loftr_conv!(fpn.fpn2_sum, fpn.x2, w.layer2_outconv; relu = false, pedantic = ped)
    cuda_add!(fpn.fpn2_sum, fpn.fpn2_sum, fpn.fpn2_up)
    _run_cuda_loftr_conv!(fpn.fpn2_mid, fpn.fpn2_sum, w.layer2_outconv2_0; relu = false, pedantic = ped)
    cuda_loftr_leaky_relu!(fpn.fpn2_mid, fpn.fpn2_mid; slope = 0.01f0)
    _run_cuda_loftr_conv!(fpn.fpn2_out, fpn.fpn2_mid, w.layer2_outconv2_3; relu = false, pedantic = ped)

    cuda_resize_bilinear!(fpn.fpn1_up, fpn.fpn2_out; align_corners = true)
    _run_cuda_loftr_conv!(fpn.fpn1_sum, fpn.x1, w.layer1_outconv; relu = false, pedantic = ped)
    cuda_add!(fpn.fpn1_sum, fpn.fpn1_sum, fpn.fpn1_up)
    _run_cuda_loftr_conv!(fpn.fpn1_mid, fpn.fpn1_sum, w.layer1_outconv2_0; relu = false, pedantic = ped)
    cuda_loftr_leaky_relu!(fpn.fpn1_mid, fpn.fpn1_mid; slope = 0.01f0)
    _run_cuda_loftr_conv!(fpn.feat_f, fpn.fpn1_mid, w.layer1_outconv2_3; relu = false, pedantic = ped)
    return nothing
end

function _loftr_cuda_linear!(out, x, w::CUDA.CuMatrix{Float32}, b::Union{Nothing,CUDA.CuVector{Float32}}; relu::Bool = false)
    isempty(out) && return out
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(out, w, x)
    end
    if b !== nothing || relu
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads = threads blocks = cld(length(out), threads) _cuda_linear_epilogue!(out, b, relu)
    end
    return out
end

function _loftr_cuda_concat_rows_kernel!(cat, a, b, da::Int, db::Int, ncols::Int)
    idx = _cuda_operator_index()
    d = da + db
    total = d * ncols
    if idx <= total
        col0, row0 = divrem(idx - 1, d)
        col = col0 + 1
        row = row0 + 1
        @inbounds cat[row, col] = row <= da ? a[row, col] : b[row - da, col]
    end
    return nothing
end

function _loftr_cuda_add_inplace_kernel!(dst, src)
    i = _cuda_operator_index()
    if i <= length(dst)
        @inbounds dst[i] += src[i]
    end
    return nothing
end

function _loftr_coarse_layer_cuda!(
    ws::LoFTRCUDAWorkspace,
    x::CUDA.CuMatrix{Float32},
    src::CUDA.CuMatrix{Float32},
    layer::LoFTREncoderLayerCUDAWeights,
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
    threads = _CUDA_OPERATOR_THREADS

    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(q, layer.q_proj_w, x)
        LinearAlgebra.mul!(k, layer.k_proj_w, src)
        LinearAlgebra.mul!(v, layer.v_proj_w, src)
    end
    cuda_loftr_elu_plus_one!(q, q)
    cuda_loftr_elu_plus_one!(k, k)
    cuda_loftr_linear_attention!(attn, q, k, v, ws.kv_c, ws.ksum_c, z; num_heads = 8, eps = 1.0f-6)

    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(msg, layer.merge_w, attn)
    end
    cuda_layernorm!(msg, msg, layer.norm1_w, layer.norm1_b; eps = 1.0f-5)

    CUDA.@cuda threads = threads blocks = cld(length(cat), threads) _loftr_cuda_concat_rows_kernel!(
        cat, x, msg, 256, 256, lx
    )
    _loftr_cuda_linear!(mlp_h, cat, layer.mlp0_w, nothing; relu = true)
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(out, layer.mlp2_w, mlp_h)
    end
    cuda_layernorm!(out, out, layer.norm2_w, layer.norm2_b; eps = 1.0f-5)
    CUDA.@cuda threads = threads blocks = cld(length(x), threads) _loftr_cuda_add_inplace_kernel!(x, out)
    return nothing
end

function _loftr_coarse_transformer_cuda!(ws::LoFTRCUDAWorkspace, weights::LoFTRCUDAWeights)::Nothing
    cuda_loftr_pack_posenc2d!(ws.feat_c0_tok, ws.fpn_a.feat_c; temp_bug_fix = false)
    cuda_loftr_pack_posenc2d!(ws.feat_c1_tok, ws.fpn_b.feat_c; temp_bug_fix = false)
    for i in 1:8
        layer = weights.coarse_layers[i]
        if weights.coarse_is_self[i]
            _loftr_coarse_layer_cuda!(ws, ws.feat_c0_tok, ws.feat_c0_tok, layer)
            _loftr_coarse_layer_cuda!(ws, ws.feat_c1_tok, ws.feat_c1_tok, layer)
        else
            _loftr_coarse_layer_cuda!(ws, ws.feat_c0_tok, ws.feat_c1_tok, layer)
            _loftr_coarse_layer_cuda!(ws, ws.feat_c1_tok, ws.feat_c0_tok, layer)
        end
    end
    return nothing
end

function _loftr_cuda_gather_c_tokens_kernel!(c_sel_a, c_sel_b, fc0, fc1, idx_a, idx_b, n_matches::Int)
    idx = _cuda_operator_index()
    total = 256 * n_matches
    if idx <= total
        m0, ch0 = divrem(idx - 1, 256)
        m = m0 + 1
        ch = ch0 + 1
        @inbounds begin
            ia = Int(idx_a[m])
            ib = Int(idx_b[m])
            c_sel_a[ch, m] = fc0[ch, ia]
            c_sel_b[ch, m] = fc1[ch, ib]
        end
    end
    return nothing
end

function _loftr_cuda_concat_cf_kernel!(cat_cf, win, c_proj, n_matches::Int)
    idx = _cuda_operator_index()
    cols = 25 * n_matches
    total = 256 * cols
    if idx <= total
        col0, ch0 = divrem(idx - 1, 256)
        col = col0 + 1
        ch = ch0 + 1
        m0, w0 = divrem(col0, 25)
        m = m0 + 1
        w = w0 + 1
        @inbounds cat_cf[ch, col] = ch <= 128 ? win[ch, w, m] : c_proj[ch - 128, m]
    end
    return nothing
end

function _loftr_fine_layer_cuda!(
    ws::LoFTRCUDAWorkspace,
    x2_full::CUDA.CuMatrix{Float32},
    src2_full::CUDA.CuMatrix{Float32},
    layer::LoFTREncoderLayerCUDAWeights,
    n_matches::Int,
)::Nothing
    cols = 25 * n_matches
    x2 = view(x2_full, :, 1:cols)
    src2 = view(src2_full, :, 1:cols)
    q2 = view(ws.q_f_mat, :, 1:cols)
    k2 = view(ws.k_f_mat, :, 1:cols)
    v2 = view(ws.v_f_mat, :, 1:cols)
    attn2 = view(ws.attn_f_mat, :, 1:cols)
    msg2 = view(ws.msg_f_mat, :, 1:cols)
    cat = view(ws.cat_f, :, 1:cols)
    mlp_h = view(ws.mlp_f, :, 1:cols)
    out = view(ws.out_f, :, 1:cols)
    threads = _CUDA_OPERATOR_THREADS

    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(q2, layer.q_proj_w, x2)
        LinearAlgebra.mul!(k2, layer.k_proj_w, src2)
        LinearAlgebra.mul!(v2, layer.v_proj_w, src2)
    end
    cuda_loftr_elu_plus_one!(q2, q2)
    cuda_loftr_elu_plus_one!(k2, k2)

    cuda_loftr_linear_attention_batched!(
        ws.attn_f, ws.q_f, ws.k_f, ws.v_f, ws.kv_f, ws.ksum_f, ws.z_f, n_matches; num_heads = 8, eps = 1.0f-6
    )

    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(msg2, layer.merge_w, attn2)
    end
    cuda_layernorm!(msg2, msg2, layer.norm1_w, layer.norm1_b; eps = 1.0f-5)

    CUDA.@cuda threads = threads blocks = cld(256 * cols, threads) _loftr_cuda_concat_rows_kernel!(
        cat, x2, msg2, 128, 128, cols
    )
    _loftr_cuda_linear!(mlp_h, cat, layer.mlp0_w, nothing; relu = true)
    _cuda_with_blas_math(true) do
        LinearAlgebra.mul!(out, layer.mlp2_w, mlp_h)
    end
    cuda_layernorm!(out, out, layer.norm2_w, layer.norm2_b; eps = 1.0f-5)
    CUDA.@cuda threads = threads blocks = cld(128 * cols, threads) _loftr_cuda_add_inplace_kernel!(x2, out)
    return nothing
end

function _loftr_fine_match_cuda!(ws::LoFTRCUDAWorkspace, weights::LoFTRCUDAWeights, n_matches::Int)::Nothing
    wac = ws.width_a ÷ 8
    wbc = ws.width_b ÷ 8
    threads = _CUDA_OPERATOR_THREADS
    cols = 25 * n_matches

    cuda_loftr_unfold_windows!(ws.win_a, ws.fpn_a.feat_f, ws.idx_a, n_matches, wac; W = 5, stride = 4)
    cuda_loftr_unfold_windows!(ws.win_b, ws.fpn_b.feat_f, ws.idx_b, n_matches, wbc; W = 5, stride = 4)

    fp = weights.fine_preprocess
    c_sel_a = view(ws.c_sel_a, :, 1:n_matches)
    c_sel_b = view(ws.c_sel_b, :, 1:n_matches)
    CUDA.@cuda threads = threads blocks = cld(256 * n_matches, threads) _loftr_cuda_gather_c_tokens_kernel!(
        c_sel_a, c_sel_b, ws.feat_c0_tok, ws.feat_c1_tok, ws.idx_a, ws.idx_b, n_matches
    )

    c_proj_a = view(ws.c_proj_a, :, 1:n_matches)
    c_proj_b = view(ws.c_proj_b, :, 1:n_matches)
    _loftr_cuda_linear!(c_proj_a, c_sel_a, fp.down_proj_w, fp.down_proj_b; relu = false)
    _loftr_cuda_linear!(c_proj_b, c_sel_b, fp.down_proj_w, fp.down_proj_b; relu = false)

    cat_cf = view(ws.cat_cf, :, 1:cols)
    wa2 = view(ws.win_a_mat, :, 1:cols)
    wb2 = view(ws.win_b_mat, :, 1:cols)

    CUDA.@cuda threads = threads blocks = cld(256 * cols, threads) _loftr_cuda_concat_cf_kernel!(cat_cf, ws.win_a, c_proj_a, n_matches)
    _loftr_cuda_linear!(wa2, cat_cf, fp.merge_feat_w, fp.merge_feat_b; relu = false)

    CUDA.@cuda threads = threads blocks = cld(256 * cols, threads) _loftr_cuda_concat_cf_kernel!(cat_cf, ws.win_b, c_proj_b, n_matches)
    _loftr_cuda_linear!(wb2, cat_cf, fp.merge_feat_w, fp.merge_feat_b; relu = false)

    for i in 1:2
        layer = weights.fine_layers[i]
        if weights.fine_is_self[i]
            _loftr_fine_layer_cuda!(ws, ws.win_a_mat, ws.win_a_mat, layer, n_matches)
            _loftr_fine_layer_cuda!(ws, ws.win_b_mat, ws.win_b_mat, layer, n_matches)
        else
            _loftr_fine_layer_cuda!(ws, ws.win_a_mat, ws.win_b_mat, layer, n_matches)
            _loftr_fine_layer_cuda!(ws, ws.win_b_mat, ws.win_a_mat, layer, n_matches)
        end
    end

    cuda_loftr_dsnt_fine_match!(ws.offsets_b, ws.win_a, ws.win_b, n_matches; W = 5)
    return nothing
end

function _loftr_cuda_build_kpts_kernel!(kpts_a, kpts_b, scores_out, idx_a, idx_b, mconf, offsets_b, wac::Int, wbc::Int, n_matches::Int)
    m = _cuda_operator_index()
    if m <= n_matches
        @inbounds begin
            ia0 = Int(idx_a[m]) - 1
            ib0 = Int(idx_b[m]) - 1
            kpts_a[1, m] = Float32(mod(ia0, wac)) * 8.0f0 + 1.0f0
            kpts_a[2, m] = Float32(fld(ia0, wac)) * 8.0f0 + 1.0f0
            kpts_b[1, m] = Float32(mod(ib0, wbc)) * 8.0f0 + 4.0f0 * offsets_b[1, m] + 1.0f0
            kpts_b[2, m] = Float32(fld(ib0, wbc)) * 8.0f0 + 4.0f0 * offsets_b[2, m] + 1.0f0
            scores_out[m] = mconf[m]
        end
    end
    return nothing
end

function _loftr_match_images_cuda(
    ws::LoFTRCUDAWorkspace{T},
    weights::LoFTRCUDAWeights{T},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    threshold::Float32,
) where {T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    (ba == 1 && bb == 1) || throw(ArgumentError("LoFTR match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )

    ped = weights.pedantic
    _loftr_backbone_cuda!(ws.fpn_a, weights.backbone, img_a, ped)
    _loftr_backbone_cuda!(ws.fpn_b, weights.backbone, img_b, ped)
    return _loftr_match_features_cuda(ws, weights, threshold)
end

function _loftr_match_features_cuda(ws::LoFTRCUDAWorkspace, weights::LoFTRCUDAWeights, threshold::Float32)
    _loftr_coarse_transformer_cuda!(ws, weights)

    wac, hac = ws.width_a ÷ 8, ws.height_a ÷ 8
    wbc, hbc = ws.width_b ÷ 8, ws.height_b ÷ 8
    n_matches = cuda_loftr_dual_softmax_match!(
        ws.idx_a,
        ws.idx_b,
        ws.mconf,
        ws.conf_buf,
        ws.sim_buf,
        ws.row_max,
        ws.col_max,
        ws.cand_mask,
        ws.cand_offsets,
        ws.row_best_j,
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

    if n_matches == 0
        return NeuralFeatures.CoordinateMatches(
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuMatrix{Float32}(undef, 2, 0),
            CUDA.CuVector{Float32}(undef, 0),
        )
    end

    _loftr_fine_match_cuda!(ws, weights, n_matches)

    kpts_a = CUDA.CuMatrix{Float32}(undef, 2, n_matches)
    kpts_b = CUDA.CuMatrix{Float32}(undef, 2, n_matches)
    scores = CUDA.CuVector{Float32}(undef, n_matches)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(n_matches, threads) _loftr_cuda_build_kpts_kernel!(
        kpts_a, kpts_b, scores, ws.idx_a, ws.idx_b, ws.mconf, ws.offsets_b, wac, wbc, n_matches
    )
    return NeuralFeatures.CoordinateMatches(kpts_a, kpts_b, scores)
end

function match_images_loftr_cuda(
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend,P,LoFTRCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = loftr_cuda_workspace(matcher, ha, wa, hb, wb, max(ba, bb))
    return _with_loftr_cuda_lease(ws) do leased
        _loftr_match_images_cuda(leased, matcher.weights, img_a, img_b, matcher.spec.match_threshold)
    end
end

function match_images_loftr_cuda!(
    ws::LoFTRCUDAWorkspace{T},
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.LoFTR,NeuralFeatures.CUDABackend,P,LoFTRCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_loftr_cuda_lease(ws) do leased
        _loftr_match_images_cuda(leased, matcher.weights, img_a, img_b, matcher.spec.match_threshold)
    end
end
