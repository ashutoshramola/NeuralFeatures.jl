struct LoFTRConvLayer{A4<:AbstractArray{Float32,4},A1}
    weight::A4
    bias::A1
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct LoFTRBasicBlock{A4<:AbstractArray{Float32,4},A1,D}
    conv1::LoFTRConvLayer{A4,A1}
    conv2::LoFTRConvLayer{A4,A1}
    downsample::D
end

struct LoFTRFPN82Weights{A4<:AbstractArray{Float32,4},A1<:AbstractVector{Float32}}
    conv1::LoFTRConvLayer{A4,A1}
    layer1::NTuple{2,LoFTRBasicBlock{A4,A1,Nothing}}
    layer2_0::LoFTRBasicBlock{A4,A1,LoFTRConvLayer{A4,A1}}
    layer2_1::LoFTRBasicBlock{A4,A1,Nothing}
    layer3_0::LoFTRBasicBlock{A4,A1,LoFTRConvLayer{A4,A1}}
    layer3_1::LoFTRBasicBlock{A4,A1,Nothing}
    layer3_outconv::LoFTRConvLayer{A4,Nothing}
    layer2_outconv::LoFTRConvLayer{A4,Nothing}
    layer2_outconv2_0::LoFTRConvLayer{A4,A1}
    layer2_outconv2_3::LoFTRConvLayer{A4,Nothing}
    layer1_outconv::LoFTRConvLayer{A4,Nothing}
    layer1_outconv2_0::LoFTRConvLayer{A4,A1}
    layer1_outconv2_3::LoFTRConvLayer{A4,Nothing}
end

struct LoFTREncoderLayerWeights{A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    q_proj_w::A2
    k_proj_w::A2
    v_proj_w::A2
    merge_w::A2
    mlp0_w::A2
    mlp2_w::A2
    norm1_w::A1
    norm1_b::A1
    norm2_w::A1
    norm2_b::A1
end

struct LoFTRFinePreprocessWeights{A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    down_proj_w::A2
    down_proj_b::A1
    merge_feat_w::A2
    merge_feat_b::A1
end

struct LoFTRWeights{A4<:AbstractArray{Float32,4},A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    backbone::LoFTRFPN82Weights{A4,A1}
    coarse_layers::NTuple{8,LoFTREncoderLayerWeights{A2,A1}}
    coarse_is_self::NTuple{8,Bool}
    fine_preprocess::LoFTRFinePreprocessWeights{A2,A1}
    fine_layers::NTuple{2,LoFTREncoderLayerWeights{A2,A1}}
    fine_is_self::NTuple{2,Bool}
end

const LoFTRCPUWeights = LoFTRWeights{Array{Float32,4},Matrix{Float32},Vector{Float32}}

function _load_loftr_conv_bn(
    sf::SafeTensors.SafeTensorsFile,
    conv_prefix::String,
    bn_prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (1, 1),
)::LoFTRConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$conv_prefix.weight", pt_shape)::Array{Float32,4}
    bn_w = _validate_shape(sf, "$bn_prefix.weight", (cout,))::Vector{Float32}
    bn_b = _validate_shape(sf, "$bn_prefix.bias", (cout,))::Vector{Float32}
    mean = _validate_shape(sf, "$bn_prefix.running_mean", (cout,))::Vector{Float32}
    var = _validate_shape(sf, "$bn_prefix.running_var", (cout,))::Vector{Float32}
    SafeTensors.tensor_info(sf, "$bn_prefix.num_batches_tracked").dtype === :I64 ||
        throw(ArgumentError("Expected I64 num_batches_tracked for $bn_prefix"))
    wf, bf = fold_conv_bn(w, nothing, mean, var, bn_w, bn_b; eps = 1.0f-5)
    return LoFTRConvLayer(wf, bf, stride, padding)
end

function _load_loftr_conv_nobn(
    sf::SafeTensors.SafeTensorsFile,
    conv_prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (0, 0),
)::LoFTRConvLayer{Array{Float32,4},Nothing}
    w = _validate_shape(sf, "$conv_prefix.weight", pt_shape)::Array{Float32,4}
    return LoFTRConvLayer(w, nothing, stride, padding)
end

function _load_loftr_basic_block(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    cin::Int,
    cout::Int,
    stride::Int,
    has_downsample::Bool,
)
    c1 = _load_loftr_conv_bn(sf, "$prefix.conv1", "$prefix.bn1", (cout, cin, 3, 3); stride = (stride, stride), padding = (1, 1))
    c2 = _load_loftr_conv_bn(sf, "$prefix.conv2", "$prefix.bn2", (cout, cout, 3, 3); stride = (1, 1), padding = (1, 1))
    ds = has_downsample ?
        _load_loftr_conv_bn(sf, "$prefix.downsample.0", "$prefix.downsample.1", (cout, cin, 1, 1); stride = (stride, stride), padding = (0, 0)) :
        nothing
    return LoFTRBasicBlock(c1, c2, ds)
end

function _load_loftr_encoder_layer(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    d_model::Int,
)::LoFTREncoderLayerWeights{Matrix{Float32},Vector{Float32}}
    # Linear weights stored in SafeTensors as PyTorch (out, in) -> flipped to Julia (in, out) by st.read_tensor?
    # Note SafeTensors.read_tensor flips dimension order, so PyTorch (out, in) becomes (in, out) in Julia; transpose to (out, in) for mul!(out, w, x).
    q_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.q_proj.weight", (d_model, d_model))::Matrix{Float32}))
    k_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.k_proj.weight", (d_model, d_model))::Matrix{Float32}))
    v_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.v_proj.weight", (d_model, d_model))::Matrix{Float32}))
    m_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.merge.weight", (d_model, d_model))::Matrix{Float32}))
    mlp0_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.mlp.0.weight", (2 * d_model, 2 * d_model))::Matrix{Float32}))
    mlp2_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.mlp.2.weight", (d_model, 2 * d_model))::Matrix{Float32}))
    n1_w = _validate_shape(sf, "$prefix.norm1.weight", (d_model,))::Vector{Float32}
    n1_b = _validate_shape(sf, "$prefix.norm1.bias", (d_model,))::Vector{Float32}
    n2_w = _validate_shape(sf, "$prefix.norm2.weight", (d_model,))::Vector{Float32}
    n2_b = _validate_shape(sf, "$prefix.norm2.bias", (d_model,))::Vector{Float32}
    return LoFTREncoderLayerWeights(q_w, k_w, v_w, m_w, mlp0_w, mlp2_w, n1_w, n1_b, n2_w, n2_b)
end

function load_loftr_weights(path::AbstractString)::LoFTRCPUWeights
    sf = SafeTensors.load_safetensors(path)
    backbone = LoFTRFPN82Weights(
        _load_loftr_conv_bn(sf, "backbone.conv1", "backbone.bn1", (128, 1, 7, 7); stride = (2, 2), padding = (3, 3)),
        (
            _load_loftr_basic_block(sf, "backbone.layer1.0", 128, 128, 1, false),
            _load_loftr_basic_block(sf, "backbone.layer1.1", 128, 128, 1, false),
        ),
        _load_loftr_basic_block(sf, "backbone.layer2.0", 128, 196, 2, true),
        _load_loftr_basic_block(sf, "backbone.layer2.1", 196, 196, 1, false),
        _load_loftr_basic_block(sf, "backbone.layer3.0", 196, 256, 2, true),
        _load_loftr_basic_block(sf, "backbone.layer3.1", 256, 256, 1, false),
        _load_loftr_conv_nobn(sf, "backbone.layer3_outconv", (256, 256, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_loftr_conv_nobn(sf, "backbone.layer2_outconv", (256, 196, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_loftr_conv_bn(sf, "backbone.layer2_outconv2.0", "backbone.layer2_outconv2.1", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_loftr_conv_nobn(sf, "backbone.layer2_outconv2.3", (196, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_loftr_conv_nobn(sf, "backbone.layer1_outconv", (196, 128, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_loftr_conv_bn(sf, "backbone.layer1_outconv2.0", "backbone.layer1_outconv2.1", (196, 196, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_loftr_conv_nobn(sf, "backbone.layer1_outconv2.3", (128, 196, 3, 3); stride = (1, 1), padding = (1, 1)),
    )

    coarse_layers = ntuple(i -> _load_loftr_encoder_layer(sf, "loftr_coarse.layers.$(i - 1)", 256), 8)
    coarse_is_self = (true, false, true, false, true, false, true, false)

    dp_w = Matrix{Float32}(transpose(_validate_shape(sf, "fine_preprocess.down_proj.weight", (128, 256))::Matrix{Float32}))
    dp_b = _validate_shape(sf, "fine_preprocess.down_proj.bias", (128,))::Vector{Float32}
    mf_w = Matrix{Float32}(transpose(_validate_shape(sf, "fine_preprocess.merge_feat.weight", (128, 256))::Matrix{Float32}))
    mf_b = _validate_shape(sf, "fine_preprocess.merge_feat.bias", (128,))::Vector{Float32}
    fine_preprocess = LoFTRFinePreprocessWeights(dp_w, dp_b, mf_w, mf_b)

    fine_layers = ntuple(i -> _load_loftr_encoder_layer(sf, "loftr_fine.layers.$(i - 1)", 128), 2)
    fine_is_self = (true, false)

    return LoFTRWeights(backbone, coarse_layers, coarse_is_self, fine_preprocess, fine_layers, fine_is_self)
end
