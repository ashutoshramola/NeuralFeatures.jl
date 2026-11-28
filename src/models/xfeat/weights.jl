struct FoldedConvLayer{A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}}
    weight::A4
    bias::A1
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct FoldedLinearLayer{A2<:AbstractMatrix{Float32}, A1<:AbstractVector{Float32}}
    weight::A2
    bias::A1
end

struct XFeatWeights{
    A4<:AbstractArray{Float32,4},
    A1<:AbstractVector{Float32},
    A2<:AbstractMatrix{Float32},
}
    block1::NTuple{4,FoldedConvLayer{A4,A1}}
    skip1_weight::A4
    skip1_bias::A1
    block2::NTuple{2,FoldedConvLayer{A4,A1}}
    block3::NTuple{3,FoldedConvLayer{A4,A1}}
    block4::NTuple{3,FoldedConvLayer{A4,A1}}
    block5::NTuple{4,FoldedConvLayer{A4,A1}}
    block_fusion::NTuple{3,FoldedConvLayer{A4,A1}}
    heatmap_head::NTuple{3,FoldedConvLayer{A4,A1}}
    keypoint_head::NTuple{4,FoldedConvLayer{A4,A1}}
    fine_matcher_hidden::NTuple{4,FoldedLinearLayer{A2,A1}}
    fine_matcher_out::FoldedLinearLayer{A2,A1}
end

const XFeatCPUWeights = XFeatWeights{Array{Float32,4},Vector{Float32},Matrix{Float32}}

function _validate_shape(sf::SafeTensors.SafeTensorsFile, name::String, expected_shape::Tuple{Vararg{Int}})
    desc = SafeTensors.tensor_info(sf, name)
    desc.dtype === :F32 || throw(ArgumentError("Expected F32 for tensor $name, got $(desc.dtype)"))
    desc.shape == expected_shape || throw(ArgumentError("Shape mismatch for $name: expected PyTorch shape $expected_shape, got $(desc.shape)"))
    return SafeTensors.read_tensor(sf, name)::Array{Float32,length(expected_shape)}
end

function _load_conv_bn_layer(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (1, 1),
)::FoldedConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$prefix.layer.0.weight", pt_shape)::Array{Float32,4}
    mean = _validate_shape(sf, "$prefix.layer.1.running_mean", (cout,))::Vector{Float32}
    var = _validate_shape(sf, "$prefix.layer.1.running_var", (cout,))::Vector{Float32}
    SafeTensors.tensor_info(sf, "$prefix.layer.1.num_batches_tracked").dtype === :I64 ||
        throw(ArgumentError("Expected I64 num_batches_tracked for $prefix"))
    wf, bf = fold_conv_bn(w, nothing, mean, var, nothing, nothing; eps = 1.0f-5)
    return FoldedConvLayer(wf, bf, stride, padding)
end

function _load_plain_conv_layer(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (0, 0),
)::FoldedConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$prefix.weight", pt_shape)::Array{Float32,4}
    b = _validate_shape(sf, "$prefix.bias", (cout,))::Vector{Float32}
    return FoldedConvLayer(w, b, stride, padding)
end

function _load_linear_bn_layer(
    sf::SafeTensors.SafeTensorsFile,
    lin_idx::Int,
    bn_idx::Int,
    dout::Int,
    din::Int,
)::FoldedLinearLayer{Matrix{Float32},Vector{Float32}}
    w_raw = _validate_shape(sf, "fine_matcher.$lin_idx.weight", (dout, din))::Matrix{Float32}
    w = collect(transpose(w_raw))
    b = _validate_shape(sf, "fine_matcher.$lin_idx.bias", (dout,))::Vector{Float32}
    mean = _validate_shape(sf, "fine_matcher.$bn_idx.running_mean", (dout,))::Vector{Float32}
    var = _validate_shape(sf, "fine_matcher.$bn_idx.running_var", (dout,))::Vector{Float32}
    SafeTensors.tensor_info(sf, "fine_matcher.$bn_idx.num_batches_tracked").dtype === :I64 ||
        throw(ArgumentError("Expected I64 num_batches_tracked for fine_matcher.$bn_idx"))
    wf, bf = fold_linear_bn(w, b, mean, var, nothing, nothing; eps = 1.0f-5)
    return FoldedLinearLayer(wf, bf)
end

function load_xfeat_weights(path::AbstractString)::XFeatCPUWeights
    sf = SafeTensors.load_safetensors(path)

    block1 = (
        _load_conv_bn_layer(sf, "block1.0", (4, 1, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block1.1", (8, 4, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block1.2", (8, 8, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block1.3", (24, 8, 3, 3); stride = (2, 2), padding = (1, 1)),
    )
    skip1_w = _validate_shape(sf, "skip1.1.weight", (24, 1, 1, 1))::Array{Float32,4}
    skip1_b = _validate_shape(sf, "skip1.1.bias", (24,))::Vector{Float32}

    block2 = (
        _load_conv_bn_layer(sf, "block2.0", (24, 24, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block2.1", (24, 24, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    block3 = (
        _load_conv_bn_layer(sf, "block3.0", (64, 24, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block3.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block3.2", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    block4 = (
        _load_conv_bn_layer(sf, "block4.0", (64, 64, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block4.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block4.2", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    block5 = (
        _load_conv_bn_layer(sf, "block5.0", (128, 64, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block5.1", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block5.2", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block5.3", (64, 128, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    block_fusion = (
        _load_conv_bn_layer(sf, "block_fusion.0", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "block_fusion.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "block_fusion.2", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    heatmap_head = (
        _load_conv_bn_layer(sf, "heatmap_head.0", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_conv_bn_layer(sf, "heatmap_head.1", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_plain_conv_layer(sf, "heatmap_head.2", (1, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    keypoint_head = (
        _load_conv_bn_layer(sf, "keypoint_head.0", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_conv_bn_layer(sf, "keypoint_head.1", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_conv_bn_layer(sf, "keypoint_head.2", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_plain_conv_layer(sf, "keypoint_head.3", (65, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    fine_matcher_hidden = (
        _load_linear_bn_layer(sf, 0, 1, 512, 128),
        _load_linear_bn_layer(sf, 3, 4, 512, 512),
        _load_linear_bn_layer(sf, 6, 7, 512, 512),
        _load_linear_bn_layer(sf, 9, 10, 512, 512),
    )
    fm_w_raw = _validate_shape(sf, "fine_matcher.12.weight", (64, 512))::Matrix{Float32}
    fine_matcher_out = FoldedLinearLayer(
        collect(transpose(fm_w_raw)),
        _validate_shape(sf, "fine_matcher.12.bias", (64,))::Vector{Float32},
    )

    return XFeatWeights(
        block1,
        skip1_w,
        skip1_b,
        block2,
        block3,
        block4,
        block5,
        block_fusion,
        heatmap_head,
        keypoint_head,
        fine_matcher_hidden,
        fine_matcher_out,
    )
end
