struct TinyRoMaWeights{A4<:AbstractArray{Float32,4},A1<:AbstractVector{Float32}}
    block1::NTuple{4,FoldedConvLayer{A4,A1}}
    skip1_weight::A4
    skip1_bias::A1
    block2::NTuple{2,FoldedConvLayer{A4,A1}}
    block3::NTuple{3,FoldedConvLayer{A4,A1}}
    block4::NTuple{3,FoldedConvLayer{A4,A1}}
    block5::NTuple{4,FoldedConvLayer{A4,A1}}
    block_fusion::NTuple{3,FoldedConvLayer{A4,A1}}
    coarse_hidden::NTuple{4,FoldedConvLayer{A4,A1}}
    coarse_out::FoldedConvLayer{A4,A1}
    fine_hidden::NTuple{4,FoldedConvLayer{A4,A1}}
    fine_out::FoldedConvLayer{A4,A1}
end

const TinyRoMaCPUWeights = TinyRoMaWeights{Array{Float32,4},Vector{Float32}}

function load_tiny_roma_weights(path::AbstractString)::TinyRoMaCPUWeights
    sf = SafeTensors.load_safetensors(path)

    block1 = (
        _load_conv_bn_layer(sf, "xfeat.0.block1.0", (4, 1, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block1.1", (8, 4, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block1.2", (8, 8, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block1.3", (24, 8, 3, 3); stride = (2, 2), padding = (1, 1)),
    )
    skip1_w = _validate_shape(sf, "xfeat.0.skip1.1.weight", (24, 1, 1, 1))::Array{Float32,4}
    skip1_b = _validate_shape(sf, "xfeat.0.skip1.1.bias", (24,))::Vector{Float32}

    block2 = (
        _load_conv_bn_layer(sf, "xfeat.0.block2.0", (24, 24, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block2.1", (24, 24, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    block3 = (
        _load_conv_bn_layer(sf, "xfeat.0.block3.0", (64, 24, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block3.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block3.2", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    block4 = (
        _load_conv_bn_layer(sf, "xfeat.0.block4.0", (64, 64, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block4.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block4.2", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    block5 = (
        _load_conv_bn_layer(sf, "xfeat.0.block5.0", (128, 64, 3, 3); stride = (2, 2), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block5.1", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block5.2", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block5.3", (64, 128, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
    block_fusion = (
        _load_conv_bn_layer(sf, "xfeat.0.block_fusion.0", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "xfeat.0.block_fusion.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "xfeat.0.block_fusion.2", (64, 64, 1, 1); stride = (1, 1), padding = (0, 0)),
    )

    coarse_hidden = (
        _load_conv_bn_layer(sf, "coarse_matcher.0", (256, 130, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "coarse_matcher.1", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "coarse_matcher.2", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "coarse_matcher.3", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    coarse_out = _load_plain_conv_layer(sf, "coarse_matcher.4", (3, 256, 1, 1); stride = (1, 1), padding = (0, 0))

    fine_hidden = (
        _load_conv_bn_layer(sf, "fine_matcher.0", (64, 50, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "fine_matcher.1", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "fine_matcher.2", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_conv_bn_layer(sf, "fine_matcher.3", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
    )
    fine_out = _load_plain_conv_layer(sf, "fine_matcher.4", (3, 64, 1, 1); stride = (1, 1), padding = (0, 0))

    return TinyRoMaWeights(
        block1,
        skip1_w,
        skip1_b,
        block2,
        block3,
        block4,
        block5,
        block_fusion,
        coarse_hidden,
        coarse_out,
        fine_hidden,
        fine_out,
    )
end
