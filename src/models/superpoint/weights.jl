struct SuperPointWeights{A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}}
    conv1a::FoldedConvLayer{A4,A1}
    conv1b::FoldedConvLayer{A4,A1}
    conv2a::FoldedConvLayer{A4,A1}
    conv2b::FoldedConvLayer{A4,A1}
    conv3a::FoldedConvLayer{A4,A1}
    conv3b::FoldedConvLayer{A4,A1}
    conv4a::FoldedConvLayer{A4,A1}
    conv4b::FoldedConvLayer{A4,A1}
    convPa::FoldedConvLayer{A4,A1}
    convPb::FoldedConvLayer{A4,A1}
    convDa::FoldedConvLayer{A4,A1}
    convDb::FoldedConvLayer{A4,A1}
end

const SuperPointCPUWeights = SuperPointWeights{Array{Float32,4},Vector{Float32}}

function load_superpoint_weights(path::AbstractString)::SuperPointCPUWeights
    sf = SafeTensors.load_safetensors(path)
    return SuperPointCPUWeights(
        _load_plain_conv_layer(sf, "conv1a", (64, 1, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv1b", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv2a", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv2b", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv3a", (128, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv3b", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv4a", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "conv4b", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "convPa", (256, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "convPb", (65, 256, 1, 1); stride = (1, 1), padding = (0, 0)),
        _load_plain_conv_layer(sf, "convDa", (256, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        _load_plain_conv_layer(sf, "convDb", (256, 256, 1, 1); stride = (1, 1), padding = (0, 0)),
    )
end
