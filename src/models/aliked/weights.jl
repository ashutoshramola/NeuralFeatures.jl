function _aliked_config(variant::Symbol)
    variant === :t16 && return (8, 16, 32, 64, 64, 3, 16)
    variant === :n16 && return (16, 32, 64, 128, 128, 3, 16)
    variant === :n16rot && return (16, 32, 64, 128, 128, 3, 16)
    variant === :n32 && return (16, 32, 64, 128, 128, 3, 32)
    throw(ArgumentError("Unsupported ALIKED variant :$variant"))
end

struct ALIKEDConvLayer{A4<:AbstractArray{Float32,4}, A1}
    weight::A4
    bias::A1
    stride::Tuple{Int,Int}
    padding::Tuple{Int,Int}
end

struct ALIKEDDeformConvLayer{A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}}
    offset_conv::ALIKEDConvLayer{A4,A1}
    regular::ALIKEDConvLayer{A4,A1}
end

struct ALIKEDConvBlock{A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}}
    conv1::ALIKEDConvLayer{A4,A1}
    conv2::ALIKEDConvLayer{A4,A1}
end

struct ALIKEDResBlock{C1, C2, A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}}
    conv1::C1
    conv2::C2
    downsample::ALIKEDConvLayer{A4,A1}
end

struct ALIKEDWeights{A4<:AbstractArray{Float32,4}, A1<:AbstractVector{Float32}, A2<:AbstractMatrix{Float32}}
    c1::Int
    c2::Int
    c3::Int
    c4::Int
    dim::Int
    K::Int
    n_pos::Int
    block1::ALIKEDConvBlock{A4,A1}
    block2::ALIKEDResBlock{ALIKEDConvLayer{A4,A1},ALIKEDConvLayer{A4,A1},A4,A1}
    block3::ALIKEDResBlock{ALIKEDDeformConvLayer{A4,A1},ALIKEDDeformConvLayer{A4,A1},A4,A1}
    block4::ALIKEDResBlock{ALIKEDDeformConvLayer{A4,A1},ALIKEDDeformConvLayer{A4,A1},A4,A1}
    conv1::ALIKEDConvLayer{A4,Nothing}
    conv2::ALIKEDConvLayer{A4,Nothing}
    conv3::ALIKEDConvLayer{A4,Nothing}
    conv4::ALIKEDConvLayer{A4,Nothing}
    score_head::NTuple{4,ALIKEDConvLayer{A4,Nothing}}
    offset_conv0::ALIKEDConvLayer{A4,A1}
    offset_conv2::ALIKEDConvLayer{A4,A1}
    sf_conv_w::A2
    agg_weights::A2
end

const ALIKEDCPUWeights = ALIKEDWeights{Array{Float32,4},Vector{Float32},Matrix{Float32}}

function _load_aliked_conv_bn(
    sf::SafeTensors.SafeTensorsFile,
    conv_name::String,
    bn_name::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (1, 1),
)::ALIKEDConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$conv_name.weight", pt_shape)::Array{Float32,4}
    bn_w = _validate_shape(sf, "$bn_name.weight", (cout,))::Vector{Float32}
    bn_b = _validate_shape(sf, "$bn_name.bias", (cout,))::Vector{Float32}
    mean = _validate_shape(sf, "$bn_name.running_mean", (cout,))::Vector{Float32}
    var = _validate_shape(sf, "$bn_name.running_var", (cout,))::Vector{Float32}
    SafeTensors.tensor_info(sf, "$bn_name.num_batches_tracked").dtype === :I64 ||
        throw(ArgumentError("Expected I64 num_batches_tracked for $bn_name"))
    wf, bf = fold_conv_bn(w, nothing, mean, var, bn_w, bn_b; eps = 1.0f-5)
    return ALIKEDConvLayer(wf, bf, stride, padding)
end

function _load_aliked_dcn_bn(
    sf::SafeTensors.SafeTensorsFile,
    dcn_name::String,
    bn_name::String,
    cin::Int,
    cout::Int,
)::ALIKEDDeformConvLayer{Array{Float32,4},Vector{Float32}}
    off_w = _validate_shape(sf, "$dcn_name.offset_conv.weight", (18, cin, 3, 3))::Array{Float32,4}
    off_b = _validate_shape(sf, "$dcn_name.offset_conv.bias", (18,))::Vector{Float32}
    off_conv = ALIKEDConvLayer(off_w, off_b, (1, 1), (1, 1))
    reg_conv = _load_aliked_conv_bn(sf, "$dcn_name.regular_conv", bn_name, (cout, cin, 3, 3); stride = (1, 1), padding = (1, 1))
    return ALIKEDDeformConvLayer(off_conv, reg_conv)
end

function _load_aliked_plain_conv(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (0, 0),
)::ALIKEDConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$prefix.weight", pt_shape)::Array{Float32,4}
    b = _validate_shape(sf, "$prefix.bias", (cout,))::Vector{Float32}
    return ALIKEDConvLayer(w, b, stride, padding)
end

function _load_aliked_nobias_conv(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (0, 0),
)::ALIKEDConvLayer{Array{Float32,4},Nothing}
    w = _validate_shape(sf, "$prefix.weight", pt_shape)::Array{Float32,4}
    return ALIKEDConvLayer(w, nothing, stride, padding)
end

function load_aliked_weights(path::AbstractString, variant::Symbol)::ALIKEDCPUWeights
    c1, c2, c3, c4, dim, K, n_pos = _aliked_config(variant)
    sf = SafeTensors.load_safetensors(path)

    block1 = ALIKEDConvBlock(
        _load_aliked_conv_bn(sf, "block1.conv1", "block1.bn1", (c1, 3, 3, 3)),
        _load_aliked_conv_bn(sf, "block1.conv2", "block1.bn2", (c1, c1, 3, 3)),
    )
    block2 = ALIKEDResBlock(
        _load_aliked_conv_bn(sf, "block2.conv1", "block2.bn1", (c2, c1, 3, 3)),
        _load_aliked_conv_bn(sf, "block2.conv2", "block2.bn2", (c2, c2, 3, 3)),
        _load_aliked_plain_conv(sf, "block2.downsample", (c2, c1, 1, 1)),
    )
    block3 = ALIKEDResBlock(
        _load_aliked_dcn_bn(sf, "block3.conv1", "block3.bn1", c2, c3),
        _load_aliked_dcn_bn(sf, "block3.conv2", "block3.bn2", c3, c3),
        _load_aliked_plain_conv(sf, "block3.downsample", (c3, c2, 1, 1)),
    )
    block4 = ALIKEDResBlock(
        _load_aliked_dcn_bn(sf, "block4.conv1", "block4.bn1", c3, c4),
        _load_aliked_dcn_bn(sf, "block4.conv2", "block4.bn2", c4, c4),
        _load_aliked_plain_conv(sf, "block4.downsample", (c4, c3, 1, 1)),
    )

    d4 = dim ÷ 4
    conv1 = _load_aliked_nobias_conv(sf, "conv1", (d4, c1, 1, 1))
    conv2 = _load_aliked_nobias_conv(sf, "conv2", (d4, c2, 1, 1))
    conv3 = _load_aliked_nobias_conv(sf, "conv3", (d4, c3, 1, 1))
    conv4 = _load_aliked_nobias_conv(sf, "conv4", (d4, c4, 1, 1))

    score_head = (
        _load_aliked_nobias_conv(sf, "score_head.0", (8, dim, 1, 1); padding = (0, 0)),
        _load_aliked_nobias_conv(sf, "score_head.2", (4, 8, 3, 3); padding = (1, 1)),
        _load_aliked_nobias_conv(sf, "score_head.4", (4, 4, 3, 3); padding = (1, 1)),
        _load_aliked_nobias_conv(sf, "score_head.6", (1, 4, 3, 3); padding = (1, 1)),
    )

    offset_conv0 = _load_aliked_plain_conv(sf, "desc_head.offset_conv.0", (2 * n_pos, dim, K, K); padding = (0, 0))
    offset_conv2 = _load_aliked_plain_conv(sf, "desc_head.offset_conv.2", (2 * n_pos, 2 * n_pos, 1, 1); padding = (0, 0))

    # sf_conv is Conv2d(dim, dim, 1, bias=False); PyTorch shape (dim, dim, 1, 1) -> Julia (1, 1, dim, dim)
    sf_raw = _validate_shape(sf, "desc_head.sf_conv.weight", (dim, dim, 1, 1))::Array{Float32,4}
    sf_conv_w = collect(transpose(reshape(sf_raw, dim, dim)))

    # agg_weights is PyTorch (n_pos, dim_c, dim_d) -> Julia SafeTensors (dim_d, dim_c, n_pos)
    agg_raw = _validate_shape(sf, "desc_head.agg_weights", (n_pos, dim, dim))::Array{Float32,3}
    agg_weights = reshape(agg_raw, dim, dim * n_pos)

    return ALIKEDCPUWeights(
        c1,
        c2,
        c3,
        c4,
        dim,
        K,
        n_pos,
        block1,
        block2,
        block3,
        block4,
        conv1,
        conv2,
        conv3,
        conv4,
        score_head,
        offset_conv0,
        offset_conv2,
        sf_conv_w,
        agg_weights,
    )
end
