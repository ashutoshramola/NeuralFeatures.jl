struct RoMaVGG19Weights{A4<:AbstractArray{Float32,4},A1<:AbstractVector{Float32}}
    # Stage 1 (scale 1, 64 ch), Stage 2 (scale 2, 128 ch), Stage 3 (scale 4, 256 ch), Stage 4 (scale 8, 512 ch)
    stage1::NTuple{2,FoldedConvLayer{A4,A1}}
    stage2::NTuple{2,FoldedConvLayer{A4,A1}}
    stage3::NTuple{4,FoldedConvLayer{A4,A1}}
    stage4::NTuple{4,FoldedConvLayer{A4,A1}}
end

struct RoMaTransformerBlockWeights{A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32},B,L}
    norm1_w::A1
    norm1_b::A1
    q_w::A2
    q_b::B
    k_w::A2
    k_b::B
    v_w::A2
    v_b::B
    proj_w::A2
    proj_b::A1
    ls1_gamma::L
    norm2_w::A1
    norm2_b::A1
    fc1_w::A2
    fc1_b::A1
    fc2_w::A2
    fc2_b::A1
    ls2_gamma::L
end

struct RoMaDINOv2Weights{A4<:AbstractArray{Float32,4},A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    patch_weight::A4
    patch_bias::A1
    cls_token::A1
    pos_embed_cls::A1
    pos_embed_patch::A4 # (37, 37, 1024, 1)
    blocks::NTuple{24,RoMaTransformerBlockWeights{A2,A1,A1,A1}}
    norm_w::A1
    norm_b::A1
end

struct RoMaConvRefinerBlockWeights{A4<:AbstractArray{Float32,4},A1<:AbstractVector{Float32}}
    dw_conv::FoldedConvLayer{A4,A1} # 5x5 depthwise (5, 5, 1, C) with BN folded + bias
    pw_conv::FoldedConvLayer{A4,A1} # 1x1 pointwise (1, 1, C, C) + bias
end

struct RoMaConvRefinerWeights{A4<:AbstractArray{Float32,4},A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    local_corr_radius::Int
    disp_w::A2
    disp_b::A1
    block1::RoMaConvRefinerBlockWeights{A4,A1}
    hidden_blocks::NTuple{8,RoMaConvRefinerBlockWeights{A4,A1}}
    out_conv::FoldedConvLayer{A4,A1}
end

struct RoMaWeights{A4<:AbstractArray{Float32,4},A2<:AbstractMatrix{Float32},A1<:AbstractVector{Float32}}
    vgg::RoMaVGG19Weights{A4,A1}
    dinov2::RoMaDINOv2Weights{A4,A2,A1}
    proj16::FoldedConvLayer{A4,A1}
    proj8::FoldedConvLayer{A4,A1}
    proj4::FoldedConvLayer{A4,A1}
    proj2::FoldedConvLayer{A4,A1}
    proj1::FoldedConvLayer{A4,A1}
    gp_pos_w::A2
    gp_pos_b::A1
    dec_blocks::NTuple{5,RoMaTransformerBlockWeights{A2,A1,Nothing,Nothing}}
    dec_to_out_w::A2
    dec_to_out_b::A1
    refiner16::RoMaConvRefinerWeights{A4,A2,A1}
    refiner8::RoMaConvRefinerWeights{A4,A2,A1}
    refiner4::RoMaConvRefinerWeights{A4,A2,A1}
    refiner2::RoMaConvRefinerWeights{A4,A2,A1}
    refiner1::RoMaConvRefinerWeights{A4,A2,A1}
end

const RoMaCPUWeights = RoMaWeights{Array{Float32,4},Matrix{Float32},Vector{Float32}}

function _load_roma_conv_bn(
    sf::SafeTensors.SafeTensorsFile,
    conv_prefix::String,
    bn_prefix::String,
    pt_shape::Tuple{Int,Int,Int,Int};
    stride::Tuple{Int,Int} = (1, 1),
    padding::Tuple{Int,Int} = (0, 0),
)::FoldedConvLayer{Array{Float32,4},Vector{Float32}}
    cout = pt_shape[1]
    w = _validate_shape(sf, "$conv_prefix.weight", pt_shape)::Array{Float32,4}
    b = _validate_shape(sf, "$conv_prefix.bias", (cout,))::Vector{Float32}
    bn_w = _validate_shape(sf, "$bn_prefix.weight", (cout,))::Vector{Float32}
    bn_b = _validate_shape(sf, "$bn_prefix.bias", (cout,))::Vector{Float32}
    mean = _validate_shape(sf, "$bn_prefix.running_mean", (cout,))::Vector{Float32}
    var = _validate_shape(sf, "$bn_prefix.running_var", (cout,))::Vector{Float32}
    SafeTensors.tensor_info(sf, "$bn_prefix.num_batches_tracked").dtype === :I64 ||
        throw(ArgumentError("Expected I64 num_batches_tracked for $bn_prefix"))
    wf, bf = fold_conv_bn(w, b, mean, var, bn_w, bn_b; eps = 1.0f-5)
    return FoldedConvLayer(wf, bf, stride, padding)
end

function _load_roma_linear(sf::SafeTensors.SafeTensorsFile, prefix::String, dout::Int, din::Int)
    w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.weight", (dout, din))::Matrix{Float32}))
    b = _validate_shape(sf, "$prefix.bias", (dout,))::Vector{Float32}
    return w, b
end

function _load_roma_transformer_block(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    dim::Int;
    has_qkv_bias::Bool,
    has_layerscale::Bool,
)
    n1_w = _validate_shape(sf, "$prefix.norm1.weight", (dim,))::Vector{Float32}
    n1_b = _validate_shape(sf, "$prefix.norm1.bias", (dim,))::Vector{Float32}
    qkv_w = Matrix{Float32}(transpose(_validate_shape(sf, "$prefix.attn.qkv.weight", (3 * dim, dim))::Matrix{Float32}))
    q_w = Matrix{Float32}(qkv_w[1:dim, :])
    k_w = Matrix{Float32}(qkv_w[(dim + 1):(2 * dim), :])
    v_w = Matrix{Float32}(qkv_w[(2 * dim + 1):(3 * dim), :])
    if has_qkv_bias
        qkv_b = _validate_shape(sf, "$prefix.attn.qkv.bias", (3 * dim,))::Vector{Float32}
        q_b = Vector{Float32}(qkv_b[1:dim])
        k_b = Vector{Float32}(qkv_b[(dim + 1):(2 * dim)])
        v_b = Vector{Float32}(qkv_b[(2 * dim + 1):(3 * dim)])
    else
        q_b = nothing
        k_b = nothing
        v_b = nothing
    end
    proj_w, proj_b = _load_roma_linear(sf, "$prefix.attn.proj", dim, dim)
    ls1 = has_layerscale ? (_validate_shape(sf, "$prefix.ls1.gamma", (dim,))::Vector{Float32}) : nothing

    n2_w = _validate_shape(sf, "$prefix.norm2.weight", (dim,))::Vector{Float32}
    n2_b = _validate_shape(sf, "$prefix.norm2.bias", (dim,))::Vector{Float32}
    fc1_w, fc1_b = _load_roma_linear(sf, "$prefix.mlp.fc1", 4 * dim, dim)
    fc2_w, fc2_b = _load_roma_linear(sf, "$prefix.mlp.fc2", dim, 4 * dim)
    ls2 = has_layerscale ? (_validate_shape(sf, "$prefix.ls2.gamma", (dim,))::Vector{Float32}) : nothing

    return RoMaTransformerBlockWeights(
        n1_w,
        n1_b,
        q_w,
        q_b,
        k_w,
        k_b,
        v_w,
        v_b,
        proj_w,
        proj_b,
        ls1,
        n2_w,
        n2_b,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        ls2,
    )
end

function _load_roma_conv_refiner_block(
    sf::SafeTensors.SafeTensorsFile,
    prefix::String,
    channels::Int,
)::RoMaConvRefinerBlockWeights{Array{Float32,4},Vector{Float32}}
    dw = _load_roma_conv_bn(
        sf,
        "$prefix.0",
        "$prefix.1",
        (channels, 1, 5, 5);
        stride = (1, 1),
        padding = (2, 2),
    )
    pw = _load_plain_conv_layer(
        sf,
        "$prefix.3",
        (channels, channels, 1, 1);
        stride = (1, 1),
        padding = (0, 0),
    )
    return RoMaConvRefinerBlockWeights(dw, pw)
end

function _load_roma_conv_refiner(
    sf::SafeTensors.SafeTensorsFile,
    scale_str::String,
    channels::Int,
    disp_dim::Int,
    local_corr_radius::Int,
)::RoMaConvRefinerWeights{Array{Float32,4},Matrix{Float32},Vector{Float32}}
    prefix = "decoder.conv_refiner.$scale_str"
    dw4 = _validate_shape(sf, "$prefix.disp_emb.weight", (disp_dim, 2, 1, 1))::Array{Float32,4}
    disp_w = Matrix{Float32}(transpose(reshape(dw4, 2, disp_dim)))
    disp_b = _validate_shape(sf, "$prefix.disp_emb.bias", (disp_dim,))::Vector{Float32}
    block1 = _load_roma_conv_refiner_block(sf, "$prefix.block1", channels)
    hidden = ntuple(i -> _load_roma_conv_refiner_block(sf, "$prefix.hidden_blocks.$(i - 1)", channels), 8)
    out_conv = _load_plain_conv_layer(sf, "$prefix.out_conv", (3, channels, 1, 1); stride = (1, 1), padding = (0, 0))
    return RoMaConvRefinerWeights(local_corr_radius, disp_w, disp_b, block1, hidden, out_conv)
end

function load_roma_weights(path::AbstractString)::RoMaCPUWeights
    sf = SafeTensors.load_safetensors(path)

    vgg = RoMaVGG19Weights(
        (
            _load_roma_conv_bn(sf, "encoder.cnn.layers.0", "encoder.cnn.layers.1", (64, 3, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.3", "encoder.cnn.layers.4", (64, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
        ),
        (
            _load_roma_conv_bn(sf, "encoder.cnn.layers.7", "encoder.cnn.layers.8", (128, 64, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.10", "encoder.cnn.layers.11", (128, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
        ),
        (
            _load_roma_conv_bn(sf, "encoder.cnn.layers.14", "encoder.cnn.layers.15", (256, 128, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.17", "encoder.cnn.layers.18", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.20", "encoder.cnn.layers.21", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.23", "encoder.cnn.layers.24", (256, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
        ),
        (
            _load_roma_conv_bn(sf, "encoder.cnn.layers.27", "encoder.cnn.layers.28", (512, 256, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.30", "encoder.cnn.layers.31", (512, 512, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.33", "encoder.cnn.layers.34", (512, 512, 3, 3); stride = (1, 1), padding = (1, 1)),
            _load_roma_conv_bn(sf, "encoder.cnn.layers.36", "encoder.cnn.layers.37", (512, 512, 3, 3); stride = (1, 1), padding = (1, 1)),
        ),
    )

    patch_w = _validate_shape(sf, "dinov2.patch_embed.proj.weight", (1024, 3, 14, 14))::Array{Float32,4}
    patch_b = _validate_shape(sf, "dinov2.patch_embed.proj.bias", (1024,))::Vector{Float32}
    cls_raw = _validate_shape(sf, "dinov2.cls_token", (1, 1, 1024))::Array{Float32,3}
    cls_token = vec(copy(cls_raw))
    pe_raw = _validate_shape(sf, "dinov2.pos_embed", (1, 1370, 1024))::Array{Float32,3} # Julia shape: (1024, 1370, 1)
    pos_embed_cls = Vector{Float32}(pe_raw[:, 1, 1])
    # Patch tokens in pe_raw[:, 2:1370, 1] are (1024, 37*37) with H_p slowest, W_p fastest -> permute to WHCB (37, 37, 1024, 1)
    pe_patch_3d = reshape(pe_raw[:, 2:1370, 1], 1024, 37, 37)
    pos_embed_patch = Array{Float32,4}(undef, 37, 37, 1024, 1)
    @inbounds for c in 1:1024, y in 1:37, x in 1:37
        pos_embed_patch[x, y, c, 1] = pe_patch_3d[c, x, y]
    end
    dino_blocks = ntuple(
        i -> _load_roma_transformer_block(sf, "dinov2.blocks.$(i - 1)", 1024; has_qkv_bias = true, has_layerscale = true),
        24,
    )
    dino_norm_w = _validate_shape(sf, "dinov2.norm.weight", (1024,))::Vector{Float32}
    dino_norm_b = _validate_shape(sf, "dinov2.norm.bias", (1024,))::Vector{Float32}
    dinov2 = RoMaDINOv2Weights(
        patch_w,
        patch_b,
        cls_token,
        pos_embed_cls,
        pos_embed_patch,
        dino_blocks,
        dino_norm_w,
        dino_norm_b,
    )

    proj16 = _load_roma_conv_bn(sf, "decoder.proj.16.0", "decoder.proj.16.1", (512, 1024, 1, 1))
    proj8 = _load_roma_conv_bn(sf, "decoder.proj.8.0", "decoder.proj.8.1", (512, 512, 1, 1))
    proj4 = _load_roma_conv_bn(sf, "decoder.proj.4.0", "decoder.proj.4.1", (256, 256, 1, 1))
    proj2 = _load_roma_conv_bn(sf, "decoder.proj.2.0", "decoder.proj.2.1", (64, 128, 1, 1))
    proj1 = _load_roma_conv_bn(sf, "decoder.proj.1.0", "decoder.proj.1.1", (9, 64, 1, 1))

    gp_pw4 = _validate_shape(sf, "decoder.gps.16.pos_conv.weight", (512, 2, 1, 1))::Array{Float32,4}
    gp_pos_w = Matrix{Float32}(transpose(reshape(gp_pw4, 2, 512)))
    gp_pos_b = _validate_shape(sf, "decoder.gps.16.pos_conv.bias", (512,))::Vector{Float32}

    dec_blocks = ntuple(
        i -> _load_roma_transformer_block(
            sf,
            "decoder.embedding_decoder.blocks.$(i - 1)",
            1024;
            has_qkv_bias = false,
            has_layerscale = false,
        ),
        5,
    )
    dec_to_out_w, dec_to_out_b = _load_roma_linear(sf, "decoder.embedding_decoder.to_out", 4097, 1024)

    refiner16 = _load_roma_conv_refiner(sf, "16", 1377, 128, 7)
    refiner8 = _load_roma_conv_refiner(sf, "8", 1137, 64, 3)
    refiner4 = _load_roma_conv_refiner(sf, "4", 569, 32, 2)
    refiner2 = _load_roma_conv_refiner(sf, "2", 144, 16, 0)
    refiner1 = _load_roma_conv_refiner(sf, "1", 24, 6, 0)

    return RoMaWeights(
        vgg,
        dinov2,
        proj16,
        proj8,
        proj4,
        proj2,
        proj1,
        gp_pos_w,
        gp_pos_b,
        dec_blocks,
        dec_to_out_w,
        dec_to_out_b,
        refiner16,
        refiner8,
        refiner4,
        refiner2,
        refiner1,
    )
end
