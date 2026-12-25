struct RoMaVGG19CUDAWeights{T<:Union{Float32,Float16}}
    stage1::NTuple{2,XFeatCUDAConvLayer{T}}
    stage2::NTuple{2,XFeatCUDAConvLayer{T}}
    stage3::NTuple{4,XFeatCUDAConvLayer{T}}
    stage4::NTuple{4,XFeatCUDAConvLayer{T}}
end

struct RoMaTransformerBlockCUDAWeights{T<:Union{Float32,Float16},B,L}
    norm1_w::CUDA.CuVector{T}
    norm1_b::CUDA.CuVector{T}
    q_w::CUDA.CuMatrix{T}
    q_b::B
    k_w::CUDA.CuMatrix{T}
    k_b::B
    v_w::CUDA.CuMatrix{T}
    v_b::B
    proj_w::CUDA.CuMatrix{T}
    proj_b::CUDA.CuVector{T}
    ls1_gamma::L
    norm2_w::CUDA.CuVector{T}
    norm2_b::CUDA.CuVector{T}
    fc1_w::CUDA.CuMatrix{T}
    fc1_b::CUDA.CuVector{T}
    fc2_w::CUDA.CuMatrix{T}
    fc2_b::CUDA.CuVector{T}
    ls2_gamma::L
end

struct RoMaDINOv2CUDAWeights{T<:Union{Float32,Float16},V<:CUDA.CuVector{T}}
    patch_weight::CUDA.CuArray{T,4}
    patch_bias4::CUDA.CuArray{T,4}
    cls_token::V
    pos_embed_cls::V
    pos_embed_patch::CUDA.CuArray{T,4}
    blocks::NTuple{24,RoMaTransformerBlockCUDAWeights{T,V,V}}
    norm_w::V
    norm_b::V
end

struct RoMaConvRefinerBlockCUDAWeights{T<:Union{Float32,Float16}}
    dw_conv::XFeatCUDAConvLayer{T}
    pw_conv::XFeatCUDAConvLayer{T}
end

struct RoMaConvRefinerCUDAWeights{T<:Union{Float32,Float16}}
    local_corr_radius::Int
    disp_w::CUDA.CuMatrix{Float32}
    disp_b::CUDA.CuVector{Float32}
    block1::RoMaConvRefinerBlockCUDAWeights{T}
    hidden_blocks::NTuple{8,RoMaConvRefinerBlockCUDAWeights{T}}
    out_conv::XFeatCUDAConvLayer{Float32}
end

struct RoMaCUDAWeights{T<:Union{Float32,Float16},D<:RoMaDINOv2CUDAWeights{T}}
    vgg::RoMaVGG19CUDAWeights{T}
    dinov2::D
    proj16::XFeatCUDAConvLayer{T}
    proj8::XFeatCUDAConvLayer{T}
    proj4::XFeatCUDAConvLayer{T}
    proj2::XFeatCUDAConvLayer{T}
    proj1::XFeatCUDAConvLayer{T}
    gp_pos_w::CUDA.CuMatrix{Float32}
    gp_pos_b::CUDA.CuVector{Float32}
    dec_blocks::NTuple{5,RoMaTransformerBlockCUDAWeights{T,Nothing,Nothing}}
    dec_to_out_w::CUDA.CuMatrix{Float32}
    dec_to_out_b::CUDA.CuVector{Float32}
    refiner16::RoMaConvRefinerCUDAWeights{T}
    refiner8::RoMaConvRefinerCUDAWeights{T}
    refiner4::RoMaConvRefinerCUDAWeights{T}
    refiner2::RoMaConvRefinerCUDAWeights{T}
    refiner1::RoMaConvRefinerCUDAWeights{T}
    pedantic::Bool
end

function _to_roma_cuda_matrix(m::Matrix{Float32}, ::Type{T}) where {T<:Union{Float32,Float16}}
    return CUDA.CuMatrix(T === Float32 ? m : T.(m))
end

function _to_roma_cuda_vector(v::Vector{Float32}, ::Type{T}) where {T<:Union{Float32,Float16}}
    return CUDA.CuVector(T === Float32 ? v : T.(v))
end

function _to_roma_cuda_transformer_block(blk::NeuralFeatures.RoMaTransformerBlockWeights, ::Type{T}) where {T<:Union{Float32,Float16}}
    qb = blk.q_b === nothing ? nothing : _to_roma_cuda_vector(blk.q_b, T)
    kb = blk.k_b === nothing ? nothing : _to_roma_cuda_vector(blk.k_b, T)
    vb = blk.v_b === nothing ? nothing : _to_roma_cuda_vector(blk.v_b, T)
    ls1 = blk.ls1_gamma === nothing ? nothing : _to_roma_cuda_vector(blk.ls1_gamma, T)
    ls2 = blk.ls2_gamma === nothing ? nothing : _to_roma_cuda_vector(blk.ls2_gamma, T)
    return RoMaTransformerBlockCUDAWeights{T,typeof(qb),typeof(ls1)}(
        _to_roma_cuda_vector(blk.norm1_w, T),
        _to_roma_cuda_vector(blk.norm1_b, T),
        _to_roma_cuda_matrix(blk.q_w, T),
        qb,
        _to_roma_cuda_matrix(blk.k_w, T),
        kb,
        _to_roma_cuda_matrix(blk.v_w, T),
        vb,
        _to_roma_cuda_matrix(blk.proj_w, T),
        _to_roma_cuda_vector(blk.proj_b, T),
        ls1,
        _to_roma_cuda_vector(blk.norm2_w, T),
        _to_roma_cuda_vector(blk.norm2_b, T),
        _to_roma_cuda_matrix(blk.fc1_w, T),
        _to_roma_cuda_vector(blk.fc1_b, T),
        _to_roma_cuda_matrix(blk.fc2_w, T),
        _to_roma_cuda_vector(blk.fc2_b, T),
        ls2,
    )
end

function _to_roma_cuda_refiner(ref::NeuralFeatures.RoMaConvRefinerWeights, ::Type{T}) where {T<:Union{Float32,Float16}}
    block_fn = b -> RoMaConvRefinerBlockCUDAWeights{T}(_to_cuda_conv(b.dw_conv, T), _to_cuda_conv(b.pw_conv, T))
    return RoMaConvRefinerCUDAWeights{T}(
        ref.local_corr_radius,
        CUDA.CuMatrix(ref.disp_w),
        CUDA.CuVector(ref.disp_b),
        block_fn(ref.block1),
        map(block_fn, ref.hidden_blocks),
        _to_cuda_conv(ref.out_conv, Float32),
    )
end

function _to_roma_cuda_weights(cpu::NeuralFeatures.RoMaCPUWeights, ::Type{T}; pedantic::Bool) where {T<:Union{Float32,Float16}}
    conv = l -> _to_cuda_conv(l, T)
    vgg = RoMaVGG19CUDAWeights{T}(
        map(conv, cpu.vgg.stage1),
        map(conv, cpu.vgg.stage2),
        map(conv, cpu.vgg.stage3),
        map(conv, cpu.vgg.stage4),
    )
    cd = cpu.dinov2
    pw = CUDA.CuArray(T === Float32 ? cd.patch_weight : T.(cd.patch_weight))
    pb4 = CUDA.CuArray(reshape(T.(cd.patch_bias), 1, 1, length(cd.patch_bias), 1))
    pe_patch = CUDA.CuArray(T === Float32 ? cd.pos_embed_patch : T.(cd.pos_embed_patch))
    cls_tok = _to_roma_cuda_vector(cd.cls_token, T)
    dinov2 = RoMaDINOv2CUDAWeights{T,typeof(cls_tok)}(
        pw,
        pb4,
        cls_tok,
        _to_roma_cuda_vector(cd.pos_embed_cls, T),
        pe_patch,
        map(b -> _to_roma_cuda_transformer_block(b, T), cd.blocks),
        _to_roma_cuda_vector(cd.norm_w, T),
        _to_roma_cuda_vector(cd.norm_b, T),
    )
    return RoMaCUDAWeights{T,typeof(dinov2)}(
        vgg,
        dinov2,
        conv(cpu.proj16),
        conv(cpu.proj8),
        conv(cpu.proj4),
        conv(cpu.proj2),
        conv(cpu.proj1),
        CUDA.CuMatrix(cpu.gp_pos_w),
        CUDA.CuVector(cpu.gp_pos_b),
        map(b -> _to_roma_cuda_transformer_block(b, T), cpu.dec_blocks),
        CUDA.CuMatrix(cpu.dec_to_out_w),
        CUDA.CuVector(cpu.dec_to_out_b),
        _to_roma_cuda_refiner(cpu.refiner16, T),
        _to_roma_cuda_refiner(cpu.refiner8, T),
        _to_roma_cuda_refiner(cpu.refiner4, T),
        _to_roma_cuda_refiner(cpu.refiner2, T),
        _to_roma_cuda_refiner(cpu.refiner1, T),
        pedantic,
    )
end

function prepare_roma_cuda(
    spec::NeuralFeatures.RoMa,
    context::NeuralFeatures.InferenceContext{NeuralFeatures.CUDABackend,P},
    cpu_weights::NeuralFeatures.RoMaCPUWeights,
) where {P<:NeuralFeatures.AbstractPrecision}
    return _with_cuda_context(context) do
        T, pedantic = _cuda_precision_config(P)
        weights = _to_roma_cuda_weights(cpu_weights, T; pedantic = pedantic)
        NeuralFeatures.PreparedModel{
            NeuralFeatures.RoMa,
            NeuralFeatures.CUDABackend,
            P,
            typeof(weights),
        }(
            spec,
            context,
            weights,
        )
    end
end

function _roma_pool_view(pool::CUDA.CuVector{S}, w::Int, h::Int, c::Int) where {S}
    n = w * h * c
    n == 0 && return CUDA.CuArray{S,4}(undef, 0, 0, 0, 1)
    return reshape(view(pool, 1:n), w, h, c, 1)
end

mutable struct RoMaVGGScratchCUDA{T<:Union{Float32,Float16}}
    s1_a::CUDA.CuArray{T,4}
    s1_b::CUDA.CuArray{T,4}
    s2_in::CUDA.CuArray{T,4}
    s2_a::CUDA.CuArray{T,4}
    s2_b::CUDA.CuArray{T,4}
    s4_in::CUDA.CuArray{T,4}
    s4_a::CUDA.CuArray{T,4}
    s4_b::CUDA.CuArray{T,4}
    s8_in::CUDA.CuArray{T,4}
    s8_a::CUDA.CuArray{T,4}
    s8_b::CUDA.CuArray{T,4}
    proj1_t::CUDA.CuArray{T,4}
    proj2_t::CUDA.CuArray{T,4}
    proj4_t::CUDA.CuArray{T,4}
    proj8_t::CUDA.CuArray{T,4}
end

function RoMaVGGScratchCUDA(pool_a::CUDA.CuVector{T}, pool_b::CUDA.CuVector{T}, w::Int, h::Int) where {T<:Union{Float32,Float16}}
    w2, h2 = w ÷ 2, h ÷ 2
    w4, h4 = w ÷ 4, h ÷ 4
    w8, h8 = w ÷ 8, h ÷ 8
    # Alternate pool_a / pool_b across convolutions, immediate proj[s], and maxpool2d! so input and output never alias.
    return RoMaVGGScratchCUDA{T}(
        _roma_pool_view(pool_a, w, h, 64),
        _roma_pool_view(pool_b, w, h, 64),
        _roma_pool_view(pool_b, w2, h2, 64),
        _roma_pool_view(pool_b, w2, h2, 128),
        _roma_pool_view(pool_a, w2, h2, 128),
        _roma_pool_view(pool_a, w4, h4, 128),
        _roma_pool_view(pool_a, w4, h4, 256),
        _roma_pool_view(pool_b, w4, h4, 256),
        _roma_pool_view(pool_b, w8, h8, 256),
        _roma_pool_view(pool_b, w8, h8, 512),
        _roma_pool_view(pool_a, w8, h8, 512),
        _roma_pool_view(pool_b, w, h, 9),
        _roma_pool_view(pool_a, w2, h2, 64),
        _roma_pool_view(pool_b, w4, h4, 256),
        _roma_pool_view(pool_a, w8, h8, 512),
    )
end

mutable struct RoMaPyramidCUDA
    p1::CUDA.CuArray{Float32,4}
    p2::CUDA.CuArray{Float32,4}
    p4::CUDA.CuArray{Float32,4}
    p8::CUDA.CuArray{Float32,4}
end

function RoMaPyramidCUDA(w::Int, h::Int)
    return RoMaPyramidCUDA(
        CUDA.CuArray{Float32,4}(undef, w, h, 9, 1),
        CUDA.CuArray{Float32,4}(undef, w ÷ 2, h ÷ 2, 64, 1),
        CUDA.CuArray{Float32,4}(undef, w ÷ 4, h ÷ 4, 256, 1),
        CUDA.CuArray{Float32,4}(undef, w ÷ 8, h ÷ 8, 512, 1),
    )
end

mutable struct RoMaRefinerScratchCUDA{T<:Union{Float32,Float16}}
    packed_f32::CUDA.CuArray{Float32,4}
    packed::CUDA.CuArray{T,4}
    cur::CUDA.CuArray{T,4}
    tmp::CUDA.CuArray{T,4}
    cur_f32::CUDA.CuArray{Float32,4}
    delta::CUDA.CuArray{Float32,4}
    flow::CUDA.CuArray{Float32,4}
    cert::CUDA.CuArray{Float32,4}
end

function RoMaRefinerScratchCUDA(
    pool_f32::CUDA.CuVector{Float32},
    pool_a::CUDA.CuVector{T},
    pool_b::CUDA.CuVector{T},
    w::Int,
    h::Int,
    ch::Int,
) where {T<:Union{Float32,Float16}}
    packed_f32 = _roma_pool_view(pool_f32, w, h, ch)
    packed = T === Float32 ? packed_f32 : _roma_pool_view(pool_a, w, h, ch)
    cur = _roma_pool_view(pool_a, w, h, ch)
    cur_f32 = T === Float32 ? cur : _roma_pool_view(pool_f32, w, h, ch)
    return RoMaRefinerScratchCUDA{T}(
        packed_f32,
        packed,
        cur,
        _roma_pool_view(pool_b, w, h, ch),
        cur_f32,
        CUDA.CuArray{Float32,4}(undef, w, h, 3, 1),
        CUDA.CuArray{Float32,4}(undef, w, h, 2, 1),
        CUDA.CuArray{Float32,4}(undef, w, h, 1, 1),
    )
end

mutable struct RoMaCUDAWorkspace{T<:Union{Float32,Float16}} <: NeuralFeatures.AbstractWorkspace
    device::Int
    height_a::Int
    width_a::Int
    height_b::Int
    width_b::Int
    coarse_size::Tuple{Int,Int}
    upsample_size::Tuple{Int,Int}
    upsample::Bool
    batch::Int
    scratch_a::CUDA.CuVector{T}
    scratch_b::CUDA.CuVector{T}
    scratch_f32::CUDA.CuVector{Float32}
    img_a_gpu3::CUDA.CuArray{Float32,4}
    img_a_gpu1::CUDA.CuArray{Float32,4}
    img_b_gpu3::CUDA.CuArray{Float32,4}
    img_b_gpu1::CUDA.CuArray{Float32,4}
    rgb_a_tmp::CUDA.CuArray{Float32,4}
    rgb_b_tmp::CUDA.CuArray{Float32,4}
    in_a_c_f32::CUDA.CuArray{Float32,4}
    in_b_c_f32::CUDA.CuArray{Float32,4}
    in_a_c::CUDA.CuArray{T,4}
    in_b_c::CUDA.CuArray{T,4}
    in_a_u_f32::CUDA.CuArray{Float32,4}
    in_b_u_f32::CUDA.CuArray{Float32,4}
    in_a_u::CUDA.CuArray{T,4}
    in_b_u::CUDA.CuArray{T,4}
    vgg_c::RoMaVGGScratchCUDA{T}
    vgg_u::RoMaVGGScratchCUDA{T}
    pyr_a_c::RoMaPyramidCUDA
    pyr_b_c::RoMaPyramidCUDA
    pyr_a_u::RoMaPyramidCUDA
    pyr_b_u::RoMaPyramidCUDA
    patch_proj::CUDA.CuArray{T,4}
    pos_interp::CUDA.CuArray{T,4}
    dino_tokens::CUDA.CuMatrix{T}
    dino_ln::CUDA.CuMatrix{T}
    dino_q::CUDA.CuMatrix{T}
    dino_k::CUDA.CuMatrix{T}
    dino_v::CUDA.CuMatrix{T}
    dino_attn::CUDA.CuMatrix{T}
    dino_sdpa_scratch::CUDA.CuMatrix{Float32}
    dino_sdpa_scratch_t::CUDA.CuMatrix{T}
    dino_mlp::CUDA.CuMatrix{T}
    dino_raw16::CUDA.CuArray{T,4}
    proj16_t::CUDA.CuArray{T,4}
    f1_p16::CUDA.CuArray{Float32,4}
    f2_p16::CUDA.CuArray{Float32,4}
    gp_kyy::CUDA.CuMatrix{Float32}
    gp_kxy::CUDA.CuMatrix{Float32}
    gp_rhs::CUDA.CuMatrix{Float32}
    gp_norm1::CUDA.CuVector{Float32}
    gp_norm2::CUDA.CuVector{Float32}
    gp_post::CUDA.CuArray{Float32,4}
    dec_tokens_f32::CUDA.CuMatrix{Float32}
    dec_tokens::CUDA.CuMatrix{T}
    dec_ln::CUDA.CuMatrix{T}
    dec_q::CUDA.CuMatrix{T}
    dec_k::CUDA.CuMatrix{T}
    dec_v::CUDA.CuMatrix{T}
    dec_attn::CUDA.CuMatrix{T}
    dec_sdpa_scratch::CUDA.CuMatrix{Float32}
    dec_sdpa_scratch_t::CUDA.CuMatrix{T}
    dec_mlp::CUDA.CuMatrix{T}
    dec_out_f32::CUDA.CuMatrix{Float32}
    dec_logits::CUDA.CuMatrix{Float32}
    ref_c16::RoMaRefinerScratchCUDA{T}
    ref_c8::RoMaRefinerScratchCUDA{T}
    ref_c4::RoMaRefinerScratchCUDA{T}
    ref_c2::RoMaRefinerScratchCUDA{T}
    ref_c1::RoMaRefinerScratchCUDA{T}
    ref_u8::RoMaRefinerScratchCUDA{T}
    ref_u4::RoMaRefinerScratchCUDA{T}
    ref_u2::RoMaRefinerScratchCUDA{T}
    ref_u1::RoMaRefinerScratchCUDA{T}
    cert16_saved::CUDA.CuArray{Float32,4}
    cert16_up::CUDA.CuArray{Float32,4}
    dino_cudnn_attention::Bool
    dec_cudnn_attention::Bool
    const in_use::Threads.Atomic{Bool}
end

function roma_cuda_workspace(
    model::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend,P,<:RoMaCUDAWeights{T}},
    height_a::Int,
    width_a::Int,
    height_b::Int = height_a,
    width_b::Int = width_a,
    batch::Int = 1;
    cudnn_attention::Bool = true,
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    batch == 1 || throw(ArgumentError("RoMa batch > 1 is not yet enabled (got batch=$batch)"))
    (height_a > 0 && width_a > 0 && height_b > 0 && width_b > 0) ||
        throw(ArgumentError("RoMa image dimensions must be positive"))
    spec = model.spec
    return CUDA.device!(model.context.backend.device) do
    hc, wc = spec.coarse_size
    hu, wu = spec.upsample ? spec.upsample_size : spec.coarse_size
    wp, hp = wc ÷ 14, hc ÷ 14
    lp = wp * hp
    ntok = lp + 1

    in_a_c_f32 = CUDA.CuArray{Float32,4}(undef, wc, hc, 3, 1)
    in_b_c_f32 = CUDA.CuArray{Float32,4}(undef, wc, hc, 3, 1)
    in_a_c = T === Float32 ? in_a_c_f32 : CUDA.CuArray{T,4}(undef, wc, hc, 3, 1)
    in_b_c = T === Float32 ? in_b_c_f32 : CUDA.CuArray{T,4}(undef, wc, hc, 3, 1)

    in_a_u_f32 = spec.upsample ? CUDA.CuArray{Float32,4}(undef, wu, hu, 3, 1) : CUDA.CuArray{Float32,4}(undef, 0, 0, 3, 1)
    in_b_u_f32 = spec.upsample ? CUDA.CuArray{Float32,4}(undef, wu, hu, 3, 1) : CUDA.CuArray{Float32,4}(undef, 0, 0, 3, 1)
    in_a_u = spec.upsample ? (T === Float32 ? in_a_u_f32 : CUDA.CuArray{T,4}(undef, wu, hu, 3, 1)) : CUDA.CuArray{T,4}(undef, 0, 0, 3, 1)
    in_b_u = spec.upsample ? (T === Float32 ? in_b_u_f32 : CUDA.CuArray{T,4}(undef, wu, hu, 3, 1)) : CUDA.CuArray{T,4}(undef, 0, 0, 3, 1)

    max_vgg_elems = max(wc * hc, spec.upsample ? wu * hu : 0) * 64
    max_ref_elems = max(
        wp * hp * 1377,
        (wc ÷ 8) * (hc ÷ 8) * 1137,
        (wc ÷ 4) * (hc ÷ 4) * 569,
        (wc ÷ 2) * (hc ÷ 2) * 144,
        wc * hc * 24,
        spec.upsample ? max(
            (wu ÷ 8) * (hu ÷ 8) * 1137,
            (wu ÷ 4) * (hu ÷ 4) * 569,
            (wu ÷ 2) * (hu ÷ 2) * 144,
            wu * hu * 24,
        ) : 0,
    )
    pool_len = max(max_vgg_elems, max_ref_elems)
    scratch_a = CUDA.CuVector{T}(undef, pool_len)
    scratch_b = CUDA.CuVector{T}(undef, pool_len)
    scratch_f32 = T === Float32 ? scratch_a : CUDA.CuVector{Float32}(undef, max_ref_elems)

    vgg_c = RoMaVGGScratchCUDA(scratch_a, scratch_b, wc, hc)
    vgg_u = (spec.upsample && (wu != wc || hu != hc)) ? RoMaVGGScratchCUDA(scratch_a, scratch_b, wu, hu) : vgg_c

    pyr_a_u = spec.upsample ? RoMaPyramidCUDA(wu, hu) : RoMaPyramidCUDA(0, 0)
    pyr_b_u = spec.upsample ? RoMaPyramidCUDA(wu, hu) : RoMaPyramidCUDA(0, 0)

    dino_q = CUDA.CuMatrix{T}(undef, 1024, ntok)
    dino_k = CUDA.CuMatrix{T}(undef, 1024, ntok)
    dino_v = CUDA.CuMatrix{T}(undef, 1024, ntok)
    dino_attn = CUDA.CuMatrix{T}(undef, 1024, ntok)
    dino_cudnn_attention = cudnn_attention &&
        _roma_cudnn_attention_supported(dino_attn, dino_q, dino_k, dino_v; num_heads = 16)
    dino_sdpa_scratch, dino_sdpa_scratch_t = _roma_sdpa_scratch_cuda(T, dino_cudnn_attention ? 0 : ntok)

    dec_q = CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_k = CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_v = CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_attn = CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_cudnn_attention = cudnn_attention &&
        _roma_cudnn_attention_supported(dec_attn, dec_q, dec_k, dec_v; num_heads = 8)
    dec_sdpa_scratch, dec_sdpa_scratch_t = _roma_sdpa_scratch_cuda(T, dec_cudnn_attention ? 0 : lp)

    dec_tokens_f32 = CUDA.CuMatrix{Float32}(undef, 1024, lp)
    dec_tokens = T === Float32 ? dec_tokens_f32 : CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_ln = CUDA.CuMatrix{T}(undef, 1024, lp)
    dec_out_f32 = T === Float32 ? dec_tokens_f32 : CUDA.CuMatrix{Float32}(undef, 1024, lp)

    proj16_t = CUDA.CuArray{T,4}(undef, wp, hp, 512, 1)

    ref_u8 = spec.upsample ? RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wu ÷ 8, hu ÷ 8, 1137) : RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, 0, 0, 0)
    ref_u4 = spec.upsample ? RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wu ÷ 4, hu ÷ 4, 569) : RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, 0, 0, 0)
    ref_u2 = spec.upsample ? RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wu ÷ 2, hu ÷ 2, 144) : RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, 0, 0, 0)
    ref_u1 = spec.upsample ? RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wu, hu, 24) : RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, 0, 0, 0)

    return RoMaCUDAWorkspace{T}(
        model.context.backend.device,
        height_a,
        width_a,
        height_b,
        width_b,
        spec.coarse_size,
        spec.upsample_size,
        spec.upsample,
        batch,
        scratch_a,
        scratch_b,
        scratch_f32,
        CUDA.CuArray{Float32,4}(undef, width_a, height_a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, width_a, height_a, 1, 1),
        CUDA.CuArray{Float32,4}(undef, width_b, height_b, 3, 1),
        CUDA.CuArray{Float32,4}(undef, width_b, height_b, 1, 1),
        CUDA.CuArray{Float32,4}(undef, width_a, height_a, 3, 1),
        CUDA.CuArray{Float32,4}(undef, width_b, height_b, 3, 1),
        in_a_c_f32,
        in_b_c_f32,
        in_a_c,
        in_b_c,
        in_a_u_f32,
        in_b_u_f32,
        in_a_u,
        in_b_u,
        vgg_c,
        vgg_u,
        RoMaPyramidCUDA(wc, hc),
        RoMaPyramidCUDA(wc, hc),
        pyr_a_u,
        pyr_b_u,
        CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
        CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
        CUDA.CuMatrix{T}(undef, 1024, ntok),
        CUDA.CuMatrix{T}(undef, 1024, ntok),
        dino_q,
        dino_k,
        dino_v,
        dino_attn,
        dino_sdpa_scratch,
        dino_sdpa_scratch_t,
        CUDA.CuMatrix{T}(undef, 4096, ntok),
        CUDA.CuArray{T,4}(undef, wp, hp, 1024, 1),
        proj16_t,
        CUDA.CuArray{Float32,4}(undef, wp, hp, 512, 1),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 512, 1),
        CUDA.CuMatrix{Float32}(undef, lp, lp),
        CUDA.CuMatrix{Float32}(undef, lp, lp),
        CUDA.CuMatrix{Float32}(undef, lp, 512),
        CUDA.CuVector{Float32}(undef, lp),
        CUDA.CuVector{Float32}(undef, lp),
        CUDA.CuArray{Float32,4}(undef, wp, hp, 512, 1),
        dec_tokens_f32,
        dec_tokens,
        dec_ln,
        dec_q,
        dec_k,
        dec_v,
        dec_attn,
        dec_sdpa_scratch,
        dec_sdpa_scratch_t,
        CUDA.CuMatrix{T}(undef, 4096, lp),
        dec_out_f32,
        CUDA.CuMatrix{Float32}(undef, 4097, lp),
        RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wp, hp, 1377),
        RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wc ÷ 8, hc ÷ 8, 1137),
        RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wc ÷ 4, hc ÷ 4, 569),
        RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wc ÷ 2, hc ÷ 2, 144),
        RoMaRefinerScratchCUDA(scratch_f32, scratch_a, scratch_b, wc, hc, 24),
        ref_u8,
        ref_u4,
        ref_u2,
        ref_u1,
        CUDA.CuArray{Float32,4}(undef, wp, hp, 1, 1),
        CUDA.CuArray{Float32,4}(undef, wu, hu, 1, 1),
        dino_cudnn_attention,
        dec_cudnn_attention,
        Threads.Atomic{Bool}(false),
    )
    end
end

@inline function _with_roma_cuda_lease(f::F, ws::RoMaCUDAWorkspace) where {F}
    if Threads.atomic_cas!(ws.in_use, false, true)
        throw(ErrorException("RoMaCUDAWorkspace is already leased by another active call."))
    end
    try
        return CUDA.device!(ws.device) do
            f(ws)
        end
    finally
        ws.in_use[] = false
    end
end

function _roma_input_gpu(img3::CUDA.CuArray{Float32,4}, img1::CUDA.CuArray{Float32,4}, img::Array{Float32,4})
    c = size(img, 3)
    if c == 3
        copyto!(img3, img)
        return img3
    elseif c == 1
        copyto!(img1, img)
        return img1
    else
        return CUDA.CuArray(img)
    end
end
_roma_input_gpu(img3::CUDA.CuArray{Float32,4}, ::CUDA.CuArray{Float32,4}, img::CUDA.CuArray{Float32,4}) =
    _cuda_check_device(img, _cuda_device_id(img3), "RoMa input tensor")

function _cuda_roma_imagenet_normalize_kernel!(dst, W::Int, H::Int)
    i = _cuda_operator_index()
    if i <= length(dst)
        _, _, c, _ = _cuda_spatial_index(i, W, H, 3)
        @inbounds begin
            m = c == 1 ? 0.485f0 : (c == 2 ? 0.456f0 : 0.406f0)
            s = c == 1 ? (1.0f0 / 0.229f0) : (c == 2 ? (1.0f0 / 0.224f0) : (1.0f0 / 0.225f0))
            dst[i] = (dst[i] - m) * s
        end
    end
    return nothing
end

function _roma_preprocess_cuda!(
    dst_t::CUDA.CuArray{T,4},
    dst_f32::CUDA.CuArray{Float32,4},
    src_in::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img3_buf::CUDA.CuArray{Float32,4},
    img1_buf::CUDA.CuArray{Float32,4},
    rgb_tmp::CUDA.CuArray{Float32,4},
) where {T<:Union{Float32,Float16}}
    src_gpu = _roma_input_gpu(img3_buf, img1_buf, src_in)
    c = size(src_gpu, 3)
    src_rgb = if c == 3
        src_gpu
    elseif c == 1
        cuda_grayscale_to_rgb!(rgb_tmp, src_gpu)
        rgb_tmp
    else
        throw(DimensionMismatch("RoMa expects 1 or 3 image channels, got $c"))
    end
    cuda_resize_bicubic!(dst_f32, src_rgb)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(length(dst_f32), threads) _cuda_roma_imagenet_normalize_kernel!(
        dst_f32,
        size(dst_f32, 1),
        size(dst_f32, 2),
    )
    cuda_cast!(dst_t, dst_f32)
    return dst_t
end

function _roma_vgg_stage_cuda!(
    raw_out::CUDA.CuArray{T,4},
    raw_alt::CUDA.CuArray{T,4},
    inp::CUDA.CuArray{T,4},
    convs::NTuple{N,XFeatCUDAConvLayer{T}},
    pedantic::Bool,
) where {T<:Union{Float32,Float16},N}
    _run_cuda_conv!(raw_alt, inp, convs[1]; relu = true, pedantic = pedantic)
    _run_cuda_conv!(raw_out, raw_alt, convs[2]; relu = true, pedantic = pedantic)
    if N == 4
        _run_cuda_conv!(raw_alt, raw_out, convs[3]; relu = true, pedantic = pedantic)
        _run_cuda_conv!(raw_out, raw_alt, convs[4]; relu = true, pedantic = pedantic)
    end
    return raw_out
end

function _roma_project_to_f32!(
    dst_f32::CUDA.CuArray{Float32,4},
    tmp_t::CUDA.CuArray{T,4},
    src_t::CUDA.CuArray{T,4},
    layer::XFeatCUDAConvLayer{T},
    pedantic::Bool,
) where {T<:Union{Float32,Float16}}
    if T === Float32
        _run_cuda_conv!(dst_f32, src_t, layer; relu = false, pedantic = pedantic)
    else
        _run_cuda_conv!(tmp_t, src_t, layer; relu = false, pedantic = pedantic)
        cuda_cast!(dst_f32, tmp_t)
    end
    return dst_f32
end

function _roma_vgg19_proj_cuda!(
    pyr::RoMaPyramidCUDA,
    vgg::RoMaVGGScratchCUDA{T},
    img::CUDA.CuArray{T,4},
    weights::RoMaCUDAWeights{T},
) where {T<:Union{Float32,Float16}}
    ped = weights.pedantic
    _roma_vgg_stage_cuda!(vgg.s1_a, vgg.s1_b, img, weights.vgg.stage1, ped)
    _roma_project_to_f32!(pyr.p1, vgg.proj1_t, vgg.s1_a, weights.proj1, ped)
    cuda_maxpool2d!(vgg.s2_in, vgg.s1_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cuda!(vgg.s2_a, vgg.s2_b, vgg.s2_in, weights.vgg.stage2, ped)
    _roma_project_to_f32!(pyr.p2, vgg.proj2_t, vgg.s2_a, weights.proj2, ped)
    cuda_maxpool2d!(vgg.s4_in, vgg.s2_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cuda!(vgg.s4_a, vgg.s4_b, vgg.s4_in, weights.vgg.stage3, ped)
    _roma_project_to_f32!(pyr.p4, vgg.proj4_t, vgg.s4_a, weights.proj4, ped)
    cuda_maxpool2d!(vgg.s8_in, vgg.s4_a; kernel = (2, 2), stride = (2, 2))

    _roma_vgg_stage_cuda!(vgg.s8_a, vgg.s8_b, vgg.s8_in, weights.vgg.stage4, ped)
    _roma_project_to_f32!(pyr.p8, vgg.proj8_t, vgg.s8_a, weights.proj8, ped)
    return pyr
end

function _cuda_roma_dino_pack_tokens_kernel!(tokens, cls_token, pos_cls, patch_proj, pos_patch, wp::Int, dim::Int, ntok::Int)
    i = _cuda_operator_index()
    if i <= dim * ntok
        d = mod(i - 1, dim) + 1
        col = fld(i - 1, dim) + 1
        @inbounds if col == 1
            tokens[d, 1] = eltype(tokens)(Float32(cls_token[d]) + Float32(pos_cls[d]))
        else
            p = col - 2
            y = fld(p, wp) + 1
            x = mod(p, wp) + 1
            tokens[d, col] = eltype(tokens)(Float32(patch_proj[x, y, d, 1]) + Float32(pos_patch[x, y, d, 1]))
        end
    end
    return nothing
end

function _cuda_roma_dino_unpack_tokens_kernel!(raw16, ln_tok, wp::Int, dim::Int, lp::Int)
    i = _cuda_operator_index()
    if i <= dim * lp
        d = mod(i - 1, dim) + 1
        p = fld(i - 1, dim)
        y = fld(p, wp) + 1
        x = mod(p, wp) + 1
        @inbounds raw16[x, y, d, 1] = ln_tok[d, p + 2]
    end
    return nothing
end

function _cuda_roma_dec_concat_kernel!(dec_f32, gp_post, f1_16, wp::Int, lp::Int)
    i = _cuda_operator_index()
    if i <= 1024 * lp
        d = mod(i - 1, 1024) + 1
        p = fld(i - 1, 1024)
        y = fld(p, wp) + 1
        x = mod(p, wp) + 1
        @inbounds dec_f32[d, p + 1] = d <= 512 ? gp_post[x, y, d, 1] : f1_16[x, y, d - 512, 1]
    end
    return nothing
end

function _roma_transformer_block_cuda!(
    tokens::CUDA.CuMatrix{T},
    ln_buf::CUDA.CuMatrix{T},
    q_buf::CUDA.CuMatrix{T},
    k_buf::CUDA.CuMatrix{T},
    v_buf::CUDA.CuMatrix{T},
    attn_buf::CUDA.CuMatrix{T},
    sdpa_scratch::CUDA.CuMatrix{Float32},
    sdpa_scratch_t::CUDA.CuMatrix{T},
    mlp_buf::CUDA.CuMatrix{T},
    blk::RoMaTransformerBlockCUDAWeights{T},
    num_heads::Int,
    scale::Float32,
    eps::Float32,
    pedantic::Bool,
    use_cudnn::Bool = false,
) where {T<:Union{Float32,Float16}}
    cuda_layernorm!(ln_buf, tokens, blk.norm1_w, blk.norm1_b; eps = eps)
    cuda_roma_linear!(q_buf, ln_buf, blk.q_w, blk.q_b; pedantic = pedantic)
    cuda_roma_linear!(k_buf, ln_buf, blk.k_w, blk.k_b; pedantic = pedantic)
    cuda_roma_linear!(v_buf, ln_buf, blk.v_w, blk.v_b; pedantic = pedantic)
    cuda_roma_sdpa!(attn_buf, q_buf, k_buf, v_buf, sdpa_scratch, sdpa_scratch_t; num_heads = num_heads, scale = scale, pedantic = pedantic, use_cudnn = use_cudnn)
    cuda_roma_linear!(ln_buf, attn_buf, blk.proj_w, blk.proj_b; pedantic = pedantic)
    cuda_roma_layerscale_add!(tokens, ln_buf, blk.ls1_gamma)

    cuda_layernorm!(ln_buf, tokens, blk.norm2_w, blk.norm2_b; eps = eps)
    cuda_roma_linear!(mlp_buf, ln_buf, blk.fc1_w, blk.fc1_b; pedantic = pedantic)
    cuda_gelu!(mlp_buf, mlp_buf)
    cuda_roma_linear!(ln_buf, mlp_buf, blk.fc2_w, blk.fc2_b; pedantic = pedantic)
    cuda_roma_layerscale_add!(tokens, ln_buf, blk.ls2_gamma)
    return tokens
end

function _roma_dinov2_proj_cuda!(
    proj16_out::CUDA.CuArray{Float32,4},
    img_c::CUDA.CuArray{T,4},
    ws,
    weights::RoMaCUDAWeights{T},
) where {T<:Union{Float32,Float16}}
    dino = weights.dinov2
    ped = weights.pedantic
    cuda_conv2d!(ws.patch_proj, img_c, dino.patch_weight, dino.patch_bias4; stride = (14, 14), padding = (0, 0), relu = false, pedantic = ped)
    wp, hp, dim, _ = size(ws.patch_proj)
    lp = wp * hp
    ntok = lp + 1
    pos_patch = if wp == 37 && hp == 37
        dino.pos_embed_patch
    else
        cuda_resize_bicubic!(ws.pos_interp, dino.pos_embed_patch; scale_x = (Float64(wp) + 0.1) / 37.0, scale_y = (Float64(hp) + 0.1) / 37.0)
        ws.pos_interp
    end

    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(dim * ntok, threads) _cuda_roma_dino_pack_tokens_kernel!(
        ws.dino_tokens,
        dino.cls_token,
        dino.pos_embed_cls,
        ws.patch_proj,
        pos_patch,
        wp,
        dim,
        ntok,
    )

    for blk in dino.blocks
        _roma_transformer_block_cuda!(
            ws.dino_tokens,
            ws.dino_ln,
            ws.dino_q,
            ws.dino_k,
            ws.dino_v,
            ws.dino_attn,
            ws.dino_sdpa_scratch,
            ws.dino_sdpa_scratch_t,
            ws.dino_mlp,
            blk,
            16,
            0.125f0,
            1.0f-6,
            ped,
            ws.dino_cudnn_attention,
        )
    end
    cuda_layernorm!(ws.dino_ln, ws.dino_tokens, dino.norm_w, dino.norm_b; eps = 1.0f-6)

    CUDA.@cuda threads = threads blocks = cld(dim * lp, threads) _cuda_roma_dino_unpack_tokens_kernel!(
        ws.dino_raw16,
        ws.dino_ln,
        wp,
        dim,
        lp,
    )
    _roma_project_to_f32!(proj16_out, ws.proj16_t, ws.dino_raw16, weights.proj16, ped)
    return proj16_out
end

function _roma_transformer_decoder_cuda!(
    flow16::CUDA.CuArray{Float32,4},
    cert16::CUDA.CuArray{Float32,4},
    ws::RoMaCUDAWorkspace{T},
    weights::RoMaCUDAWeights{T},
) where {T<:Union{Float32,Float16}}
    wp, hp, _, _ = size(ws.gp_post)
    lp = wp * hp
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads = threads blocks = cld(1024 * lp, threads) _cuda_roma_dec_concat_kernel!(
        ws.dec_tokens_f32,
        ws.gp_post,
        ws.f1_p16,
        wp,
        lp,
    )
    cuda_cast!(ws.dec_tokens, ws.dec_tokens_f32)

    scale = inv(sqrt(128.0f0))
    ped = weights.pedantic
    for blk in weights.dec_blocks
        _roma_transformer_block_cuda!(
            ws.dec_tokens,
            ws.dec_ln,
            ws.dec_q,
            ws.dec_k,
            ws.dec_v,
            ws.dec_attn,
            ws.dec_sdpa_scratch,
            ws.dec_sdpa_scratch_t,
            ws.dec_mlp,
            blk,
            8,
            scale,
            1.0f-5,
            ped,
            ws.dec_cudnn_attention,
        )
    end
    cuda_cast!(ws.dec_out_f32, ws.dec_tokens)
    cuda_roma_linear!(ws.dec_logits, ws.dec_out_f32, weights.dec_to_out_w, weights.dec_to_out_b; pedantic = true)
    cuda_roma_cls_to_flow_refine!(flow16, cert16, ws.dec_logits; res = 64)
    return flow16, cert16
end

function _roma_conv_refiner_cuda!(
    ref_sc::RoMaRefinerScratchCUDA{T},
    f1_s::CUDA.CuArray{Float32,4},
    f2_s::CUDA.CuArray{Float32,4},
    refiner::RoMaConvRefinerCUDAWeights{T},
    scale::Int,
    W_full::Int,
    H_full::Int,
    scale_factor::Float32,
    pedantic::Bool,
) where {T<:Union{Float32,Float16}}
    cuda_roma_conv_refiner_pack!(
        ref_sc.packed_f32,
        f1_s,
        f2_s,
        ref_sc.flow,
        refiner.disp_w,
        refiner.disp_b,
        scale_factor;
        local_corr_radius = refiner.local_corr_radius,
    )
    cuda_cast!(ref_sc.packed, ref_sc.packed_f32)

    b1 = refiner.block1
    cuda_depthwise_conv2d!(ref_sc.tmp, ref_sc.packed, b1.dw_conv.weight, b1.dw_conv.bias4; stride = b1.dw_conv.stride, padding = b1.dw_conv.padding, relu = true, pedantic = pedantic)
    _run_cuda_conv!(ref_sc.cur, ref_sc.tmp, b1.pw_conv; relu = false, pedantic = pedantic)

    for hb in refiner.hidden_blocks
        cuda_depthwise_conv2d!(ref_sc.tmp, ref_sc.cur, hb.dw_conv.weight, hb.dw_conv.bias4; stride = hb.dw_conv.stride, padding = hb.dw_conv.padding, relu = true, pedantic = pedantic)
        _run_cuda_conv!(ref_sc.cur, ref_sc.tmp, hb.pw_conv; relu = false, pedantic = pedantic)
    end

    cuda_cast!(ref_sc.cur_f32, ref_sc.cur)
    _run_cuda_conv!(ref_sc.delta, ref_sc.cur_f32, refiner.out_conv; relu = false, pedantic = true)
    cuda_roma_update_flow_cert!(ref_sc.flow, ref_sc.cert, ref_sc.delta, scale, W_full, H_full)
    return ref_sc
end

@inline function _roma_step_refiner_cuda!(
    sc_cur::RoMaRefinerScratchCUDA{T},
    sc_next::Union{Nothing,RoMaRefinerScratchCUDA{T}},
    f1_s::CUDA.CuArray{Float32,4},
    f2_s::CUDA.CuArray{Float32,4},
    refiner::RoMaConvRefinerCUDAWeights{T},
    scale::Int,
    W_full::Int,
    H_full::Int,
    scale_factor::Float32,
    pedantic::Bool,
) where {T<:Union{Float32,Float16}}
    _roma_conv_refiner_cuda!(sc_cur, f1_s, f2_s, refiner, scale, W_full, H_full, scale_factor, pedantic)
    if sc_next !== nothing
        cuda_resize_bilinear!(sc_next.flow, sc_cur.flow; align_corners = false)
        cuda_resize_bilinear!(sc_next.cert, sc_cur.cert; align_corners = false)
    end
    return nothing
end

function _roma_match_images_cuda(
    ws::RoMaCUDAWorkspace{T},
    weights::RoMaCUDAWeights{T},
    spec::NeuralFeatures.RoMa,
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    (ba == 1 && bb == 1) || throw(ArgumentError("RoMa match_images expects batch size 1"))
    (wa == ws.width_a && ha == ws.height_a) || throw(
        DimensionMismatch("Workspace sized for image A ($(ws.height_a), $(ws.width_a)), got ($ha, $wa)"),
    )
    (wb == ws.width_b && hb == ws.height_b) || throw(
        DimensionMismatch("Workspace sized for image B ($(ws.height_b), $(ws.width_b)), got ($hb, $wb)"),
    )
    (ws.coarse_size == spec.coarse_size && ws.upsample_size == spec.upsample_size && ws.upsample == spec.upsample) ||
        throw(ArgumentError("Workspace RoMa resolution config does not match model spec"))

    _roma_preprocess_cuda!(ws.in_a_c, ws.in_a_c_f32, img_a, ws.img_a_gpu3, ws.img_a_gpu1, ws.rgb_a_tmp)
    _roma_preprocess_cuda!(ws.in_b_c, ws.in_b_c_f32, img_b, ws.img_b_gpu3, ws.img_b_gpu1, ws.rgb_b_tmp)

    _roma_vgg19_proj_cuda!(ws.pyr_a_c, ws.vgg_c, ws.in_a_c, weights)
    _roma_vgg19_proj_cuda!(ws.pyr_b_c, ws.vgg_c, ws.in_b_c, weights)
    _roma_dinov2_proj_cuda!(ws.f1_p16, ws.in_a_c, ws, weights)
    _roma_dinov2_proj_cuda!(ws.f2_p16, ws.in_b_c, ws, weights)
    if ws.upsample
        _roma_preprocess_cuda!(ws.in_a_u, ws.in_a_u_f32, img_a, ws.img_a_gpu3, ws.img_a_gpu1, ws.rgb_a_tmp)
        _roma_preprocess_cuda!(ws.in_b_u, ws.in_b_u_f32, img_b, ws.img_b_gpu3, ws.img_b_gpu1, ws.rgb_b_tmp)
        _roma_vgg19_proj_cuda!(ws.pyr_a_u, ws.vgg_u, ws.in_a_u, weights)
        _roma_vgg19_proj_cuda!(ws.pyr_b_u, ws.vgg_u, ws.in_b_u, weights)
    end
    return _roma_match_features_cuda(ws, weights)
end

function _roma_match_features_cuda(ws::RoMaCUDAWorkspace, weights::RoMaCUDAWeights)
    ha, wa, hb, wb = ws.height_a, ws.width_a, ws.height_b, ws.width_b
    hc, wc = ws.coarse_size
    hu, wu = ws.upsample ? ws.upsample_size : ws.coarse_size
    ped = weights.pedantic

    cuda_roma_gp_posterior!(
        ws.gp_post,
        ws.f1_p16,
        ws.f2_p16,
        weights.gp_pos_w,
        weights.gp_pos_b,
        ws.gp_kyy,
        ws.gp_kxy,
        ws.gp_rhs,
        ws.gp_norm1,
        ws.gp_norm2,
    )
    _roma_transformer_decoder_cuda!(ws.ref_c16.flow, ws.ref_c16.cert, ws, weights)

    scale_c = sqrt(Float32(hc * wc) / Float32(560 * 560))
    _roma_conv_refiner_cuda!(ws.ref_c16, ws.f1_p16, ws.f2_p16, weights.refiner16, 16, wc, hc, scale_c, ped)
    copyto!(ws.cert16_saved, ws.ref_c16.cert)
    cuda_resize_bilinear!(ws.ref_c8.flow, ws.ref_c16.flow; align_corners = false)
    cuda_resize_bilinear!(ws.ref_c8.cert, ws.ref_c16.cert; align_corners = false)

    _roma_step_refiner_cuda!(ws.ref_c8, ws.ref_c4, ws.pyr_a_c.p8, ws.pyr_b_c.p8, weights.refiner8, 8, wc, hc, scale_c, ped)
    _roma_step_refiner_cuda!(ws.ref_c4, ws.ref_c2, ws.pyr_a_c.p4, ws.pyr_b_c.p4, weights.refiner4, 4, wc, hc, scale_c, ped)
    _roma_step_refiner_cuda!(ws.ref_c2, ws.ref_c1, ws.pyr_a_c.p2, ws.pyr_b_c.p2, weights.refiner2, 2, wc, hc, scale_c, ped)
    _roma_step_refiner_cuda!(ws.ref_c1, nothing, ws.pyr_a_c.p1, ws.pyr_b_c.p1, weights.refiner1, 1, wc, hc, scale_c, ped)

    if ws.upsample
        cuda_resize_bilinear!(ws.ref_u8.flow, ws.ref_c1.flow; align_corners = false)
        cuda_resize_bilinear!(ws.ref_u8.cert, ws.ref_c1.cert; align_corners = false)

        scale_u = sqrt(Float32(hu * wu) / Float32(560 * 560))
        _roma_step_refiner_cuda!(ws.ref_u8, ws.ref_u4, ws.pyr_a_u.p8, ws.pyr_b_u.p8, weights.refiner8, 8, wu, hu, scale_u, ped)
        _roma_step_refiner_cuda!(ws.ref_u4, ws.ref_u2, ws.pyr_a_u.p4, ws.pyr_b_u.p4, weights.refiner4, 4, wu, hu, scale_u, ped)
        _roma_step_refiner_cuda!(ws.ref_u2, ws.ref_u1, ws.pyr_a_u.p2, ws.pyr_b_u.p2, weights.refiner2, 2, wu, hu, scale_u, ped)
        _roma_step_refiner_cuda!(ws.ref_u1, nothing, ws.pyr_a_u.p1, ws.pyr_b_u.p1, weights.refiner1, 1, wu, hu, scale_u, ped)
    end

    cuda_resize_bilinear!(ws.cert16_up, ws.cert16_saved; align_corners = false)
    final_ref = ws.upsample ? ws.ref_u1 : ws.ref_c1
    w_out, h_out = size(final_ref.flow, 1), size(final_ref.flow, 2)
    warp_out = CUDA.CuArray{Float32,3}(undef, 2, w_out, h_out)
    conf_out = CUDA.CuMatrix{Float32}(undef, w_out, h_out)
    cuda_roma_finalize_dense_warp!(warp_out, conf_out, final_ref.flow, final_ref.cert, ws.cert16_up, wb, hb; attenuate_cert = true)
    return NeuralFeatures.DenseWarp(warp_out, conf_out, (ha, wa), (hb, wb))
end

function match_images_roma_cuda(
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend,P,<:RoMaCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    wa, ha, _, ba = size(img_a)
    wb, hb, _, bb = size(img_b)
    ws = roma_cuda_workspace(matcher, ha, wa, hb, wb, max(ba, bb))
    return _with_roma_cuda_lease(ws) do leased
        _roma_match_images_cuda(leased, matcher.weights, matcher.spec, img_a, img_b)
    end
end

function match_images_roma_cuda!(
    ws::RoMaCUDAWorkspace{T},
    matcher::NeuralFeatures.PreparedModel{NeuralFeatures.RoMa,NeuralFeatures.CUDABackend,P,<:RoMaCUDAWeights{T}},
    img_a::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
    img_b::Union{Array{Float32,4},CUDA.CuArray{Float32,4}},
) where {P<:NeuralFeatures.AbstractPrecision,T<:Union{Float32,Float16}}
    return _with_roma_cuda_lease(ws) do leased
        _roma_match_images_cuda(leased, matcher.weights, matcher.spec, img_a, img_b)
    end
end
