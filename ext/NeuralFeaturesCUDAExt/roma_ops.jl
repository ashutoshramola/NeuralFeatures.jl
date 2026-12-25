function _cuda_roma_bicubic_kernel!(out, x, scale_x, scale_y)
    i = _cuda_operator_index()
    if i <= length(out)
        W, H, C, _ = size(out)
        ox, oy, c, b = _cuda_spatial_index(i, W, H, C)
        ix, wx = NeuralFeatures._roma_bicubic_axis(ox, size(x, 1), W, scale_x)
        iy, wy = NeuralFeatures._roma_bicubic_axis(oy, size(x, 2), H, scale_y)
        @inbounds out[i] = NeuralFeatures._roma_bicubic_sample(x, ix, wx, iy, wy, c, b)
    end
    return nothing
end

function cuda_resize_bicubic!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4};
                               scale_x::Union{Nothing,Float64}=nothing,
                               scale_y::Union{Nothing,Float64}=nothing) where {T<:Union{Float32,Float16}}
    NeuralFeatures._roma_resize_dims(out, x, scale_x, scale_y)
    if scale_x === nothing && scale_y === nothing && size(x) == size(out)
        return copyto!(out, x)
    end
    out === x && throw(ArgumentError("bicubic resize with explicit scaling requires separate output"))
    isempty(out) && return out
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(out), _CUDA_OPERATOR_THREADS) _cuda_roma_bicubic_kernel!(
        out, x, scale_x, scale_y)
    return out
end

function cuda_depthwise_conv2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4}, w::CUDA.CuArray{T,4},
                                 b4::Union{Nothing,CUDA.CuArray{T,4}}; stride::Tuple{Int,Int}=(1, 1),
                                 padding::Tuple{Int,Int}=(2, 2), dilation::Tuple{Int,Int}=(1, 1),
                                 relu::Bool=false, pedantic::Bool=true) where {T<:Union{Float32,Float16}}
    C = NeuralFeatures._roma_depthwise_dims(out, x, w, stride, padding, dilation)
    (b4 === nothing || size(b4) == (1, 1, C, 1)) || throw(DimensionMismatch("incorrect depthwise bias shape"))
    isempty(out) && return out
    cuDNN.convolution!(out, x, w; stride, padding, dilation, groups=C, mode=:cross_correlation,
                       bias=b4, activation=(relu ? :relu : nothing), compute_type=Float32,
                       math_mode=(pedantic ? CUDA.PEDANTIC_MATH : CUDA.DEFAULT_MATH))
    return out
end

# FP16 projections use FP32 accumulation. Attention also uses this entry point
# with FP16 operands and an FP32 destination for the Q/K product.
function _cuda_roma_gemm!(handle, alpha, beta, out, a, b, trans_a::Bool, trans_b::Bool)
    blas = CUDA.CUBLAS
    m, n = size(out)
    k = size(b, trans_b ? 2 : 1)
    ta = trans_a ? blas.CUBLAS_OP_T : blas.CUBLAS_OP_N
    tb = trans_b ? blas.CUBLAS_OP_T : blas.CUBLAS_OP_N
    dtype_a = convert(blas.cudaDataType, eltype(a))
    dtype_b = convert(blas.cudaDataType, eltype(b))
    dtype_out = convert(blas.cudaDataType, eltype(out))
    algo = eltype(a) === Float16 && eltype(b) === Float16 ?
           blas.CUBLAS_GEMM_DEFAULT_TENSOR_OP : blas.CUBLAS_GEMM_DEFAULT
    GC.@preserve a b out alpha beta begin
        ap = Base.unsafe_convert(CUDA.CuPtr{Cvoid}, alpha)
        bp = Base.unsafe_convert(CUDA.CuPtr{Cvoid}, beta)
        blas.cublasGemmEx(handle, ta, tb, m, n, k, ap, pointer(a), dtype_a, stride(a, 2),
                          pointer(b), dtype_b, stride(b, 2), bp, pointer(out), dtype_out,
                          stride(out, 2), blas.CUBLAS_COMPUTE_32F, algo)
    end
    return out
end

function cuda_roma_linear!(out::CUDA.CuMatrix{T}, x::CUDA.CuMatrix{T}, w::CUDA.CuMatrix{T},
                            b::Union{Nothing,CUDA.CuVector{T}}; pedantic::Bool=true) where {T<:Union{Float32,Float16}}
    Dout, Din = size(w)
    size(x, 1) == Din && size(out) == (Dout, size(x, 2)) || throw(DimensionMismatch("incorrect RoMa linear shapes"))
    (b === nothing || length(b) == Dout) || throw(DimensionMismatch("incorrect RoMa linear bias length"))
    isempty(out) && return out
    if Din == 0
        fill!(out, zero(T))
    else
        _cuda_with_blas_math(pedantic) do
            _cuda_with_gemm_scalars(Float32) do handle, alpha, beta
                _cuda_roma_gemm!(handle, alpha, beta, out, w, x, false, false)
            end
        end
    end
    if b !== nothing
        CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(out), _CUDA_OPERATOR_THREADS) _cuda_linear_epilogue!(out, b, false)
    end
    return out
end

function _cuda_roma_cast_scores!(dest, src)
    i = _cuda_operator_index()
    if i <= length(dest)
        @inbounds dest[i] = src[i]
    end
    return nothing
end

function _check_roma_sdpa_shapes(out, q, k, v, num_heads::Int)
    d, nq = size(q)
    nk = size(k, 2)
    num_heads > 0 && d > 0 && d % num_heads == 0 || throw(ArgumentError("invalid attention head count"))
    size(out) == (d, nq) && size(k) == size(v) == (d, nk) || throw(DimensionMismatch("invalid attention shapes"))
    return d ÷ num_heads, nq, nk
end

function _roma_cudnn_attention_supported(out::CUDA.CuMatrix{T}, q::CUDA.CuMatrix{T},
                                         k::CUDA.CuMatrix{T}, v::CUDA.CuMatrix{T};
                                         num_heads::Int) where {T<:Union{Float32,Float16}}
    T === Float16 || return false
    hd, nq, nk = _check_roma_sdpa_shapes(out, q, k, v, num_heads)
    (nq == 0 || nk == 0) && return false
    # Explicit DEFAULT_MATH: cuDNN treats Scale::Float32 as FP32 I/O, so PEDANTIC_MATH rejects Tensor Core plans.
    return cuDNN.attention_supported(
        reshape(out, hd, num_heads, nq, 1),
        reshape(q, hd, num_heads, nq, 1),
        reshape(k, hd, num_heads, nk, 1),
        reshape(v, hd, num_heads, nk, 1);
        deterministic=false,
        math_mode=CUDA.DEFAULT_MATH,
    )
end

# Scores and probabilities of the tiled attention for `tokens` keys: none where cuDNN does the work.
function _roma_sdpa_scratch_cuda(::Type{T}, tokens::Int) where {T<:Union{Float32,Float16}}
    scores = CUDA.CuMatrix{Float32}(undef, tokens, min(tokens, 64))
    return scores, T === Float32 ? scores : CUDA.CuMatrix{T}(undef, tokens, min(tokens, 64))
end

function _cuda_roma_cudnn_sdpa!(out::CUDA.CuMatrix{Float16}, q::CUDA.CuMatrix{Float16},
                                k::CUDA.CuMatrix{Float16}, v::CUDA.CuMatrix{Float16}; num_heads::Int, scale::Float32)
    hd, nq, nk = _check_roma_sdpa_shapes(out, q, k, v, num_heads)
    nq == 0 && return out
    nk == 0 && return fill!(out, zero(Float16))
    cuDNN.attention!(
        reshape(out, hd, num_heads, nq, 1),
        reshape(q, hd, num_heads, nq, 1),
        reshape(k, hd, num_heads, nk, 1),
        reshape(v, hd, num_heads, nk, 1);
        scale,
        deterministic=false,
        math_mode=CUDA.DEFAULT_MATH,
    )
    return out
end

function cuda_roma_sdpa!(out::CUDA.CuMatrix{T}, q::CUDA.CuMatrix{T}, k::CUDA.CuMatrix{T}, v::CUDA.CuMatrix{T},
                          scores_scratch::CUDA.CuMatrix{Float32}, scores_t_scratch::CUDA.CuMatrix{T};
                          num_heads::Int, scale::Float32, pedantic::Bool=true, use_cudnn::Bool=false) where {T<:Union{Float32,Float16}}
    use_cudnn && T === Float16 && return _cuda_roma_cudnn_sdpa!(out, q, k, v; num_heads, scale)
    hd, nq, nk = NeuralFeatures._check_sdpa(out, q, k, v, scores_scratch, num_heads)
    nq == 0 && return out
    nk == 0 && return fill!(out, zero(T))
    # With Float32 values the softmax output can go straight into the second GEMM.
    if T === Float16
        size(scores_t_scratch, 1) >= nk && size(scores_t_scratch, 2) > 0 ||
            throw(DimensionMismatch("RoMa attention probability scratch capacity exceeded"))
    end
    tile = T === Float32 ? size(scores_scratch, 2) : min(size(scores_scratch, 2), size(scores_t_scratch, 2))
    _cuda_with_blas_math(pedantic) do
        _cuda_with_gemm_scalars(Float32) do handle, alpha, beta
            for h in 1:num_heads
                rows = ((h - 1) * hd + 1):(h * hd)
                kh, vh = view(k, rows, :), view(v, rows, :)
                for lo in 1:tile:nq
                    hi = min(lo + tile - 1, nq)
                    ncols = hi - lo + 1
                    scores = view(scores_scratch, 1:nk, 1:ncols)
                    _cuda_roma_gemm!(handle, alpha, beta, scores, kh, view(q, rows, lo:hi), true, false)
                    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=ncols _cuda_lg_softmax_kernel!(scores, scale)
                    probs = if T === Float32
                        scores
                    else
                        p = view(scores_t_scratch, 1:nk, 1:ncols)
                        CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(p), _CUDA_OPERATOR_THREADS) _cuda_roma_cast_scores!(p, scores)
                        p
                    end
                    _cuda_roma_gemm!(handle, alpha, beta, view(out, rows, lo:hi), vh, probs, false, false)
                end
            end
        end
    end
    return out
end

function _cuda_roma_layerscale_kernel!(x, residual, gamma)
    i = _cuda_operator_index()
    if i <= length(x)
        @inbounds begin
            delta = Float32(residual[i])
            if gamma !== nothing
                delta *= Float32(gamma[mod(i - 1, size(x, 1)) + 1])
            end
            x[i] = Float32(x[i]) + delta
        end
    end
    return nothing
end

function cuda_roma_layerscale_add!(x::CUDA.CuMatrix{T}, residual::CUDA.CuMatrix{T},
                                   gamma::Union{Nothing,CUDA.CuVector{T}}) where {T<:Union{Float32,Float16}}
    size(x) == size(residual) || throw(DimensionMismatch("RoMa residual shape differs from destination"))
    (gamma === nothing || length(gamma) == size(x, 1)) || throw(DimensionMismatch("incorrect RoMa layer scale length"))
    isempty(x) && return x
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(x), _CUDA_OPERATOR_THREADS) _cuda_roma_layerscale_kernel!(x, residual, gamma)
    return x
end

function _cuda_roma_gp_norm_kernel!(norm, f)
    i = _cuda_operator_index()
    if i <= size(f, 1)
        @inbounds norm[i] = NeuralFeatures._roma_gp_norm(f, i)
    end
    return nothing
end

function _cuda_roma_gp_basis_kernel!(rhs, w, b, W::Int, H::Int)
    i = _cuda_operator_index()
    if i <= length(rhs)
        d, j = divrem(i - 1, size(rhs, 1))
        @inbounds rhs[j + 1, d + 1] = NeuralFeatures._roma_gp_basis(w, b, d + 1, j + 1, W, H)
    end
    return nothing
end

function _cuda_roma_gp_kernelize!(mat, norm_a, norm_b, temp::Float32, noise::Float32, eps::Float32)
    i = _cuda_operator_index()
    if i <= length(mat)
        j, row = divrem(i - 1, size(mat, 1))
        @inbounds mat[row + 1, j + 1] = NeuralFeatures._roma_gp_kernel(
            mat[row + 1, j + 1], norm_a[row + 1], norm_b[j + 1], temp, eps) + (row == j ? noise : 0.0f0)
    end
    return nothing
end

function cuda_roma_gp_posterior!(out::CUDA.CuArray{Float32,4}, f1::CUDA.CuArray{Float32,4},
                                 f2::CUDA.CuArray{Float32,4}, pos_w::CUDA.CuMatrix{Float32},
                                 pos_b::CUDA.CuVector{Float32}, kyy_buf::CUDA.CuMatrix{Float32},
                                 kxy_buf::CUDA.CuMatrix{Float32}, rhs_buf::CUDA.CuMatrix{Float32},
                                 norm1_buf::CUDA.CuVector{Float32}, norm2_buf::CUDA.CuVector{Float32};
                                 T_temp::Float32=0.2f0, sigma_noise::Float32=0.1f0, eps::Float32=1.0f-6)
    L1, L2, C, D = NeuralFeatures._roma_gp_dims(out, f1, f2, pos_w, pos_b, kyy_buf, kxy_buf, rhs_buf,
                                              norm1_buf, norm2_buf, T_temp, sigma_noise, eps)
    a, b = reshape(f1, L1, C), reshape(f2, L2, C)
    # Keep the same strided view type for exact-size and oversized buffers.
    # CUDA.view may choose a CuArray or a SubArray based on runtime extents.
    kyy = Base.SubArray(kyy_buf, (1:L2, 1:L2))
    kxy = Base.SubArray(kxy_buf, (1:L1, 1:L2))
    rhs = Base.SubArray(rhs_buf, (1:L2, 1:D))
    W, H = size(f2, 1), size(f2, 2)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L1, _CUDA_OPERATOR_THREADS) _cuda_roma_gp_norm_kernel!(norm1_buf, a)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L2, _CUDA_OPERATOR_THREADS) _cuda_roma_gp_norm_kernel!(norm2_buf, b)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(rhs), _CUDA_OPERATOR_THREADS) _cuda_roma_gp_basis_kernel!(rhs, pos_w, pos_b, W, H)
    _cuda_with_blas_math(true) do
        _cuda_with_gemm_scalars(Float32) do handle, alpha, beta
            _cuda_roma_gemm!(handle, alpha, beta, kyy, b, b, false, true)
            _cuda_roma_gemm!(handle, alpha, beta, kxy, a, b, false, true)
            CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(kyy), _CUDA_OPERATOR_THREADS) _cuda_roma_gp_kernelize!(
                kyy, norm2_buf, norm2_buf, T_temp, sigma_noise, eps)
            CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(kxy), _CUDA_OPERATOR_THREADS) _cuda_roma_gp_kernelize!(
                kxy, norm1_buf, norm2_buf, T_temp, 0.0f0, eps)
            _, info = CUDA.CUSOLVER.potrf!('L', kyy)
            info == 0 || throw(LinearAlgebra.PosDefException(Int(info)))
            CUDA.CUSOLVER.potrs!('L', kyy, rhs)
            _cuda_roma_gemm!(handle, alpha, beta, reshape(out, L1, D), kxy, rhs, false, false)
        end
    end
    return out
end

function _cuda_roma_cls_kernel!(flow, cert, logits, res::Int, classes::Int)
    i, t = Int(CUDA.blockIdx().x), Int(CUDA.threadIdx().x)
    work = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    indices = CUDA.CuStaticSharedArray(Int, _CUDA_OPERATOR_THREADS)
    high = -Inf32
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:classes
        high = max(high, logits[j, i])
    end
    high = _cuda_loftr_reduce!(work, t, high, max)
    total = 0.0f0
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:classes
        total += exp(logits[j, i] - high)
    end
    total = _cuda_loftr_reduce!(work, t, total, +)
    best, max_prob = typemax(Int), inv(total)
    @inbounds for j in t:_CUDA_OPERATOR_THREADS:classes
        if exp(logits[j, i] - high) / total == max_prob
            best = j - 1
            break
        end
    end
    mode = _cuda_tiny_roma_first!(indices, best, t)
    if t == 1
        x, y = NeuralFeatures._roma_cls_neighbors(logits, i, mode == typemax(Int) ? 0 : mode, res, classes, high, total)
        @inbounds begin
            flow[i], flow[i + length(cert)] = x, y
            cert[i] = logits[classes + 1, i]
        end
    end
    return nothing
end

function cuda_roma_cls_to_flow_refine!(flow::CUDA.CuArray{Float32,4}, cert::CUDA.CuArray{Float32,4},
                                       logits::CUDA.CuMatrix{Float32}; res::Int=64)
    classes, L = NeuralFeatures._roma_cls_dims(flow, cert, logits, res)
    L == 0 && return flow
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=L _cuda_roma_cls_kernel!(flow, cert, logits, res, classes)
    return flow
end

function _cuda_roma_corr_kernel!(out, f1, f2, warp, K::Int, width::Int, radius::Int, offset::Int, norm::Float32)
    i = _cuda_operator_index()
    W, H = size(f1, 1), size(f1, 2)
    if i <= W * H * K
        k, pixel = divrem(i - 1, W * H)
        y, x = divrem(pixel, W)
        @inbounds out[x + 1, y + 1, offset + k + 1, 1] = NeuralFeatures._roma_local_dot(
            f1, f2, warp, x + 1, y + 1, k + 1, width, radius, norm)
    end
    return nothing
end

function cuda_roma_local_correlation!(out::CUDA.AnyCuArray{Float32,4}, f1::CUDA.CuArray{Float32,4},
                                      f2::CUDA.CuArray{Float32,4}, warp::CUDA.CuArray{Float32,4}, radius::Int)
    _, _, C, width = NeuralFeatures._roma_corr_geometry(out, f1, f2, warp, radius)
    norm = sqrt(Float32(C))
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(length(out), _CUDA_OPERATOR_THREADS) _cuda_roma_corr_kernel!(
        out, f1, f2, warp, width^2, width, radius, 0, norm)
    return out
end

function _cuda_roma_pack_kernel!(out, f1, f2, warp, w, b, factor::Float32)
    i = _cuda_operator_index()
    W, H = size(f1, 1), size(f1, 2)
    if i <= W * H
        y, x = divrem(i - 1, W)
        NeuralFeatures._roma_pack_pixel!(out, f1, f2, warp, w, b, x + 1, y + 1, factor)
    end
    return nothing
end

function cuda_roma_conv_refiner_pack!(packed::CUDA.CuArray{Float32,4}, f1::CUDA.CuArray{Float32,4},
                                      f2::CUDA.CuArray{Float32,4}, warp::CUDA.CuArray{Float32,4},
                                      disp_w::CUDA.CuMatrix{Float32}, disp_b::CUDA.CuVector{Float32},
                                      scale_factor::Float32; local_corr_radius::Int=0)
    W, H, C, K, width, factor = NeuralFeatures._roma_pack_geometry(packed, f1, f2, warp, disp_w, disp_b,
                                                                 scale_factor, local_corr_radius)
    L = W * H
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L, _CUDA_OPERATOR_THREADS) _cuda_roma_pack_kernel!(
        packed, f1, f2, warp, disp_w, disp_b, factor)
    if K != 0
        norm = sqrt(Float32(C))
        offset = 2C + length(disp_b)
        CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L * K, _CUDA_OPERATOR_THREADS) _cuda_roma_corr_kernel!(
            packed, f1, f2, warp, K, width, local_corr_radius, offset, norm)
    end
    return packed
end

function _cuda_roma_update_kernel!(flow, cert, delta, L::Int, scale::Float32, dw::Float32, dh::Float32)
    i = _cuda_operator_index()
    if i <= L
        @inbounds begin
            flow[i] = NeuralFeatures._roma_update_coord(flow[i], delta[i], scale, dw)
            flow[i + L] = NeuralFeatures._roma_update_coord(flow[i + L], delta[i + L], scale, dh)
            cert[i] += delta[i + 2L]
        end
    end
    return nothing
end

function cuda_roma_update_flow_cert!(flow::CUDA.CuArray{Float32,4}, cert::CUDA.CuArray{Float32,4},
                                     delta::CUDA.CuArray{Float32,4}, scale::Int, W_full::Int, H_full::Int)
    L = NeuralFeatures._roma_update_dims(flow, cert, delta, W_full, H_full)
    L == 0 && return flow
    s, dw, dh = Float32(scale), 4.0f0 * Float32(W_full), 4.0f0 * Float32(H_full)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L, _CUDA_OPERATOR_THREADS) _cuda_roma_update_kernel!(
        flow, cert, delta, L, s, dw, dh)
    return flow
end

function _cuda_roma_finalize_kernel!(warp, conf, flow, cert, low, L::Int, W::Float32, H::Float32, attenuate::Bool)
    i = _cuda_operator_index()
    if i <= L
        @inbounds begin
            fx, fy = flow[i], flow[i + L]
            logit = attenuate ? cert[i] - 0.5f0 * min(low[i], 0.0f0) : cert[i]
            conf[i] = NeuralFeatures._roma_final_conf(fx, fy, logit)
            warp[2i - 1] = _cuda_tiny_roma_pixel(clamp(fx, -1.0f0, 1.0f0), W)
            warp[2i] = _cuda_tiny_roma_pixel(clamp(fy, -1.0f0, 1.0f0), H)
        end
    end
    return nothing
end

function cuda_roma_finalize_dense_warp!(warp::CUDA.CuArray{Float32,3}, conf::CUDA.CuMatrix{Float32},
                                        flow::CUDA.CuArray{Float32,4}, cert::CUDA.CuArray{Float32,4},
                                        low_res_cert_up::CUDA.CuArray{Float32,4}, w_b::Int, h_b::Int;
                                        attenuate_cert::Bool=true)
    L = NeuralFeatures._roma_finalize_dims(warp, conf, flow, cert, low_res_cert_up, w_b, h_b, attenuate_cert)
    L == 0 && return warp
    W, H = Float32(w_b), Float32(h_b)
    CUDA.@cuda threads=_CUDA_OPERATOR_THREADS blocks=cld(L, _CUDA_OPERATOR_THREADS) _cuda_roma_finalize_kernel!(
        warp, conf, flow, cert, low_res_cert_up, L, W, H, attenuate_cert)
    return warp
end
