function _roma_resize_dims(out, x, scale_x::Union{Nothing,Float64}, scale_y::Union{Nothing,Float64})
    Win, Hin, C, B = size(x)
    W, H, Cout, Bout = size(out)
    (C, B) == (Cout, Bout) || throw(DimensionMismatch("bicubic resize must preserve channels and batch"))
    min(Win, Hin, W, H) > 0 || throw(ArgumentError("bicubic resize requires positive spatial sizes"))
    for (scale, extent) in ((scale_x, W), (scale_y, H))
        if scale !== nothing
            isfinite(scale) && scale > 0 && (extent - 0.5) / scale < Float64(typemax(Int)) ||
                throw(ArgumentError("bicubic scale must be positive and yield representable source indices"))
        end
    end
    return nothing
end

@inline function _roma_bicubic_axis(o::Int, n::Int, nout::Int, scale::Union{Nothing,Float64})
    src = scale === nothing ? (o + 0.5) * (n / nout) - 0.5 : (o + 0.5) / scale - 0.5
    base = unsafe_trunc(Int, floor(src))
    t = Float32(src - base)
    taps = ntuple(k -> clamp(base + k - 2, 0, n - 1) + 1, Val(4))
    weights = ntuple(k -> _cubic_weight(t - Float32(k - 2)), Val(4))
    return taps, weights
end

@inline function _roma_bicubic_sample(x, ix, wx, iy, wy, c::Int, b::Int)
    value = 0.0f0
    @inbounds for j in 1:4
        row = 0.0f0
        for i in 1:4
            row += Float32(x[ix[i], iy[j], c, b]) * wx[i]
        end
        value += row * wy[j]
    end
    return value
end

function _roma_bicubic_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                              scale_x::Union{Nothing,Float64}, scale_y::Union{Nothing,Float64})
    W, H, C, _ = size(out)
    Win, Hin = size(x, 1), size(x, 2)
    @inbounds for row in lo:hi
        plane, y = divrem(row - 1, H)
        b, c = divrem(plane, C)
        iy, wy = _roma_bicubic_axis(y, Hin, H, scale_y)
        for ox in 1:W
            ix, wx = _roma_bicubic_axis(ox - 1, Win, W, scale_x)
            out[ox, y + 1, c + 1, b + 1] = _roma_bicubic_sample(x, ix, wx, iy, wy, c + 1, b + 1)
        end
    end
    return nothing
end

const _ROMA_BICUBIC_ROWS = _CPUStaticRows(_roma_bicubic_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE),
     Ref{Union{Nothing,Float64}}(nothing), Ref{Union{Nothing,Float64}}(nothing)))

function resize_bicubic!(out::Array{Float32,4}, x::Array{Float32,4};
                          scale_x::Union{Nothing,Float64}=nothing, scale_y::Union{Nothing,Float64}=nothing)
    _roma_resize_dims(out, x, scale_x, scale_y)
    if scale_x === nothing && scale_y === nothing && size(x) == size(out)
        return copyto!(out, x)
    end
    out === x && throw(ArgumentError("bicubic resize with explicit scaling requires separate output"))
    _cpu_rows!(_ROMA_BICUBIC_ROWS, size(out, 2) * size(out, 3) * size(out, 4),
               length(out) >= 16_384, out, x, scale_x, scale_y)
    return out
end

function _roma_depthwise_dims(out, x, w, stride, padding, dilation)
    W, H, C, B = size(x)
    KW, KH, Cin, Cout = size(w)
    C > 0 && Cin == 1 && Cout == C ||
        throw(DimensionMismatch("depthwise filters must have shape (KW, KH, 1, C) with C > 0"))
    Wo, Ho = conv2d_out_size(W, H, KW, KH; stride, padding, dilation)
    size(out) == (Wo, Ho, C, B) || throw(DimensionMismatch("incorrect depthwise convolution output shape"))
    return C
end

@inline function _roma_depthwise_at(x, w, bias::Float32, ox::Int, oy::Int, c::Int, b::Int,
                                     stride, padding, dilation)
    sx, sy = stride
    px, py = padding
    dx, dy = dilation
    x0, y0 = (ox - 1) * sx - px + 1, (oy - 1) * sy - py + 1
    value = 0.0f0
    @inbounds for ky in axes(w, 2)
        y = y0 + (ky - 1) * dy
        if 1 <= y <= size(x, 2)
            for kx in axes(w, 1)
                ix = x0 + (kx - 1) * dx
                if 1 <= ix <= size(x, 1)
                    value += x[ix, y, c, b] * w[kx, ky, 1, c]
                end
            end
        end
    end
    return value + bias
end

@inline function _roma_depthwise5_row!(out, x, w, bias::Float32, oy::Int, c::Int, b::Int, relu::Bool)
    W, H = size(x, 1), size(x, 2)
    kylo, kyhi = max(1, 4 - oy), min(5, H + 3 - oy)
    @inbounds for ox in 1:min(W, 2)
        value = _roma_depthwise_at(x, w, bias, ox, oy, c, b, (1, 1), (2, 2), (1, 1))
        out[ox, oy, c, b] = _conv_activate(value, relu)
    end
    @inbounds @simd for ox in 3:(W - 2)
        value = 0.0f0
        for ky in kylo:kyhi
            y = oy + ky - 3
            value += x[ox - 2, y, c, b] * w[1, ky, 1, c]
            value += x[ox - 1, y, c, b] * w[2, ky, 1, c]
            value += x[ox,     y, c, b] * w[3, ky, 1, c]
            value += x[ox + 1, y, c, b] * w[4, ky, 1, c]
            value += x[ox + 2, y, c, b] * w[5, ky, 1, c]
        end
        out[ox, oy, c, b] = _conv_activate(value + bias, relu)
    end
    @inbounds for ox in max(3, W - 1):W
        value = _roma_depthwise_at(x, w, bias, ox, oy, c, b, (1, 1), (2, 2), (1, 1))
        out[ox, oy, c, b] = _conv_activate(value, relu)
    end
    return nothing
end

function _roma_depthwise_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                                w::Array{Float32,4}, bias::Union{Nothing,Vector{Float32}},
                                stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int},
                                relu::Bool, fast::Bool)
    W, H, C, _ = size(out)
    @inbounds for row in lo:hi
        plane, oy = divrem(row - 1, H)
        b, c = divrem(plane, C)
        oy, c, b = oy + 1, c + 1, b + 1
        shift = bias === nothing ? 0.0f0 : bias[c]
        if fast
            _roma_depthwise5_row!(out, x, w, shift, oy, c, b, relu)
        else
            for ox in 1:W
                v = _roma_depthwise_at(x, w, shift, ox, oy, c, b, stride, padding, dilation)
                out[ox, oy, c, b] = _conv_activate(v, relu)
            end
        end
    end
    return nothing
end

const _ROMA_DEPTHWISE_ROWS = _CPUStaticRows(_roma_depthwise_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE),
     Ref{Union{Nothing,Vector{Float32}}}(nothing), Ref((1, 1)), Ref((2, 2)), Ref((1, 1)), Ref(false), Ref(false)))

function depthwise_conv2d!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                            b::Union{Nothing,Vector{Float32}}; stride::Tuple{Int,Int}=(1,1),
                            padding::Tuple{Int,Int}=(2,2), dilation::Tuple{Int,Int}=(1,1), relu::Bool=false)
    C = _roma_depthwise_dims(out, x, w, stride, padding, dilation)
    _check_channel_vector(b, C, "bias")
    fast = size(w, 1) == size(w, 2) == 5 && stride == dilation == (1, 1) && padding == (2, 2)
    _cpu_rows!(_ROMA_DEPTHWISE_ROWS, size(out, 2) * C * size(out, 4), length(out) >= 4096,
               out, x, w, b, stride, padding, dilation, relu, fast)
    return out
end

@inline _roma_grid(i::Int, extent::Int) = -1.0f0 + Float32(2i - 1) / Float32(extent)

function _roma_gp_dims(out, f1, f2, w, b, kyy, kxy, rhs, norm1, norm2,
                       T_temp::Float32, sigma_noise::Float32, eps::Float32)
    W1, H1, C, B1 = size(f1)
    W2, H2, C2, B2 = size(f2)
    D = size(w, 1)
    min(W1, H1, W2, H2, C, D) > 0 || throw(ArgumentError("RoMa GP dimensions must be positive"))
    B1 == B2 == 1 && C == C2 && size(out) == (W1, H1, D, 1) &&
        size(w, 2) == 2 && length(b) == D || throw(DimensionMismatch("incorrect RoMa GP tensor shapes"))
    L1, L2 = W1 * H1, W2 * H2
    size(kyy, 1) >= L2 && size(kyy, 2) >= L2 && size(kxy, 1) >= L1 && size(kxy, 2) >= L2 &&
        size(rhs, 1) >= L2 && size(rhs, 2) >= D && length(norm1) >= L1 && length(norm2) >= L2 ||
        throw(DimensionMismatch("RoMa GP scratch capacity exceeded"))
    isfinite(T_temp) && T_temp > 0 && isfinite(eps) && eps > 0 && isfinite(sigma_noise) && sigma_noise >= 0 ||
        throw(ArgumentError("RoMa GP requires positive finite temperature and epsilon and nonnegative finite noise"))
    return L1, L2, C, D
end

@inline function _roma_gp_norm(f, i::Int)
    total = 0.0f0
    @inbounds @simd for c in axes(f, 2)
        total += abs2(f[i, c])
    end
    return sqrt(total)
end

@inline function _roma_gp_basis(w, b, d::Int, i::Int, W::Int, H::Int)
    y, x = divrem(i - 1, W)
    @inbounds z = w[d, 1] * _roma_grid(x + 1, W) + w[d, 2] * _roma_grid(y + 1, H) + b[d]
    return cos(Float32(8pi) * z)
end

@inline _roma_gp_kernel(dot::Float32, n1::Float32, n2::Float32, T::Float32, eps::Float32) =
    exp((dot / (n1 * n2 + eps) - 1.0f0) / T)

function roma_gp_posterior!(out::Array{Float32,4}, f1::Array{Float32,4}, f2::Array{Float32,4},
                            pos_w::Matrix{Float32}, pos_b::Vector{Float32}, kyy_buf::Matrix{Float32},
                            kxy_buf::Matrix{Float32}, rhs_buf::Matrix{Float32}, norm1_buf::Vector{Float32},
                            norm2_buf::Vector{Float32}; T_temp::Float32=0.2f0, sigma_noise::Float32=0.1f0,
                            eps::Float32=1.0f-6)
    L1, L2, C, D = _roma_gp_dims(out, f1, f2, pos_w, pos_b, kyy_buf, kxy_buf, rhs_buf,
                                  norm1_buf, norm2_buf, T_temp, sigma_noise, eps)
    a = reshape(view(f1, :, :, :, 1), L1, C)
    b = reshape(view(f2, :, :, :, 1), L2, C)
    kyy, kxy = view(kyy_buf, 1:L2, 1:L2), view(kxy_buf, 1:L1, 1:L2)
    rhs = view(rhs_buf, 1:L2, 1:D)
    W, H = size(f2, 1), size(f2, 2)
    @inbounds for d in 1:D, j in 1:L2
        rhs[j, d] = _roma_gp_basis(pos_w, pos_b, d, j, W, H)
    end
    @inbounds for i in 1:L1
        norm1_buf[i] = _roma_gp_norm(a, i)
    end
    @inbounds for j in 1:L2
        norm2_buf[j] = _roma_gp_norm(b, j)
    end
    LinearAlgebra.mul!(kyy, b, transpose(b))
    LinearAlgebra.mul!(kxy, a, transpose(b))
    @inbounds for j in 1:L2
        nj = norm2_buf[j]
        for i in 1:L2
            kyy[i, j] = _roma_gp_kernel(kyy[i, j], norm2_buf[i], nj, T_temp, eps) +
                        (i == j ? sigma_noise : 0.0f0)
        end
        for i in 1:L1
            kxy[i, j] = _roma_gp_kernel(kxy[i, j], norm1_buf[i], nj, T_temp, eps)
        end
    end
    F = LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(kyy, :L); check=false)
    F.info == 0 || throw(LinearAlgebra.PosDefException(F.info))
    LinearAlgebra.ldiv!(F, rhs)
    LinearAlgebra.mul!(reshape(view(out, :, :, :, 1), L1, D), kxy, rhs)
    return out
end

function _roma_cls_dims(flow, cert, logits, res::Int)
    res > 0 || throw(ArgumentError("RoMa classifier resolution must be positive"))
    classes = Base.checked_mul(res, res)
    W, H, _, _ = size(flow)
    size(flow) == (W, H, 2, 1) && size(cert) == (W, H, 1, 1) &&
        size(logits) == (Base.checked_add(classes, 1), W * H) ||
        throw(DimensionMismatch("incorrect RoMa classifier tensor shapes"))
    return classes, W * H
end

@inline function _roma_cls_neighbors(logits, i::Int, mode::Int, res::Int, classes::Int, high::Float32, total::Float32)
    sx, sy, mass = 0.0f0, 0.0f0, 0.0f0
    @inbounds for offset in (-1, 0, 1, -res, res)
        k = clamp(mode + offset, 0, classes - 1)
        p = exp(logits[k + 1, i] - high) / total
        y, x = divrem(k, res)
        sx += p * _roma_grid(x + 1, res)
        sy += p * _roma_grid(y + 1, res)
        mass += p
    end
    return sx / mass, sy / mass
end

function roma_cls_to_flow_refine!(flow_out::Array{Float32,4}, cert_out::Array{Float32,4},
                                   logits::Matrix{Float32}; res::Int=64)
    classes, L = _roma_cls_dims(flow_out, cert_out, logits, res)
    @inbounds for i in 1:L
        high = -Inf32
        for j in 1:classes
            high = max(high, logits[j, i])
        end
        total = 0.0f0
        for j in 1:classes
            total += exp(logits[j, i] - high)
        end
        max_prob = inv(total)
        mode = 0
        for j in 1:classes
            if exp(logits[j, i] - high) / total == max_prob
                mode = j - 1
                break
            end
        end
        x, y = _roma_cls_neighbors(logits, i, mode, res, classes, high, total)
        flow_out[i], flow_out[i + L] = x, y
        cert_out[i] = logits[classes + 1, i]
    end
    return flow_out
end

function _roma_refiner_dims(f1, f2, warp)
    W, H, C, _ = size(f1)
    min(W, H, C) > 0 || throw(ArgumentError("RoMa refiner dimensions must be positive"))
    size(f1) == size(f2) == (W, H, C, 1) && size(warp) == (W, H, 2, 1) ||
        throw(DimensionMismatch("incorrect RoMa refiner feature or flow shapes"))
    return W, H, C
end

function _roma_window_width(radius::Int)
    radius >= 0 || throw(ArgumentError("RoMa local correlation radius must be nonnegative"))
    return Base.checked_add(Base.checked_mul(2, radius), 1)
end

function _roma_corr_geometry(out, f1, f2, warp, radius::Int)
    W, H, C = _roma_refiner_dims(f1, f2, warp)
    width = _roma_window_width(radius)
    size(out) == (W, H, Base.checked_mul(width, width), 1) ||
        throw(DimensionMismatch("incorrect RoMa local correlation output shape"))
    return W, H, C, width
end

@inline _roma_sample_pos(g::Float32, n::Int) = ((g + 1.0f0) * Float32(n) - 1.0f0) * 0.5f0

@inline function _roma_local_dot(f1, f2, warp, x::Int, y::Int, k::Int, width::Int, radius::Int, norm::Float32)
    W, H, C, _ = size(f1)
    dy, dx = divrem(k - 1, width)
    @inbounds gx = warp[x, y, 1, 1] + Float32(2 * (dx - radius)) / Float32(W)
    @inbounds gy = warp[x, y, 2, 1] + Float32(2 * (dy - radius)) / Float32(H)
    u, v = _roma_sample_pos(gx, W), _roma_sample_pos(gy, H)
    _deform_inside(u, v, W, H) || return 0.0f0
    taps = _deform_weights(u, v)
    value = 0.0f0
    @inbounds for c in 1:C
        value += (f1[x, y, c, 1] / norm) * _deform_sample(f2, taps, W, H, c, 1)
    end
    return value
end

function _roma_corr_rows!(lo::Int, hi::Int, out::AbstractArray{Float32,4}, f1::Array{Float32,4},
                           f2::Array{Float32,4}, warp::Array{Float32,4}, width::Int, radius::Int, norm::Float32)
    W, H = size(f1, 1), size(f1, 2)
    @inbounds for row in lo:hi
        k, y = divrem(row - 1, H)
        for x in 1:W
            out[x, y + 1, k + 1, 1] = _roma_local_dot(f1, f2, warp, x, y + 1, k + 1, width, radius, norm)
        end
    end
    return nothing
end

const _ROMA_CORR_ROWS = _CPUStaticRows(_roma_corr_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE),
     Ref(1), Ref(0), Ref(1.0f0)))

function roma_local_correlation!(corr_out::AbstractArray{Float32,4}, f1::Array{Float32,4},
                                   f2::Array{Float32,4}, warp::Array{Float32,4}, radius::Int)
    _, H, C, width = _roma_corr_geometry(corr_out, f1, f2, warp, radius)
    Base.require_one_based_indexing(corr_out)
    rows, norm = H * width^2, sqrt(Float32(C))
    if corr_out isa Array{Float32,4}
        _cpu_rows!(_ROMA_CORR_ROWS, rows, length(corr_out) >= 4096, corr_out, f1, f2, warp, width, radius, norm)
    else
        _roma_corr_rows!(1, rows, corr_out, f1, f2, warp, width, radius, norm)
    end
    return corr_out
end

function _roma_pack_geometry(packed, f1, f2, warp, w, b, scale::Float32, radius::Int)
    W, H, C = _roma_refiner_dims(f1, f2, warp)
    width = _roma_window_width(radius)
    K = radius == 0 ? 0 : Base.checked_mul(width, width)
    D = size(w, 1)
    size(w, 2) == 2 && length(b) == D && size(packed) == (W, H, 2C + D + K, 1) ||
        throw(DimensionMismatch("incorrect RoMa ConvRefiner packed tensor shapes"))
    isfinite(scale) || throw(ArgumentError("RoMa refiner scale factor must be finite"))
    return W, H, C, K, width, (40.0f0 / 32.0f0) * scale
end

@inline function _roma_pack_pixel!(out, f1, f2, warp, w, b, x::Int, y::Int, factor::Float32)
    W, H, C, _ = size(f1)
    @inbounds begin
        gx, gy = warp[x, y, 1, 1], warp[x, y, 2, 1]
        u, v = _roma_sample_pos(gx, W), _roma_sample_pos(gy, H)
        inside = _deform_inside(u, v, W, H)
        taps = inside ? _deform_weights(u, v) : (0, 0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
        for c in 1:C
            out[x, y, c, 1] = f1[x, y, c, 1]
            out[x, y, C + c, 1] = inside ? _deform_sample(f2, taps, W, H, c, 1) : 0.0f0
        end
        dx, dy = factor * (gx - _roma_grid(x, W)), factor * (gy - _roma_grid(y, H))
        for d in axes(w, 1)
            out[x, y, 2C + d, 1] = w[d, 1] * dx + w[d, 2] * dy + b[d]
        end
    end
    return nothing
end

function _roma_pack_rows!(lo::Int, hi::Int, out::Array{Float32,4}, f1::Array{Float32,4}, f2::Array{Float32,4},
                           warp::Array{Float32,4}, w::Matrix{Float32}, b::Vector{Float32}, factor::Float32,
                           width::Int, radius::Int, norm::Float32)
    W, H, C, _ = size(f1)
    offset = 2C + length(b)
    @inbounds for row in lo:hi
        k, y = divrem(row - 1, H)
        if k == 0
            for x in 1:W
                _roma_pack_pixel!(out, f1, f2, warp, w, b, x, y + 1, factor)
            end
        else
            for x in 1:W
                out[x, y + 1, offset + k, 1] = _roma_local_dot(f1, f2, warp, x, y + 1, k, width, radius, norm)
            end
        end
    end
    return nothing
end

const _ROMA_PACK_ROWS = _CPUStaticRows(_roma_pack_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE),
     Ref(zeros(Float32, 0, 2)), Ref(Float32[]), Ref(1.0f0), Ref(1), Ref(0), Ref(1.0f0)))

function roma_conv_refiner_pack!(packed::Array{Float32,4}, f1::Array{Float32,4}, f2::Array{Float32,4},
                                 warp::Array{Float32,4}, disp_w::Matrix{Float32}, disp_b::Vector{Float32},
                                 scale_factor::Float32; local_corr_radius::Int=0)
    _, H, C, K, width, factor = _roma_pack_geometry(packed, f1, f2, warp, disp_w, disp_b,
                                                     scale_factor, local_corr_radius)
    _cpu_rows!(_ROMA_PACK_ROWS, H * (K + 1), length(packed) >= 4096, packed, f1, f2, warp, disp_w, disp_b,
               factor, width, local_corr_radius, sqrt(Float32(C)))
    return packed
end

function _roma_update_dims(flow, cert, delta, W_full::Int, H_full::Int)
    min(W_full, H_full) > 0 || throw(ArgumentError("RoMa update image dimensions must be positive"))
    W, H, _, _ = size(flow)
    size(flow) == (W, H, 2, 1) && size(cert) == (W, H, 1, 1) && size(delta) == (W, H, 3, 1) ||
        throw(DimensionMismatch("incorrect RoMa flow update shapes"))
    return W * H
end

@inline function _roma_update_coord(old::Float32, delta::Float32, scale::Float32, denom::Float32)
    return old + scale * delta / denom
end

function roma_update_flow_cert!(flow::Array{Float32,4}, cert::Array{Float32,4}, delta::Array{Float32,4},
                                scale::Int, W_full::Int, H_full::Int)
    L = _roma_update_dims(flow, cert, delta, W_full, H_full)
    s, dw, dh = Float32(scale), 4.0f0 * Float32(W_full), 4.0f0 * Float32(H_full)
    @inbounds @simd for i in 1:L
        flow[i] = _roma_update_coord(flow[i], delta[i], s, dw)
        flow[i + L] = _roma_update_coord(flow[i + L], delta[i + L], s, dh)
        cert[i] += delta[i + 2L]
    end
    return flow
end

function _roma_finalize_dims(warp, conf, flow, cert, low, w_b::Int, h_b::Int, attenuate::Bool)
    min(w_b, h_b) > 0 || throw(ArgumentError("RoMa target image dimensions must be positive"))
    W, H = size(conf)
    size(warp) == (2, W, H) && size(flow) == (W, H, 2, 1) &&
        size(cert) == (W, H, 1, 1) && (!attenuate || size(low) == size(cert)) ||
        throw(DimensionMismatch("incorrect RoMa final warp or confidence shapes"))
    return W * H
end

@inline function _roma_final_conf(fx::Float32, fy::Float32, logit::Float32)
    return (abs(fx) > 1.0f0 || abs(fy) > 1.0f0) ? 0.0f0 : inv(1.0f0 + exp(-logit))
end

@inline _roma_pixel(f::Float32, extent::Float32) = 0.5f0 + 0.5f0 * (clamp(f, -1.0f0, 1.0f0) + 1.0f0) * extent

function roma_finalize_dense_warp!(warp_out::Array{Float32,3}, conf_out::Matrix{Float32}, flow::Array{Float32,4},
                                    cert::Array{Float32,4}, low_res_cert_up::Array{Float32,4}, w_b::Int, h_b::Int;
                                    attenuate_cert::Bool=true)
    L = _roma_finalize_dims(warp_out, conf_out, flow, cert, low_res_cert_up, w_b, h_b, attenuate_cert)
    W, H = Float32(w_b), Float32(h_b)
    @inbounds for i in 1:L
        fx, fy = flow[i], flow[i + L]
        logit = attenuate_cert ? cert[i] - 0.5f0 * min(low_res_cert_up[i], 0.0f0) : cert[i]
        conf_out[i] = _roma_final_conf(fx, fy, logit)
        warp_out[2i - 1], warp_out[2i] = _roma_pixel(fx, W), _roma_pixel(fy, H)
    end
    return warp_out
end
