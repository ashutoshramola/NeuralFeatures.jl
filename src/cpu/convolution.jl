function conv2d_out_size(W::Int, H::Int, KW::Int, KH::Int;
                         stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(0, 0),
                         dilation::Tuple{Int,Int}=(1, 1))
    W > 0 && H > 0 && KW > 0 && KH > 0 || throw(ArgumentError("input and kernel sizes must be positive"))
    sx, sy = stride
    px, py = padding
    dx, dy = dilation
    sx > 0 && sy > 0 || throw(ArgumentError("strides must be positive"))
    px >= 0 && py >= 0 || throw(ArgumentError("padding must be nonnegative"))
    dx > 0 && dy > 0 || throw(ArgumentError("dilations must be positive"))

    padded_w = Base.checked_add(W, Base.checked_mul(2, px))
    padded_h = Base.checked_add(H, Base.checked_mul(2, py))
    Wout = fld(padded_w - Base.checked_mul(dx, KW - 1) - 1, sx) + 1
    Hout = fld(padded_h - Base.checked_mul(dy, KH - 1) - 1, sy) + 1
    Wout > 0 && Hout > 0 || throw(ArgumentError("convolution output size must be positive"))
    return Wout, Hout
end

function _check_channel_vector(v::Union{Nothing,AbstractVector{Float32}}, channels::Int, name::String)
    if v !== nothing
        Base.require_one_based_indexing(v)
        length(v) == channels || throw(DimensionMismatch("$name must have $channels entries"))
    end
    return nothing
end

function _check_bn_vectors(channels::Int, mean::Vector{Float32}, var::Vector{Float32},
                           γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}})
    _check_channel_vector(mean, channels, "mean")
    _check_channel_vector(var, channels, "variance")
    _check_channel_vector(γ, channels, "scale")
    _check_channel_vector(β, channels, "shift")
    return nothing
end

@inline function _fold_bn_channel(c::Int, b::Union{Nothing,Vector{Float32}},
                                  mean::Vector{Float32}, var::Vector{Float32},
                                  γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}},
                                  eps::Float32)
    gamma_c = γ === nothing ? 1.0 : Float64(γ[c])
    beta_c = β === nothing ? 0.0 : Float64(β[c])
    bias_c = b === nothing ? 0.0 : Float64(b[c])
    scale = gamma_c / sqrt(Float64(var[c]) + Float64(eps))
    return scale, Float32(beta_c + scale * (bias_c - Float64(mean[c])))
end

function fold_conv_bn(w::Array{Float32,4}, b::Union{Nothing,Vector{Float32}},
                      mean::Vector{Float32}, var::Vector{Float32},
                      γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}};
                      eps::Float32=1.0f-5)
    KW, KH, Cin, Cout = size(w)
    _check_bn_vectors(Cout, mean, var, γ, β)
    _check_channel_vector(b, Cout, "bias")
    weights = similar(w)
    bias = Vector{Float32}(undef, Cout)
    @inbounds for co in 1:Cout
        scale, bias[co] = _fold_bn_channel(co, b, mean, var, γ, β, eps)
        for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            weights[kx, ky, ci, co] = Float32(Float64(w[kx, ky, ci, co]) * scale)
        end
    end
    return weights, bias
end

function fold_linear_bn(w::Matrix{Float32}, b::Union{Nothing,Vector{Float32}},
                        mean::Vector{Float32}, var::Vector{Float32},
                        γ::Union{Nothing,Vector{Float32}}, β::Union{Nothing,Vector{Float32}};
                        eps::Float32=1.0f-5)
    Dout, Din = size(w)
    _check_bn_vectors(Dout, mean, var, γ, β)
    _check_channel_vector(b, Dout, "bias")
    weights = similar(w)
    bias = Vector{Float32}(undef, Dout)
    @inbounds for co in 1:Dout
        scale, bias[co] = _fold_bn_channel(co, b, mean, var, γ, β, eps)
        for ci in 1:Din
            weights[co, ci] = Float32(Float64(w[co, ci]) * scale)
        end
    end
    return weights, bias
end

@inline _conv_activate(v::Float32, relu::Bool) = relu ? max(v, 0.0f0) : v

function _conv2d_pointwise!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                             b::Union{Nothing,Vector{Float32}}, relu::Bool)
    W, H, Cin, B = size(x)
    Cout = size(out, 3)
    positions = W * H
    # Reshaping a view avoids allocating a new dense array header for the weights.
    w_mat = reshape(view(w, :, :, :, :), Cin, Cout)
    for bi in 1:B
        x_mat = reshape(view(x, :, :, :, bi), positions, Cin)
        out_mat = reshape(view(out, :, :, :, bi), positions, Cout)
        LinearAlgebra.mul!(out_mat, x_mat, w_mat)
        if b !== nothing || relu
            @inbounds for co in 1:Cout, oy in 1:H, ox in 1:W
                v = out[ox, oy, co, bi]
                b === nothing || (v += b[co])
                out[ox, oy, co, bi] = _conv_activate(v, relu)
            end
        end
    end
    return out
end

function _conv2d_tiled!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                        b::Union{Nothing,Vector{Float32}}, scratch::Vector{Float32},
                        stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int},
                        relu::Bool, tile_positions::Int)
    W, H, Cin, B = size(x)
    KW, KH, _, Cout = size(w)
    Wout, Hout = size(out, 1), size(out, 2)
    positions = Wout * Hout
    K = KW * KH * Cin
    col_capacity = Base.checked_mul(tile_positions, K)
    needed = Base.checked_add(col_capacity, Base.checked_mul(tile_positions, Cout))
    length(scratch) < needed && resize!(scratch, needed)
    w_mat = reshape(view(w, :, :, :, :), K, Cout)
    sx, sy = stride
    px, py = padding
    dx, dy = dilation

    for bi in 1:B, start in 0:tile_positions:(positions - 1)
        P = min(tile_positions, positions - start)
        col = reshape(view(scratch, 1:(P * K)), P, K)
        tile = reshape(view(scratch, (col_capacity + 1):(col_capacity + P * Cout)), P, Cout)
        @inbounds for ci in 1:Cin, ky in 1:KH, kx in 1:KW
            k = kx + KW * (ky - 1 + KH * (ci - 1))
            offset_x = (kx - 1) * dx - px + 1
            offset_y = (ky - 1) * dy - py + 1
            for p in 1:P
                oy, ox = divrem(start + p - 1, Wout)
                ix = ox * sx + offset_x
                iy = oy * sy + offset_y
                col[p, k] = 1 <= ix <= W && 1 <= iy <= H ? x[ix, iy, ci, bi] : 0.0f0
            end
        end

        LinearAlgebra.mul!(tile, col, w_mat)
        @inbounds for co in 1:Cout, p in 1:P
            oy, ox = divrem(start + p - 1, Wout)
            v = tile[p, co]
            b === nothing || (v += b[co])
            out[ox + 1, oy + 1, co, bi] = _conv_activate(v, relu)
        end
    end
    return out
end

function conv2d!(out::Array{Float32,4}, x::Array{Float32,4}, w::Array{Float32,4},
                 b::Union{Nothing,Vector{Float32}}, scratch::Vector{Float32};
                 stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(0, 0),
                 dilation::Tuple{Int,Int}=(1, 1), relu::Bool=false, tile_positions::Int=256)
    W, H, Cin, B = size(x)
    KW, KH, weight_cin, Cout = size(w)
    Cin == weight_cin || throw(DimensionMismatch("input and weight channel counts differ"))
    Cin > 0 && Cout > 0 || throw(ArgumentError("convolution channel counts must be positive"))
    Wout, Hout = conv2d_out_size(W, H, KW, KH; stride, padding, dilation)
    size(out) == (Wout, Hout, Cout, B) || throw(DimensionMismatch("incorrect convolution output shape"))
    _check_channel_vector(b, Cout, "bias")
    tile_positions > 0 || throw(ArgumentError("tile_positions must be positive"))
    if KW == KH == 1 && stride == (1, 1) && padding == (0, 0) && dilation == (1, 1)
        return _conv2d_pointwise!(out, x, w, b, relu)
    end
    return _conv2d_tiled!(out, x, w, b, scratch, stride, padding, dilation, relu, tile_positions)
end

function linear!(out::AbstractMatrix{Float32}, x::AbstractMatrix{Float32}, w::AbstractMatrix{Float32},
                 b::Union{Nothing,AbstractVector{Float32}}; relu::Bool=false)
    Base.require_one_based_indexing(out, x, w)
    Dout, Din = size(w)
    size(x, 1) == Din || throw(DimensionMismatch("linear input width and weight width differ"))
    size(out) == (Dout, size(x, 2)) || throw(DimensionMismatch("incorrect linear output shape"))
    _check_channel_vector(b, Dout, "bias")
    LinearAlgebra.mul!(out, w, x)
    if b !== nothing || relu
        @inbounds for j in axes(out, 2), i in axes(out, 1)
            v = out[i, j]
            b === nothing || (v += b[i])
            out[i, j] = _conv_activate(v, relu)
        end
    end
    return out
end
