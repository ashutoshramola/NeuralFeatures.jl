@inline function _selu_value(v::Float32)
    α = 1.6732632423543772f0
    λ = 1.0507009873554804f0
    return v > 0.0f0 ? λ * v : (λ * α) * expm1(v)
end

function selu!(out::AbstractArray{Float32}, x::AbstractArray{Float32})
    axes(out) == axes(x) || throw(DimensionMismatch("SELU input and output axes must match"))
    @inbounds for i in eachindex(out, x)
        out[i] = _selu_value(x[i])
    end
    return out
end

function _check_replicate_pad2d(dst::NTuple{4,Int}, src::NTuple{4,Int},
                                 left::Int, right::Int, top::Int, bottom::Int)
    min(left, right, top, bottom) >= 0 || throw(ArgumentError("replicate padding must be nonnegative"))
    W, H, C, B = src
    min(W, H, C, B) > 0 || throw(ArgumentError("replicate padding requires a nonempty input"))
    Wout, Hout, Cout, Bout = dst
    width_pad, height_pad = Wout - W, Hout - H
    (Cout == C && Bout == B && left <= width_pad && right == width_pad - left &&
        top <= height_pad && bottom == height_pad - top) ||
        throw(DimensionMismatch("incorrect replicate padding output shape"))
    return nothing
end

function replicate_pad2d!(out::Array{Float32,4}, x::Array{Float32,4},
                          pad_left::Int, pad_right::Int, pad_top::Int, pad_bottom::Int)
    _check_replicate_pad2d(size(out), size(x), pad_left, pad_right, pad_top, pad_bottom)
    W, H, C, B = size(x)
    Wout, Hout = size(out, 1), size(out, 2)
    @inbounds for b in 1:B, c in 1:C, oy in 1:Hout
        iy = clamp(oy - pad_top, 1, H)
        for ox in 1:Wout
            out[ox, oy, c, b] = x[clamp(ox - pad_left, 1, W), iy, c, b]
        end
    end
    return out
end

function _check_unpad2d(dst::NTuple{4,Int}, src::NTuple{4,Int}, left::Int, top::Int)
    min(left, top) >= 0 || throw(ArgumentError("unpadding offsets must be nonnegative"))
    Wout, Hout, C, B = dst
    W, H, Cin, Bin = src
    C == Cin && B == Bin && left <= W - Wout && top <= H - Hout ||
        throw(DimensionMismatch("unpadding window must fit inside the input"))
    return nothing
end

function unpad2d!(out::Array{Float32,4}, x::Array{Float32,4}, pad_left::Int, pad_top::Int)
    _check_unpad2d(size(out), size(x), pad_left, pad_top)
    Wout, Hout, C, B = size(out)
    @inbounds for b in 1:B, c in 1:C, oy in 1:Hout
        iy = oy + pad_top
        @simd for ox in 1:Wout
            out[ox, oy, c, b] = x[ox + pad_left, iy, c, b]
        end
    end
    return out
end

function _check_deform_conv2d(dst::NTuple{4,Int}, src::NTuple{4,Int}, offsets::NTuple{4,Int},
                             weight::NTuple{4,Int}, bias_length::Union{Nothing,Int},
                             stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int})
    W, H, Cin, B = src
    KW, KH, weight_channels, Cout = weight
    min(Cin, Cout) > 0 || throw(ArgumentError("deformable convolution channel counts must be positive"))
    Cin == weight_channels || throw(DimensionMismatch("input and weight channel counts differ"))
    Wout, Hout = try
        conv2d_out_size(W, H, KW, KH; stride, padding, dilation)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("deformable convolution padding or dilation exceeds the supported integer range"))
    end
    dst == (Wout, Hout, Cout, B) || throw(DimensionMismatch("incorrect deformable convolution output shape"))
    offsets == (Wout, Hout, 2 * KW * KH, B) ||
        throw(DimensionMismatch("offsets must have shape (Wout, Hout, 2 * KW * KH, B)"))
    bias_length === nothing || bias_length == Cout || throw(DimensionMismatch("incorrect deformable convolution bias length"))
    return nothing
end

@inline _deform_inside(x::Float32, y::Float32, W::Int, H::Int) =
    -1.0f0 < x < Float32(W) && -1.0f0 < y < Float32(H)

@inline function _deform_weights(x::Float32, y::Float32)
    # The caller has checked that the sample coordinates are finite and in range.
    xlo, ylo = unsafe_trunc(Int, floor(x)), unsafe_trunc(Int, floor(y))
    lx, ly = x - Float32(xlo), y - Float32(ylo)
    hx, hy = 1.0f0 - lx, 1.0f0 - ly
    return xlo, ylo, hy * hx, hy * lx, ly * hx, ly * lx
end

@inline function _deform_sample(x::AbstractArray{T,4}, weights::Tuple{Int,Int,Float32,Float32,Float32,Float32},
                                W::Int, H::Int, c::Int, b::Int) where {T}
    xlo, ylo, w00, w01, w10, w11 = weights
    xhi, yhi = xlo + 1, ylo + 1
    @inbounds begin
        v00 = xlo >= 0 && ylo >= 0 ? Float32(x[xlo + 1, ylo + 1, c, b]) : 0.0f0
        v01 = xhi < W && ylo >= 0 ? Float32(x[xhi + 1, ylo + 1, c, b]) : 0.0f0
        v10 = xlo >= 0 && yhi < H ? Float32(x[xlo + 1, yhi + 1, c, b]) : 0.0f0
        v11 = xhi < W && yhi < H ? Float32(x[xhi + 1, yhi + 1, c, b]) : 0.0f0
    end
    return w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
end

function _deform_im2col!(col::AbstractMatrix{Float32}, x::Array{Float32,4}, offset::Array{Float32,4},
                         KW::Int, KH::Int, Wout::Int, start::Int, batch::Int,
                         stride::Tuple{Int,Int}, padding::Tuple{Int,Int}, dilation::Tuple{Int,Int})
    W, H, Cin, _ = size(x)
    sx, sy = stride
    px, py = padding
    dilx, dily = dilation
    taps = KW * KH
    @inbounds for p in axes(col, 2)
        oy, ox = divrem(start + p - 1, Wout)
        ybase, xbase = oy * sy - py, ox * sx - px
        for ky in 0:(KH - 1), kx in 0:(KW - 1)
            tap = ky * KW + kx
            y = Float32(ybase + ky * dily) + offset[ox + 1, oy + 1, 2tap + 1, batch]
            u = Float32(xbase + kx * dilx) + offset[ox + 1, oy + 1, 2tap + 2, batch]
            if _deform_inside(u, y, W, H)
                weights = _deform_weights(u, y)
                for c in 1:Cin
                    col[tap + 1 + (c - 1) * taps, p] = _deform_sample(x, weights, W, H, c, batch)
                end
            else
                for c in 1:Cin
                    col[tap + 1 + (c - 1) * taps, p] = 0.0f0
                end
            end
        end
    end
    return col
end

"""
    deform_conv2d!(out, x, offset, w, b, scratch; stride=(1, 1), padding=(1, 1), dilation=(1, 1))

Apply unmodulated deformable convolution with one weight group and one offset group.
Offsets store `(dy, dx)` per tap, with the kernel's width index varying fastest.
Provide at least `KW * KH * Cin + Cout` Float32 entries in `scratch`. More entries
allow larger tiles up to 256 output positions.
"""
function deform_conv2d!(out::Array{Float32,4}, x::Array{Float32,4}, offset::Array{Float32,4},
                         w::Array{Float32,4}, b::Union{Nothing,Vector{Float32}}, scratch::Vector{Float32};
                         stride::Tuple{Int,Int}=(1, 1), padding::Tuple{Int,Int}=(1, 1),
                         dilation::Tuple{Int,Int}=(1, 1))
    _check_deform_conv2d(size(out), size(x), size(offset), size(w), b === nothing ? nothing : length(b),
                         stride, padding, dilation)
    isempty(out) && return out
    Wout, Hout, Cout, B = size(out)
    KW, KH, Cin, _ = size(w)
    positions, K = Wout * Hout, KW * KH * Cin
    capacity = min(256, positions, length(scratch) ÷ (K + Cout))
    capacity > 0 || throw(DimensionMismatch("deformable convolution scratch must fit at least one output position"))
    w_mat = transpose(reshape(view(w, :, :, :, :), K, Cout))
    col_capacity = K * capacity

    for batch in 1:B, start in 0:capacity:(positions - 1)
        count = min(capacity, positions - start)
        col = reshape(view(scratch, 1:(K * count)), K, count)
        tile = reshape(view(scratch, (col_capacity + 1):(col_capacity + Cout * count)), Cout, count)
        _deform_im2col!(col, x, offset, KW, KH, Wout, start, batch, stride, padding, dilation)
        LinearAlgebra.mul!(tile, w_mat, col)
        @inbounds for c in 1:Cout, p in 1:count
            oy, ox = divrem(start + p - 1, Wout)
            v = tile[c, p]
            out[ox + 1, oy + 1, c, batch] = b === nothing ? v : v + b[c]
        end
    end
    return out
end
