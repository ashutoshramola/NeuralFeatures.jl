function _check_pool_output(out::Array{Float32,4}, x::Array{Float32,4},
                            kernel::Tuple{Int,Int}, stride::Tuple{Int,Int}, padding::Tuple{Int,Int})
    W, H, C, B = size(x)
    Wout, Hout = conv2d_out_size(W, H, kernel...; stride, padding)
    size(out) == (Wout, Hout, C, B) || throw(DimensionMismatch("incorrect pooling output shape"))
    return nothing
end

@inline function _pool_range(index::Int, limit::Int, kernel::Int, stride::Int, pad::Int)
    start = (index - 1) * stride - pad + 1
    return max(1, start):min(limit, start + kernel - 1)
end

function avgpool2d!(out::Array{Float32,4}, x::Array{Float32,4}; kernel::Tuple{Int,Int},
                    stride::Tuple{Int,Int}=kernel, padding::Tuple{Int,Int}=(0, 0),
                    count_include_pad::Bool=true)
    _check_pool_output(out, x, kernel, stride, padding)
    W, H, C, B = size(x)
    Wout, Hout = size(out, 1), size(out, 2)
    KW, KH = kernel
    sx, sy = stride
    px, py = padding
    @inbounds for bi in 1:B, c in 1:C, oy in 1:Hout
        yrange = _pool_range(oy, H, KH, sy, py)
        for ox in 1:Wout
            xrange = _pool_range(ox, W, KW, sx, px)
            total = 0.0f0
            for iy in yrange, ix in xrange
                total += x[ix, iy, c, bi]
            end
            count = count_include_pad ? KW * KH : length(xrange) * length(yrange)
            out[ox, oy, c, bi] = total / Float32(count)
        end
    end
    return out
end

function _maxpool5_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                         out_batch::Int, in_batch::Int)
    W, H, _, _ = size(x)
    @inbounds for row in lo:hi
        c0, y0 = divrem(row - 1, H)
        c, y = c0 + 1, y0 + 1
        if 3 <= y <= H - 2
            @simd ivdep for ox in 1:W
                a = max(x[ox, y - 2, c, in_batch], x[ox, y - 1, c, in_batch])
                b = max(x[ox, y + 1, c, in_batch], x[ox, y + 2, c, in_batch])
                out[ox, y, c, out_batch] = max(max(a, b), x[ox, y, c, in_batch])
            end
        else
            for ox in 1:W
                best = -Inf32
                for iy in max(1, y - 2):min(H, y + 2)
                    best = max(best, x[ox, iy, c, in_batch])
                end
                out[ox, y, c, out_batch] = best
            end
        end
        # Keep the original vertical maxima in registers while replacing this row.
        a, b = -Inf32, -Inf32
        middle = out[1, y, c, out_batch]
        d = W >= 2 ? out[2, y, c, out_batch] : -Inf32
        for ox in 1:W
            e = ox + 2 <= W ? out[ox + 2, y, c, out_batch] : -Inf32
            out[ox, y, c, out_batch] = max(max(a, b), max(max(middle, d), e))
            a, b, middle, d = b, middle, d, e
        end
    end
    return nothing
end

const _MAXPOOL5_ROWS = _CPUStaticRows(_maxpool5_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(1), Ref(1)))

# The caller validates shapes and both batch indices before entering this loop.
function _maxpool2d_batch!(out::Array{Float32,4}, x::Array{Float32,4}, out_batch::Int, in_batch::Int,
                           kernel::Tuple{Int,Int}, stride::Tuple{Int,Int}, padding::Tuple{Int,Int})
    W, H, C, _ = size(x)
    if kernel == (5, 5) && stride == (1, 1) && padding == (2, 2)
        _cpu_rows!(_MAXPOOL5_ROWS, H * C, W * H * C >= 16_384, out, x, out_batch, in_batch)
        return out
    end
    Wout, Hout = size(out, 1), size(out, 2)
    KW, KH = kernel
    sx, sy = stride
    px, py = padding
    @inbounds for c in 1:C, oy in 1:Hout
        yrange = _pool_range(oy, H, KH, sy, py)
        for ox in 1:Wout
            xrange = _pool_range(ox, W, KW, sx, px)
            best = -Inf32
            for iy in yrange, ix in xrange
                best = max(best, x[ix, iy, c, in_batch])
            end
            out[ox, oy, c, out_batch] = best
        end
    end
    return out
end

function maxpool2d!(out::Array{Float32,4}, x::Array{Float32,4}; kernel::Tuple{Int,Int},
                    stride::Tuple{Int,Int}=kernel, padding::Tuple{Int,Int}=(0, 0))
    _check_pool_output(out, x, kernel, stride, padding)
    for bi in axes(x, 4)
        _maxpool2d_batch!(out, x, bi, bi, kernel, stride, padding)
    end
    return out
end

@inline function _resize_axis(out_index::Int, in_size::Int, out_size::Int,
                              ratio::Float32, scale::Union{Nothing,Float32}, align_corners::Bool = false)
    if scale === nothing && in_size == out_size
        return out_index, out_index, 0.0f0
    end
    if align_corners
        source = if in_size == 1 || out_size == 1
            0.0f0
        else
            Float32(out_index - 1) * (Float32(in_size - 1) / Float32(out_size - 1))
        end
    else
        center = Float32(out_index - 1) + 0.5f0
        source = scale === nothing ? center * ratio - 0.5f0 : center / scale - 0.5f0
    end
    sx = clamp(source, 0.0f0, Float32(in_size - 1))
    base = floor(Int, sx)
    # The Float32 upper bound can round up for very large input axes.
    base >= in_size - 1 && return in_size, in_size, 0.0f0
    return base + 1, base + 2, sx - Float32(base)
end

@inline _resize_lerp(a::Float32, b::Float32, t::Float32) = t == 0.0f0 ? a : (1.0f0 - t) * a + t * b

function _resize_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                       scale_x::Union{Nothing,Float32}, scale_y::Union{Nothing,Float32},
                       align_corners::Bool)
    Win, Hin, _, _ = size(x)
    Wout, Hout, C, _ = size(out)
    ratio_x = Float32(Win) / Float32(Wout)
    ratio_y = Float32(Hin) / Float32(Hout)
    @inbounds for row in lo:hi
        plane, y = divrem(row - 1, Hout)
        b0, c0 = divrem(plane, C)
        oy, c, bi = y + 1, c0 + 1, b0 + 1
        y0, y1, ty = _resize_axis(oy, Hin, Hout, ratio_y, scale_y, align_corners)
        for ox in 1:Wout
            x0, x1, tx = _resize_axis(ox, Win, Wout, ratio_x, scale_x, align_corners)
            lo_val = _resize_lerp(x[x0, y0, c, bi], x[x1, y0, c, bi], tx)
            hi_val = _resize_lerp(x[x0, y1, c, bi], x[x1, y1, c, bi], tx)
            out[ox, oy, c, bi] = _resize_lerp(lo_val, hi_val, ty)
        end
    end
    return nothing
end

const _RESIZE_ROWS = _CPUStaticRows(_resize_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref{Union{Nothing,Float32}}(nothing),
     Ref{Union{Nothing,Float32}}(nothing), Ref(false)))

function resize_bilinear!(out::Array{Float32,4}, x::Array{Float32,4};
                          scale_x::Union{Nothing,Float32}=nothing, scale_y::Union{Nothing,Float32}=nothing,
                          align_corners::Bool=false)
    Win, Hin, C, B = size(x)
    Wout, Hout, Cout, Bout = size(out)
    (C, B) == (Cout, Bout) || throw(DimensionMismatch("resize must preserve channels and batch"))
    min(Win, Hin, Wout, Hout) > 0 || throw(ArgumentError("resize requires positive spatial sizes"))
    (scale_x === nothing || (isfinite(scale_x) && scale_x > 0.0f0)) || throw(ArgumentError("scale_x must be finite and positive"))
    (scale_y === nothing || (isfinite(scale_y) && scale_y > 0.0f0)) || throw(ArgumentError("scale_y must be finite and positive"))
    if scale_x === nothing && scale_y === nothing && (Win, Hin) == (Wout, Hout)
        return copyto!(out, x)
    end

    _cpu_rows!(_RESIZE_ROWS, Hout * C * B, length(out) >= 16_384, out, x, scale_x, scale_y, align_corners)
    return out
end

@inline function _grid_value(x::Array{Float32,4}, ix::Int, iy::Int, c::Int, bi::Int)
    if 0 <= ix < size(x, 1) && 0 <= iy < size(x, 2)
        return @inbounds x[ix + 1, iy + 1, c, bi]
    end
    return 0.0f0
end

@inline function _grid_coord_oob(x::Array{Float32,4}, u::Float32, v::Float32, pad::Int)
    return !(isfinite(u) && isfinite(v)) ||
           u < -Float32(pad) || u > Float32(size(x, 1)) + Float32(pad - 1) ||
           v < -Float32(pad) || v > Float32(size(x, 2)) + Float32(pad - 1)
end

@inline function _grid_zero!(out::AbstractMatrix{Float32}, j::Int)
    @inbounds for c in axes(out, 1)
        out[c, j] = 0.0f0
    end
    return nothing
end

@inline function _grid_sample_point!(out::AbstractMatrix{Float32}, x::Array{Float32,4},
                                      j::Int, bi::Int, u::Float32, v::Float32, ::Val{:nearest})
    _grid_coord_oob(x, u, v, 2) && return _grid_zero!(out, j)
    ix = round(Int, u, RoundNearest)
    iy = round(Int, v, RoundNearest)
    @inbounds for c in axes(out, 1)
        out[c, j] = _grid_value(x, ix, iy, c, bi)
    end
    return nothing
end

@inline function _grid_sample_point!(out::AbstractMatrix{Float32}, x::Array{Float32,4},
                                      j::Int, bi::Int, u::Float32, v::Float32, ::Val{:bilinear})
    _grid_coord_oob(x, u, v, 2) && return _grid_zero!(out, j)
    x0 = floor(Int, u)
    y0 = floor(Int, v)
    tx = u - Float32(x0)
    ty = v - Float32(y0)
    wx = 1.0f0 - tx
    wy = 1.0f0 - ty
    @inbounds for c in axes(out, 1)
        out[c, j] = _grid_value(x, x0,     y0,     c, bi) * (wx * wy) +
                    _grid_value(x, x0 + 1, y0,     c, bi) * (tx * wy) +
                    _grid_value(x, x0,     y0 + 1, c, bi) * (wx * ty) +
                    _grid_value(x, x0 + 1, y0 + 1, c, bi) * (tx * ty)
    end
    return nothing
end

@inline function _cubic_weight(distance::Float32)
    s = abs(distance)
    a = -0.75f0
    if s < 1.0f0
        return ((a + 2.0f0) * s - (a + 3.0f0)) * s * s + 1.0f0
    elseif s < 2.0f0
        return ((a * s - 5.0f0 * a) * s + 8.0f0 * a) * s - 4.0f0 * a
    end
    return 0.0f0
end

@inline function _grid_sample_point!(out::AbstractMatrix{Float32}, x::Array{Float32,4},
                                      j::Int, bi::Int, u::Float32, v::Float32, ::Val{:bicubic})
    _grid_coord_oob(x, u, v, 3) && return _grid_zero!(out, j)
    x0 = floor(Int, u)
    y0 = floor(Int, v)
    tx = u - Float32(x0)
    ty = v - Float32(y0)
    wx = ntuple(i -> _cubic_weight(tx - Float32(i - 2)), Val(4))
    wy = ntuple(i -> _cubic_weight(ty - Float32(i - 2)), Val(4))
    @inbounds for c in axes(out, 1)
        result = 0.0f0
        for ky in 1:4
            row = 0.0f0
            for kx in 1:4
                row += _grid_value(x, x0 + kx - 2, y0 + ky - 2, c, bi) * wx[kx]
            end
            result += row * wy[ky]
        end
        out[c, j] = result
    end
    return nothing
end

function _grid_sample_points!(out::AbstractMatrix{Float32}, x::Array{Float32,4}, grid::AbstractMatrix{Float32},
                               bi::Int, mode::Val{M}, align_corners::Bool) where {M}
    Base.require_one_based_indexing(out, grid)
    W, H = Float32(size(x, 1)), Float32(size(x, 2))
    Wm1, Hm1 = Float32(size(x, 1) - 1), Float32(size(x, 2) - 1)
    @inbounds for j in axes(grid, 2)
        gx, gy = grid[1, j], grid[2, j]
        u = align_corners ? (size(x, 1) > 1 ? (gx + 1.0f0) * 0.5f0 * Wm1 : 0.0f0) :
                            ((gx + 1.0f0) * W - 1.0f0) * 0.5f0
        v = align_corners ? (size(x, 2) > 1 ? (gy + 1.0f0) * 0.5f0 * Hm1 : 0.0f0) :
                            ((gy + 1.0f0) * H - 1.0f0) * 0.5f0
        _grid_sample_point!(out, x, j, bi, u, v, mode)
    end
    return out
end

function grid_sample_2d!(out::AbstractMatrix{Float32}, x::Array{Float32,4}, grid::AbstractMatrix{Float32},
                         batch_idx::Int; mode::Symbol=:bilinear, align_corners::Bool=false)
    size(grid, 1) == 2 || throw(DimensionMismatch("sample grid must have two coordinate rows"))
    size(out) == (size(x, 3), size(grid, 2)) || throw(DimensionMismatch("incorrect grid sample output shape"))
    1 <= batch_idx <= size(x, 4) || throw(ArgumentError("sample batch index is out of bounds"))
    mode === :nearest && return _grid_sample_points!(out, x, grid, batch_idx, Val(:nearest), align_corners)
    mode === :bilinear && return _grid_sample_points!(out, x, grid, batch_idx, Val(:bilinear), align_corners)
    mode === :bicubic && return _grid_sample_points!(out, x, grid, batch_idx, Val(:bicubic), align_corners)
    throw(ArgumentError("unsupported sampling mode $mode"))
end

function pixel_unshuffle_8x8!(out::Array{Float32,4}, x::Array{Float32,4})
    W, H, C, B = size(x)
    C == 1 && W % 8 == H % 8 == 0 || throw(DimensionMismatch("unshuffle requires one channel and spatial sizes divisible by 8"))
    Wc, Hc = W ÷ 8, H ÷ 8
    size(out) == (Wc, Hc, 64, B) || throw(DimensionMismatch("incorrect unshuffle output shape"))
    @inbounds for bi in 1:B, dy in 0:7, dx in 0:7, cy in 1:Hc, cx in 1:Wc
        c = 1 + dx + 8 * dy
        out[cx, cy, c, bi] = x[8 * (cx - 1) + dx + 1, 8 * (cy - 1) + dy + 1, 1, bi]
    end
    return out
end

function _keypoint_heatmap_rows!(lo::Int, hi::Int, out::Array{Float32,4}, logits::Array{Float32,4})
    Wc, Hc, _, _ = size(logits)
    @inbounds for row in lo:hi
        b0, y0 = divrem(row - 1, Hc)
        bi, cy = b0 + 1, y0 + 1
        for cx in 1:Wc
            best = -Inf32
            for c in 1:65
                best = max(best, logits[cx, cy, c, bi])
            end
            xp, yp = 8 * (cx - 1) + 1, 8 * (cy - 1) + 1
            total = 0.0f0
            for dy in 0:7, dx in 0:7
                c = 1 + dx + 8 * dy
                v = exp(logits[cx, cy, c, bi] - best)
                out[xp + dx, yp + dy, 1, bi] = v
                total += v
            end
            total += exp(logits[cx, cy, 65, bi] - best)
            for dy in 0:7, dx in 0:7
                out[xp + dx, yp + dy, 1, bi] /= total
            end
        end
    end
    return nothing
end

const _KEYPOINT_HEATMAP_ROWS = _CPUStaticRows(_keypoint_heatmap_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE)))

function unpack_keypoint_heatmap!(out::Array{Float32,4}, logits::Array{Float32,4})
    Wc, Hc, C, B = size(logits)
    C == 65 || throw(DimensionMismatch("keypoint logits must have 65 channels"))
    size(out) == (8 * Wc, 8 * Hc, 1, B) || throw(DimensionMismatch("incorrect keypoint heatmap output shape"))
    _cpu_rows!(_KEYPOINT_HEATMAP_ROWS, Hc * B, length(out) >= 16_384, out, logits)
    return out
end
