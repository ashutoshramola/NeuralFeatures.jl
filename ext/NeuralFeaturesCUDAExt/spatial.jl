@inline function _cuda_spatial_index(i::Int, W::Int, H::Int, C::Int)
    q, ox = divrem(i - 1, W)
    q, oy = divrem(q, H)
    bi, c = divrem(q, C)
    return ox, oy, c + 1, bi + 1
end

@inline function _cuda_resize_axis(o::Int, from::Int, to::Int, scale::Union{Nothing,Float32}, align_corners::Bool = false)
    if scale === nothing && from == to
        return o + 1, o + 1, 0.0f0
    end
    if align_corners
        src = (from == 1 || to == 1) ? 0.0f0 : Float32(o) * (Float32(from - 1) / Float32(to - 1))
    else
        center = Float32(o) + 0.5f0
        src = scale === nothing ? center * (Float32(from) / Float32(to)) - 0.5f0 : center / scale - 0.5f0
    end
    pos = clamp(src, 0.0f0, Float32(from - 1))
    i = unsafe_trunc(Int, floor(pos))
    i >= from - 1 && return from, from, 0.0f0
    return i + 1, i + 2, pos - Float32(i)
end

@inline _cuda_lerp(a::Float32, b::Float32, t::Float32) = t == 0.0f0 ? a : (1.0f0 - t) * a + t * b

function _cuda_cast_kernel!(out, x)
    i = _cuda_operator_index()
    if i <= length(out)
        @inbounds out[i] = eltype(out)(x[i])
    end
    return nothing
end

function cuda_cast!(out::CUDA.CuArray{Tout,N}, x::CUDA.CuArray{Tin,N}) where {
    Tout<:Union{Float32,Float16},
    Tin<:Union{Float32,Float16},
    N,
}
    size(out) == size(x) || throw(DimensionMismatch("cast requires identical shapes"))
    if Tout === Tin && out === x
        return out
    elseif Tout === Tin
        copyto!(out, x)
        return out
    end
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_cast_kernel!(out, x)
    return out
end

function _cuda_resize_bilinear_kernel!(out, x, scale_x, scale_y, align_corners::Bool)
    i = _cuda_operator_index()
    if i <= length(out)
        Wout, Hout, C, _ = size(out)
        ox, oy, c, bi = _cuda_spatial_index(i, Wout, Hout, C)
        x0, x1, tx = _cuda_resize_axis(ox, size(x, 1), Wout, scale_x, align_corners)
        y0, y1, ty = _cuda_resize_axis(oy, size(x, 2), Hout, scale_y, align_corners)
        @inbounds begin
            lo = _cuda_lerp(Float32(x[x0, y0, c, bi]), Float32(x[x1, y0, c, bi]), tx)
            hi = _cuda_lerp(Float32(x[x0, y1, c, bi]), Float32(x[x1, y1, c, bi]), tx)
            out[i] = eltype(out)(_cuda_lerp(lo, hi, ty))
        end
    end
    return nothing
end

function cuda_resize_bilinear!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4};
                               scale_x::Union{Nothing,Float32}=nothing,
                               scale_y::Union{Nothing,Float32}=nothing,
                               align_corners::Bool=false) where {T<:Union{Float32,Float16}}
    Win, Hin, C, B = size(x)
    Wout, Hout, Cout, Bout = size(out)
    (C, B) == (Cout, Bout) || throw(DimensionMismatch("resize must preserve channels and batch"))
    min(Win, Hin, Wout, Hout) > 0 || throw(ArgumentError("resize requires positive spatial sizes"))
    (scale_x === nothing || (isfinite(scale_x) && scale_x > 0.0f0)) || throw(ArgumentError("scale_x must be finite and positive"))
    (scale_y === nothing || (isfinite(scale_y) && scale_y > 0.0f0)) || throw(ArgumentError("scale_y must be finite and positive"))
    if scale_x === nothing && scale_y === nothing && (Win, Hin) == (Wout, Hout)
        copyto!(out, x)
        return out
    end
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_resize_bilinear_kernel!(
        out, x, scale_x, scale_y, align_corners
    )
    return out
end

function _cuda_channel_mean_kernel!(out, x, spatial::Int)
    i = _cuda_operator_index()
    if i <= length(out)
        bi, xy = divrem(i - 1, spatial)
        C = size(x, 3)
        first = bi * C * spatial + xy + 1
        total = 0.0f0
        @inbounds for c in 0:(C - 1)
            total += x[first + c * spatial]
        end
        @inbounds out[i] = total / Float32(C)
    end
    return nothing
end

@inline function _cuda_sum_block!(shared, thread::Int, partial::Float32)
    @inbounds shared[thread] = partial
    CUDA.sync_threads()
    step = _CUDA_OPERATOR_THREADS ÷ 2
    while step > 0
        if thread <= step
            @inbounds shared[thread] += shared[thread + step]
        end
        CUDA.sync_threads()
        step ÷= 2
    end
    return @inbounds shared[1]
end

function _cuda_instancenorm_gray_kernel!(out, x, spatial::Int, eps::Float32)
    # Each block reduces one image and keeps both statistics on the device.
    thread = Int(CUDA.threadIdx().x)
    first = (Int(CUDA.blockIdx().x) - 1) * spatial
    shared = CUDA.CuStaticSharedArray(Float32, _CUDA_OPERATOR_THREADS)
    total = 0.0f0
    @inbounds for i in thread:_CUDA_OPERATOR_THREADS:spatial
        total += x[first + i]
    end
    mean = _cuda_sum_block!(shared, thread, total) / Float32(spatial)
    CUDA.sync_threads() # All threads must read the mean before reusing shared memory.

    squared = 0.0f0
    @inbounds for i in thread:_CUDA_OPERATOR_THREADS:spatial
        centered = x[first + i] - mean
        squared += centered * centered
    end
    var = _cuda_sum_block!(shared, thread, squared) / Float32(spatial)
    inv_std = 1.0f0 / CUDA.sqrt(var + eps)
    @inbounds for i in thread:_CUDA_OPERATOR_THREADS:spatial
        out[first + i] = (x[first + i] - mean) * inv_std
    end
    return nothing
end

function cuda_channel_mean_instancenorm2d!(out::CUDA.CuArray{Float32,4}, x::CUDA.CuArray{Float32,4},
                                           tmp_mean::CUDA.CuArray{Float32,4}; eps::Float32=1.0f-5)
    W, H, C, B = size(x)
    W > 0 && H > 0 && C > 0 || throw(ArgumentError("normalization requires nonempty spatial and channel axes"))
    size(out) == size(tmp_mean) == (W, H, 1, B) || throw(DimensionMismatch("incorrect grayscale buffer shape"))
    B == 0 && return out
    spatial = W * H
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(tmp_mean), threads) _cuda_channel_mean_kernel!(tmp_mean, x, spatial)
    CUDA.@cuda threads=threads blocks=B _cuda_instancenorm_gray_kernel!(out, tmp_mean, spatial, eps)
    return out
end

function _cuda_avgpool4_kernel!(out, x)
    i = _cuda_operator_index()
    if i <= length(out)
        W, H, C, _ = size(out)
        ox, oy, c, bi = _cuda_spatial_index(i, W, H, C)
        total = 0.0f0
        @inbounds for dy in 1:4, dx in 1:4
            total += Float32(x[4 * ox + dx, 4 * oy + dy, c, bi])
        end
        @inbounds out[i] = eltype(out)(total / 16.0f0)
    end
    return nothing
end

function cuda_avgpool2d_4x4_s4!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4}) where {T<:Union{Float32,Float16}}
    W, H, C, B = size(x)
    size(out) == (W ÷ 4, H ÷ 4, C, B) || throw(DimensionMismatch("incorrect 4×4 average pool output shape"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_avgpool4_kernel!(out, x)
    return out
end

function _cuda_add_kernel!(out, a, b, c)
    i = _cuda_operator_index()
    if i <= length(out)
        @inbounds begin
            v = Float32(a[i]) + Float32(b[i])
            out[i] = eltype(out)(c === nothing ? v : v + Float32(c[i]))
        end
    end
    return nothing
end

function cuda_add!(out::CUDA.CuArray{T,4}, a::CUDA.CuArray{T,4}, b::CUDA.CuArray{T,4}) where {T<:Union{Float32,Float16}}
    size(out) == size(a) == size(b) || throw(DimensionMismatch("add requires identical shapes"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_add_kernel!(out, a, b, nothing)
    return out
end

function cuda_add3!(out::CUDA.CuArray{T,4}, a::CUDA.CuArray{T,4},
                    b::CUDA.CuArray{T,4}, c::CUDA.CuArray{T,4}) where {T<:Union{Float32,Float16}}
    size(out) == size(a) == size(b) == size(c) || throw(DimensionMismatch("add requires identical shapes"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_add_kernel!(out, a, b, c)
    return out
end

function _cuda_sigmoid_kernel!(x)
    i = _cuda_operator_index()
    if i <= length(x)
        @inbounds x[i] = 1.0f0 / (1.0f0 + exp(-x[i]))
    end
    return nothing
end

function cuda_sigmoid!(x::CUDA.CuArray{Float32,4})
    isempty(x) && return x
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(x), threads) _cuda_sigmoid_kernel!(x)
    return x
end

@inline function _cuda_l2_vector!(out, x, first::Int, stride::Int, n::Int, eps::Float32)
    squared = 0.0f0
    @inbounds for k in 0:(n - 1)
        v = x[first + k * stride]
        squared += v * v
    end
    denom = max(CUDA.sqrt(squared), eps)
    @inbounds for k in 0:(n - 1)
        i = first + k * stride
        out[i] = x[i] / denom
    end
    return nothing
end

function _cuda_l2_channels_kernel!(out, x, spatial::Int, pixels::Int, eps::Float32)
    i = _cuda_operator_index()
    if i <= pixels
        batch, xy = divrem(i - 1, spatial)
        C = size(x, 3)
        _cuda_l2_vector!(out, x, batch * spatial * C + xy + 1, spatial, C, eps)
    end
    return nothing
end

function cuda_l2_normalize_channels!(out::CUDA.CuArray{Float32,4}, x::CUDA.CuArray{Float32,4}; eps::Float32=1.0f-12)
    size(out) == size(x) || throw(DimensionMismatch("L2 normalization requires identical shapes"))
    isempty(out) && return out
    spatial = size(x, 1) * size(x, 2)
    pixels = spatial * size(x, 4)
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(pixels, threads) _cuda_l2_channels_kernel!(out, x, spatial, pixels, eps)
    return out
end

function _cuda_l2_cols_kernel!(out, x, eps::Float32)
    j = _cuda_operator_index()
    if j <= size(x, 2)
        D = size(x, 1)
        _cuda_l2_vector!(out, x, (j - 1) * D + 1, 1, D, eps)
    end
    return nothing
end

function cuda_l2_normalize_cols!(out::CUDA.DenseCuMatrix{Float32}, x::CUDA.DenseCuMatrix{Float32}; eps::Float32=1.0f-12)
    size(out) == size(x) || throw(DimensionMismatch("L2 normalization requires identical shapes"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(size(x, 2), threads) _cuda_l2_cols_kernel!(out, x, eps)
    return out
end

function _cuda_unshuffle_kernel!(out, x)
    i = _cuda_operator_index()
    if i <= length(x)
        W, H, _, _ = size(x)
        ox, oy, _, bi = _cuda_spatial_index(i, W, H, 1)
        cx, dx = divrem(ox, 8)
        cy, dy = divrem(oy, 8)
        @inbounds out[cx + 1, cy + 1, 1 + dx + 8 * dy, bi] = x[i]
    end
    return nothing
end

function cuda_pixel_unshuffle_8x8!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4}) where {T<:Union{Float32,Float16}}
    W, H, C, B = size(x)
    C == 1 && W % 8 == H % 8 == 0 || throw(DimensionMismatch("unshuffle requires one channel and spatial sizes divisible by 8"))
    size(out) == (W ÷ 8, H ÷ 8, 64, B) || throw(DimensionMismatch("incorrect unshuffle output shape"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(x), threads) _cuda_unshuffle_kernel!(out, x)
    return out
end

function _cuda_heatmap_kernel!(out, logits, cells::Int)
    i = _cuda_operator_index()
    if i <= cells
        W, H, _, _ = size(logits)
        cx, cy, _, bi = _cuda_spatial_index(i, W, H, 1)
        highest = -Inf32
        @inbounds for c in 1:65
            highest = max(highest, logits[cx + 1, cy + 1, c, bi])
        end
        total = 0.0f0
        @inbounds for c in 1:65
            total += exp(logits[cx + 1, cy + 1, c, bi] - highest)
        end
        @inbounds for dy in 0:7, dx in 0:7
            c = 1 + dx + 8 * dy
            out[8 * cx + dx + 1, 8 * cy + dy + 1, 1, bi] = exp(logits[cx + 1, cy + 1, c, bi] - highest) / total
        end
    end
    return nothing
end

function cuda_unpack_keypoint_heatmap!(out::CUDA.CuArray{Float32,4}, logits::CUDA.CuArray{Float32,4})
    W, H, C, B = size(logits)
    C == 65 || throw(DimensionMismatch("keypoint logits must have 65 channels"))
    size(out) == (8 * W, 8 * H, 1, B) || throw(DimensionMismatch("incorrect keypoint heatmap output shape"))
    isempty(out) && return out
    cells = W * H * B
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(cells, threads) _cuda_heatmap_kernel!(out, logits, cells)
    return out
end

@inline function _cuda_grid_value(x, ix::Int, iy::Int, c::Int, bi::Int)
    if 0 <= ix < size(x, 1) && 0 <= iy < size(x, 2)
        return @inbounds x[ix + 1, iy + 1, c, bi]
    end
    return 0.0f0
end

@inline function _cuda_grid_coord_oob(x, u::Float32, v::Float32, pad::Int)
    return !(isfinite(u) && isfinite(v)) ||
           u < -Float32(pad) || u > Float32(size(x, 1)) + Float32(pad - 1) ||
           v < -Float32(pad) || v > Float32(size(x, 2)) + Float32(pad - 1)
end

@inline function _cuda_grid_zero!(out, j::Int)
    @inbounds for c in axes(out, 1)
        out[c, j] = 0.0f0
    end
    return nothing
end

@inline function _cuda_grid_point!(out, x, j::Int, bi::Int, u::Float32, v::Float32, ::Val{:nearest})
    _cuda_grid_coord_oob(x, u, v, 2) && return _cuda_grid_zero!(out, j)
    # Base round on floating-point device values uses nearest-even.
    ix = unsafe_trunc(Int, round(u, RoundNearest))
    iy = unsafe_trunc(Int, round(v, RoundNearest))
    @inbounds for c in axes(out, 1)
        out[c, j] = _cuda_grid_value(x, ix, iy, c, bi)
    end
    return nothing
end

@inline function _cuda_grid_point!(out, x, j::Int, bi::Int, u::Float32, v::Float32, ::Val{:bilinear})
    _cuda_grid_coord_oob(x, u, v, 2) && return _cuda_grid_zero!(out, j)
    x0 = unsafe_trunc(Int, floor(u))
    y0 = unsafe_trunc(Int, floor(v))
    tx, ty = u - Float32(x0), v - Float32(y0)
    wx, wy = 1.0f0 - tx, 1.0f0 - ty
    @inbounds for c in axes(out, 1)
        out[c, j] = _cuda_grid_value(x, x0,     y0,     c, bi) * (wx * wy) +
                    _cuda_grid_value(x, x0 + 1, y0,     c, bi) * (tx * wy) +
                    _cuda_grid_value(x, x0,     y0 + 1, c, bi) * (wx * ty) +
                    _cuda_grid_value(x, x0 + 1, y0 + 1, c, bi) * (tx * ty)
    end
    return nothing
end

@inline function _cuda_cubic_weight(distance::Float32)
    s = abs(distance)
    a = -0.75f0
    if s < 1.0f0
        return ((a + 2.0f0) * s - (a + 3.0f0)) * s * s + 1.0f0
    elseif s < 2.0f0
        return ((a * s - 5.0f0 * a) * s + 8.0f0 * a) * s - 4.0f0 * a
    end
    return 0.0f0
end

@inline function _cuda_grid_point!(out, x, j::Int, bi::Int, u::Float32, v::Float32, ::Val{:bicubic})
    _cuda_grid_coord_oob(x, u, v, 3) && return _cuda_grid_zero!(out, j)
    x0 = unsafe_trunc(Int, floor(u))
    y0 = unsafe_trunc(Int, floor(v))
    tx, ty = u - Float32(x0), v - Float32(y0)
    wx = ntuple(i -> _cuda_cubic_weight(tx - Float32(i - 2)), Val(4))
    wy = ntuple(i -> _cuda_cubic_weight(ty - Float32(i - 2)), Val(4))
    @inbounds for c in axes(out, 1)
        value = 0.0f0
        for ky in 1:4
            row = 0.0f0
            for kx in 1:4
                row += _cuda_grid_value(x, x0 + kx - 2, y0 + ky - 2, c, bi) * wx[kx]
            end
            value += row * wy[ky]
        end
        out[c, j] = value
    end
    return nothing
end

function _cuda_grid_sample_kernel!(out, x, grid, bi::Int, mode::Val{M}, align_corners::Bool) where {M}
    j = _cuda_operator_index()
    if j <= size(grid, 2)
        W, H = Float32(size(x, 1)), Float32(size(x, 2))
        Wm1, Hm1 = Float32(size(x, 1) - 1), Float32(size(x, 2) - 1)
        @inbounds gx, gy = grid[1, j], grid[2, j]
        u = align_corners ? (size(x, 1) > 1 ? (gx + 1.0f0) * 0.5f0 * Wm1 : 0.0f0) :
                            ((gx + 1.0f0) * W - 1.0f0) * 0.5f0
        v = align_corners ? (size(x, 2) > 1 ? (gy + 1.0f0) * 0.5f0 * Hm1 : 0.0f0) :
                            ((gy + 1.0f0) * H - 1.0f0) * 0.5f0
        _cuda_grid_point!(out, x, j, bi, u, v, mode)
    end
    return nothing
end

function _cuda_launch_grid_sample!(out::CUDA.DenseCuMatrix{Float32}, x::CUDA.CuArray{Float32,4},
                                    grid::CUDA.DenseCuMatrix{Float32}, bi::Int, mode::Val{M},
                                    align_corners::Bool) where {M}
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(size(grid, 2), threads) _cuda_grid_sample_kernel!(
        out, x, grid, bi, mode, align_corners
    )
    return out
end

function cuda_grid_sample_2d!(out::CUDA.DenseCuMatrix{Float32}, x::CUDA.CuArray{Float32,4},
                              grid::CUDA.DenseCuMatrix{Float32}, batch_idx::Int;
                              mode::Symbol=:bilinear, align_corners::Bool=false)
    size(grid, 1) == 2 || throw(DimensionMismatch("sample grid must have two coordinate rows"))
    size(out) == (size(x, 3), size(grid, 2)) || throw(DimensionMismatch("incorrect grid sample output shape"))
    1 <= batch_idx <= size(x, 4) || throw(ArgumentError("sample batch index is out of bounds"))
    mode === :nearest && return _cuda_launch_grid_sample!(out, x, grid, batch_idx, Val(:nearest), align_corners)
    mode === :bilinear && return _cuda_launch_grid_sample!(out, x, grid, batch_idx, Val(:bilinear), align_corners)
    mode === :bicubic && return _cuda_launch_grid_sample!(out, x, grid, batch_idx, Val(:bicubic), align_corners)
    throw(ArgumentError("unsupported sampling mode $mode"))
end

function _cuda_maxpool2d_kernel!(out, x, kw::Int, kh::Int, sx::Int, sy::Int, px::Int, py::Int)
    i = _cuda_operator_index()
    if i <= length(out)
        Wout, Hout, C, _ = size(out)
        Win, Hin = size(x, 1), size(x, 2)
        ox, oy, c, bi = _cuda_spatial_index(i, Wout, Hout, C)
        x0 = ox * sx - px + 1
        y0 = oy * sy - py + 1
        xlo = max(1, x0)
        xhi = min(Win, x0 + kw - 1)
        ylo = max(1, y0)
        yhi = min(Hin, y0 + kh - 1)
        best = -Inf32
        @inbounds for iy in ylo:yhi, ix in xlo:xhi
            best = max(best, Float32(x[ix, iy, c, bi]))
        end
        @inbounds out[i] = eltype(out)(best)
    end
    return nothing
end

function cuda_maxpool2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4};
                         kernel::Tuple{Int,Int},
                         stride::Tuple{Int,Int} = kernel,
                         padding::Tuple{Int,Int} = (0, 0)) where {T<:Union{Float32,Float16}}
    Win, Hin, C, B = size(x)
    Wout, Hout = NeuralFeatures.conv2d_out_size(Win, Hin, kernel...; stride = stride, padding = padding)
    size(out) == (Wout, Hout, C, B) || throw(DimensionMismatch("incorrect maxpool output shape"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_maxpool2d_kernel!(
        out, x, kernel[1], kernel[2], stride[1], stride[2], padding[1], padding[2]
    )
    return out
end

function _cuda_bt601_gray_kernel!(out, x, spatial::Int)
    i = _cuda_operator_index()
    if i <= length(out)
        bi, xy = divrem(i - 1, spatial)
        base = bi * 3 * spatial + xy + 1
        @inbounds begin
            r = Float32(x[base])
            g = Float32(x[base + spatial])
            b = Float32(x[base + 2 * spatial])
            out[i] = eltype(out)(0.299f0 * r + 0.587f0 * g + 0.114f0 * b)
        end
    end
    return nothing
end

function cuda_rgb_to_bt601_gray!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{Float32,4}) where {T<:Union{Float32,Float16}}
    W, H, C, B = size(x)
    size(out) == (W, H, 1, B) || throw(DimensionMismatch("incorrect grayscale output shape"))
    isempty(out) && return out
    if C == 1
        return cuda_cast!(out, x)
    elseif C == 3
        spatial = W * H
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_bt601_gray_kernel!(out, x, spatial)
        return out
    else
        throw(DimensionMismatch("Expected 1 or 3 input channels, got $C"))
    end
end

function _cuda_gray_to_rgb_kernel!(out, x, spatial::Int)
    i = _cuda_operator_index()
    if i <= length(x)
        bi, xy = divrem(i - 1, spatial)
        v = eltype(out)(x[i])
        base = bi * 3 * spatial + xy + 1
        @inbounds begin
            out[base] = v
            out[base + spatial] = v
            out[base + 2 * spatial] = v
        end
    end
    return nothing
end

function cuda_grayscale_to_rgb!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{Float32,4}) where {T<:Union{Float32,Float16}}
    W, H, C, B = size(x)
    size(out) == (W, H, 3, B) || throw(DimensionMismatch("incorrect RGB output shape"))
    isempty(out) && return out
    if C == 3
        return cuda_cast!(out, x)
    elseif C == 1
        threads = _CUDA_OPERATOR_THREADS
        CUDA.@cuda threads=threads blocks=cld(length(x), threads) _cuda_gray_to_rgb_kernel!(out, x, W * H)
        return out
    else
        throw(DimensionMismatch("Expected 1 or 3 input channels, got $C"))
    end
end

function _cuda_avgpool2d_kernel!(out, x, kw::Int, kh::Int, sx::Int, sy::Int, px::Int, py::Int, count_include_pad::Bool)
    i = _cuda_operator_index()
    if i <= length(out)
        Wout, Hout, C, _ = size(out)
        Win, Hin = size(x, 1), size(x, 2)
        ox, oy, c, bi = _cuda_spatial_index(i, Wout, Hout, C)
        x0 = ox * sx - px + 1
        y0 = oy * sy - py + 1
        xlo = max(1, x0)
        xhi = min(Win, x0 + kw - 1)
        ylo = max(1, y0)
        yhi = min(Hin, y0 + kh - 1)
        total = 0.0f0
        @inbounds for iy in ylo:yhi, ix in xlo:xhi
            total += Float32(x[ix, iy, c, bi])
        end
        denom = count_include_pad ? Float32(kw * kh) : Float32(max(0, xhi - xlo + 1) * max(0, yhi - ylo + 1))
        @inbounds out[i] = eltype(out)(total / denom)
    end
    return nothing
end

function cuda_avgpool2d!(out::CUDA.CuArray{T,4}, x::CUDA.CuArray{T,4};
                        kernel::Tuple{Int,Int},
                        stride::Tuple{Int,Int} = kernel,
                        padding::Tuple{Int,Int} = (0, 0),
                        count_include_pad::Bool = true) where {T<:Union{Float32,Float16}}
    Win, Hin, C, B = size(x)
    Wout, Hout = NeuralFeatures.conv2d_out_size(Win, Hin, kernel...; stride = stride, padding = padding)
    size(out) == (Wout, Hout, C, B) || throw(DimensionMismatch("incorrect avgpool output shape"))
    isempty(out) && return out
    threads = _CUDA_OPERATOR_THREADS
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _cuda_avgpool2d_kernel!(
        out, x, kernel[1], kernel[2], stride[1], stride[2], padding[1], padding[2], count_include_pad
    )
    return out
end
