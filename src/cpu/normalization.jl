function _instancenorm_planes!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                               γ::Vector{Float32}, β::Vector{Float32}, eps::Float32)
    W, H, C, _ = size(x)
    spatial = W * H
    spatial_count = Float32(spatial)
    @inbounds for plane in lo:hi
        c = mod(plane - 1, C) + 1
        pixels = ((plane - 1) * spatial + 1):(plane * spatial)
        total = 0.0f0
        for i in pixels
            total += x[i]
        end
        mean = total / spatial_count
        squared = 0.0f0
        for i in pixels
            centered = x[i] - mean
            squared += centered * centered
        end
        var = squared / spatial_count
        inv_std = 1.0f0 / sqrt(var + eps)
        gain = isempty(γ) ? 1.0f0 : γ[c]
        bias = isempty(β) ? 0.0f0 : β[c]
        @simd for i in pixels
            out[i] = ((x[i] - mean) * inv_std) * gain + bias
        end
    end
    return nothing
end

const _INSTANCENORM_NO_AFFINE = Float32[]
const _INSTANCENORM_PLANES = _CPUStaticRows(_instancenorm_planes!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(_INSTANCENORM_NO_AFFINE),
     Ref(_INSTANCENORM_NO_AFFINE), Ref(1.0f-5)))

function instancenorm2d!(out::Array{Float32,4}, x::Array{Float32,4};
                         eps::Float32=1.0f-5, γ::Union{Nothing,Vector{Float32}}=nothing,
                         β::Union{Nothing,Vector{Float32}}=nothing)
    size(out) == size(x) || throw(DimensionMismatch("instance normalization requires identical shapes"))
    W, H, C, B = size(x)
    W > 0 && H > 0 || throw(ArgumentError("instance normalization requires nonempty spatial axes"))
    _check_channel_vector(γ, C, "scale")
    _check_channel_vector(β, C, "shift")
    gain = γ === nothing ? _INSTANCENORM_NO_AFFINE : γ
    bias = β === nothing ? _INSTANCENORM_NO_AFFINE : β
    _cpu_rows!(_INSTANCENORM_PLANES, C * B, length(x) >= 32_768, out, x, gain, bias, eps)
    return out
end

function batchnorm2d!(out::Array{Float32,4}, x::Array{Float32,4},
                      mean::Vector{Float32}, var::Vector{Float32};
                      γ::Union{Nothing,Vector{Float32}}=nothing,
                      β::Union{Nothing,Vector{Float32}}=nothing, eps::Float32=1.0f-5)
    size(out) == size(x) || throw(DimensionMismatch("batch normalization requires identical shapes"))
    W, H, C, B = size(x)
    _check_bn_vectors(C, mean, var, γ, β)
    @inbounds for c in 1:C
        center = mean[c]
        inv_std = 1.0f0 / sqrt(var[c] + eps)
        gain = γ === nothing ? 1.0f0 : γ[c]
        bias = β === nothing ? 0.0f0 : β[c]
        for bi in 1:B, oy in 1:H, ox in 1:W
            out[ox, oy, c, bi] = ((x[ox, oy, c, bi] - center) * inv_std) * gain + bias
        end
    end
    return out
end

function batchnorm1d!(out::Matrix{Float32}, x::Matrix{Float32},
                      mean::Vector{Float32}, var::Vector{Float32};
                      γ::Union{Nothing,Vector{Float32}}=nothing,
                      β::Union{Nothing,Vector{Float32}}=nothing, eps::Float32=1.0f-5)
    size(out) == size(x) || throw(DimensionMismatch("batch normalization requires identical shapes"))
    C, N = size(x)
    _check_bn_vectors(C, mean, var, γ, β)
    @inbounds for c in 1:C
        center = mean[c]
        inv_std = 1.0f0 / sqrt(var[c] + eps)
        gain = γ === nothing ? 1.0f0 : γ[c]
        bias = β === nothing ? 0.0f0 : β[c]
        for j in 1:N
            out[c, j] = ((x[c, j] - center) * inv_std) * gain + bias
        end
    end
    return out
end

function _l2_channel_rows!(lo::Int, hi::Int, out::Array{Float32,4}, x::Array{Float32,4},
                           eps::Float32, separate::Bool)
    W, H, C, _ = size(x)
    @inbounds for row in lo:hi
        b0, y0 = divrem(row - 1, H)
        bi, oy = b0 + 1, y0 + 1
        if separate
            # Borrow the destination's first channel until the last division.
            for ox in 1:W
                out[ox, oy, 1, bi] = 0.0f0
            end
            for c in 1:C
                @simd ivdep for ox in 1:W
                    v = x[ox, oy, c, bi]
                    out[ox, oy, 1, bi] += v * v
                end
            end
            @simd for ox in 1:W
                out[ox, oy, 1, bi] = max(sqrt(out[ox, oy, 1, bi]), eps)
            end
            for c in C:-1:1
                @simd ivdep for ox in 1:W
                    out[ox, oy, c, bi] = x[ox, oy, c, bi] / out[ox, oy, 1, bi]
                end
            end
        else
            for ox in 1:W
                squared = 0.0f0
                for c in 1:C
                    v = x[ox, oy, c, bi]
                    squared += v * v
                end
                denominator = max(sqrt(squared), eps)
                for c in 1:C
                    out[ox, oy, c, bi] = x[ox, oy, c, bi] / denominator
                end
            end
        end
    end
    return nothing
end

const _L2_CHANNEL_ROWS = _CPUStaticRows(_l2_channel_rows!,
    (Ref(_CPU_EMPTY_IMAGE), Ref(_CPU_EMPTY_IMAGE), Ref(1.0f-12), Ref(false)))

function l2_normalize_channels!(out::Array{Float32,4}, x::Array{Float32,4}; eps::Float32=1.0f-12)
    size(out) == size(x) || throw(DimensionMismatch("L2 normalization requires identical shapes"))
    isempty(x) && return out
    _cpu_rows!(_L2_CHANNEL_ROWS, size(x, 2) * size(x, 4), length(x) >= 16_384,
               out, x, eps, !Base.mightalias(out, x))
    return out
end

function l2_normalize_cols!(out::Matrix{Float32}, x::Matrix{Float32}; eps::Float32=1.0f-12)
    size(out) == size(x) || throw(DimensionMismatch("L2 normalization requires identical shapes"))
    C, N = size(x)
    @inbounds for j in 1:N
        squared = 0.0f0
        for c in 1:C
            v = x[c, j]
            squared += v * v
        end
        denominator = max(sqrt(squared), eps)
        for c in 1:C
            out[c, j] = x[c, j] / denominator
        end
    end
    return out
end
