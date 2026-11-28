function instancenorm2d!(out::Array{Float32,4}, x::Array{Float32,4};
                         eps::Float32=1.0f-5, γ::Union{Nothing,Vector{Float32}}=nothing,
                         β::Union{Nothing,Vector{Float32}}=nothing)
    size(out) == size(x) || throw(DimensionMismatch("instance normalization requires identical shapes"))
    W, H, C, B = size(x)
    W > 0 && H > 0 || throw(ArgumentError("instance normalization requires nonempty spatial axes"))
    _check_channel_vector(γ, C, "scale")
    _check_channel_vector(β, C, "shift")
    spatial_count = Float32(W * H)

    @inbounds for bi in 1:B, c in 1:C
        total = 0.0f0
        for oy in 1:H, ox in 1:W
            total += x[ox, oy, c, bi]
        end
        mean = total / spatial_count
        squared = 0.0f0
        for oy in 1:H, ox in 1:W
            centered = x[ox, oy, c, bi] - mean
            squared += centered * centered
        end
        var = squared / spatial_count
        inv_std = 1.0f0 / sqrt(var + eps)
        gain = γ === nothing ? 1.0f0 : γ[c]
        bias = β === nothing ? 0.0f0 : β[c]
        for oy in 1:H, ox in 1:W
            out[ox, oy, c, bi] = ((x[ox, oy, c, bi] - mean) * inv_std) * gain + bias
        end
    end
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

function l2_normalize_channels!(out::Array{Float32,4}, x::Array{Float32,4}; eps::Float32=1.0f-12)
    size(out) == size(x) || throw(DimensionMismatch("L2 normalization requires identical shapes"))
    W, H, C, B = size(x)
    @inbounds for bi in 1:B, oy in 1:H, ox in 1:W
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
