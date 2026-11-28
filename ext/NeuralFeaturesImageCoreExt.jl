module NeuralFeaturesImageCoreExt

using ImageCore: ImageCore
using NeuralFeatures: NeuralFeatures

"""
    ImageTensor(img::AbstractMatrix{<:ImageCore.Gray})

Convert a grayscale `ImageCore` matrix `(H, W)` into a `Float32` `:HW` [`NeuralFeatures.ImageTensor`](@ref).
"""
function NeuralFeatures.ImageTensor(img::AbstractMatrix{<:ImageCore.Gray})
    h, w = size(img)
    buf = Matrix{Float32}(undef, h, w)
    @inbounds for j in 1:w, i in 1:h
        buf[i, j] = Float32(ImageCore.gray(img[i, j]))
    end
    return NeuralFeatures.ImageTensor(buf, :HW)
end

"""
    ImageTensor(img::AbstractMatrix{<:ImageCore.AbstractRGB})

Convert an RGB `ImageCore` matrix `(H, W)` into a `Float32` `(H, W, 3)` `:HWC` [`NeuralFeatures.ImageTensor`](@ref).
"""
function NeuralFeatures.ImageTensor(img::AbstractMatrix{<:ImageCore.AbstractRGB})
    h, w = size(img)
    buf = Array{Float32,3}(undef, h, w, 3)
    @inbounds for j in 1:w, i in 1:h
        px = img[i, j]
        buf[i, j, 1] = Float32(ImageCore.red(px))
        buf[i, j, 2] = Float32(ImageCore.green(px))
        buf[i, j, 3] = Float32(ImageCore.blue(px))
    end
    return NeuralFeatures.ImageTensor(buf, :HWC)
end

end
