module NeuralFeaturesImageCoreExt

using ImageCore: ImageCore
using NeuralFeatures: NeuralFeatures

const _ImageCoreGray = AbstractMatrix{<:Union{ImageCore.AbstractGray,ImageCore.TransparentGray}}
const _ImageCoreRGB = AbstractMatrix{<:Union{ImageCore.AbstractRGB,ImageCore.TransparentRGB}}
const _ImageCoreMatrix = Union{_ImageCoreGray,_ImageCoreRGB}
const _NumericImage = Union{AbstractMatrix{<:Real},NeuralFeatures.ImageTensor}

function NeuralFeatures.encode_image(model::NeuralFeatures.PreparedModel{<:NeuralFeatures.AbstractImageMatcherSpec},
                                     image::_ImageCoreMatrix)
    return NeuralFeatures.encode_image(model, NeuralFeatures.ImageTensor(image))
end

"""
    ImageTensor(img::AbstractMatrix{<:Union{ImageCore.AbstractGray,ImageCore.TransparentGray}})

Convert a grayscale `ImageCore` matrix `(H, W)` into a `Float32` `:HW` [`NeuralFeatures.ImageTensor`](@ref).
"""
function NeuralFeatures.ImageTensor(img::_ImageCoreGray)
    h, w = size(img)
    buf = Matrix{Float32}(undef, h, w)
    @inbounds for (j, x) in enumerate(axes(img, 2)), (i, y) in enumerate(axes(img, 1))
        buf[i, j] = Float32(ImageCore.gray(img[y, x]))
    end
    return NeuralFeatures.ImageTensor(buf, :HW)
end

"""
    ImageTensor(img::AbstractMatrix{<:Union{ImageCore.AbstractRGB,ImageCore.TransparentRGB}})

Convert an RGB or RGBA `ImageCore` matrix `(H, W)` into a `Float32` `(H, W, 3)` `:HWC` [`NeuralFeatures.ImageTensor`](@ref).
"""
function NeuralFeatures.ImageTensor(img::_ImageCoreRGB)
    h, w = size(img)
    buf = Array{Float32,3}(undef, h, w, 3)
    @inbounds for (j, x) in enumerate(axes(img, 2)), (i, y) in enumerate(axes(img, 1))
        px = img[y, x]
        buf[i, j, 1] = Float32(ImageCore.red(px))
        buf[i, j, 2] = Float32(ImageCore.green(px))
        buf[i, j, 3] = Float32(ImageCore.blue(px))
    end
    return NeuralFeatures.ImageTensor(buf, :HWC)
end

function NeuralFeatures.extract(extractor::NeuralFeatures.PreparedModel{<:NeuralFeatures.AbstractExtractorSpec},
                                 image::_ImageCoreMatrix)
    return NeuralFeatures.extract(extractor, NeuralFeatures.ImageTensor(image))
end

function NeuralFeatures.extract!(ws::NeuralFeatures.AbstractWorkspace,
                                  extractor::NeuralFeatures.PreparedModel{<:NeuralFeatures.AbstractExtractorSpec},
                                  image::_ImageCoreMatrix)
    return NeuralFeatures.extract!(ws, extractor, NeuralFeatures.ImageTensor(image))
end

function NeuralFeatures.extract!(out::NeuralFeatures.Features, ws::NeuralFeatures.AbstractWorkspace,
                                  extractor::NeuralFeatures.PreparedModel{<:NeuralFeatures.AbstractExtractorSpec},
                                  image::_ImageCoreMatrix)
    return NeuralFeatures.extract!(out, ws, extractor, NeuralFeatures.ImageTensor(image))
end

function NeuralFeatures.match_images(matcher::NeuralFeatures.PreparedModel, a::_ImageCoreMatrix, b::_ImageCoreMatrix)
    return NeuralFeatures.match_images(matcher, NeuralFeatures.ImageTensor(a), NeuralFeatures.ImageTensor(b))
end

function NeuralFeatures.match_images(matcher::NeuralFeatures.PreparedModel, a::_ImageCoreMatrix, b::_NumericImage)
    return NeuralFeatures.match_images(matcher, NeuralFeatures.ImageTensor(a), b)
end

function NeuralFeatures.match_images(matcher::NeuralFeatures.PreparedModel, a::_NumericImage, b::_ImageCoreMatrix)
    return NeuralFeatures.match_images(matcher, a, NeuralFeatures.ImageTensor(b))
end

function NeuralFeatures.match_images!(ws::NeuralFeatures.AbstractWorkspace, matcher::NeuralFeatures.PreparedModel,
                                      a::_ImageCoreMatrix, b::_ImageCoreMatrix)
    return NeuralFeatures.match_images!(ws, matcher, NeuralFeatures.ImageTensor(a), NeuralFeatures.ImageTensor(b))
end

function NeuralFeatures.match_images!(ws::NeuralFeatures.AbstractWorkspace, matcher::NeuralFeatures.PreparedModel,
                                      a::_ImageCoreMatrix, b::_NumericImage)
    return NeuralFeatures.match_images!(ws, matcher, NeuralFeatures.ImageTensor(a), b)
end

function NeuralFeatures.match_images!(ws::NeuralFeatures.AbstractWorkspace, matcher::NeuralFeatures.PreparedModel,
                                      a::_NumericImage, b::_ImageCoreMatrix)
    return NeuralFeatures.match_images!(ws, matcher, a, NeuralFeatures.ImageTensor(b))
end

end
