module NeuralFeaturesCUDAExt

using CUDA: CUDA
using cuDNN: cuDNN
using LinearAlgebra: LinearAlgebra
using NeuralFeatures: NeuralFeatures

include("execution.jl")
include("convolution.jl")
include("spatial.jl")
include("selection.jl")
include("transformer.jl")
include("deform_conv.jl")
include("loftr_ops.jl")
include("dense_warp.jl")
include("geometry.jl")
include("tiny_roma_ops.jl")
include("roma_ops.jl")
include("xfeat.jl")
include("superpoint.jl")
include("lightglue.jl")
include("aliked.jl")
include("loftr.jl")
include("tiny_roma.jl")
include("roma.jl")
include("adaptive.jl")
include("multiscale.jl")
include("cache.jl")

end
