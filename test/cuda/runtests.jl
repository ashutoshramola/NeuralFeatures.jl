using Test
using CUDA
using cuDNN
using ImageCore
using NeuralFeatures

@testset "NeuralFeaturesCUDAExt Smoke Tests" begin
    @test CUDA.functional()
    @test cuDNN.functional()
    @test NeuralFeatures._cuda_available()
    @test Base.get_extension(NeuralFeatures, :NeuralFeaturesCUDAExt) !== nothing
    @test Base.get_extension(NeuralFeatures, :NeuralFeaturesImageCoreExt) !== nothing

    info = NeuralFeatures._cuda_smoke_test(; device = 0)
    @info "CUDA smoke test telemetry" info...
    @test info.conv_rel_err < 1.0f-5
    @test info.conv_max_err < 5.0f-5
    @test info.gemm_max_err < 1.0f-5
    @test info.kernel_max_err == 0.0f0
    @test info.stream_max_err == 0.0f0

    # Verify ImageCore extension + CUDA allowscalar(false) coexistence
    img = fill(ImageCore.RGB{ImageCore.N0f8}(0.25, 0.5, 0.75), 8, 8)
    it = NeuralFeatures.ImageTensor(img)
    @test it.layout === :HWC
    @test size(it.data) == (8, 8, 3)

    # Verify reverse extension load order in a fresh subprocess
    proj = @__DIR__
    cmd = `$(Base.julia_cmd()) --project=$proj -e 'using NeuralFeatures; @assert !NeuralFeatures._cuda_available(); using CUDA, cuDNN; @assert NeuralFeatures._cuda_available(); info = NeuralFeatures._cuda_smoke_test(); @assert info.conv_rel_err < 1f-5 && info.conv_max_err < 5f-5'`
    @test success(cmd)
end
