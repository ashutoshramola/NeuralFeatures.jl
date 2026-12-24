using Aqua
using ImageCore
using Random
using Test
using NeuralFeatures

@testset "NeuralFeatures.jl" begin
    @testset "Aqua.jl" begin
        Aqua.test_all(NeuralFeatures)
    end

    @testset "Public Docstrings" begin
        for sym in names(NeuralFeatures; all = false, imported = false)
            @test Base.Docs.hasdoc(NeuralFeatures, sym)
        end
        if isdefined(Base, :ispublic)
            for sym in names(NeuralFeatures; all = true, imported = false)
                if Base.ispublic(NeuralFeatures, sym)
                    @test Base.Docs.hasdoc(NeuralFeatures, sym)
                end
            end
        end
    end

    include("test_helpers.jl")
    include("api.jl")
    include("workspace.jl")
    include("cpu_workers.jl")
    include("safetensors.jl")
    include("operators.jl")
    include("xfeat_parity.jl")
    include("superpoint_parity.jl")
    include("lightglue_parity.jl")
    include("aliked_ops.jl")
    include("aliked_parity.jl")
    include("loftr_ops.jl")
    include("loftr_parity.jl")
    include("tiny_roma_ops.jl")
    include("tiny_roma_parity.jl")
    include("roma_ops.jl")
    include("roma_parity.jl")
    include("geometry.jl")
    include("adaptive_pipeline.jl")
    include("phase5_features.jl")
    include("checkpoint_inference.jl")
    _report_skipped_suites()
end
