using JET
using Test
using NeuralFeatures

const ST = NeuralFeatures.SafeTensors

function _write_jet_fixture(path::String)
    header = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]}}"
    hdr_bytes = Vector{UInt8}(codeunits(header))
    data = collect(reinterpret(UInt8, Float32[1, 2, 3, 4, 5, 6]))
    open(path, "w") do io
        write(io, htol(UInt64(length(hdr_bytes))))
        write(io, hdr_bytes)
        write(io, data)
    end
end

@noinline function _run_jet_safetensors(dir::String)
    fpath = joinpath(dir, "jet_fixture.safetensors")
    _write_jet_fixture(fpath)

    JET.@test_call target_modules=(NeuralFeatures,) ST.load_safetensors(fpath)
    sf = ST.load_safetensors(fpath)
    JET.@test_call target_modules=(NeuralFeatures,) ST.tensor_info(sf, "w")
    JET.@test_opt target_modules=(NeuralFeatures,) ST.tensor_info(sf, "w")
    JET.@test_call target_modules=(NeuralFeatures,) ST.read_tensor(sf, "w")
    JET.@test_call target_modules=(NeuralFeatures,) ST.view_tensor(sf, "w")
    return nothing
end

@testset "Independent JET Static Analysis" begin
    @testset "API & Workspace Type Stability / Optimization" begin
        ws = NeuralFeatures.CPUWorkspace(64)
        W = Float32[1 0; 0 1]
        X = Float32[2 3; 4 5]
        Y = zeros(Float32, 2, 2)
        gray = zeros(Float32, 16, 16)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.InferenceContext(NeuralFeatures.CPU(); precision = NeuralFeatures.FP32())

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.ImageTensor(gray)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.ImageTensor(gray)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.checkpoint_info(:xfeat)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.checkpoint_info(:xfeat)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._linear_project!(Y, W, X)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._linear_project!(Y, W, X)

        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures._with_lease(w -> w.capacity, ws)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures._with_lease(w -> w.capacity, ws)

        al = NeuralFeatures.ALIKED()
        lg = NeuralFeatures.LightGlue(:aliked)
        JET.@test_call target_modules=(NeuralFeatures,) NeuralFeatures.FeaturePipeline(al, lg)
        JET.@test_opt target_modules=(NeuralFeatures,) NeuralFeatures.FeaturePipeline(al, lg)
    end

    @testset "SafeTensors Reader JET Analysis" begin
        mktempdir() do dir
            try
                _run_jet_safetensors(dir)
            finally
                GC.gc()
            end
        end
    end
end
