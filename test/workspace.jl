@testset "CPUWorkspace & Lease Exclusivity" begin
    ws = NeuralFeatures.CPUWorkspace(128)
    @test ws.capacity == 128
    @test length(ws.scratch) == 128
    @test !ws.in_use[]
    @test_throws ArgumentError NeuralFeatures.CPUWorkspace(-1)

    res = NeuralFeatures._with_lease(ws) do w
        @test w.in_use[]
        @test_throws ErrorException NeuralFeatures._acquire_lease!(w)
        42
    end
    @test res == 42
    @test !ws.in_use[]

    # Lease must be released cleanly even when an exception occurs inside the callback
    @test_throws ErrorException NeuralFeatures._with_lease(ws) do _
        error("simulated failure")
    end
    @test !ws.in_use[]

    # Verify internal LinearAlgebra helper
    W = Float32[1 2; 3 4]
    X = Float32[5 6; 7 8]
    Y = zeros(Float32, 2, 2)
    NeuralFeatures._linear_project!(Y, W, X)
    @test Y ≈ W * X
end
