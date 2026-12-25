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

    # _CPUStaticRows failure-recovery and reset
    calls = Threads.Atomic{Int}(0)
    chunks = Threads.Atomic{Int}(0)
    team = NeuralFeatures._CPUStaticRows(
        (lo, hi, ref) -> (Threads.atomic_add!(chunks, 1); Threads.atomic_add!(ref, hi - lo + 1); nothing), (Ref(calls),))
    failing_starter(t, lane, wake, gen, cancelled) =
        lane == 2 ? error("simulated worker failure") : NeuralFeatures._cpu_pin_row_worker!(t, lane, wake, gen, cancelled)
    if Threads.threadpoolsize() > 1
        @test_throws Exception NeuralFeatures._cpu_start_rows!(team, failing_starter)
        @test isempty(team.wake)
    else
        @test !NeuralFeatures._cpu_start_rows!(team, failing_starter)
    end
    NeuralFeatures._cpu_rows!(team, 16, true, calls)
    @test calls[] == 16
    @test chunks[] == min(16, Threads.threadpoolsize())
    @test length(team.wake) == (Threads.threadpoolsize() > 1 ? Threads.threadpoolsize() : 0)
    NeuralFeatures._cpu_reset_rows!(team)
    @test isempty(team.wake) && team.lanes == 0 && team.pending[] == 0

    # Loading the package clears every worker team, since precompilation may have saved a started one
    teams = filter(x -> x isa NeuralFeatures._CPUStaticRows,
                   [getglobal(NeuralFeatures, name) for name in names(NeuralFeatures; all = true) if isdefined(NeuralFeatures, name)])
    @test length(teams) >= 11
    foreach(t -> t.epoch += 1, teams)
    NeuralFeatures.__init__()
    @test all(t -> t.epoch == 0 && isempty(t.wake), teams)

    # FeaturePipelineWorkspace lease exclusivity
    pipe_ws = NeuralFeatures.FeaturePipelineWorkspace(NeuralFeatures.CPUWorkspace(16), nothing, Threads.Atomic{Bool}(false))
    @test NeuralFeatures._with_pipeline_lease(_ -> 99, pipe_ws) == 99
    @test_throws ErrorException NeuralFeatures._with_pipeline_lease(pipe_ws) do w
        NeuralFeatures._with_pipeline_lease(_ -> 0, w)
    end
    @test !pipe_ws.in_use[]
end
