# An exception thrown into a caller that is waiting for its workers must surface only after
# every lane has finished, and must not affect later calls on the same team.

function _cpu_workers_fill!(lo, hi, out, gate, value)
    if lo > 1
        while !gate[]
            GC.safepoint()
            ccall(:jl_cpu_pause, Cvoid, ())
        end
        value == 0 && error("worker failure")
    end
    for i in lo:hi
        out[i] = value
    end
    return nothing
end

_cpu_workers_team() =
    NeuralFeatures._CPUStaticRows(_cpu_workers_fill!, (Ref(Int[]), Ref(Threads.Atomic{Bool}(true)), Ref(0)))

# Run one call as a task on this thread, throwing into it while it is parked, after its wake-up
# is queued, or both. Nothing here yields between the queued wake-up and the throw, so the task
# cannot start in between.
function _cpu_workers_interrupted(team, value; parked = nothing, queued = nothing)
    out = zeros(Int, 64)
    gate = Threads.Atomic{Bool}(false)
    task = @async NeuralFeatures._cpu_rows!(team, 64, true, out, gate, value)
    yield()
    early = istaskdone(task)
    if parked !== nothing && !early
        schedule(task, parked; error = true)
        yield()
        early = istaskdone(task)
    end
    gate[] = true
    if queued !== nothing && !early
        while team.pending[] != 0
            GC.safepoint()
            ccall(:jl_cpu_pause, Cvoid, ())
        end
        Libc.systemsleep(0.002)
        schedule(task, queued; error = true)
    end
    finished = timedwait(() -> istaskdone(task), 10.0; pollint = 0.001) === :ok
    return (; early, finished, error = finished && istaskfailed(task) ? task.result : nothing, out)
end

@testset "CPU worker interrupts" begin
    if Threads.threadpoolsize() == 1
        _record_skip!("CPU worker interrupts", "needs more than one Julia thread")
    else
        team = _cpu_workers_team()
        open = Threads.Atomic{Bool}(true)
        out = zeros(Int, 64)
        NeuralFeatures._cpu_rows!(team, 64, true, out, open, 1)
        @test all(==(1), out) && !isempty(team.wake)

        value = 1
        for _ in 1:5, (parked, queued) in (
            (InterruptException(), nothing),
            (nothing, InterruptException()),
            (InterruptException(), ErrorException("second")),
            (ErrorException("cancelled"), nothing),
        )
            value += 1
            r = _cpu_workers_interrupted(team, value; parked, queued)
            @test !r.early
            @test r.finished
            r.finished || break
            @test r.error === something(parked, queued)
            @test all(==(value), r.out)

            # The next calls must be complete and must not see anything left over.
            for _ in 1:2
                value += 1
                NeuralFeatures._cpu_rows!(team, 64, true, out, open, value)
                @test all(==(value), out)
            end
        end

        # A worker error surfaces once and does not leak into the next call.
        @test_throws ErrorException("worker failure") NeuralFeatures._cpu_rows!(team, 64, true, out, open, 0)
        NeuralFeatures._cpu_rows!(team, 64, true, out, open, -1)
        @test all(==(-1), out)

        # A repeated wake-up does not run a lane again.
        foreach(notify, team.wake[2:end])
        Libc.systemsleep(0.01)
        @test team.pending[] == 0
        NeuralFeatures._cpu_rows!(team, 64, true, out, open, -2)
        @test all(==(-2), out) && team.pending[] == 0
    end
end
