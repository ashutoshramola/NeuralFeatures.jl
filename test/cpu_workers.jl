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
        foreach(notify, team.wake)
        Libc.systemsleep(0.01)
        @test team.pending[] == 0
        NeuralFeatures._cpu_rows!(team, 64, true, out, open, -2)
        @test all(==(-2), out) && team.pending[] == 0
    end
end

# Two lanes on one thread would run one after the other.
function _cpu_workers_record!(lo, hi, thread)
    for i in lo:hi
        thread[i] = Threads.threadid()
    end
    return nothing
end

@testset "CPU workers called from any thread" begin
    if Threads.threadpoolsize() == 1
        _record_skip!("CPU workers called from any thread", "needs more than one Julia thread")
    else
        lanes = Threads.threadpoolsize()
        team = NeuralFeatures._CPUStaticRows(_cpu_workers_record!, (Ref(Int[]),))
        NeuralFeatures._cpu_rows!(team, lanes, true, zeros(Int, lanes))
        # Without an interactive pool thread 1 works only for its own calls, see the next test set.
        spare = Threads.threadpoolsize(:interactive) == 0 ? 1 : 0
        width = [caller == 1 ? lanes : lanes - spare for caller in 1:lanes]
        seen = [zeros(Int, width[caller]) for caller in 1:lanes]
        few = [zeros(Int, min(2, width[caller])) for caller in 1:lanes]
        callers = zeros(Int, lanes)
        for caller in 1:lanes
            task = Task() do
                callers[caller] = Threads.threadid()
                NeuralFeatures._cpu_rows!(team, length(seen[caller]), true, seen[caller])
                NeuralFeatures._cpu_rows!(team, length(few[caller]), true, few[caller])
            end
            ccall(:jl_set_task_tid, Cint, (Any, Cint), task, Threads.threadpoolsize(:interactive) + caller - 1)
            wait(schedule(task))
        end
        @test allunique(callers)
        @test all(allunique, seen)
        @test all(allunique, few)
        @test all(caller -> callers[caller] in seen[caller] && callers[caller] in few[caller], 1:lanes)

        # A failing lane surfaces from every caller and leaves the team usable.
        failing = NeuralFeatures._CPUStaticRows((lo, hi, bad) -> lo <= bad <= hi ? error("lane failure") : nothing, (Ref(0),))
        for bad in 1:lanes
            task = Threads.@spawn try
                NeuralFeatures._cpu_rows!(failing, lanes, true, bad)
                nothing
            catch err
                err
            end
            @test fetch(task) == ErrorException("lane failure")
            @test NeuralFeatures._cpu_rows!(failing, lanes, true, 0) === nothing
            @test failing.pending[] == 0
        end
    end
end

# Julia delivers Ctrl-C to whatever runs on thread 1. Without an interactive pool that is a worker
# thread, and an interrupt would end a worker idling there, so that the next call never returned.
@testset "CPU workers without an interactive thread" begin
    code = raw"""
        using NeuralFeatures
        record!(lo, hi, thread) = (for i in lo:hi; thread[i] = Threads.threadid(); end; nothing)
        team = NeuralFeatures._CPUStaticRows(record!, (Ref(Int[]),))
        function threads_used(caller)
            thread = zeros(Int, 64)
            task = Task(() -> NeuralFeatures._cpu_rows!(team, 64, true, thread))
            ccall(:jl_set_task_tid, Cint, (Any, Cint), task, caller - 1)
            wait(schedule(task))
            return sort!(unique(thread))
        end
        Threads.threadpoolsize(:interactive) == 0 || error("unexpected interactive thread")
        threads_used(1) == [1, 2, 3] || error("a call from thread 1 must use every thread")
        idle = team.wake[1].notify
        lock(() -> notify(idle, InterruptException(); error = true), idle)
        sleep(0.05)
        for caller in (2, 3, 1, 2)
            expected = caller == 1 ? [1, 2, 3] : [2, 3]
            threads_used(caller) == expected || error("wrong threads for caller $caller")
        end
        """
    process = run(`$(Base.julia_cmd()) --startup-file=no --threads=3,0 --project=$(Base.active_project()) -e $code`,
                  devnull, stdout, stderr; wait = false)
    finished = timedwait(() -> process_exited(process), 120.0) === :ok
    finished || kill(process, Base.SIGKILL)
    @test finished && success(process)
end
