# Speed and memory of every model on CPU and CUDA, and a comparison of two such records.
#
# The script measures the `NeuralFeatures` of the active project, which need not contain it.
# Every case runs in a fresh process, so first calls include compilation, peak memory belongs
# to one case, and a crash loses one case only.

const WORKER = get(ARGS, 1, "") in ("worker-info", "worker-import", "worker-case")
const WITH_CUDA = WORKER && ARGS[2] == "cuda"

# Nothing may be loaded before this point: shared dependencies are part of the import time.
const IMPORT_START = time_ns()
if WITH_CUDA
    using CUDA
    using cuDNN
end
if WORKER
    using NeuralFeatures
    const NF = NeuralFeatures
end
const IMPORT_MS = (time_ns() - IMPORT_START) * 1e-6

using LinearAlgebra
using Statistics

const USAGE = """
Usage:
  julia --project=<env> -t4 architecture_v2.jl run OUT.tsv [options]
  julia --project=<env> architecture_v2.jl list [options]
  julia architecture_v2.jl compare OLD.tsv NEW.tsv      (OLD and NEW may be comma-separated lists)

Options:
  --device cpu|cuda     one device only
  --size 640x480|320x240
                        one image size only (RoMa's internal resolution is halved at 320x240)
  --case A,B            only cases matching A or B: parts of a case name, such as `roma`,
                        `xfeat/cuda` or `loftr/cuda/mixed/640x480`
  --skip A,B            leave these out, for example `roma/cpu`
  --budget SECONDS      sampling time per case after warm-up (default 10)
  --min-samples N       samples taken even when over budget (default 5; at most 3 for RoMa on CPU)
  --repeat N            processes per case (default 1); figures are medians over them. Use 3 or more
                        to judge first calls, which happen once per process
  --fixtures DIR        checkpoints and images (default: NEURALFEATURES_FIXTURES, or
                        test/fixtures/downloads of the repository holding this script)

`run` exits with 1 if a case failed or nothing was measured, `compare` if anything was flagged.
"""

const SIZES = ("640x480", "320x240")

# Name => checkpoint files (extractor before matcher), specification, and entry point. The
# specification is a function because NeuralFeatures is loaded in worker processes only.
const MODELS = [
    "xfeat" => (["xfeat"], _ -> NF.XFeat(), :extract),
    "xfeat-mnn" => (["xfeat"], _ -> NF.FeaturePipeline(NF.XFeat(), NF.MutualNearestNeighbors()), :match),
    "xfeatstar" => (["xfeat"], _ -> NF.XFeatStar(), :match),
    "xfeatstar-encode" => (["xfeat"], _ -> NF.XFeatStar(), :encode), # dense extraction alone
    "superpoint" => (["superpoint"], _ -> NF.SuperPoint(), :extract),
    "aliked" => (["aliked_n16"], _ -> NF.ALIKED(), :extract),
    "superpoint-lightglue" => (["superpoint", "lightglue_superpoint"],
        _ -> NF.FeaturePipeline(NF.SuperPoint(), NF.LightGlue(:superpoint)), :match),
    "aliked-lightglue" => (["aliked_n16", "lightglue_aliked"],
        _ -> NF.FeaturePipeline(NF.ALIKED(), NF.LightGlue(:aliked)), :match),
    "loftr" => (["loftr_outdoor"], _ -> NF.LoFTR(), :match),
    "tinyroma" => (["tiny_roma_v1_outdoor"], _ -> NF.TinyRoMa(), :match),
    "roma" => (["roma_outdoor"],
        small -> small ? NF.RoMa(; coarse_size = (280, 280), upsample_size = (432, 432)) : NF.RoMa(), :match),
]

const COLUMNS = [
    "case", "status", "median_ms", "p95_ms", "min_ms", "samples", "first_ms", "setup_ms",
    "host_bytes", "gpu_bytes", "gpu_peak_bytes", "host_peak_rss_bytes",
    "count", "checksum", "stats", "repeatable", "note",
]

const Row = Dict{String,String}

# ---------------------------------------------------------------------------- worker side

fnv1a(bytes, h::UInt64 = 0xcbf29ce484222325) = foldl((h, b) -> (h ⊻ b) * 0x00000100000001b3, bytes; init = h)

function git_output(dir::AbstractString, args...)
    try
        return readchomp(pipeline(`git --no-optional-locks -C $dir $args`; stderr = devnull))
    catch
        return nothing
    end
end

function source_hash(root::AbstractString)
    files = ["Project.toml"]
    for top in ("src", "ext"), (dir, _, names) in walkdir(joinpath(root, top)), name in names
        push!(files, replace(relpath(joinpath(dir, name), root), '\\' => '/'))
    end
    h = fnv1a(UInt8[])
    for file in sort!(files)
        text = replace(read(joinpath(root, file), String), "\r\n" => "\n")
        h = fnv1a(codeunits(text), fnv1a(codeunits(file), h))
    end
    return string(h; base = 16, pad = 16)
end

emit(kind, fields...) = println("@", kind, '\t', join(fields, '\t'))

function worker_info()
    root = pkgdir(NeuralFeatures)
    # A prefix means that the package only sits somewhere inside another repository.
    commit = git_output(root, "rev-parse", "--show-prefix") == "" ? git_output(root, "rev-parse", "HEAD") : nothing
    changes = commit === nothing ? "" : git_output(root, "status", "--porcelain", "--", "src", "ext", "Project.toml")
    emit("meta", "commit", something(commit, "unknown") * (isempty(something(changes, "")) ? "" : "+modified"))
    emit("meta", "source_hash", source_hash(root))
    emit("meta", "neuralfeatures", pkgversion(NeuralFeatures))
    emit("meta", "julia", VERSION)
    emit("meta", "threads", Threads.nthreads())
    emit("meta", "blas_threads", BLAS.get_num_threads())
    emit("meta", "cpu", strip(Sys.cpu_info()[1].model))
    if WITH_CUDA
        emit("meta", "cuda_jl", pkgversion(CUDA))
        emit("meta", "cudnn_jl", pkgversion(cuDNN))
        usable = CUDA.functional() && cuDNN.functional()
        emit("meta", "cuda_usable", usable)
        if usable
            emit("meta", "gpu", CUDA.name(CUDA.device()))
            emit("meta", "gpu_free_mib_at_start", CUDA.free_memory() ÷ 2^20)
            emit("meta", "driver", nvidia_driver())
            emit("meta", "driver_cuda", CUDA.driver_version())
            emit("meta", "cuda_runtime", CUDA.runtime_version())
            emit("meta", "cudnn_library", cuDNN.version())
        end
    end
    return nothing
end

function nvidia_driver()
    try
        return first(split(readchomp(`nvidia-smi --query-gpu=driver_version --format=csv,noheader`), '\n'))
    catch
        return "unknown"
    end
end

"""First available image pair as `(W, H, 3, 1)` arrays in `[0, 1]` at 640x480, and its name."""
function load_pair(fixtures::AbstractString)
    for (file, name_a, name_b) in (
        (joinpath("real_images", "real_photos.safetensors"), "sc_a", "sc_b"),
        ("phase5_bench_suite.safetensors", "p_01_img_a", "p_01_img_b"),
    )
        path = joinpath(fixtures, file)
        isfile(path) || continue
        sf = NF.SafeTensors.load_safetensors(path)
        # Stored as (H, W, 3) row-major, read as (3, W, H).
        read_whcb(name) = reshape(permutedims(NF.SafeTensors.read_tensor(sf, name)::Array{Float32,3}, (2, 3, 1)), 640, 480, 3, 1)
        return read_whcb(name_a), read_whcb(name_b), "$(basename(file)):$name_a,$name_b"
    end
    a = Array{Float32,4}(undef, 640, 480, 3, 1)
    for c in 1:3, y in 1:480, x in 1:640
        v = 0.35f0 * sin(0.13f0 * x + 0.08f0 * y) + 0.25f0 * cos(0.27f0 * x - 0.19f0 * y) +
            0.2f0 * sin(0.002f0 * ((x - 256)^2 + (y - 240)^2))
        a[x, y, c, 1] = clamp(0.5f0 + 0.35f0 * v - 0.03f0 * c, 0.0f0, 1.0f0)
    end
    return a, circshift(a, (-6, 4, 0, 0)), "synthetic"
end

halve(a::Array{Float32,4}) =
    (a[1:2:end, 1:2:end, :, :] .+ a[2:2:end, 1:2:end, :, :] .+ a[1:2:end, 2:2:end, :, :] .+ a[2:2:end, 2:2:end, :, :]) ./ 4

function inference_call(entry::Symbol, model, a, b)
    if entry === :encode
        return () -> NF.encode_image(model, a) # has no workspace form
    end
    ws = NF.workspace(model; height = size(a.data, 2), width = size(a.data, 1))
    return entry === :extract ? (() -> NF.extract!(ws, model, a)) : (() -> NF.match_images!(ws, model, a, b))
end

function prepare_model(spec, context, paths)
    checkpoint_path = !(spec isa NF.FeaturePipeline) ? only(paths) :
                      length(paths) == 1 ? (extractor = paths[1],) : (extractor = paths[1], matcher = paths[2])
    return NF.prepare(spec; context, checkpoint_path)
end

"""Number of results, bit-exact checksum, and mean and deviation of each output array."""
function fingerprint(result)
    source = hasproperty(result, :data) ? result.data : result # EncodedImage wraps its arrays
    fields = [getfield(source, i) for i in 1:nfields(source)]
    arrays = [Array(x) for x in fields if x isa AbstractArray]
    h = fnv1a(UInt8[])
    stats = String[]
    for x in arrays
        h = fnv1a(reinterpret(UInt8, vec(x)), fnv1a(codeunits(string(size(x))), h))
        wide = Float64.(x)
        push!(stats, isempty(x) ? "empty" : string(round(mean(wide); sigdigits = 7), ':', round(std(wide; corrected = false); sigdigits = 7)))
    end
    n = if hasproperty(source, :scores)
        length(source.scores)
    elseif hasproperty(source, :confidence)
        count(>(0.5f0), Array(source.confidence)) # dense warps have a fixed size
    else
        size(first(arrays), 2)
    end
    return n, string(h; base = 16, pad = 16), join(stats, ' ')
end

function sample!(times, i, f::F, slot, sync::S) where {F,S}
    t0 = time_ns()
    slot[] = f()
    sync()
    times[i] = (time_ns() - t0) * 1e-6
    return nothing
end

function warm_samples(f::F, slot, sync::S, budget::Float64, min_samples::Int, warmup::Int) where {F,S}
    times = Vector{Float64}(undef, 2000)
    bytes = Vector{Int}(undef, 2000)
    warm_end = time_ns() + 1e8 * budget
    i = 0
    while i < warmup || (warmup > 0 && time_ns() < warm_end)
        i += 1
        @allocated sample!(times, 1, f, slot, sync)
    end
    GC.gc()
    n = 0
    sample_end = time_ns() + 1e9 * budget
    while n < length(times) && (n < min_samples || time_ns() < sample_end)
        n += 1
        bytes[n] = @allocated sample!(times, n, f, slot, sync)
    end
    return resize!(times, n), resize!(bytes, n)
end

if WITH_CUDA
    # Evaluated late because the macro only exists once CUDA is loaded.
    @eval gpu_allocated(f) = CUDA.@allocated f()
end

"""
GPU bytes allocated by one warm call, and the most pool memory in use during it (weights,
workspace, inputs and the previous result included). Garbage is collected first, so the peak
does not depend on when older results were freed.
"""
function gpu_memory(f, slot, sync)
    core = parentmodule(CUDA.CuArray)
    GC.gc(true)
    CUDA.reclaim()
    CUDA.synchronize()
    pool = core.pool_create(CUDA.device())
    pool === nothing && return gpu_allocated(() -> (slot[] = f(); sync())), "NA"
    core.attribute!(pool, core.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0)) # resets it to the current use
    bytes = gpu_allocated(() -> (slot[] = f(); sync()))
    return bytes, Int(core.attribute(UInt64, pool, core.MEMPOOL_ATTR_USED_MEM_HIGH))
end

function worker_case(name::AbstractString, fixtures::AbstractString, budget::Float64, min_samples::Int)
    model, device, precision, size_name = split(name, '/')
    small = size_name == "320x240"
    a, b, _ = load_pair(fixtures)
    small && ((a, b) = (halve(a), halve(b)))
    if WITH_CUDA
        CUDA.allowscalar(false)
        a, b = CUDA.CuArray(a), CUDA.CuArray(b)
    end
    context = NF.InferenceContext(WITH_CUDA ? NF.CUDABackend(; device = 0) : NF.CPU();
        precision = precision == "mixed" ? NF.MixedPrecision(NF.FP16(), NF.FP32()) : NF.FP32())
    sync = WITH_CUDA ? CUDA.synchronize : Returns(nothing)

    files, make_spec, entry = Dict(MODELS)[model]
    spec = make_spec(small)
    note = model == "roma" ? "internal $(join(spec.coarse_size, 'x')) then $(join(spec.upsample_size, 'x'))" : ""

    t0 = time_ns()
    prepared = prepare_model(spec, context, joinpath.(fixtures, files .* ".safetensors"))
    f = inference_call(entry, prepared, NF.ImageTensor(a, :WHCB), NF.ImageTensor(b, :WHCB))
    sync()
    setup_ms = (time_ns() - t0) * 1e-6

    # The dynamic call keeps compilation inside the timed region.
    t0 = time_ns()
    result = Base.invokelatest(f)
    sync()
    first_ms = (time_ns() - t0) * 1e-6
    first_print = fingerprint(result)

    slow = model == "roma" && device == "cpu"
    slot = Ref{typeof(result)}(result)
    times, bytes = warm_samples(f, slot, sync, budget, slow ? min(min_samples, 3) : min_samples, slow ? 0 : 2)
    last_print = fingerprint(slot[])
    gpu_bytes, gpu_peak = WITH_CUDA ? gpu_memory(f, slot, sync) : ("NA", "NA")

    ms(x) = round(x; digits = 4)
    emit("row", name, "OK", ms(median(times)), ms(quantile(times, 0.95)), ms(minimum(times)), length(times),
        ms(first_ms), ms(setup_ms), round(Int, median(bytes)), gpu_bytes, gpu_peak, Int(Sys.maxrss()),
        last_print..., first_print == last_print ? "yes" : "no", note)
    return nothing
end

# ---------------------------------------------------------------------------- parent side

function all_cases()
    cases = ["import/cpu", "import/cuda"]
    for (model, _) in MODELS, (device, precision) in (("cpu", "fp32"), ("cuda", "fp32"), ("cuda", "mixed")), size_name in SIZES
        push!(cases, join((model, device, precision, size_name), '/'))
    end
    return cases
end

matches(name, pattern) = issubset(split(pattern, '/'), split(name, '/'))

function parse_options(args)
    opts = Dict("device" => "", "size" => "", "case" => "", "skip" => "", "budget" => "10", "min-samples" => "5", "repeat" => "1",
        "fixtures" => get(ENV, "NEURALFEATURES_FIXTURES", joinpath(@__DIR__, "..", "test", "fixtures", "downloads")))
    positional = String[]
    i = 1
    while i <= length(args)
        if startswith(args[i], "--")
            key = args[i][3:end]
            haskey(opts, key) || error("unknown option --$key\n\n$USAGE")
            i < length(args) || error("--$key needs a value")
            opts[key] = args[i + 1]
            i += 2
        else
            push!(positional, args[i])
            i += 1
        end
    end
    opts["device"] in ("", "cpu", "cuda") || error("--device must be cpu or cuda")
    opts["size"] in ("", SIZES...) || error("--size must be one of $(join(SIZES, ", "))")
    return positional, opts
end

function select_cases(opts)
    cases = all_cases()
    list(key) = split(opts[key], ','; keepempty = false)
    for pattern in vcat(list("case"), list("skip"))
        any(name -> matches(name, pattern), cases) || error("`$pattern` matches no case; see `list`")
    end
    isempty(opts["case"]) || filter!(name -> any(p -> matches(name, p), list("case")), cases)
    filter!(name -> !any(p -> matches(name, p), list("skip")), cases)
    isempty(opts["device"]) || filter!(name -> matches(name, opts["device"]), cases)
    isempty(opts["size"]) || filter!(name -> startswith(name, "import/") || matches(name, opts["size"]), cases)
    isempty(cases) && error("the options select no case")
    return cases
end

"""Run this script as a worker. Return the tab-separated fields of its `@` lines and its success."""
function run_worker(args...)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
        --threads=$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive)) $(@__FILE__) $args`
    out = IOBuffer()
    process = run(pipeline(ignorestatus(cmd); stdout = out))
    records = Vector{String}[]
    for line in eachline(seekstart(out))
        startswith(line, '@') ? push!(records, split(line[2:end], '\t')) : println(line)
    end
    return records, success(process)
end

make_row(name, status, note) = merge(Row(c => "NA" for c in COLUMNS), Row("case" => name, "status" => status, "note" => note))

function import_row(name, budget::Float64)
    device = split(name, '/')[2]
    times = Float64[]
    start = time()
    # The information worker has already filled the precompile and disk caches.
    while length(times) < 3 || (length(times) < 10 && time() - start < budget)
        records, ok = run_worker("worker-import", device)
        ok || return make_row(name, "FAILED", "import failed, see the error above")
        push!(times, parse(Float64, records[end][2]))
    end
    row = make_row(name, "OK", device == "cuda" ? "CUDA, cuDNN and NeuralFeatures" : "NeuralFeatures")
    ms(x) = string(round(x; digits = 4))
    return merge!(row, Row("median_ms" => ms(median(times)), "p95_ms" => ms(quantile(times, 0.95)),
        "min_ms" => ms(minimum(times)), "samples" => string(length(times))))
end

"""Combine the rows of several processes that ran the same case."""
function merge_rows(rows)
    row = copy(rows[1])
    for key in ("median_ms", "p95_ms", "first_ms", "setup_ms", "host_bytes", "gpu_bytes", "gpu_peak_bytes", "host_peak_rss_bytes")
        row[key] == "NA" && continue
        value = median(number.(rows, key))
        row[key] = endswith(key, "_ms") ? string(round(value; digits = 4)) : string(round(Int, value))
    end
    row["min_ms"] = string(minimum(number.(rows, "min_ms")))
    row["samples"] = string(sum(parse.(Int, getindex.(rows, "samples"))))
    all(r -> r["repeatable"] == "yes" && r["checksum"] == row["checksum"], rows) || (row["repeatable"] = "no")
    return row
end

cuda_installed() = all(name -> Base.find_package(name) !== nothing, ("CUDA", "cuDNN"))

function measure(name, fixtures, cuda_problem, budget, min_samples, repeats)
    parts = split(name, '/')
    device = parts[2]
    # Importing needs the packages, not a working GPU.
    ready = device == "cpu" || cuda_problem === nothing || parts[1] == "import" && cuda_installed()
    ready || return make_row(name, "SKIPPED", cuda_problem)
    parts[1] == "import" && return import_row(name, budget)
    files = first(Dict(MODELS)[parts[1]]) .* ".safetensors"
    missing_files = filter(f -> !isfile(joinpath(fixtures, f)), files)
    isempty(missing_files) || return make_row(name, "SKIPPED", "missing checkpoint $(join(missing_files, ", "))")
    rows = Row[]
    for _ in 1:repeats
        records, ok = run_worker("worker-case", device, name, fixtures, budget, min_samples)
        ok && !isempty(records) || return make_row(name, "FAILED", "worker failed, see the error above")
        push!(rows, Row(zip(COLUMNS, records[end][2:end])))
    end
    return merge_rows(rows)
end

number(row, key) = something(tryparse(Float64, row[key]), NaN)
mib(row, key) = isnan(number(row, key)) ? "-" : string(round(number(row, key) / 2^20; digits = 3))
shown(row, key; digits = 2) = isnan(number(row, key)) ? "-" : string(round(number(row, key); digits))

function print_row(row)
    if row["status"] != "OK"
        println(rpad(row["case"], 40), row["status"], ": ", row["note"])
    else
        println(rpad(row["case"], 40), lpad(shown(row, "median_ms"), 10), lpad(shown(row, "p95_ms"), 10), lpad(shown(row, "min_ms"), 10),
            lpad(row["samples"], 6), lpad(shown(row, "first_ms"; digits = 0), 10), lpad(mib(row, "host_bytes"), 11),
            lpad(mib(row, "gpu_bytes"), 10), lpad(mib(row, "gpu_peak_bytes"), 11), lpad(replace(row["count"], "NA" => "-"), 8),
            row["repeatable"] == "no" ? "  results differ between calls or processes" : "")
    end
    flush(stdout)
end

function run_benchmarks(args)
    positional, opts = parse_options(args)
    length(positional) == 1 || error("`run` needs one output path\n\n$USAGE")
    out = positional[1]
    ispath(out) && error("$out already exists")
    cases = select_cases(opts)
    budget = parse(Float64, opts["budget"])
    min_samples = parse(Int, opts["min-samples"])
    repeats = parse(Int, opts["repeat"])
    budget >= 0 && min_samples >= 1 && repeats >= 1 ||
        error("--budget must not be negative, --min-samples and --repeat must be positive")
    fixtures = abspath(opts["fixtures"])
    isdir(fixtures) || println("WARNING: fixture directory not found, every model will be skipped")
    Base.find_package("NeuralFeatures") === nothing && error("the active project does not provide NeuralFeatures")

    wants_cuda = any(name -> matches(name, "cuda"), cases)
    has_cuda = cuda_installed()
    records, ok = run_worker("worker-info", wants_cuda && has_cuda ? "cuda" : "cpu", fixtures)
    ok || error("NeuralFeatures$(wants_cuda && has_cuda ? " with CUDA" : "") failed to load, see the error above")
    meta = [r[2] => r[3] for r in records]
    push!(meta, "budget_s" => string(budget), "min_samples" => string(min_samples), "repeat" => string(repeats))
    cuda_problem = !has_cuda ? "CUDA and cuDNN are not in the active project" :
                   get(Dict(meta), "cuda_usable", "true") != "true" ? "CUDA or cuDNN is not functional" : nothing

    mkpath(dirname(abspath(out)))
    rows = Row[]
    open(out, "w") do io
        for (key, value) in meta
            println(io, "# ", key, '\t', value)
            println(rpad(key, 24), value)
        end
        println(io, join(COLUMNS, '\t'))
        flush(io)
        println("\n", rpad("case", 40), lpad("median ms", 10), lpad("p95 ms", 10), lpad("min ms", 10), lpad("n", 6), lpad("first ms", 10),
            lpad("host MiB", 11), lpad("GPU MiB", 10), lpad("GPU peak", 11), lpad("count", 8))
        for name in cases
            row = measure(name, fixtures, cuda_problem, budget, min_samples, repeats)
            push!(rows, row)
            println(io, join((row[c] for c in COLUMNS), '\t'))
            flush(io)
            print_row(row)
        end
    end
    tally(status) = count(r -> r["status"] == status, rows)
    println("\n", tally("OK"), " measured, ", tally("SKIPPED"), " SKIPPED, ", tally("FAILED"), " FAILED")
    return tally("FAILED") == 0 && tally("OK") > 0
end

function read_record(paths::AbstractString)
    meta = Dict{String,String}()
    rows = Dict{String,Row}()
    order = String[]
    for path in split(paths, ',')
        columns = String[]
        for line in eachline(path)
            fields = split(line, '\t')
            if startswith(line, "# ")
                key = fields[1][3:end]
                haskey(meta, key) && meta[key] != fields[2] && key != "gpu_free_mib_at_start" &&
                    println("WARNING: the parts of one record differ in $key: $(meta[key]) and $(fields[2])")
                meta[key] = fields[2]
            elseif isempty(columns)
                columns = String.(fields)
            else
                row = Row(zip(columns, fields))
                name = row["case"]
                haskey(rows, name) ? println("WARNING: $name occurs twice, using the last one") : push!(order, name)
                rows[name] = row
            end
        end
    end
    return meta, rows, order
end

"""Largest relative difference between two `stats` columns."""
function stats_change(a::AbstractString, b::AbstractString)
    x, y = split(a, (' ', ':')), split(b, (' ', ':'))
    length(x) == length(y) || return Inf
    change(p, q) = p == q ? 0.0 : (u = tryparse(Float64, p); v = tryparse(Float64, q);
        u === nothing || v === nothing || isnan(u) || isnan(v) ? Inf : abs(u - v) / max(abs(u), abs(v)))
    return maximum(change.(x, y))
end

function compare_rows(old, new)
    flags = String[]
    ratio(key) = number(new, key) / number(old, key)
    for (key, limit, label) in (("median_ms", 1.05, "MEDIAN"), ("p95_ms", 1.10, "P95"), ("first_ms", 1.10, "FIRST"), ("gpu_peak_bytes", 1.05, "GPU-PEAK"))
        ratio(key) > limit && push!(flags, label)
    end
    for (key, label) in (("host_bytes", "HOST-ALLOC"), ("gpu_bytes", "GPU-ALLOC"))
        number(old, key) == 0 && number(new, key) > 0 && push!(flags, "$label 0->$(new[key])")
    end
    if old["checksum"] != new["checksum"]
        unstable = "no" in (old["repeatable"], new["repeatable"]) ? ", varies within a record" : ""
        change = stats_change(old["stats"], new["stats"])
        push!(flags, old["count"] != new["count"] ? "RESULT count $(old["count"])->$(new["count"])$unstable" :
                     "RESULT $(change == 0 ? "bits only" : "stats by $(round(change; sigdigits = 2))")$unstable")
    end
    return ratio, flags
end

function compare(args)
    length(args) == 2 || error("`compare` needs two records\n\n$USAGE")
    (old_meta, old_rows, order), (new_meta, new_rows, new_order) = read_record.(args)
    for key in sort!(collect(union(keys(old_meta), keys(new_meta))))
        a, b = get(old_meta, key, "-"), get(new_meta, key, "-")
        a == b && continue
        expected = key in ("commit", "source_hash", "neuralfeatures", "gpu_free_mib_at_start")
        println(expected ? "" : "WARNING, different conditions: ", rpad(key, 24), a, " -> ", b)
    end
    cell(x) = lpad(isnan(x) ? "-" : string(round(x; digits = 3)), 9)
    println("\nRatios are new / old; below 1 is better.\n", rpad("case", 40), join(lpad.(("median", "p95", "min", "first", "GPU peak"), 9)),
        lpad("samples", 11), lpad("host bytes", 26), "  flags")
    flagged = skipped = 0
    for name in union(order, new_order)
        old, new = get(old_rows, name, nothing), get(new_rows, name, nothing)
        status(row) = row === nothing ? "absent" : row["status"]
        if status(old) != "OK" || status(new) != "OK"
            lost = status(new) == "FAILED" || status(old) == "OK" && status(new) == "SKIPPED"
            lost ? (flagged += 1) : (skipped += 1)
            println(rpad(name, 40), "not compared: old ", status(old), ", new ", status(new), lost ? "  NOT-MEASURED" : "")
            continue
        end
        ratio, flags = compare_rows(old, new)
        flagged += !isempty(flags)
        println(rpad(name, 40), join(cell(ratio(k)) for k in ("median_ms", "p95_ms", "min_ms", "first_ms", "gpu_peak_bytes")),
            lpad(old["samples"] * "/" * new["samples"], 11), lpad(old["host_bytes"] == "NA" ? "-" : old["host_bytes"] * "->" * new["host_bytes"], 26), "  ", join(flags, "; "))
    end
    println("\n", flagged, " case(s) flagged, ", skipped, " not compared.")
    return flagged == 0
end

function main(args)
    mode = get(args, 1, "")
    if mode == "worker-import"
        emit("import", IMPORT_MS)
    elseif mode == "worker-info"
        worker_info()
        a, b, name = load_pair(args[3])
        emit("meta", "images", name * " " * string(fnv1a(reinterpret(UInt8, vec(b)), fnv1a(reinterpret(UInt8, vec(a)))); base = 16, pad = 16))
    elseif mode == "worker-case"
        Base.invokelatest(worker_case, args[3], args[4], parse(Float64, args[5]), parse(Int, args[6]))
    elseif mode == "run"
        run_benchmarks(args[2:end]) || exit(1)
    elseif mode == "list"
        foreach(println, select_cases(parse_options(args[2:end])[2]))
    elseif mode == "compare"
        compare(args[2:end]) || exit(1)
    else
        print(USAGE)
        mode in ("", "help", "--help", "-h") || exit(1)
    end
    return nothing
end

main(ARGS)
