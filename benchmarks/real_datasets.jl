using CUDA
using cuDNN
using NeuralFeatures
using Random
using Statistics

const NF = NeuralFeatures
const LA = NF.LinearAlgebra
const ST = NF.SafeTensors

function print_usage()
    println("""
    Usage:
      julia --project=benchmarks benchmarks/real_datasets.jl --smoke [--cpu-only | --cuda-only]
      julia --project=benchmarks benchmarks/real_datasets.jl --hpatches <hpatches_root> [--max-pairs N] [--cpu-only | --cuda-only]
      julia --project=benchmarks benchmarks/real_datasets.jl --pose-csv <manifest.csv> [--zero-based-intrinsics] [--max-pairs N] [--cpu-only | --cuda-only]
      julia --project=benchmarks benchmarks/real_datasets.jl --bundle <suite.safetensors> [--max-pairs N] [--cpu-only | --cuda-only]

    Note: `--max-pairs N` caps pairs per task category (homography and pose independently when loading `--bundle`).
    """)
end

function _pnm_next_token(io::IO)
    buf = UInt8[]
    while !eof(io)
        b = read(io, UInt8)
        if b == UInt8('#')
            while !eof(io) && read(io, UInt8) != UInt8('\n')
            end
        elseif b in (UInt8(' '), UInt8('\t'), UInt8('\r'), UInt8('\n'))
            isempty(buf) || break
        else
            push!(buf, b)
        end
    end
    isempty(buf) && error("Unexpected EOF while parsing PNM header")
    return String(buf)
end

"""Read binary PGM (`P5`) or PPM (`P6`) image into `(H, W, 3)` `Float32` in `[0, 1]`."""
function read_pnm_rgb(path::AbstractString)::Array{Float32,3}
    open(path, "r") do io
        magic = _pnm_next_token(io)
        (magic == "P5" || magic == "P6") || error("Unsupported PNM format '$magic' in $path (expected binary P5 or P6)")
        width = parse(Int, _pnm_next_token(io))
        height = parse(Int, _pnm_next_token(io))
        maxval = parse(Int, _pnm_next_token(io))
        (width > 0 && height > 0 && 1 <= maxval <= 65535) || error("Invalid PNM dimensions/maxval in $path")
        channels = magic == "P5" ? 1 : 3
        npix = width * height * channels
        out = Array{Float32,3}(undef, height, width, 3)
        inv_max = 1.0f0 / Float32(maxval)

        if maxval <= 255
            raw = Vector{UInt8}(undef, npix)
            read!(io, raw)
            if channels == 1
                @inbounds for y in 1:height, x in 1:width
                    v = Float32(raw[(y - 1) * width + x]) * inv_max
                    out[y, x, 1] = v
                    out[y, x, 2] = v
                    out[y, x, 3] = v
                end
            else
                @inbounds for y in 1:height, x in 1:width
                    base = 3 * ((y - 1) * width + (x - 1))
                    out[y, x, 1] = Float32(raw[base + 1]) * inv_max
                    out[y, x, 2] = Float32(raw[base + 2]) * inv_max
                    out[y, x, 3] = Float32(raw[base + 3]) * inv_max
                end
            end
        else
            raw = Vector{UInt16}(undef, npix)
            read!(io, raw)
            if channels == 1
                @inbounds for y in 1:height, x in 1:width
                    v = Float32(ntoh(raw[(y - 1) * width + x])) * inv_max
                    out[y, x, 1] = v
                    out[y, x, 2] = v
                    out[y, x, 3] = v
                end
            else
                @inbounds for y in 1:height, x in 1:width
                    base = 3 * ((y - 1) * width + (x - 1))
                    out[y, x, 1] = Float32(ntoh(raw[base + 1])) * inv_max
                    out[y, x, 2] = Float32(ntoh(raw[base + 2])) * inv_max
                    out[y, x, 3] = Float32(ntoh(raw[base + 3])) * inv_max
                end
            end
        end
        return out
    end
end

function _read_hpatches_homography_1based(path::AbstractString)::Matrix{Float64}
    vals = Float64[]
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        for tok in split(s)
            push!(vals, parse(Float64, tok))
        end
    end
    length(vals) == 9 || error("Expected 9 entries in homography $path, got $(length(vals))")
    H0 = [vals[1] vals[2] vals[3]; vals[4] vals[5] vals[6]; vals[7] vals[8] vals[9]]
    # HPatches uses 0-based top-left origin; NeuralFeatures uses 1-based (1, 1) origin.
    T = [1.0 0.0 1.0; 0.0 1.0 1.0; 0.0 0.0 1.0]
    Tinv = [1.0 0.0 -1.0; 0.0 1.0 -1.0; 0.0 0.0 1.0]
    return T * H0 * Tinv
end

function load_hpatches_pairs(root::AbstractString; max_pairs::Int = typemax(Int))
    isdir(root) || error("HPatches directory not found: $root")
    seqs = sort([d for d in readdir(root) if isdir(joinpath(root, d)) && (startswith(d, "v_") || startswith(d, "i_"))])
    pairs = NamedTuple[]
    for seq in seqs
        seq_dir = joinpath(root, seq)
        ref_path = isfile(joinpath(seq_dir, "1.ppm")) ? joinpath(seq_dir, "1.ppm") : joinpath(seq_dir, "1.pgm")
        isfile(ref_path) || continue
        img_a = read_pnm_rgb(ref_path)
        for k in 2:6
            target_path = isfile(joinpath(seq_dir, "$k.ppm")) ? joinpath(seq_dir, "$k.ppm") : joinpath(seq_dir, "$k.pgm")
            h_path = joinpath(seq_dir, "H_1_$k")
            (isfile(target_path) && isfile(h_path)) || continue
            push!(pairs, (
                img_a = img_a,
                img_b = read_pnm_rgb(target_path),
                H_gt = _read_hpatches_homography_1based(h_path),
            ))
            length(pairs) >= max_pairs && return pairs
        end
    end
    isempty(pairs) && error("No valid v_*/i_* HPatches sequence pairs found under $root")
    return pairs
end

function load_pose_csv_pairs(csv_path::AbstractString; zero_based_intrinsics::Bool = false, max_pairs::Int = typemax(Int))
    isfile(csv_path) || error("Pose manifest CSV not found: $csv_path")
    base_dir = dirname(abspath(csv_path))
    lines = [strip(l) for l in readlines(csv_path) if !isempty(strip(l)) && !startswith(strip(l), '#')]
    length(lines) >= 2 || error("Pose CSV $csv_path must contain a header row and at least one pair row")
    cols = Dict(strip(name) => idx for (idx, name) in enumerate(split(lines[1], ',')))
    required = (
        "img_a", "img_b",
        "fx_a", "fy_a", "cx_a", "cy_a",
        "fx_b", "fy_b", "cx_b", "cy_b",
        "r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33",
        "tx", "ty", "tz",
    )
    for col in required
        haskey(cols, col) || error("Missing required CSV column '$col' in $csv_path")
    end
    pairs = NamedTuple[]
    c_off = zero_based_intrinsics ? 1.0 : 0.0
    for row_line in lines[2:end]
        fields = strip.(split(row_line, ','))
        length(fields) >= length(required) || continue
        f(name) = parse(Float64, fields[cols[name]])
        p_a = isabspath(fields[cols["img_a"]]) ? fields[cols["img_a"]] : joinpath(base_dir, fields[cols["img_a"]])
        p_b = isabspath(fields[cols["img_b"]]) ? fields[cols["img_b"]] : joinpath(base_dir, fields[cols["img_b"]])
        K_a = [f("fx_a") 0.0 (f("cx_a") + c_off); 0.0 f("fy_a") (f("cy_a") + c_off); 0.0 0.0 1.0]
        K_b = [f("fx_b") 0.0 (f("cx_b") + c_off); 0.0 f("fy_b") (f("cy_b") + c_off); 0.0 0.0 1.0]
        R_gt = [f("r11") f("r12") f("r13"); f("r21") f("r22") f("r23"); f("r31") f("r32") f("r33")]
        t_gt = [f("tx"), f("ty"), f("tz")]
        push!(pairs, (img_a = read_pnm_rgb(p_a), img_b = read_pnm_rgb(p_b), K_a = K_a, K_b = K_b, R_gt = R_gt, t_gt = t_gt))
        length(pairs) >= max_pairs && break
    end
    isempty(pairs) && error("No valid pose rows loaded from $csv_path")
    return pairs
end

function load_bundle_pairs(bundle_path::AbstractString; max_pairs::Int = typemax(Int))
    isfile(bundle_path) || error("SafeTensors bundle not found: $bundle_path")
    sf = ST.load_safetensors(bundle_path)
    to_hwc(name) = permutedims(ST.read_tensor(sf, name)::Array{Float32,3}, (3, 2, 1))
    to_mat3(name) = permutedims(ST.read_tensor(sf, name)::Matrix{Float64}, (2, 1))
    to_vec3(name) = ST.read_tensor(sf, name)::Vector{Float64}

    h_pairs = NamedTuple[]
    p_pairs = NamedTuple[]
    i = 1
    while haskey(sf.tensors, "h_$(lpad(i, 2, '0'))_img_a") && length(h_pairs) < max_pairs
        pfx = "h_$(lpad(i, 2, '0'))"
        push!(h_pairs, (img_a = to_hwc(pfx * "_img_a"), img_b = to_hwc(pfx * "_img_b"), H_gt = to_mat3(pfx * "_H")))
        i += 1
    end
    i = 1
    while haskey(sf.tensors, "p_$(lpad(i, 2, '0'))_img_a") && length(p_pairs) < max_pairs
        pfx = "p_$(lpad(i, 2, '0'))"
        push!(p_pairs, (
            img_a = to_hwc(pfx * "_img_a"),
            img_b = to_hwc(pfx * "_img_b"),
            K_a = to_mat3(pfx * "_K_a"),
            K_b = to_mat3(pfx * "_K_b"),
            R_gt = to_mat3(pfx * "_R"),
            t_gt = to_vec3(pfx * "_t"),
        ))
        i += 1
    end
    return h_pairs, p_pairs
end

function make_smoke_homography_pairs(; n::Int = 4, h::Int = 240, w::Int = 320)
    rng = Random.Xoshiro(42)
    base = fill(0.42f0, h, w, 3)
    for _ in 1:80
        cx = rand(rng, 20:(w - 20))
        cy = rand(rng, 20:(h - 20))
        rx = rand(rng, 8:24)
        ry = rand(rng, 8:24)
        col = rand(rng, Float32, 3)
        for c in 1:3, y in max(1, cy - ry):min(h, cy + ry), x in max(1, cx - rx):min(w, cx + rx)
            base[y, x, c] = (abs(x - cx) <= rx ÷ 2 && abs(y - cy) <= ry ÷ 2) ? 1.0f0 - col[c] : col[c]
        end
    end
    for c in 1:3, y in 1:h, x in 1:w
        base[y, x, c] = clamp(base[y, x, c] + 0.08f0 * sin(0.16f0 * x + c) * cos(0.19f0 * y), 0.0f0, 1.0f0)
    end
    shifts = ((0, 0), (10, -6), (-8, 12), (14, 7))
    pairs = NamedTuple[]
    for idx in 1:n
        dx, dy = shifts[mod1(idx, length(shifts))]
        img_b = circshift(base, (dy, dx, 0))
        H_gt = [1.0 0.0 Float64(dx); 0.0 1.0 Float64(dy); 0.0 0.0 1.0]
        push!(pairs, (img_a = base, img_b = img_b, H_gt = H_gt))
    end
    return pairs
end

function resolve_bench_checkpoint(id::Symbol)
    dl = joinpath(@__DIR__, "..", "test", "fixtures", "downloads")
    local_map = Dict(
        :xfeat => joinpath(dl, "xfeat.safetensors"),
        :aliked_n16 => joinpath(dl, "aliked_n16.safetensors"),
        :lightglue_aliked => joinpath(dl, "lightglue_aliked.safetensors"),
    )
    local_path = get(local_map, id, nothing)
    if local_path !== nothing && isfile(local_path)
        return NF.resolve_checkpoint(NF.checkpoint_info(id); path = local_path)
    end
    return NF.resolve_checkpoint(NF.checkpoint_info(id))
end

@inline prep_bench_input(img::Array{Float32,3}, ::NF.CPU) = NF.ImageTensor(img, :HWC)

@inline function prep_bench_input(img::Array{Float32,3}, ::NF.CUDABackend)
    w, h = size(img, 2), size(img, 1)
    whcb = Array{Float32,4}(undef, w, h, 3, 1)
    @inbounds for c in 1:3, y in 1:h, x in 1:w
        whcb[x, y, c, 1] = img[y, x, c]
    end
    return NF.ImageTensor(CUDA.CuArray(whcb), :WHCB)
end

_to_coords(res::NF.CoordinateMatches) = res
_to_coords(res::NF.DenseWarp) = NF.sample_matches(res; num_samples = 4096, threshold = 0.05f0)

function _bench_call(model, ws, in_a, in_b, sync::Bool)
    raw = ws === nothing ? NF.match_images(model, in_a, in_b) : NF.match_images!(ws, model, in_a, in_b)
    cm = _to_coords(raw)
    sync && CUDA.synchronize()
    return cm
end

function eval_model(label::String, model, use_ws::Bool, h_pairs, p_pairs, backend::NF.AbstractBackend)
    sync = backend isa NF.CUDABackend
    ws_cache = Dict{Tuple{Int,Int},Any}()
    function get_ws(pair)
        use_ws || return nothing
        h, w = size(pair.img_a, 1), size(pair.img_a, 2)
        (h, w) == (size(pair.img_b, 1), size(pair.img_b, 2)) || return nothing
        # Keep only the current resolution in memory.
        haskey(ws_cache, (h, w)) || empty!(ws_cache)
        return get!(ws_cache, (h, w)) do
            NF.workspace(model; height=h, width=w)
        end
    end
    fallbacks = use_ws ? count(p -> size(p.img_a) != size(p.img_b), Iterators.flatten((h_pairs, p_pairs))) : 0

    warm_pair = isempty(h_pairs) ? p_pairs[1] : h_pairs[1]
    wa = prep_bench_input(warm_pair.img_a, backend)
    wb = prep_bench_input(warm_pair.img_b, backend)
    wws = get_ws(warm_pair)
    _bench_call(model, wws, wa, wb, sync)
    if sync
        stats = CUDA.@timed _bench_call(model, wws, wa, wb, true)
        alloc_bytes = stats.cpu_bytes
        device_info = " first_device_mib=$(round(stats.gpu_bytes / 1024^2; digits=3))"
    else
        alloc_bytes = @allocated _bench_call(model, wws, wa, wb, false)
        device_info = ""
    end
    wws = nothing

    times = Float64[]
    h_errs = Float64[]
    p_errs = Float64[]
    for p in h_pairs
        in_a = prep_bench_input(p.img_a, backend)
        in_b = prep_bench_input(p.img_b, backend)
        h, w = size(p.img_a, 1), size(p.img_a, 2)
        ws = get_ws(p)
        sync && CUDA.synchronize()
        t0 = time_ns()
        cm = _bench_call(model, ws, in_a, in_b, sync)
        push!(times, (time_ns() - t0) * 1e-6)
        hm = NF.to_host(cm)
        ver = NF.verify_matches(hm; model = :homography, threshold = 3.0, max_iters = 2000, lo_iters = 10)
        push!(h_errs, ver.num_inliers >= 4 ? NF.homography_corner_error(ver.matrix, p.H_gt, (h, w)) : Inf)
    end
    for p in p_pairs
        in_a = prep_bench_input(p.img_a, backend)
        in_b = prep_bench_input(p.img_b, backend)
        ws = get_ws(p)
        sync && CUDA.synchronize()
        t0 = time_ns()
        cm = _bench_call(model, ws, in_a, in_b, sync)
        push!(times, (time_ns() - t0) * 1e-6)
        hm = NF.to_host(cm)
        ver = NF.verify_matches(hm; model = :fundamental, threshold = 2.0, max_iters = 2000, lo_iters = 10)
        err = if ver.num_inliers >= 8
            pose = NF.recover_pose(ver, hm, p.K_a, p.K_b)
            pose.num_inliers > 0 ? max(NF.pose_angular_error(pose.R, pose.t, p.R_gt, p.t_gt)...) : Inf
        else
            Inf
        end
        push!(p_errs, err)
    end

    p50 = round(median(times); digits = 2)
    p95 = round(quantile(times, 0.95); digits = 2)
    alloc_mib = round(alloc_bytes / 1024^2; digits = 3)
    h_str = isempty(h_errs) ? "" : " H-AUC@3/5/10=$(round.(NF.compute_auc(h_errs, (3.0, 5.0, 10.0)) .* 100.0; digits=1))"
    p_str = isempty(p_errs) ? "" : " Pose-AUC@5/10/20=$(round.(NF.compute_auc(p_errs, (5.0, 10.0, 20.0)) .* 100.0; digits=1))"
    println("  $(rpad(label, 38)) p50=$(lpad(p50, 7))ms p95=$(lpad(p95, 7))ms first_host_mib=$(alloc_mib)$(device_info) fallback_pairs=$(fallbacks)$(h_str)$(p_str)")
    flush(stdout)
    return alloc_bytes
end

function run_benchmarks(h_pairs, p_pairs; smoke::Bool, cpu_only::Bool, cuda_only::Bool)
    xf_ckpt = resolve_bench_checkpoint(:xfeat)
    al_ckpt = resolve_bench_checkpoint(:aliked_n16)
    lg_al_ckpt = resolve_bench_checkpoint(:lightglue_aliked)

    if !cuda_only
        cpu = NF.CPU()
        ctx = NF.InferenceContext(cpu; precision = NF.FP32())
        println("\n=== Real-Dataset Benchmark: CPU (FP32) ===")
        xfs = NF.prepare(NF.XFeatStar(); context = ctx, checkpoint_path = xf_ckpt)
        alloc_plain = eval_model("CPU XFeat* (allocating)", xfs, false, h_pairs, p_pairs, cpu)
        alloc_ws = eval_model("CPU XFeat* (workspace)", xfs, true, h_pairs, p_pairs, cpu)
        if smoke
            alloc_ws < alloc_plain ÷ 5 || error("Expected XFeatStarWorkspace allocs ($alloc_ws) < 20% of allocating ($alloc_plain)")
        end
        xf_mnn = NF.prepare(NF.FeaturePipeline(NF.XFeat(), NF.MutualNearestNeighbors()); context = ctx, checkpoint_path = (extractor = xf_ckpt,))
        eval_model("CPU XFeat + MNN (workspace)", xf_mnn, true, h_pairs, p_pairs, cpu)
        al_lg = NF.prepare(NF.FeaturePipeline(NF.ALIKED(), NF.LightGlue(:aliked)); context = ctx, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
        eval_model("CPU ALIKED + LightGlue (workspace)", al_lg, true, h_pairs, p_pairs, cpu)
        GC.gc(true)
    end

    if !cpu_only && CUDA.functional()
        CUDA.allowscalar(false)
        gpu = NF.CUDABackend(; device = 0)
        ctx = NF.InferenceContext(gpu; precision = NF.FP32())
        println("\n=== Real-Dataset Benchmark: CUDA ($(CUDA.name(CUDA.device()))) ===")
        xfs_g = NF.prepare(NF.XFeatStar(); context = ctx, checkpoint_path = xf_ckpt)
        eval_model("CUDA XFeat* (allocating)", xfs_g, false, h_pairs, p_pairs, gpu)
        eval_model("CUDA XFeat* (workspace)", xfs_g, true, h_pairs, p_pairs, gpu)
        al_lg_g = NF.prepare(NF.FeaturePipeline(NF.ALIKED(), NF.LightGlue(:aliked)); context = ctx, checkpoint_path = (extractor = al_ckpt, matcher = lg_al_ckpt))
        eval_model("CUDA ALIKED + LightGlue (workspace)", al_lg_g, true, h_pairs, p_pairs, gpu)
        xfs_g = al_lg_g = nothing
        GC.gc(true)
        CUDA.reclaim()
    end
end

function main()
    ("--help" in ARGS || "-h" in ARGS || isempty(ARGS)) && (print_usage(); return)
    cpu_only = "--cpu-only" in ARGS
    cuda_only = "--cuda-only" in ARGS
    cpu_only && cuda_only && error("Choose only one of --cpu-only and --cuda-only")
    cuda_only && !(CUDA.functional() && cuDNN.functional()) &&
        error("--cuda-only requires working CUDA and cuDNN")
    zero_based_k = "--zero-based-intrinsics" in ARGS
    smoke = "--smoke" in ARGS

    max_pairs = typemax(Int)
    hpatches_dir = nothing
    pose_csv = nothing
    bundle_path = nothing
    i = 1
    while i <= length(ARGS)
        arg = ARGS[i]
        if arg == "--hpatches" && i < length(ARGS)
            hpatches_dir = ARGS[i + 1]; i += 2
        elseif arg == "--pose-csv" && i < length(ARGS)
            pose_csv = ARGS[i + 1]; i += 2
        elseif arg == "--bundle" && i < length(ARGS)
            bundle_path = ARGS[i + 1]; i += 2
        elseif arg == "--max-pairs" && i < length(ARGS)
            max_pairs = parse(Int, ARGS[i + 1]); i += 2
        else
            i += 1
        end
    end

    max_pairs > 0 || error("--max-pairs must be positive")
    h_pairs = NamedTuple[]
    p_pairs = NamedTuple[]
    if smoke
        h_pairs = make_smoke_homography_pairs(; n = isfinite(max_pairs) ? min(max_pairs, 4) : 4)
    elseif hpatches_dir !== nothing
        h_pairs = load_hpatches_pairs(hpatches_dir; max_pairs = max_pairs)
    elseif pose_csv !== nothing
        p_pairs = load_pose_csv_pairs(pose_csv; zero_based_intrinsics = zero_based_k, max_pairs = max_pairs)
    elseif bundle_path !== nothing
        h_pairs, p_pairs = load_bundle_pairs(bundle_path; max_pairs = max_pairs)
    else
        print_usage()
        error("Select one mode: --smoke, --hpatches, --pose-csv, or --bundle")
    end

    isempty(h_pairs) && isempty(p_pairs) && error("No benchmark pairs found")
    println("Pairs loaded: homography=$(length(h_pairs)), pose=$(length(p_pairs))")
    run_benchmarks(h_pairs, p_pairs; smoke = smoke, cpu_only = cpu_only, cuda_only = cuda_only)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
