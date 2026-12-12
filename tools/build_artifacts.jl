using Artifacts
using NeuralFeatures
using Pkg
using SHA

const ROOT = normpath(joinpath(@__DIR__, ".."))
const DL_DIR = joinpath(ROOT, "test", "fixtures", "downloads")
const ARTIFACTS_OUT_DIR = joinpath(DL_DIR, "release_artifacts")
const ARTIFACTS_TOML = joinpath(ROOT, "Artifacts.toml")
const RELEASE_TAG = isempty(ARGS) ? "checkpoints-v0.1.0" : ARGS[1]
const BASE_URL = "https://github.com/ashutoshramola/NeuralFeatures.jl/releases/download/$RELEASE_TAG"

const SOURCE_FILENAME = Dict{Symbol,String}(
    :xfeat => "xfeat.safetensors",
    :aliked_n16 => "aliked_n16.safetensors",
    :lightglue_aliked => "lightglue_aliked.safetensors",
    :lightglue_superpoint => "lightglue_superpoint.safetensors",
    :loftr_outdoor => "loftr_outdoor.safetensors",
    :tiny_roma => "tiny_roma_v1_outdoor.safetensors",
    :roma_outdoor => "roma_outdoor.safetensors",
)

function file_sha256_hex(path::AbstractString)::String
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function build_artifacts(;
    dl_dir::AbstractString = DL_DIR,
    out_dir::AbstractString = ARTIFACTS_OUT_DIR,
    artifacts_toml::AbstractString = ARTIFACTS_TOML,
    release_tag::AbstractString = RELEASE_TAG,
)
    base_url = "https://github.com/ashutoshramola/NeuralFeatures.jl/releases/download/$release_tag"

    # Pre-validate all checkpoint files and hashes before touching the filesystem or manifest.
    validated = Tuple{Any,String}[]
    for spec in NeuralFeatures.checkpoints()
        spec.artifact_name === nothing && continue
        src_name = get(SOURCE_FILENAME, spec.id, nothing)
        src_name === nothing && error("No source filename mapping configured for checkpoint :$(spec.id)")
        src_path = joinpath(dl_dir, src_name)
        isfile(src_path) || error("Missing converted SafeTensors checkpoint: $src_path")

        actual_sha = file_sha256_hex(src_path)
        actual_sha == lowercase(spec.safetensors_sha256) ||
            error("SHA-256 mismatch for :$(spec.id) at $src_path: expected $(spec.safetensors_sha256), got $actual_sha")
        push!(validated, (spec, src_path))
    end

    mkpath(out_dir)
    toml_abs = abspath(artifacts_toml)
    mkpath(dirname(toml_abs))
    tmp_toml = joinpath(dirname(toml_abs), ".$(basename(toml_abs)).tmp.$(getpid())")
    isfile(tmp_toml) && rm(tmp_toml; force = true)

    try
        for (spec, src_path) in validated
            tree_hash = Pkg.Artifacts.create_artifact() do dir
                dst_path = joinpath(dir, "$(spec.id).safetensors")
                cp(src_path, dst_path; force = true)
            end

            tar_name = "$(spec.artifact_name).tar.gz"
            tar_path = joinpath(out_dir, tar_name)
            Pkg.Artifacts.archive_artifact(tree_hash, tar_path)

            tar_size = filesize(tar_path)
            tar_size < 2 * 1024^3 || error("Archive $tar_path exceeds GitHub Releases 2 GiB limit ($tar_size bytes)")
            tar_sha = file_sha256_hex(tar_path)
            url = "$base_url/$tar_name"

            Pkg.Artifacts.bind_artifact!(
                tmp_toml,
                spec.artifact_name,
                tree_hash;
                download_info = [(url, tar_sha)],
                lazy = true,
                force = true,
            )

            println(
                "Bound ",
                rpad(spec.artifact_name, 22),
                " file=$(spec.id).safetensors tree=$(bytes2hex(tree_hash.bytes)) ",
                "tar_mib=",
                round(tar_size / 1024^2; digits = 2),
                " tar_sha256=",
                tar_sha,
            )
            flush(stdout)
        end
        mv(tmp_toml, toml_abs; force = true)
        println("Wrote $toml_abs")
    catch
        isfile(tmp_toml) && rm(tmp_toml; force = true)
        rethrow()
    end
end

function main()
    build_artifacts()
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
