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

function main()
    mkpath(ARTIFACTS_OUT_DIR)
    isfile(ARTIFACTS_TOML) && rm(ARTIFACTS_TOML; force = true)

    for spec in NeuralFeatures.checkpoints()
        spec.artifact_name === nothing && continue
        src_name = get(SOURCE_FILENAME, spec.id, nothing)
        src_name === nothing && error("No source filename mapping configured for checkpoint :$(spec.id)")
        src_path = joinpath(DL_DIR, src_name)
        isfile(src_path) || error("Missing converted SafeTensors checkpoint: $src_path")

        actual_sha = file_sha256_hex(src_path)
        actual_sha == lowercase(spec.safetensors_sha256) ||
            error("SHA-256 mismatch for :$(spec.id) at $src_path: expected $(spec.safetensors_sha256), got $actual_sha")

        tree_hash = Pkg.Artifacts.create_artifact() do dir
            dst_path = joinpath(dir, "$(spec.id).safetensors")
            cp(src_path, dst_path; force = true)
        end

        tar_name = "$(spec.artifact_name).tar.gz"
        tar_path = joinpath(ARTIFACTS_OUT_DIR, tar_name)
        Pkg.Artifacts.archive_artifact(tree_hash, tar_path)

        tar_size = filesize(tar_path)
        tar_size < 2 * 1024^3 || error("Archive $tar_path exceeds GitHub Releases 2 GiB limit ($tar_size bytes)")
        tar_sha = file_sha256_hex(tar_path)
        url = "$BASE_URL/$tar_name"

        Pkg.Artifacts.bind_artifact!(
            ARTIFACTS_TOML,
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
    println("Wrote $ARTIFACTS_TOML")
end

main()
