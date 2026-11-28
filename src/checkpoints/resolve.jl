const _ARTIFACTS_TOML = joinpath(@__DIR__, "..", "..", "Artifacts.toml")

function _file_sha256_hex(path::AbstractString)::String
    digest = open(path, "r") do io
        SHA.sha256(io)
    end
    return bytes2hex(digest)
end

function resolve_checkpoint(
    spec::CheckpointSpec;
    path::Union{Nothing,AbstractString} = nothing,
    verify_hash::Bool = true,
)::String
    resolved = if path !== nothing
        isfile(path) || throw(ArgumentError("Checkpoint file not found at $(path)"))
        String(path)
    elseif spec.artifact_name !== nothing && isfile(_ARTIFACTS_TOML)
        hash = Artifacts.artifact_hash(spec.artifact_name, _ARTIFACTS_TOML)
        hash === nothing && throw(ArgumentError("Artifact $(spec.artifact_name) not found in Artifacts.toml"))
        dir = LazyArtifacts.ensure_artifact_installed(spec.artifact_name, _ARTIFACTS_TOML)
        candidate = joinpath(dir, "$(spec.id).safetensors")
        isfile(candidate) || throw(ArgumentError("Expected checkpoint file missing in artifact directory: $candidate"))
        candidate
    else
        throw(ArgumentError("Checkpoint :$(spec.id) requires an explicit `checkpoint_path` (license: $(spec.license_spdx), terms: $(spec.terms_url))."))
    end

    if verify_hash && !isempty(spec.safetensors_sha256)
        actual = _file_sha256_hex(resolved)
        actual == lowercase(spec.safetensors_sha256) || throw(
            ErrorException("SHA-256 mismatch for checkpoint :$(spec.id): expected $(spec.safetensors_sha256), got $actual"),
        )
    end
    return resolved
end
