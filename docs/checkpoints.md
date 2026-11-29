# Checkpoints, Artifacts & Licensing

`NeuralFeatures.jl` separates checkpoint metadata, hash verification, and licensing from model code. Inspect any registered checkpoint at runtime with `NeuralFeatures.checkpoints()` or `NeuralFeatures.checkpoint_info(id)`.

## Automatic Lazy Artifacts (`Artifacts.toml`)

All commercial / permissively licensed SafeTensors checkpoints are pinned by tree hash and SHA-256 in the repository root's `Artifacts.toml` (`lazy = true`), hosted on the GitHub Release `checkpoints-v0.1.0`:

```julia
import NeuralFeatures as NF

# Automatically downloads & verifies SafeTensors on first use:
xfeat = NF.prepare(NF.XFeat())
```

You can always override artifact resolution with an explicit local file via `checkpoint_path`:

```julia
xfeat = NF.prepare(NF.XFeat(); checkpoint_path = "/path/to/xfeat.safetensors")
```

## Registered Checkpoints

| Checkpoint ID | Model / Role | Lazy Artifact | Upstream Repo | License / Terms | Commercial Use |
| --- | --- | --- | --- | --- | --- |
| `:xfeat` | `XFeat`, `XFeatStar` | Yes (`xfeat`) | `verlab/accelerated_features` | `Apache-2.0` | Yes |
| `:aliked_n16` | `ALIKED(; variant=:n16)` | Yes (`aliked_n16`) | `cvg/LightGlue` (ALIKED weights) | `BSD-3-Clause` | Yes |
| `:lightglue_aliked` | `LightGlue(:aliked)` | Yes (`lightglue_aliked`) | `cvg/LightGlue` | `Apache-2.0` | Yes |
| `:lightglue_superpoint` | `LightGlue(:superpoint)` | Yes (`lightglue_superpoint`) | `cvg/LightGlue` | `Apache-2.0` | Yes |
| `:loftr_outdoor` | `LoFTR(; variant=:outdoor)` | Yes (`loftr_outdoor`) | `zju3dv/LoFTR` | `Apache-2.0` | Yes |
| `:tiny_roma` | `TinyRoMa(; variant=:outdoor)` | Yes (`tiny_roma`) | `Parskatt/RoMa` | `MIT` | Yes |
| `:roma_outdoor` | `RoMa(; variant=:outdoor)` | Yes (`roma_outdoor`) | `Parskatt/RoMa` | `MIT` (bundles `Apache-2.0` DINOv2 ViT-L/14) | Yes |
| `:superpoint` | `SuperPoint()` | **No** (manual path required) | `cvg/LightGlue` / `magicleap` | `LicenseRef-MagicLeap-NonCommercial` | **No** |
| `:eloftr_outdoor` | `EfficientLoFTR` (stub) | **No** (registration required) | `zju3dv/EfficientLoFTR` | `LicenseRef-EfficientLoFTR-Registration` | **No** |

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for upstream commit hashes and license URLs.

## Using Non-Commercial / Registration Checkpoints

Checkpoints marked non-commercial or registration-gated (`:superpoint`, `:eloftr_outdoor`) intentionally have `artifact_name === nothing` and are never automatically downloaded or redistributed.

1. Obtain the upstream weights directly under their license terms.
2. Convert them into SafeTensors using the conversion scripts under `tools/oracle/`.
3. Pass `checkpoint_path` explicitly to `prepare(...)`:

```julia
sp = NF.prepare(NF.SuperPoint(); checkpoint_path = "/path/to/superpoint.safetensors")
lg = NF.prepare(NF.LightGlue(:superpoint); checkpoint_path = "/path/to/lightglue_superpoint.safetensors")
pipe = NF.prepare(sp, lg)
```

## Verifying & Rebuilding Artifacts

`resolve_checkpoint` verifies the resolved `.safetensors` file against `spec.safetensors_sha256` before opening it with `Mmap`. To rebuild `Artifacts.toml` and compressed release tarballs locally from verified SafeTensors files in `test/fixtures/downloads/`, run:

```bash
julia --project=. tools/build_artifacts.jl
```
