# Third-Party Notices & Checkpoint Licensing

`NeuralFeatures.jl` itself is licensed under the MIT License (see [LICENSE](LICENSE)).

Pretrained model architectures and checkpoints supported by `NeuralFeatures.jl` originate from upstream research repositories and retain their respective licenses and terms. Inspect `NeuralFeatures.checkpoint_info(id)` at runtime for per-checkpoint provenance, SHA-256 digests, and license metadata.

| Checkpoint ID | Registry source | License / terms | Registry commercial use |
| --- | --- | --- | --- |
| `:xfeat` (XFeat and XFeat\*) | `verlab/accelerated_features` | [Apache-2.0](https://github.com/verlab/accelerated_features/blob/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/LICENSE) | Yes |
| `:aliked_n16` | `cvg/LightGlue` (ALIKED weights) | [BSD-3-Clause](https://github.com/Shiaoming/ALIKED/blob/main/LICENSE) | Yes |
| `:superpoint` | `cvg/LightGlue` (Magic Leap SuperPoint weights) | [LicenseRef-MagicLeap-NonCommercial](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE) | No |
| `:lightglue_aliked` | `cvg/LightGlue` | [Apache-2.0](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE) | Yes |
| `:lightglue_superpoint` | `cvg/LightGlue` | [Apache-2.0](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/LICENSE) | Yes |
| `:loftr_outdoor` | `zju3dv/LoFTR` | [Apache-2.0](https://github.com/zju3dv/LoFTR/blob/df7ca80f917334b94cfbe32cc2901e09a80e70a8/LICENSE) | Yes |
| `:eloftr_outdoor` (registry only) | `zju3dv/EfficientLoFTR` | [LicenseRef-EfficientLoFTR-Registration](https://github.com/zju3dv/EfficientLoFTR/blob/main/LICENSE) | No |
| `:tiny_roma` | `Parskatt/RoMa` | [MIT](https://github.com/Parskatt/RoMa/blob/77f8d68803526dcddfd9b7a46bc76125bdc25f15/LICENSE) | Yes |
| `:roma_outdoor` | `Parskatt/RoMa` | [MIT](https://github.com/Parskatt/RoMa/blob/77f8d68803526dcddfd9b7a46bc76125bdc25f15/LICENSE) | Yes |

The SuperPoint extractor and the LightGlue-SuperPoint matcher use separate checkpoint files with separate terms. The full RoMa conversion also bundles DINOv2 ViT-L/14 weights under [Apache-2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE). TinyRoMa uses the XFeat backbone from the Apache-2.0 XFeat project.
