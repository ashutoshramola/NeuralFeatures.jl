# Third-Party Notices & Checkpoint Licensing

`NeuralFeatures.jl` itself is licensed under the MIT License (see [LICENSE](LICENSE)).

Pretrained model architectures and checkpoints supported by `NeuralFeatures.jl` originate from upstream research repositories and retain their respective licenses and terms. Inspect `NeuralFeatures.checkpoint_info(id)` at runtime for per-checkpoint provenance, SHA-256 digests, and license metadata.

| Model / Checkpoint | Upstream Repository | License / Terms | Commercial Use |
|---|---|---|---|
| XFeat / XFeat\* | `verlab/accelerated_features` (Kornia SafeTensors conversion) | Apache-2.0 | Yes |
| ALIKED (N16) | `Shiaoming/ALIKED` | BSD-3-Clause | Yes |
| LightGlue (ALIKED / SuperPoint) | `cvg/LightGlue` | Apache-2.0 (matcher); SuperPoint weights restricted | Matcher: Yes / SP weights: Restricted |
| SuperPoint | `magicleap/SuperPointPretrainedNetwork` | Academic / Non-Commercial Research | No |
| LoFTR | `zju3dv/LoFTR` | Apache-2.0 | Yes |
| EfficientLoFTR | `zju3dv/EfficientLoFTR` | Custom terms requiring organizational registration | Restricted / Registration required |
| RoMa / Tiny RoMa | `Parskatt/RoMa` | MIT (code/weights); DINOv2 weights Apache-2.0 | Yes |
