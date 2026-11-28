# NeuralFeatures.jl

Pure Julia deep-learning feature extraction and image matching (`Julia >= 1.13`), designed to surpass classical algorithms (SIFT, ORB) and existing neural feature pipelines on end-to-end latency, memory footprint, and accuracy-speed trade-offs.

## Features (Planned & In-Progress)

1. **XFeat & XFeat\*** — Accelerated sparse and semi-dense feature extraction + MLP offset refinement.
2. **General-Purpose Pipeline** — **ALIKED-N16** & **SuperPoint** paired with **LightGlue** (2D RoPE, early exit, point pruning, streaming dual-softmax).
3. **Detector-Free Dense & Semi-Dense Matchers** — **LoFTR**, **EfficientLoFTR**, **Tiny RoMa**, and **Full RoMa** (DINOv2 ViT-L/14 + VGG19-BN + Cholesky GP matcher + ConvRefiners).
4. **Zero Third-Party Core Dependencies** — Stdlib-only CPU inference (`LinearAlgebra`, `Mmap`, `SHA`, `Artifacts`, `LazyArtifacts`) with a strict zero-copy `Mmap` SafeTensors reader.
5. **Optional Extensions** — Native `CUDA.jl` + `cuDNN.jl` GPU acceleration (`CUDABackend()`) and `ImageCore.jl` image adapters.

## Quick Start

```julia
import NeuralFeatures as NF

ctx = NF.InferenceContext(NF.CPU(); precision=NF.FP32())
println(NF.checkpoints())
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream model and checkpoint license terms.
