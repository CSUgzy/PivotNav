# Third-party notices

GlanceNav's code is released under the Apache License 2.0 ([LICENSE](LICENSE)). It includes or builds on the
following third-party work, which keeps its own license.

## Code in this repository

| Path | Origin | License |
| --- | --- | --- |
| `third_party/habitat_extensions/` | The RxR-CE dataset and measures of [VLN-CE](https://github.com/jacobkrantz/VLN-CE), ported to Habitat-Lab 0.2.4 in the SpatialStack codebase (commit `b1f43564`); included unmodified | MIT, Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra, Stefan Lee ([`LICENSE.VLN-CE`](third_party/habitat_extensions/LICENSE.VLN-CE)); Apache-2.0, Copyright 2026 SpatialStack Team ([`LICENSE`](third_party/habitat_extensions/LICENSE)) |
| `src/qwen_vl/` | The package layout started from [SpatialStack](https://github.com/jzh15/SpatialStack) | Apache-2.0, Copyright 2026 SpatialStack Team |

## Dependencies

| Component | License |
| --- | --- |
| [Habitat-Sim](https://github.com/facebookresearch/habitat-sim), [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) 0.2.4 | MIT |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | BSD-3-Clause |
| [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | MIT |

Every other Python package is listed with its version in `requirements.txt` (model environment) and
`requirements-habitat.txt` (Habitat environment).

## Models

Evaluation loads the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) base model from the Qwen repository. The
GlanceNav checkpoints, once released, are fine-tuned from Qwen3.5-4B and are subject to its license.

## Data

This repository contains no navigation data or scenes. Episode IDs and checksums in `configs/eval/` identify the
files used for evaluation. The data are obtained from their providers under their own terms:

| Data | Provider and terms |
| --- | --- |
| Matterport3D scenes | [Matterport3D](https://niessner.github.io/Matterport/): requires signing the Matterport3D Terms of Use; non-commercial academic use only |
| R2R-CE (`R2R_VLNCE_v1-3_preprocessed`) | [VLN-CE](https://github.com/jacobkrantz/VLN-CE), built on [R2R](https://bringmeaspoon.org/) |
| RxR-CE (`RxR_VLNCE_v0`) | [VLN-CE](https://github.com/jacobkrantz/VLN-CE), built on the [RxR](https://github.com/google-research-datasets/RxR) annotations (CC BY 4.0) |
