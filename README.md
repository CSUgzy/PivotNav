<h1 align="center">
  GlanceNav: Efficient Vision-and-Language Navigation with<br>Streaming Memory and Counterfactual Rewind
</h1>

<p align="center">
  Anh Dao<sup>1,2</sup> &nbsp; Quan-Dung Pham<sup>2</sup> &nbsp; Danh Vinh Le<sup>2</sup> &nbsp;
  Tuyen Pham Le<sup>2</sup> &nbsp; Quan Nguyen<sup>2,3</sup> &nbsp; Yuzhang Shang<sup>1</sup>
  <br>
  <sup>1</sup>University of Central Florida &nbsp; <sup>2</sup>VinMotion &nbsp; <sup>3</sup>University of Southern California
</p>

<p align="center">
  <a href="https://glancenav.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Results-R2R--CE_%7C_RxR--CE-green" alt="Results"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-lightgrey" alt="License"></a>
</p>

![GlanceNav overview](assets/teaser.webp)

## Overview

**GlanceNav** is a streaming vision-and-language navigator built on a hybrid MLLM (Qwen3.5-4B). It encodes each
camera frame only once and keeps a constant-size memory, so the cost per step stays fixed for the whole episode.

- **Streaming memory.** The Gated DeltaNet layers carry a recurrent state through the episode, while the attention
  layers keep a short window of recent observations and a small bank of keyframes. Keyframes are selected by how
  much each frame changes the recurrent state.
- **Whole-episode training.** Because the memory is constant in size, training runs on whole episodes with the
  same memory as inference.
- **Counterfactual Rewind (CoRe).** The memory can be copied in constant time, so a reinforcement-learning stage
  rewinds a drifting rollout to its closest approach to the goal, lets an expert correct a few actions, and credits
  decisions by the resulting change in outcome.

Trained only on the R2R-CE and RxR-CE training splits, with 1,000 instructions for reinforcement learning, the 4B
GlanceNav reaches **71.9% SR on R2R-CE** and **73.6% SR on RxR-CE** (val-unseen) from a single RGB camera, at
104 ms per step.

## Roadmap

This first release contains the evaluation code. The checkpoints, the training code and the training data will follow
in this repository:

- [x] Evaluation code for R2R-CE and RxR-CE
- [ ] Checkpoints of all three training stages
- [ ] Training code
  - [ ] Stage 1: whole-episode supervised fine-tuning with the streaming memory
  - [ ] Stage 2: DAgger data collection with the Stage 1 policy, and fine-tuning
  - [ ] Stage 3: Counterfactual Rewind (CoRe) reinforcement learning
- [ ] Training data: R2R-CE and RxR-CE expert episodes, DAgger episodes and the CoRe instruction set

## Method

![GlanceNav method](assets/method.webp)

## Results

val-unseen; SR, SPL, OS and nDTW in %, NE in meters. One model is evaluated on both benchmarks.

| Model | R2R-CE SR ↑ | SPL ↑ | NE ↓ | OS ↑ | RxR-CE SR ↑ | SPL ↑ | nDTW ↑ | NE ↓ |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Stage 1 (SFT) | 52.4 | 48.7 | 5.71 | 58.0 | 56.6 | – | – | – |
| Stage 2 (DAgger) | 63.7 | 56.7 | 4.23 | 70.6 | 67.2 | – | – | – |
| **Stage 3 (CoRe)** | **71.9** | **63.7** | **3.32** | **78.6** | **73.6** | **59.6** | **70.7** | **3.55** |

R2R-CE val-unseen has 1,839 episodes and RxR-CE val-unseen (English guide) has 3,669. Every episode is scored, and
an episode that fails for any reason counts as a failure.

## Installation

**Requirements.** Linux x86-64 with an NVIDIA GPU and a driver that supports CUDA 12.9. Each evaluation worker
uses about 10 GB of GPU memory, so a 24 GB GPU can run two workers. Our results were produced on RTX PRO 6000
Blackwell (96 GB) GPUs.

Evaluation uses two Conda environments. The simulator runs in a Habitat 0.2.4 environment (Python 3.9), set up as in
[JanusVLN](https://github.com/MIV-XJTU/JanusVLN#️-installation). The model runs in a Python 3.12 environment with
PyTorch 2.10 and Transformers 5.11. The simulator process starts the model as a separate process, and they exchange
observations and actions over a pipe.

```bash
git clone https://github.com/GlanceNav/GlanceNav.git
cd GlanceNav

# Habitat environment (simulator)
conda create -n glancenav-habitat python=3.9 -y && conda activate glancenav-habitat
conda install habitat-sim==0.2.4 headless -c conda-forge -c aihabitat
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git
pip install -e habitat-lab/habitat-lab
pip install -r requirements-habitat.txt

# Model environment (CUDA 12.9)
conda create -n glancenav python=3.12 -y && conda activate glancenav
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install -e .
```

`requirements.txt` and `requirements-habitat.txt` pin the package versions used for our results.

## Data

Prepare the data following [JanusVLN](https://github.com/MIV-XJTU/JanusVLN#-data-preparation). Evaluation needs only
the Matterport3D scenes and the val-unseen episodes of R2R-CE and RxR-CE, in the same layout:

```
data/
├── datasets/
│   ├── r2r/val_unseen/val_unseen.json.gz                                      # R2R_VLNCE_v1-3_preprocessed
│   └── rxr/val_unseen/{val_unseen_guide.json.gz, val_unseen_guide_gt.json.gz}  # RxR_VLNCE_v0
└── scene_datasets/mp3d/<scene>/{<scene>.glb, <scene>.navmesh, ...}
```

If you already have a JanusVLN `data/` folder, link it with `ln -s /path/to/JanusVLN/data data`.

## Checkpoints

The GlanceNav checkpoints will be released in this repository (see the [Roadmap](#roadmap)). Evaluation also needs
the [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) base model at the revision GlanceNav was trained from. It
provides the processor and the model configuration:

```bash
conda activate glancenav
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir checkpoints/Qwen3.5-4B
```

Then check the data and the base model against the files we evaluated
([`configs/eval/checksums.json`](configs/eval/checksums.json)):

```bash
python scripts/check_data.py
```

## Evaluation

Run `scripts/evaluate.py` from either GlanceNav Conda environment. The launcher finds the sibling
`glancenav-habitat` and `glancenav` interpreters. Use `--habitat-python` and `--model-python` when they
are installed in different locations.

```bash
conda activate glancenav-habitat

# smoke test: the first 2 episodes
python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset r2r --max-episodes 2

# full R2R-CE val-unseen on 4 GPUs, 4 workers per GPU
python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset r2r --gpus 0,1,2,3 --workers-per-gpu 4

# full RxR-CE val-unseen
python scripts/evaluate.py --checkpoint checkpoints/GlanceNav/stage3_rl --dataset rxr --gpus 0,1,2,3 --workers-per-gpu 4
```

Use `--mode test` for a fixed sample of 100 episodes per dataset and `--mode full` for the entire split.
With `--dataset both`, one command evaluates both datasets and writes `summary.json` alongside
`r2r/merged/` and `rxr/merged/`. On the default `val_unseen` split, full mode evaluates 1,839 R2R-CE episodes
and 3,669 English guide RxR-CE episodes. Give each run its own `--out` directory.

```bash
python scripts/evaluate.py --checkpoint results/sft/stage1_joint/checkpoint --dataset both --mode test --gpus 0,1,2,3 --habitat-renderer mesa --out results/sft/stage1_joint/habitat_test100
python scripts/evaluate.py --checkpoint results/sft/stage1_joint/checkpoint --dataset both --mode full --gpus 0,1,2,3 --habitat-renderer mesa --out results/sft/stage1_joint/habitat_full
```

`--checkpoint` is a GlanceNav model directory. The model process runs with the Python of the `glancenav` Conda
environment; use `--model-python` to choose another one. The script splits the episodes into contiguous shards in
the evaluator's scene order, runs the shards on the GPU workers, and merges them. When it finishes, it prints the
metrics next to the paper's numbers:

```
results/stage3_rl/r2r_val_unseen/
├── r2r/shard_00/{episodes.jsonl, summary.json, evaluation_contract.json, runtime.json}, shard_00.log, ...
└── merged/{episodes.jsonl, summary.json, evaluation_contract.json}
```

- **`episodes.jsonl`** has one record per episode: actions, success, SPL, distance to goal, oracle success,
  trajectory length, nDTW (RxR-CE) and wall time.
- **`evaluation_contract.json`** records the SHA256 of the checkpoint, base model, episodes, Habitat
  configuration and evaluation source, so results from different machines can be compared.
- **Resuming.** Rerun the same command to resume an interrupted evaluation. Finished episodes are kept, and
  completed shards are skipped. Rerunning with a different worker count schedules the saved shards on the new workers.
- **Crashes.** A shard whose model process crashes (for example, out of host memory) is restarted up to
  `--max-retries` times.
- **Throughput.** On an RTX PRO 6000 Blackwell, one worker takes about 30 s per R2R-CE episode and 40 s per RxR-CE
  episode for Stage 3. The launcher defaults to four workers per GPU and four concurrent model loads.
  Multi-worker launches default to two OpenMP and two Mesa threads per worker, with overrides via
  `OMP_NUM_THREADS` and `LP_NUM_THREADS`. Full runs use two contiguous shards per worker slot for dynamic scheduling.
- **RGB transport.** The launcher passes frames through a shared memory map by default. Use `--rgb-transport base64`
  for the original transport. RxR records the trajectory during simulation and computes nDTW when read.
- **Inference.** The launcher defaults to exact inference. `--fast-inference` enables batched action verification and writeback, fused recurrent kernels
  for short responses, and fused causal convolution when `causal-conv1d` is available. The model server also searches
  `<model-python-prefix>/opt/causal-conv1d` for an isolated installation. Batched execution can change FP32
  drift scores and selected frames through numerical rounding. Give runs with this flag their own `--out` directory.

**Protocol.** 640×480 RGB observations with a 79° horizontal field of view, a 0.25 m forward step, 15° turns, at most
500 actions per episode, success within 3 m of the goal, greedy decoding and seed 42. The model receives only the
RGB stream and the instruction: no depth, panorama, odometry or map. Each episode starts with an empty memory.

### Reproducibility

Every input of our evaluation is pinned: the evaluation source, the package versions, Habitat 0.2.4, and the SHA256
of episodes, scenes, the base model and the configurations; every run also records the SHA256 of the checkpoint.
Decoding is greedy, so on one machine a rerun reproduces every action of the recorded run. Our results used a headless
build of Habitat-Sim 0.2.4 from source (the same commit as the Conda package) with Python 3.10. Across machines,
the GPU kernels and Habitat's renderer can produce slightly different numbers. The policy then sometimes takes a
different action late in an episode, and the episode continues differently from there. In our runs on different
machines, SR varied by about one point on R2R-CE.

## Repository layout

```
configs/eval/                  Habitat task configurations, RxR-CE agent episode list, data and base model checksums
scripts/
  check_data.py                verifies the data and the base model against the checksums
  evaluate.py                  sharded evaluation, merging and metrics
src/qwen_vl/
  eval/habitat_r2r.py          closed-loop evaluator (simulator process)
  eval/metrics.py              SR, SPL, NE, OS, nDTW and the summary
  stream/server.py             model process: one streaming session per episode
  stream/session.py            one step: append the observation, decode the action, update the memory
  memory/                      streaming memory: recent window and keyframe bank ranked by Gated DeltaNet state drift
  models/                      Qwen3.5 navigation wrapper and memory-aware streaming forward pass
  data/                        prompt and observation serialization
  runtime.py                   model and checkpoint loading
third_party/habitat_extensions RxR-CE dataset and measures for Habitat-Lab 0.2.4 (from VLN-CE via SpatialStack)
tests/                         checks that run without a GPU or simulator
requirements.txt               model environment (Python 3.12)
requirements-habitat.txt       Habitat environment (Python 3.9)
```

The model package keeps its internal name `qwen_vl` and contains only what evaluation needs. Each checkpoint's
`navigation.json` records its prompt, tokenizer and memory configuration; loading a checkpoint fails if they do not
match the code.

## Troubleshooting

- **Installing FlashAttention.** See the
  [FlashAttention installation notes](https://github.com/Dao-AILab/flash-attention#installation-and-features). When
  pip compiles it, this needs the CUDA toolkit and takes a while; set `MAX_JOBS` to limit memory use.
- **`ImportError: libOpenGL.so.0` or `libEGL.so.1` when importing Habitat-Sim.** Install the system OpenGL and EGL
  libraries (Ubuntu: `sudo apt install libopengl0 libegl1`).
- **EGL or renderer errors.** Habitat renders headless through EGL on the GPU. Check that the NVIDIA EGL libraries
  are installed and that the GPU is visible. To see the renderer's messages in the shard logs, run with
  `HABITAT_SIM_LOG=Debug MAGNUM_LOG=verbose`.
- **"The fast path is not available" warning.** This message from Transformers is expected. The gated delta rule
  always runs with flash-linear-attention kernels (the model refuses to load otherwise). Only the short convolution
  uses the PyTorch implementation because `causal-conv1d` is not installed, as in all our runs.
- **Out of GPU memory.** Use fewer `--workers-per-gpu`. An interrupted evaluation resumes when you rerun the
  command; change `--out` if you change the number of workers.

## Citation

```bibtex
@article{dao2026glancenav,
  title   = {GlanceNav: Efficient Vision-and-Language Navigation
             with Streaming Memory and Counterfactual Rewind},
  author  = {Dao, Anh and Pham, Quan-Dung and Le, Danh Vinh and
             Le, Tuyen Pham and Nguyen, Quan and Shang, Yuzhang},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

GlanceNav builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention),
[FlashAttention](https://github.com/Dao-AILab/flash-attention), [Habitat](https://aihabitat.org/) and
[VLN-CE](https://github.com/jacobkrantz/VLN-CE). The environment setup and the data layout follow
[JanusVLN](https://github.com/MIV-XJTU/JanusVLN). Third-party code in this repository is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). We thank the authors of
[R2R](https://bringmeaspoon.org/), [RxR](https://github.com/google-research-datasets/RxR) and
[Matterport3D](https://niessner.github.io/Matterport/).

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party code and the data used for evaluation keep
their own licenses and terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The checkpoints, once released,
are fine-tuned from Qwen3.5-4B and are also subject to its license. Because they are trained on data derived from
Matterport3D, they will be released for non-commercial research use only.
