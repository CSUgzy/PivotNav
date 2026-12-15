# GlanceNav Conda 环境

## 已安装的环境

| 环境 | 用途和版本 | 安装路径 |
| --- | --- | --- |
| `glancenav` | 模型推理，Python 3.12.16、PyTorch 2.10.0+cu129、torchvision 0.25.0+cu129、Transformers 5.11.0 | `/dfs/data/GZY/miniconda3/envs/glancenav` |
| `glancenav-habitat` | 无窗口模拟器，Python 3.9.23、Habitat-Sim 0.2.4（headless）、Habitat-Lab 0.2.4 | `/dfs/data/GZY/miniconda3/envs/glancenav-habitat` |

## 启动评测

```bash
cd /dfs/data/GZY/workspace/GlanceNav
source /dfs/data/GZY/miniconda3/etc/profile.d/conda.sh
conda activate glancenav-habitat
python scripts/evaluate.py --help
```

评测脚本在 Habitat 环境中运行，默认用同级 `glancenav` 环境的 `bin/python` 启动模型子进程。模型环境在其他位置时，用 `--model-python` 指定其 Python 的绝对路径。

评测需要 GlanceNav checkpoint、README 指定版本的 Qwen3.5-4B 基础模型，以及 Matterport3D 场景和对应的 R2R-CE 或 RxR-CE 数据。可通过 `--checkpoint`、`--base-model` 和 `--data-root` 指定已有文件的位置。准备方式见 [Data](../README.md#data) 和 [Checkpoints](../README.md#checkpoints)。

## CUDA 和 FlashAttention

- 模型环境使用 CUDA 12.9 版 PyTorch。当前机器的 NVIDIA H200 和 590.48.01 驱动已验证可用。
- FlashAttention 2.8.3 使用 conda-forge 的 `py312he4cb518_3` 预编译包。系统自带的 `libstdc++` 缺少该包需要的 `CXXABI_1.3.15`。模型环境中的 `/dfs/data/GZY/miniconda3/envs/glancenav/lib/python3.12/site-packages/glancenav_libstdcxx.pth` 会在 Python 启动时加载同一环境的 `lib/libstdc++.so.6`，因此 Habitat 启动模型子进程时也会应用此配置。
- 本机 H200 的 NVIDIA EGL 可以创建上下文，但 Habitat 0.2.4 实测输出固定花屏。运行 `scripts/evaluate.py` 时传入 `--habitat-renderer mesa`，让 Habitat 使用 Mesa llvmpipe 渲染，模型仍通过 `--gpus` 选择 CUDA 设备。Mesa 评测结果带 `_mesa` 后缀，评测契约记录渲染选项。[渲染检查原始帧和日志](../results/habitat_render_check/)

## 验证结果

- 模型环境的 `python -m pytest -q tests` 共通过 18 项测试。两个环境的 `python -m pip check` 均通过。
- 通过评测脚本默认选择的模型 Python，在 H200 上运行了 FlashAttention 和 FLA 的 GPU 算子。
- 使用 Mesa 和原评测配置在 R2R 第 10 集、RxR 第 10071 集测试。两个回合各执行 6 个转向或前进动作，每步均更新 640×480 RGB。转向测得约 15°，两次前进各约 0.25 m。按评测传输格式编码再解码，像素完全一致。相同动作在 NVIDIA EGL 下也改变相机位姿，但 6 步 RGB 的哈希均与首帧相同。[R2R 画面](../results/habitat_render_check/mesa/r2r/sequence.jpg) · [RxR 画面](../results/habitat_render_check/mesa/rxr/sequence.jpg)
