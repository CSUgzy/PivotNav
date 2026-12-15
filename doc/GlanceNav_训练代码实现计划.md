# GlanceNav 训练代码实现计划

**首个交付物**是一份在本机 H200 上从 Qwen3.5-4B 训练出的 Stage 1 导航 checkpoint。它应能由现有 `load_checkpoint()` 严格加载，并由 `scripts/evaluate.py` 从 RGB 和指令独立跑完 Habitat 回合。第一轮只用 R2R 小样本定位实现错误，再扩展到 R2R 与英文 RxR 的整集监督训练。得到能导航、也会自然走错的冻结策略后，就能开始 Idea 1 的岔口配对实验。DAgger 与 CoRe 分别作为第二、第三阶段交付。[加载接口](../src/qwen_vl/runtime.py) · [Idea 1 研究计划](Idea1_推理期记忆回卷研究计划.md)

## 一、现有资产和数据口径

| 已核对的资产 | 对训练的意义 |
| --- | --- |
| 本机可见 1 张 H200，已有固定版本的 `checkpoints/Qwen3.5-4B/` | 从基础权重初始化，沿用当前模型和 Habitat 两套环境。论文 Stage 1 的 13.5 小时来自 4 张 H100，本机耗时由先导实测估算。[环境](env.md) · [论文 §4.1](https://arxiv.org/pdf/2611.30900) |
| `checkpoints/Qwen3.5-4B-glancenav-smoke/` 已有合规的 `navigation.json` 和完整权重 | 可用作导出与回读的样例。该权重未经导航训练，内含测试用的合成漂移阈值。新训练需记录自己的阈值来源。[已有测试记录](Idea1_推理期记忆回卷研究计划.md) |
| R2R 的 10,819 条训练标注均能按 episode ID 对应到 RGB 轨迹目录。RxR 有 19,996 条英文 guide 训练标注，其中 19,705 条有对应目录 | 目前共有 30,524 条目录匹配，逐帧完整性待审计。另 291 条英文 RxR 可用 Habitat 按 GT 动作补帧，若首轮跳过则保存缺失 ID 和实际训练规模。两套数据的 train 标注、GT 和 val-unseen 评测文件均已就位。[数据布局](../data/datasets) |
| 已有 JanusVLN 的逐步对话索引、640×480 RGB 和 DAgger 压缩包 | SFT 优先用官方 episode 指令、GT 动作和已有 PNG 重新组集。原对话中的提示词和历史图像组织属于另一套模型。已有 DAgger 数据可作离线对照，正式 Stage 2 记录当前策略实际访问的状态。 |

## 二、Stage 1 如何落地

| 顺序 | 实现内容 | 验收条件 |
| --- | --- | --- |
| 1. 建 episode 索引 | 以 `(dataset, split, episode_id)` 连接指令、场景、GT 和帧目录。RxR 只取 `en-US` 与 `en-IN` 的 guide。按数值步号排序，检查缺帧、重复帧、四动作映射与末尾 STOP。存相对路径，索引可重建。开发集从训练场景按场景留出，并保存划分清单 | 先逐帧核对两种数据各 8 集，抽查连续“转向→前进→STOP”的观测是否对应**动作前**画面，再扫描全量、输出异常 ID。已抽查 R2R 第 4991 集，64 个 PNG 与 64 个 GT 动作数量吻合，末步为 STOP |
| 2. 做短序列参考实现 | 复用当前序列化器和位置游标。先用短序列、显式因果 mask 实现可反向传播的训练前向，逐层构造与在线策略一致的可见历史。现有流式前向和缓存作为 teacher-forcing 对照 | 同一串 RGB 和动作对齐逻辑位置、可见帧 ID、动作 token 的 logits。用超过 8 步的序列覆盖关键帧淘汰，扰动未来帧时，先前步的可见集合和输出应保持一致 |
| 3. 训练并导出首个 checkpoint | 从固定基座初始化，冻结视觉编码器。单卡先对语言层使用 LoRA，核实目标参数确有非零梯度。用 8–16 个短 episode 过拟合，保存训练断点并合并适配器导出 | 能记住少量专家动作，四类动作均参与验证。中断续训能接续步号、学习率和采样进度。导出前后在同一输入上的动作一致。用现有 evaluator 在 Mesa 下跑完 2 集，核查非法动作、持续原地转圈和强制 STOP |
| 4. 扩展到整集 SFT | 用分层块稀疏注意力替换短序列参考实现中的稠密 mask，保留 GDN 跨步梯度。先跑 R2R 数百集及固定开发集，再扩到完整训练清单与英文 RxR | 报告训练与在线 teacher-forcing 的一致性、每秒监督动作数、峰值显存、闭环 SR/SPL、超时率和 STOP 表现。根据实测吞吐估算剩余 GPU 小时，再安排全量训练 |

**序列与损失。** 每集仅写入一次指令前缀，随后交替追加本步 RGB、规范动作文本、EOS 和分隔符。GT 的 Habitat ID 为 `0 STOP / 1 前进 / 2 左转 / 3 右转`，与模型四分类下标顺序不同，统一以仓库的动作表转换。训练做因果位移，在应答文本和 EOS 位置计损失。依论文式（5），先对每个动作的应答 token 求平均，再对该集动作求平均。视觉、指令与分隔符只作上下文。在监督位置计算词表 logits，可避免为数万视觉 token 展开整张词表。[动作表](../src/qwen_vl/contracts.py) · [序列化器](../src/qwen_vl/data/episode_serializer.py) · [论文 §3.3](https://arxiv.org/pdf/2611.30900)

**训练前向是主要工程量。** 现有注意力后端针对已裁剪缓存的流式追加，要求单条无 padding，且不接收显式 mask。在训练路径中，8 个全注意力层的可见集合分别由指令前缀、含当前步的最近 4 组、最多 4 个旧关键帧的视觉行组成，组内遵守因果顺序。24 个 GDN 层读取整条序列。沿用现有打分和并列裁决规则，在对应层用当前权重的隐藏状态做无梯度打分。被选中的 K/V 与 GDN 递推保留梯度。长集使用稀疏掩码、激活重计算和长度分桶。若单卡先采用截断反传，单列该实验并记录截断长度。[流式前向](../src/qwen_vl/models/episodic_forward.py) · [注意力后端](../src/qwen_vl/stream/window_attention.py) · [记忆契约](../src/qwen_vl/memory/contract.py)

**数值一致性。** 先在短 episode 比较稠密训练前向与流式重放，再在 64、128 步比较稀疏训练前向与流式重放。在相同权重下记录逐层选中帧、应答 token 首选一致率、logits 均方根误差及首次分歧步。论文报告的参考值为首选 token 一致率 99.5%–100%、关键帧行一致率 99.4%–99.7%、logits 均方根误差约 0.03。出现明显偏差时先查 mask、步边界与 mRoPE，再扩大训练。[论文 §4.2](https://arxiv.org/pdf/2611.30900) · [位置游标](../src/qwen_vl/stream/positions.py)

**校准、存档与复现。** 用固定的训练子集记录各打分层的状态范数，为分母下限选定并记录校准规则、样本 ID 和哈希。未公开的校准细节、LoRA 层、秩、学习率和优化器均作为本地实现选择，连同种子、可训练参数量和数据清单随实验保存。训练断点应包含优化器、调度器、随机状态及采样位置。另导出供评测器使用的完整 wrapper 权重 `model.safetensors` 与由 `serializer.metadata()` 生成的 `navigation.json`，校验共享权重、漂移阈值哈希及严格回读。[模型封装](../src/qwen_vl/models/nav_model.py) · [加载契约](../src/qwen_vl/runtime.py)

## 三、Stage 2 与 Stage 3

| 阶段 | 怎么做 | 如何判断值得继续 |
| --- | --- | --- |
| Stage 2 · DAgger | 用自训 Stage 1 在训练场景闭环采集，记录每步 RGB、策略预测、实际执行动作、最短路专家动作和接管区间。后续历史写入实际动作，各访问状态监督专家动作。两个文本动作长度或前缀不同时，从同一观测状态单独 teacher-force 专家应答，再沿实际执行流继续。按原文处理近目标 STOP 修正并混合专家演示 | 构造“策略左转、专家前进”的测试，分别核对后续历史和本步 loss。固定同一批采集轨迹，比较监督专家动作与监督执行动作两种做法。在同一开发集报告 SR、SPL、重复转向、超时与提前 STOP |
| Stage 3 · CoRe | 从 Stage 2 起步。先实现可复现的采样 rollout 与 GRPO 对照，保存采样概率、动作和策略版本。依论文式（6），距离相对先前最低点首次回升约 1 m 时锁定此前最近点，主轨迹结束后恢复位姿和完整模型记忆。专家最多接管 16 步，再交还策略。主分支共享前缀权重置零，专家获得正回报差权重，策略续跑获得带符号权重 | 先在少量训练指令核对恢复后首帧、位置、记忆、剩余动作预算及各段 token 权重。再以相同 Stage 2 权重、指令和 rollout 预算比较 GRPO 与 CoRe。论文完整设置为 R2R/RxR 各 500 条训练指令，每条 4 条主 rollout。[论文 §3.4、§4.4](https://arxiv.org/pdf/2611.30900) |

**接入 Idea 1 的时机。** 在固定开发集用自训 Stage 1 统计有进展的回合、成功回合、自然走错岔口事件的数量和场景分布。若能覆盖多个场景且出现可配对的自然错误，即冻结该 checkpoint 开始记忆回卷先导。若主要失败是输出非法动作或终步超时，先修 SFT 或推进 DAgger。后续用 Stage 2/3 验证机制能否迁移，每轮配对比较使用同一份权重。[配对实验](Idea1_推理期记忆回卷研究计划.md)

## 四、实施顺序与评测口径

1. **第一轮只交付 SFT 最小闭环。** 拟新增 episode 索引器、训练前向、`scripts/train_sft.py` 和导出函数。成功标志是一条命令能从本地基座完成小样本训练、保存断点、导出权重，再从现有评测入口读回。首轮代码评审优先看帧与标签对齐、跨窗口 mask、梯度和权重回读。
2. **完成 SFT 基线后再做在线采集。** 把训练策略、专家和共享的“提交实际动作”接口串起来。该接口可同时服务 DAgger 和 Idea 1 的强制偏航与返回实验。CoRe 的训练快照复用这套会话边界，另存模拟器和任务计时状态。
3. **按阶段保存可比较的结果。** 小样本过拟合用于调试，调参与挑 checkpoint 使用固定开发集，冻结后在 R2R/RxR val-unseen 上运行全量评测。沿用本机已验证的 `--habitat-renderer mesa` 和相同的解码协议。保存 SR、SPL、NE、RxR nDTW、失败率、GPU 型号与训练时长。原文 R2R 的 Stage 1/2/3 SR 为 52.4/63.7/71.9，RxR 为 56.6/67.2/73.6，用作对照。两集接口测试只验收运行链路，导航能力由独立开发集与全量结果衡量。[评测入口](../scripts/evaluate.py) · [官方结果](../README.md#results)

## 五、Stage 1 扩展与复现

正式训练使用 79° HFOV 重放帧。R2R 用 `vln_r2r.yaml` 的 NavMesh，agent 高 1.5 m、半径 0.1 m。英文 RxR 用 `vln_rxr_rxrce_agent.yaml` 的 NavMesh，agent 高 0.88 m、半径 0.18 m，原始 30° 转向拆成两次 15°。两套数据均在每次动作前渲染 640×480 RGB，相机高 1.25 m。分片的步数上限由该分片最长轨迹决定，回放记录实际 STOP、位姿误差和配置哈希。

在 `glancenav-habitat` 环境分片重放。先导时给每个分片传同一份官方 ID 列表 `--episode-list`，全量重放时省略列表。按测得的 Mesa 帧率调整分片总数与 `LP_NUM_THREADS`。

```bash
for dataset in r2r rxr; do
  for shard in 0 1 2 3; do
    LP_NUM_THREADS=2 python scripts/replay_rxr_sft.py --dataset "$dataset" \
      --num-shards 4 --shard-id "$shard" --report "results/sft/${dataset}_replay_${shard}.json" &
  done
  wait
done
```

在 `glancenav` 环境构建 v2 索引。主线程使用本地序列化器计算指令前缀长度，工作线程并行审计帧目录与逻辑上下文。构建、训练和数值验证入口默认共用 `results/sft/episodes_v2.json`。三条 627 步 RxR 轨迹超过 194,048 token，整集记入异常，场景划分前训练语料上限为 30,812 集、3,126,743 步。缺失重放同样按 ID 记录。

```bash
python scripts/build_sft_index.py --output results/sft/episodes_v2.json
python scripts/train_sft.py --smoke --out results/sft/r2r_debug
python scripts/train_sft.py --dataset r2r --train-limit 320 --dev-limit 32 \
  --eval-every 20 --profile --out results/sft/r2r_pilot
```

指定 `--train-list`、`--dev-list` 可以复用固定的 UID 清单。正式训练默认 rank 32、alpha 64，覆盖全部 MLP、全注意力投影和 GDN 线性投影。GDN 的 `in_proj_a/b` 有效 rank 上限为 16，同时维持 alpha/rank 比例。每个 epoch 全局打乱，独立处理尾批。AdamW 默认累积 8 集，目标 LR 为 1e-4，前 5% 更新线性 warmup。默认 64 条校准轨迹每条最多 128 步，R2R 侧长轨迹配额为四分之一，RxR 侧为二分之一，欠额先用邻近长度桶再用短集补齐，记录实际样本及各层早晚段的截断率。

新训练按层使用 `max(1e-6, 0.5 × p05)` 作为 GDN 漂移分母下限。可用 `--drift-floor-scale` 调整倍率。`calibration.json` 保存规则版本、原始 p05、倍率和最终下限。推理与恢复沿用原训练的冻结下限，旧校准记录按倍率 1 解释。`post_training_drift.json` 给出每层 0–63 步和 64 步以后的截断率。任一非空桶超过 25% 时训练日志输出告警，`verification.json` 记录报告位置、最大值和超限桶。

训练每批编码 32 张 RGB，四个读帧线程并行读图，后台最多预取两批。漂移打分每 16 个动作组扫描一次，沿原分段维持 FP32 状态，FlashAttention 反传重计算复用稀疏索引。导出后的在线推理继续每批编码 1 张 RGB。使用 `--vision-batch 1 --frame-workers 0 --drift-batch 1` 对照优化前的批处理口径。

`--stop-after 12` 暂停在第 12 次更新，再用同一配方和 `--resume` 恢复。训练日志追加 JSONL，断点默认每 100 步落盘。中间合并导出默认每 500 步运行，保留最近两套合并权重和对应断点，可用 `--resume-from` 在新目录恢复。最终模型合并从权重副本生成并严格回读，之后进行开发集评测。

例如，以下命令从新规则训练的联合快照恢复。原训练使用的 seed、索引、名单和不可变超参数应保持一致。导入检查来源运行、状态哈希和日志长度，仅复制截至指定更新的日志。目标目录保存 `resume_import.json`，已完整发布的来源快照从下一步继续。原目录中途退出且导出尚未完成时，使用 `--resume` 会补齐该步快照。

```bash
python scripts/train_sft.py --dataset both --require-complete --deterministic \
  --out results/sft/stage1_branch \
  --resume-from results/sft/stage1_joint/snapshots/step_000500/training.pt
```

联合训练的固定开发面板默认含 R2R 和 RxR 各 16 集，单侧不足时由另一侧补齐。`dev_step_*.json` 的 `metrics` 是汇总指标，`by_dataset` 分别记录动作命中数、分母和准确率。默认在第 200、400、600 步输出两侧的 STOP 命中数，并用固定的最多 8 条校准轨迹生成 `drift_step_*.json`。同一侧连续三次有 STOP 样本却零命中时，第 600 步报告以 `persistent_zero_stop` 标记。此时结合开发集轨迹检查近目标行为与 STOP 标签。

从开发集 UID 取 episode ID 末段写成 JSON 列表，在 `glancenav-habitat` 下运行固定场景闭环。

```bash
python scripts/evaluate.py --checkpoint results/sft/r2r_pilot/checkpoint \
  --dataset r2r --split train --episode-list results/sft/dev_habitat_ids.json \
  --habitat-renderer mesa --out results/sft/r2r_pilot/mesa
```

在 `glancenav` 环境运行数值对照。用 `--case-file` 保存完整 64/128 步验证名单，`--input-check` 核对位置逐元素相同并报告批量 ViT 特征误差，`--diagnostics` 比较逐段打分并定位首处关键帧分歧。

```bash
python scripts/validate_sft.py --checkpoint results/sft/r2r_pilot/checkpoint \
  --index results/sft/episodes_v2.json \
  --case r2r:train:4991 9 dense --case r2r:train:4991 9 sparse \
  --case r2r:train:4991 64 sparse --future-check --input-check --diagnostics \
  --output results/sft/r2r_pilot/teacher_forcing.json
```

320 集先导核对 dev loss、左右转准确率和闭环 STOP。通过最长可训练回合的反传、长序列一致性和全量索引审计后，使用同一套训练入口启动联合 SFT。

**校准修复复验（2026-12-10）。** 在相同 320 个 R2R 训练回合、32 个开发回合和 40 次更新上，使用 `0.5 × p05` 后，训练后所有非空校准分桶的截断率均为 0%，旧规则的最大值为 99.65%。R2R 64 步与 RxR 128 步的训练／流式首选 token 一致率分别为 99.48% 和 99.48%，logits RMSE 分别为 0.0296 和 0.0275。开发集 STOP 仍为 0/32。全量运行在 200、400、600 步继续检查该指标。[先导验收](../results/sft/review/pilot_acceptance.json) · [完整验证指标](../results/sft/review/floor05_pilot/verification.json)

```bash
python scripts/train_sft.py --dataset both --require-complete \
  --index results/sft/episodes_v2.json --out results/sft/joint
```

### 单机多卡

直接调用 `glancenav` 环境的 Python，确保加载 Transformers 5.11.0。`--gpus` 指定使用的可见 GPU 数量，默认单卡。以下示例使用四张卡。

```bash
/dfs/data/GZY/miniconda3/envs/glancenav/bin/python /dfs/data/GZY/workspace/GlanceNav/scripts/train_sft.py --gpus 4 --dataset both --require-complete --epochs 1 --accumulate 8 --frame-workers 1 --out /dfs/data/GZY/workspace/GlanceNav/results/sft/joint
```

`--epochs 1` 遍历一次选中的训练轨迹。每轮更新数等于训练集数除以全局批大小后向上取整，尾批单独更新。也可用 `--updates` 指定总更新数，两者任选一个。`--accumulate 8` 表示整个节点每次优化器更新最多处理 8 集。每张卡按分到的完整轨迹做前反向，随后同步 LoRA 梯度。`--frame-workers` 按每个进程计算。rank 0 写汇总指标、评测报告和断点。

每次启动会在 `--out/logs/` 下生成带时间和 rank 的日志，记录启动参数、设备、训练进度、续训步数、评测、导出及异常。以上述命令启动多卡时，每个 worker 的原始 stdout、stderr 和异常文件也会保存到 `--out/logs/torchrun/` 的本次运行目录。启动检查失败时，异常留在 launcher 日志中。

`training_metrics.jsonl` 的 `rank_metrics` 记录各 rank 本次分到的轨迹 ID、动作数、处理时间和峰值显存。加 `--profile` 会记录读帧等待、视觉编码、前反向和梯度同步等分项耗时。

首次启动和续训可以共用带 `--resume` 的命令。`--out` 下有 `training.pt` 时恢复已保存的进度。目录尚无训练进度时从第 0 步开始。已有训练产物但断点丢失时，需找回断点或指定新的 `--out`。

```bash
/dfs/data/GZY/miniconda3/envs/glancenav/bin/python /dfs/data/GZY/workspace/GlanceNav/scripts/train_sft.py --gpus 4 --dataset both --require-complete --epochs 1 --accumulate 8 --frame-workers 1 --out /dfs/data/GZY/workspace/GlanceNav/results/sft/joint --resume
```

如需在新目录恢复，使用 `--resume-from` 指向旧的 `training.pt`。两种方式均可切换卡数、GPU 型号和每卡读帧线程数，采样位置与学习率从断点接续。对于正在运行的任务，先让它保存断点并退出，再改变启动进程数。
