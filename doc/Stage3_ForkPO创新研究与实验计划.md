# Stage 3 研究与实验计划（V2.1 执行终稿）· ForkPO（内生分叉配对反事实策略优化）

> **当前定位**：使用当前已验证的研究用 Pilot 底模 `paper_aligned_pilot`（[step_000288](file:///dfs/data/GZY/workspace/GlanceNav/results/s2_dagger/paper_aligned_pilot/waypoint_sync/training/snapshots/step_000288/checkpoint)，开发面板 R2R `64.0% SR / 76.0% OS`，RxR `56.5% SR / 56.0% 自主 SR / 62.83% nDTW`，总超时 `30`；注明其正式 Pilot 门禁状态仍为 `pause`，仅 `oracle_success_gap` 1/13 未过，完全适合作为 Stage 3 创新原型底模）在本机 `2×H200` 上并行推进 Stage 3 验证；另一台机器同步完成全量 `28,735` 集 Stage 2 采集。待 Full Stage 2 冠军底模落盘后，零重构切换 `--init-checkpoint` 产出最终论文成绩。
>
> **硬约束**：
> 1. **Track 1 无外部数据**：严格仅使用 `episodes_v2.json` 训练集（R2R-CE + 英文 RxR-CE，零泄露 4 个留出开发场景）；
> 2. **纯 RGB 贪心 `exact` 评测**：推理期严禁使用里程计、防转圈启发式或任何特权信息；
> 3. **双机共享盘红线**：另一台机器正在运行全量 Stage 2 采集，**严禁修改**以下 5 个冻结文件：`scripts/collect_s2_dagger.py`、`scripts/paper_aligned_dagger.py`、`src/qwen_vl/stream/session.py`、`src/qwen_vl/stream/server.py`、`src/qwen_vl/eval/habitat_r2r.py`。Stage 3 全部代码隔离在 `src/qwen_vl/stage3/` 与 `scripts/stage3_forkpo/`，实验产物统一写入 `results/s3_forkpo/`。

---

## 一、创新定位与文献边界（吸收原论文 Table 10 核查修订）

### 1.1 与既有工作的清晰边界
- **GlanceNav 原论文 Stage 3（arXiv v2 §3.4 & §4.4 Table 10）**：已包含 `GRPO`（R2R `64.3% / 66.5%`）、**`Self-rewind`**（DTG 回卷后无专家自探索：R2R `67.3%`，失败救回 `101/343 = 29.45%`）与 **`CoRe`**（DTG 回卷 + 专家最多 16 步：R2R `68.7%`，失败救回 `170/338 = 50.30%`）。因此，“无专家回卷探索”本身不再作为主创新主张，**`Self-rewind` 必须纳入全部核心对照**。
- **相关 LLM RL 文献**：需在相关工作中主动区分 *Beyond the 80/20 Rule*（高熵少数 token 驱动 RL）与 *TreeRL*（文本空间 on-policy 树搜索）——物理具身闭环导航面临多步视觉观测耦合、混合注意力+递归记忆（GDN）不可随意切分、以及导航终止决策（STOP）与路径效率（SPL/nDTW）耦合等独特挑战。
- **对 CoRe 漏停局限的严谨表述**：经实测核对，当前 Pilot 42 条 `OS=1, SR=0` 失败轨迹中已有 39 条（`92.86%`）触发过 CoRe 的 DTG 回升 $+1\text{ m}$ 条件。因此 CoRe 的核心瓶颈并非“触发不了漏停”，而是：**DTG 几何触发点与真正具备决策价值的动作步存在错位，单次历史最近点回卷及最短路专家接管未必提供有效的自主 STOP 监督，且单条主轨仅回卷一次难以覆盖多个关键决策点**。

### 1.2 收敛后的三项可独立验证的核心贡献（**ForkPO**）

1. **贡献一 · 内生分叉点定位与三类分叉解耦（Intrinsic Fork Localization）**
   - 仅利用流式策略内生信号定位可纠正决策，无需特权 DTG 触发与在线专家接管：
     - **完整动作序列概率边际差**：严格区分贪心单 token 解码与完整动作序列对数概率排序，基于 4 动作序列概率计算 $m_t = p_{(1)}(t) - p_{(2)}(t)$；
     - **已有 8 层 GDN 状态漂移（`GDN-8`）**：直接复用当前权重 [navigation.json](file:///dfs/data/GZY/workspace/GlanceNav/results/s2_dagger/paper_aligned_pilot/waypoint_sync/training/snapshots/step_000288/checkpoint/navigation.json#L108) 中已配置的 8 层 GDN（`2,6,10,14,18,22,26,30`）`net_state_drift`（详见 [drift.py](file:///dfs/data/GZY/workspace/GlanceNav/src/qwen_vl/memory/drift.py#L190)），先验证 `GDN-8` 信号有效性再决定是否扩展 `GDN-24`；
   - **三类分叉严格解耦（动作集合互不重叠，堵住 STOP 混用漏洞）**：
     - 统一措辞为“排除原始执行动作后的最高概率合法候选”（避免逐 token greedy 动作与完整序列概率 Top-1 不一致）；
     - **`Navigation fork`**（候选位置：原动作为移动动作，非第 500 步）→ 允许替代动作集合为 `{FWD, LEFT, RIGHT} \ {a_orig}` 中完整序列概率最高者（不与 `STOP` 重叠）；
     - **`Stop-now fork`**（候选位置：原动作为移动动作）→ 允许替代动作集合为 `{STOP}`（**零额外仿真步数**，直接按前缀轨迹瞬时评估精确反事实终止回报，专治漏停）；
     - **`Continue fork`**（候选位置：原动作为**自主 STOP**；严格排除超时强制 STOP 与第 500 步，不允许通过分叉额外获得超出 500 步的动作预算）→ 允许替代动作集合为 `{FWD, LEFT, RIGHT}` 中完整序列概率最高者（专治早停）。
   - 核心待证命题：**能否仅凭内生信号，在同等交互预算下超越特权 DTG 触发的 `Self-rewind`（以及 `DTG+Top2`）？**

2. **贡献二 · 配对反事实局部偏好 + 自主后缀策略梯度（ForkPO 优化目标）**
   - 解决“确定性强制替代动作不属于 on-policy 采样”的理论偏差，将训练目标明确拆为两项：
     - **分叉点配对局部偏好项 $\mathcal{L}_{\text{fork}}$**：在完全相同的历史状态 $h_t$ 上，令 $a^+ = \arg\max_{a \in \{a_1, a_2\}} R_a$、$a^- = \arg\min_{a \in \{a_1, a_2\}} R_a$，构造回报差加权的双向局部偏好损失：
       $$\mathcal{L}_{\text{fork}} = -w_t \log \sigma\!\left(\beta\left[\log\frac{\pi_\theta(a^+|h_t)}{\pi_{\text{ref}}(a^+|h_t)} - \log\frac{\pi_\theta(a^-|h_t)}{\pi_{\text{ref}}(a^-|h_t)}\right]\right), \quad w_t = \min(|\Delta R_t|, c)$$
       利用同状态下的配对回报差构造双向局部偏好监督，避免将确定性选取的替代动作错误视为 on-policy 样本，并通过两侧重复续跑评估偏好标签的稳定性（不宣称对期望回报策略梯度无偏）；
     - **自主后缀策略梯度项 $\mathcal{L}_{\text{suffix}}$**：仅对分叉之后由策略按真实随机采样（非 greedy）生成的后缀动作 $j > t^*$ 计算带配对回报差优势的策略梯度（配 KL 锚定至 S2 底模）：
       $$\mathcal{L} = \mathcal{L}_{\text{main}} + \lambda_f \mathcal{L}_{\text{fork}} + \lambda_s \mathcal{L}_{\text{suffix}} + \beta_{\text{KL}} \mathcal{L}_{\text{KL}}$$
   - **关键消融**：`Fork-only` vs `Suffix-only` vs `ForkPO`，正面回答核心科学问题——*“发现成功分支后，导航模型只需纠正关键分叉动作，还是需要同时学习整段长后缀？”*
   - **正例保护与去偏**：训练中保留一定比例的**成功主轨迹**（对其高不确定度步做反事实校验，保护原本正确决策不被过度翻盘，避免纯失败样本选择偏差）。
   - **审慎表述**：在完成同一分叉点**原动作与替代动作双侧** 3–5 种子重复续跑的方差与偏好翻转率实测前，统一使用“**配对反事实回报差**”表述，不提前宣称“低方差因果信用”。

3. **贡献三（后置至 Phase 2B）· `Tree-BA-GDN` 共享前缀树形训练优化**
   - 算法收益验证通过后，再将 Stage 2 已验证的 [dagger_gdn.py](file:///dfs/data/GZY/workspace/GlanceNav/src/qwen_vl/training/dagger_gdn.py) 扩展为长后缀多分支树形伴随算子，同步处理分支后独立演化的 keyframe bank 与视觉/注意力可见集合；
   - 不预设 2–4× 加速口径，按实测分别汇报：GDN kernel 加速比、整模型训练步时加速比、峰值显存、以及含 rollout 的端到端 GPU 小时。

---

## 二、核心工程与评测契约（严禁触碰 5 个冻结文件）

### 2.1 隔离流式扩展（`src/qwen_vl/stage3/`）
- 在 `src/qwen_vl/stage3/` 中继承 [StreamSession](file:///dfs/data/GZY/workspace/GlanceNav/src/qwen_vl/stream/session.py#L41) 实现 `Stage3Session`，并配套独立的 `stage3` server 入口（不修改 `session.py` / `server.py`）。
- 完整状态快照与物理时间轴回卷契约（恢复时必须逐项覆盖且禁止分支间可变共享）：
  - 模型与记忆侧：KV cache、FP32 GDN recurrent states、GDN convolution state、`memory.scorers`（含卷积尾部）、keyframe bank / groups（深复制）、`positions.mrope_cursor`、`memory_step`、以及核对/恢复模型 `rope_deltas`；
  - 会话与采样侧：真实物理步 `next_step`、清空 `last_request / last_result / pending_proposal`、可控 RNG（支持重放模式与独立探索模式）；
  - **显存安全快照策略（杜绝 500 步全存爆显存）**：严禁每步常驻 GPU 快照（单份约 136 MiB，500 步约 66 GiB）。Phase 0A 实测并择优选用以下两套方案之一：
  - **方案 A（两遍重放）**：第一遍只记录各步候选信号，离线完成跨方法选点与去重后，第二遍按原动作重放并仅在命中的少数分叉步保存快照；
  - **方案 B（稀疏检查点）**：每 32–64 步保存一份快照（整轨仅 ~1–2 GiB），分叉时从最近检查点恢复并补跑中间动作。
- 逐位验收复用 [validate_idea1.py](file:///dfs/data/GZY/workspace/GlanceNav/scripts/validate_idea1.py#L21) 的严格状态比较逻辑，并在 500 步长轨迹、多 worker 并发下压测峰值显存与综合吞吐。

### 2.2 Habitat 两层回卷与防未来泄露契约
- 核查本机 Habitat 0.2.4 与 [measures.py](file:///dfs/data/GZY/workspace/GlanceNav/third_party/habitat_extensions/measures.py) 后采用**两层防泄露机制**：
  1. **物理状态回卷**：精确恢复 `agent position / rotation`、`_elapsed_steps`、`_episode_over`、`is_stop_called` 及必要仿真器状态；
  2. **独立指标重算**：全部奖励与评测指标（`DTG / Success / SPL / OS / nDTW / collisions`）严格基于**“真实共享前缀轨迹 + 分支后缀轨迹”独立重算**，彻底杜绝主轨迹未来状态污染 `OracleSuccess` 与 `nDTW`；
- **硬验收**：先以“从 step 0 完整前缀重放”为基准，验证快速快照恢复与之 **bit-exact 一致**，并验证**分支执行顺序无关**（先跑分支 B 再跑 C 与先跑 C 再跑 B 结果逐位一致）。

### 2.3 奖励契约与公平对照规则
- 定义严格自主成功与自主 SPL（杜绝超时强停混分）：
  $$S_{\text{auto}} = \mathbf{1}[\text{Success}=1]\cdot\mathbf{1}[\neg\text{forced\_stop}]\cdot\mathbf{1}[\text{valid}], \quad \text{SPL}_{\text{auto}} = \text{SPL}\cdot\mathbf{1}[\neg\text{forced\_stop}]$$
- 明确区分两套奖励（同一主对照表内所有方法必须共用同一套奖励）：
  1. **Paper reward**：对齐原论文 §3.4（失败为 0，成功后按停止距离线性调整），保证 `GRPO / Self-rewind / CoRe` 复现公信力；
  2. **ForkPO shaped reward**（候选初值，独立消融）：
     - R2R：$R_{\text{R2R}} = S_{\text{auto}} + 0.5\,\text{SPL}_{\text{auto}} + 0.2\,P - 0.3\,F$
     - RxR：$R_{\text{RxR}} = S_{\text{auto}} + 0.3\,\text{SPL}_{\text{auto}} + 0.4\,\text{nDTW} + 0.15\,P - 0.3\,F$
     （其中 $P$ 为裁剪后的目标距离进展，$F$ 为超时强停标志）；
- 全程监控防作弊指标：极早 STOP 比例、自主 STOP 成功率、超时强停“伪成功”占比、成功/失败轨迹回报分布重叠度、以及未达目标却高 nDTW 样本数。

---

## 三、分阶段执行路线（按实测预算推进，先证伪再扩训）

### Phase 0A · 工程闭环与小规模校验（`10 R2R + 10 RxR` 失败轨，约 20–30 分钟，`2×H200`）
- 验收 `Stage3Session` + 独立 server + Habitat 两层回卷：
  1. 完整前缀重放 vs 快速快照恢复 bit-exact 一致；
  2. 分支执行顺序无关（`B→C == C→B`）；
  3. 完整 4 动作序列 `log_probs` / `margin` 与 `GDN-8` `net_state_drift` 可正确提取；
  4. 实测真实吞吐（steps/s、单次快照/恢复耗时、4 动作打分开销），据此精确折算 Phase 0B 耗时。

### Phase 0B · 100 条失败轨多基线离线分叉诊断（`50 R2R + 50 RxR` 失败轨，预计 2–4 小时，`2×H200`）
- 严格从 `episodes_v2.json` 训练集（固定种子 `429`，零开发场景泄露）顺序扫出 `50 R2R + 50 RxR` 失败轨（同时保存全部扫描集——含成功主轨——及互斥四类失败分类：`OS=1 自主失败` / `OS=1 超时失败` / `OS=0 自主失败` / `OS=0 超时失败`），所有方法共用同一批主轨迹。
- **双续跑协议严格冻结**：
  - **`Greedy-paired`**（原动作后缀 Greedy + 替代动作后缀 Greedy）：Phase 0B 主诊断协议，干净检验“仅改变单步分叉动作能否翻转成败”；
  - **`Sample-paired`**（原动作后缀与替代动作后缀**双侧均按真实策略重采样 3–5 次**，禁止只重采样替代动作而固定已失败原轨）：用于 20 个高价值分叉点的偏好稳定性与方差检验（以及后续 RL 训练协议）。
- **精确全局去重与双口径成本**：
  - 分支去重键固定为 8 元组：`(rollout_uid, fork_step, first_action, continuation_mode, expert_horizon, sampling_config, remaining_budget, seed)`；所有分支严格共享剩余动作预算（总步数不超过 500）；
  - 分别汇报 **理论交互成本**（各方法独立运行的步数，用于论文公平效率对比）与 **实际交互成本**（跨方法去重后的工程实跑步数）。
- **主对照矩阵 + 低成本增强诊断**（预注册 `Margin+Stop` 为主候选方法，其余为消融与基线；`Self-rewind` / `CoRe` 同时报原生单分支与同位置多种子等预算结果，无触发轨计入总体分母并单报触发覆盖率；Greedy 下 `DTG+Top2` 报原生单分支或按其余合法候选扩展并注明口径）：

| 组别 | 分叉点选择 | 分叉动作 | 验证目的 |
|---|---|---|---|
| `Random-K` | 均匀随机 | 合法替代动作 | 零智能下界 |
| `Action-matched Random-K` | 匹配 `Margin-K` 的原动作类型与相对位置 | 合法替代动作 | 剥离动作类型与位置偏差的强随机下界 |
| `Margin-K` | 最小序列概率边际 $m_t$（NMS $\ge 6$） | 合法移动替代动作 | 决策不确定度独立贡献 |
| `GDN-8-K` | 最高 8 层 `net_state_drift` | 合法移动替代动作 | GDN 记忆漂移独立贡献（附 `RGB-Diff` / `Action-Transition` 相关性对照） |
| `Margin+GDN-8` | 联合归一化评分 | 合法移动替代动作 | 两内生信号互补性 |
| **`Margin+Stop`（预注册主方法）** | `Navigation` + 零步数 `Stop-now` + `Continue` | 对应严格解耦合法动作 | 内生不确定度 + STOP 专项完整方案 |
| `Self-rewind` | DTG 历史最近点 | 策略自主重采样 | **原论文无专家直接基线**（报原生 + 等预算） |
| `DTG+Top2` | DTG 历史最近点 | 合法替代动作 | 剥离“选点”与“强制替代动作”贡献 |
| `CoRe` | DTG 历史最近点 | 最短路专家接管 $\le 16$ 步 | 专家参考基线（报原生 + 等预算） |

- **必报统计与离线专项诊断**：
  - `Rescue@1`、`Rescue@3`、**每千环境步救回轨迹数**（按理论交互成本计算）、按互斥四类失败拆账；
  - 与 `Random-K`、`Action-matched Random-K`、`Self-rewind`、`DTG+Top2` 的逐集胜/负/平、精确 McNemar 检验 p 值与任务级配对 bootstrap 95% 置信区间（预指定相对 `Self-rewind` 非劣效参考界值 `-5 pp` 仅作筛选参考）；
  - 正向回报差（$\Delta R > 0.1$）与绝对回报差（$|\Delta R| > 0.1$）比例、各方法选点重合率；
  - **GDN 有效性归因（零额外模型开销）**：输出 `Corr(Δ_GDN, Δ_RGB)`、分动作类别 GDN 漂移分布、分叉前一步为 `TURN` 的比例，并对比 `RGB-Diff` 与 `Action-Transition`；
  - **离线 `StopRecall@K`（同时含成功主轨防误停校验）**：离线对比 `Random` / `Max STOP prob` / `Min STOP margin` / `GDN-8 peak` / `STOP+GDN-8` 在漏停轨迹上的召回率与在成功轨迹上的提前误停率；
  - **双侧后缀方差检验**：抽取 20 个高价值分叉点，对原动作与替代动作**双侧**各用 3–5 个随机种子续跑，报告回报差方差与 $(a^+, a^-)$ 偏好翻转率。
- **筛选与独立确认规则**：
  - Phase 0B 定位为研究筛选；若预注册主方法表现清晰优异，可直接启动 Phase 1A 工程与小规模闭环验证，同时保留独立 **Phase 0C** 样本用于对胜出分叉选点方法做无择优偏差的确认性统计检验；
  - 若仅在 `OS=1` 漏停与浅偏航优异、深偏航（`OS=0`）明显弱于 `CoRe`，则评估 Hybrid 预案（自主分叉为主 + 仅全树零救活极难轨补短专家分支）。

### Phase 1A / 1B · 朴素展开验证训练目标与小规模闭环（`128–256` 条指令，`2×H200`）
- **先不写 `Tree-BA-GDN`**，直接采用“逐分支展开 + 梯度累积”保持数值精确与开发敏捷；
- 主实验严格沿用原论文 §3.4 的 **每 batch 一次 on-policy 更新**（此时 $r_t(\theta)=1$，PPO/DAPO clip 边界通常不生效，**DAPO 裁剪退居最低优先级**，仅当开启多 minibatch 更新且实测 `clip_fraction > 0` 时才做独立消融，若 `clip_fraction ≈ 0` 直接取消）；
- 在冻结 `128–256` 条训练指令（含失败轨分叉 + 明确比例的成功主轨正例保护）上，先在 **Paper reward** 下完成 3 臂目标消融：**`Fork-only` vs `Suffix-only` vs `ForkPO`**，检验是否真实提升冻结 `200+200 exact` 面板的官方 SR、自主 SR、SPL、RxR nDTW 且不引起超时/转圈反弹；
- 验证后再在完全可比条件下做 **Paper reward vs ForkPO shaped reward** 独立消融。

### Phase 2 · 1,000 条指令正式等预算五臂对照（`500 R2R + 500 RxR`，`2×H200`）
- 同一 Pilot 底模、严格相等的总环境交互步数预算、同一套奖励，对比五臂：
  1. `S2-Pilot`（基线）
  2. `S3-GRPO`
  3. **`S3-Self-rewind`**（原论文无专家直接基线）
  4. `S3-CoRe`（原论文专家基线）
  5. **`S3-ForkPO`**（我们的方法）
- 汇报全部闭环指标（官方 SR、自主 SR、SPL、OS、`OS−SR`、RxR nDTW、总超时、`spin48`、`blocked_fwd48`）及资源指标（总环境步数、Oracle 专家调用步数、有效梯度组比例、GPU 小时）。

### Phase 2B · `Tree-BA-GDN` 系统优化与数值等价验收
- 在 `ForkPO` 算法收益确立后，将 [dagger_gdn.py](file:///dfs/data/GZY/workspace/GlanceNav/src/qwen_vl/training/dagger_gdn.py) 扩展为多分支树形单扫描算子，通过短/中序列 BF16 与逐分支展开的 `log_prob` 与参数梯度等价验收，并实测 GDN kernel 加速、整模型加速、峰值显存与端到端 GPU 小时。

### Phase 3 · 迁移至 Full Stage 2 冠军底模 + 完整 `val_unseen exact`
- 另一台机器完成全量 `28,735` 集 Stage 2 采集并训出 Full Stage 2 冠军底模后，零重构切换 `--init-checkpoint`，在 `1,000–3,000` 条训练指令上跑完正式版 `ForkPO` 与关键基线，完成完整 `val_unseen exact`（R2R `1,839` + RxR `3,669`）最终榜单验收，直接对标并冲刺超越原论文 Stage 3（R2R `71.9% SR / 63.7% SPL`，RxR `73.6% SR / 59.6% SPL / 70.7% nDTW`）。
