# 焦炉煤气湿法氧化脱硫塔微批分片聚合架构设计

## 1. 业务背景与系统目标

在焦化厂焦炉煤气湿法氧化脱硫工段中，单座脱硫塔通常设有 4 至 6 层喷淋填料区，入口煤气 $\mathrm{H_2S}$ 浓度在 $3000\text{–}8500\,\text{mg/Nm}^3$ 区间波动，高硫配煤工况下瞬时入口负荷会大幅抬升。DCS 仪表按喷淋层异步上报微批遥测，过程中常见检修喷淋头旁路（空槽占位）、分析仪离线哨兵值、跨层乱序到达、局部液泛沟流以及配方参数换版回退。

本系统提供脱硫效率回归模型参数累积与碱液配比建议计算内核，重点保障三项工程性质：

1. **多路径数值对齐**：无论遥测以逐条流式、任意微批切分、全塔合批、乱序到达还是按喷淋层分片并行方式进入，归约得到的有效权重总和、加权损失、特征梯度与更新后系数均保持严格一致。
2. **脏槽位与时间边界隔离**：旁路喷淋槽及填充占位槽在特征统计、异常检测与梯度归约中严格零贡献；超过批次截止时间戳的未来仪表读数在接入层即被截断剔除。
3. **跨模块版本与状态一致性**：SQLite WAL 持久化碱液配方版本、模型检查点与提交日志；归一化、分片归约、参数更新与对账审计严格绑定同一生效配方版本，并发提交由乐观锁保护，异常回滚后高版本脏态不会渗入后续批次。

## 2. 子包依赖拓扑（严格有向无环图）

全部模块仅通过各自的 `__init__.py`、`contracts.py` 与 `service.py` 公开接口交互，依赖关系自底向上构成严格 DAG：

```
Level 0:  tower_state          spray_intake
               │                    │
               ├─────────┬──────────┤
               ▼         ▼          ▼
Level 1:  alkali_norm   sulfur_guard
               │         │          │
               └────┬────┴────┬─────┘
                    ▼         │
Level 2:      tower_reduce    │
                    │         │
                    ▼         ▼
Level 3:        scrub_sched ◄─┘ (reads tower_state)
                    │
                    ▼
Level 4:        gas_audit      review_flow
                    │               │
                    ▼               ▼
Level 5:       scrub_replay ◄─── (reads review_flow)
```

> `stage_drift` 是位于 Level 0/1 之间的无环共享叶子内核：`scrub_sched`（提交前门禁）与 `gas_audit`（对账裁决）共用同一套 `Fraction` 精确加权离散度计算，确保“超限即冻结”在两处判定一致。`batch_review` 是 `review_flow` 的同名别名包。

- **基础层（Level 0）**：`tower_state` 负责 SQLite WAL 存储、乐观锁与回滚；`spray_intake` 负责时间窗截断、旁路掩码与微批/塔层切分。两者互不依赖。
- **预处理与裁决层（Level 1）**：`alkali_norm` 绑定生效配方完成平移不变特征归一化与分析仪哨兵隔离；`sulfur_guard` 检测喷淋层液泛/沟流及出口 $\mathrm{H_2S}$ 超标并生成降权与隔离记录。
- **精确归约层（Level 2）**：`tower_reduce` 对规范主键排序后的活跃样本执行精确有理累加，支持任意分片合并与统一浮点收口。
- **调度更新层（Level 3）**：`scrub_sched` 串联多微批归约结果，执行梯度范数裁剪、衰减学习率更新、碱液配比建议推算及幂等提交。
- **对账与回放层（Level 4–5）**：`gas_audit` 生成批前/批后一致性摘要与跨层漂移监控，异常时挂起运行；`scrub_replay` 提供五态等价对拍、回滚脏态回放与有界内存基准测试。

## 3. 跨模块状态与版本传播链路

1. `tower_state` 维护每座脱硫塔唯一的 `active` 状态 `AlkaliFormula` 记录（含 `formula_version`、特征基准中心/尺度、回归权重、偏置与基础碱液浓度）。
2. 当 `scrub_sched` 启动一个批次处理时，首先读取当前生效配方快照并锁定 `expected_version`。
3. `alkali_norm` 使用该快照版本号标注每条标准化样本；若归约或更新阶段发现批次内混入非当前版本的样本，立即拒绝执行。
4. `sulfur_guard` 对异常喷淋层执行降权或硬隔离，并将隔离明细与 `batch_id` 关联写入 `tower_state.quarantined_stages`。
5. `tower_reduce` 合并全部微批分片后产出确定性 `reduction_digest`；`scrub_sched` 在同一事务中校验乐观锁版本与 `batch_id` 幂等键，推进新配方版本与检查点。
6. 当触发 `rollback_formula(tower_id, target_version)` 时，`tower_state` 将所有高于目标版本的配方与提交日志标记为 `rolled_back`，下游 `alkali_norm` 与 `gas_audit` 仅采纳有效谱系内的检查点与提交摘要，彻底隔绝已撤回版本的参数污染。
7. **复核生命周期与版本谱系裁定（`review_flow`）**：对账 `HOLD`（尤其是跨层效率离散度超限）的批次以 `pending_review` 落 `batch_reviews`，并保存候选更新快照；离散度门禁在 `scrub_sched` 提交前执行，因此超限批次不会推进配方版本，配碱建议同时冻结在绑定配方的 `base_alkali_g_l`。旧批待复核期间，未钉版本的并发合格批次由调度器的乐观锁冲突重试逐条重基到最新谱系并全部生效，显式 `expected_version` 仍保持 `409` 语义。回滚事务会把所有钉版高于目标版本的待复核批自动置为 `voided_rollback` 并追加证据；化验补齐时 `ReviewFlowService` 运行确定性谱系裁定：钉版仍是 active 则原子发布候选更新（`approved_published` + 新版本/检查点），已换版则驳回旧批（`reject_version_skew`，不覆盖新谱系），钉版已撤销则维持 `auto_voided`。所有状态迁移与裁定依据写入只追加的 `review_evidence`，形成可审计依据链。

## 4. 后续演进扩展点

系统在保持主干精炼的同时，在边界接口上预留了三个清晰的二期演进方向：

1. **多塔串联脱硫联合调度（跨塔级联耦合）**：当前 `scrub_sched` 以单塔为单位独立推进 `AlkaliFormula` 版本；二期可在 `scrub_sched` 与 `tower_state` 间扩展一二级串联塔（粗脱塔 + 精脱塔）出口 $\mathrm{H_2S}$ 联动约束，实现双塔碱液分配协同优化。
2. **迟到仪表补报与增量回撤重算**：当前 `spray_intake` 基于 `cutoff_ts` 丢弃超窗未来样本，并支持整批回滚；二期可在 `tower_state` 与 `gas_audit` 中引入按 `meter_ts` 水位触发的迟到分片增量回撤重算通道，无需整塔回退即可修正历史窗口统计。
3. **动态喷淋层自适应分片与滑窗漂移告警**：当前 `gas_audit` 按单批次输出跨喷淋层效率离散度；二期可结合多批次滚动窗口在 `sulfur_guard` 与 `gas_audit` 中引入季节性煤气温度补偿及填料结垢趋势预警。
