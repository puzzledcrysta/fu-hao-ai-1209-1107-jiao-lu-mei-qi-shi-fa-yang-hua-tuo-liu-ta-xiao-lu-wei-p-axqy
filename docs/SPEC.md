# coke_desulf_batch 技术规格与接口契约

## 1. 核心业务数据模型

每条喷淋层遥测记录 `SprayReading` 包含以下字段：

| 字段 | 类型 | 单位 / 取值说明 |
|---|---|---|
| `reading_id` | `str` | 遥测唯一编号，用于规范排序决胜键 |
| `tower_id` | `str` | 脱硫塔编号（如 `T-01`） |
| `spray_level` | `int` | 喷淋层序号（自下而上 `1..6`） |
| `inlet_h2s_mg_nm3` | `float` | 入口焦炉煤气 $\mathrm{H_2S}$ 浓度（$\text{mg/Nm}^3$） |
| `outlet_h2s_mg_nm3` | `float` | 出口煤气 $\mathrm{H_2S}$ 浓度（$\text{mg/Nm}^3$） |
| `alkali_ph` | `float` | 循环脱硫液 pH 值（有效物理范围 `0..14`） |
| `catalyst_conc_ppm` | `float` | 氧化催化剂浓度（ppm） |
| `gas_flow_k_nm3h` | `float` | 焦炉煤气流量（$\text{kNm}^3/\text{h}$） |
| `liquid_gas_ratio` | `float` | 液气比 L/G（$\text{L/m}^3$） |
| `tower_temp_c` | `float` | 脱硫塔吸收段温度（$^\circ\text{C}$） |
| `desulf_eff_pct` | `float` | 实测喷淋层脱硫效率（`0..100`，%） |
| `stage_weight` | `float` | 喷淋层质量传递权重（活跃槽位须 `> 0`） |
| `is_bypass_slot` | `bool` | 旁路/检修或微批填充空槽标记；为 `True` 时严格零贡献 |
| `meter_ts` | `int` | DCS 仪表采集 Unix 秒级时间戳 |

模型特征固定顺序为：
`("inlet_h2s_mg_nm3", "alkali_ph", "catalyst_conc_ppm", "gas_flow_k_nm3h", "liquid_gas_ratio", "tower_temp_c")`。

## 2. 数值对齐与稳健性规格

1. **五态归约等价**：对同一有效遥测集合，逐条累加、任意 `micro_batch_size` 切片、全塔单批、随机乱序排列、按 `spray_level` 分片并任意顺序归并，五种路径最终输出的 `weighted_loss`、`weight_gradients`、`bias_gradient`、`effective_weight_sum` 与更新后权重须严格一致（最大绝对误差 $\le 10^{-13}$，精确摘要一致）。
2. **旁路与填充零泄漏**：标记 `is_bypass_slot=True` 或 `stage_weight <= 0` 的记录，即使携带极端数值或异常哨兵，不得影响均值、方差、梯度、损失、权重总和或异常隔离告警。
3. **未来时间窗截断**：当指定 `cutoff_ts` 时，任何 `meter_ts > cutoff_ts` 的样本在 `spray_intake` 阶段剔除，不进入归一化与归约。
4. **大偏移平移不变与零方差保护**：特征标准化在引入大幅基线平移（如入口 $\mathrm{H_2S}$ 整体增加 $10^9$）时方差与标准化输出保持稳定；当某特征在当前批次内全为常数时，缩放尺度回退至 `1.0` 且标准化值为 `0.0`，禁止产生 `NaN` 或 `Inf`。
5. **分析仪故障哨兵隔离**：对非有限值（`NaN`/`Inf`）、物理越界值（如负流量、负浓度、pH 越界）及 DCS 离线哨兵（`-999.0`、`-9999.0`、`99999.0`）进行检测隔离，用生效配方基准中心值安全兜底并记录哨兵标记。

## 3. SQLite WAL 持久化表结构

`tower_state` 在 WAL 模式下维护四张核心表：

- `alkali_formulas`：`(formula_version, tower_id, feature_names_json, center_json, scale_json, weights_json, bias, base_alkali_g_l, status, created_ts, note)`；按 `(tower_id, formula_version)` 唯一约束。
- `desulf_checkpoints`：`(checkpoint_id, tower_id, formula_version, step_index, weights_json, bias, grad_norm, effective_samples, digest_hex, created_ts)`。
- `tower_commit_log`：`(batch_id PRIMARY KEY, tower_id, formula_version, target_version, sample_count, active_count, bypass_count, loss_value, grad_digest, status, payload_json, created_ts)`；保证同一 `batch_id` 重复提交幂等返回，冲突摘要拒绝。
- `quarantined_stages`：`(quarantine_id, batch_id, tower_id, spray_level, reading_id, reason_code, severity, downweight_factor, outlet_h2s_mg_nm3, created_ts)`。
- `batch_reviews`：`(batch_id PRIMARY KEY, tower_id, base_formula_version, hold_reasons_json, drift_pct, commit_status, status, decision, publish_version, candidate_json, lab_payload_json, adjudication_json, evidence_digest, created_ts, updated_ts, resolved_ts)`；状态机为 `pending_review -> approved_published | rejected | voided_rollback`。
- `review_evidence`：`(evidence_id PRIMARY KEY, batch_id, tower_id, event_type, actor, detail_json, evidence_digest, created_ts)`；只追加的复核/化验/裁定/发布/回滚撤销依据链。

复核生命周期裁决规则（系统裁定，全程留依据）：

1. 批次提交后 `GasAuditService.reconcile_batch` 裁决为 `HOLD`（含 `stage_dispersion_excessive`）或调度层 `commit_status='held'` 时，`ReviewFlowService` 自动开立 `pending_review` 记录，并保存可发布的候选更新快照（权重/偏置/配碱浓度/梯度范数/归约摘要）。
2. 层间效率离散度 `dispersion > max_stage_dispersion_pct`（默认 18.0 个百分点）时，调度层在提交前即挂起：生效配方版本不推进，配碱建议冻结为绑定配方的 `base_alkali_g_l`（`delta=0`、`action_label=maintain_current_dosage`、`frozen=true`）。
3. 旧批待复核期间，并发到达且未显式钉版本（`expected_version=null`）的合格批次通过乐观锁冲突重试全部生效；显式 `expected_version` 过期仍返回 `409`。
4. `rollback_formula` 在同一事务内把所有 `base_formula_version > target_version` 的 `pending_review` 自动置为 `voided_rollback`，其 `held` 提交日志转为 `rolled_back`，并写入 `review_auto_voided_rollback` 证据；回滚响应新增 `voided_review_batches`。
5. 化验补齐（`.../lab`）触发确定性版本谱系裁定：钉版仍是当前 active 谱系 -> `approve_publish`，原子发布候选更新并推进配方版本；已换版（active ≠ pinned）-> `reject_version_skew`，旧批不得覆盖并发合格批次形成的新谱系；钉版已被回滚撤销 -> `auto_voided_formula_rollback`，不可发布。每次裁定均落 `adjudication_json` 与证据链。

## 4. HTTP API 契约

- `GET /healthz` -> `200 {"status": "ok", "db_mode": "wal", "towers": [...]}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/desulf/batches`
  - 请求体：`{"tower_id": "T-01", "batch_id": "B-001", "cutoff_ts": 1700003600, "micro_batch_size": 4, "expected_version": 1, "readings": [...]}`
  - 响应体：`200` 返回 `batch_id`、`applied_version`、`idempotent_replay`、`reduction_digest`、`weighted_loss`、`dosage_advice`、`guard_summary`、`audit_verdict`；版本冲突返回 `409`。挂起批次额外返回 `review`（复核记录）与 `requires_review`。
- `GET /api/desulf/formulas?tower_id=T-01` -> `200` 返回当前 `active_formula` 与 `history` 版本列表。
- `POST /api/desulf/rollback`
  - 请求体：`{"tower_id": "T-01", "target_version": 1, "reason": "high_h2s_drift"}`
  - 响应体：`200` 返回 `restored_version`、`rolled_back_versions`、`rolled_back_batches`、`voided_review_batches`。
- `GET /api/desulf/audit?tower_id=T-01` -> `200` 返回 `active_version`、`commit_count`、`rolled_back_count`、`quarantined_count`、`stage_drift`、`recent_commits`（实现字段为 `audit` 摘要，另含 `pending_reviews` 与复核计数 `pending_review_count/closed_review_count/voided_review_count`）。
- `GET /api/desulf/reviews?tower_id=T-01&status=pending` -> `200` 返回 `{"count", "reviews": [...]}`，`status` 支持 `pending/approved/rejected/voided` 别名。
- `GET /api/desulf/reviews/{batch_id}` -> `200` 返回 `{"review": ..., "evidence": [...]}`；未知批次 `404`。
- `POST /api/desulf/reviews/{batch_id}/lab`
  - 请求体：`{"lab": {"lab_eff_pct": 91.2, "analyst": "LAB-7"}, "actor": "lab_assay"}`
  - 响应体：`200` 返回 `{"review", "adjudication", "evidence"}`；化验补齐后由系统按版本谱系裁定发布/驳回/撤销并留依据。
- `POST /api/desulf/reviews/{batch_id}/adjudicate` -> 不新增化验数据，重跑系统裁定，返回 `{"review", "adjudication"}`。
- `POST /api/desulf/reviews/{batch_id}/decide`
  - 请求体：`{"decision": "approve_publish|reject", "actor": "reviewer", "reason": "..."}`
  - 响应体：`200` 返回 `{"review", "adjudication"}`；不满足谱系发布条件的批准返回 `409`。
- `POST /api/desulf/reviews/lab` -> 集合式化验上报，请求体须含 `batch_id` 与 `action=lab`。

## 5. CLI 命令接口

- `python3 -m coke_desulf_batch.cli demo`：创建临时数据库并运行多喷淋层微批提交、配比建议与对账输出。
- `python3 -m coke_desulf_batch.cli bench --items 600 --batches 30`：运行流式微批吞吐与 `tracemalloc` 峰值内存基准测试。
- `python3 -m coke_desulf_batch.cli fault-replay`：执行五态等价模糊对拍与并发换版/回滚脏态隔离回放（含复核生命周期回放）。
- `python3 -m coke_desulf_batch.cli review-replay --concurrency 6`：复现“层间差异超限冻结 -> 旧批待复核时并发合格批全部生效 -> 回滚自动撤销依赖批 -> 化验换版裁定留据 -> 同谱系发布”全链路，`passed=true` 时退出码 0。
- `python3 -m coke_desulf_batch.cli serve --host 127.0.0.1 --port 18486`：启动标准库多线程 HTTP 服务。
