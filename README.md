> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# coke_desulf_batch

焦炉煤气湿法氧化脱硫塔多喷淋层效率微批分片聚合与数值对齐服务（Python 3.11 纯标准库）。

面向焦化厂湿法氧化脱硫工段（HPF/PDS 工艺），对多塔多层喷淋采样微批执行特征标准化、异常喷淋层隔离、跨塔层确定性归约、脱硫效率线性回归权重更新、碱液配比建议与 SQLite WAL 版本持久化。

## 本地纯 Python 验证与 CLI 探测

无需任何第三方依赖，在项目根目录即可直接运行全量单元测试与命令行工具：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机已安装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 运行端到端脱硫塔多喷淋层演示链路
PYTHONPATH=src python3 -m coke_desulf_batch.cli demo

# 运行可扩展性与内存占用基准测试
PYTHONPATH=src python3 -m coke_desulf_batch.cli bench --items 600 --batches 30

# 运行五态数值等价对拍与并发回滚脏态隔离回放
PYTHONPATH=src python3 -m coke_desulf_batch.cli fault-replay

# 运行复核生命周期回放（超限冻结、并发合格批生效、回滚撤销、化验换版裁定留据）
PYTHONPATH=src python3 -m coke_desulf_batch.cli review-replay --concurrency 6

# 启动本地标准库 HTTP API（默认监听 18486 端口）
PYTHONPATH=src python3 -m coke_desulf_batch.cli serve --host 127.0.0.1 --port 18486
```

## 核心子包架构

全部业务源码位于 `src/coke_desulf_batch/` 下，拆分为 8 个职责独立、无环依赖的业务子包：

- `spray_intake`：多喷淋层微批切片、旁路/检修空槽掩码标记与采样时间窗截断过滤。
- `tower_state`：SQLite WAL 配方版本、检查点、幂等提交日志与异常隔离记录持久化，支持乐观锁与版本回滚隔离。
- `alkali_norm`：绑定生效碱液配方版本，执行入口 $\mathrm{H_2S}$/液气比/碱液 pH 平移不变归一化、分析仪故障哨兵隔离与零方差保护。
- `sulfur_guard`：液泛/沟流喷淋层离群检测、出口 $\mathrm{H_2S}$ 排放合规门槛判定、动态降权与隔离落库。
- `tower_reduce`：基于规范主键排序的精确有理归约器，保障逐条、微批、全塔合批、乱序到达与按喷淋层分片五种执行路径结果一致。
- `scrub_sched`：微批梯度累积、L2 范数裁剪、步进衰减系数更新及碱液投加配比建议生成。
- `gas_audit`：批前/批后数值对账摘要、跨喷淋层效率离散度漂移指标与异常批次挂起裁决。
- `review_flow`：挂起批次复核队列、化验补齐后的版本谱系系统裁定（同谱系发布/换版驳回/回滚撤销）、候选更新原子发布与只追加证据链；`batch_review` 为其同名别名包。
- `scrub_replay`：五态等价对拍器、配方换版与回滚脏态隔离回放器、复核生命周期事故回放器，以及 `tracemalloc` 线性内存基准器。
- `stage_drift`：被调度层与对账层共享的精确有理跨层效率离散度内核，保证超限门禁两处判定完全一致。

## HTTP API 端点

服务由标准库 `http.server.ThreadingHTTPServer` 驱动，默认端口 `18486`：

| 方法 | 路径 | 用途 |
|---|---|---|
| `GET` | `/healthz` | 服务存活与 SQLite WAL 连接探活 |
| `GET` | `/routes` | 返回当前服务暴露的全部路由清单 |
| `POST` | `/api/desulf/batches` | 提交脱硫塔喷淋层微批采样，执行对齐归约、参数更新与碱液配比建议 |
| `GET` | `/api/desulf/formulas` | 查询指定脱硫塔的生效碱液配方及历史版本列表 |
| `POST` | `/api/desulf/rollback` | 按目标版本号执行配方回滚，隔离高版本提交、自动撤销依赖已撤配方的待复核批次并留证 |
| `GET` | `/api/desulf/audit` | 获取脱硫塔最新对账摘要、跨层漂移统计与异常隔离明细（含复核计数与待复核队列） |
| `GET` | `/api/desulf/reviews` | 查询复核队列（可按 `tower_id`、`status=pending/approved/rejected/voided` 过滤） |
| `GET` | `/api/desulf/reviews/{batch_id}` | 查询单个复核记录与完整证据链 |
| `POST` | `/api/desulf/reviews/{batch_id}/lab` | 化验补齐并触发系统裁定：同谱系发布、换版驳回或回滚撤销，全程留依据 |
| `POST` | `/api/desulf/reviews/{batch_id}/adjudicate` | 对既有化验/状态重跑确定性版本谱系裁定 |
| `POST` | `/api/desulf/reviews/{batch_id}/decide` | 应用显式 `approve_publish` / `reject` 复核决定（谱系不满足时 `409`） |

详细设计边界见 [docs/DESIGN.md](docs/DESIGN.md)，字段与接口规格见 [docs/SPEC.md](docs/SPEC.md)。

## 可选 Docker Compose 部署

如需以单容器形式运行 HTTP 服务（无外部数据库或消息队列依赖），可执行：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18486/healthz
docker compose down --remove-orphans
```
